#[cfg(all(packvec_atomic, not(feature = "extra-platforms")))]
use core::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use core::{
  alloc::Allocator,
  borrow::Borrow,
  cmp::Ordering,
  fmt,
  hash::{Hash, Hasher},
  marker::PhantomData,
  ops::{Deref, Index},
  panic::{RefUnwindSafe, UnwindSafe},
  ptr::{self, NonNull},
  slice,
};
#[cfg(any(feature = "std", feature = "alloc"))]
use core::{
  alloc::Layout as AllocLayout,
  cell::Cell,
  mem::{ManuallyDrop, MaybeUninit},
  num::NonZeroUsize,
};
#[cfg(all(packvec_atomic, feature = "extra-platforms"))]
use portable_atomic::{AtomicUsize, Ordering as AtomicOrdering};
#[cfg(any(feature = "std", feature = "alloc"))]
use std::{boxed::Box, rc::Rc, vec::Vec as StdVec};

#[cfg(any(feature = "std", feature = "alloc"))]
use crate::error::TryReserveError;
use crate::layout::DefaultAlloc;

/// Tagged non-null sentinel representing an empty slice without heap allocation.
///
/// Every live heap block starts with [`Header`], whose alignment is at least
/// `align_of::<usize>() >= 2`, so its base address is always even and can never
/// equal `1`.
// SAFETY: `1` is non-zero; `ptr::without_provenance_mut` is `const` since Rust 1.84.
const EMPTY_SENTINEL: NonNull<()> =
  unsafe { NonNull::new_unchecked(ptr::without_provenance_mut(1)) };

const _: () = {
  assert!(align_of::<usize>() >= 2);
};

/// The strong count at the start of a block's header: `AtomicUsize` for `ThinVec` and
/// `Cell<usize>` for `LocalThinVec`.
///
/// Every `&self` here must borrow the count field alone, as `&*(&raw const (*header).count)`, and
/// never come from a `&Header<C, A>`. Once a decrement has released a reference, another holder
/// may free the block at once, while that `&self` is still live, even inside `decrement`. That is
/// sound only because both count types are interior-mutable: a shared reference to
/// interior-mutable bytes is neither `dereferenceable` for the length of a call nor protected by
/// the aliasing model, as for the count of `Arc` (rust-lang/rust#55005). A reference that covered
/// the header's frozen `len` or `alloc` would be protected while passed to a call, and freeing the
/// block under it is undefined behaviour.
#[cfg(any(feature = "std", feature = "alloc"))]
trait RefCount {
  fn new(value: usize) -> Self;
  fn get(&self) -> usize;
  fn increment(&self);
  /// Releases one strong reference and returns `true` if it was the last.
  ///
  /// When it returns `false`, another holder may already have freed the block, so an
  /// implementation must not touch `self` after the read-modify-write that released the reference.
  fn decrement(&self) -> bool;
}

#[cfg(packvec_atomic)]
impl RefCount for AtomicUsize {
  #[inline]
  fn new(value: usize) -> Self {
    AtomicUsize::new(value)
  }

  #[inline]
  fn get(&self) -> usize {
    self.load(AtomicOrdering::Acquire)
  }

  #[inline]
  fn increment(&self) {
    let old = self.fetch_add(1, AtomicOrdering::Relaxed);
    if old > isize::MAX as usize {
      refcount_overflow();
    }
  }

  #[inline]
  fn decrement(&self) -> bool {
    if self.fetch_sub(1, AtomicOrdering::Release) != 1 {
      // Another holder may free the block from here on, so `self` is not touched again.
      false
    } else {
      // Expose the acquire synchronization to tools such as ThreadSanitizer.
      self.load(AtomicOrdering::Acquire);
      true
    }
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl RefCount for Cell<usize> {
  #[inline]
  fn new(value: usize) -> Self {
    Cell::new(value)
  }

  #[inline]
  fn get(&self) -> usize {
    self.get()
  }

  #[inline]
  fn increment(&self) {
    let old = self.get();
    if old > isize::MAX as usize {
      refcount_overflow();
    }
    self.set(old + 1);
  }

  #[inline]
  fn decrement(&self) -> bool {
    let old = self.get();
    debug_assert!(old >= 1);
    self.set(old - 1);
    old == 1
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[repr(C)]
struct Header<C, A: Allocator> {
  count: C,
  len: usize,
  alloc: A,
}

#[cfg(any(feature = "std", feature = "alloc"))]
const _: () = {
  assert!(align_of::<Header<Cell<usize>, std::alloc::Global>>() >= 2);
  #[cfg(packvec_atomic)]
  assert!(align_of::<Header<AtomicUsize, std::alloc::Global>>() >= 2);
};

/// Byte offset from the start of a heap block to the first `T` element.
#[cfg(any(feature = "std", feature = "alloc"))]
const fn data_offset<T, C, A: Allocator>() -> usize {
  let header_size = size_of::<Header<C, A>>();
  let align = align_of::<T>();
  (header_size + align - 1) & !(align - 1)
}

#[cfg(any(feature = "std", feature = "alloc"))]
const fn max_block_elements<T, C, A: Allocator>() -> usize {
  let header_align = align_of::<Header<C, A>>();
  let max_align = if align_of::<T>() > header_align {
    align_of::<T>()
  } else {
    header_align
  };
  let max_bytes = (isize::MAX as usize) & !(max_align - 1);
  let offset = data_offset::<T, C, A>();
  if size_of::<T>() == 0 {
    if offset > max_bytes {
      0
    } else {
      isize::MAX as usize
    }
  } else {
    max_bytes.saturating_sub(offset) / size_of::<T>()
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
fn block_layout<T, C, A: Allocator>(len: usize) -> Result<AllocLayout, TryReserveError> {
  if len == 0 || len > isize::MAX as usize {
    return Err(TryReserveError::CapacityOverflow);
  }
  let header = AllocLayout::new::<Header<C, A>>();
  let elements = AllocLayout::array::<T>(len).map_err(|_| TryReserveError::CapacityOverflow)?;
  let (combined, offset) = header
    .extend(elements)
    .map_err(|_| TryReserveError::CapacityOverflow)?;
  debug_assert_eq!(offset, data_offset::<T, C, A>());
  let layout = combined.pad_to_align();
  if layout.size() > isize::MAX as usize {
    return Err(TryReserveError::CapacityOverflow);
  }
  Ok(layout)
}

#[cfg(any(feature = "std", feature = "alloc"))]
fn try_alloc_block<T, C, A: Allocator>(
  len: usize,
  alloc: &A,
) -> Result<(NonNull<u8>, AllocLayout), TryReserveError> {
  const {
    assert!(align_of::<Header<C, A>>() >= 2);
  }
  let layout = block_layout::<T, C, A>(len)?;
  debug_assert!(layout.size() > 0);
  let raw = alloc
    .allocate(layout)
    .map_err(|_| TryReserveError::AllocError)?;
  let ptr = raw.cast::<u8>();
  debug_assert_eq!(ptr.addr().get() & 1, 0);
  debug_assert_ne!(ptr.addr(), NonZeroUsize::MIN);
  Ok((ptr, layout))
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[cold]
#[inline(never)]
#[track_caller]
fn allocation_failed<T, C, A: Allocator>(len: usize, error: TryReserveError) -> ! {
  match error {
    TryReserveError::CapacityOverflow => panic!("capacity overflow"),
    TryReserveError::AllocError => {
      let layout = block_layout::<T, C, A>(len).expect("allocation layout was already validated");
      std::alloc::handle_alloc_error(layout);
    }
    TryReserveError::Bounded(_) => unreachable!("thin vectors have no bounded inline capacity"),
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[cold]
#[inline(never)]
extern "C" fn refcount_overflow() -> ! {
  #[cfg(feature = "std")]
  std::process::abort();
  // A panic cannot unwind across this ABI, including in alloc-only builds.
  #[cfg(not(feature = "std"))]
  panic!("thin vector reference count overflow")
}

/// Frees a block through its owning allocator on scope exit, keeping `alloc` on the stack so
/// `deallocate` never reads freed memory and still runs if element drops unwind.
#[cfg(any(feature = "std", feature = "alloc"))]
struct BlockDeallocGuard<A: Allocator> {
  ptr: NonNull<u8>,
  layout: AllocLayout,
  alloc: A,
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<A: Allocator> Drop for BlockDeallocGuard<A> {
  #[inline]
  fn drop(&mut self) {
    // SAFETY: `self.ptr` was allocated by `self.alloc` with `self.layout` (`size > 0`), all
    // payload values inside `self.ptr` have finished dropping (or unwound), no other handle or
    // reference can access the allocation, and `self.alloc` lives on the stack.
    unsafe { self.alloc.deallocate(self.ptr, self.layout) };
  }
}

/// A block being filled. It owns the allocation, its allocator, and the elements written so far,
/// and its drop drops those elements, frees the block through `alloc`, and drops `alloc`, so a
/// panic while filling leaks nothing.
#[cfg(any(feature = "std", feature = "alloc"))]
struct InitGuard<T, C, A: Allocator> {
  ptr: NonNull<u8>,
  /// The layout `ptr` was allocated with: `block_layout::<T, C, A>(len)`.
  layout: AllocLayout,
  data: *mut T,
  /// The element count the block was allocated for.
  len: usize,
  /// The elements initialized so far, at the front of `data`; never more than `len`.
  written: usize,
  /// Always initialized until consumed by `finish` or `Drop`.
  alloc: MaybeUninit<A>,
  _count: PhantomData<C>,
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<T, C: RefCount, A: Allocator> InitGuard<T, C, A> {
  fn new(len: usize, alloc: A) -> Result<Self, TryReserveError> {
    debug_assert!(len > 0);
    let (ptr, layout) = try_alloc_block::<T, C, A>(len, &alloc)?;
    // SAFETY: `data_offset::<T, C, A>()` lies within the allocated block (or at its end for ZSTs).
    let data = unsafe { ptr.as_ptr().byte_add(data_offset::<T, C, A>()).cast::<T>() };
    Ok(Self {
      ptr,
      layout,
      data,
      len,
      written: 0,
      alloc: MaybeUninit::new(alloc),
      _count: PhantomData,
    })
  }

  /// # Safety
  ///
  /// `self.written` must be less than `self.len`.
  #[inline]
  unsafe fn push(&mut self, value: T) {
    debug_assert!(self.written < self.len);
    // SAFETY: The caller guarantees `self.written < self.len`, so `self.data.add(self.written)`
    // points to an aligned, uninitialized slot within the allocated block.
    unsafe {
      self.data.add(self.written).write(value);
    }
    self.written += 1;
  }

  /// Publishes the filled block as a handle that owns its one strong reference.
  ///
  /// # Panics
  ///
  /// Panics if fewer than `len` elements were written. The final drop frees the block with the
  /// layout it recomputes from the header's `len`, so a block is published only full, with the
  /// length it was allocated for. The panic drops the guard, which drops the elements written and
  /// frees the block with the layout it was allocated with.
  #[inline]
  fn finish(self) -> ThinRaw<T, A> {
    assert!(
      self.written == self.len,
      "a thin vector block was published before it was full"
    );
    debug_assert_eq!(block_layout::<T, C, A>(self.len), Ok(self.layout));
    let this = ManuallyDrop::new(self);
    // SAFETY: `this.alloc` was initialized in `InitGuard::new` and `this` is wrapped in
    // `ManuallyDrop`, so `InitGuard::drop` will not run. `this.ptr` is aligned to
    // `max(align_of::<Header<C, A>>(), align_of::<T>())`, so offset 0 is properly aligned for
    // `Header<C, A>` and disjoint from the elements. All `len` elements are initialized, and `len`
    // is the count the block was allocated for, from which the final drop recomputes the layout it
    // frees the block with.
    unsafe {
      let alloc = this.alloc.assume_init_read();
      this.ptr.as_ptr().cast::<Header<C, A>>().write(Header {
        count: C::new(1),
        len: this.len,
        alloc,
      });
    }
    ThinRaw {
      ptr: this.ptr.cast(),
      _marker: PhantomData,
    }
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<T, C, A: Allocator> Drop for InitGuard<T, C, A> {
  fn drop(&mut self) {
    // SAFETY: `self.alloc` was initialized in `InitGuard::new`, and `finish` suppresses `Drop`
    // via `ManuallyDrop`, so `assume_init_read` runs at most once on a live value.
    let alloc = unsafe { self.alloc.assume_init_read() };
    let _dealloc = BlockDeallocGuard {
      ptr: self.ptr,
      layout: self.layout,
      alloc,
    };
    let slice = ptr::slice_from_raw_parts_mut(self.data, self.written);
    // SAFETY: `self.data[..self.written]` are initialized `T` values, and `_dealloc`
    // frees the heap block and drops `alloc` even if a `T::drop` unwinds.
    unsafe { ptr::drop_in_place(slice) };
  }
}

/// Shared single-word thin-pointer representation used by [`ThinVec`] and `LocalThinVec`.
#[repr(transparent)]
struct ThinRaw<T, A: Allocator> {
  ptr: NonNull<()>,
  _marker: PhantomData<(T, A)>,
}

impl<T, A: Allocator> ThinRaw<T, A> {
  #[inline]
  const fn empty() -> Self {
    Self {
      ptr: EMPTY_SENTINEL,
      _marker: PhantomData,
    }
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  #[inline]
  fn is_empty(&self) -> bool {
    self.ptr.addr() == NonZeroUsize::MIN
  }

  #[inline]
  fn ptr_eq(this: &Self, other: &Self) -> bool {
    ptr::eq(this.ptr.as_ptr(), other.ptr.as_ptr())
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<T, A: Allocator> ThinRaw<T, A> {
  /// # Safety
  ///
  /// If non-empty, `self.ptr` must point to a live block initialized with `Header<C, A>` and `[T]`.
  #[inline]
  unsafe fn as_slice<C>(&self) -> &[T] {
    if self.is_empty() {
      return &[];
    }
    // SAFETY: Caller guarantees `self.ptr` points to a live block initialized with `Header<C, A>`
    // and `len` initialized `T` elements valid for at least `&self`.
    unsafe {
      let hdr = self.ptr.as_ptr().cast::<Header<C, A>>();
      let len = (&raw const (*hdr).len).read();
      let data = self
        .ptr
        .as_ptr()
        .byte_add(data_offset::<T, C, A>())
        .cast::<T>();
      slice::from_raw_parts(data, len)
    }
  }

  /// # Safety
  ///
  /// If non-empty, `self.ptr` must point to a live block initialized with `Header<C, A>`.
  #[inline]
  unsafe fn len<C>(&self) -> usize {
    if self.is_empty() {
      0
    } else {
      // SAFETY: Caller guarantees `self.ptr` points to an initialized live `Header<C, A>`.
      unsafe {
        let hdr = self.ptr.as_ptr().cast::<Header<C, A>>();
        (&raw const (*hdr).len).read()
      }
    }
  }

  /// # Safety
  ///
  /// If non-empty, `self.ptr` must point to a live block initialized with `Header<C, A>`.
  #[inline]
  unsafe fn allocator<C>(&self) -> Option<&A> {
    if self.is_empty() {
      None
    } else {
      // SAFETY: Caller guarantees `self.ptr` points to a live `Header<C, A>` whose `alloc` field
      // is immutable for the lifetime of `&self`. Narrowing the reference strictly to `alloc`
      // avoids forming a `&Header<C, A>` over `count`.
      unsafe {
        let hdr = self.ptr.as_ptr().cast::<Header<C, A>>();
        let alloc = &raw const (*hdr).alloc;
        Some(&*alloc)
      }
    }
  }

  /// # Safety
  ///
  /// If non-empty, `self.ptr` must point to a live block initialized with `Header<C, A>`.
  #[inline]
  unsafe fn strong_count<C: RefCount>(&self) -> usize {
    if self.is_empty() {
      0
    } else {
      // SAFETY: Caller guarantees `self.ptr` points to a live `Header<C, A>`, which the strong
      // reference that `self` owns keeps alive during the read. The borrow covers the count field
      // alone, as `RefCount` requires.
      unsafe {
        let hdr = self.ptr.as_ptr().cast::<Header<C, A>>();
        let count = &raw const (*hdr).count;
        (*count).get()
      }
    }
  }

  /// # Safety
  ///
  /// If non-empty, `self.ptr` must point to a live block initialized with `Header<C, A>`.
  #[inline]
  unsafe fn clone_with<C: RefCount>(&self) -> Self {
    if self.is_empty() {
      return Self::empty();
    }
    // SAFETY: Caller guarantees `self.ptr` points to a live `Header<C, A>`, which the strong
    // reference that `self` owns keeps alive during the increment. The borrow covers the count
    // field alone, as `RefCount` requires.
    unsafe {
      let hdr = self.ptr.as_ptr().cast::<Header<C, A>>();
      let count = &raw const (*hdr).count;
      (*count).increment();
    }
    Self {
      ptr: self.ptr,
      _marker: PhantomData,
    }
  }

  /// # Safety
  ///
  /// `self` must own one strong reference to either `EMPTY_SENTINEL` or a live `Header<C, A>`
  /// block holding `T` elements, and `self` must not be used again after this call.
  #[inline]
  unsafe fn drop_with<C: RefCount>(&mut self) {
    if self.is_empty() {
      return;
    }
    let ptr = self.ptr;
    let is_last = {
      // SAFETY: Caller guarantees `self` owns one strong reference to the `Header<C, A>` at `ptr`,
      // which keeps the block alive until `decrement` releases it. From then on another holder may
      // free the block while `count` is still live. That is sound because `count` borrows the
      // count field alone, never the header's frozen `len` or `alloc`, as `RefCount` requires.
      let count = unsafe {
        let hdr = ptr.as_ptr().cast::<Header<C, A>>();
        let count = &raw const (*hdr).count;
        &*count
      };
      count.decrement()
    };
    if is_last {
      // SAFETY: The decrement released the last strong reference to the block at `ptr`, which
      // holds `Header<C, A>` and its elements, so no other handle or borrow of it remains.
      unsafe { Self::drop_slow::<C>(ptr) };
    }
  }

  /// Drops the elements of a block and frees it, once its last strong reference is released.
  ///
  /// Outlined, as `drop_slow` is in std's and triomphe's `Arc` and `drop_non_singleton` in
  /// thin-vec, so that the drop glue of a handle inlines the decrement alone.
  ///
  /// # Safety
  ///
  /// `ptr` must point to a live block initialized with `Header<C, A>` and its `len` elements of
  /// `T`, and no handle to the block or borrow into it may remain.
  #[inline(never)]
  unsafe fn drop_slow<C>(ptr: NonNull<()>) {
    // SAFETY: The caller guarantees a live, initialized block that nothing else references. The
    // header's `len` is the count the block was allocated for, the only value that
    // `InitGuard::finish` and `try_from_vec` write there, so `block_layout` recomputes the layout
    // the block was allocated with. Moving `alloc` onto the stack into `BlockDeallocGuard` before
    // dropping elements ensures `alloc` outlives `deallocate` even if an element destructor
    // unwinds.
    unsafe {
      let hdr = ptr.as_ptr().cast::<Header<C, A>>();
      let len = (&raw const (*hdr).len).read();
      let alloc = (&raw const (*hdr).alloc).read();
      let layout = block_layout::<T, C, A>(len).expect("allocated block layout is valid");
      let _dealloc = BlockDeallocGuard {
        ptr: ptr.cast::<u8>(),
        layout,
        alloc,
      };
      let data = ptr.as_ptr().byte_add(data_offset::<T, C, A>()).cast::<T>();
      let slice = ptr::slice_from_raw_parts_mut(data, len);
      ptr::drop_in_place(slice);
    }
  }

  fn try_from_slice_in<C: RefCount>(values: &[T], alloc: A) -> Result<Self, TryReserveError>
  where
    T: Clone,
  {
    let len = values.len();
    if len == 0 {
      drop(alloc);
      return Ok(Self::empty());
    }
    let mut guard = InitGuard::<T, C, A>::new(len, alloc)?;
    for value in values {
      // SAFETY: `values` has `len` elements, so `guard.written < len`.
      unsafe { guard.push(value.clone()) };
    }
    Ok(guard.finish())
  }

  fn try_from_exact_iter_len_in<C: RefCount, I>(
    mut iter: I,
    len: usize,
    alloc: A,
  ) -> Result<Self, TryReserveError>
  where
    I: ExactSizeIterator<Item = T>,
  {
    if len == 0 {
      if iter.next().is_some() {
        panic!("ExactSizeIterator yielded more elements than reported");
      }
      drop(iter);
      drop(alloc);
      return Ok(Self::empty());
    }
    let mut guard = InitGuard::<T, C, A>::new(len, alloc)?;
    for _ in 0..len {
      let Some(item) = iter.next() else {
        drop(guard);
        panic!("ExactSizeIterator yielded fewer elements than reported");
      };
      // SAFETY: Loop runs at most `len` times, so `guard.written < len`.
      unsafe { guard.push(item) };
    }
    // As in triomphe's `from_header_and_iter`. The guard still owns the block, so dropping it
    // drops the `len` elements written and frees the block before the panic.
    if iter.next().is_some() {
      drop(guard);
      panic!("ExactSizeIterator yielded more elements than reported");
    }
    drop(iter);
    Ok(guard.finish())
  }

  fn try_from_iter_in<C: RefCount, I: IntoIterator<Item = T>>(
    iter: I,
    alloc: A,
  ) -> Result<Self, TryReserveError> {
    let mut iter = iter.into_iter();
    let Some(first) = iter.next() else {
      drop(alloc);
      return Ok(Self::empty());
    };
    let (lower, _) = iter.size_hint();
    let min_total = lower
      .checked_add(1)
      .ok_or(TryReserveError::CapacityOverflow)?;
    let _ = block_layout::<T, C, A>(min_total)?;

    let max_len = max_block_elements::<T, C, A>();
    let mut vec = StdVec::new_in(alloc);
    let initial = min_total.min(4096);
    vec
      .try_reserve(initial)
      .map_err(|_| TryReserveError::AllocError)?;
    vec.push(first);
    for item in iter {
      if vec.len() == max_len {
        return Err(TryReserveError::CapacityOverflow);
      }
      if vec.len() == vec.capacity() {
        let next_len = vec.len() + 1;
        let next_cap = vec.capacity().saturating_mul(2).max(next_len).min(max_len);
        vec
          .try_reserve_exact(next_cap - vec.len())
          .map_err(|_| TryReserveError::AllocError)?;
      }
      vec.push(item);
    }
    Self::try_from_vec::<C>(vec).map_err(|(_, error)| error)
  }

  /// Moves the elements and allocator of `values` into a new block, or hands `values` back
  /// unchanged with the reason the block could not be allocated.
  fn try_from_vec<C: RefCount>(
    values: StdVec<T, A>,
  ) -> Result<Self, (StdVec<T, A>, TryReserveError)> {
    let len = values.len();
    if len == 0 {
      drop(values);
      return Ok(Self::empty());
    }
    let (ptr, _layout) = match try_alloc_block::<T, C, A>(len, values.allocator()) {
      Ok(block) => block,
      Err(error) => return Err((values, error)),
    };
    let (old_ptr, _old_len, old_cap, alloc) = values.into_raw_parts_with_allocator();
    // SAFETY: `ptr` is aligned for `Header<C, A>` at offset 0 and for `[T; len]` at
    // `data_offset::<T, C, A>()`. `old_ptr` and `data` are disjoint and `old_ptr` holds `len`
    // initialized elements, which are moved bitwise into `data`. Dropping the length-0 `StdVec`
    // frees `old_ptr`'s buffer through `&alloc` (skipping deallocation for ZSTs and zero
    // capacity) without dropping the moved elements. Moving `alloc` into `Header<C, A>` pairs the
    // new block with the exact allocator instance that allocated it.
    unsafe {
      let data = ptr.as_ptr().byte_add(data_offset::<T, C, A>()).cast::<T>();
      ptr::copy_nonoverlapping(old_ptr, data, len);
      drop(StdVec::<T, &A>::from_raw_parts_in(
        old_ptr, 0, old_cap, &alloc,
      ));
      ptr.as_ptr().cast::<Header<C, A>>().write(Header {
        count: C::new(1),
        len,
        alloc,
      });
    }
    Ok(Self {
      ptr: ptr.cast(),
      _marker: PhantomData,
    })
  }

  /// Unwraps a uniquely owned non-empty block into `StdVec<T, A>` without cloning `T` or `A`.
  ///
  /// Allocates the target `[T; len]` buffer through `(*hdr).alloc` before tearing down the block,
  /// so allocation failure leaves the block completely untouched and returns `Err(())`.
  ///
  /// # Safety
  ///
  /// `self` must own one strong reference to either `EMPTY_SENTINEL` or a live `Header<C, A>`
  /// block holding `T` elements. On `Ok`, the caller must not run `drop_with` on `self`.
  unsafe fn try_unwrap_into_vec<C: RefCount>(&self) -> Result<StdVec<T, A>, ()> {
    if self.is_empty() {
      return Err(());
    }
    // SAFETY: Caller guarantees `self.ptr` points to a live `Header<C, A>`.
    if unsafe { self.strong_count::<C>() } != 1 {
      return Err(());
    }
    let ptr = self.ptr;
    let hdr = ptr.as_ptr().cast::<Header<C, A>>();
    // SAFETY: `strong_count::<C>() == 1` (loaded with `Acquire` for atomics) establishes
    // exclusive ownership of `hdr` and its elements.
    let len = unsafe { (&raw const (*hdr).len).read() };
    let layout = block_layout::<T, C, A>(len).expect("allocated block layout is valid");
    if size_of::<T>() == 0 {
      // SAFETY: `T` is zero-sized, so no element allocation is needed. Moving `alloc` onto the
      // stack and freeing `hdr` via `&alloc` transfers ownership of all `len` ZST elements and
      // `alloc` into the returned `StdVec`.
      let vec = unsafe {
        let alloc = (&raw const (*hdr).alloc).read();
        alloc.deallocate(ptr.cast::<u8>(), layout);
        StdVec::from_raw_parts_in(NonNull::dangling().as_ptr(), len, usize::MAX, alloc)
      };
      return Ok(vec);
    }
    let elem_layout = AllocLayout::array::<T>(len).expect("allocated slice layout is valid");
    // SAFETY: Narrow borrow strictly to `alloc` while `hdr` is still live.
    let alloc = unsafe {
      let alloc = &raw const (*hdr).alloc;
      &*alloc
    };
    let Ok(new_buf) = alloc.allocate(elem_layout) else {
      return Err(());
    };
    let new_ptr = new_buf.cast::<T>().as_ptr();
    // SAFETY: `new_ptr` was freshly allocated by `(*hdr).alloc` for `[T; len]` and is disjoint
    // from `data`. Copying elements out, moving `alloc` onto the stack, and freeing `hdr` via
    // `&alloc` transfers full ownership of `[T; len]` and `alloc` into the returned `StdVec`.
    let vec = unsafe {
      let data = ptr.as_ptr().byte_add(data_offset::<T, C, A>()).cast::<T>();
      ptr::copy_nonoverlapping(data, new_ptr, len);
      let alloc = (&raw const (*hdr).alloc).read();
      alloc.deallocate(ptr.cast::<u8>(), layout);
      StdVec::from_raw_parts_in(new_ptr, len, len, alloc)
    };
    Ok(vec)
  }
}

/// A compact, reference-counted, immutable slice backed by a single-word thin pointer.
///
/// It is a thin `Arc<[T], A>`, not the vector of the same name in the `thin-vec` crate:
/// `thin_vec::ThinVec` grows, is owned by one handle that mutates it in place, and copies its
/// elements on `clone`. A `ThinVec` is immutable and shared: its elements are fixed when it is
/// built, and `clone` adds a reference to the same allocation.
///
/// - Occupies a single pointer word (`size_of::<ThinVec<T, A>>() == size_of::<usize>()`) for every
///   allocator `A`, including stateful and over-aligned allocators.
/// - Preserves null-pointer niche optimization (`size_of::<Option<ThinVec<T, A>>>() == size_of::<usize>()`).
/// - Represents empty slices with zero heap allocation and zero atomic operations.
/// - Stores the reference count, length, allocator, and elements in a single heap allocation when
///   non-empty, supporting arbitrary element types including non-`Copy`, zero-sized, and
///   over-aligned types.
/// - Cloning a non-empty handle is `O(1)` (an atomic reference-count increment) and never requires
///   `A: Clone`.
///
/// Heap-allocating constructors require `alloc` or `std` with pointer-width atomics or the
/// `extra-platforms` feature. Empty handles work with only `core`. On targets with an allocator
/// but without pointer-width atomics, `LocalThinVec` provides a single-threaded non-atomic sibling.
///
/// ```compile_fail
/// fn send<T: Send>() {}
/// send::<packvec::ThinVec<core::cell::Cell<u8>>>();
/// ```
///
/// ```compile_fail
/// fn sync<T: Sync>() {}
/// sync::<packvec::ThinVec<core::cell::Cell<u8>>>();
/// ```
///
/// ```compile_fail
/// fn send<T: Send>() {}
/// send::<packvec::ThinVec<std::rc::Rc<()>>>();
/// ```
///
/// ```compile_fail
/// fn sync<T: Sync>() {}
/// sync::<packvec::ThinVec<std::rc::Rc<()>>>();
/// ```
///
/// ```compile_fail
/// use core::{
///   alloc::{AllocError, Allocator, Layout},
///   cell::Cell,
///   marker::PhantomData,
///   ptr::NonNull,
/// };
///
/// struct SendNotSync(PhantomData<Cell<u8>>);
///
/// unsafe impl Allocator for SendNotSync {
///   fn allocate(&self, _layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
///     Err(AllocError)
///   }
///   unsafe fn deallocate(&self, _ptr: NonNull<u8>, _layout: Layout) {}
/// }
///
/// fn assert_send<T: Send>() {}
/// assert_send::<SendNotSync>();
/// assert_send::<packvec::ThinVec<u8, SendNotSync>>();
/// ```
///
/// ```compile_fail
/// use core::{
///   alloc::{AllocError, Allocator, Layout},
///   cell::Cell,
///   marker::PhantomData,
///   ptr::NonNull,
/// };
///
/// struct SendNotSync(PhantomData<Cell<u8>>);
///
/// unsafe impl Allocator for SendNotSync {
///   fn allocate(&self, _layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
///     Err(AllocError)
///   }
///   unsafe fn deallocate(&self, _ptr: NonNull<u8>, _layout: Layout) {}
/// }
///
/// fn assert_send<T: Send>() {}
/// fn assert_sync<T: Sync>() {}
/// assert_send::<SendNotSync>();
/// assert_sync::<packvec::ThinVec<u8, SendNotSync>>();
/// ```
///
/// ```compile_fail
/// use core::{
///   alloc::{AllocError, Allocator, Layout},
///   marker::PhantomData,
///   ptr::NonNull,
/// };
///
/// struct SyncNotSend(PhantomData<*const u8>);
/// unsafe impl Sync for SyncNotSend {}
///
/// unsafe impl Allocator for SyncNotSend {
///   fn allocate(&self, _layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
///     Err(AllocError)
///   }
///   unsafe fn deallocate(&self, _ptr: NonNull<u8>, _layout: Layout) {}
/// }
///
/// fn assert_sync<T: Sync>() {}
/// fn assert_send<T: Send>() {}
/// assert_sync::<SyncNotSend>();
/// assert_send::<packvec::ThinVec<u8, SyncNotSend>>();
/// ```
///
/// ```compile_fail
/// use core::{
///   alloc::{AllocError, Allocator, Layout},
///   marker::PhantomData,
///   ptr::NonNull,
/// };
///
/// struct SyncNotSend(PhantomData<*const u8>);
/// unsafe impl Sync for SyncNotSend {}
///
/// unsafe impl Allocator for SyncNotSend {
///   fn allocate(&self, _layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
///     Err(AllocError)
///   }
///   unsafe fn deallocate(&self, _ptr: NonNull<u8>, _layout: Layout) {}
/// }
///
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<SyncNotSend>();
/// assert_sync::<packvec::ThinVec<u8, SyncNotSend>>();
/// ```
#[repr(transparent)]
pub struct ThinVec<T, A: Allocator = DefaultAlloc> {
  raw: ThinRaw<T, A>,
}

// SAFETY: Matches `alloc::sync::Arc<[T], A>`:
// - `Send`: moving a `ThinVec<T, A>` across threads may drop `T` and `A` on another thread and
//   share reads of `&[T]` and `&A` with clones on other threads, requiring
//   `T: Send + Sync, A: Send + Sync`.
// - `Sync`: sharing `&ThinVec<T, A>` allows cloning to another thread and reading `&[T]` and `&A`
//   concurrently, requiring `T: Send + Sync, A: Send + Sync`.
unsafe impl<T: Send + Sync, A: Allocator + Send + Sync> Send for ThinVec<T, A> {}
unsafe impl<T: Send + Sync, A: Allocator + Send + Sync> Sync for ThinVec<T, A> {}

impl<T: RefUnwindSafe, A: Allocator + UnwindSafe + RefUnwindSafe> UnwindSafe for ThinVec<T, A> {}
impl<T: RefUnwindSafe, A: Allocator + RefUnwindSafe> RefUnwindSafe for ThinVec<T, A> {}
impl<T, A: Allocator> Unpin for ThinVec<T, A> {}

impl<T> ThinVec<T> {
  /// Creates an empty `ThinVec` without allocating.
  #[inline]
  pub const fn empty() -> Self {
    Self {
      raw: ThinRaw::empty(),
    }
  }

  /// Creates an empty `ThinVec` without allocating, identical to [`Self::empty`].
  #[inline]
  pub const fn new() -> Self {
    Self::empty()
  }
}

impl<T, A: Allocator> ThinVec<T, A> {
  /// Creates an empty `ThinVec` without allocating, dropping `alloc` immediately.
  #[inline]
  pub fn new_in(alloc: A) -> Self {
    drop(alloc);
    Self {
      raw: ThinRaw::empty(),
    }
  }

  /// Returns `true` if the slice contains no elements.
  ///
  /// Does not dereference any heap allocation.
  #[inline]
  pub fn is_empty(&self) -> bool {
    #[cfg(packvec_atomic)]
    {
      self.raw.is_empty()
    }
    #[cfg(not(packvec_atomic))]
    {
      true
    }
  }

  /// Returns the underlying slice.
  #[inline]
  pub fn as_slice(&self) -> &[T] {
    #[cfg(packvec_atomic)]
    {
      // SAFETY: `ThinVec` initializes heap blocks with `Header<AtomicUsize, A>`.
      unsafe { self.raw.as_slice::<AtomicUsize>() }
    }
    #[cfg(not(packvec_atomic))]
    {
      &[]
    }
  }

  /// Returns the number of elements in the slice.
  #[inline]
  pub fn len(&self) -> usize {
    #[cfg(packvec_atomic)]
    {
      // SAFETY: `ThinVec` initializes heap blocks with `Header<AtomicUsize, A>`.
      unsafe { self.raw.len::<AtomicUsize>() }
    }
    #[cfg(not(packvec_atomic))]
    {
      0
    }
  }

  /// Returns an iterator over the elements of the slice.
  #[inline]
  pub fn iter(&self) -> slice::Iter<'_, T> {
    self.as_slice().iter()
  }

  /// Replaces `self` with an empty handle without allocating and returns the previous value.
  #[inline]
  #[must_use]
  pub fn take(&mut self) -> Self {
    core::mem::replace(
      self,
      Self {
        raw: ThinRaw::empty(),
      },
    )
  }

  /// Returns the number of strong references to the backing allocation, or `0` for an empty slice.
  #[inline]
  pub fn strong_count(&self) -> usize {
    #[cfg(packvec_atomic)]
    {
      // SAFETY: `ThinVec` initializes heap blocks with `Header<AtomicUsize, A>`.
      unsafe { self.raw.strong_count::<AtomicUsize>() }
    }
    #[cfg(not(packvec_atomic))]
    {
      0
    }
  }

  /// Returns a reference to the backing allocator, or `None` if the slice is empty.
  #[inline]
  pub fn allocator(&self) -> Option<&A> {
    #[cfg(packvec_atomic)]
    {
      // SAFETY: `ThinVec` initializes heap blocks with `Header<AtomicUsize, A>`.
      unsafe { self.raw.allocator::<AtomicUsize>() }
    }
    #[cfg(not(packvec_atomic))]
    {
      None
    }
  }

  /// Returns `true` if two `ThinVec` handles point to the same allocation (or are both empty).
  #[inline]
  pub fn ptr_eq(this: &Self, other: &Self) -> bool {
    ThinRaw::ptr_eq(&this.raw, &other.raw)
  }
}

#[cfg(packvec_atomic)]
impl<T> ThinVec<T> {
  /// Creates a `ThinVec` by cloning the elements of `values`.
  ///
  /// Returns an empty handle without allocating when `values` is empty.
  ///
  /// # Errors
  ///
  /// Returns [`TryReserveError::CapacityOverflow`] if the block layout exceeds `isize::MAX`
  /// bytes or `values.len() > isize::MAX`, or [`TryReserveError::AllocError`] if allocation
  /// fails.
  pub fn try_from_slice(values: &[T]) -> Result<Self, TryReserveError>
  where
    T: Clone,
  {
    Self::try_from_slice_in(values, std::alloc::Global)
  }

  /// Creates a `ThinVec` by cloning the elements of `values`.
  ///
  /// Does not allocate when `values` is empty.
  ///
  /// # Panics
  ///
  /// Panics if the block layout overflows `isize::MAX`. Allocation failure invokes the global
  /// allocation error handler. [`Self::try_from_slice`] returns an error instead.
  #[track_caller]
  pub fn from_slice(values: &[T]) -> Self
  where
    T: Clone,
  {
    Self::from_slice_in(values, std::alloc::Global)
  }

  /// Creates a `ThinVec` from an exact-size iterator.
  ///
  /// Returns an empty handle without allocating when `iter.len() == 0`.
  ///
  /// # Errors
  ///
  /// Returns [`TryReserveError::CapacityOverflow`] if the block layout exceeds `isize::MAX`
  /// bytes or `iter.len() > isize::MAX`, or [`TryReserveError::AllocError`] if allocation fails.
  ///
  /// # Panics
  ///
  /// Panics if the iterator yields fewer or more elements than its `len()` reported, a logic error
  /// in its `ExactSizeIterator` implementation. The elements it yielded are dropped, and the
  /// allocation is freed.
  pub fn try_from_exact_iter<I>(iter: I) -> Result<Self, TryReserveError>
  where
    I: IntoIterator<Item = T>,
    I::IntoIter: ExactSizeIterator,
  {
    Self::try_from_exact_iter_in(iter, std::alloc::Global)
  }

  /// Creates a `ThinVec` from an exact-size iterator.
  ///
  /// Does not allocate when `iter.len() == 0`.
  ///
  /// # Panics
  ///
  /// Panics if the block layout overflows `isize::MAX`, or if the iterator yields fewer or more
  /// elements than its `len()` reported, a logic error in its `ExactSizeIterator` implementation.
  /// Allocation failure invokes the global allocation error handler.
  /// [`Self::try_from_exact_iter`] returns capacity and allocation errors instead.
  #[track_caller]
  pub fn from_exact_iter<I>(iter: I) -> Self
  where
    I: IntoIterator<Item = T>,
    I::IntoIter: ExactSizeIterator,
  {
    Self::from_exact_iter_in(iter, std::alloc::Global)
  }

  /// Creates a `ThinVec` from any iterator without aborting on allocation failure or overflow.
  ///
  /// Returns an empty handle without allocating when the iterator yields no elements.
  ///
  /// # Errors
  ///
  /// Returns [`TryReserveError::CapacityOverflow`] if the element count exceeds the maximum
  /// block layout, or [`TryReserveError::AllocError`] if allocation fails.
  pub fn try_from_iter<I: IntoIterator<Item = T>>(iter: I) -> Result<Self, TryReserveError> {
    Self::try_from_iter_in(iter, std::alloc::Global)
  }
}

#[cfg(packvec_atomic)]
impl<T, A: Allocator> ThinVec<T, A> {
  // The most elements that one block holds, `isize::MAX` bytes with its header: deserialization
  // refuses a longer sequence.
  #[cfg(feature = "serde")]
  pub(crate) const MAX_LEN: usize = max_block_elements::<T, AtomicUsize, A>();

  /// Creates a `ThinVec` in `alloc` by cloning the elements of `values`.
  ///
  /// Returns an empty handle without allocating (dropping `alloc`) when `values` is empty.
  ///
  /// # Errors
  ///
  /// Returns [`TryReserveError::CapacityOverflow`] if the block layout exceeds `isize::MAX`
  /// bytes or `values.len() > isize::MAX`, or [`TryReserveError::AllocError`] if allocation
  /// fails.
  pub fn try_from_slice_in(values: &[T], alloc: A) -> Result<Self, TryReserveError>
  where
    T: Clone,
  {
    ThinRaw::try_from_slice_in::<AtomicUsize>(values, alloc).map(|raw| Self { raw })
  }

  /// Creates a `ThinVec` in `alloc` by cloning the elements of `values`.
  ///
  /// Does not allocate (and drops `alloc`) when `values` is empty.
  ///
  /// # Panics
  ///
  /// Panics if the block layout overflows `isize::MAX`. Allocation failure invokes the global
  /// allocation error handler. [`Self::try_from_slice_in`] returns an error instead.
  #[track_caller]
  pub fn from_slice_in(values: &[T], alloc: A) -> Self
  where
    T: Clone,
  {
    match Self::try_from_slice_in(values, alloc) {
      Ok(thin) => thin,
      Err(error) => allocation_failed::<T, AtomicUsize, A>(values.len(), error),
    }
  }

  /// Creates a `ThinVec` in `alloc` from an exact-size iterator.
  ///
  /// Returns an empty handle without allocating (dropping `alloc`) when `iter.len() == 0`.
  ///
  /// # Errors
  ///
  /// Returns [`TryReserveError::CapacityOverflow`] if the block layout exceeds `isize::MAX`
  /// bytes or `iter.len() > isize::MAX`, or [`TryReserveError::AllocError`] if allocation fails.
  ///
  /// # Panics
  ///
  /// Panics if the iterator yields fewer or more elements than its `len()` reported, a logic error
  /// in its `ExactSizeIterator` implementation. The elements it yielded are dropped, and the
  /// allocation is freed.
  pub fn try_from_exact_iter_in<I>(iter: I, alloc: A) -> Result<Self, TryReserveError>
  where
    I: IntoIterator<Item = T>,
    I::IntoIter: ExactSizeIterator,
  {
    let iter = iter.into_iter();
    let len = iter.len();
    ThinRaw::try_from_exact_iter_len_in::<AtomicUsize, _>(iter, len, alloc).map(|raw| Self { raw })
  }

  /// Creates a `ThinVec` in `alloc` from an exact-size iterator.
  ///
  /// Does not allocate (and drops `alloc`) when `iter.len() == 0`.
  ///
  /// # Panics
  ///
  /// Panics if the block layout overflows `isize::MAX`, or if the iterator yields fewer or more
  /// elements than its `len()` reported, a logic error in its `ExactSizeIterator` implementation.
  /// Allocation failure invokes the global allocation error handler.
  /// [`Self::try_from_exact_iter_in`] returns capacity and allocation errors instead.
  #[track_caller]
  pub fn from_exact_iter_in<I>(iter: I, alloc: A) -> Self
  where
    I: IntoIterator<Item = T>,
    I::IntoIter: ExactSizeIterator,
  {
    let iter = iter.into_iter();
    let len = iter.len();
    match ThinRaw::try_from_exact_iter_len_in::<AtomicUsize, _>(iter, len, alloc) {
      Ok(raw) => Self { raw },
      Err(error) => allocation_failed::<T, AtomicUsize, A>(len, error),
    }
  }

  /// Creates a `ThinVec` in `alloc` from any iterator without aborting on allocation failure or
  /// overflow.
  ///
  /// Returns an empty handle without allocating (dropping `alloc`) when the iterator yields no
  /// elements.
  ///
  /// # Errors
  ///
  /// Returns [`TryReserveError::CapacityOverflow`] if the element count exceeds the maximum
  /// block layout, or [`TryReserveError::AllocError`] if allocation fails.
  pub fn try_from_iter_in<I: IntoIterator<Item = T>>(
    iter: I,
    alloc: A,
  ) -> Result<Self, TryReserveError> {
    ThinRaw::try_from_iter_in::<AtomicUsize, _>(iter, alloc).map(|raw| Self { raw })
  }

  /// Creates a `ThinVec` in `alloc` from any iterator.
  ///
  /// Does not allocate (and drops `alloc`) when the iterator yields no elements.
  ///
  /// # Panics
  ///
  /// Panics if the element count overflows `isize::MAX`. Allocation failure invokes the global
  /// allocation error handler. [`Self::try_from_iter_in`] returns an error instead.
  #[track_caller]
  pub fn from_iter_in<I: IntoIterator<Item = T>>(iter: I, alloc: A) -> Self {
    let mut iter = iter.into_iter();
    let Some(first) = iter.next() else {
      drop(alloc);
      return Self {
        raw: ThinRaw::empty(),
      };
    };
    let (lower, _) = iter.size_hint();
    let mut vec = StdVec::with_capacity_in(lower.saturating_add(1), alloc);
    vec.push(first);
    vec.extend(iter);
    Self::from(vec)
  }

  /// Moves the elements and allocator of a `std::vec::Vec<T, A>` into a tightly packed
  /// `ThinVec<T, A>`.
  ///
  /// Returns an empty handle without allocating when `values` is empty (freeing any spare
  /// capacity held by `values` and dropping its allocator).
  ///
  /// # Errors
  ///
  /// Returns `values` unchanged, with all its elements and its allocator, if the block layout
  /// exceeds `isize::MAX` bytes or `values.len() > isize::MAX`, or if allocation fails.
  pub fn try_from_vec(values: StdVec<T, A>) -> Result<Self, StdVec<T, A>> {
    Self::try_from_vec_inner(values).map_err(|(values, _)| values)
  }

  /// Moves the elements and allocator of a `Box<[T], A>` into a tightly packed `ThinVec<T, A>`.
  ///
  /// Returns an empty handle without allocating when `values` is empty (dropping its allocator).
  ///
  /// # Errors
  ///
  /// Returns `values` unchanged, with all its elements and its allocator, if the block layout
  /// exceeds `isize::MAX` bytes or `values.len() > isize::MAX`, or if allocation fails.
  #[inline]
  pub fn try_from_boxed_slice(values: Box<[T], A>) -> Result<Self, Box<[T], A>> {
    Self::try_from_vec(values.into_vec()).map_err(StdVec::into_boxed_slice)
  }

  /// Unwraps a uniquely owned non-empty `ThinVec<T, A>` into a `std::vec::Vec<T, A>` without
  /// cloning `T` or `A`.
  ///
  /// # Errors
  ///
  /// Returns `Err(self)` unchanged if `self` is empty (no allocator is stored in the empty
  /// sentinel), if `self.strong_count() != 1`, or if allocating the target element buffer fails.
  pub fn try_unwrap_into_vec(self) -> Result<StdVec<T, A>, Self> {
    let this = ManuallyDrop::new(self);
    // SAFETY: `this` owns one strong reference to either `EMPTY_SENTINEL` or a live
    // `Header<AtomicUsize, A>` block. On `Ok`, `this` remains inside `ManuallyDrop` so `Drop`
    // does not run on the freed block; on `Err`, `ManuallyDrop::into_inner` returns `self`
    // untouched.
    match unsafe { this.raw.try_unwrap_into_vec::<AtomicUsize>() } {
      Ok(vec) => Ok(vec),
      Err(()) => Err(ManuallyDrop::into_inner(this)),
    }
  }

  /// Converts this `ThinVec<T, A>` into a `std::vec::Vec<T, A>` allocated in `alloc`.
  ///
  /// Allocates zero bytes when `self` is empty.
  pub fn into_vec_in(self, alloc: A) -> StdVec<T, A>
  where
    T: Clone,
  {
    let slice = self.as_slice();
    let mut vec = StdVec::with_capacity_in(slice.len(), alloc);
    vec.extend_from_slice(slice);
    drop(self);
    vec
  }

  // `try_from_vec`, with the reason it refused the vector, which `From<Vec<T, A>>` reports.
  fn try_from_vec_inner(values: StdVec<T, A>) -> Result<Self, (StdVec<T, A>, TryReserveError)> {
    ThinRaw::try_from_vec::<AtomicUsize>(values).map(|raw| Self { raw })
  }
}

impl<T> Default for ThinVec<T> {
  #[inline]
  fn default() -> Self {
    Self::empty()
  }
}

impl<T, A: Allocator> Clone for ThinVec<T, A> {
  #[inline]
  fn clone(&self) -> Self {
    #[cfg(packvec_atomic)]
    {
      // SAFETY: `ThinVec` initializes heap blocks with `Header<AtomicUsize, A>`.
      Self {
        raw: unsafe { self.raw.clone_with::<AtomicUsize>() },
      }
    }
    #[cfg(not(packvec_atomic))]
    {
      Self {
        raw: ThinRaw::empty(),
      }
    }
  }
}

#[cfg(packvec_atomic)]
impl<T, A: Allocator> Drop for ThinVec<T, A> {
  #[inline]
  fn drop(&mut self) {
    // SAFETY: `ThinVec` owns one strong reference to `Header<AtomicUsize, A>` or `EMPTY_SENTINEL`.
    unsafe { self.raw.drop_with::<AtomicUsize>() };
  }
}

/// A thread-local, reference-counted, immutable slice backed by a single-word thin pointer.
///
/// This is the non-atomic sibling of [`ThinVec`], paralleling [`LocalVec`](crate::LocalVec).
///
/// - Occupies a single pointer word (`size_of::<LocalThinVec<T, A>>() == size_of::<usize>()`) for
///   every allocator `A`, including stateful and over-aligned allocators.
/// - Preserves null-pointer niche optimization (`size_of::<Option<LocalThinVec<T, A>>>() == size_of::<usize>()`).
/// - Represents empty slices with zero heap allocation.
/// - Uses a non-atomic `Cell<usize>` reference count, so it is `!Send` and `!Sync` and works
///   whenever `alloc` or `std` is enabled, including on targets without pointer-width atomics.
/// - Elements and allocators can contain borrowed data or use thread-local interior mutability.
///
/// ```compile_fail
/// fn send<T: Send>() {}
/// send::<packvec::LocalThinVec<u8>>();
/// ```
///
/// ```compile_fail
/// fn sync<T: Sync>() {}
/// sync::<packvec::LocalThinVec<u8>>();
/// ```
#[cfg(any(feature = "std", feature = "alloc"))]
#[repr(transparent)]
pub struct LocalThinVec<T, A: Allocator = DefaultAlloc> {
  raw: ThinRaw<T, A>,
  _local: PhantomData<Rc<[T]>>,
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<T: RefUnwindSafe, A: Allocator + UnwindSafe + RefUnwindSafe> UnwindSafe
  for LocalThinVec<T, A>
{
}
#[cfg(any(feature = "std", feature = "alloc"))]
impl<T: RefUnwindSafe, A: Allocator + RefUnwindSafe> RefUnwindSafe for LocalThinVec<T, A> {}
#[cfg(any(feature = "std", feature = "alloc"))]
impl<T, A: Allocator> Unpin for LocalThinVec<T, A> {}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<T> LocalThinVec<T> {
  /// Creates an empty `LocalThinVec` without allocating.
  #[inline]
  pub const fn empty() -> Self {
    Self {
      raw: ThinRaw::empty(),
      _local: PhantomData,
    }
  }

  /// Creates an empty `LocalThinVec` without allocating, identical to [`Self::empty`].
  #[inline]
  pub const fn new() -> Self {
    Self::empty()
  }

  /// Creates a `LocalThinVec` by cloning the elements of `values`.
  ///
  /// Returns an empty handle without allocating when `values` is empty.
  ///
  /// # Errors
  ///
  /// Returns [`TryReserveError::CapacityOverflow`] if the block layout exceeds `isize::MAX`
  /// bytes or `values.len() > isize::MAX`, or [`TryReserveError::AllocError`] if allocation
  /// fails.
  pub fn try_from_slice(values: &[T]) -> Result<Self, TryReserveError>
  where
    T: Clone,
  {
    Self::try_from_slice_in(values, std::alloc::Global)
  }

  /// Creates a `LocalThinVec` by cloning the elements of `values`.
  ///
  /// Does not allocate when `values` is empty.
  ///
  /// # Panics
  ///
  /// Panics if the block layout overflows `isize::MAX`. Allocation failure invokes the global
  /// allocation error handler. [`Self::try_from_slice`] returns an error instead.
  #[track_caller]
  pub fn from_slice(values: &[T]) -> Self
  where
    T: Clone,
  {
    Self::from_slice_in(values, std::alloc::Global)
  }

  /// Creates a `LocalThinVec` from an exact-size iterator.
  ///
  /// Returns an empty handle without allocating when `iter.len() == 0`.
  ///
  /// # Errors
  ///
  /// Returns [`TryReserveError::CapacityOverflow`] if the block layout exceeds `isize::MAX`
  /// bytes or `iter.len() > isize::MAX`, or [`TryReserveError::AllocError`] if allocation fails.
  ///
  /// # Panics
  ///
  /// Panics if the iterator yields fewer or more elements than its `len()` reported, a logic error
  /// in its `ExactSizeIterator` implementation. The elements it yielded are dropped, and the
  /// allocation is freed.
  pub fn try_from_exact_iter<I>(iter: I) -> Result<Self, TryReserveError>
  where
    I: IntoIterator<Item = T>,
    I::IntoIter: ExactSizeIterator,
  {
    Self::try_from_exact_iter_in(iter, std::alloc::Global)
  }

  /// Creates a `LocalThinVec` from an exact-size iterator.
  ///
  /// Does not allocate when `iter.len() == 0`.
  ///
  /// # Panics
  ///
  /// Panics if the block layout overflows `isize::MAX`, or if the iterator yields fewer or more
  /// elements than its `len()` reported, a logic error in its `ExactSizeIterator` implementation.
  /// Allocation failure invokes the global allocation error handler.
  /// [`Self::try_from_exact_iter`] returns capacity and allocation errors instead.
  #[track_caller]
  pub fn from_exact_iter<I>(iter: I) -> Self
  where
    I: IntoIterator<Item = T>,
    I::IntoIter: ExactSizeIterator,
  {
    Self::from_exact_iter_in(iter, std::alloc::Global)
  }

  /// Creates a `LocalThinVec` from any iterator without aborting on allocation failure or overflow.
  ///
  /// Returns an empty handle without allocating when the iterator yields no elements.
  ///
  /// # Errors
  ///
  /// Returns [`TryReserveError::CapacityOverflow`] if the element count exceeds the maximum
  /// block layout, or [`TryReserveError::AllocError`] if allocation fails.
  pub fn try_from_iter<I: IntoIterator<Item = T>>(iter: I) -> Result<Self, TryReserveError> {
    Self::try_from_iter_in(iter, std::alloc::Global)
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<T, A: Allocator> LocalThinVec<T, A> {
  // The most elements that one block holds, `isize::MAX` bytes with its header: deserialization
  // refuses a longer sequence.
  #[cfg(feature = "serde")]
  pub(crate) const MAX_LEN: usize = max_block_elements::<T, Cell<usize>, A>();

  /// Creates an empty `LocalThinVec` without allocating, dropping `alloc` immediately.
  #[inline]
  pub fn new_in(alloc: A) -> Self {
    drop(alloc);
    Self {
      raw: ThinRaw::empty(),
      _local: PhantomData,
    }
  }

  /// Returns `true` if the slice contains no elements.
  ///
  /// Does not dereference any heap allocation.
  #[inline]
  pub fn is_empty(&self) -> bool {
    self.raw.is_empty()
  }

  /// Returns the underlying slice.
  #[inline]
  pub fn as_slice(&self) -> &[T] {
    // SAFETY: `LocalThinVec` initializes heap blocks with `Header<Cell<usize>, A>`.
    unsafe { self.raw.as_slice::<Cell<usize>>() }
  }

  /// Returns the number of elements in the slice.
  #[inline]
  pub fn len(&self) -> usize {
    // SAFETY: `LocalThinVec` initializes heap blocks with `Header<Cell<usize>, A>`.
    unsafe { self.raw.len::<Cell<usize>>() }
  }

  /// Returns an iterator over the elements of the slice.
  #[inline]
  pub fn iter(&self) -> slice::Iter<'_, T> {
    self.as_slice().iter()
  }

  /// Replaces `self` with an empty handle without allocating and returns the previous value.
  #[inline]
  #[must_use]
  pub fn take(&mut self) -> Self {
    core::mem::replace(
      self,
      Self {
        raw: ThinRaw::empty(),
        _local: PhantomData,
      },
    )
  }

  /// Returns the number of strong references to the backing allocation, or `0` for an empty slice.
  #[inline]
  pub fn strong_count(&self) -> usize {
    // SAFETY: `LocalThinVec` initializes heap blocks with `Header<Cell<usize>, A>`.
    unsafe { self.raw.strong_count::<Cell<usize>>() }
  }

  /// Returns a reference to the backing allocator, or `None` if the slice is empty.
  #[inline]
  pub fn allocator(&self) -> Option<&A> {
    // SAFETY: `LocalThinVec` initializes heap blocks with `Header<Cell<usize>, A>`.
    unsafe { self.raw.allocator::<Cell<usize>>() }
  }

  /// Returns `true` if two `LocalThinVec` handles point to the same allocation (or are both empty).
  #[inline]
  pub fn ptr_eq(this: &Self, other: &Self) -> bool {
    ThinRaw::ptr_eq(&this.raw, &other.raw)
  }

  /// Creates a `LocalThinVec` in `alloc` by cloning the elements of `values`.
  ///
  /// Returns an empty handle without allocating (dropping `alloc`) when `values` is empty.
  ///
  /// # Errors
  ///
  /// Returns [`TryReserveError::CapacityOverflow`] if the block layout exceeds `isize::MAX`
  /// bytes or `values.len() > isize::MAX`, or [`TryReserveError::AllocError`] if allocation
  /// fails.
  pub fn try_from_slice_in(values: &[T], alloc: A) -> Result<Self, TryReserveError>
  where
    T: Clone,
  {
    ThinRaw::try_from_slice_in::<Cell<usize>>(values, alloc).map(|raw| Self {
      raw,
      _local: PhantomData,
    })
  }

  /// Creates a `LocalThinVec` in `alloc` by cloning the elements of `values`.
  ///
  /// Does not allocate (and drops `alloc`) when `values` is empty.
  ///
  /// # Panics
  ///
  /// Panics if the block layout overflows `isize::MAX`. Allocation failure invokes the global
  /// allocation error handler. [`Self::try_from_slice_in`] returns an error instead.
  #[track_caller]
  pub fn from_slice_in(values: &[T], alloc: A) -> Self
  where
    T: Clone,
  {
    match Self::try_from_slice_in(values, alloc) {
      Ok(thin) => thin,
      Err(error) => allocation_failed::<T, Cell<usize>, A>(values.len(), error),
    }
  }

  /// Creates a `LocalThinVec` in `alloc` from an exact-size iterator.
  ///
  /// Returns an empty handle without allocating (dropping `alloc`) when `iter.len() == 0`.
  ///
  /// # Errors
  ///
  /// Returns [`TryReserveError::CapacityOverflow`] if the block layout exceeds `isize::MAX`
  /// bytes or `iter.len() > isize::MAX`, or [`TryReserveError::AllocError`] if allocation fails.
  ///
  /// # Panics
  ///
  /// Panics if the iterator yields fewer or more elements than its `len()` reported, a logic error
  /// in its `ExactSizeIterator` implementation. The elements it yielded are dropped, and the
  /// allocation is freed.
  pub fn try_from_exact_iter_in<I>(iter: I, alloc: A) -> Result<Self, TryReserveError>
  where
    I: IntoIterator<Item = T>,
    I::IntoIter: ExactSizeIterator,
  {
    let iter = iter.into_iter();
    let len = iter.len();
    ThinRaw::try_from_exact_iter_len_in::<Cell<usize>, _>(iter, len, alloc).map(|raw| Self {
      raw,
      _local: PhantomData,
    })
  }

  /// Creates a `LocalThinVec` in `alloc` from an exact-size iterator.
  ///
  /// Does not allocate (and drops `alloc`) when `iter.len() == 0`.
  ///
  /// # Panics
  ///
  /// Panics if the block layout overflows `isize::MAX`, or if the iterator yields fewer or more
  /// elements than its `len()` reported, a logic error in its `ExactSizeIterator` implementation.
  /// Allocation failure invokes the global allocation error handler.
  /// [`Self::try_from_exact_iter_in`] returns capacity and allocation errors instead.
  #[track_caller]
  pub fn from_exact_iter_in<I>(iter: I, alloc: A) -> Self
  where
    I: IntoIterator<Item = T>,
    I::IntoIter: ExactSizeIterator,
  {
    let iter = iter.into_iter();
    let len = iter.len();
    match ThinRaw::try_from_exact_iter_len_in::<Cell<usize>, _>(iter, len, alloc) {
      Ok(raw) => Self {
        raw,
        _local: PhantomData,
      },
      Err(error) => allocation_failed::<T, Cell<usize>, A>(len, error),
    }
  }

  /// Creates a `LocalThinVec` in `alloc` from any iterator without aborting on allocation failure
  /// or overflow.
  ///
  /// Returns an empty handle without allocating (dropping `alloc`) when the iterator yields no
  /// elements.
  ///
  /// # Errors
  ///
  /// Returns [`TryReserveError::CapacityOverflow`] if the element count exceeds the maximum
  /// block layout, or [`TryReserveError::AllocError`] if allocation fails.
  pub fn try_from_iter_in<I: IntoIterator<Item = T>>(
    iter: I,
    alloc: A,
  ) -> Result<Self, TryReserveError> {
    ThinRaw::try_from_iter_in::<Cell<usize>, _>(iter, alloc).map(|raw| Self {
      raw,
      _local: PhantomData,
    })
  }

  /// Creates a `LocalThinVec` in `alloc` from any iterator.
  ///
  /// Does not allocate (and drops `alloc`) when the iterator yields no elements.
  ///
  /// # Panics
  ///
  /// Panics if the element count overflows `isize::MAX`. Allocation failure invokes the global
  /// allocation error handler. [`Self::try_from_iter_in`] returns an error instead.
  #[track_caller]
  pub fn from_iter_in<I: IntoIterator<Item = T>>(iter: I, alloc: A) -> Self {
    let mut iter = iter.into_iter();
    let Some(first) = iter.next() else {
      drop(alloc);
      return Self {
        raw: ThinRaw::empty(),
        _local: PhantomData,
      };
    };
    let (lower, _) = iter.size_hint();
    let mut vec = StdVec::with_capacity_in(lower.saturating_add(1), alloc);
    vec.push(first);
    vec.extend(iter);
    Self::from(vec)
  }

  /// Moves the elements and allocator of a `std::vec::Vec<T, A>` into a tightly packed
  /// `LocalThinVec<T, A>`.
  ///
  /// Returns an empty handle without allocating when `values` is empty (freeing any spare
  /// capacity held by `values` and dropping its allocator).
  ///
  /// # Errors
  ///
  /// Returns `values` unchanged, with all its elements and its allocator, if the block layout
  /// exceeds `isize::MAX` bytes or `values.len() > isize::MAX`, or if allocation fails.
  pub fn try_from_vec(values: StdVec<T, A>) -> Result<Self, StdVec<T, A>> {
    Self::try_from_vec_inner(values).map_err(|(values, _)| values)
  }

  /// Moves the elements and allocator of a `Box<[T], A>` into a tightly packed
  /// `LocalThinVec<T, A>`.
  ///
  /// Returns an empty handle without allocating when `values` is empty (dropping its allocator).
  ///
  /// # Errors
  ///
  /// Returns `values` unchanged, with all its elements and its allocator, if the block layout
  /// exceeds `isize::MAX` bytes or `values.len() > isize::MAX`, or if allocation fails.
  #[inline]
  pub fn try_from_boxed_slice(values: Box<[T], A>) -> Result<Self, Box<[T], A>> {
    Self::try_from_vec(values.into_vec()).map_err(StdVec::into_boxed_slice)
  }

  /// Unwraps a uniquely owned non-empty `LocalThinVec<T, A>` into a `std::vec::Vec<T, A>` without
  /// cloning `T` or `A`.
  ///
  /// # Errors
  ///
  /// Returns `Err(self)` unchanged if `self` is empty (no allocator is stored in the empty
  /// sentinel), if `self.strong_count() != 1`, or if allocating the target element buffer fails.
  pub fn try_unwrap_into_vec(self) -> Result<StdVec<T, A>, Self> {
    let this = ManuallyDrop::new(self);
    // SAFETY: `this` owns one strong reference to either `EMPTY_SENTINEL` or a live
    // `Header<Cell<usize>, A>` block. On `Ok`, `this` remains inside `ManuallyDrop` so `Drop`
    // does not run on the freed block; on `Err`, `ManuallyDrop::into_inner` returns `self`
    // untouched.
    match unsafe { this.raw.try_unwrap_into_vec::<Cell<usize>>() } {
      Ok(vec) => Ok(vec),
      Err(()) => Err(ManuallyDrop::into_inner(this)),
    }
  }

  /// Converts this `LocalThinVec<T, A>` into a `std::vec::Vec<T, A>` allocated in `alloc`.
  ///
  /// Allocates zero bytes when `self` is empty.
  pub fn into_vec_in(self, alloc: A) -> StdVec<T, A>
  where
    T: Clone,
  {
    let slice = self.as_slice();
    let mut vec = StdVec::with_capacity_in(slice.len(), alloc);
    vec.extend_from_slice(slice);
    drop(self);
    vec
  }

  // `try_from_vec`, with the reason it refused the vector, which `From<Vec<T, A>>` reports.
  fn try_from_vec_inner(values: StdVec<T, A>) -> Result<Self, (StdVec<T, A>, TryReserveError)> {
    ThinRaw::try_from_vec::<Cell<usize>>(values).map(|raw| Self {
      raw,
      _local: PhantomData,
    })
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<T> Default for LocalThinVec<T> {
  #[inline]
  fn default() -> Self {
    Self::empty()
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<T, A: Allocator> Clone for LocalThinVec<T, A> {
  #[inline]
  fn clone(&self) -> Self {
    // SAFETY: `LocalThinVec` initializes heap blocks with `Header<Cell<usize>, A>`.
    Self {
      raw: unsafe { self.raw.clone_with::<Cell<usize>>() },
      _local: PhantomData,
    }
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<T, A: Allocator> Drop for LocalThinVec<T, A> {
  #[inline]
  fn drop(&mut self) {
    // SAFETY: `LocalThinVec` owns one strong reference to `Header<Cell<usize>, A>` or
    // `EMPTY_SENTINEL`.
    unsafe { self.raw.drop_with::<Cell<usize>>() };
  }
}

macro_rules! slice_traits {
  ($(#[$attr:meta])* $handle:ident) => {
    $(#[$attr])*
    impl<T, A: Allocator> Deref for $handle<T, A> {
      type Target = [T];

      #[inline]
      fn deref(&self) -> &[T] {
        self.as_slice()
      }
    }

    $(#[$attr])*
    impl<T, A: Allocator> AsRef<[T]> for $handle<T, A> {
      #[inline]
      fn as_ref(&self) -> &[T] {
        self.as_slice()
      }
    }

    $(#[$attr])*
    impl<T, A: Allocator> Borrow<[T]> for $handle<T, A> {
      #[inline]
      fn borrow(&self) -> &[T] {
        self.as_slice()
      }
    }

    $(#[$attr])*
    impl<T, I, A: Allocator> Index<I> for $handle<T, A>
    where
      [T]: Index<I>,
    {
      type Output = <[T] as Index<I>>::Output;

      #[inline]
      #[track_caller]
      fn index(&self, index: I) -> &Self::Output {
        &self.as_slice()[index]
      }
    }

    $(#[$attr])*
    impl<'a, T, A: Allocator> IntoIterator for &'a $handle<T, A> {
      type Item = &'a T;
      type IntoIter = slice::Iter<'a, T>;

      #[inline]
      fn into_iter(self) -> Self::IntoIter {
        self.iter()
      }
    }

    $(#[$attr])*
    /// Formats the elements as a list, as `[T]` does.
    impl<T: fmt::Debug, A: Allocator> fmt::Debug for $handle<T, A> {
      fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_slice(), f)
      }
    }

    $(#[$attr])*
    impl<T: PartialEq, A1: Allocator, A2: Allocator> PartialEq<$handle<T, A2>>
      for $handle<T, A1>
    {
      #[inline]
      fn eq(&self, other: &$handle<T, A2>) -> bool {
        self.as_slice() == other.as_slice()
      }
    }

    $(#[$attr])*
    impl<T: Eq, A: Allocator> Eq for $handle<T, A> {}

    $(#[$attr])*
    impl<T: PartialOrd, A1: Allocator, A2: Allocator> PartialOrd<$handle<T, A2>>
      for $handle<T, A1>
    {
      #[inline]
      fn partial_cmp(&self, other: &$handle<T, A2>) -> Option<Ordering> {
        self.as_slice().partial_cmp(other.as_slice())
      }
    }

    $(#[$attr])*
    impl<T: Ord, A: Allocator> Ord for $handle<T, A> {
      #[inline]
      fn cmp(&self, other: &Self) -> Ordering {
        self.as_slice().cmp(other.as_slice())
      }
    }

    $(#[$attr])*
    impl<T: Hash, A: Allocator> Hash for $handle<T, A> {
      #[inline]
      fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state);
      }
    }
  };
}

slice_traits!(ThinVec);
slice_traits!(
  #[cfg(any(feature = "std", feature = "alloc"))]
  LocalThinVec
);

macro_rules! compare_thin {
  ($(#[$attr:meta])* $handle:ident, $other:ty, |$value:ident| $view:expr $(, const $n:ident)? $(; $bound:ident: $trait:path)?) => {
    $(#[$attr])*
    impl<T: PartialEq, A: Allocator $(, const $n: usize)? $(, $bound: $trait)?> PartialEq<$other>
      for $handle<T, A>
    {
      #[inline]
      fn eq(&self, other: &$other) -> bool {
        let $value = other;
        self.as_slice() == $view
      }
    }

    $(#[$attr])*
    impl<T: PartialEq, A: Allocator $(, const $n: usize)? $(, $bound: $trait)?>
      PartialEq<$handle<T, A>> for $other
    {
      #[inline]
      fn eq(&self, other: &$handle<T, A>) -> bool {
        let $value = self;
        $view == other.as_slice()
      }
    }

    $(#[$attr])*
    impl<T: PartialOrd, A: Allocator $(, const $n: usize)? $(, $bound: $trait)?>
      PartialOrd<$other> for $handle<T, A>
    {
      #[inline]
      fn partial_cmp(&self, other: &$other) -> Option<Ordering> {
        let $value = other;
        self.as_slice().partial_cmp($view)
      }
    }

    $(#[$attr])*
    impl<T: PartialOrd, A: Allocator $(, const $n: usize)? $(, $bound: $trait)?>
      PartialOrd<$handle<T, A>> for $other
    {
      #[inline]
      fn partial_cmp(&self, other: &$handle<T, A>) -> Option<Ordering> {
        let $value = self;
        $view.partial_cmp(other.as_slice())
      }
    }
  };
}

macro_rules! compare_thin_set {
  ($(#[$attr:meta])* $handle:ident) => {
    compare_thin!($(#[$attr])* $handle, [T], |value| value);
    compare_thin!($(#[$attr])* $handle, &[T], |value| *value);
    compare_thin!($(#[$attr])* $handle, [T; N], |value| value.as_slice(), const N);
    compare_thin!(
      #[cfg(any(feature = "std", feature = "alloc"))]
      $handle,
      StdVec<T, A2>,
      |value| value.as_slice();
      A2: Allocator
    );
    compare_thin!(
      $(#[$attr])*
      $handle,
      crate::Vec<T, S>,
      |value| value.as_slice();
      S: crate::InlineSize
    );
    compare_thin!(
      $(#[$attr])*
      $handle,
      crate::VecMut<T, S>,
      |value| value.as_slice();
      S: crate::InlineSize
    );
    compare_thin!(
      #[cfg(any(feature = "std", feature = "alloc"))]
      $handle,
      crate::LocalVec<T, S>,
      |value| value.as_slice();
      S: crate::InlineSize
    );
  };
}

compare_thin_set!(ThinVec);
compare_thin_set!(
  #[cfg(any(feature = "std", feature = "alloc"))]
  LocalThinVec
);

compare_thin!(
  #[cfg(any(feature = "std", feature = "alloc"))]
  ThinVec,
  LocalThinVec<T, A2>,
  |value| value.as_slice();
  A2: Allocator
);

macro_rules! thin_conversions {
  ($(#[$attr:meta])* $handle:ident, $count:ty) => {
    $(#[$attr])*
    impl<T, A: Allocator> From<StdVec<T, A>> for $handle<T, A> {
      #[inline]
      #[track_caller]
      fn from(values: StdVec<T, A>) -> Self {
        let len = values.len();
        match Self::try_from_vec_inner(values) {
          Ok(thin) => thin,
          Err((_, error)) => allocation_failed::<T, $count, A>(len, error),
        }
      }
    }

    $(#[$attr])*
    impl<T, A: Allocator> From<Box<[T], A>> for $handle<T, A> {
      #[inline]
      #[track_caller]
      fn from(values: Box<[T], A>) -> Self {
        Self::from(values.into_vec())
      }
    }

    $(#[$attr])*
    impl<T: Clone> From<&[T]> for $handle<T> {
      #[inline]
      #[track_caller]
      fn from(values: &[T]) -> Self {
        Self::from_slice(values)
      }
    }

    $(#[$attr])*
    impl<T, const N: usize> From<[T; N]> for $handle<T> {
      #[inline]
      #[track_caller]
      fn from(array: [T; N]) -> Self {
        Self::from_exact_iter(array)
      }
    }

    $(#[$attr])*
    impl<T> FromIterator<T> for $handle<T> {
      #[inline]
      #[track_caller]
      fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        Self::from_iter_in(iter, std::alloc::Global)
      }
    }
  };
}

thin_conversions!(
  #[cfg(packvec_atomic)]
  ThinVec,
  AtomicUsize
);
thin_conversions!(
  #[cfg(any(feature = "std", feature = "alloc"))]
  LocalThinVec,
  Cell<usize>
);

#[cfg(packvec_atomic)]
impl<T: Send + Sync + 'static> From<ThinVec<T>> for crate::Vec<T> {
  #[inline]
  fn from(thin: ThinVec<T>) -> Self {
    if thin.is_empty() {
      Self::new()
    } else {
      Self::from_owner(thin)
    }
  }
}

/// Keeps the thin vector as the owner of a [`LocalVec`](crate::LocalVec), whatever its length.
///
/// The conversion allocates one owner block and copies no element. The result is backed by a
/// custom owner, so [`try_into_original_rc`](crate::LocalVec::try_into_original_rc) returns it
/// back as `Err`.
#[cfg(any(feature = "std", feature = "alloc"))]
impl<T: 'static> From<LocalThinVec<T>> for crate::LocalVec<T> {
  #[inline]
  fn from(thin: LocalThinVec<T>) -> Self {
    // A thin vector holds at most `isize::MAX` elements, so `from_owner` cannot panic.
    Self::from_owner(thin)
  }
}

#[cfg(test)]
mod tests;
