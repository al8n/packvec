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
use core::{alloc::Layout as AllocLayout, cell::Cell, mem::ManuallyDrop, num::NonZeroUsize};
#[cfg(any(feature = "std", feature = "alloc"))]
use std::{boxed::Box, rc::Rc, vec::Vec as StdVec};

#[cfg(packvec_atomic)]
use crate::block::AtomicUsize;
use crate::layout::DefaultAlloc;
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::{
  block::{Count, Memory},
  error::{ConversionError, Refusal, TryReserveError},
};

/// Tagged non-null sentinel representing an empty slice without heap allocation.
///
/// Every live heap block starts with [`Header`], whose alignment is at least
/// `align_of::<usize>() >= 2`, so its base address is always even and can never
/// equal `1`.
// SAFETY: `1` is non-zero.
const EMPTY_SENTINEL: NonNull<()> =
  unsafe { NonNull::new_unchecked(ptr::without_provenance_mut(1)) };

const _: () = {
  assert!(align_of::<usize>() >= 2);
};

/// The start of a block. `count` is `AtomicUsize` for `ThinVec` and `Cell<usize>` for
/// `LocalThinVec`.
///
/// No reference to a whole header is ever formed: another holder may free the block while a `&self`
/// to the count is live, which [`Count`] allows for the count field alone. Each access goes through
/// `&raw const (*header).field`.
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
  // The default allocator adds nothing to the count and the length.
  assert!(size_of::<Header<Cell<usize>, std::alloc::Global>>() == 2 * size_of::<usize>());
  #[cfg(packvec_atomic)]
  assert!(size_of::<Header<AtomicUsize, std::alloc::Global>>() == 2 * size_of::<usize>());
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
) -> Result<Memory<'_, A>, TryReserveError> {
  const {
    assert!(align_of::<Header<C, A>>() >= 2);
  }
  let layout = block_layout::<T, C, A>(len)?;
  debug_assert!(layout.size() > 0);
  Memory::allocate(alloc, layout).map_err(|_| TryReserveError::AllocError)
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

/// `values`, which `try_from_vec` gave back, with the reason that `error` states.
#[cfg(any(feature = "std", feature = "alloc"))]
fn not_converted<T, C, A: Allocator>(
  values: StdVec<T, A>,
  error: TryReserveError,
) -> ConversionError<StdVec<T, A>> {
  match error {
    TryReserveError::AllocError => {
      let layout =
        block_layout::<T, C, A>(values.len()).expect("allocation layout was already validated");
      ConversionError::refused(values, layout)
    }
    TryReserveError::CapacityOverflow | TryReserveError::Bounded(_) => {
      ConversionError::unrepresentable(values)
    }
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
  /// The allocator that made the block at `ptr`.
  alloc: A,
  _count: PhantomData<C>,
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<T, C: Count, A: Allocator> InitGuard<T, C, A> {
  fn new(len: usize, alloc: A) -> Result<Self, TryReserveError> {
    debug_assert!(len > 0);
    let block = try_alloc_block::<T, C, A>(len, &alloc)?;
    let layout = block.layout();
    let ptr = block.into_ptr();
    // SAFETY: `data_offset::<T, C, A>()` lies within the allocated block (or at its end for ZSTs).
    let data = unsafe { ptr.as_ptr().byte_add(data_offset::<T, C, A>()).cast::<T>() };
    Ok(Self {
      ptr,
      layout,
      data,
      len,
      written: 0,
      alloc,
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
    // SAFETY: `this` is a `ManuallyDrop`, so neither `InitGuard::drop` nor the drop of its fields
    // runs, and this is the one read that moves `alloc` out. `this.ptr` is aligned to
    // `max(align_of::<Header<C, A>>(), align_of::<T>())`, so offset 0 is properly aligned for
    // `Header<C, A>` and disjoint from the elements. All `len` elements are initialized, and `len`
    // is the count the block was allocated for, from which the final drop recomputes the layout it
    // frees the block with.
    unsafe {
      let alloc = (&raw const this.alloc).read();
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
    // SAFETY: `InitGuard::new` got the block at `self.ptr` from `self.alloc` with `self.layout`, and
    // `finish`, which publishes the block, forgets the guard.
    let _block = unsafe { Memory::adopt(self.ptr, self.layout, &self.alloc) };
    let elements = ptr::slice_from_raw_parts_mut(self.data, self.written);
    // SAFETY: `self.data[..self.written]` are initialized, and nothing uses them again. If a
    // destructor unwinds, `_block` still frees the block, and `self.alloc` is dropped after it.
    unsafe { ptr::drop_in_place(elements) };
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
  unsafe fn strong_count<C: Count>(&self) -> usize {
    if self.is_empty() {
      0
    } else {
      // SAFETY: Caller guarantees `self.ptr` points to a live `Header<C, A>`, which the strong
      // reference that `self` owns keeps alive during the read. The borrow covers the count field
      // alone, as `Count` requires.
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
  unsafe fn clone_with<C: Count>(&self) -> Self {
    if self.is_empty() {
      return Self::empty();
    }
    // SAFETY: Caller guarantees `self.ptr` points to a live `Header<C, A>`, which the strong
    // reference that `self` owns keeps alive during the increment. The borrow covers the count
    // field alone, as `Count` requires.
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
  unsafe fn drop_with<C: Count>(&mut self) {
    if self.is_empty() {
      return;
    }
    let ptr = self.ptr;
    let is_last = {
      // SAFETY: Caller guarantees `self` owns one strong reference to the `Header<C, A>` at `ptr`,
      // which keeps the block alive until `decrement` releases it. From then on another holder may
      // free the block while `count` is still live. That is sound because `count` borrows the
      // count field alone, never the header's frozen `len` or `alloc`, as `Count` requires.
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
    // the block was allocated with. `alloc` made the block. It is moved out of it here, once, so it
    // is not in the memory it frees. `_block` borrows it, so on every way out, a destructor that
    // unwinds included, the block is freed first and `alloc` is dropped after it.
    unsafe {
      let hdr = ptr.as_ptr().cast::<Header<C, A>>();
      let len = (&raw const (*hdr).len).read();
      let layout = block_layout::<T, C, A>(len).expect("allocated block layout is valid");
      let data = ptr.as_ptr().byte_add(data_offset::<T, C, A>()).cast::<T>();
      let alloc = (&raw const (*hdr).alloc).read();
      let _block = Memory::adopt(ptr.cast(), layout, &alloc);
      ptr::drop_in_place(ptr::slice_from_raw_parts_mut(data, len));
    }
  }

  fn try_from_slice_in<C: Count>(values: &[T], alloc: A) -> Result<Self, TryReserveError>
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

  fn try_from_exact_iter_len_in<C: Count, I>(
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

  fn try_from_iter_in<C: Count, I: IntoIterator<Item = T>>(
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
  fn try_from_vec<C: Count>(values: StdVec<T, A>) -> Result<Self, (StdVec<T, A>, TryReserveError)> {
    let len = values.len();
    if len == 0 {
      drop(values);
      return Ok(Self::empty());
    }
    let block = try_alloc_block::<T, C, A>(len, values.allocator()).map(Memory::into_ptr);
    let ptr = match block {
      Ok(ptr) => ptr,
      Err(error) => return Err((values, error)),
    };
    // The header and the elements come first, and the vector is taken apart after them. Taken apart
    // before the copy, its capacity would have to be kept across it: two instructions more.
    //
    // SAFETY: `ptr` is aligned for `Header<C, A>` at offset 0 and for `[T; len]` at
    // `data_offset::<T, C, A>()`. `len` is the count the block was allocated for, from which the final
    // drop recomputes the layout it frees the block with. The vector's buffer and `data` are
    // disjoint, and it holds `len` initialized elements, which are moved bitwise into `data`. From
    // the copy on they are the block's: `into_raw_parts_with_allocator` gives the vector up without
    // dropping them, and nothing in between unwinds. Dropping the length-0 `StdVec` frees the old
    // buffer through `&alloc` (skipping deallocation for ZSTs and zero capacity). Moving `alloc` into
    // `Header<C, A>`, as the last of its fields, pairs the new block with the exact
    // allocator instance that allocated it. Nothing here unwinds, so nothing has to free the block
    // before its header is whole.
    unsafe {
      let hdr = ptr.as_ptr().cast::<Header<C, A>>();
      (&raw mut (*hdr).count).write(C::new(1));
      (&raw mut (*hdr).len).write(len);
      let data = ptr.as_ptr().byte_add(data_offset::<T, C, A>()).cast::<T>();
      ptr::copy_nonoverlapping(values.as_ptr(), data, len);
      let (old_ptr, _old_len, old_cap, alloc) = values.into_raw_parts_with_allocator();
      drop(StdVec::<T, &A>::from_raw_parts_in(
        old_ptr, 0, old_cap, &alloc,
      ));
      (&raw mut (*hdr).alloc).write(alloc);
    }
    Ok(Self {
      ptr: ptr.cast(),
      _marker: PhantomData,
    })
  }

  /// Moves the elements and the allocator of a block that this handle holds alone into a vector,
  /// and frees the block. Clones neither. Its error changes nothing: `Shape` if the handle is empty,
  /// `Shared` if another one shares the block, and `Memory` if the vector's buffer is refused.
  ///
  /// # Safety
  ///
  /// `self` must own one strong reference to either `EMPTY_SENTINEL` or a live block with a
  /// `Header<C, A>` and its elements of `T`. There must be no other reference to `self` and no
  /// borrow into the block: a count of 1 says that no other handle holds the block, and nothing
  /// about who else can reach this one. After `Ok` the block is gone, and `self` must not be used
  /// again, nor dropped by `drop_with`.
  unsafe fn try_unwrap_into_vec<C: Count>(&self) -> Result<StdVec<T, A>, Refusal> {
    // SAFETY: The caller's: `self` is empty, which counts 0, or holds a live `Header<C, A>`.
    match unsafe { self.strong_count::<C>() } {
      1 => {}
      0 => return Err(Refusal::Shape),
      _ => return Err(Refusal::Shared),
    }
    // The block is this handle's alone from here on. The count was read with `Acquire`, and each
    // other handle gave its reference up with `Release`, so what those handles read happened before.
    // Nobody can raise the count again: a clone needs a handle, and this one is the caller's alone.
    let block = self.ptr.cast::<u8>();
    let hdr = block.as_ptr().cast::<Header<C, A>>();
    // SAFETY: The caller's: a live header.
    let len = unsafe { (&raw const (*hdr).len).read() };
    let layout = block_layout::<T, C, A>(len).expect("allocated block layout is valid");

    // Everything that can fail comes first, while the block is whole. A zero-sized `T` needs no
    // buffer, and `Allocator` is not asked for one.
    let values = if size_of::<T>() == 0 {
      NonNull::dangling()
    } else {
      let elements = AllocLayout::array::<T>(len).expect("allocated slice layout is valid");
      // SAFETY: The caller's: a live header. The borrow covers `alloc` alone, and ends before
      // `alloc` is moved out below.
      let alloc = unsafe {
        let alloc = &raw const (*hdr).alloc;
        &*alloc
      };
      match Memory::allocate(alloc, elements) {
        Ok(memory) => memory.into_ptr().cast::<T>(),
        Err(_) => return Err(Refusal::Memory(elements)),
      }
    };

    // SAFETY: The block is this handle's alone, and its `len` elements are initialized. They move
    // bitwise into `values`, which is a new buffer for `len` elements, or needs none, and the block
    // is freed without dropping them. `alloc` made both the block, with `layout`, which is
    // recomputed from the count the block was allocated for, and `values`. It is moved out once and
    // before the block is freed, so it is not in the memory it frees. The vector takes it with
    // `values`. Nothing between the request and the vector unwinds.
    unsafe {
      let data = block
        .as_ptr()
        .byte_add(data_offset::<T, C, A>())
        .cast::<T>();
      ptr::copy_nonoverlapping(data, values.as_ptr(), len);
      let alloc = (&raw const (*hdr).alloc).read();
      drop(Memory::adopt(block, layout, &alloc));
      Ok(StdVec::from_raw_parts_in(values.as_ptr(), len, len, alloc))
    }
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
/// # The allocator
///
/// `A` lives in the heap block, beside the count and the length. An allocator with a size adds that
/// size to each block, and nothing to the handle. An empty handle has no block, so it drops the
/// allocator it is given, and [`Self::allocator`] is `None`.
///
/// In a build with neither `std` nor `alloc` the default allocator is [`DefaultAlloc`](crate::DefaultAlloc),
/// which refuses every request.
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
#[repr(transparent)]
pub struct ThinVec<T, A: Allocator = DefaultAlloc> {
  raw: ThinRaw<T, A>,
}

// SAFETY: One `A` and the elements are in the block that every handle shares, so `Send` and `Sync`
// each need both bounds on both types. A handle that is moved to another thread leaves its clones
// behind, and a shared handle can be cloned there. Either way, handles on two threads lend `&[T]`,
// and `&A` through `allocator()`, at the same time: that needs `Sync`. The last handle drops the
// elements and the allocator on its own thread, whichever that is: that needs `Send`.
//
// The bounds are those of `Arc<[T], A>` in std 1.100. Older releases ask less of `A` there, and
// that would not do here: an `Arc` has an allocator of its own in each handle.
unsafe impl<T: Send + Sync, A: Allocator + Send + Sync> Send for ThinVec<T, A> {}
unsafe impl<T: Send + Sync, A: Allocator + Send + Sync> Sync for ThinVec<T, A> {}

/// A `ThinVec` crosses threads, and is shared between them, only when its allocator is both `Send`
/// and `Sync`: any handle may be the last, and frees the block where it is dropped. The two twins
/// that compile differ from the blocks below them in the last line alone.
///
/// ```
/// use core::{
///   alloc::{AllocError, Allocator, Layout},
///   cell::Cell,
///   marker::PhantomData,
///   ptr::NonNull,
/// };
/// use packvec::ThinVec;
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
/// ```
///
/// ```compile_fail,E0277
/// use core::{
///   alloc::{AllocError, Allocator, Layout},
///   cell::Cell,
///   marker::PhantomData,
///   ptr::NonNull,
/// };
/// use packvec::ThinVec;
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
/// assert_send::<ThinVec<u8, SendNotSync>>();
/// ```
///
/// ```compile_fail,E0277
/// use core::{
///   alloc::{AllocError, Allocator, Layout},
///   cell::Cell,
///   marker::PhantomData,
///   ptr::NonNull,
/// };
/// use packvec::ThinVec;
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
/// assert_sync::<ThinVec<u8, SendNotSync>>();
/// ```
///
/// ```
/// use core::{
///   alloc::{AllocError, Allocator, Layout},
///   marker::PhantomData,
///   ptr::NonNull,
/// };
/// use packvec::ThinVec;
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
/// fn assert_send<T: Send>() {}
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<SyncNotSend>();
/// ```
///
/// ```compile_fail,E0277
/// use core::{
///   alloc::{AllocError, Allocator, Layout},
///   marker::PhantomData,
///   ptr::NonNull,
/// };
/// use packvec::ThinVec;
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
/// fn assert_send<T: Send>() {}
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<ThinVec<u8, SyncNotSend>>();
/// ```
///
/// ```compile_fail,E0277
/// use core::{
///   alloc::{AllocError, Allocator, Layout},
///   marker::PhantomData,
///   ptr::NonNull,
/// };
/// use packvec::ThinVec;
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
/// fn assert_send<T: Send>() {}
/// fn assert_sync<T: Sync>() {}
/// assert_send::<ThinVec<u8, SyncNotSend>>();
/// ```
#[cfg(doctest)]
mod must_not_compile {}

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
  ///
  /// The error drops `alloc`. To keep an arena, pass `&arena`.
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
  /// The error drops `alloc`, and the iterator with the elements it yielded. To keep an arena, pass
  /// `&arena`.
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
  ///
  /// The error drops `alloc`, and the iterator with the elements it yielded. To keep an arena, pass
  /// `&arena`.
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
    let mut values = StdVec::new_in(alloc);
    values.extend(iter);
    Self::from(values)
  }

  /// Moves the elements and allocator of a `std::vec::Vec<T, A>` into a tightly packed
  /// `ThinVec<T, A>`.
  ///
  /// Returns an empty handle without allocating when `values` is empty (freeing any spare
  /// capacity held by `values` and dropping its allocator).
  ///
  /// # Errors
  ///
  /// Returns `values` unchanged, with all its elements and its allocator, in a [`ConversionError`]:
  /// [`Unrepresentable`](crate::ConversionErrorKind::Unrepresentable) if the block layout exceeds
  /// `isize::MAX` bytes or `values.len() > isize::MAX`, and
  /// [`AllocError`](crate::ConversionErrorKind::AllocError) if allocation fails.
  pub fn try_from_vec(values: StdVec<T, A>) -> Result<Self, ConversionError<StdVec<T, A>>> {
    Self::try_from_vec_inner(values)
      .map_err(|(values, error)| not_converted::<T, AtomicUsize, A>(values, error))
  }

  /// Moves the elements and allocator of a `Box<[T], A>` into a tightly packed `ThinVec<T, A>`.
  ///
  /// Returns an empty handle without allocating when `values` is empty (dropping its allocator).
  ///
  /// # Errors
  ///
  /// Returns `values` unchanged, with all its elements and its allocator, in a [`ConversionError`]:
  /// [`Unrepresentable`](crate::ConversionErrorKind::Unrepresentable) if the block layout exceeds
  /// `isize::MAX` bytes or `values.len() > isize::MAX`, and
  /// [`AllocError`](crate::ConversionErrorKind::AllocError) if allocation fails.
  #[inline]
  pub fn try_from_boxed_slice(values: Box<[T], A>) -> Result<Self, ConversionError<Box<[T], A>>> {
    Self::try_from_vec(values.into_vec()).map_err(|error| error.map(StdVec::into_boxed_slice))
  }

  /// Moves the elements of a handle that is the only one, and its allocator, into a
  /// `std::vec::Vec<T, A>`. Neither `T` nor `A` is cloned.
  ///
  /// The elements lie behind the count and the length, where no vector can own them. So this asks
  /// the allocator for a new buffer and copies the bytes of every element into it. A zero-sized `T`
  /// needs no buffer.
  ///
  /// # Errors
  ///
  /// Returns the handle unchanged in a [`ConversionError`]:
  /// [`Shared`](crate::ConversionErrorKind::Shared) if [`Self::strong_count`] is above 1,
  /// [`Unrepresentable`](crate::ConversionErrorKind::Unrepresentable) if the handle is empty and so has
  /// no allocator to give, and [`AllocError`](crate::ConversionErrorKind::AllocError) if the allocator
  /// refuses the buffer.
  pub fn try_unwrap_into_vec(self) -> Result<StdVec<T, A>, ConversionError<Self>> {
    let this = ManuallyDrop::new(self);
    // SAFETY: `ThinVec` initializes heap blocks with `Header<AtomicUsize, A>`, and `this` owns one
    // strong reference. It was passed by value, so nothing else refers to it or borrows from it.
    // After `Ok` it stays in its `ManuallyDrop` and is never used again.
    match unsafe { this.raw.try_unwrap_into_vec::<AtomicUsize>() } {
      Ok(values) => Ok(values),
      Err(refusal) => Err(ConversionError::new(
        ManuallyDrop::into_inner(this),
        refusal,
      )),
    }
  }

  /// Clones the elements into a `std::vec::Vec<T, B>` in `alloc`, and drops this handle. The two
  /// allocators need not be of one type.
  ///
  /// Every element is cloned, also when this handle is the only one:
  /// [`Self::try_unwrap_into_vec`] moves them instead. An empty handle allocates nothing.
  ///
  /// # Panics
  ///
  /// Panics if a `clone` of an element does. The clones made before it, `alloc` and this handle are
  /// dropped. Allocation failure invokes the global allocation error handler.
  pub fn into_vec_in<B: Allocator>(self, alloc: B) -> StdVec<T, B>
  where
    T: Clone,
  {
    let mut values = StdVec::with_capacity_in(self.len(), alloc);
    values.extend_from_slice(self.as_slice());
    values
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
/// # The allocator
///
/// `A` lives in the heap block, beside the count and the length. An allocator with a size adds that
/// size to each block, and nothing to the handle. An empty handle has no block, so it drops the
/// allocator it is given, and [`Self::allocator`] is `None`.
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
  ///
  /// The error drops `alloc`. To keep an arena, pass `&arena`.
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
  /// The error drops `alloc`, and the iterator with the elements it yielded. To keep an arena, pass
  /// `&arena`.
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
  ///
  /// The error drops `alloc`, and the iterator with the elements it yielded. To keep an arena, pass
  /// `&arena`.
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
    let mut values = StdVec::new_in(alloc);
    values.extend(iter);
    Self::from(values)
  }

  /// Moves the elements and allocator of a `std::vec::Vec<T, A>` into a tightly packed
  /// `LocalThinVec<T, A>`.
  ///
  /// Returns an empty handle without allocating when `values` is empty (freeing any spare
  /// capacity held by `values` and dropping its allocator).
  ///
  /// # Errors
  ///
  /// Returns `values` unchanged, with all its elements and its allocator, in a [`ConversionError`]:
  /// [`Unrepresentable`](crate::ConversionErrorKind::Unrepresentable) if the block layout exceeds
  /// `isize::MAX` bytes or `values.len() > isize::MAX`, and
  /// [`AllocError`](crate::ConversionErrorKind::AllocError) if allocation fails.
  pub fn try_from_vec(values: StdVec<T, A>) -> Result<Self, ConversionError<StdVec<T, A>>> {
    Self::try_from_vec_inner(values)
      .map_err(|(values, error)| not_converted::<T, Cell<usize>, A>(values, error))
  }

  /// Moves the elements and allocator of a `Box<[T], A>` into a tightly packed
  /// `LocalThinVec<T, A>`.
  ///
  /// Returns an empty handle without allocating when `values` is empty (dropping its allocator).
  ///
  /// # Errors
  ///
  /// Returns `values` unchanged, with all its elements and its allocator, in a [`ConversionError`]:
  /// [`Unrepresentable`](crate::ConversionErrorKind::Unrepresentable) if the block layout exceeds
  /// `isize::MAX` bytes or `values.len() > isize::MAX`, and
  /// [`AllocError`](crate::ConversionErrorKind::AllocError) if allocation fails.
  #[inline]
  pub fn try_from_boxed_slice(values: Box<[T], A>) -> Result<Self, ConversionError<Box<[T], A>>> {
    Self::try_from_vec(values.into_vec()).map_err(|error| error.map(StdVec::into_boxed_slice))
  }

  /// Moves the elements of a handle that is the only one, and its allocator, into a
  /// `std::vec::Vec<T, A>`. Neither `T` nor `A` is cloned.
  ///
  /// The elements lie behind the count and the length, where no vector can own them. So this asks
  /// the allocator for a new buffer and copies the bytes of every element into it. A zero-sized `T`
  /// needs no buffer.
  ///
  /// # Errors
  ///
  /// Returns the handle unchanged in a [`ConversionError`]:
  /// [`Shared`](crate::ConversionErrorKind::Shared) if [`Self::strong_count`] is above 1,
  /// [`Unrepresentable`](crate::ConversionErrorKind::Unrepresentable) if the handle is empty and so has
  /// no allocator to give, and [`AllocError`](crate::ConversionErrorKind::AllocError) if the allocator
  /// refuses the buffer.
  pub fn try_unwrap_into_vec(self) -> Result<StdVec<T, A>, ConversionError<Self>> {
    let this = ManuallyDrop::new(self);
    // SAFETY: `LocalThinVec` initializes heap blocks with `Header<Cell<usize>, A>`, and `this` owns
    // one strong reference. It was passed by value, so nothing else refers to it or borrows from
    // it. After `Ok` it stays in its `ManuallyDrop` and is never used again.
    match unsafe { this.raw.try_unwrap_into_vec::<Cell<usize>>() } {
      Ok(values) => Ok(values),
      Err(refusal) => Err(ConversionError::new(
        ManuallyDrop::into_inner(this),
        refusal,
      )),
    }
  }

  /// Clones the elements into a `std::vec::Vec<T, B>` in `alloc`, and drops this handle. The two
  /// allocators need not be of one type.
  ///
  /// Every element is cloned, also when this handle is the only one:
  /// [`Self::try_unwrap_into_vec`] moves them instead. An empty handle allocates nothing.
  ///
  /// # Panics
  ///
  /// Panics if a `clone` of an element does. The clones made before it, `alloc` and this handle are
  /// dropped. Allocation failure invokes the global allocation error handler.
  pub fn into_vec_in<B: Allocator>(self, alloc: B) -> StdVec<T, B>
  where
    T: Clone,
  {
    let mut values = StdVec::with_capacity_in(self.len(), alloc);
    values.extend_from_slice(self.as_slice());
    values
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
  ($(#[$attr:meta])* $handle:ident, $other:ty, |$value:ident| $view:expr $(, const $n:ident)? $(; $($bound:ident: $trait:path),+)?) => {
    $(#[$attr])*
    impl<T: PartialEq, A: Allocator $(, const $n: usize)? $($(, $bound: $trait)+)?> PartialEq<$other>
      for $handle<T, A>
    {
      #[inline]
      fn eq(&self, other: &$other) -> bool {
        let $value = other;
        self.as_slice() == $view
      }
    }

    $(#[$attr])*
    impl<T: PartialEq, A: Allocator $(, const $n: usize)? $($(, $bound: $trait)+)?>
      PartialEq<$handle<T, A>> for $other
    {
      #[inline]
      fn eq(&self, other: &$handle<T, A>) -> bool {
        let $value = self;
        $view == other.as_slice()
      }
    }

    $(#[$attr])*
    impl<T: PartialOrd, A: Allocator $(, const $n: usize)? $($(, $bound: $trait)+)?>
      PartialOrd<$other> for $handle<T, A>
    {
      #[inline]
      fn partial_cmp(&self, other: &$other) -> Option<Ordering> {
        let $value = other;
        self.as_slice().partial_cmp($view)
      }
    }

    $(#[$attr])*
    impl<T: PartialOrd, A: Allocator $(, const $n: usize)? $($(, $bound: $trait)+)?>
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
      crate::Vec<T, S, A2>,
      |value| value.as_slice();
      S: crate::InlineSize, A2: Allocator
    );
    compare_thin!(
      $(#[$attr])*
      $handle,
      crate::VecMut<T, S, A2>,
      |value| value.as_slice();
      S: crate::InlineSize, A2: Allocator
    );
    compare_thin!(
      #[cfg(any(feature = "std", feature = "alloc"))]
      $handle,
      crate::LocalVec<T, S, A2>,
      |value| value.as_slice();
      S: crate::InlineSize, A2: Allocator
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
        let vec: StdVec<T> = iter.into_iter().collect();
        Self::from(vec)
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

/// Keeps the non-empty thin vector as the owner of a zero-inline [`Vec`](crate::Vec), or returns
/// an empty handle when `thin` is empty.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(packvec_atomic)))]
impl<T: Send + Sync + 'static> From<ThinVec<T>> for crate::Vec<T, typenum::U0> {
  #[inline]
  fn from(thin: ThinVec<T>) -> Self {
    if thin.is_empty() {
      Self::blank()
    } else {
      // A thin vector holds at most `isize::MAX` elements and `U0` is four words wide.
      Self::try_from_owner(thin)
        .unwrap_or_else(|_| unreachable!("a zero-inline handle holds any ThinVec"))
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

/// Keeps the thin vector as the owner of a zero-inline [`LocalVec`](crate::LocalVec), whatever
/// its length.
///
/// The conversion allocates one owner block and copies no element, as `From<LocalThinVec<T>>`
/// for [`LocalVec`](crate::LocalVec) at [`DefaultSize`](crate::DefaultSize) does.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
impl<T: 'static> From<LocalThinVec<T>> for crate::LocalVec<T, typenum::U0> {
  #[inline]
  fn from(thin: LocalThinVec<T>) -> Self {
    // A thin vector holds at most `isize::MAX` elements and `U0` is four words wide.
    Self::try_from_owner(thin)
      .unwrap_or_else(|_| unreachable!("a zero-inline handle holds any LocalThinVec"))
  }
}

#[cfg(test)]
mod tests;
