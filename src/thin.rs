#[cfg(all(packvec_atomic, not(feature = "extra-platforms")))]
use core::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
#[cfg(packvec_atomic)]
use core::{alloc::Layout as AllocLayout, mem::ManuallyDrop, num::NonZeroUsize};
use core::{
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
#[cfg(all(packvec_atomic, feature = "extra-platforms"))]
use portable_atomic::{AtomicUsize, Ordering as AtomicOrdering};
#[cfg(packvec_atomic)]
use std::boxed::Box;
#[cfg(any(feature = "std", feature = "alloc"))]
use std::vec::Vec as StdVec;

#[cfg(packvec_atomic)]
use crate::error::TryReserveError;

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

#[cfg(packvec_atomic)]
#[repr(C)]
struct Header {
  count: AtomicUsize,
  len: usize,
}

#[cfg(packvec_atomic)]
const _: () = {
  assert!(align_of::<Header>() >= 2);
};

/// Byte offset from the start of a heap block to the first `T` element.
#[cfg(packvec_atomic)]
const fn data_offset<T>() -> usize {
  let header_size = size_of::<Header>();
  let align = align_of::<T>();
  (header_size + align - 1) & !(align - 1)
}

#[cfg(packvec_atomic)]
const fn max_block_elements<T>() -> usize {
  let max_align = if align_of::<T>() > align_of::<Header>() {
    align_of::<T>()
  } else {
    align_of::<Header>()
  };
  let max_bytes = (isize::MAX as usize) & !(max_align - 1);
  let offset = data_offset::<T>();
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

#[cfg(packvec_atomic)]
fn block_layout<T>(len: usize) -> Result<AllocLayout, TryReserveError> {
  if len == 0 || len > isize::MAX as usize {
    return Err(TryReserveError::CapacityOverflow);
  }
  let header = AllocLayout::new::<Header>();
  let elements = AllocLayout::array::<T>(len).map_err(|_| TryReserveError::CapacityOverflow)?;
  let (combined, offset) = header
    .extend(elements)
    .map_err(|_| TryReserveError::CapacityOverflow)?;
  debug_assert_eq!(offset, data_offset::<T>());
  let layout = combined.pad_to_align();
  if layout.size() > isize::MAX as usize {
    return Err(TryReserveError::CapacityOverflow);
  }
  Ok(layout)
}

#[cfg(packvec_atomic)]
fn try_alloc_block<T>(len: usize) -> Result<(NonNull<u8>, AllocLayout), TryReserveError> {
  let layout = block_layout::<T>(len)?;
  debug_assert!(layout.size() > 0);
  // SAFETY: `layout.size()` is nonzero (at least `size_of::<Header>()`).
  let raw = unsafe { std::alloc::alloc(layout) };
  let ptr = NonNull::new(raw).ok_or(TryReserveError::AllocError)?;
  debug_assert_ne!(ptr.addr(), NonZeroUsize::MIN);
  Ok((ptr, layout))
}

#[cfg(packvec_atomic)]
#[cold]
#[inline(never)]
#[track_caller]
fn allocation_failed<T>(len: usize, error: TryReserveError) -> ! {
  match error {
    TryReserveError::CapacityOverflow => panic!("capacity overflow"),
    TryReserveError::AllocError => {
      let layout = block_layout::<T>(len).expect("allocation layout was already validated");
      std::alloc::handle_alloc_error(layout);
    }
    TryReserveError::Bounded(_) => unreachable!("ThinVec has no bounded inline capacity"),
  }
}

#[cfg(packvec_atomic)]
#[cold]
#[inline(never)]
extern "C" fn refcount_overflow() -> ! {
  #[cfg(feature = "std")]
  std::process::abort();
  // A panic cannot unwind across this ABI, including in alloc-only builds.
  #[cfg(not(feature = "std"))]
  panic!("thin vector reference count overflow")
}

#[cfg(packvec_atomic)]
struct DeallocGuard {
  ptr: NonNull<u8>,
  layout: AllocLayout,
}

#[cfg(packvec_atomic)]
impl Drop for DeallocGuard {
  #[inline]
  fn drop(&mut self) {
    // SAFETY: `self.ptr` was allocated with `self.layout` (`size > 0`) and no
    // other handle or reference can access the allocation.
    unsafe { std::alloc::dealloc(self.ptr.as_ptr(), self.layout) };
  }
}

#[cfg(packvec_atomic)]
struct InitGuard<T> {
  ptr: NonNull<u8>,
  layout: AllocLayout,
  data: *mut T,
  written: usize,
}

#[cfg(packvec_atomic)]
impl<T> InitGuard<T> {
  fn new(len: usize) -> Result<Self, TryReserveError> {
    debug_assert!(len > 0);
    let (ptr, layout) = try_alloc_block::<T>(len)?;
    // SAFETY: `data_offset::<T>()` lies within the allocated block (or at its end for ZSTs).
    let data = unsafe { ptr.as_ptr().byte_add(data_offset::<T>()).cast::<T>() };
    Ok(Self {
      ptr,
      layout,
      data,
      written: 0,
    })
  }

  /// # Safety
  ///
  /// `self.written` must be strictly less than the element count `self.layout` was allocated for.
  #[inline]
  unsafe fn push(&mut self, value: T) {
    // SAFETY: Caller guarantees `self.written < len`, so `self.data.add(self.written)`
    // points to an aligned, uninitialized slot within the allocated block.
    unsafe {
      self.data.add(self.written).write(value);
    }
    self.written += 1;
  }

  #[inline]
  fn finish(self) -> ThinVec<T> {
    let this = ManuallyDrop::new(self);
    // SAFETY: `this.ptr` is aligned to `max(align_of::<Header>(), align_of::<T>())`,
    // so offset 0 is properly aligned for `Header` and disjoint from `data[..this.written]`.
    unsafe {
      this.ptr.as_ptr().cast::<Header>().write(Header {
        count: AtomicUsize::new(1),
        len: this.written,
      });
    }
    ThinVec {
      ptr: this.ptr.cast(),
      _marker: PhantomData,
    }
  }
}

#[cfg(packvec_atomic)]
impl<T> Drop for InitGuard<T> {
  fn drop(&mut self) {
    let _dealloc = DeallocGuard {
      ptr: self.ptr,
      layout: self.layout,
    };
    let slice = ptr::slice_from_raw_parts_mut(self.data, self.written);
    // SAFETY: `self.data[..self.written]` are initialized `T` values, and `_dealloc`
    // frees the heap block even if a `T::drop` unwinds.
    unsafe { ptr::drop_in_place(slice) };
  }
}

/// A compact, reference-counted, immutable slice backed by a single-word thin pointer.
///
/// - Occupies a single pointer word (`size_of::<ThinVec<T>>() == size_of::<usize>()`).
/// - Preserves null-pointer niche optimization (`size_of::<Option<ThinVec<T>>>() == size_of::<usize>()`).
/// - Represents empty slices with zero heap allocation and zero atomic operations.
/// - Stores the reference count, length, and elements in a single heap allocation when non-empty,
///   supporting arbitrary element types including non-`Copy`, zero-sized, and over-aligned types.
/// - Cloning a non-empty handle is `O(1)` (an atomic reference-count increment).
///
/// Heap-allocating constructors require `alloc` or `std` with pointer-width atomics or the
/// `extra-platforms` feature. Empty handles work with only `core`.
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
pub struct ThinVec<T> {
  ptr: NonNull<()>,
  _marker: PhantomData<T>,
}

// SAFETY: Matches `alloc::sync::Arc<[T]>`:
// - `Send`: moving a `ThinVec<T>` across threads may drop `T` on another thread and share
//   reads with clones on other threads, requiring `T: Send + Sync`.
// - `Sync`: sharing `&ThinVec<T>` allows cloning to another thread and reading `&[T]`
//   concurrently, requiring `T: Send + Sync`.
unsafe impl<T: Send + Sync> Send for ThinVec<T> {}
unsafe impl<T: Send + Sync> Sync for ThinVec<T> {}

impl<T: RefUnwindSafe> UnwindSafe for ThinVec<T> {}
impl<T: RefUnwindSafe> RefUnwindSafe for ThinVec<T> {}
impl<T> Unpin for ThinVec<T> {}

impl<T> ThinVec<T> {
  /// Creates an empty `ThinVec` without allocating.
  #[inline]
  pub const fn empty() -> Self {
    Self {
      ptr: EMPTY_SENTINEL,
      _marker: PhantomData,
    }
  }

  /// Creates an empty `ThinVec` without allocating, identical to [`Self::empty`].
  #[inline]
  pub const fn new() -> Self {
    Self::empty()
  }

  /// Returns `true` if the slice contains no elements.
  ///
  /// Does not dereference any heap allocation.
  #[inline]
  pub fn is_empty(&self) -> bool {
    #[cfg(packvec_atomic)]
    {
      self.ptr.addr() == NonZeroUsize::MIN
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
      if self.is_empty() {
        return &[];
      }
      // SAFETY: `self.ptr` points to an initialized live heap block owned by `self`.
      // `Header::len` is immutable after construction, and `data_offset::<T>()` points
      // to `len` initialized `T` elements valid for at least the lifetime of `&self`.
      unsafe {
        let len = (*self.ptr.as_ptr().cast::<Header>()).len;
        let data = self.ptr.as_ptr().byte_add(data_offset::<T>()).cast::<T>();
        slice::from_raw_parts(data, len)
      }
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
      if self.is_empty() {
        0
      } else {
        // SAFETY: `self.ptr` points to an initialized live `Header`.
        unsafe { (*self.ptr.as_ptr().cast::<Header>()).len }
      }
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
    core::mem::take(self)
  }

  /// Returns the number of strong references to the backing allocation, or `0` for an empty slice.
  #[inline]
  pub fn strong_count(&self) -> usize {
    #[cfg(packvec_atomic)]
    {
      if self.is_empty() {
        0
      } else {
        // SAFETY: `self.ptr` points to a live `Header` pinned by `self`.
        unsafe {
          (*self.ptr.as_ptr().cast::<Header>())
            .count
            .load(AtomicOrdering::Acquire)
        }
      }
    }
    #[cfg(not(packvec_atomic))]
    {
      0
    }
  }

  /// Returns `true` if two `ThinVec` handles point to the same allocation (or are both empty).
  #[inline]
  pub fn ptr_eq(this: &Self, other: &Self) -> bool {
    ptr::eq(this.ptr.as_ptr(), other.ptr.as_ptr())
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
    let len = values.len();
    if len == 0 {
      return Ok(Self::empty());
    }
    let mut guard = InitGuard::<T>::new(len)?;
    for value in values {
      // SAFETY: `values` has `len` elements, so `guard.written < len`.
      unsafe { guard.push(value.clone()) };
    }
    Ok(guard.finish())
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
    match Self::try_from_slice(values) {
      Ok(thin) => thin,
      Err(error) => allocation_failed::<T>(values.len(), error),
    }
  }

  fn try_from_exact_iter_len<I>(mut iter: I, len: usize) -> Result<Self, TryReserveError>
  where
    I: ExactSizeIterator<Item = T>,
  {
    if len == 0 {
      return Ok(Self::empty());
    }
    let mut guard = InitGuard::<T>::new(len)?;
    for _ in 0..len {
      let Some(item) = iter.next() else {
        drop(guard);
        panic!("ExactSizeIterator yielded fewer elements than reported");
      };
      // SAFETY: Loop runs at most `len` times, so `guard.written < len`.
      unsafe { guard.push(item) };
    }
    Ok(guard.finish())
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
  /// Panics if a misbehaving `ExactSizeIterator` yields fewer elements than it reported.
  pub fn try_from_exact_iter<I>(iter: I) -> Result<Self, TryReserveError>
  where
    I: IntoIterator<Item = T>,
    I::IntoIter: ExactSizeIterator,
  {
    let iter = iter.into_iter();
    let len = iter.len();
    Self::try_from_exact_iter_len(iter, len)
  }

  /// Creates a `ThinVec` from an exact-size iterator.
  ///
  /// Does not allocate when `iter.len() == 0`.
  ///
  /// # Panics
  ///
  /// Panics if the block layout overflows `isize::MAX` or if a misbehaving `ExactSizeIterator`
  /// yields fewer elements than it reported. Allocation failure invokes the global allocation
  /// error handler. [`Self::try_from_exact_iter`] returns capacity and allocation errors instead.
  #[track_caller]
  pub fn from_exact_iter<I>(iter: I) -> Self
  where
    I: IntoIterator<Item = T>,
    I::IntoIter: ExactSizeIterator,
  {
    let iter = iter.into_iter();
    let len = iter.len();
    match Self::try_from_exact_iter_len(iter, len) {
      Ok(thin) => thin,
      Err(error) => allocation_failed::<T>(len, error),
    }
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
    let mut iter = iter.into_iter();
    let Some(first) = iter.next() else {
      return Ok(Self::empty());
    };
    let (lower, _) = iter.size_hint();
    let min_total = lower
      .checked_add(1)
      .ok_or(TryReserveError::CapacityOverflow)?;
    let _ = block_layout::<T>(min_total)?;

    let max_len = max_block_elements::<T>();
    let mut vec = StdVec::new();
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
    Self::try_from_vec(vec)
  }

  /// Moves the elements of a `std::vec::Vec<T>` into a tightly packed `ThinVec<T>`.
  ///
  /// Returns an empty handle without allocating when `values` is empty (freeing any spare
  /// capacity held by `values`).
  ///
  /// # Errors
  ///
  /// Returns [`TryReserveError::CapacityOverflow`] if the block layout exceeds `isize::MAX`
  /// bytes or `values.len() > isize::MAX`, or [`TryReserveError::AllocError`] if allocation
  /// fails.
  pub fn try_from_vec(mut values: StdVec<T>) -> Result<Self, TryReserveError> {
    let len = values.len();
    if len == 0 {
      return Ok(Self::empty());
    }
    let (ptr, _layout) = try_alloc_block::<T>(len)?;
    // SAFETY: `ptr` is aligned for `Header` at offset 0 and for `[T; len]` at
    // `data_offset::<T>()`. `values.as_ptr()` and `data` are disjoint, and `set_len(0)`
    // transfers ownership of all `len` elements without double-dropping them.
    unsafe {
      ptr.as_ptr().cast::<Header>().write(Header {
        count: AtomicUsize::new(1),
        len,
      });
      let data = ptr.as_ptr().byte_add(data_offset::<T>()).cast::<T>();
      ptr::copy_nonoverlapping(values.as_ptr(), data, len);
      values.set_len(0);
    }
    Ok(Self {
      ptr: ptr.cast(),
      _marker: PhantomData,
    })
  }

  /// Moves the elements of a `Box<[T]>` into a tightly packed `ThinVec<T>`.
  ///
  /// Returns an empty handle without allocating when `values` is empty.
  ///
  /// # Errors
  ///
  /// Returns [`TryReserveError::CapacityOverflow`] if the block layout exceeds `isize::MAX`
  /// bytes or `values.len() > isize::MAX`, or [`TryReserveError::AllocError`] if allocation
  /// fails.
  #[inline]
  pub fn try_from_boxed_slice(values: Box<[T]>) -> Result<Self, TryReserveError> {
    Self::try_from_vec(values.into_vec())
  }
}

impl<T> Default for ThinVec<T> {
  #[inline]
  fn default() -> Self {
    Self::empty()
  }
}

impl<T> Clone for ThinVec<T> {
  #[inline]
  fn clone(&self) -> Self {
    #[cfg(packvec_atomic)]
    {
      if self.is_empty() {
        return Self::empty();
      }
      // SAFETY: `self.ptr` points to a live initialized `Header` owned by `self`.
      let count = unsafe { &(*self.ptr.as_ptr().cast::<Header>()).count };
      let old = count.fetch_add(1, AtomicOrdering::Relaxed);
      if old > isize::MAX as usize {
        refcount_overflow();
      }
      Self {
        ptr: self.ptr,
        _marker: PhantomData,
      }
    }
    #[cfg(not(packvec_atomic))]
    {
      Self::empty()
    }
  }
}

#[cfg(packvec_atomic)]
impl<T> Drop for ThinVec<T> {
  #[inline]
  fn drop(&mut self) {
    if self.is_empty() {
      return;
    }
    let ptr = self.ptr;
    let is_last = {
      // SAFETY: `self` owns one strong reference to the live `Header` at `ptr`.
      let count = unsafe { &(*ptr.as_ptr().cast::<Header>()).count };
      if count.fetch_sub(1, AtomicOrdering::Release) != 1 {
        false
      } else {
        // Expose the acquire synchronization to tools such as ThreadSanitizer.
        count.load(AtomicOrdering::Acquire);
        true
      }
    };
    if !is_last {
      return;
    }
    // SAFETY: This was the last strong reference. No other thread or handle can access the
    // block, `len` is valid for the allocated layout, and `_dealloc` frees the block even if
    // dropping an element unwinds.
    unsafe {
      let len = (*ptr.as_ptr().cast::<Header>()).len;
      let layout = block_layout::<T>(len).expect("allocated block layout is valid");
      let _dealloc = DeallocGuard {
        ptr: ptr.cast::<u8>(),
        layout,
      };
      let data = ptr.as_ptr().byte_add(data_offset::<T>()).cast::<T>();
      let slice = ptr::slice_from_raw_parts_mut(data, len);
      ptr::drop_in_place(slice);
    }
  }
}

impl<T> Deref for ThinVec<T> {
  type Target = [T];

  #[inline]
  fn deref(&self) -> &[T] {
    self.as_slice()
  }
}

impl<T> AsRef<[T]> for ThinVec<T> {
  #[inline]
  fn as_ref(&self) -> &[T] {
    self.as_slice()
  }
}

impl<T> Borrow<[T]> for ThinVec<T> {
  #[inline]
  fn borrow(&self) -> &[T] {
    self.as_slice()
  }
}

impl<T, I> Index<I> for ThinVec<T>
where
  [T]: Index<I>,
{
  type Output = <[T] as Index<I>>::Output;

  #[inline]
  fn index(&self, index: I) -> &Self::Output {
    &self.as_slice()[index]
  }
}

impl<'a, T> IntoIterator for &'a ThinVec<T> {
  type Item = &'a T;
  type IntoIter = slice::Iter<'a, T>;

  #[inline]
  fn into_iter(self) -> Self::IntoIter {
    self.iter()
  }
}

/// Formats the elements as a list, as `[T]` does.
impl<T: fmt::Debug> fmt::Debug for ThinVec<T> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Debug::fmt(self.as_slice(), f)
  }
}

impl<T: PartialEq> PartialEq for ThinVec<T> {
  #[inline]
  fn eq(&self, other: &Self) -> bool {
    self.as_slice() == other.as_slice()
  }
}

impl<T: Eq> Eq for ThinVec<T> {}

impl<T: PartialOrd> PartialOrd for ThinVec<T> {
  #[inline]
  fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
    self.as_slice().partial_cmp(other.as_slice())
  }
}

impl<T: Ord> Ord for ThinVec<T> {
  #[inline]
  fn cmp(&self, other: &Self) -> Ordering {
    self.as_slice().cmp(other.as_slice())
  }
}

impl<T: Hash> Hash for ThinVec<T> {
  #[inline]
  fn hash<H: Hasher>(&self, state: &mut H) {
    self.as_slice().hash(state);
  }
}

macro_rules! compare_thin {
  ($(#[$attr:meta])* $other:ty, |$value:ident| $view:expr $(, const $n:ident)? $(; $bound:ident: $trait:path)?) => {
    $(#[$attr])*
    impl<T: PartialEq $(, const $n: usize)? $(, $bound: $trait)?> PartialEq<$other> for ThinVec<T> {
      #[inline]
      fn eq(&self, other: &$other) -> bool {
        let $value = other;
        self.as_slice() == $view
      }
    }

    $(#[$attr])*
    impl<T: PartialEq $(, const $n: usize)? $(, $bound: $trait)?> PartialEq<ThinVec<T>> for $other {
      #[inline]
      fn eq(&self, other: &ThinVec<T>) -> bool {
        let $value = self;
        $view == other.as_slice()
      }
    }

    $(#[$attr])*
    impl<T: PartialOrd $(, const $n: usize)? $(, $bound: $trait)?> PartialOrd<$other> for ThinVec<T> {
      #[inline]
      fn partial_cmp(&self, other: &$other) -> Option<Ordering> {
        let $value = other;
        self.as_slice().partial_cmp($view)
      }
    }

    $(#[$attr])*
    impl<T: PartialOrd $(, const $n: usize)? $(, $bound: $trait)?> PartialOrd<ThinVec<T>> for $other {
      #[inline]
      fn partial_cmp(&self, other: &ThinVec<T>) -> Option<Ordering> {
        let $value = self;
        $view.partial_cmp(other.as_slice())
      }
    }
  };
}

compare_thin!([T], |value| value);
compare_thin!(&[T], |value| *value);
compare_thin!([T; N], |value| value.as_slice(), const N);
compare_thin!(
  #[cfg(any(feature = "std", feature = "alloc"))]
  StdVec<T>,
  |value| value.as_slice()
);
compare_thin!(
  crate::Vec<T, S>,
  |value| value.as_slice();
  S: crate::InlineSize
);
compare_thin!(
  crate::VecMut<T, S>,
  |value| value.as_slice();
  S: crate::InlineSize
);

#[cfg(packvec_atomic)]
impl<T> From<StdVec<T>> for ThinVec<T> {
  #[inline]
  #[track_caller]
  fn from(values: StdVec<T>) -> Self {
    let len = values.len();
    match Self::try_from_vec(values) {
      Ok(thin) => thin,
      Err(error) => allocation_failed::<T>(len, error),
    }
  }
}

#[cfg(packvec_atomic)]
impl<T> From<Box<[T]>> for ThinVec<T> {
  #[inline]
  #[track_caller]
  fn from(values: Box<[T]>) -> Self {
    Self::from(values.into_vec())
  }
}

#[cfg(packvec_atomic)]
impl<T: Clone> From<&[T]> for ThinVec<T> {
  #[inline]
  #[track_caller]
  fn from(values: &[T]) -> Self {
    Self::from_slice(values)
  }
}

#[cfg(packvec_atomic)]
impl<T, const N: usize> From<[T; N]> for ThinVec<T> {
  #[inline]
  #[track_caller]
  fn from(array: [T; N]) -> Self {
    Self::from_exact_iter(array)
  }
}

#[cfg(packvec_atomic)]
impl<T> FromIterator<T> for ThinVec<T> {
  #[inline]
  #[track_caller]
  fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
    let vec: StdVec<T> = iter.into_iter().collect();
    Self::from(vec)
  }
}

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

#[cfg(test)]
mod tests;
