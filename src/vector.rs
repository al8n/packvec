#[cfg(packvec_atomic)]
use crate::error::ConversionErrorKind;
use crate::{
  InlineSize, Layout, Vec,
  error::{OutOfBounds, TryPutError, TryReserveError},
};
use core::{alloc::Allocator, mem, ops::Range, ptr};
#[cfg(packvec_atomic)]
use std::vec::Vec as StdVec;

impl<T, S: InlineSize> Vec<T, S> {
  /// Creates an empty vector without allocating, for any element type or size.
  pub const fn new() -> Self {
    Self::blank()
  }
}

impl<T, S: InlineSize, A: Allocator> Vec<T, S, A> {
  /// Creates an empty vector over `A` without allocating. It has no heap block, so `alloc` is dropped:
  /// an arena passed by value is gone.
  ///
  /// Explicit arguments apply the defaults, so `Vec::<u8>::new_in(&arena)` asks for the default
  /// allocator and does not compile, as `std::vec::Vec::<u8>::new_in(&arena)` does not. Write
  /// `Bytes::new_in(&arena)` or `Vec::<u8, DefaultSize, _>::new_in(&arena)`.
  pub fn new_in(alloc: A) -> Self {
    drop(alloc);
    Self::blank()
  }

  /// Borrows a static slice, as [`Vec::try_from_static`] does, in a handle over `A`. It has no heap
  /// block, so `alloc` is dropped.
  pub fn try_from_static_in(values: &'static [T], alloc: A) -> Option<Self>
  where
    T: Sync,
  {
    drop(alloc);
    Layout::try_static(values.as_ptr(), values.len()).map(Self::from_layout)
  }

  /// Returns the part of this vector corresponding to `subset`.
  ///
  /// An empty subset is accepted regardless of its pointer and returns a new
  /// empty vector. For nonempty zero-sized elements, the pointer must match
  /// this vector's pointer and the length must fit. Such pointers do not encode
  /// an element offset or reliably distinguish allocations, so the returned
  /// window uses the corresponding prefix.
  ///
  /// # Panics
  ///
  /// Panics if a nonempty subset is outside this vector's current window.
  /// [`Self::try_slice_ref`] returns `None` instead.
  #[track_caller]
  #[allow(
    clippy::needless_return,
    reason = "each target's body ends in a cfg-selected return"
  )]
  pub fn slice_ref(&self, subset: &[T]) -> Self {
    // On x86-64 the external arm ends in words here, and every other arm is
    // one out-of-line call that returns the handle, for the reason `slice`
    // gives.
    #[cfg(target_arch = "x86_64")]
    {
      if !subset.is_empty() && !self.layout.is_inline() {
        return match self.subset_range(subset) {
          // SAFETY: The tag selects external storage, and subset_range
          // returns an ordered subrange of the visible length.
          Some(range) => unsafe { self.slice_shared(range, self.len()) },
          None => subset_outside_vector(),
        };
      }
      return self.slice_ref_other(subset);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
      if subset.is_empty() {
        return Self::blank();
      }
      return match self.subset_range(subset) {
        Some(range) => self.slice(range),
        None => subset_outside_vector(),
      };
    }
  }

  // slice_ref's other arms on x86-64: the other targets' body, out of line.
  #[cfg(target_arch = "x86_64")]
  #[track_caller]
  #[inline(never)]
  fn slice_ref_other(&self, subset: &[T]) -> Self {
    if subset.is_empty() {
      return Self::blank();
    }
    match self.subset_range(subset) {
      Some(range) => self.slice(range),
      None => subset_outside_vector(),
    }
  }

  /// Returns the part of this vector corresponding to `subset`, as
  /// [`Self::slice_ref`] does, or `None` where that method panics: for a
  /// nonempty subset outside this vector's current window.
  #[inline]
  #[allow(
    clippy::needless_return,
    reason = "each target's body ends in a cfg-selected return"
  )]
  pub fn try_slice_ref(&self, subset: &[T]) -> Option<Self> {
    // On x86-64 the twin checks the subset and then takes the panicking form,
    // which can no longer panic, so that its words reach the result as the
    // form's do: no out-of-line arm returns an Option.
    #[cfg(target_arch = "x86_64")]
    {
      if !subset.is_empty() && self.subset_range(subset).is_none() {
        return None;
      }
      return Some(self.slice_ref(subset));
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
      if subset.is_empty() {
        return Some(Self::blank());
      }
      let range = self.subset_range(subset)?;
      return Some(self.slice(range));
    }
  }

  // The range of a nonempty `subset` within the current window.
  #[inline]
  fn subset_range(&self, subset: &[T]) -> Option<Range<usize>> {
    let source = self.as_slice().as_ptr();
    let len = self.len();
    if mem::size_of::<T>() == 0 {
      let fits = ptr::eq(source, subset.as_ptr()) && subset.len() <= len;
      return if fits { Some(0..subset.len()) } else { None };
    }

    let byte_offset = subset.as_ptr().addr().checked_sub(source.addr())?;
    let element_size = mem::size_of::<T>();
    if byte_offset % element_size != 0 {
      return None;
    }
    let start = byte_offset / element_size;
    if start <= len && subset.len() <= len - start {
      Some(start..start + subset.len())
    } else {
      None
    }
  }

  /// Splits at `at`, returning the suffix and retaining the prefix in `self`.
  ///
  /// Static and shared nonempty windows keep their original storage. Inline
  /// windows are copied. Pointers of empty windows are unspecified.
  ///
  /// # Panics
  ///
  /// Panics if `at` exceeds [`Self::len`]. [`Self::try_split_off`] returns an
  /// error instead.
  #[must_use = "consider truncate if the suffix is not needed"]
  #[track_caller]
  pub fn split_off(&mut self, at: usize) -> Self {
    let len = self.len();
    if at > len {
      split_index_out_of_bounds();
    }
    // The arm that ends in words stays here, for the class WORD_SPLIT names,
    // and every other arm is one call that returns the result: a helper with
    // several arms, wrapped once, would take this arm's words apart.
    #[cfg(packvec_atomic)]
    if Self::WORD_SPLIT && at != 0 && at != len && !self.layout.is_inline() {
      // SAFETY: WORD_SPLIT holds, the source is external, `len` is its
      // length, and `0 < at < len`.
      return unsafe { self.split_off_words(at, len) };
    }
    self.split_off_other(at, len)
  }

  /// Splits at `at` as [`Self::split_off`] does, returning the suffix and
  /// retaining the prefix in `self`.
  ///
  /// # Errors
  ///
  /// Returns [`OutOfBounds`] if `at` exceeds [`Self::len`], and leaves `self`
  /// unchanged.
  pub fn try_split_off(&mut self, at: usize) -> Result<Self, OutOfBounds> {
    let len = self.len();
    if at > len {
      return Err(OutOfBounds::new(at, len));
    }
    #[cfg(packvec_atomic)]
    if Self::WORD_SPLIT && at != 0 && at != len && !self.layout.is_inline() {
      // SAFETY: WORD_SPLIT holds, the source is external, `len` is its
      // length, and `0 < at < len`.
      return Ok(unsafe { self.split_off_words(at, len) });
    }
    self.try_split_off_other(at, len)
  }

  // split_off's other arms, one wrapper per form, each returning its form's
  // own result.
  #[inline(never)]
  fn split_off_other(&mut self, at: usize, len: usize) -> Self {
    self.split_off_within(at, len)
  }

  #[inline(never)]
  fn try_split_off_other(&mut self, at: usize, len: usize) -> Result<Self, OutOfBounds> {
    Ok(self.split_off_within(at, len))
  }

  // `len` is the current length, and `at` is at most `len`.
  #[inline]
  fn split_off_within(&mut self, at: usize, len: usize) -> Self {
    if at == len {
      return Self::blank();
    }
    if at == 0 {
      return mem::replace(self, Self::blank());
    }

    let suffix = self.slice(at..);
    self.truncate(at);
    suffix
  }

  /// Splits at `at`, returning the prefix and retaining the suffix in `self`.
  ///
  /// Static and shared nonempty windows keep their original storage. Inline
  /// windows are copied. Pointers of empty windows are unspecified.
  ///
  /// # Panics
  ///
  /// Panics if `at` exceeds [`Self::len`]. [`Self::try_split_to`] returns an
  /// error instead.
  #[must_use = "consider advance if the prefix is not needed"]
  #[track_caller]
  pub fn split_to(&mut self, at: usize) -> Self {
    let len = self.len();
    if at > len {
      split_index_out_of_bounds();
    }
    self.split_to_within(at, len)
  }

  /// Splits at `at` as [`Self::split_to`] does, returning the prefix and
  /// retaining the suffix in `self`.
  ///
  /// # Errors
  ///
  /// Returns [`OutOfBounds`] if `at` exceeds [`Self::len`], and leaves `self`
  /// unchanged.
  pub fn try_split_to(&mut self, at: usize) -> Result<Self, OutOfBounds> {
    let len = self.len();
    if at > len {
      return Err(OutOfBounds::new(at, len));
    }
    Ok(self.split_to_within(at, len))
  }

  // `len` is the current length, and `at` is at most `len`.
  #[inline]
  fn split_to_within(&mut self, at: usize, len: usize) -> Self {
    if at == len {
      return mem::replace(self, Self::blank());
    }
    if at == 0 {
      return Self::blank();
    }

    // On x86-64 `slice` splits its arms; this core keeps the other targets'
    // body, which it was measured with.
    #[cfg(target_arch = "x86_64")]
    let prefix = self.slice_whole(..at);
    #[cfg(not(target_arch = "x86_64"))]
    let prefix = self.slice(..at);
    self.advance(at);
    prefix
  }

  /// Shortens the vector to `len` elements, keeping its prefix.
  ///
  /// A length greater than the current length has no effect. Truncating to
  /// zero releases this handle's ownership of the original storage.
  pub fn truncate(&mut self, len: usize) {
    if self.layout.is_inline() {
      self.layout.truncate_inline(len);
    } else if len == 0 {
      *self = Self::blank();
    } else if len < self.len() {
      self.truncate_shared(len);
    }
  }

  /// Removes every element, releasing this handle's original storage.
  pub fn clear(&mut self) {
    self.truncate(0);
  }
}

impl<T, S: InlineSize> Vec<T, S> {
  /// Copies elements into a new vector.
  ///
  /// Elements are stored inline if they fit. When shared ownership is
  /// available through native atomics or `extra-platforms`, larger inputs use
  /// shared storage when the handle is large enough to hold it.
  ///
  /// # Panics
  ///
  /// Panics when the input does not fit inline and shared storage is
  /// unavailable, the handle is too small, or the length exceeds
  /// `isize::MAX`. [`Self::try_copy_from_slice`] returns an error instead.
  #[cfg(packvec_atomic)]
  #[track_caller]
  pub fn copy_from_slice(values: &[T]) -> Self
  where
    T: Copy + Send + Sync,
  {
    match Self::copy_slice(values) {
      Some(copy) => copy,
      None => slice_does_not_fit(),
    }
  }

  /// Copies elements into a new inline vector.
  ///
  /// # Panics
  ///
  /// Panics when the input does not fit inline. [`Self::try_copy_from_slice`]
  /// returns an error instead.
  #[cfg(not(packvec_atomic))]
  #[track_caller]
  pub fn copy_from_slice(values: &[T]) -> Self
  where
    T: Copy,
  {
    match Self::try_from_slice(values) {
      Some(copy) => copy,
      None => slice_does_not_fit(),
    }
  }

  /// Copies elements inline when possible, or into shared storage when needed.
  ///
  /// Shared copies use the vector limits of [`Self::try_from_vec`].
  ///
  /// # Errors
  ///
  /// Returns [`TryPutError`] where [`Self::copy_from_slice`] panics: when
  /// neither the inline payload nor a vector can represent the input. Its
  /// `available` is the longest input that this handle accepts.
  #[cfg(packvec_atomic)]
  pub fn try_copy_from_slice(values: &[T]) -> Result<Self, TryPutError>
  where
    T: Copy + Send + Sync,
  {
    Self::copy_slice(values).ok_or_else(|| Self::copy_error(values.len()))
  }

  /// Copies elements inline.
  ///
  /// # Errors
  ///
  /// Returns [`TryPutError`] where [`Self::copy_from_slice`] panics: when the
  /// input does not fit inline. Its `available` is the inline capacity.
  #[cfg(not(packvec_atomic))]
  pub fn try_copy_from_slice(values: &[T]) -> Result<Self, TryPutError>
  where
    T: Copy,
  {
    Self::try_from_slice(values).ok_or_else(|| Self::copy_error(values.len()))
  }

  // The copy that both forms share. `None` where neither the inline payload
  // nor a vector can represent the input.
  #[cfg(packvec_atomic)]
  #[inline]
  fn copy_slice(values: &[T]) -> Option<Self>
  where
    T: Copy + Send + Sync,
  {
    if let Some(inline) = Self::try_from_slice(values) {
      return Some(inline);
    }
    if values.len() > isize::MAX as usize
      || (S::HANDLE_BYTES < 3 * mem::size_of::<usize>()
        && !Layout::<T, S>::fits_two_word_vec(values.len()))
    {
      return None;
    }
    match Self::try_from_vec(values.to_vec()) {
      Ok(copy) => Some(copy),
      Err(error) => {
        drop(error.unfit());
        None
      }
    }
  }

  // The error for a copy of `requested` elements that does not fit.
  #[cold]
  fn copy_error(requested: usize) -> TryPutError {
    TryPutError {
      requested,
      available: Self::copy_limit(),
    }
  }

  // The longest input that `copy_from_slice` accepts for this handle.
  pub(crate) fn copy_limit() -> usize {
    #[cfg(packvec_atomic)]
    {
      if S::HANDLE_BYTES >= 3 * mem::size_of::<usize>() {
        return isize::MAX as usize;
      }
      if Layout::<T, S>::fits_two_word_vec(0) {
        return Layout::<T, S>::TWO_WORD_MAX_LEN;
      }
    }
    Self::INLINE_CAPACITY
  }

  /// Copies elements into a new vector, as [`Self::copy_from_slice`] does.
  /// [`Self::try_from_slice`] copies inline only.
  ///
  /// # Panics
  ///
  /// Panics where [`Self::copy_from_slice`] panics.
  /// [`Self::try_copy_from_slice`] returns an error instead.
  #[cfg(packvec_atomic)]
  #[inline]
  #[track_caller]
  pub fn from_slice(values: &[T]) -> Self
  where
    T: Copy + Send + Sync,
  {
    Self::copy_from_slice(values)
  }

  /// Copies elements into a new inline vector, as [`Self::copy_from_slice`]
  /// does.
  ///
  /// # Panics
  ///
  /// Panics where [`Self::copy_from_slice`] panics.
  /// [`Self::try_copy_from_slice`] returns an error instead.
  #[cfg(not(packvec_atomic))]
  #[inline]
  #[track_caller]
  pub fn from_slice(values: &[T]) -> Self
  where
    T: Copy,
  {
    Self::copy_from_slice(values)
  }
}

impl<T, A: Allocator> Vec<T, crate::DefaultSize, A> {
  /// Borrows a static slice, as [`Vec::from_static`] does, in a handle over `A`. It has no heap block,
  /// so `alloc` is dropped.
  ///
  /// # Panics
  ///
  /// Panics where [`Vec::from_static`] does.
  #[track_caller]
  pub fn from_static_in(values: &'static [T], alloc: A) -> Self
  where
    T: Sync,
  {
    Self::try_from_static_in(values, alloc).expect("static slice length exceeds isize::MAX")
  }
}

#[cfg(packvec_atomic)]
impl<T: Copy + Send + Sync, S: InlineSize, A: Allocator> Vec<T, S, A> {
  /// Copies `values` into a handle over `A`, inline where they fit, and `alloc` is then dropped.
  ///
  /// A longer slice is copied into memory from `alloc`, by one request that leaves room for the block
  /// that clones share. So no clone, slice or trim of the handle asks for memory again.
  ///
  /// # Panics
  ///
  /// Panics if the handle cannot hold the slice, as [`Vec::copy_from_slice`] does. Refused memory
  /// ends the process. [`Self::try_copy_from_slice_in`] returns an error in both cases.
  #[track_caller]
  pub fn copy_from_slice_in(values: &[T], alloc: A) -> Self {
    match Self::copy_with_room(values, alloc) {
      Ok(copy) => copy,
      Err(TryReserveError::Bounded(_)) => slice_does_not_fit(),
      Err(TryReserveError::CapacityOverflow) => panic!("capacity overflow"),
      Err(TryReserveError::AllocError) => {
        let layout = Self::copy_layout(values.len()).expect("the layout was asked for");
        std::alloc::handle_alloc_error(layout)
      }
    }
  }

  /// Copies `values` into a handle over `A`, as [`Self::copy_from_slice_in`] does.
  ///
  /// # Errors
  ///
  /// Returns [`TryReserveError::Bounded`] if the handle cannot hold the slice,
  /// [`TryReserveError::CapacityOverflow`] if the copy and its block would exceed `isize::MAX` bytes,
  /// and [`TryReserveError::AllocError`] if the allocator refuses the memory. The plain form's error
  /// cannot say the last.
  ///
  /// The error drops `alloc`. To keep an arena, pass `&arena`.
  pub fn try_copy_from_slice_in(values: &[T], alloc: A) -> Result<Self, TryReserveError> {
    Self::copy_with_room(values, alloc)
  }

  // What a copy past the inline capacity asks for. A zero-sized element has no buffer to hold the
  // block, which is then the one request.
  fn copy_layout(len: usize) -> Option<core::alloc::Layout> {
    if mem::size_of::<T>() == 0 {
      return Some(crate::layout::header_layout::<T, A>());
    }
    let capacity = len.checked_add(crate::layout::header_room::<T, A>())?;
    core::alloc::Layout::array::<T>(capacity).ok()
  }

  fn copy_with_room(values: &[T], alloc: A) -> Result<Self, TryReserveError> {
    if let Some(layout) = Layout::try_inline(values) {
      return Ok(Self::from_layout(layout));
    }
    let len = values.len();
    if len > <Vec<T, S>>::copy_limit() {
      return Err(<Vec<T, S>>::copy_error(len).into());
    }
    let mut copy = StdVec::new_in(alloc);
    if mem::size_of::<T>() != 0 {
      let layout = Self::copy_layout(len).ok_or(TryReserveError::CapacityOverflow)?;
      copy
        .try_reserve_exact(layout.size() / mem::size_of::<T>())
        .map_err(|_| TryReserveError::AllocError)?;
    }
    copy.extend_from_slice(values);
    // The block goes into the room that was left for it, so only a zero-sized element's is refused.
    Self::try_from_shared_vec(copy).map_err(|error| match error.kind() {
      ConversionErrorKind::AllocError => TryReserveError::AllocError,
      _ => <Vec<T, S>>::copy_error(len).into(),
    })
  }
}

#[cfg(not(packvec_atomic))]
impl<T: Copy, S: InlineSize, A: Allocator> Vec<T, S, A> {
  /// Copies `values` inline, in a handle over `A`. It has no heap block, so `alloc` is dropped.
  ///
  /// # Panics
  ///
  /// Panics if the slice exceeds the inline capacity: a build without shared ownership has no other
  /// storage for it. [`Self::try_copy_from_slice_in`] returns an error instead.
  #[track_caller]
  pub fn copy_from_slice_in(values: &[T], alloc: A) -> Self {
    match Self::try_copy_from_slice_in(values, alloc) {
      Ok(copy) => copy,
      Err(_) => slice_does_not_fit(),
    }
  }

  /// Copies `values` inline, as [`Self::copy_from_slice_in`] does.
  ///
  /// # Errors
  ///
  /// Returns [`TryReserveError::Bounded`] if the slice exceeds the inline capacity.
  pub fn try_copy_from_slice_in(values: &[T], alloc: A) -> Result<Self, TryReserveError> {
    drop(alloc);
    match Layout::try_inline(values) {
      Some(layout) => Ok(Self::from_layout(layout)),
      None => Err(<Vec<T, S>>::copy_error(values.len()).into()),
    }
  }
}

impl<T, S: InlineSize> Default for Vec<T, S> {
  fn default() -> Self {
    Self::blank()
  }
}

#[cold]
#[inline(never)]
#[track_caller]
fn subset_outside_vector() -> ! {
  panic!("subset is outside this vector")
}

#[cold]
#[inline(never)]
#[track_caller]
fn split_index_out_of_bounds() -> ! {
  panic!("split index out of bounds")
}

#[cold]
#[inline(never)]
#[track_caller]
fn slice_does_not_fit() -> ! {
  panic!("slice does not fit this handle")
}
