use core::{
  alloc::Allocator,
  borrow::{Borrow, BorrowMut},
  cmp::Ordering,
  fmt,
  hash::{Hash, Hasher},
  ops::{Deref, DerefMut, Index, IndexMut, RangeBounds},
  slice::SliceIndex,
  str::FromStr,
};

#[cfg(any(feature = "std", feature = "alloc"))]
use std::{borrow::Cow, boxed::Box, rc::Rc, string::String, vec::Vec as StdVec};

use super::{
  bytes::Utf8Vec,
  drain::Utf8Drain,
  traits::{Utf8Buf, Utf8BufMut, sealed},
};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::layout::class;
use crate::{
  AssocInlineSize, ByteEditError, DefaultSize, InlineSize, OutOfBounds, TryPutError,
  TryReserveError, VecMut, WritableSize,
  error::{
    ConversionError, FromBytesError, FromUtf8Error, InvalidCharBoundary, Utf8EditError,
    Utf8FormatError, Utf8IndexError,
  },
  layout::DefaultAlloc,
};

/// A mutable UTF-8 validated string buffer with inline storage and optional heap
/// growth.
///
/// The handle is `S` bytes and its allocator `A`, which takes no room for the
/// default one. A positive `S` is then the exact size in bytes of the handle and
/// its `Option`, defaulting to [`DefaultSize`]. [`typenum::U0`] disables inline bytes and uses
/// a four-word handle. Use [`Utf8BytesMut`] for the unparameterized default
/// alias and [`Utf8BytesMutN`] for a numeric byte budget.
///
/// The inner [`VecMut`] is private to this module so every safe constructor,
/// mutator, and drain preserves valid UTF-8. The sole unchecked entry point is
/// [`Utf8VecMut::from_utf8_unchecked`].
#[repr(transparent)]
pub struct Utf8VecMut<S: InlineSize = DefaultSize, A: Allocator = DefaultAlloc> {
  inner: VecMut<u8, S, A>,
}

/// A mutable UTF-8 string buffer with the [`DefaultSize`] budget.
///
/// This alias has no budget parameter, so `Utf8BytesMut::new()` and
/// `Utf8BytesMut::with_capacity(64)` need no type annotation. [`Utf8BytesMutN`]
/// names other budgets.
pub type Utf8BytesMut<A = DefaultAlloc> = Utf8VecMut<DefaultSize, A>;

/// A [`Utf8VecMut`] with byte budget `N`. Zero disables inline bytes.
pub type Utf8BytesMutN<const N: usize, A = DefaultAlloc> =
  Utf8VecMut<<[u8; N] as AssocInlineSize>::Size, A>;

impl Utf8VecMut<typenum::U0> {
  /// Creates an empty four-word mutable UTF-8 buffer with zero inline capacity.
  ///
  /// Works in `core`-only environments without allocation.
  pub const fn empty() -> Self {
    Self {
      inner: VecMut::empty(),
    }
  }
}

impl<S: InlineSize> Utf8VecMut<S> {
  /// The maximum number of inline UTF-8 bytes stored directly in this buffer.
  pub const INLINE_CAPACITY: usize = VecMut::<u8, S>::INLINE_CAPACITY;

  /// Creates an allocation-free, empty mutable UTF-8 buffer.
  pub const fn new() -> Self
  where
    S: WritableSize<u8>,
  {
    Self {
      inner: VecMut::new(),
    }
  }

  /// Creates an empty mutable UTF-8 buffer with space for at least `capacity`
  /// bytes.
  ///
  /// # Panics
  ///
  /// Panics if `capacity` exceeds inline capacity on a non-growable budget or
  /// without an allocator, or overflows address limits.
  /// [`Self::try_with_capacity`] returns an error instead.
  #[track_caller]
  pub fn with_capacity(capacity: usize) -> Self
  where
    S: WritableSize<u8>,
  {
    Self {
      inner: VecMut::with_capacity(capacity),
    }
  }

  /// Creates an empty mutable UTF-8 buffer with space for at least `capacity`
  /// bytes, or returns [`TryReserveError`] on limit or allocation failure.
  pub fn try_with_capacity(capacity: usize) -> Result<Self, TryReserveError>
  where
    S: WritableSize<u8>,
  {
    VecMut::try_with_capacity(capacity).map(|inner| Self { inner })
  }

  /// Copies `s` inline, returning `None` for any string that would need the heap.
  ///
  /// Returns `None` if `s.len()` exceeds [`Self::INLINE_CAPACITY`]. Use
  /// [`Self::try_copy_from_str`] to allocate on the heap when the buffer can grow.
  #[inline]
  pub fn try_inline_from_str(s: &str) -> Option<Self> {
    VecMut::try_inline_from_slice(s.as_bytes()).map(|inner| Self { inner })
  }

  /// Copies `s` into a new mutable UTF-8 buffer, using inline storage when it
  /// fits and growing onto the heap otherwise.
  ///
  /// # Panics
  ///
  /// Panics if `s` exceeds capacity on a bounded handle or allocation overflows.
  /// [`Self::try_copy_from_str`] returns an error instead.
  #[track_caller]
  pub fn copy_from_str(s: &str) -> Self
  where
    S: WritableSize<u8>,
  {
    let mut buf = Self::with_capacity(s.len());
    buf.push_str(s);
    buf
  }

  /// Copies `s` into a new mutable UTF-8 buffer, or returns [`TryReserveError`].
  pub fn try_copy_from_str(s: &str) -> Result<Self, TryReserveError>
  where
    S: WritableSize<u8>,
  {
    VecMut::try_copy_from_slice(s.as_bytes()).map(|inner| Self { inner })
  }

  /// Decodes `bytes` as UTF-8, replacing invalid sequences with `U+FFFD`.
  ///
  /// Valid UTF-8 keeps its original storage and capacity without copying.
  ///
  /// # Errors
  ///
  /// Returns `bytes` unchanged if malformed bytes produce a replacement string
  /// that exceeds this buffer's storage or fails allocation.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
  pub fn try_from_utf8_lossy(bytes: VecMut<u8, S>) -> Result<Self, VecMut<u8, S>>
  where
    S: WritableSize<u8>,
  {
    let err = match Self::from_utf8(bytes) {
      Ok(valid) => return Ok(valid),
      Err(err) => err,
    };
    let Some(out_len) = super::lossy_utf8_len(err.as_bytes()) else {
      return Err(err.into_bytes());
    };
    let Ok(mut out) = Self::try_with_capacity(out_len) else {
      return Err(err.into_bytes());
    };
    super::write_lossy_utf8(err.as_bytes(), |piece| out.push_str(piece));
    debug_assert_eq!(out.len(), out_len);
    Ok(out)
  }

  /// Decodes `bytes` as UTF-8, replacing invalid sequences with `U+FFFD`.
  ///
  /// Valid UTF-8 keeps its original storage and capacity without copying.
  ///
  /// # Panics
  ///
  /// Panics if malformed bytes produce a replacement string that exceeds a
  /// bounded buffer's inline capacity. [`Self::try_from_utf8_lossy`] returns an
  /// error instead.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
  #[track_caller]
  pub fn from_utf8_lossy(bytes: VecMut<u8, S>) -> Self
  where
    S: WritableSize<u8>,
  {
    let err = match Self::from_utf8(bytes) {
      Ok(valid) => return valid,
      Err(err) => err,
    };
    let Some(out_len) = super::lossy_utf8_len(err.as_bytes()) else {
      super::panic_lossy_does_not_fit();
    };
    if !VecMut::<u8, S>::GROWS && out_len > Self::INLINE_CAPACITY {
      super::panic_lossy_does_not_fit();
    }
    let mut out = Self::with_capacity(out_len);
    super::write_lossy_utf8(err.as_bytes(), |piece| out.push_str(piece));
    debug_assert_eq!(out.len(), out_len);
    out
  }

  /// Copies a short `String` inline or adopts a longer one's heap allocation on
  /// growable budgets without revalidating UTF-8.
  ///
  /// Returns `Err(s)` untouched if `s` does not fit in a bounded handle.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
  pub fn try_from_string(s: String) -> Result<Self, String>
  where
    S: WritableSize<u8>,
  {
    if let Some(inline) = Self::try_inline_from_str(&s) {
      return Ok(inline);
    }
    if VecMut::<u8, S>::GROWS {
      let inner = VecMut::try_from_vec(s.into_bytes()).unwrap_or_else(|error| {
        drop(error.unfit());
        unreachable!("growable budget accepts heap Vec")
      });
      return Ok(Self { inner });
    }
    Err(s)
  }

  /// Converts into a `String`, reusing a uniquely held heap allocation when
  /// possible.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
  #[inline]
  pub fn into_string(self) -> String {
    let bytes = self.inner.into_vec();
    debug_assert!(core::str::from_utf8(&bytes).is_ok());
    // SAFETY: Every safe constructor and mutator preserves valid UTF-8.
    unsafe { String::from_utf8_unchecked(bytes) }
  }
}

impl<S: InlineSize, A: Allocator> Utf8VecMut<S, A> {
  /// Validates an owned mutable byte buffer as UTF-8 without copying or losing
  /// its capacity.
  ///
  /// When the `simdutf8` feature is enabled, valid byte slices are checked with
  /// SIMD acceleration while malformed inputs still produce the exact
  /// [`core::str::Utf8Error`].
  ///
  /// # Errors
  ///
  /// Returns [`FromUtf8Error`] carrying the untouched `bytes` and the
  /// underlying [`core::str::Utf8Error`] if validation fails.
  #[inline]
  pub fn from_utf8(bytes: VecMut<u8, S, A>) -> Result<Self, FromUtf8Error<VecMut<u8, S, A>>> {
    match super::validate_utf8(bytes.as_slice()) {
      Ok(_) => Ok(Self { inner: bytes }),
      Err(error) => Err(FromUtf8Error::new(bytes, error)),
    }
  }

  /// Wraps a mutable byte buffer as UTF-8 without validating its contents.
  ///
  /// # Safety
  ///
  /// The visible bytes of `bytes` must be valid UTF-8.
  #[inline]
  pub const unsafe fn from_utf8_unchecked(bytes: VecMut<u8, S, A>) -> Self {
    Self { inner: bytes }
  }

  /// Creates an empty mutable UTF-8 buffer in `alloc` without allocating.
  ///
  /// Name the allocator's type, or let it be inferred. Explicit arguments apply the defaults, so
  /// `Utf8VecMut::<S>::new_in(&arena)` asks for the default allocator and does not compile. Write
  /// `Utf8BytesMut::new_in(&arena)`, or `Utf8VecMut::<S, _>::new_in(&arena)` for another budget.
  #[inline]
  pub fn new_in(alloc: A) -> Self
  where
    S: WritableSize<u8>,
  {
    Self {
      inner: VecMut::new_in(alloc),
    }
  }

  /// Creates an empty mutable UTF-8 buffer in `alloc` with space for at least `capacity` bytes.
  ///
  /// # Panics
  ///
  /// Panics where [`Utf8VecMut::with_capacity`] does. [`Self::try_with_capacity_in`] returns an error
  /// instead, allocation failure included.
  #[track_caller]
  pub fn with_capacity_in(capacity: usize, alloc: A) -> Self
  where
    S: WritableSize<u8>,
  {
    Self {
      inner: VecMut::with_capacity_in(capacity, alloc),
    }
  }

  /// Creates an empty mutable UTF-8 buffer in `alloc` with space for at least `capacity` bytes, or
  /// returns [`TryReserveError`] on limit or allocation failure.
  ///
  /// The error drops `alloc`. To keep an arena, pass `&arena`.
  pub fn try_with_capacity_in(capacity: usize, alloc: A) -> Result<Self, TryReserveError>
  where
    S: WritableSize<u8>,
  {
    VecMut::try_with_capacity_in(capacity, alloc).map(|inner| Self { inner })
  }

  /// Copies `s` into a new mutable UTF-8 buffer in `alloc`, as [`Utf8VecMut::copy_from_str`] does with
  /// the default allocator.
  ///
  /// # Panics
  ///
  /// Panics where [`Utf8VecMut::copy_from_str`] does. [`Self::try_copy_from_str_in`] returns an error
  /// instead, allocation failure included.
  #[track_caller]
  pub fn copy_from_str_in(s: &str, alloc: A) -> Self
  where
    S: WritableSize<u8>,
  {
    let mut buf = Self::with_capacity_in(s.len(), alloc);
    buf.push_str(s);
    buf
  }

  /// Copies `s` into a new mutable UTF-8 buffer in `alloc`, or returns [`TryReserveError`].
  ///
  /// The error drops `alloc`. To keep an arena, pass `&arena`.
  pub fn try_copy_from_str_in(s: &str, alloc: A) -> Result<Self, TryReserveError>
  where
    S: WritableSize<u8>,
  {
    VecMut::try_copy_from_slice_in(s.as_bytes(), alloc).map(|inner| Self { inner })
  }

  /// Borrows this buffer's allocator, which makes its next heap storage. After a split it may be a
  /// clone of the one the buffer was made in, as `allocator` of [`VecMut`] says.
  #[inline]
  pub fn allocator(&self) -> &A {
    self.inner.allocator()
  }

  /// Returns the visible contents as a string slice.
  #[inline]
  pub fn as_str(&self) -> &str {
    let bytes = self.inner.as_slice();
    debug_assert!(super::ends_on_char_boundaries(bytes));
    // SAFETY: Every safe constructor and mutator preserves valid UTF-8.
    unsafe { core::str::from_utf8_unchecked(bytes) }
  }

  /// Returns the visible contents as a mutable string slice.
  ///
  /// Standard library mutations on `&mut str` enforce UTF-8 validity.
  #[inline]
  pub fn as_mut_str(&mut self) -> &mut str {
    debug_assert!(super::ends_on_char_boundaries(self.inner.as_slice()));
    // SAFETY: Every safe constructor and mutator preserves valid UTF-8.
    unsafe { core::str::from_utf8_unchecked_mut(self.inner.as_mut_slice()) }
  }

  /// Returns the visible contents as a byte slice.
  #[inline]
  pub fn as_bytes(&self) -> &[u8] {
    self.inner.as_slice()
  }

  /// Returns a shared reference to the underlying [`VecMut<u8, S>`](VecMut).
  #[inline]
  pub const fn as_inner(&self) -> &VecMut<u8, S, A> {
    &self.inner
  }

  /// Unwraps `self` into the underlying [`VecMut<u8, S>`](VecMut) without copying.
  #[inline]
  pub fn into_bytes(self) -> VecMut<u8, S, A> {
    self.inner
  }

  /// Returns the number of initialized bytes in the visible view.
  #[inline]
  pub fn len(&self) -> usize {
    self.inner.len()
  }

  /// Returns `true` if the visible string has a byte length of zero.
  #[inline]
  pub fn is_empty(&self) -> bool {
    self.inner.is_empty()
  }

  /// Returns the number of bytes this view can hold without reclaiming or
  /// growing.
  #[inline]
  pub fn capacity(&self) -> usize {
    self.inner.capacity()
  }

  /// Attempts to freeze this mutable buffer into an immutable [`Utf8Vec`]
  /// without copying heap bytes.
  ///
  /// # Errors
  ///
  /// Returns this buffer as it was in a [`ConversionError`]:
  /// [`Unrepresentable`](crate::ConversionErrorKind::Unrepresentable) on
  /// budgets or targets that cannot freeze this heap window (such as two-word
  /// handles that relinquished their prefix, or targets without shared
  /// ownership), [`Shared`](crate::ConversionErrorKind::Shared) where only
  /// mutable siblings keep a two-word handle from it, and
  /// [`AllocError`](crate::ConversionErrorKind::AllocError) where the handle's
  /// heap block is refused.
  #[inline]
  pub fn try_freeze(self) -> Result<Utf8Vec<S, A>, ConversionError<Self>>
  where
    S: WritableSize<u8>,
  {
    match self.inner.try_freeze() {
      Ok(inner) => {
        // SAFETY: `self` held valid UTF-8 bytes and freezing preserves them.
        Ok(unsafe { Utf8Vec::from_utf8_unchecked(inner) })
      }
      Err(error) => Err(error.map(|inner| Self { inner })),
    }
  }

  /// Freezes this mutable buffer into an immutable [`Utf8Vec`]. A heap buffer keeps its allocator.
  /// **An inline one has no block, so freezing it drops its allocator: an arena that the buffer owns is
  /// gone if the string was short.**
  ///
  /// # Panics
  ///
  /// Panics where [`Self::try_freeze`] cannot represent the buffer. Refused memory ends the process.
  #[track_caller]
  #[inline]
  pub fn freeze(self) -> Utf8Vec<S, A>
  where
    S: WritableSize<u8>,
  {
    // SAFETY: `self` held valid UTF-8 bytes and freezing preserves them.
    unsafe { Utf8Vec::from_utf8_unchecked(self.inner.freeze()) }
  }

  /// Freezes this mutable buffer into shared storage without requiring a
  /// [`WritableSize`] bound.
  ///
  /// # Errors
  ///
  /// Returns this buffer as it was in a [`ConversionError`], as [`Self::try_freeze`] does.
  #[cfg(packvec_atomic)]
  #[cfg_attr(docsrs, doc(cfg(packvec_atomic)))]
  #[inline]
  pub fn try_freeze_shared(self) -> Result<Utf8Vec<S, A>, ConversionError<Self>> {
    match self.inner.try_freeze_shared() {
      Ok(inner) => {
        // SAFETY: `self` held valid UTF-8 bytes and freezing preserves them.
        Ok(unsafe { Utf8Vec::from_utf8_unchecked(inner) })
      }
      Err(error) => Err(error.map(|inner| Self { inner })),
    }
  }

  /// Reserves capacity for at least `additional` more bytes.
  ///
  /// # Panics
  ///
  /// Panics if the new capacity cannot be represented or exceeds a bounded
  /// handle. [`Self::try_reserve`] returns an error instead.
  #[track_caller]
  #[inline]
  pub fn reserve(&mut self, additional: usize) {
    self.inner.reserve(additional);
  }

  /// Ensures capacity for at least `additional` more bytes, returning
  /// [`TryReserveError`] on bounded limits, overflow, or allocation failure.
  #[inline]
  pub fn try_reserve(&mut self, additional: usize) -> Result<(), TryReserveError> {
    self.inner.try_reserve(additional)
  }

  /// Reclaims skipped prefix space in existing storage to fit `additional` more
  /// bytes without allocating, returning `false` if growth would be required.
  #[must_use]
  #[inline]
  pub fn try_reclaim(&mut self, additional: usize) -> bool {
    self.inner.try_reclaim(additional)
  }

  /// Clears all visible contents while retaining capacity.
  #[inline]
  pub fn clear(&mut self) {
    self.inner.clear();
  }

  /// Shortens the visible string to `new_len` bytes if `new_len < self.len()`.
  ///
  /// # Panics
  ///
  /// Panics if `new_len < self.len()` and does not lie on a UTF-8 character
  /// boundary. [`Self::try_truncate`] returns an error instead.
  #[track_caller]
  pub fn truncate(&mut self, new_len: usize) {
    if let Err(error) = self.try_truncate(new_len) {
      super::panic_utf8_index(error);
    }
  }

  /// Shortens the visible string at a UTF-8 character boundary.
  ///
  /// # Errors
  ///
  /// Returns [`Utf8IndexError::InvalidCharBoundary`] if `new_len < self.len()`
  /// and `new_len` is not on a UTF-8 character boundary, leaving `self`
  /// unchanged.
  pub fn try_truncate(&mut self, new_len: usize) -> Result<(), Utf8IndexError> {
    if new_len >= self.len() {
      return Ok(());
    }
    if !self.as_str().is_char_boundary(new_len) {
      return Err(InvalidCharBoundary::new(new_len).into());
    }
    self.inner.truncate(new_len);
    Ok(())
  }

  /// Removes and returns the last Unicode scalar value, or `None` if empty.
  #[inline]
  pub fn pop(&mut self) -> Option<char> {
    let ch = self.as_str().chars().next_back()?;
    self.inner.truncate(self.len() - ch.len_utf8());
    Some(ch)
  }

  /// Advances the visible start forward by `count` bytes.
  ///
  /// # Panics
  ///
  /// Panics if `count` exceeds [`Self::len`] or does not lie on a UTF-8
  /// character boundary. [`Self::try_advance`] returns an error instead.
  #[track_caller]
  pub fn advance(&mut self, count: usize) {
    if let Err(error) = self.try_advance(count) {
      super::panic_utf8_index(error);
    }
  }

  /// Advances the visible start forward by `count` bytes, or returns an error.
  ///
  /// # Errors
  ///
  /// Returns [`Utf8IndexError`] if `count` exceeds [`Self::len`] or is not on a
  /// UTF-8 character boundary, leaving `self` unchanged.
  pub fn try_advance(&mut self, count: usize) -> Result<(), Utf8IndexError> {
    super::checked_char_boundary(self.as_str(), count)?;
    self.inner.advance(count);
    Ok(())
  }

  /// Appends `ch` to the end of the buffer.
  ///
  /// # Panics
  ///
  /// Panics if capacity limits are exceeded. [`Self::try_push`] returns an
  /// error instead. A refused allocation aborts, as the collections of std do.
  #[track_caller]
  pub fn push(&mut self, ch: char) {
    let mut encoded = [0_u8; 4];
    let s = ch.encode_utf8(&mut encoded);
    self.inner.extend_from_slice(s.as_bytes());
  }

  /// Attempts to append `ch` without modifying `self` on error.
  #[inline]
  pub fn try_push(&mut self, ch: char) -> Result<(), TryReserveError> {
    let mut encoded = [0_u8; 4];
    let s = ch.encode_utf8(&mut encoded);
    self.inner.try_extend_from_slice(s.as_bytes())
  }

  /// Appends `s` to the end of the buffer.
  ///
  /// # Panics
  ///
  /// Panics if capacity limits are exceeded. [`Self::try_push_str`] returns an
  /// error instead. A refused allocation aborts, as the collections of std do.
  #[track_caller]
  pub fn push_str(&mut self, s: &str) {
    self.inner.extend_from_slice(s.as_bytes());
  }

  /// Attempts to append `s` without modifying `self` on error.
  #[inline]
  pub fn try_push_str(&mut self, s: &str) -> Result<(), TryReserveError> {
    self.inner.try_extend_from_slice(s.as_bytes())
  }

  /// Inserts `ch` at byte offset `idx`.
  ///
  /// # Panics
  ///
  /// Panics if `idx` is out of bounds, not a UTF-8 character boundary, or
  /// capacity limits are exceeded. [`Self::try_insert`] returns an error
  /// instead. A refused allocation aborts, as the collections of std do.
  #[track_caller]
  pub fn insert(&mut self, idx: usize, ch: char) {
    let mut encoded = [0_u8; 4];
    self.insert_checked("insert", idx, ch.encode_utf8(&mut encoded));
  }

  /// Attempts to insert `ch` at byte offset `idx`, leaving `self` unchanged on
  /// any index or capacity error.
  pub fn try_insert(&mut self, idx: usize, ch: char) -> Result<(), Utf8EditError> {
    let mut encoded = [0_u8; 4];
    self.try_insert_str(idx, ch.encode_utf8(&mut encoded))
  }

  /// Inserts `s` at byte offset `idx`.
  ///
  /// # Panics
  ///
  /// Panics if `idx` is out of bounds, not a UTF-8 character boundary, or
  /// capacity limits are exceeded. [`Self::try_insert_str`] returns an error
  /// instead. A refused allocation aborts, as the collections of std do.
  #[track_caller]
  pub fn insert_str(&mut self, idx: usize, s: &str) {
    self.insert_checked("insert_str", idx, s);
  }

  // The panicking inserts: the index check, then the panicking edit.
  #[track_caller]
  fn insert_checked(&mut self, op: &'static str, idx: usize, s: &str) {
    if let Err(error) = super::checked_char_boundary(self.as_str(), idx) {
      super::panic_utf8_edit(op, error.into());
    }
    self.replace_checked(idx, idx, s);
  }

  /// Attempts to insert `s` at byte offset `idx`, leaving `self` unchanged on
  /// any index or capacity error.
  pub fn try_insert_str(&mut self, idx: usize, s: &str) -> Result<(), Utf8EditError> {
    super::checked_char_boundary(self.as_str(), idx)?;
    self.try_replace_validated(idx, idx, s)
  }

  /// Replaces the specified UTF-8 byte `range` with `replacement`.
  ///
  /// # Panics
  ///
  /// Panics if `range` is out of bounds, endpoints are not UTF-8 character
  /// boundaries, or capacity limits are exceeded. [`Self::try_replace_range`]
  /// returns an error instead. A refused allocation aborts, as the collections
  /// of std do.
  #[track_caller]
  pub fn replace_range(&mut self, range: impl RangeBounds<usize>, replacement: &str) {
    let range = match super::checked_char_range(self.as_str(), range) {
      Ok(range) => range,
      Err(error) => super::panic_utf8_edit("replace_range", error.into()),
    };
    self.replace_checked(range.start, range.end, replacement);
  }

  /// Attempts to replace `range` with `replacement`, leaving `self` unchanged
  /// on any range or capacity error.
  pub fn try_replace_range(
    &mut self,
    range: impl RangeBounds<usize>,
    replacement: &str,
  ) -> Result<(), Utf8EditError> {
    let range = super::checked_char_range(self.as_str(), range)?;
    self.try_replace_validated(range.start, range.end, replacement)
  }

  // The edit of the `try_*` forms, for a checked range: a growth that fails leaves `self`
  // unchanged.
  fn try_replace_validated(
    &mut self,
    start: usize,
    end: usize,
    replacement: &str,
  ) -> Result<(), Utf8EditError> {
    let old_len = self.len();
    let new_len = (old_len - (end - start))
      .checked_add(replacement.len())
      .ok_or(TryReserveError::CapacityOverflow)?;
    if new_len > old_len {
      self.inner.try_resize(new_len, 0)?;
    }
    self.replace_tail(start, end, old_len, new_len, replacement);
    Ok(())
  }

  #[cfg(feature = "wasm")]
  pub(crate) fn try_insert_with_chars(
    &mut self,
    idx: usize,
    utf8_len: usize,
    emit: impl FnOnce(&mut dyn FnMut(char)),
  ) -> Result<(), Utf8EditError> {
    super::checked_char_boundary(self.as_str(), idx)?;
    self.try_replace_validated_chars(idx, idx, utf8_len, emit)
  }

  #[cfg(feature = "wasm")]
  pub(crate) fn try_replace_range_with_chars(
    &mut self,
    range: impl RangeBounds<usize>,
    utf8_len: usize,
    emit: impl FnOnce(&mut dyn FnMut(char)),
  ) -> Result<(), Utf8EditError> {
    let range = super::checked_char_range(self.as_str(), range)?;
    self.try_replace_validated_chars(range.start, range.end, utf8_len, emit)
  }

  #[cfg(feature = "wasm")]
  fn try_replace_validated_chars(
    &mut self,
    start: usize,
    end: usize,
    utf8_len: usize,
    emit: impl FnOnce(&mut dyn FnMut(char)),
  ) -> Result<(), Utf8EditError> {
    let old_len = self.len();
    let new_len = (old_len - (end - start))
      .checked_add(utf8_len)
      .ok_or(TryReserveError::CapacityOverflow)?;
    if new_len > old_len {
      self.inner.try_resize(new_len, 0)?;
    }
    self
      .inner
      .as_mut_slice()
      .copy_within(end..old_len, start + utf8_len);
    if new_len < old_len {
      self.inner.truncate(new_len);
    }
    let dst = &mut self.inner.as_mut_slice()[start..start + utf8_len];
    dst.fill(0);
    let mut written = 0;
    let mut push_char = |ch: char| {
      let mut encoded = [0_u8; 4];
      let bytes = ch.encode_utf8(&mut encoded).as_bytes();
      dst[written..written + bytes.len()].copy_from_slice(bytes);
      written += bytes.len();
    };
    emit(&mut push_char);
    debug_assert_eq!(written, utf8_len);
    Ok(())
  }

  // The edit of the panicking forms, for a checked range. It grows with the byte layer's `resize`,
  // which panics at the buffer's stated limits and aborts on a refused allocation.
  #[track_caller]
  fn replace_checked(&mut self, start: usize, end: usize, replacement: &str) {
    let old_len = self.len();
    let new_len = old_len - (end - start) + replacement.len();
    if new_len > old_len {
      self.inner.resize(new_len, 0);
    }
    self.replace_tail(start, end, old_len, new_len, replacement);
  }

  // Both edits' last step, once the buffer holds `max(old_len, new_len)` bytes: it moves the tail
  // and writes the replacement over `start..end`. The growth added zero bytes, which are valid
  // UTF-8, and nothing can unwind between the growth and the last write. The lengths cannot
  // overflow: each term is at most `isize::MAX`.
  fn replace_tail(
    &mut self,
    start: usize,
    end: usize,
    old_len: usize,
    new_len: usize,
    replacement: &str,
  ) {
    let slice = self.inner.as_mut_slice();
    slice.copy_within(end..old_len, start + replacement.len());
    slice[start..start + replacement.len()].copy_from_slice(replacement.as_bytes());
    if new_len < old_len {
      self.inner.truncate(new_len);
    }
  }

  /// Appends a copy of `range` within this buffer to the end.
  ///
  /// # Panics
  ///
  /// Panics if `range` is out of bounds, endpoints are not UTF-8 character
  /// boundaries, or capacity limits are exceeded.
  /// [`Self::try_extend_from_within`] returns an error instead.
  #[track_caller]
  pub fn extend_from_within(&mut self, range: impl RangeBounds<usize>) {
    let range = match super::checked_char_range(self.as_str(), range) {
      Ok(range) => range,
      Err(error) => super::panic_utf8_index(error),
    };
    self.inner.extend_from_within(range);
  }

  /// Attempts to append a copy of `range` within this buffer to the end,
  /// leaving `self` unchanged on any range or capacity error.
  pub fn try_extend_from_within(
    &mut self,
    range: impl RangeBounds<usize>,
  ) -> Result<(), Utf8EditError> {
    let range = super::checked_char_range(self.as_str(), range)?;
    self
      .inner
      .try_extend_from_within(range)
      .map_err(|error| match error {
        ByteEditError::Range(range) => Utf8EditError::Index(range.into()),
        ByteEditError::Capacity(capacity) => Utf8EditError::Capacity(capacity),
      })
  }

  /// Removes and returns the Unicode scalar value at byte offset `idx`.
  ///
  /// # Panics
  ///
  /// Panics if `idx >= self.len()` or `idx` is not a UTF-8 character boundary.
  /// [`Self::try_remove`] returns an error instead.
  #[track_caller]
  pub fn remove(&mut self, idx: usize) -> char {
    match self.try_remove(idx) {
      Ok(ch) => ch,
      Err(error) => super::panic_utf8_index(error),
    }
  }

  /// Attempts to remove and return the Unicode scalar value at byte offset
  /// `idx`, leaving `self` unchanged on error.
  pub fn try_remove(&mut self, idx: usize) -> Result<char, Utf8IndexError> {
    let len = self.len();
    if idx >= len {
      return Err(OutOfBounds::new(idx, len).into());
    }
    super::checked_char_boundary(self.as_str(), idx)?;
    let ch = self.as_str()[idx..]
      .chars()
      .next()
      .expect("index below string length has a character");
    self
      .try_replace_validated(idx, idx + ch.len_utf8(), "")
      .expect("shrinking cannot fail capacity");
    Ok(ch)
  }

  /// Retains only the characters specified by `predicate`.
  ///
  /// If `predicate` panics, already-kept characters and the unvisited tail are
  /// compacted back together so the buffer remains valid UTF-8.
  pub fn retain<F>(&mut self, mut predicate: F)
  where
    F: FnMut(char) -> bool,
  {
    struct RetainGuard<'a, S: InlineSize, A: Allocator> {
      buf: &'a mut Utf8VecMut<S, A>,
      read: usize,
      write: usize,
      original_len: usize,
    }

    impl<S: InlineSize, A: Allocator> Drop for RetainGuard<'_, S, A> {
      fn drop(&mut self) {
        let remaining = self.original_len - self.read;
        self
          .buf
          .inner
          .as_mut_slice()
          .copy_within(self.read..self.original_len, self.write);
        self.buf.inner.truncate(self.write + remaining);
      }
    }

    #[inline]
    fn scalar_width(first: u8) -> usize {
      match first {
        0x00..=0x7f => 1,
        0xc2..=0xdf => 2,
        0xe0..=0xef => 3,
        0xf0..=0xf4 => 4,
        _ => unreachable!("UTF-8 invariant violated"),
      }
    }

    let original_len = self.len();
    let mut guard = RetainGuard {
      buf: self,
      read: 0,
      write: 0,
      original_len,
    };

    while guard.read < guard.original_len {
      let bytes = guard.buf.inner.as_slice();
      let width = scalar_width(bytes[guard.read]);
      let next_read = guard.read + width;
      let ch = core::str::from_utf8(&bytes[guard.read..next_read])
        .expect("UTF-8 invariant violated")
        .chars()
        .next()
        .expect("UTF-8 invariant violated");
      if predicate(ch) {
        if guard.write != guard.read {
          guard
            .buf
            .inner
            .as_mut_slice()
            .copy_within(guard.read..next_read, guard.write);
        }
        guard.write += width;
      }
      guard.read = next_read;
    }
  }

  /// Creates a draining iterator over `range` that removes the range when
  /// dropped.
  ///
  /// # Panics
  ///
  /// Panics if `range` is out of bounds or endpoints do not lie on UTF-8
  /// character boundaries. [`Self::try_drain`] returns an error instead.
  #[track_caller]
  pub fn drain(&mut self, range: impl RangeBounds<usize>) -> Utf8Drain<'_, S, A> {
    match self.try_drain(range) {
      Ok(drain) => drain,
      Err(error) => super::panic_utf8_index(error),
    }
  }

  /// Attempts to create a draining iterator over `range` that removes the range
  /// when dropped.
  ///
  /// Dropping the iterator removes the entire selected range even if partly
  /// consumed. Calling `core::mem::forget` on it leaves `self` whole and valid
  /// UTF-8.
  pub fn try_drain(
    &mut self,
    range: impl RangeBounds<usize>,
  ) -> Result<Utf8Drain<'_, S, A>, Utf8IndexError> {
    let range = super::checked_char_range(self.as_str(), range)?;
    // SAFETY: `checked_char_range` returned an ordered range within `self.len()` whose ends are
    // UTF-8 character boundaries of `self`.
    Ok(unsafe { Utf8Drain::new(self, range.start, range.end) })
  }

  /// # Safety
  ///
  /// `start` and `end` must satisfy `start <= end <= self.len()`, and both
  /// must lie on UTF-8 character boundaries in `self`.
  #[inline]
  pub(super) unsafe fn remove_char_range(&mut self, start: usize, end: usize) {
    debug_assert!(start <= end && end <= self.len());
    debug_assert!(self.as_str().is_char_boundary(start));
    debug_assert!(self.as_str().is_char_boundary(end));
    if start < end {
      let len = self.len();
      self.inner.as_mut_slice().copy_within(end..len, start);
      self.inner.truncate(len - (end - start));
    }
  }

  /// Attempts to merge adjacent heap views from the same allocation in place,
  /// returning `Err(other)` if they cannot be joined without copying.
  #[inline]
  pub fn try_unsplit(&mut self, other: Self) -> Result<(), Self> {
    self
      .inner
      .try_unsplit(other.inner)
      .map_err(|inner| Self { inner })
  }

  /// Appends `other`, merging adjacent heap views in place when possible.
  #[track_caller]
  #[inline]
  pub fn unsplit(&mut self, other: Self) {
    self.inner.unsplit(other.inner);
  }

  /// Formats `args` into this buffer without changing its contents on failure.
  ///
  /// On any capacity error, allocation failure, formatter error, or panic, the
  /// buffer is rolled back to its length before this call and remains valid
  /// UTF-8.
  #[inline]
  pub fn try_write_fmt(&mut self, args: fmt::Arguments<'_>) -> Result<(), Utf8FormatError> {
    self.inner.try_write_fmt(args)
  }

  /// Appends all characters yielded by `iter`, rolling back any partial appends
  /// on error so `self` remains unchanged on `Err`.
  ///
  /// It reserves the iterator's lower size hint before it takes a character, as
  /// the byte buffer's `try_extend` does, so a hint past the room is an error
  /// with no character read.
  pub fn try_extend<I: IntoIterator<Item = char>>(
    &mut self,
    iter: I,
  ) -> Result<(), TryReserveError> {
    let original_len = self.len();
    let iter = iter.into_iter();
    self.try_reserve(iter.size_hint().0)?;
    for ch in iter {
      if let Err(error) = self.try_push(ch) {
        self.inner.truncate(original_len);
        return Err(error);
      }
    }
    Ok(())
  }
}

impl<S: InlineSize, A: Allocator + Clone> Utf8VecMut<S, A> {
  /// Splits at `at`, returning `[0..at)` and leaving `[at..)` in `self`.
  ///
  /// # Panics
  ///
  /// Panics if `at > self.len()` or `at` is not on a UTF-8 character boundary.
  /// [`Self::try_split_to`] returns an error instead.
  #[must_use = "consider advance if the prefix is not needed"]
  #[track_caller]
  pub fn split_to(&mut self, at: usize) -> Self {
    <Self as Utf8Buf>::split_to(self, at)
  }

  /// Splits at `at`, returning `[0..at)` or an error where [`Self::split_to`]
  /// panics. Refused memory still ends the process, as in [`crate::VecMut`]'s `try_split_to`.
  pub fn try_split_to(&mut self, at: usize) -> Result<Self, Utf8IndexError> {
    <Self as Utf8Buf>::try_split_to(self, at)
  }

  /// Splits at `at`, returning `[at..)` and leaving `[0..at)` in `self`.
  ///
  /// Unlike [`crate::VecMut`]'s `split_off`, `at` is bounded by [`Self::len`], not
  /// [`Self::capacity`].
  ///
  /// # Panics
  ///
  /// Panics if `at > self.len()` or `at` is not on a UTF-8 character boundary.
  /// [`Self::try_split_off`] returns an error instead.
  #[must_use = "consider truncate if the suffix is not needed"]
  #[track_caller]
  pub fn split_off(&mut self, at: usize) -> Self {
    <Self as Utf8Buf>::split_off(self, at)
  }

  /// Splits at `at`, returning `[at..)` or an error where [`Self::split_off`]
  /// panics. Refused memory still ends the process, as in [`crate::VecMut`]'s `try_split_off`.
  pub fn try_split_off(&mut self, at: usize) -> Result<Self, Utf8IndexError> {
    <Self as Utf8Buf>::try_split_off(self, at)
  }

  /// Removes and returns all visible bytes in a new buffer, leaving `self`
  /// empty and retaining any spare capacity.
  #[must_use]
  #[inline]
  pub fn split(&mut self) -> Self {
    Self {
      inner: self.inner.split(),
    }
  }

  /// Returns an independent mutable copy of `range`, in a clone of this buffer's allocator. Refused
  /// memory ends the process.
  ///
  /// # Panics
  ///
  /// Panics if `range` is out of bounds or endpoints do not lie on UTF-8
  /// character boundaries. [`Self::try_slice`] returns an error instead.
  #[track_caller]
  pub fn slice(&self, range: impl RangeBounds<usize>) -> Self {
    <Self as Utf8Buf>::slice(self, range)
  }

  /// Returns an independent mutable copy of `range`, or an error where
  /// [`Self::slice`] panics.
  pub fn try_slice(&self, range: impl RangeBounds<usize>) -> Result<Self, Utf8IndexError> {
    <Self as Utf8Buf>::try_slice(self, range)
  }
}

impl<S: InlineSize, A: Allocator> sealed::Sealed for Utf8VecMut<S, A> {}

impl<S: InlineSize, A: Allocator + Clone> Utf8Buf for Utf8VecMut<S, A> {
  fn try_split_to(&mut self, at: usize) -> Result<Self, Utf8IndexError> {
    super::checked_char_boundary(self.as_str(), at)?;
    let inner = self
      .inner
      .try_split_to(at)
      .expect("checked_char_boundary guarantees at <= len");
    Ok(Self { inner })
  }

  fn try_split_off(&mut self, at: usize) -> Result<Self, Utf8IndexError> {
    super::checked_char_boundary(self.as_str(), at)?;
    let inner = self
      .inner
      .try_split_off(at)
      .expect("checked_char_boundary guarantees at <= len");
    Ok(Self { inner })
  }

  fn try_slice(&self, range: impl RangeBounds<usize>) -> Result<Self, Utf8IndexError> {
    let range = super::checked_char_range(self.as_str(), range)?;
    let sub = &self.as_bytes()[range];
    // A range past the inline capacity comes from a heap window, which this budget then holds.
    Ok(Self {
      inner: VecMut::copy_in(sub, self.allocator().clone()),
    })
  }
}

impl<S: InlineSize, A: Allocator + Clone> Utf8BufMut for Utf8VecMut<S, A> {
  type CapacityError = TryReserveError;

  fn try_truncate(&mut self, new_len: usize) -> Result<(), Utf8IndexError> {
    Utf8VecMut::try_truncate(self, new_len)
  }

  #[inline]
  fn try_push(&mut self, ch: char) -> Result<(), Self::CapacityError> {
    Utf8VecMut::try_push(self, ch)
  }

  #[inline]
  fn try_push_str(&mut self, s: &str) -> Result<(), Self::CapacityError> {
    Utf8VecMut::try_push_str(self, s)
  }

  /// Appends a character, as [`Utf8VecMut::push`] does: a refused allocation
  /// aborts, as the collections of std do.
  #[inline]
  #[track_caller]
  fn push(&mut self, ch: char) {
    Utf8VecMut::push(self, ch);
  }

  /// Appends a string slice, as [`Utf8VecMut::push_str`] does: a refused
  /// allocation aborts, as the collections of std do.
  #[inline]
  #[track_caller]
  fn push_str(&mut self, s: &str) {
    Utf8VecMut::push_str(self, s);
  }

  #[inline]
  fn clear(&mut self) {
    Utf8VecMut::clear(self);
  }
}

impl<S: WritableSize<u8>> Default for Utf8VecMut<S> {
  #[inline]
  fn default() -> Self {
    Self::new()
  }
}

impl<S: InlineSize, A: Allocator + Clone> Clone for Utf8VecMut<S, A> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      inner: self.inner.clone(),
    }
  }
}

impl<S: InlineSize, A: Allocator> Deref for Utf8VecMut<S, A> {
  type Target = str;

  #[inline]
  fn deref(&self) -> &str {
    self.as_str()
  }
}

impl<S: InlineSize, A: Allocator> DerefMut for Utf8VecMut<S, A> {
  #[inline]
  fn deref_mut(&mut self) -> &mut str {
    self.as_mut_str()
  }
}

impl<S: InlineSize, A: Allocator> AsRef<str> for Utf8VecMut<S, A> {
  #[inline]
  fn as_ref(&self) -> &str {
    self.as_str()
  }
}

impl<S: InlineSize, A: Allocator> AsRef<[u8]> for Utf8VecMut<S, A> {
  #[inline]
  fn as_ref(&self) -> &[u8] {
    self.as_bytes()
  }
}

impl<S: InlineSize, A: Allocator> AsMut<str> for Utf8VecMut<S, A> {
  #[inline]
  fn as_mut(&mut self) -> &mut str {
    self.as_mut_str()
  }
}

impl<S: InlineSize, A: Allocator> Borrow<str> for Utf8VecMut<S, A> {
  #[inline]
  fn borrow(&self) -> &str {
    self.as_str()
  }
}

impl<S: InlineSize, A: Allocator> BorrowMut<str> for Utf8VecMut<S, A> {
  #[inline]
  fn borrow_mut(&mut self) -> &mut str {
    self.as_mut_str()
  }
}

#[cfg(feature = "std")]
impl<S: InlineSize, A: Allocator> AsRef<std::ffi::OsStr> for Utf8VecMut<S, A> {
  #[inline]
  fn as_ref(&self) -> &std::ffi::OsStr {
    std::ffi::OsStr::new(self.as_str())
  }
}

#[cfg(feature = "std")]
impl<S: InlineSize, A: Allocator> AsRef<std::path::Path> for Utf8VecMut<S, A> {
  #[inline]
  fn as_ref(&self) -> &std::path::Path {
    std::path::Path::new(self.as_str())
  }
}

impl<S: InlineSize, A: Allocator> fmt::Debug for Utf8VecMut<S, A> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Debug::fmt(self.as_str(), f)
  }
}

impl<S: InlineSize, A: Allocator> fmt::Display for Utf8VecMut<S, A> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Display::fmt(self.as_str(), f)
  }
}

/// Appends string slices without panicking on capacity limits, returning
/// [`fmt::Error`] instead.
impl<S: InlineSize, A: Allocator> fmt::Write for Utf8VecMut<S, A> {
  #[inline]
  fn write_str(&mut self, s: &str) -> fmt::Result {
    self.try_push_str(s).map_err(|_| fmt::Error)
  }
}

impl<S: InlineSize, R: InlineSize, A: Allocator, B: Allocator> PartialEq<Utf8VecMut<R, B>>
  for Utf8VecMut<S, A>
{
  #[inline]
  fn eq(&self, other: &Utf8VecMut<R, B>) -> bool {
    self.as_str() == other.as_str()
  }
}

impl<S: InlineSize, A: Allocator> Eq for Utf8VecMut<S, A> {}

impl<S: InlineSize, R: InlineSize, A: Allocator, B: Allocator> PartialOrd<Utf8VecMut<R, B>>
  for Utf8VecMut<S, A>
{
  #[inline]
  fn partial_cmp(&self, other: &Utf8VecMut<R, B>) -> Option<Ordering> {
    Some(self.as_str().cmp(other.as_str()))
  }
}

impl<S: InlineSize, A: Allocator> Ord for Utf8VecMut<S, A> {
  #[inline]
  fn cmp(&self, other: &Self) -> Ordering {
    self.as_str().cmp(other.as_str())
  }
}

impl<S: InlineSize, A: Allocator> Hash for Utf8VecMut<S, A> {
  #[inline]
  fn hash<H: Hasher>(&self, state: &mut H) {
    self.as_str().hash(state);
  }
}

impl<S: InlineSize, R: InlineSize, A: Allocator, B: Allocator> PartialEq<Utf8Vec<R, B>>
  for Utf8VecMut<S, A>
{
  #[inline]
  fn eq(&self, other: &Utf8Vec<R, B>) -> bool {
    self.as_str() == other.as_str()
  }
}

impl<S: InlineSize, R: InlineSize, A: Allocator, B: Allocator> PartialOrd<Utf8Vec<R, B>>
  for Utf8VecMut<S, A>
{
  #[inline]
  fn partial_cmp(&self, other: &Utf8Vec<R, B>) -> Option<Ordering> {
    Some(self.as_str().cmp(other.as_str()))
  }
}

macro_rules! compare_utf8_mut_text {
  ($(#[$attr:meta])* $other:ty, |$value:ident| $view:expr) => {
    $(#[$attr])*
    impl<S: InlineSize, A: Allocator> PartialEq<$other> for Utf8VecMut<S, A> {
      #[inline]
      fn eq(&self, other: &$other) -> bool {
        let $value = other;
        self.as_str() == $view
      }
    }

    $(#[$attr])*
    impl<S: InlineSize, A: Allocator> PartialEq<Utf8VecMut<S, A>> for $other {
      #[inline]
      fn eq(&self, other: &Utf8VecMut<S, A>) -> bool {
        let $value = self;
        $view == other.as_str()
      }
    }

    $(#[$attr])*
    impl<S: InlineSize, A: Allocator> PartialOrd<$other> for Utf8VecMut<S, A> {
      #[inline]
      fn partial_cmp(&self, other: &$other) -> Option<Ordering> {
        let $value = other;
        self.as_str().partial_cmp($view)
      }
    }

    $(#[$attr])*
    impl<S: InlineSize, A: Allocator> PartialOrd<Utf8VecMut<S, A>> for $other {
      #[inline]
      fn partial_cmp(&self, other: &Utf8VecMut<S, A>) -> Option<Ordering> {
        let $value = self;
        $view.partial_cmp(other.as_str())
      }
    }
  };
}

compare_utf8_mut_text!(str, |value| value);
compare_utf8_mut_text!(&str, |value| *value);
compare_utf8_mut_text!(
  #[cfg(any(feature = "std", feature = "alloc"))]
  String,
  |value| value.as_str()
);
compare_utf8_mut_text!(
  #[cfg(any(feature = "std", feature = "alloc"))]
  Cow<'_, str>,
  |value| value.as_ref()
);

impl<S: InlineSize, A: Allocator, I: SliceIndex<str>> Index<I> for Utf8VecMut<S, A> {
  type Output = I::Output;

  #[inline]
  fn index(&self, index: I) -> &Self::Output {
    &self.as_str()[index]
  }
}

impl<S: InlineSize, A: Allocator, I: SliceIndex<str>> IndexMut<I> for Utf8VecMut<S, A> {
  #[inline]
  fn index_mut(&mut self, index: I) -> &mut Self::Output {
    &mut self.as_mut_str()[index]
  }
}

impl<S: InlineSize, A: Allocator> Extend<char> for Utf8VecMut<S, A> {
  #[track_caller]
  fn extend<I: IntoIterator<Item = char>>(&mut self, iter: I) {
    let iter = iter.into_iter();
    self.reserve(iter.size_hint().0);
    for ch in iter {
      self.push(ch);
    }
  }
}

impl<'a, S: InlineSize, A: Allocator> Extend<&'a char> for Utf8VecMut<S, A> {
  #[track_caller]
  #[inline]
  fn extend<I: IntoIterator<Item = &'a char>>(&mut self, iter: I) {
    self.extend(iter.into_iter().copied());
  }
}

impl<'a, S: InlineSize, A: Allocator> Extend<&'a str> for Utf8VecMut<S, A> {
  #[track_caller]
  fn extend<I: IntoIterator<Item = &'a str>>(&mut self, iter: I) {
    for s in iter {
      self.push_str(s);
    }
  }
}

impl<S: InlineSize, R: InlineSize, A: Allocator, B: Allocator> Extend<Utf8Vec<R, B>>
  for Utf8VecMut<S, A>
{
  #[track_caller]
  fn extend<I: IntoIterator<Item = Utf8Vec<R, B>>>(&mut self, iter: I) {
    for s in iter {
      self.push_str(s.as_str());
    }
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: InlineSize, A: Allocator> Extend<String> for Utf8VecMut<S, A> {
  #[track_caller]
  fn extend<I: IntoIterator<Item = String>>(&mut self, iter: I) {
    for s in iter {
      self.push_str(&s);
    }
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<'a, S: InlineSize, A: Allocator> Extend<&'a String> for Utf8VecMut<S, A> {
  #[track_caller]
  fn extend<I: IntoIterator<Item = &'a String>>(&mut self, iter: I) {
    for s in iter {
      self.push_str(s);
    }
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<'a, S: InlineSize, A: Allocator> Extend<Cow<'a, str>> for Utf8VecMut<S, A> {
  #[track_caller]
  fn extend<I: IntoIterator<Item = Cow<'a, str>>>(&mut self, iter: I) {
    for s in iter {
      self.push_str(&s);
    }
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: InlineSize, A: Allocator> Extend<Box<str>> for Utf8VecMut<S, A> {
  #[track_caller]
  fn extend<I: IntoIterator<Item = Box<str>>>(&mut self, iter: I) {
    for s in iter {
      self.push_str(&s);
    }
  }
}

/// Collects the characters or strings into a new buffer, as its `extend` does.
///
/// # Panics
///
/// Panics when the buffer cannot hold the text, as its `extend` does. A refused allocation aborts,
/// as the collections of std do. `try_extend` on a new buffer reports the failure instead.
impl<T, S: WritableSize<u8>> FromIterator<T> for Utf8VecMut<S>
where
  Self: Extend<T>,
{
  fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
    let mut buf = Self::new();
    buf.extend(iter);
    buf
  }
}

/// Copies the string into a new buffer on every growable budget.
#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: WritableSize<u8> + class::Growable> From<&str> for Utf8VecMut<S> {
  #[track_caller]
  #[inline]
  fn from(s: &str) -> Self {
    Self::copy_from_str(s)
  }
}

/// Copies the string inline when it fits without an allocator.
#[cfg(not(any(feature = "std", feature = "alloc")))]
impl<S: WritableSize<u8>> TryFrom<&str> for Utf8VecMut<S> {
  type Error = TryPutError;

  #[inline]
  fn try_from(s: &str) -> Result<Self, Self::Error> {
    Self::try_inline_from_str(s).ok_or(TryPutError {
      requested: s.len(),
      available: Self::INLINE_CAPACITY,
    })
  }
}

/// Copies a string that fits inline, or adopts its allocation without copying on growable
/// budgets.
#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: WritableSize<u8> + class::Growable> From<String> for Utf8VecMut<S> {
  #[inline]
  fn from(s: String) -> Self {
    if let Some(inline) = Self::try_inline_from_str(&s) {
      return inline;
    }
    Self {
      inner: VecMut::try_from_vec(s.into_bytes()).unwrap_or_else(|error| {
        drop(error.unfit());
        unreachable!("growable budget accepts heap Vec")
      }),
    }
  }
}

/// Copies a boxed string that fits inline, or adopts its allocation without copying on growable
/// budgets.
#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: WritableSize<u8> + class::Growable> From<Box<str>> for Utf8VecMut<S> {
  #[inline]
  fn from(s: Box<str>) -> Self {
    Self::from(String::from(s))
  }
}

/// Copies borrowed or short owned strings inline, or adopts longer owned strings on growable
/// budgets.
#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: WritableSize<u8> + class::Growable> From<Cow<'_, str>> for Utf8VecMut<S> {
  #[inline]
  fn from(s: Cow<'_, str>) -> Self {
    match s {
      Cow::Borrowed(text) => Self::copy_from_str(text),
      Cow::Owned(text) => Self::from(text),
    }
  }
}

/// Validates an owned `Vec<u8>` as UTF-8, copying it inline when it fits or adopting its
/// allocation without copying on growable budgets.
#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: WritableSize<u8> + class::Growable> TryFrom<StdVec<u8>> for Utf8VecMut<S> {
  type Error = FromUtf8Error<StdVec<u8>>;

  fn try_from(bytes: StdVec<u8>) -> Result<Self, Self::Error> {
    match super::validate_utf8(&bytes) {
      Ok(_) => Ok(Self::from(
        // SAFETY: Validated as UTF-8 immediately above.
        unsafe { String::from_utf8_unchecked(bytes) },
      )),
      Err(error) => Err(FromUtf8Error::new(bytes, error)),
    }
  }
}

impl<S: InlineSize, A: Allocator> TryFrom<VecMut<u8, S, A>> for Utf8VecMut<S, A> {
  type Error = FromUtf8Error<VecMut<u8, S, A>>;

  #[inline]
  fn try_from(bytes: VecMut<u8, S, A>) -> Result<Self, Self::Error> {
    Self::from_utf8(bytes)
  }
}

impl<S: WritableSize<u8>> TryFrom<&[u8]> for Utf8VecMut<S> {
  type Error = FromBytesError;

  #[inline]
  fn try_from(bytes: &[u8]) -> Result<Self, Self::Error> {
    if !VecMut::<u8, S>::GROWS && bytes.len() > Self::INLINE_CAPACITY {
      return Err(
        TryPutError {
          requested: bytes.len(),
          available: Self::INLINE_CAPACITY,
        }
        .into(),
      );
    }
    if bytes.len() > isize::MAX as usize {
      return Err(TryReserveError::CapacityOverflow.into());
    }
    let s = super::validate_utf8(bytes)?;
    Ok(Self::try_copy_from_str(s)?)
  }
}

impl<S: InlineSize, A: Allocator> From<Utf8VecMut<S, A>> for VecMut<u8, S, A> {
  #[inline]
  fn from(value: Utf8VecMut<S, A>) -> Self {
    value.inner
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: InlineSize> From<Utf8VecMut<S>> for String {
  #[inline]
  fn from(value: Utf8VecMut<S>) -> Self {
    value.into_string()
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: InlineSize, A: Allocator> From<Utf8VecMut<S, A>> for StdVec<u8, A> {
  #[inline]
  fn from(value: Utf8VecMut<S, A>) -> Self {
    value.inner.into_vec()
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: InlineSize> From<Utf8VecMut<S>> for Box<str> {
  #[inline]
  fn from(value: Utf8VecMut<S>) -> Self {
    value.into_string().into_boxed_str()
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: InlineSize> From<Utf8VecMut<S>> for Rc<str> {
  #[inline]
  fn from(value: Utf8VecMut<S>) -> Self {
    Rc::from(value.as_str())
  }
}

#[cfg(all(any(feature = "std", feature = "alloc"), target_has_atomic = "ptr"))]
impl<S: InlineSize> From<Utf8VecMut<S>> for std::sync::Arc<str> {
  #[inline]
  fn from(value: Utf8VecMut<S>) -> Self {
    std::sync::Arc::from(value.as_str())
  }
}

impl<S: WritableSize<u8>> FromStr for Utf8VecMut<S> {
  type Err = TryReserveError;

  #[inline]
  fn from_str(s: &str) -> Result<Self, Self::Err> {
    Self::try_copy_from_str(s)
  }
}
