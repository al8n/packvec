//! The errors that the non-panicking `try_*` operations return in place of a panic.
//!
//! Each error carries the numbers that its check compared. They count elements, which are bytes
//! for [`Bytes`](crate::Bytes) and [`BytesMut`](crate::BytesMut). The errors of
//! [`Buf`](crate::Buf) and [`BufMut`](crate::BufMut) count bytes.

use core::fmt;

/// An index or count that exceeds the length or capacity it was checked against.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OutOfBounds {
  requested: usize,
  available: usize,
}

impl OutOfBounds {
  /// Creates the error for a request of `requested` against `available`.
  #[inline]
  pub const fn new(requested: usize, available: usize) -> Self {
    Self {
      requested,
      available,
    }
  }

  /// Returns the requested index or count.
  #[inline]
  pub const fn requested(&self) -> usize {
    self.requested
  }

  /// Returns the length or capacity that bounds the request.
  #[inline]
  pub const fn available(&self) -> usize {
    self.available
  }
}

impl fmt::Display for OutOfBounds {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(
      f,
      "index out of bounds: requested {} but only {} available",
      self.requested, self.available
    )
  }
}

impl core::error::Error for OutOfBounds {}

#[cfg(feature = "std")]
impl From<OutOfBounds> for std::io::Error {
  fn from(error: OutOfBounds) -> Self {
    Self::new(std::io::ErrorKind::InvalidInput, error)
  }
}

/// A range that is reversed, overflows `usize`, or ends past the length it was checked against.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RangeOutOfBounds {
  start: usize,
  end: usize,
  available: usize,
}

impl RangeOutOfBounds {
  /// Creates the error for the range `start..end` against `available`.
  #[inline]
  pub const fn new(start: usize, end: usize, available: usize) -> Self {
    Self {
      start,
      end,
      available,
    }
  }

  /// Returns the start of the requested range, or `usize::MAX` when it is past `usize::MAX`.
  #[inline]
  pub const fn start(&self) -> usize {
    self.start
  }

  /// Returns the end of the requested range, or `usize::MAX` when it is past `usize::MAX` or was
  /// not read because the start already was.
  #[inline]
  pub const fn end(&self) -> usize {
    self.end
  }

  /// Returns the length that bounds the range.
  #[inline]
  pub const fn available(&self) -> usize {
    self.available
  }
}

impl fmt::Display for RangeOutOfBounds {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(
      f,
      "range out of bounds: requested {}..{} but only {} available",
      self.start, self.end, self.available
    )
  }
}

impl core::error::Error for RangeOutOfBounds {}

#[cfg(feature = "std")]
impl From<RangeOutOfBounds> for std::io::Error {
  fn from(error: RangeOutOfBounds) -> Self {
    Self::new(std::io::ErrorKind::InvalidInput, error)
  }
}

/// A source whose length differs from that of the destination it must fill exactly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LengthMismatch {
  expected: usize,
  found: usize,
}

impl LengthMismatch {
  /// Creates the error for a destination of length `expected` and a source of length `found`.
  #[inline]
  pub const fn new(expected: usize, found: usize) -> Self {
    Self { expected, found }
  }

  /// Returns the length of the destination.
  #[inline]
  pub const fn expected(&self) -> usize {
    self.expected
  }

  /// Returns the length of the source.
  #[inline]
  pub const fn found(&self) -> usize {
    self.found
  }
}

impl fmt::Display for LengthMismatch {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(
      f,
      "source slice length ({}) does not match destination slice length ({})",
      self.found, self.expected
    )
  }
}

impl core::error::Error for LengthMismatch {}

#[cfg(feature = "std")]
impl From<LengthMismatch> for std::io::Error {
  fn from(error: LengthMismatch) -> Self {
    Self::new(std::io::ErrorKind::InvalidInput, error)
  }
}

/// A write of more elements than the storage can hold.
///
/// [`available`](Self::available) is the most that the storage holds for this write: the room left
/// in a bounded buffer, or the longest input that a constructor accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TryPutError {
  requested: usize,
  available: usize,
}

impl TryPutError {
  /// Creates the error for a write of `requested` elements against `available` room.
  #[inline]
  pub const fn new(requested: usize, available: usize) -> Self {
    Self {
      requested,
      available,
    }
  }

  /// Returns the number of elements to write.
  #[inline]
  pub const fn requested(&self) -> usize {
    self.requested
  }

  /// Returns the number of elements the storage can hold.
  #[inline]
  pub const fn available(&self) -> usize {
    self.available
  }
}

impl fmt::Display for TryPutError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(
      f,
      "Not enough capacity remaining in buffer to write value (requested {} but only {} available)",
      self.requested, self.available
    )
  }
}

impl core::error::Error for TryPutError {}

#[cfg(feature = "std")]
impl From<TryPutError> for std::io::Error {
  fn from(error: TryPutError) -> Self {
    Self::other(error)
  }
}

/// The error of an operation that has to make room for more elements.
///
/// It tells three causes apart: a length past the limit of the element type, a handle that cannot
/// grow past its own storage, and an allocator that failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TryReserveError {
  /// The new length overflows `usize`, or its elements would exceed `isize::MAX` bytes.
  CapacityOverflow,
  /// The handle cannot grow, and its storage has less room than the request.
  Bounded(TryPutError),
  /// The allocator could not provide the memory.
  AllocError,
}

impl fmt::Display for TryReserveError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::CapacityOverflow => f.write_str(
        "memory allocation failed because the computed capacity exceeded the collection's maximum",
      ),
      Self::Bounded(error) => fmt::Display::fmt(error, f),
      Self::AllocError => {
        f.write_str("memory allocation failed because the memory allocator returned an error")
      }
    }
  }
}

impl core::error::Error for TryReserveError {
  fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
    match self {
      Self::Bounded(error) => Some(error),
      Self::CapacityOverflow | Self::AllocError => None,
    }
  }
}

impl From<TryPutError> for TryReserveError {
  fn from(error: TryPutError) -> Self {
    Self::Bounded(error)
  }
}

/// The error of an edit that reads a range of the elements and then makes room for more.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ByteEditError {
  /// The range is reversed, overflows `usize`, or ends past the visible elements.
  Range(RangeOutOfBounds),
  /// The handle could not make room for the result.
  Capacity(TryReserveError),
}

impl fmt::Display for ByteEditError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Range(error) => fmt::Display::fmt(error, f),
      Self::Capacity(error) => fmt::Display::fmt(error, f),
    }
  }
}

impl core::error::Error for ByteEditError {
  fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
    match self {
      Self::Range(error) => Some(error),
      Self::Capacity(error) => Some(error),
    }
  }
}

impl From<RangeOutOfBounds> for ByteEditError {
  fn from(error: RangeOutOfBounds) -> Self {
    Self::Range(error)
  }
}

impl From<TryReserveError> for ByteEditError {
  fn from(error: TryReserveError) -> Self {
    Self::Capacity(error)
  }
}

/// Too few bytes remain for a read: the error of the `try_get_*` methods of
/// [`Buf`](crate::Buf) and of [`Buf::try_copy_to_slice`](crate::Buf::try_copy_to_slice).
///
/// Its fields and text are those of `bytes::TryGetError`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TryGetError {
  /// The number of bytes necessary to get the value.
  pub requested: usize,
  /// The number of bytes available in the buffer.
  pub available: usize,
}

impl fmt::Display for TryGetError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(
      f,
      "Not enough bytes remaining in buffer to read value (requested {} but only {} available)",
      self.requested, self.available
    )
  }
}

impl core::error::Error for TryGetError {}

#[cfg(feature = "std")]
impl From<TryGetError> for std::io::Error {
  fn from(error: TryGetError) -> Self {
    Self::other(error)
  }
}

/// A byte count past 8 for a variable-width integer, which is read into or written from a `u64`
/// or an `i64`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InvalidIntegerLength {
  nbytes: usize,
}

impl InvalidIntegerLength {
  /// Creates the error for an unsupported integer width of `nbytes` bytes.
  #[inline]
  pub const fn new(nbytes: usize) -> Self {
    Self { nbytes }
  }

  /// Returns the requested width in bytes.
  #[inline]
  pub const fn nbytes(&self) -> usize {
    self.nbytes
  }
}

impl fmt::Display for InvalidIntegerLength {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(
      f,
      "invalid integer length: {} (must be less or equal to 8)",
      self.nbytes
    )
  }
}

impl core::error::Error for InvalidIntegerLength {}

#[cfg(feature = "std")]
impl From<InvalidIntegerLength> for std::io::Error {
  fn from(error: InvalidIntegerLength) -> Self {
    Self::new(std::io::ErrorKind::InvalidInput, error)
  }
}

/// The error of the variable-width integer reads of [`Buf`](crate::Buf): `try_get_uint`,
/// `try_get_int` and their byte orders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TryGetIntegerError {
  /// Not enough bytes remained to read the requested value.
  NotEnoughBytes(TryGetError),
  /// The requested integer width was outside the supported `0..=8` range.
  InvalidLength(InvalidIntegerLength),
}

impl fmt::Display for TryGetIntegerError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::NotEnoughBytes(error) => fmt::Display::fmt(error, f),
      Self::InvalidLength(error) => fmt::Display::fmt(error, f),
    }
  }
}

impl core::error::Error for TryGetIntegerError {
  fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
    match self {
      Self::NotEnoughBytes(error) => Some(error),
      Self::InvalidLength(error) => Some(error),
    }
  }
}

impl From<TryGetError> for TryGetIntegerError {
  fn from(error: TryGetError) -> Self {
    Self::NotEnoughBytes(error)
  }
}

impl From<InvalidIntegerLength> for TryGetIntegerError {
  fn from(error: InvalidIntegerLength) -> Self {
    Self::InvalidLength(error)
  }
}

#[cfg(feature = "std")]
impl From<TryGetIntegerError> for std::io::Error {
  fn from(error: TryGetIntegerError) -> Self {
    Self::other(error)
  }
}

/// The error of the variable-width integer writes of [`BufMut`](crate::BufMut):
/// `try_put_uint`, `try_put_int` and their byte orders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TryPutIntegerError {
  /// Not enough space to write all bytes.
  NotEnoughSpace(TryPutError),
  /// The requested integer width was outside the supported `0..=8` range.
  InvalidLength(InvalidIntegerLength),
}

impl fmt::Display for TryPutIntegerError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::NotEnoughSpace(error) => fmt::Display::fmt(error, f),
      Self::InvalidLength(error) => fmt::Display::fmt(error, f),
    }
  }
}

impl core::error::Error for TryPutIntegerError {
  fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
    match self {
      Self::NotEnoughSpace(error) => Some(error),
      Self::InvalidLength(error) => Some(error),
    }
  }
}

impl From<InvalidIntegerLength> for TryPutIntegerError {
  fn from(error: InvalidIntegerLength) -> Self {
    Self::InvalidLength(error)
  }
}

#[cfg(feature = "std")]
impl From<TryPutIntegerError> for std::io::Error {
  fn from(error: TryPutIntegerError) -> Self {
    Self::other(error)
  }
}

/// An integer value that cannot be represented in the requested byte width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IntegerOutOfRange {
  value: i128,
  min: i128,
  max: i128,
  nbytes: usize,
}

impl IntegerOutOfRange {
  /// Creates the error for `value`, which lies outside `min..=max` for a width of `nbytes` bytes.
  #[inline]
  pub const fn new(value: i128, min: i128, max: i128, nbytes: usize) -> Self {
    Self {
      value,
      min,
      max,
      nbytes,
    }
  }

  /// Returns the value supplied by the caller.
  #[inline]
  pub const fn value(&self) -> i128 {
    self.value
  }

  /// Returns the smallest value representable by the requested width.
  #[inline]
  pub const fn min(&self) -> i128 {
    self.min
  }

  /// Returns the largest value representable by the requested width.
  #[inline]
  pub const fn max(&self) -> i128 {
    self.max
  }

  /// Returns the requested width in bytes.
  #[inline]
  pub const fn nbytes(&self) -> usize {
    self.nbytes
  }
}

impl fmt::Display for IntegerOutOfRange {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(
      f,
      "value {} is out of range for a {}-byte integer ({}..={})",
      self.value, self.nbytes, self.min, self.max
    )
  }
}

impl core::error::Error for IntegerOutOfRange {}

#[cfg(feature = "std")]
impl From<IntegerOutOfRange> for std::io::Error {
  fn from(error: IntegerOutOfRange) -> Self {
    Self::new(std::io::ErrorKind::InvalidInput, error)
  }
}

/// The error of the checked variable-width integer writes of [`BufMut`](crate::BufMut):
/// `try_put_uint_checked`, `try_put_int_checked` and their byte orders.
///
/// Unlike [`TryPutIntegerError`], it tells a value that the requested width cannot represent
/// apart from a value that only needs more room.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TryPutIntegerCheckedError {
  /// The requested integer width was outside the supported `0..=8` range.
  InvalidLength(InvalidIntegerLength),
  /// The value cannot be represented in the requested width.
  OutOfRange(IntegerOutOfRange),
  /// There was not enough writable capacity for the checked value.
  NotEnoughSpace(TryPutError),
}

impl fmt::Display for TryPutIntegerCheckedError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::InvalidLength(error) => fmt::Display::fmt(error, f),
      Self::OutOfRange(error) => fmt::Display::fmt(error, f),
      Self::NotEnoughSpace(error) => fmt::Display::fmt(error, f),
    }
  }
}

impl core::error::Error for TryPutIntegerCheckedError {
  fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
    match self {
      Self::InvalidLength(error) => Some(error),
      Self::OutOfRange(error) => Some(error),
      Self::NotEnoughSpace(error) => Some(error),
    }
  }
}

impl From<InvalidIntegerLength> for TryPutIntegerCheckedError {
  fn from(error: InvalidIntegerLength) -> Self {
    Self::InvalidLength(error)
  }
}

impl From<IntegerOutOfRange> for TryPutIntegerCheckedError {
  fn from(error: IntegerOutOfRange) -> Self {
    Self::OutOfRange(error)
  }
}

impl From<TryPutError> for TryPutIntegerCheckedError {
  fn from(error: TryPutError) -> Self {
    Self::NotEnoughSpace(error)
  }
}

/// The error of [`Buf::try_copy_to_bytes`](crate::Buf::try_copy_to_bytes): too few bytes remain,
/// or a [`Bytes`](crate::Bytes) cannot hold the copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TryCopyToBytesError {
  /// Fewer bytes remain than the copy asks for.
  NotEnoughBytes(TryGetError),
  /// The copy is longer than a newly copied [`Bytes`](crate::Bytes) can hold on this target and
  /// feature set. Its `available` is the longest copy that
  /// [`Bytes::try_copy_from_slice`](crate::Vec::try_copy_from_slice) accepts: the inline capacity
  /// without shared storage, and `isize::MAX` with it.
  Capacity(TryPutError),
}

impl fmt::Display for TryCopyToBytesError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::NotEnoughBytes(error) => fmt::Display::fmt(error, f),
      Self::Capacity(error) => fmt::Display::fmt(error, f),
    }
  }
}

impl core::error::Error for TryCopyToBytesError {
  fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
    match self {
      Self::NotEnoughBytes(error) => Some(error),
      Self::Capacity(error) => Some(error),
    }
  }
}

impl From<TryGetError> for TryCopyToBytesError {
  fn from(error: TryGetError) -> Self {
    Self::NotEnoughBytes(error)
  }
}

impl From<TryPutError> for TryCopyToBytesError {
  fn from(error: TryPutError) -> Self {
    Self::Capacity(error)
  }
}

#[cfg(feature = "std")]
impl From<TryCopyToBytesError> for std::io::Error {
  fn from(error: TryCopyToBytesError) -> Self {
    Self::other(error)
  }
}

/// The reason reinterpreting a byte owner's slice as typed elements failed.
#[cfg(any(feature = "bytemuck", feature = "zerocopy"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "bytemuck", feature = "zerocopy"))))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ByteOwnerErrorKind {
  /// The target element type `T` is zero-sized and cannot reinterpret a byte slice.
  ZeroSizedType,
  /// The byte slice's start address does not satisfy the alignment required by `T`.
  Misaligned,
  /// The byte slice length is not an exact multiple of `size_of::<T>()`.
  LengthNotMultiple,
  /// The target handle budget is smaller than three machine words and cannot hold an owner.
  HandleTooSmall,
  /// The allocator could not provide the memory for the owner.
  AllocError,
}

#[cfg(any(feature = "bytemuck", feature = "zerocopy"))]
impl fmt::Display for ByteOwnerErrorKind {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::ZeroSizedType => f.write_str("zero-sized element type cannot reinterpret a byte owner"),
      Self::Misaligned => {
        f.write_str("byte slice address is not aligned for the target element type")
      }
      Self::LengthNotMultiple => {
        f.write_str("byte slice length is not a multiple of the element size")
      }
      Self::HandleTooSmall => {
        f.write_str("handle budget is smaller than three words and cannot hold an owner")
      }
      Self::AllocError => fmt::Display::fmt(&TryReserveError::AllocError, f),
    }
  }
}

#[cfg(any(feature = "bytemuck", feature = "zerocopy"))]
impl core::error::Error for ByteOwnerErrorKind {}

/// Failure to reinterpret a byte owner as a typed vector handle, which hands the
/// owner back with the [`ByteOwnerErrorKind`] reason.
///
/// For [`Misaligned`](ByteOwnerErrorKind::Misaligned) and
/// [`LengthNotMultiple`](ByteOwnerErrorKind::LengthNotMultiple) the owner has
/// been moved to the heap, borrowed once through `as_ref` there, and moved back
/// out. For the other kinds it was never borrowed.
#[cfg(any(feature = "bytemuck", feature = "zerocopy"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "bytemuck", feature = "zerocopy"))))]
#[derive(Clone, PartialEq, Eq)]
pub struct ByteOwnerError<O> {
  kind: ByteOwnerErrorKind,
  owner: O,
}

#[cfg(any(feature = "bytemuck", feature = "zerocopy"))]
impl<O> ByteOwnerError<O> {
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[inline]
  pub(crate) const fn new(kind: ByteOwnerErrorKind, owner: O) -> Self {
    Self { kind, owner }
  }

  /// Returns the reason the typed byte-owner conversion failed.
  #[inline]
  pub const fn kind(&self) -> ByteOwnerErrorKind {
    self.kind
  }

  /// Borrows the owner returned with this error.
  #[inline]
  pub const fn owner(&self) -> &O {
    &self.owner
  }

  /// Unwraps the owner returned with this error.
  #[inline]
  pub fn into_owner(self) -> O {
    self.owner
  }
}

#[cfg(any(feature = "bytemuck", feature = "zerocopy"))]
impl<O> fmt::Debug for ByteOwnerError<O> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_struct("ByteOwnerError")
      .field("kind", &self.kind)
      .finish_non_exhaustive()
  }
}

#[cfg(any(feature = "bytemuck", feature = "zerocopy"))]
impl<O> fmt::Display for ByteOwnerError<O> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Display::fmt(&self.kind, f)
  }
}

#[cfg(any(feature = "bytemuck", feature = "zerocopy"))]
impl<O> core::error::Error for ByteOwnerError<O> {}

#[cfg(all(feature = "bytemuck", any(feature = "std", feature = "alloc")))]
pub(crate) fn cast_bytemuck_bytes<T: bytemuck::AnyBitPattern>(
  bytes: &[u8],
) -> Result<&[T], ByteOwnerErrorKind> {
  if size_of::<T>() == 0 {
    return Err(ByteOwnerErrorKind::ZeroSizedType);
  }
  bytemuck::try_cast_slice(bytes).map_err(|err| match err {
    bytemuck::PodCastError::TargetAlignmentGreaterAndInputNotAligned => {
      ByteOwnerErrorKind::Misaligned
    }
    bytemuck::PodCastError::OutputSliceWouldHaveSlop => ByteOwnerErrorKind::LengthNotMultiple,
    bytemuck::PodCastError::SizeMismatch | bytemuck::PodCastError::AlignmentMismatch => {
      unreachable!("slice casts never produce scalar size or exact-alignment mismatches")
    }
  })
}

#[cfg(all(feature = "zerocopy", any(feature = "std", feature = "alloc")))]
pub(crate) fn cast_zerocopy_bytes<T: zerocopy::FromBytes + zerocopy::Immutable>(
  bytes: &[u8],
) -> Result<&[T], ByteOwnerErrorKind> {
  let Some(elem_size) = core::num::NonZeroUsize::new(size_of::<T>()) else {
    return Err(ByteOwnerErrorKind::ZeroSizedType);
  };
  let elem_len = bytes.len() / elem_size;
  match <[T] as zerocopy::FromBytes>::ref_from_bytes_with_elems(bytes, elem_len) {
    Ok(values) => Ok(values),
    Err(zerocopy::CastError::Alignment(_)) => Err(ByteOwnerErrorKind::Misaligned),
    Err(zerocopy::CastError::Size(_)) => Err(ByteOwnerErrorKind::LengthNotMultiple),
    Err(zerocopy::CastError::Validity(infallible)) => match infallible {},
  }
}

/// Why a conversion was not made.
///
/// Each conversion can give [`AllocError`](Self::AllocError), and beside it:
///
/// | Conversion | Kinds |
/// | --- | --- |
/// | `try_from_vec`, `try_from_shared_vec`, `try_from_boxed_slice` and `try_from_owner_in`, of every handle | [`Unrepresentable`](Self::Unrepresentable) |
/// | `try_into_mut_in` and `try_into_vec_in`, of the immutable handles | [`Shared`](Self::Shared), [`ReadOnly`](Self::ReadOnly) |
/// | `try_freeze` and `try_freeze_shared`, of the mutable handles | [`Unrepresentable`](Self::Unrepresentable), and [`Shared`](Self::Shared) for a handle of two words |
/// | `try_into_vec`, of the thin handles | [`Shared`](Self::Shared), and [`Unrepresentable`](Self::Unrepresentable) for an empty handle |
///
/// Where two reasons hold, the one that lasts is given: a conversion says
/// [`Shared`](Self::Shared) only if it can be made once the other handles are gone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ConversionErrorKind {
  /// The target cannot hold the value: its budget is too small, the value is too long, or the target
  /// has no place for something that the value needs.
  Unrepresentable,
  /// Other handles share the storage, which the conversion needs for itself.
  Shared,
  /// The storage can only be read: it is a static slice, an `Arc` or an owner of the caller's.
  ReadOnly,
  /// The allocator could not provide the memory.
  AllocError,
}

impl fmt::Display for ConversionErrorKind {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Unrepresentable => f.write_str("the target cannot hold the value"),
      Self::Shared => f.write_str("other handles share the storage"),
      Self::ReadOnly => f.write_str("the storage is read-only"),
      Self::AllocError => fmt::Display::fmt(&TryReserveError::AllocError, f),
    }
  }
}

impl core::error::Error for ConversionErrorKind {}

/// A conversion that was not made. It gives the value back as it was, and says why.
///
/// A conversion that works for every allocator returns it, since for an arena refused memory is an
/// ordinary event.
///
/// ```
/// # #[cfg(any(feature = "std", feature = "alloc"))]
/// # fn run() {
/// use packvec::{ConversionErrorKind, LocalThinVec};
///
/// let error = LocalThinVec::try_from_vec(vec![(); usize::MAX]).unwrap_err();
/// assert_eq!(error.kind(), ConversionErrorKind::Unrepresentable);
/// assert_eq!(error.into_value().len(), usize::MAX);
/// # }
/// # #[cfg(any(feature = "std", feature = "alloc"))]
/// # run();
/// ```
pub struct ConversionError<V> {
  value: V,
  refusal: Refusal,
}

// The kind, with the layout that `handle_alloc_error` asks for.
#[cfg_attr(
  not(any(feature = "std", feature = "alloc")),
  allow(
    dead_code,
    reason = "without an allocator no conversion returns the error"
  )
)]
#[derive(Clone, Copy)]
pub(crate) enum Refusal {
  Shape,
  Shared,
  ReadOnly,
  Memory(core::alloc::Layout),
}

impl<V> ConversionError<V> {
  /// Returns why the conversion was not made.
  #[inline]
  pub const fn kind(&self) -> ConversionErrorKind {
    match self.refusal {
      Refusal::Shape => ConversionErrorKind::Unrepresentable,
      Refusal::Shared => ConversionErrorKind::Shared,
      Refusal::ReadOnly => ConversionErrorKind::ReadOnly,
      Refusal::Memory(_) => ConversionErrorKind::AllocError,
    }
  }

  /// Borrows the value.
  #[inline]
  pub const fn value(&self) -> &V {
    &self.value
  }

  /// Returns the value as it was before the conversion.
  #[inline]
  pub fn into_value(self) -> V {
    self.value
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<V> ConversionError<V> {
  #[inline]
  pub(crate) const fn new(value: V, refusal: Refusal) -> Self {
    Self { value, refusal }
  }

  /// The target cannot hold `value`.
  #[inline]
  pub(crate) const fn unrepresentable(value: V) -> Self {
    Self {
      value,
      refusal: Refusal::Shape,
    }
  }

  /// The allocator refused a request for `layout`.
  #[inline]
  pub(crate) const fn refused(value: V, layout: core::alloc::Layout) -> Self {
    Self {
      value,
      refusal: Refusal::Memory(layout),
    }
  }
}

impl<V> ConversionError<V> {
  #[inline]
  pub(crate) fn map<W>(self, f: impl FnOnce(V) -> W) -> ConversionError<W> {
    ConversionError {
      value: f(self.value),
      refusal: self.refusal,
    }
  }

  /// The value, for code whose own error does not say why it comes back. Refused memory ends the
  /// process here, by `handle_alloc_error`, as in std.
  #[inline]
  pub(crate) fn unfit(self) -> V {
    #[cfg(any(feature = "std", feature = "alloc"))]
    if let Refusal::Memory(layout) = self.refusal {
      std::alloc::handle_alloc_error(layout);
    }
    self.value
  }
}

#[cfg(any(
  all(feature = "pyo3", feature = "std"),
  all(feature = "wasm", packvec_atomic)
))]
impl ConversionError<std::vec::Vec<u8>> {
  /// Why a vector was not taken over, for Python and JavaScript, which have an error for refused
  /// memory. `available` is the longest one that the handle takes.
  pub(crate) fn into_reserve_error(self, available: usize) -> TryReserveError {
    match self.kind() {
      ConversionErrorKind::AllocError => TryReserveError::AllocError,
      // A vector is its owner's alone, so nothing else keeps it out.
      _ => TryReserveError::Bounded(TryPutError::new(self.value.len(), available)),
    }
  }
}

impl<V> fmt::Debug for ConversionError<V> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_struct("ConversionError")
      .field("kind", &self.kind())
      .finish_non_exhaustive()
  }
}

impl<V> fmt::Display for ConversionError<V> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Display::fmt(&self.kind(), f)
  }
}

impl<V> core::error::Error for ConversionError<V> {}

/// A byte index that does not lie on a UTF-8 character boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InvalidCharBoundary {
  index: usize,
}

impl InvalidCharBoundary {
  /// Creates the error for a byte `index` that is not a UTF-8 character boundary.
  #[inline]
  pub const fn new(index: usize) -> Self {
    Self { index }
  }

  /// Returns the byte index that was not on a UTF-8 character boundary.
  #[inline]
  pub const fn index(&self) -> usize {
    self.index
  }
}

impl fmt::Display for InvalidCharBoundary {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(
      f,
      "index {} does not lie on a UTF-8 character boundary",
      self.index
    )
  }
}

impl core::error::Error for InvalidCharBoundary {}

#[cfg(feature = "std")]
impl From<InvalidCharBoundary> for std::io::Error {
  fn from(error: InvalidCharBoundary) -> Self {
    Self::new(std::io::ErrorKind::InvalidInput, error)
  }
}

/// The error of a UTF-8 index or range operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Utf8IndexError {
  /// An endpoint does not lie on a UTF-8 character boundary.
  ///
  /// smol-bytes spells this variant `InvalidCharBoundary { index }`. The crate's enum variants
  /// are unit or newtype, so the index is in [`InvalidCharBoundary`].
  InvalidCharBoundary(InvalidCharBoundary),
  /// A single byte index was outside the visible bounds.
  IndexOutOfBounds(OutOfBounds),
  /// A byte range was reversed, overflowed `usize`, or ended past the visible bounds.
  RangeOutOfBounds(RangeOutOfBounds),
}

impl fmt::Display for Utf8IndexError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::InvalidCharBoundary(error) => fmt::Display::fmt(error, f),
      Self::IndexOutOfBounds(error) => fmt::Display::fmt(error, f),
      Self::RangeOutOfBounds(error) => fmt::Display::fmt(error, f),
    }
  }
}

impl core::error::Error for Utf8IndexError {
  fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
    match self {
      Self::InvalidCharBoundary(error) => Some(error),
      Self::IndexOutOfBounds(error) => Some(error),
      Self::RangeOutOfBounds(error) => Some(error),
    }
  }
}

impl From<InvalidCharBoundary> for Utf8IndexError {
  fn from(error: InvalidCharBoundary) -> Self {
    Self::InvalidCharBoundary(error)
  }
}

impl From<OutOfBounds> for Utf8IndexError {
  fn from(error: OutOfBounds) -> Self {
    Self::IndexOutOfBounds(error)
  }
}

impl From<RangeOutOfBounds> for Utf8IndexError {
  fn from(error: RangeOutOfBounds) -> Self {
    Self::RangeOutOfBounds(error)
  }
}

#[cfg(feature = "std")]
impl From<Utf8IndexError> for std::io::Error {
  fn from(error: Utf8IndexError) -> Self {
    Self::new(std::io::ErrorKind::InvalidInput, error)
  }
}

/// The error of a UTF-8 buffer editing operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Utf8EditError {
  /// The requested byte index or range is invalid.
  Index(Utf8IndexError),
  /// The handle could not make room for the result.
  Capacity(TryReserveError),
}

impl fmt::Display for Utf8EditError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Index(error) => fmt::Display::fmt(error, f),
      Self::Capacity(error) => fmt::Display::fmt(error, f),
    }
  }
}

impl core::error::Error for Utf8EditError {
  fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
    match self {
      Self::Index(error) => Some(error),
      Self::Capacity(error) => Some(error),
    }
  }
}

impl From<Utf8IndexError> for Utf8EditError {
  fn from(error: Utf8IndexError) -> Self {
    Self::Index(error)
  }
}

impl From<InvalidCharBoundary> for Utf8EditError {
  fn from(error: InvalidCharBoundary) -> Self {
    Self::Index(error.into())
  }
}

impl From<OutOfBounds> for Utf8EditError {
  fn from(error: OutOfBounds) -> Self {
    Self::Index(error.into())
  }
}

impl From<RangeOutOfBounds> for Utf8EditError {
  fn from(error: RangeOutOfBounds) -> Self {
    Self::Index(error.into())
  }
}

impl From<TryReserveError> for Utf8EditError {
  fn from(error: TryReserveError) -> Self {
    Self::Capacity(error)
  }
}

impl From<TryPutError> for Utf8EditError {
  fn from(error: TryPutError) -> Self {
    Self::Capacity(error.into())
  }
}

/// The error of fallible formatting via `try_write_fmt` on a byte or UTF-8 buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Utf8FormatError {
  /// Formatting exceeded capacity limits, overflowed `isize::MAX`, or failed to allocate.
  Capacity(TryReserveError),
  /// The formatter returned an error unrelated to capacity.
  Formatter(core::fmt::Error),
}

impl fmt::Display for Utf8FormatError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Capacity(error) => fmt::Display::fmt(error, f),
      Self::Formatter(error) => fmt::Display::fmt(error, f),
    }
  }
}

impl core::error::Error for Utf8FormatError {
  fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
    match self {
      Self::Capacity(error) => Some(error),
      Self::Formatter(error) => Some(error),
    }
  }
}

impl From<TryReserveError> for Utf8FormatError {
  fn from(error: TryReserveError) -> Self {
    Self::Capacity(error)
  }
}

impl From<TryPutError> for Utf8FormatError {
  fn from(error: TryPutError) -> Self {
    Self::Capacity(error.into())
  }
}

impl From<core::fmt::Error> for Utf8FormatError {
  fn from(error: core::fmt::Error) -> Self {
    Self::Formatter(error)
  }
}

/// An owned byte container that failed UTF-8 validation.
///
/// The original bytes are retained so callers can inspect or recover the
/// exact input without copying or changing its storage strategy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FromUtf8Error<B> {
  bytes: B,
  error: core::str::Utf8Error,
}

impl<B> FromUtf8Error<B> {
  #[inline]
  pub(crate) const fn new(bytes: B, error: core::str::Utf8Error) -> Self {
    Self { bytes, error }
  }

  /// Returns the UTF-8 validation error.
  #[inline]
  pub const fn utf8_error(&self) -> core::str::Utf8Error {
    self.error
  }

  /// Recovers the original bytes.
  #[inline]
  pub fn into_bytes(self) -> B {
    self.bytes
  }
}

impl<B> FromUtf8Error<B>
where
  B: AsRef<[u8]>,
{
  /// Returns the original bytes without consuming the error.
  #[inline]
  pub fn as_bytes(&self) -> &[u8] {
    self.bytes.as_ref()
  }
}

impl<B> fmt::Display for FromUtf8Error<B> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(f, "invalid UTF-8: {}", self.error)
  }
}

impl<B: fmt::Debug> core::error::Error for FromUtf8Error<B> {
  fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
    Some(&self.error)
  }
}

#[cfg(feature = "std")]
impl<B: fmt::Debug + Send + Sync + 'static> From<FromUtf8Error<B>> for std::io::Error {
  fn from(error: FromUtf8Error<B>) -> Self {
    Self::new(std::io::ErrorKind::InvalidData, error)
  }
}

/// The error of converting a raw byte slice into a UTF-8 handle.
///
/// Combines UTF-8 validation and handle-capacity errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FromBytesError {
  /// The bytes are not valid UTF-8.
  InvalidUtf8(core::str::Utf8Error),
  /// The handle could not make room for the validated text.
  ///
  /// smol-bytes names this variant `TooLarge`. It holds a [`TryReserveError`] here, which also
  /// reports an allocation that failed.
  Capacity(TryReserveError),
}

impl fmt::Display for FromBytesError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::InvalidUtf8(error) => write!(f, "invalid UTF-8: {error}"),
      Self::Capacity(error) => fmt::Display::fmt(error, f),
    }
  }
}

impl core::error::Error for FromBytesError {
  fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
    match self {
      Self::InvalidUtf8(error) => Some(error),
      Self::Capacity(error) => Some(error),
    }
  }
}

impl From<core::str::Utf8Error> for FromBytesError {
  fn from(error: core::str::Utf8Error) -> Self {
    Self::InvalidUtf8(error)
  }
}

impl From<TryReserveError> for FromBytesError {
  fn from(error: TryReserveError) -> Self {
    Self::Capacity(error)
  }
}

impl From<TryPutError> for FromBytesError {
  fn from(error: TryPutError) -> Self {
    Self::Capacity(error.into())
  }
}

#[cfg(feature = "std")]
impl From<FromBytesError> for std::io::Error {
  fn from(error: FromBytesError) -> Self {
    Self::new(std::io::ErrorKind::InvalidInput, error)
  }
}
