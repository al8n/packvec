//! Interoperability with `bytes` 1.12.2: direct trait implementations and zero-copy conversions.

#[cfg(feature = "std")]
use std::io::IoSlice;

use crate::{
  Buf, BufMut, InlineSize, TryCopyToBytesError, TryGetError, TryPutError, Vec, VecMut,
  buf::{UninitSlice, panic_advance},
};
#[cfg(packvec_atomic)]
use crate::{Bytes, BytesMut, FromUtf8Error, SharedSize, Utf8Bytes, Utf8BytesMut, Utf8VecMut};
use crate::{Utf8Vec, compat::BytesBuf};
use core::alloc::Allocator;

/// Converts `bytes::TryGetError` into [`TryGetError`].
impl From<bytes::TryGetError> for TryGetError {
  #[inline]
  fn from(error: bytes::TryGetError) -> Self {
    Self {
      requested: error.requested,
      available: error.available,
    }
  }
}

/// Converts [`TryGetError`] into `bytes::TryGetError`.
impl From<TryGetError> for bytes::TryGetError {
  #[inline]
  fn from(error: TryGetError) -> Self {
    Self {
      requested: error.requested,
      available: error.available,
    }
  }
}

/// Converts any [`Vec<u8, S>`](Vec) into `bytes::Bytes`, adopting static and heap storage without
/// copying, with every allocator that this compiles for.
///
/// A `bytes::Bytes` that owns the handle may go to any thread and live for ever, and every clone of
/// the handle reaches the one allocator in its block. So the allocator is `Send`, `Sync` and
/// `'static`. A handle over a borrowed arena, or over one that is bound to its thread, is copied
/// instead, by `bytes::Bytes::copy_from_slice(&handle)`.
///
/// ```
/// # #[cfg(all(any(feature = "std", feature = "alloc"), any(target_has_atomic = "ptr", feature = "extra-platforms")))]
/// # {
/// use std::alloc::System;
/// let handle = packvec::Bytes::copy_from_slice_in(&[7; 100], &System);
/// assert_eq!(bytes::Bytes::from(handle), [7; 100][..]);
/// # }
/// ```
///
/// ```compile_fail,E0597
/// use std::alloc::System;
/// let arena = System;
/// let handle = packvec::Bytes::try_copy_from_slice_in(&[7; 100], &arena).unwrap();
/// assert_eq!(bytes::Bytes::from(handle), [7; 100][..]);
/// ```
///
/// Empty handles produce `bytes::Bytes::new()` without allocating. A static window becomes
/// `bytes::Bytes::from_static` of its slice and wraps nothing. A window on a `bytes::Bytes` that
/// this crate adopted becomes a slice of that `bytes::Bytes` and wraps nothing either, so a value
/// that crosses back and forth between the two crates nests no owner. Any other heap window moves
/// into the default layout without copying and becomes the owner of a `bytes::Bytes`. Inline
/// handles copy their bytes.
impl<S: InlineSize, A: Allocator + Send + Sync + 'static> From<Vec<u8, S, A>> for bytes::Bytes {
  #[inline]
  fn from(value: Vec<u8, S, A>) -> Self {
    if value.is_empty() {
      return Self::new();
    }
    if let Some(slice) = value.as_static_slice() {
      return Self::from_static(slice);
    }
    if let Some((stored, range)) = value.foreign_bytes() {
      return stored.slice(range);
    }
    match value.try_into_default() {
      Ok(bytes) => Self::from_owner(bytes),
      Err(inline) => Self::copy_from_slice(&inline),
    }
  }
}

#[cfg(packvec_atomic)]
impl<S: SharedSize> Vec<u8, S> {
  /// Converts `bytes::Bytes` into a handle of any [`SharedSize`] budget, [`crate::typenum::U0`]
  /// included.
  ///
  /// A value that fits inline, an empty one included, is copied inline and the `bytes::Bytes` is
  /// released. A longer value (or any non-empty value at `U0`) is adopted without copying through
  /// the `bytes` owner table, preserving the backing memory address until the final clone drops.
  /// Converting the handle back into `bytes::Bytes` returns a slice of the adopted value instead
  /// of wrapping it again.
  ///
  /// At [`DefaultSize`](crate::DefaultSize) this behaves identically to `From<bytes::Bytes>`.
  #[cfg_attr(docsrs, doc(cfg(all(feature = "bytes", packvec_atomic))))]
  #[inline]
  pub fn from_shared_bytes(value: bytes::Bytes) -> Self {
    match Self::try_inline_from_slice(&value) {
      Some(inline) => inline,
      None => Self::try_from_bytes_owner(value)
        .unwrap_or_else(|_| unreachable!("a SharedSize handle holds any bytes::Bytes")),
    }
  }

  /// Converts `bytes::BytesMut` into a handle of any [`SharedSize`] budget, [`crate::typenum::U0`]
  /// included.
  ///
  /// A buffer that fits inline, an empty one included, is copied inline without freezing it. A
  /// longer buffer (or any non-empty buffer at `U0`) is frozen and adopted without copying, as
  /// [`Self::from_shared_bytes`] adopts.
  ///
  /// At [`DefaultSize`](crate::DefaultSize) this behaves identically to `From<bytes::BytesMut>`.
  #[cfg_attr(docsrs, doc(cfg(all(feature = "bytes", packvec_atomic))))]
  #[inline]
  pub fn from_shared_bytes_mut(value: bytes::BytesMut) -> Self {
    match Self::try_inline_from_slice(&value) {
      Some(inline) => inline,
      None => Self::try_from_bytes_owner(value.freeze())
        .unwrap_or_else(|_| unreachable!("a SharedSize handle holds any bytes::Bytes")),
    }
  }
}

#[cfg(packvec_atomic)]
impl<S: SharedSize> Utf8Vec<S> {
  /// Validates `bytes::Bytes` as UTF-8 and converts it into a handle of any [`SharedSize`] budget,
  /// [`crate::typenum::U0`] included.
  ///
  /// A value that fits inline, an empty one included, is copied inline; a longer value (or any
  /// non-empty value at `U0`) is adopted without copying through [`Vec::from_shared_bytes`].
  /// Converting back into `bytes::Bytes` preserves the adopted value without wrapping it again.
  ///
  /// # Errors
  ///
  /// Returns [`FromUtf8Error`] carrying the original `bytes::Bytes` unchanged without allocating
  /// if validation fails.
  #[cfg_attr(docsrs, doc(cfg(all(feature = "bytes", packvec_atomic))))]
  #[inline]
  pub fn try_from_shared_bytes(value: bytes::Bytes) -> Result<Self, FromUtf8Error<bytes::Bytes>> {
    if let Err(error) = crate::utf8::validate_utf8(value.as_ref()) {
      return Err(FromUtf8Error::new(value, error));
    }
    Ok(
      Self::from_utf8(Vec::<u8, S>::from_shared_bytes(value))
        .unwrap_or_else(|_| unreachable!("validated UTF-8 before adoption")),
    )
  }

  /// Validates `bytes::BytesMut` as UTF-8 and converts it into a handle of any [`SharedSize`]
  /// budget, [`crate::typenum::U0`] included.
  ///
  /// A buffer that fits inline, an empty one included, is copied inline without freezing it; a
  /// longer buffer (or any non-empty buffer at `U0`) is frozen and adopted without copying through
  /// [`Vec::from_shared_bytes_mut`].
  ///
  /// # Errors
  ///
  /// Returns [`FromUtf8Error`] carrying the original `bytes::BytesMut` unchanged without freezing
  /// or allocating if validation fails.
  #[cfg_attr(docsrs, doc(cfg(all(feature = "bytes", packvec_atomic))))]
  #[inline]
  pub fn try_from_shared_bytes_mut(
    value: bytes::BytesMut,
  ) -> Result<Self, FromUtf8Error<bytes::BytesMut>> {
    if let Err(error) = crate::utf8::validate_utf8(value.as_ref()) {
      return Err(FromUtf8Error::new(value, error));
    }
    Ok(
      Self::from_utf8(Vec::<u8, S>::from_shared_bytes_mut(value))
        .unwrap_or_else(|_| unreachable!("validated UTF-8 before adoption")),
    )
  }
}

/// Converts `bytes::Bytes` into [`Bytes`].
///
/// A value that fits inline, an empty one included, is copied inline, as the crate's own
/// `copy_to_bytes` copies a short frame, and the `bytes::Bytes` is released. A longer value is
/// adopted without copying, as [`Bytes::from_owner`](Vec::from_owner) adopts an owner, preserving
/// the backing memory address and keeping it pinned until the final clone drops. The conversion
/// back into `bytes::Bytes` returns a slice of the adopted value instead of wrapping it again.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "bytes", packvec_atomic))))]
impl From<bytes::Bytes> for Bytes {
  #[inline]
  fn from(value: bytes::Bytes) -> Self {
    Self::from_shared_bytes(value)
  }
}

/// Converts `bytes::Bytes` into a zero-inline handle without copying non-empty payloads, as
/// [`Vec::from_shared_bytes`] does.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "bytes", packvec_atomic))))]
impl From<bytes::Bytes> for Vec<u8, typenum::U0> {
  #[inline]
  fn from(value: bytes::Bytes) -> Self {
    Self::from_shared_bytes(value)
  }
}

/// Converts `bytes::BytesMut` into [`Bytes`].
///
/// A buffer that fits inline, an empty one included, is copied inline without freezing it. A
/// longer buffer is frozen and adopted without copying, as `From<bytes::Bytes>` adopts.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "bytes", packvec_atomic))))]
impl From<bytes::BytesMut> for Bytes {
  #[inline]
  fn from(value: bytes::BytesMut) -> Self {
    Self::from_shared_bytes_mut(value)
  }
}

/// Converts `bytes::BytesMut` into a zero-inline handle without copying non-empty payloads, as
/// [`Vec::from_shared_bytes_mut`] does.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "bytes", packvec_atomic))))]
impl From<bytes::BytesMut> for Vec<u8, typenum::U0> {
  #[inline]
  fn from(value: bytes::BytesMut) -> Self {
    Self::from_shared_bytes_mut(value)
  }
}

/// Freezes [`BytesMut`] into `bytes::Bytes`, adopting heap windows without copying, over an allocator
/// that is `Send`, `Sync` and `'static`, as `From<Vec<u8, S, A>>` asks. The buffer freezes in its own
/// allocator, whose refusal ends the process.
///
/// Empty buffers produce `bytes::Bytes::new()` without allocating.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "bytes", packvec_atomic))))]
impl<A: Allocator + Send + Sync + 'static> From<BytesMut<A>> for bytes::Bytes {
  #[inline]
  fn from(value: BytesMut<A>) -> Self {
    if value.is_empty() {
      return Self::new();
    }
    Self::from(value.freeze())
  }
}

/// Freezes a zero-inline [`VecMut`] into `bytes::Bytes`, adopting heap windows without copying,
/// over an allocator that is `Send`, `Sync` and `'static`, as `From<BytesMut<A>>` does. The buffer
/// freezes in its own allocator, whose refusal ends the process.
///
/// Empty buffers produce `bytes::Bytes::new()` without allocating.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "bytes", packvec_atomic))))]
impl<A: Allocator + Send + Sync + 'static> From<VecMut<u8, typenum::U0, A>> for bytes::Bytes {
  #[inline]
  fn from(value: VecMut<u8, typenum::U0, A>) -> Self {
    if value.is_empty() {
      return Self::new();
    }
    Self::from(value.freeze())
  }
}

/// Unwraps any [`Utf8Vec<S>`](Utf8Vec) into `bytes::Bytes`, preserving static and heap storage
/// without copying, over an allocator as `From<Vec<u8, S, A>>` asks for.
impl<S: InlineSize, A: Allocator + Send + Sync + 'static> From<Utf8Vec<S, A>> for bytes::Bytes {
  #[inline]
  fn from(value: Utf8Vec<S, A>) -> Self {
    Self::from(value.into_bytes())
  }
}

/// Freezes [`Utf8BytesMut`] into `bytes::Bytes`, adopting heap storage without copying, as
/// `From<BytesMut<A>>` does.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "bytes", packvec_atomic))))]
impl<A: Allocator + Send + Sync + 'static> From<Utf8BytesMut<A>> for bytes::Bytes {
  #[inline]
  fn from(value: Utf8BytesMut<A>) -> Self {
    Self::from(value.into_bytes())
  }
}

/// Freezes a zero-inline [`Utf8VecMut`] into `bytes::Bytes`, adopting heap storage without
/// copying, over an allocator that is `Send`, `Sync` and `'static`, as `From<Utf8BytesMut<A>>`
/// does. The buffer freezes in its own allocator, whose refusal ends the process.
///
/// Empty buffers produce `bytes::Bytes::new()` without allocating.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "bytes", packvec_atomic))))]
impl<A: Allocator + Send + Sync + 'static> From<Utf8VecMut<typenum::U0, A>> for bytes::Bytes {
  #[inline]
  fn from(value: Utf8VecMut<typenum::U0, A>) -> Self {
    Self::from(value.into_bytes())
  }
}

/// Validates `bytes::Bytes` as UTF-8 and converts it as `From<bytes::Bytes>` for [`Bytes`] does:
/// a value that fits inline is copied, and a longer one is adopted without copying.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "bytes", packvec_atomic))))]
impl TryFrom<bytes::Bytes> for Utf8Bytes {
  type Error = FromUtf8Error<bytes::Bytes>;

  #[inline]
  fn try_from(value: bytes::Bytes) -> Result<Self, Self::Error> {
    if let Err(error) = crate::utf8::validate_utf8(value.as_ref()) {
      return Err(FromUtf8Error::new(value, error));
    }
    // SAFETY: `value.as_ref()` was just validated as UTF-8, and `Bytes::from` holds exactly those
    // bytes. It copies a value that fits inline from that same slice. It adopts a longer one
    // through `from_bytes_owner`, which borrows the value through `AsRef` once more after moving it
    // into its block: `bytes::Bytes::as_ref` is the slice of the storage the value points to,
    // which a move does not change, so it returns the bytes validated above.
    Ok(unsafe { Self::from_utf8_unchecked(Bytes::from(value)) })
  }
}

/// Validates `bytes::Bytes` as UTF-8 and adopts non-empty payloads into a zero-inline handle
/// without copying, as [`Utf8Vec::try_from_shared_bytes`] does.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "bytes", packvec_atomic))))]
impl TryFrom<bytes::Bytes> for Utf8Vec<typenum::U0> {
  type Error = FromUtf8Error<bytes::Bytes>;

  #[inline]
  fn try_from(value: bytes::Bytes) -> Result<Self, Self::Error> {
    Self::try_from_shared_bytes(value)
  }
}

/// Validates `bytes::BytesMut` as UTF-8 and converts it as `From<bytes::BytesMut>` for [`Bytes`]
/// does: a buffer that fits inline is copied, and a longer one is frozen and adopted without
/// copying.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "bytes", packvec_atomic))))]
impl TryFrom<bytes::BytesMut> for Utf8Bytes {
  type Error = FromUtf8Error<bytes::BytesMut>;

  #[inline]
  fn try_from(value: bytes::BytesMut) -> Result<Self, Self::Error> {
    if let Err(error) = crate::utf8::validate_utf8(value.as_ref()) {
      return Err(FromUtf8Error::new(value, error));
    }
    // SAFETY: `value.as_ref()` was just validated as UTF-8, and `Bytes::from` holds exactly those
    // bytes. It copies a buffer that fits inline from that same slice. It freezes a longer one,
    // and `freeze` keeps the visible bytes in both of `bytes::BytesMut`'s representations, and then
    // adopts the frozen value as `TryFrom<bytes::Bytes>` above does.
    Ok(unsafe { Self::from_utf8_unchecked(Bytes::from(value)) })
  }
}

/// Validates `bytes::BytesMut` as UTF-8 and adopts non-empty buffers into a zero-inline handle
/// without copying, as [`Utf8Vec::try_from_shared_bytes_mut`] does.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "bytes", packvec_atomic))))]
impl TryFrom<bytes::BytesMut> for Utf8Vec<typenum::U0> {
  type Error = FromUtf8Error<bytes::BytesMut>;

  #[inline]
  fn try_from(value: bytes::BytesMut) -> Result<Self, Self::Error> {
    Self::try_from_shared_bytes_mut(value)
  }
}

/// Reads from the cursor, matching [`Buf`] for [`Vec<u8, S>`](Vec), with every allocator.
impl<S: InlineSize, A: Allocator> bytes::Buf for Vec<u8, S, A> {
  #[inline]
  fn remaining(&self) -> usize {
    self.len()
  }

  #[inline]
  fn chunk(&self) -> &[u8] {
    self.as_slice()
  }

  #[cfg(feature = "std")]
  #[inline]
  fn chunks_vectored<'a>(&'a self, dst: &mut [IoSlice<'a>]) -> usize {
    <Self as Buf>::chunks_vectored(self, dst)
  }

  #[inline]
  fn advance(&mut self, cnt: usize) {
    <Self>::advance(self, cnt)
  }

  #[inline]
  fn has_remaining(&self) -> bool {
    !self.is_empty()
  }

  #[inline]
  fn copy_to_slice(&mut self, dst: &mut [u8]) {
    let available = self.len();
    if dst.len() > available {
      panic_advance(&TryGetError {
        requested: dst.len(),
        available,
      });
    }
    dst.copy_from_slice(&self.as_slice()[..dst.len()]);
    <Self>::advance(self, dst.len());
  }

  /// Takes the next `len` bytes out, as a `bytes::Bytes`.
  ///
  /// - **With the default allocator, no copy** from a static slice or a heap block: the frame shares
  ///   the storage, and one allocation wraps it.
  /// - **With any other allocator, no copy from a static slice, and a copy from a heap block.** One
  ///   `impl` for every allocator cannot know that this one is `'static`. Where it is, and `Send` and
  ///   `Sync` too, `bytes::Bytes::from(handle.split_to(len))` copies nothing.
  ///
  /// The default allocator means the type `Global` itself. Bytes that lie in the handle itself are
  /// always copied.
  fn copy_to_bytes(&mut self, len: usize) -> bytes::Bytes {
    let available = self.len();
    if len > available {
      panic_advance(&TryGetError {
        requested: len,
        available,
      });
    }
    if len == 0 {
      return bytes::Bytes::new();
    }
    if let Some(slice) = self.as_static_slice() {
      let frame = bytes::Bytes::from_static(&slice[..len]);
      <Self>::advance(self, len);
      return frame;
    }
    if let Some(bytes) = self.as_default_bytes() {
      return bytes::Bytes::from(bytes.split_to(len));
    }
    if let Some(frame) = self.hand_over(len) {
      return bytes::Bytes::from(frame);
    }
    let copy = bytes::Bytes::copy_from_slice(&self.as_slice()[..len]);
    <Self>::advance(self, len);
    copy
  }
}

/// Reads from the front, matching [`Buf`] for [`VecMut<u8, S>`](VecMut).
/// It works with every allocator.
impl<S: InlineSize, A: Allocator> bytes::Buf for VecMut<u8, S, A> {
  #[inline]
  fn remaining(&self) -> usize {
    self.len()
  }

  #[inline]
  fn chunk(&self) -> &[u8] {
    self.as_slice()
  }

  #[cfg(feature = "std")]
  #[inline]
  fn chunks_vectored<'a>(&'a self, dst: &mut [IoSlice<'a>]) -> usize {
    <Self as Buf>::chunks_vectored(self, dst)
  }

  #[inline]
  fn advance(&mut self, cnt: usize) {
    <Self>::advance(self, cnt)
  }

  #[inline]
  fn has_remaining(&self) -> bool {
    !self.is_empty()
  }

  #[inline]
  fn copy_to_slice(&mut self, dst: &mut [u8]) {
    let available = self.len();
    if dst.len() > available {
      panic_advance(&TryGetError {
        requested: dst.len(),
        available,
      });
    }
    dst.copy_from_slice(&self.as_slice()[..dst.len()]);
    <Self>::advance(self, dst.len());
  }

  /// Takes the next `len` bytes out, as a `bytes::Bytes`.
  ///
  /// - **With the default allocator, no copy** where [`Buf::copy_to_bytes`] of this buffer makes none:
  ///   the frame is split off and frozen, and one allocation wraps it.
  /// - **With any other allocator, a copy.** One `impl` for every allocator cannot know that this one
  ///   is `'static`. Where it is, and `Send`, `Sync` and `Clone` too,
  ///   `bytes::Bytes::from(buffer.split_to(len).freeze())` copies no heap storage at three words or
  ///   more.
  ///
  /// The default allocator means the type `Global` itself.
  fn copy_to_bytes(&mut self, len: usize) -> bytes::Bytes {
    let available = self.len();
    if len > available {
      panic_advance(&TryGetError {
        requested: len,
        available,
      });
    }
    if len == 0 {
      return bytes::Bytes::new();
    }
    #[cfg(packvec_atomic)]
    if len > Bytes::INLINE_CAPACITY
      && let Some(buffer) = self.as_default_bytes_mut()
    {
      return bytes::Bytes::from(buffer.split_to(len).freeze());
    }
    #[cfg(packvec_atomic)]
    if let Some(frame) = self.hand_over(len) {
      return bytes::Bytes::from(frame);
    }
    let copy = bytes::Bytes::copy_from_slice(&self.as_slice()[..len]);
    <Self>::advance(self, len);
    copy
  }
}

/// Writes after the initialized elements into [`VecMut<u8, S>`](VecMut)'s own storage, with every
/// allocator. Refused memory ends the process, as for [`BufMut`], and `try_reserve` before a write
/// avoids that.
// SAFETY: `packvec::BufMut` shares `bytes::BufMut`'s exact safety contract:
// - `remaining_mut` delegates to `<Self as BufMut>::remaining_mut` (`isize::MAX - len` when
//   growable, inline capacity minus length when bounded).
// - `chunk_mut` converts `&mut packvec::buf::UninitSlice` to `&mut bytes::buf::UninitSlice` via
//   `UninitSlice::uninit(chunk.as_uninit_slice_mut())`; both wrappers have identical invariants
//   (no reads from uninitialized memory and no writes of uninitialized bytes) over the same
//   exclusively borrowed spare slots, empty iff `remaining_mut() == 0`.
// - `advance_mut(cnt)` delegates to `<Self as BufMut>::advance_mut`, which checks `cnt` against the
//   spare capacity and exposes the first `cnt` caller-initialized slots as `u8`.
unsafe impl<S: InlineSize, A: Allocator> bytes::BufMut for VecMut<u8, S, A> {
  #[inline]
  fn remaining_mut(&self) -> usize {
    <Self as BufMut>::remaining_mut(self)
  }

  #[inline]
  unsafe fn advance_mut(&mut self, cnt: usize) {
    // SAFETY: The caller initialized the next `cnt` bytes of `chunk_mut()`, and both traits share
    // the same contract.
    unsafe { <Self as BufMut>::advance_mut(self, cnt) }
  }

  #[inline]
  fn has_remaining_mut(&self) -> bool {
    <Self as BufMut>::has_remaining_mut(self)
  }

  #[inline]
  fn chunk_mut(&mut self) -> &mut bytes::buf::UninitSlice {
    let chunk = <Self as BufMut>::chunk_mut(self);
    // SAFETY: `crate::buf::UninitSlice` and `bytes::buf::UninitSlice` have identical invariants,
    // and `uninit` preserves the exclusive borrow lifetime of `chunk`.
    bytes::buf::UninitSlice::uninit(unsafe { chunk.as_uninit_slice_mut() })
  }

  #[inline]
  fn put<T: bytes::Buf>(&mut self, src: T)
  where
    Self: Sized,
  {
    <Self as BufMut>::put(self, BytesBuf::new(src))
  }

  #[inline]
  fn put_slice(&mut self, src: &[u8]) {
    <Self as BufMut>::put_slice(self, src)
  }

  #[inline]
  fn put_bytes(&mut self, val: u8, cnt: usize) {
    <Self as BufMut>::put_bytes(self, val, cnt)
  }

  #[inline]
  fn put_u8(&mut self, n: u8) {
    <Self as BufMut>::put_u8(self, n)
  }

  #[inline]
  fn put_i8(&mut self, n: i8) {
    <Self as BufMut>::put_i8(self, n)
  }
}

/// Reads from `bytes::Bytes` through [`Buf`].
impl Buf for bytes::Bytes {
  #[inline]
  fn remaining(&self) -> usize {
    bytes::Buf::remaining(self)
  }

  #[inline]
  fn chunk(&self) -> &[u8] {
    bytes::Buf::chunk(self)
  }

  #[inline]
  fn advance(&mut self, cnt: usize) {
    bytes::Buf::advance(self, cnt)
  }

  #[inline]
  fn has_remaining(&self) -> bool {
    !self.is_empty()
  }

  #[inline]
  fn copy_to_slice(&mut self, dst: &mut [u8]) {
    bytes::Buf::copy_to_slice(self, dst)
  }

  #[inline]
  fn try_copy_to_slice(&mut self, dst: &mut [u8]) -> Result<(), TryGetError> {
    bytes::Buf::try_copy_to_slice(self, dst).map_err(Into::into)
  }

  fn try_copy_to_bytes(&mut self, len: usize) -> Result<crate::Bytes, TryCopyToBytesError> {
    let available = self.len();
    if len > available {
      return Err(
        TryGetError {
          requested: len,
          available,
        }
        .into(),
      );
    }
    if len == 0 {
      return Ok(crate::Bytes::new());
    }
    // A frame past the inline capacity shares the buffer. A shorter one is copied inline, as the
    // crate's own `copy_to_bytes` copies it, which also covers a build without shared ownership.
    #[cfg(packvec_atomic)]
    if len > crate::Bytes::INLINE_CAPACITY {
      return Ok(crate::Bytes::from_bytes_owner(self.split_to(len)));
    }
    let copy = crate::Bytes::try_copy_from_slice(&self[..len])?;
    bytes::Buf::advance(self, len);
    Ok(copy)
  }
}

/// Reads from `bytes::BytesMut` through [`Buf`].
impl Buf for bytes::BytesMut {
  #[inline]
  fn remaining(&self) -> usize {
    bytes::Buf::remaining(self)
  }

  #[inline]
  fn chunk(&self) -> &[u8] {
    bytes::Buf::chunk(self)
  }

  #[inline]
  fn advance(&mut self, cnt: usize) {
    bytes::Buf::advance(self, cnt)
  }

  #[inline]
  fn has_remaining(&self) -> bool {
    !self.is_empty()
  }

  #[inline]
  fn copy_to_slice(&mut self, dst: &mut [u8]) {
    bytes::Buf::copy_to_slice(self, dst)
  }

  #[inline]
  fn try_copy_to_slice(&mut self, dst: &mut [u8]) -> Result<(), TryGetError> {
    bytes::Buf::try_copy_to_slice(self, dst).map_err(Into::into)
  }

  fn try_copy_to_bytes(&mut self, len: usize) -> Result<crate::Bytes, TryCopyToBytesError> {
    let available = self.len();
    if len > available {
      return Err(
        TryGetError {
          requested: len,
          available,
        }
        .into(),
      );
    }
    if len == 0 {
      return Ok(crate::Bytes::new());
    }
    // As for `bytes::Bytes`: a frame past the inline capacity is frozen and shared, and a shorter
    // one is copied inline.
    #[cfg(packvec_atomic)]
    if len > crate::Bytes::INLINE_CAPACITY {
      return Ok(crate::Bytes::from_bytes_owner(self.split_to(len).freeze()));
    }
    let copy = crate::Bytes::try_copy_from_slice(&self[..len])?;
    bytes::Buf::advance(self, len);
    Ok(copy)
  }
}

#[inline]
fn reserve_bytes_mut(buf: &mut bytes::BytesMut, additional: usize) {
  if additional > buf.capacity() - buf.len() {
    grow_bytes_mut(buf, additional);
  }
}

// Makes room in `buf` for `additional` bytes without letting `bytes::BytesMut::reserve` overflow
// `isize::MAX` when a retained consumed prefix (`advance` or `split_to`) or doubling past
// `isize::MAX / 2` would push the backing vector past `isize::MAX` while `buf.len() + additional`
// still fits in `isize::MAX`.
#[cold]
#[inline(never)]
fn grow_bytes_mut(buf: &mut bytes::BytesMut, additional: usize) {
  let max = isize::MAX as usize;
  let len = buf.len();
  if additional > max - len {
    panic_advance(&TryGetError {
      requested: additional,
      available: max - len,
    });
  }
  if buf.try_reclaim(additional) {
    return;
  }
  let needed = len + additional;
  let old_cap = buf.capacity();
  let quarter_max = max / 4;
  if old_cap <= quarter_max && needed <= quarter_max {
    buf.reserve(additional);
    return;
  }
  let target = old_cap
    .checked_mul(2)
    .map_or(max, |double| double.min(max))
    .max(needed);
  if len == 0 {
    *buf = bytes::BytesMut::new();
    *buf = bytes::BytesMut::with_capacity(target);
    return;
  }
  let mut next = bytes::BytesMut::with_capacity(target);
  next.extend_from_slice(buf);
  *buf = next;
}

/// Writes into `bytes::BytesMut` through [`BufMut`].
// SAFETY: `bytes::BufMut` shares `packvec::BufMut`'s exact safety contract:
// - `remaining_mut` delegates to `<Self as bytes::BufMut>::remaining_mut` (`isize::MAX - len`).
// - `chunk_mut` converts `&mut bytes::buf::UninitSlice` to `&mut crate::buf::UninitSlice` via
//   `UninitSlice::uninit(chunk.as_uninit_slice_mut())`; both wrappers have identical invariants over
//   the same exclusively borrowed spare capacity, empty iff `remaining_mut() == 0`.
// - `advance_mut(cnt)` delegates to `<Self as bytes::BufMut>::advance_mut`, which checks `cnt`
//   against the spare capacity (`cap - len`) and exposes the first `cnt` caller-initialized slots
//   as `u8`.
unsafe impl BufMut for bytes::BytesMut {
  #[inline]
  fn remaining_mut(&self) -> usize {
    <Self as bytes::BufMut>::remaining_mut(self)
  }

  #[inline]
  unsafe fn advance_mut(&mut self, cnt: usize) {
    // SAFETY: The caller initialized the next `cnt` bytes of `chunk_mut()`, and both traits share
    // the same contract.
    unsafe { <Self as bytes::BufMut>::advance_mut(self, cnt) }
  }

  #[inline]
  unsafe fn try_advance_mut(&mut self, cnt: usize) -> Result<(), TryPutError> {
    // `bytes::BytesMut::advance_mut` checks `cnt <= cap - len` (`spare_capacity_mut().len()`), which
    // may be smaller than `remaining_mut()`, so check the current spare capacity first.
    let available = self.spare_capacity_mut().len();
    if cnt > available {
      return Err(TryPutError {
        requested: cnt,
        available,
      });
    }
    // SAFETY: The caller initialized the next `cnt` bytes of `chunk_mut()`, and `cnt <= available`
    // matches `bytes::BytesMut::advance_mut`'s bound.
    unsafe { <Self as bytes::BufMut>::advance_mut(self, cnt) };
    Ok(())
  }

  #[inline]
  fn has_remaining_mut(&self) -> bool {
    <Self as bytes::BufMut>::has_remaining_mut(self)
  }

  #[inline]
  fn chunk_mut(&mut self) -> &mut UninitSlice {
    let max_grow = isize::MAX as usize - self.len();
    if max_grow == 0 {
      return UninitSlice::uninit(self.spare_capacity_mut());
    }
    if self.capacity() == self.len() {
      reserve_bytes_mut(self, usize::min(64, max_grow));
    }
    let chunk = <Self as bytes::BufMut>::chunk_mut(self);
    // SAFETY: `bytes::buf::UninitSlice` and `crate::buf::UninitSlice` have identical invariants,
    // and `uninit` preserves the exclusive borrow lifetime of `chunk`.
    UninitSlice::uninit(unsafe { chunk.as_uninit_slice_mut() })
  }

  fn try_put<T: Buf>(&mut self, mut src: T) -> Result<(), TryPutError>
  where
    Self: Sized,
  {
    let requested = src.remaining();
    let available = <Self as BufMut>::remaining_mut(self);
    if requested > available
      || requested == usize::MAX
      || (requested != 0 && src.chunk().is_empty())
    {
      return Err(TryPutError {
        requested,
        available,
      });
    }
    if src.chunk().len() < requested {
      reserve_bytes_mut(self, requested);
    }
    let mut left = requested;
    while left != 0 {
      let s = src.chunk();
      let cnt = usize::min(s.len(), left);
      if cnt == 0 {
        return Err(TryPutError {
          requested: src.remaining(),
          available: <Self as BufMut>::remaining_mut(self),
        });
      }
      reserve_bytes_mut(self, cnt);
      self.extend_from_slice(&s[..cnt]);
      src.advance(cnt);
      left -= cnt;
      if src.remaining() != left {
        return Err(TryPutError {
          requested: src.remaining(),
          available: <Self as BufMut>::remaining_mut(self),
        });
      }
    }
    Ok(())
  }

  #[inline]
  fn put_slice(&mut self, src: &[u8]) {
    reserve_bytes_mut(self, src.len());
    <Self as bytes::BufMut>::put_slice(self, src)
  }

  #[inline]
  fn put_bytes(&mut self, val: u8, cnt: usize) {
    reserve_bytes_mut(self, cnt);
    <Self as bytes::BufMut>::put_bytes(self, val, cnt)
  }

  #[inline]
  fn put_u8(&mut self, n: u8) {
    reserve_bytes_mut(self, 1);
    <Self as bytes::BufMut>::put_u8(self, n)
  }

  #[inline]
  fn put_i8(&mut self, n: i8) {
    <Self as BufMut>::put_u8(self, n as u8)
  }
}
