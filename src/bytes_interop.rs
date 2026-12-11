//! Interoperability with `bytes` 1.12: direct trait implementations and zero-copy conversions.

#[cfg(feature = "std")]
use std::io::IoSlice;

use crate::{
  Buf, BufMut, InlineSize, TryCopyToBytesError, TryGetError, TryPutError, Vec, VecMut,
  buf::{UninitSlice, panic_advance},
};
#[cfg(packvec_atomic)]
use crate::{Bytes, BytesMut, FromUtf8Error, Utf8Bytes, Utf8BytesMut};
use crate::{Utf8Vec, compat::FromBytes};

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
/// copying.
///
/// Empty handles produce `bytes::Bytes::new()` without allocating. Static and heap windows
/// transfer into the default layout without copying and wrap the handle as an owner in
/// `bytes::Bytes`. Inline handles copy their bytes.
impl<S: InlineSize> From<Vec<u8, S>> for bytes::Bytes {
  #[inline]
  fn from(value: Vec<u8, S>) -> Self {
    if value.is_empty() {
      return Self::new();
    }
    if let Some(slice) = value.as_static_slice() {
      return Self::from_static(slice);
    }
    match value.try_into_default() {
      Ok(bytes) => Self::from_owner(bytes),
      Err(inline) => Self::copy_from_slice(&inline),
    }
  }
}

/// Converts `bytes::Bytes` into [`Bytes`] without copying.
///
/// Empty values produce [`Bytes::new()`](Vec::new) without allocating. Non-empty values wrap
/// the `bytes::Bytes` handle via [`Bytes::from_owner`](Vec::from_owner), preserving the backing
/// memory address and keeping it pinned until the final clone drops.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "bytes", packvec_atomic))))]
impl From<bytes::Bytes> for Bytes {
  #[inline]
  fn from(value: bytes::Bytes) -> Self {
    if value.is_empty() {
      return Self::new();
    }
    Self::from_owner(value)
  }
}

/// Freezes `bytes::BytesMut` and adopts it into [`Bytes`] without copying.
///
/// Empty buffers produce [`Bytes::new()`](Vec::new) without freezing or allocating.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "bytes", packvec_atomic))))]
impl From<bytes::BytesMut> for Bytes {
  #[inline]
  fn from(value: bytes::BytesMut) -> Self {
    if value.is_empty() {
      return Self::new();
    }
    Self::from(value.freeze())
  }
}

/// Freezes [`BytesMut`] into `bytes::Bytes`, adopting heap windows without copying.
///
/// Empty buffers produce `bytes::Bytes::new()` without allocating.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "bytes", packvec_atomic))))]
impl From<BytesMut> for bytes::Bytes {
  #[inline]
  fn from(value: BytesMut) -> Self {
    if value.is_empty() {
      return Self::new();
    }
    Self::from(value.freeze())
  }
}

/// Unwraps any [`Utf8Vec<S>`](Utf8Vec) into `bytes::Bytes`, preserving static and heap storage
/// without copying.
impl<S: InlineSize> From<Utf8Vec<S>> for bytes::Bytes {
  #[inline]
  fn from(value: Utf8Vec<S>) -> Self {
    Self::from(value.into_bytes())
  }
}

/// Freezes [`Utf8BytesMut`] into `bytes::Bytes`, adopting heap storage without copying.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "bytes", packvec_atomic))))]
impl From<Utf8BytesMut> for bytes::Bytes {
  #[inline]
  fn from(value: Utf8BytesMut) -> Self {
    Self::from(value.into_bytes())
  }
}

/// Validates and adopts `bytes::Bytes` as [`Utf8Bytes`] without copying.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "bytes", packvec_atomic))))]
impl TryFrom<bytes::Bytes> for Utf8Bytes {
  type Error = FromUtf8Error<bytes::Bytes>;

  #[inline]
  fn try_from(value: bytes::Bytes) -> Result<Self, Self::Error> {
    if let Err(error) = crate::utf8::validate_utf8(value.as_ref()) {
      return Err(FromUtf8Error::new(value, error));
    }
    // SAFETY: `value.as_ref()` was just validated as UTF-8, and `Bytes::from` adopts those
    // exact bytes without modifying them.
    Ok(unsafe { Self::from_utf8_unchecked(Bytes::from(value)) })
  }
}

/// Validates, freezes, and adopts `bytes::BytesMut` as [`Utf8Bytes`] without copying.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "bytes", packvec_atomic))))]
impl TryFrom<bytes::BytesMut> for Utf8Bytes {
  type Error = FromUtf8Error<bytes::BytesMut>;

  #[inline]
  fn try_from(value: bytes::BytesMut) -> Result<Self, Self::Error> {
    if let Err(error) = crate::utf8::validate_utf8(value.as_ref()) {
      return Err(FromUtf8Error::new(value, error));
    }
    // SAFETY: `value.as_ref()` was just validated as UTF-8, and `Bytes::from` freezes and
    // adopts those exact bytes without modifying them.
    Ok(unsafe { Self::from_utf8_unchecked(Bytes::from(value)) })
  }
}

/// Reads from the cursor, matching [`Buf`] for [`Vec<u8, S>`](Vec).
///
/// `copy_to_bytes` splits static and heap windows without copying and returns them wrapped as
/// `bytes::Bytes`.
impl<S: InlineSize> bytes::Buf for Vec<u8, S> {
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
    if let Some(bytes) = S::as_default_vec(self) {
      return bytes::Bytes::from(bytes.split_to(len));
    }
    if let Some(frame) = self.split_to_default(len) {
      return bytes::Bytes::from(frame);
    }
    let copy = bytes::Bytes::copy_from_slice(&self.as_slice()[..len]);
    <Self>::advance(self, len);
    copy
  }
}

/// Reads from the front, matching [`Buf`] for [`VecMut<u8, S>`](VecMut).
impl<S: InlineSize> bytes::Buf for VecMut<u8, S> {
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
    if len > Bytes::INLINE_CAPACITY {
      if let Some(buffer) = S::as_default_vec_mut(self) {
        return bytes::Bytes::from(buffer.split_to(len).freeze());
      }
      if let Some(frame) = self.split_to_default(len) {
        return bytes::Bytes::from(frame.freeze());
      }
    }
    let copy = bytes::Bytes::copy_from_slice(&self.as_slice()[..len]);
    <Self>::advance(self, len);
    copy
  }
}

/// Writes after the initialized elements into [`VecMut<u8, S>`](VecMut)'s own storage.
// SAFETY: `packvec::BufMut` shares `bytes::BufMut`'s exact safety contract:
// - `remaining_mut` delegates to `<Self as BufMut>::remaining_mut` (`isize::MAX - len` when
//   growable, inline capacity minus length when bounded).
// - `chunk_mut` converts `&mut packvec::buf::UninitSlice` to `&mut bytes::buf::UninitSlice` via
//   `UninitSlice::uninit(chunk.as_uninit_slice_mut())`; both wrappers have identical invariants
//   (no reads from uninitialized memory and no writes of uninitialized bytes) over the same
//   exclusively borrowed spare slots, empty iff `remaining_mut() == 0`.
// - `advance_mut(cnt)` delegates to `<Self as BufMut>::advance_mut`, which checks `cnt` against the
//   spare capacity and exposes the first `cnt` caller-initialized slots as `u8`.
unsafe impl<S: InlineSize> bytes::BufMut for VecMut<u8, S> {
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
    <Self as BufMut>::put(self, FromBytes::new(src))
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

  #[cfg(feature = "std")]
  #[inline]
  fn chunks_vectored<'a>(&'a self, dst: &mut [IoSlice<'a>]) -> usize {
    bytes::Buf::chunks_vectored(self, dst)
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
    #[cfg(packvec_atomic)]
    {
      Ok(crate::Bytes::from(self.split_to(len)))
    }
    #[cfg(not(packvec_atomic))]
    {
      let copy = crate::Bytes::try_copy_from_slice(&self[..len])?;
      bytes::Buf::advance(self, len);
      Ok(copy)
    }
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

  #[cfg(feature = "std")]
  #[inline]
  fn chunks_vectored<'a>(&'a self, dst: &mut [IoSlice<'a>]) -> usize {
    bytes::Buf::chunks_vectored(self, dst)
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
    #[cfg(packvec_atomic)]
    {
      Ok(crate::Bytes::from(self.split_to(len).freeze()))
    }
    #[cfg(not(packvec_atomic))]
    {
      let copy = crate::Bytes::try_copy_from_slice(&self[..len])?;
      bytes::Buf::advance(self, len);
      Ok(copy)
    }
  }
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
      self.reserve(requested);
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
    <Self as bytes::BufMut>::put_slice(self, src)
  }

  #[inline]
  fn put_bytes(&mut self, val: u8, cnt: usize) {
    <Self as bytes::BufMut>::put_bytes(self, val, cnt)
  }

  #[inline]
  fn put_u8(&mut self, n: u8) {
    <Self as bytes::BufMut>::put_u8(self, n)
  }

  #[inline]
  fn put_i8(&mut self, n: i8) {
    <Self as bytes::BufMut>::put_i8(self, n)
  }
}
