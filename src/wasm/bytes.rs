use super::{
  alloc::{
    string::{String, ToString},
    vec::Vec,
  },
  iter::ByteIterator,
};
use js_sys::JsString;
use wasm_bindgen::prelude::*;

use crate::{Buf, BufMut, Bytes, BytesMut, TryPutError, try_checked_range};

/// Concrete `#[wasm_bindgen]` wrapper around [`Bytes`], exported to JavaScript
/// under the class name `Bytes`.
#[wasm_bindgen(js_name = "Bytes")]
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WasmBytes {
  inner: Bytes,
}

impl WasmBytes {
  /// Wraps an existing [`Bytes`] handle without copying.
  #[inline]
  pub const fn from_inner(inner: Bytes) -> Self {
    Self { inner }
  }

  /// Unwraps this wrapper into the underlying [`Bytes`] handle without copying.
  #[inline]
  pub fn into_inner(self) -> Bytes {
    self.inner
  }

  /// Borrows the underlying [`Bytes`] handle.
  #[inline]
  pub const fn as_inner(&self) -> &Bytes {
    &self.inner
  }

  /// Mutably borrows the underlying [`Bytes`] handle.
  #[inline]
  pub fn as_inner_mut(&mut self) -> &mut Bytes {
    &mut self.inner
  }

  /// Borrows the visible bytes as a slice.
  #[inline]
  pub fn as_slice(&self) -> &[u8] {
    self.inner.as_slice()
  }
}

impl From<Bytes> for WasmBytes {
  #[inline]
  fn from(inner: Bytes) -> Self {
    Self { inner }
  }
}

impl From<WasmBytes> for Bytes {
  #[inline]
  fn from(wrapper: WasmBytes) -> Self {
    wrapper.inner
  }
}

impl AsRef<[u8]> for WasmBytes {
  #[inline]
  fn as_ref(&self) -> &[u8] {
    self.inner.as_slice()
  }
}

#[wasm_bindgen(js_class = "Bytes")]
impl WasmBytes {
  /// Creates an empty `Bytes` handle without allocating.
  #[wasm_bindgen(constructor)]
  pub fn new() -> Self {
    Self {
      inner: Bytes::new(),
    }
  }

  /// Copies a byte slice (`Uint8Array` in JavaScript) into a new `Bytes`
  /// handle, using inline storage when it fits.
  #[wasm_bindgen(js_name = "fromBytes")]
  pub fn from_bytes(data: &[u8]) -> Result<WasmBytes, JsError> {
    Bytes::try_copy_from_slice(data)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Validates a JavaScript UTF-16 string (rejecting isolated surrogates) and
  /// copies its UTF-8 bytes into a new `Bytes` handle.
  #[wasm_bindgen(js_name = "fromUtf8")]
  pub fn from_utf8(s: &JsString) -> Result<WasmBytes, JsError> {
    Bytes::try_from_js_string(s)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Copies the visible bytes into a new byte vector (`Uint8Array` in
  /// JavaScript).
  #[wasm_bindgen(js_name = "toBytes")]
  pub fn to_bytes(&self) -> Vec<u8> {
    self.inner.as_slice().to_vec()
  }

  /// Decodes the visible bytes as UTF-8, returning an error if invalid.
  #[wasm_bindgen(js_name = "decodeUtf8")]
  pub fn decode_utf8(&self) -> Result<String, JsError> {
    crate::utf8::validate_utf8(self.inner.as_slice())
      .map(ToString::to_string)
      .map_err(JsError::from)
  }

  /// Returns the number of visible bytes remaining.
  #[wasm_bindgen(js_name = "len")]
  pub fn len(&self) -> usize {
    self.inner.len()
  }

  /// Returns `true` if no visible bytes remain.
  #[wasm_bindgen(js_name = "isEmpty")]
  pub fn is_empty(&self) -> bool {
    self.inner.is_empty()
  }

  /// Returns `true` if the bytes live inline inside the handle without a heap
  /// allocation.
  #[wasm_bindgen(js_name = "isInline")]
  pub fn is_inline(&self) -> bool {
    self.inner.is_inline_storage()
  }

  /// Returns `true` if the bytes reference external or heap storage.
  #[wasm_bindgen(js_name = "isHeap")]
  pub fn is_heap(&self) -> bool {
    !self.inner.is_inline_storage()
  }

  /// Returns `true` if this handle is inline or uniquely owns its heap
  /// allocation.
  #[wasm_bindgen(js_name = "isUnique")]
  pub fn is_unique(&self) -> bool {
    self.inner.is_unique()
  }

  /// Returns the number of readable bytes remaining.
  #[wasm_bindgen(js_name = "remaining")]
  pub fn remaining(&self) -> usize {
    Buf::remaining(&self.inner)
  }

  /// Advances the read cursor by `cnt` bytes, leaving `self` unchanged on
  /// out-of-bounds error.
  #[wasm_bindgen(js_name = "advance")]
  pub fn advance(&mut self, cnt: usize) -> Result<(), JsError> {
    self.inner.try_advance(cnt).map_err(JsError::from)
  }

  /// Clears all visible bytes and releases shared storage.
  #[wasm_bindgen(js_name = "clear")]
  pub fn clear(&mut self) {
    self.inner.clear();
  }

  /// Shortens the visible window to at most `new_len` bytes.
  #[wasm_bindgen(js_name = "truncate")]
  pub fn truncate(&mut self, new_len: usize) {
    self.inner.truncate(new_len);
  }

  /// Splits at `at`, returning `[0, at)` and retaining `[at, len)` in `self`.
  #[wasm_bindgen(js_name = "splitTo")]
  pub fn split_to(&mut self, at: usize) -> Result<WasmBytes, JsError> {
    self
      .inner
      .try_split_to(at)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Splits at `at`, returning `[at, len)` and retaining `[0, at)` in `self`.
  #[wasm_bindgen(js_name = "splitOff")]
  pub fn split_off(&mut self, at: usize) -> Result<WasmBytes, JsError> {
    self
      .inner
      .try_split_off(at)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Returns an independent view of `[start, end)`, sharing heap storage when
  /// applicable.
  #[wasm_bindgen(js_name = "slice")]
  pub fn slice(&self, start: usize, end: usize) -> Result<WasmBytes, JsError> {
    self
      .inner
      .try_slice(start..end)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Clones this immutable handle, sharing external or heap storage in `O(1)`.
  #[wasm_bindgen(js_name = "clone")]
  pub fn clone_wasm(&self) -> WasmBytes {
    Self {
      inner: self.inner.clone(),
    }
  }

  /// Copies the visible bytes into an independent mutable [`WasmBytesMut`].
  #[wasm_bindgen(js_name = "toMutable")]
  pub fn to_mutable(&self) -> Result<WasmBytesMut, JsError> {
    BytesMut::try_copy_from_slice(self.inner.as_slice())
      .map(WasmBytesMut::from_inner)
      .map_err(JsError::from)
  }

  /// Reads an unsigned 8-bit integer, advancing the cursor by 1 byte.
  #[wasm_bindgen(js_name = "getU8")]
  pub fn get_u8(&mut self) -> Result<u8, JsError> {
    Buf::try_get_u8(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a signed 8-bit integer, advancing the cursor by 1 byte.
  #[wasm_bindgen(js_name = "getI8")]
  pub fn get_i8(&mut self) -> Result<i8, JsError> {
    Buf::try_get_i8(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a big-endian `u16`, advancing the cursor by 2 bytes.
  #[wasm_bindgen(js_name = "getU16")]
  pub fn get_u16(&mut self) -> Result<u16, JsError> {
    Buf::try_get_u16(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a little-endian `u16`, advancing the cursor by 2 bytes.
  #[wasm_bindgen(js_name = "getU16Le")]
  pub fn get_u16_le(&mut self) -> Result<u16, JsError> {
    Buf::try_get_u16_le(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a big-endian `i16`, advancing the cursor by 2 bytes.
  #[wasm_bindgen(js_name = "getI16")]
  pub fn get_i16(&mut self) -> Result<i16, JsError> {
    Buf::try_get_i16(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a little-endian `i16`, advancing the cursor by 2 bytes.
  #[wasm_bindgen(js_name = "getI16Le")]
  pub fn get_i16_le(&mut self) -> Result<i16, JsError> {
    Buf::try_get_i16_le(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a big-endian `u32`, advancing the cursor by 4 bytes.
  #[wasm_bindgen(js_name = "getU32")]
  pub fn get_u32(&mut self) -> Result<u32, JsError> {
    Buf::try_get_u32(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a little-endian `u32`, advancing the cursor by 4 bytes.
  #[wasm_bindgen(js_name = "getU32Le")]
  pub fn get_u32_le(&mut self) -> Result<u32, JsError> {
    Buf::try_get_u32_le(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a big-endian `i32`, advancing the cursor by 4 bytes.
  #[wasm_bindgen(js_name = "getI32")]
  pub fn get_i32(&mut self) -> Result<i32, JsError> {
    Buf::try_get_i32(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a little-endian `i32`, advancing the cursor by 4 bytes.
  #[wasm_bindgen(js_name = "getI32Le")]
  pub fn get_i32_le(&mut self) -> Result<i32, JsError> {
    Buf::try_get_i32_le(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a big-endian `u64`, advancing the cursor by 8 bytes.
  #[wasm_bindgen(js_name = "getU64")]
  pub fn get_u64(&mut self) -> Result<u64, JsError> {
    Buf::try_get_u64(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a little-endian `u64`, advancing the cursor by 8 bytes.
  #[wasm_bindgen(js_name = "getU64Le")]
  pub fn get_u64_le(&mut self) -> Result<u64, JsError> {
    Buf::try_get_u64_le(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a big-endian `i64`, advancing the cursor by 8 bytes.
  #[wasm_bindgen(js_name = "getI64")]
  pub fn get_i64(&mut self) -> Result<i64, JsError> {
    Buf::try_get_i64(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a little-endian `i64`, advancing the cursor by 8 bytes.
  #[wasm_bindgen(js_name = "getI64Le")]
  pub fn get_i64_le(&mut self) -> Result<i64, JsError> {
    Buf::try_get_i64_le(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a big-endian IEEE754 `f32`, advancing the cursor by 4 bytes.
  #[wasm_bindgen(js_name = "getF32")]
  pub fn get_f32(&mut self) -> Result<f32, JsError> {
    Buf::try_get_f32(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a little-endian IEEE754 `f32`, advancing the cursor by 4 bytes.
  #[wasm_bindgen(js_name = "getF32Le")]
  pub fn get_f32_le(&mut self) -> Result<f32, JsError> {
    Buf::try_get_f32_le(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a big-endian IEEE754 `f64`, advancing the cursor by 8 bytes.
  #[wasm_bindgen(js_name = "getF64")]
  pub fn get_f64(&mut self) -> Result<f64, JsError> {
    Buf::try_get_f64(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a little-endian IEEE754 `f64`, advancing the cursor by 8 bytes.
  #[wasm_bindgen(js_name = "getF64Le")]
  pub fn get_f64_le(&mut self) -> Result<f64, JsError> {
    Buf::try_get_f64_le(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a `width`-byte big-endian unsigned integer (`0 <= width <= 8`).
  #[wasm_bindgen(js_name = "getUint")]
  pub fn get_uint(&mut self, width: usize) -> Result<u64, JsError> {
    Buf::try_get_uint(&mut self.inner, width).map_err(JsError::from)
  }

  /// Reads a `width`-byte little-endian unsigned integer (`0 <= width <= 8`).
  #[wasm_bindgen(js_name = "getUintLe")]
  pub fn get_uint_le(&mut self, width: usize) -> Result<u64, JsError> {
    Buf::try_get_uint_le(&mut self.inner, width).map_err(JsError::from)
  }

  /// Reads a `width`-byte native-endian unsigned integer (`0 <= width <= 8`).
  #[wasm_bindgen(js_name = "getUintNe")]
  pub fn get_uint_ne(&mut self, width: usize) -> Result<u64, JsError> {
    Buf::try_get_uint_ne(&mut self.inner, width).map_err(JsError::from)
  }

  /// Reads a `width`-byte big-endian signed integer (`0 <= width <= 8`).
  #[wasm_bindgen(js_name = "getInt")]
  pub fn get_int(&mut self, width: usize) -> Result<i64, JsError> {
    Buf::try_get_int(&mut self.inner, width).map_err(JsError::from)
  }

  /// Reads a `width`-byte little-endian signed integer (`0 <= width <= 8`).
  #[wasm_bindgen(js_name = "getIntLe")]
  pub fn get_int_le(&mut self, width: usize) -> Result<i64, JsError> {
    Buf::try_get_int_le(&mut self.inner, width).map_err(JsError::from)
  }

  /// Reads a `width`-byte native-endian signed integer (`0 <= width <= 8`).
  #[wasm_bindgen(js_name = "getIntNe")]
  pub fn get_int_ne(&mut self, width: usize) -> Result<i64, JsError> {
    Buf::try_get_int_ne(&mut self.inner, width).map_err(JsError::from)
  }

  /// Returns a JavaScript-protocol [`ByteIterator`] sharing this handle's
  /// storage in `O(1)`.
  #[wasm_bindgen(js_name = "iter")]
  pub fn iter(&self) -> ByteIterator {
    ByteIterator::from_bytes(self.inner.clone())
  }
}

/// Concrete `#[wasm_bindgen]` wrapper around [`BytesMut`], exported to
/// JavaScript under the class name `BytesMut`.
#[wasm_bindgen(js_name = "BytesMut")]
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WasmBytesMut {
  inner: BytesMut,
}

impl WasmBytesMut {
  /// Wraps an existing [`BytesMut`] buffer without copying.
  #[inline]
  pub const fn from_inner(inner: BytesMut) -> Self {
    Self { inner }
  }

  /// Unwraps this wrapper into the underlying [`BytesMut`] buffer without
  /// copying.
  #[inline]
  pub fn into_inner(self) -> BytesMut {
    self.inner
  }

  /// Borrows the underlying [`BytesMut`] buffer.
  #[inline]
  pub const fn as_inner(&self) -> &BytesMut {
    &self.inner
  }

  /// Mutably borrows the underlying [`BytesMut`] buffer.
  #[inline]
  pub fn as_inner_mut(&mut self) -> &mut BytesMut {
    &mut self.inner
  }

  /// Borrows the visible bytes as a slice.
  #[inline]
  pub fn as_slice(&self) -> &[u8] {
    self.inner.as_slice()
  }

  /// Mutably borrows the visible bytes as a slice.
  #[inline]
  pub fn as_mut_slice(&mut self) -> &mut [u8] {
    self.inner.as_mut_slice()
  }
}

impl From<BytesMut> for WasmBytesMut {
  #[inline]
  fn from(inner: BytesMut) -> Self {
    Self { inner }
  }
}

impl From<WasmBytesMut> for BytesMut {
  #[inline]
  fn from(wrapper: WasmBytesMut) -> Self {
    wrapper.inner
  }
}

impl AsRef<[u8]> for WasmBytesMut {
  #[inline]
  fn as_ref(&self) -> &[u8] {
    self.inner.as_slice()
  }
}

impl AsMut<[u8]> for WasmBytesMut {
  #[inline]
  fn as_mut(&mut self) -> &mut [u8] {
    self.inner.as_mut_slice()
  }
}

#[wasm_bindgen(js_class = "BytesMut")]
impl WasmBytesMut {
  /// Creates an empty `BytesMut` buffer without allocating.
  #[wasm_bindgen(constructor)]
  pub fn new() -> Self {
    Self {
      inner: BytesMut::new(),
    }
  }

  /// Creates an empty `BytesMut` buffer with capacity for at least `capacity`
  /// bytes.
  #[wasm_bindgen(js_name = "withCapacity")]
  pub fn with_capacity(capacity: usize) -> Result<WasmBytesMut, JsError> {
    BytesMut::try_with_capacity(capacity)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Creates a `BytesMut` buffer initialized with `len` zero bytes.
  #[wasm_bindgen(js_name = "zeroed")]
  pub fn zeroed(len: usize) -> Result<WasmBytesMut, JsError> {
    BytesMut::try_zeroed(len)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Copies a byte slice (`Uint8Array` in JavaScript) into a new `BytesMut`
  /// buffer, using inline storage when it fits.
  #[wasm_bindgen(js_name = "fromBytes")]
  pub fn from_bytes(data: &[u8]) -> Result<WasmBytesMut, JsError> {
    BytesMut::try_copy_from_slice(data)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Validates a JavaScript UTF-16 string (rejecting isolated surrogates) and
  /// copies its UTF-8 bytes into a new `BytesMut` buffer.
  #[wasm_bindgen(js_name = "fromUtf8")]
  pub fn from_utf8(s: &JsString) -> Result<WasmBytesMut, JsError> {
    BytesMut::try_from_js_string(s)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Copies the visible bytes into a new byte vector (`Uint8Array` in
  /// JavaScript).
  #[wasm_bindgen(js_name = "toBytes")]
  pub fn to_bytes(&self) -> Vec<u8> {
    self.inner.as_slice().to_vec()
  }

  /// Decodes the visible bytes as UTF-8, returning an error if invalid.
  #[wasm_bindgen(js_name = "decodeUtf8")]
  pub fn decode_utf8(&self) -> Result<String, JsError> {
    crate::utf8::validate_utf8(self.inner.as_slice())
      .map(ToString::to_string)
      .map_err(JsError::from)
  }

  /// Returns the number of initialized bytes in this view.
  #[wasm_bindgen(js_name = "len")]
  pub fn len(&self) -> usize {
    self.inner.len()
  }

  /// Returns `true` if this view contains no initialized bytes.
  #[wasm_bindgen(js_name = "isEmpty")]
  pub fn is_empty(&self) -> bool {
    self.inner.is_empty()
  }

  /// Returns the capacity of this view without reclaiming or growing.
  #[wasm_bindgen(js_name = "capacity")]
  pub fn capacity(&self) -> usize {
    self.inner.capacity()
  }

  /// Returns `true` if the bytes live inline inside the handle without a heap
  /// allocation.
  #[wasm_bindgen(js_name = "isInline")]
  pub fn is_inline(&self) -> bool {
    self.inner.is_inline_storage()
  }

  /// Returns `true` if the bytes live in a heap window.
  #[wasm_bindgen(js_name = "isHeap")]
  pub fn is_heap(&self) -> bool {
    !self.inner.is_inline_storage()
  }

  /// Attempts to reclaim consumed prefix space in existing storage to fit
  /// `additional` more bytes without allocating.
  #[wasm_bindgen(js_name = "tryReclaim")]
  pub fn try_reclaim(&mut self, additional: usize) -> bool {
    self.inner.try_reclaim(additional)
  }

  /// Returns the number of readable bytes remaining.
  #[wasm_bindgen(js_name = "remaining")]
  pub fn remaining(&self) -> usize {
    Buf::remaining(&self.inner)
  }

  /// Returns the writable byte limit reported by [`BufMut::remaining_mut`].
  #[wasm_bindgen(js_name = "remainingMut")]
  pub fn remaining_mut(&self) -> usize {
    BufMut::remaining_mut(&self.inner)
  }

  /// Advances the read cursor by `cnt` bytes, leaving `self` unchanged on
  /// out-of-bounds error.
  #[wasm_bindgen(js_name = "advance")]
  pub fn advance(&mut self, cnt: usize) -> Result<(), JsError> {
    self.inner.try_advance(cnt).map_err(JsError::from)
  }

  /// Clears all initialized bytes while preserving capacity.
  #[wasm_bindgen(js_name = "clear")]
  pub fn clear(&mut self) {
    self.inner.clear();
  }

  /// Shortens the initialized view to at most `new_len` bytes.
  #[wasm_bindgen(js_name = "truncate")]
  pub fn truncate(&mut self, new_len: usize) {
    self.inner.truncate(new_len);
  }

  /// Reserves capacity for at least `additional` more bytes.
  #[wasm_bindgen(js_name = "reserve")]
  pub fn reserve(&mut self, additional: usize) -> Result<(), JsError> {
    self.inner.try_reserve(additional).map_err(JsError::from)
  }

  /// Resizes the buffer to `new_len` bytes, filling new slots with `value`.
  #[wasm_bindgen(js_name = "resize")]
  pub fn resize(&mut self, new_len: usize, value: u8) -> Result<(), JsError> {
    self.inner.try_resize(new_len, value).map_err(JsError::from)
  }

  /// Splits off and returns `[0, at)`, leaving `[at, len)` in `self`.
  #[wasm_bindgen(js_name = "splitTo")]
  pub fn split_to(&mut self, at: usize) -> Result<WasmBytesMut, JsError> {
    self
      .inner
      .try_split_to(at)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Splits at index `at` (`0 <= at <= capacity()`), returning the right view
  /// and keeping capacity `at` in `self`.
  #[wasm_bindgen(js_name = "splitOff")]
  pub fn split_off(&mut self, at: usize) -> Result<WasmBytesMut, JsError> {
    self
      .inner
      .try_split_off(at)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Splits all initialized bytes into a new `BytesMut`, leaving `self` empty
  /// with any remaining spare capacity.
  #[wasm_bindgen(js_name = "split")]
  pub fn split(&mut self) -> WasmBytesMut {
    Self::from_inner(self.inner.split())
  }

  /// Appends `other` to `self`, merging adjacent heap views in place when
  /// possible.
  #[wasm_bindgen(js_name = "unsplit")]
  pub fn unsplit(&mut self, other: WasmBytesMut) -> Result<(), JsError> {
    if self.inner.is_empty() {
      self.inner = other.inner;
      return Ok(());
    }
    if let Err(other_inner) = self.inner.try_unsplit(other.inner) {
      self
        .inner
        .try_extend_from_slice(other_inner.as_slice())
        .map_err(JsError::from)?;
    }
    Ok(())
  }

  /// Copies `[start, end)` into an independent mutable `BytesMut`.
  #[wasm_bindgen(js_name = "slice")]
  pub fn slice(&self, start: usize, end: usize) -> Result<WasmBytesMut, JsError> {
    let range = try_checked_range(start..end, self.inner.len()).map_err(JsError::from)?;
    BytesMut::try_copy_from_slice(&self.inner.as_slice()[range])
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Returns an independent mutable clone of the visible bytes.
  #[wasm_bindgen(js_name = "clone")]
  pub fn clone_wasm(&self) -> WasmBytesMut {
    Self {
      inner: self.inner.clone(),
    }
  }

  /// Freezes the current contents into an immutable [`WasmBytes`] and resets
  /// `self` to empty.
  ///
  /// If freezing fails on targets without shared allocation ownership, `self`
  /// is left intact.
  #[wasm_bindgen(js_name = "freeze")]
  pub fn freeze(&mut self) -> Result<WasmBytes, JsError> {
    let current = core::mem::take(&mut self.inner);
    match current.try_freeze() {
      Ok(frozen) => Ok(WasmBytes::from_inner(frozen)),
      Err(restored) => {
        let requested = restored.len();
        self.inner = restored;
        Err(JsError::from(TryPutError {
          requested,
          available: Bytes::copy_limit(),
        }))
      }
    }
  }

  /// Alias for [`WasmBytesMut::freeze`] preserving `freezeShared` method parity.
  #[wasm_bindgen(js_name = "freezeShared")]
  pub fn freeze_shared(&mut self) -> Result<WasmBytes, JsError> {
    self.freeze()
  }

  /// Reads an unsigned 8-bit integer, advancing the cursor by 1 byte.
  #[wasm_bindgen(js_name = "getU8")]
  pub fn get_u8(&mut self) -> Result<u8, JsError> {
    Buf::try_get_u8(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a signed 8-bit integer, advancing the cursor by 1 byte.
  #[wasm_bindgen(js_name = "getI8")]
  pub fn get_i8(&mut self) -> Result<i8, JsError> {
    Buf::try_get_i8(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a big-endian `u16`, advancing the cursor by 2 bytes.
  #[wasm_bindgen(js_name = "getU16")]
  pub fn get_u16(&mut self) -> Result<u16, JsError> {
    Buf::try_get_u16(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a little-endian `u16`, advancing the cursor by 2 bytes.
  #[wasm_bindgen(js_name = "getU16Le")]
  pub fn get_u16_le(&mut self) -> Result<u16, JsError> {
    Buf::try_get_u16_le(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a big-endian `i16`, advancing the cursor by 2 bytes.
  #[wasm_bindgen(js_name = "getI16")]
  pub fn get_i16(&mut self) -> Result<i16, JsError> {
    Buf::try_get_i16(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a little-endian `i16`, advancing the cursor by 2 bytes.
  #[wasm_bindgen(js_name = "getI16Le")]
  pub fn get_i16_le(&mut self) -> Result<i16, JsError> {
    Buf::try_get_i16_le(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a big-endian `u32`, advancing the cursor by 4 bytes.
  #[wasm_bindgen(js_name = "getU32")]
  pub fn get_u32(&mut self) -> Result<u32, JsError> {
    Buf::try_get_u32(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a little-endian `u32`, advancing the cursor by 4 bytes.
  #[wasm_bindgen(js_name = "getU32Le")]
  pub fn get_u32_le(&mut self) -> Result<u32, JsError> {
    Buf::try_get_u32_le(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a big-endian `i32`, advancing the cursor by 4 bytes.
  #[wasm_bindgen(js_name = "getI32")]
  pub fn get_i32(&mut self) -> Result<i32, JsError> {
    Buf::try_get_i32(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a little-endian `i32`, advancing the cursor by 4 bytes.
  #[wasm_bindgen(js_name = "getI32Le")]
  pub fn get_i32_le(&mut self) -> Result<i32, JsError> {
    Buf::try_get_i32_le(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a big-endian `u64`, advancing the cursor by 8 bytes.
  #[wasm_bindgen(js_name = "getU64")]
  pub fn get_u64(&mut self) -> Result<u64, JsError> {
    Buf::try_get_u64(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a little-endian `u64`, advancing the cursor by 8 bytes.
  #[wasm_bindgen(js_name = "getU64Le")]
  pub fn get_u64_le(&mut self) -> Result<u64, JsError> {
    Buf::try_get_u64_le(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a big-endian `i64`, advancing the cursor by 8 bytes.
  #[wasm_bindgen(js_name = "getI64")]
  pub fn get_i64(&mut self) -> Result<i64, JsError> {
    Buf::try_get_i64(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a little-endian `i64`, advancing the cursor by 8 bytes.
  #[wasm_bindgen(js_name = "getI64Le")]
  pub fn get_i64_le(&mut self) -> Result<i64, JsError> {
    Buf::try_get_i64_le(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a big-endian IEEE754 `f32`, advancing the cursor by 4 bytes.
  #[wasm_bindgen(js_name = "getF32")]
  pub fn get_f32(&mut self) -> Result<f32, JsError> {
    Buf::try_get_f32(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a little-endian IEEE754 `f32`, advancing the cursor by 4 bytes.
  #[wasm_bindgen(js_name = "getF32Le")]
  pub fn get_f32_le(&mut self) -> Result<f32, JsError> {
    Buf::try_get_f32_le(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a big-endian IEEE754 `f64`, advancing the cursor by 8 bytes.
  #[wasm_bindgen(js_name = "getF64")]
  pub fn get_f64(&mut self) -> Result<f64, JsError> {
    Buf::try_get_f64(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a little-endian IEEE754 `f64`, advancing the cursor by 8 bytes.
  #[wasm_bindgen(js_name = "getF64Le")]
  pub fn get_f64_le(&mut self) -> Result<f64, JsError> {
    Buf::try_get_f64_le(&mut self.inner).map_err(JsError::from)
  }

  /// Reads a `width`-byte big-endian unsigned integer (`0 <= width <= 8`).
  #[wasm_bindgen(js_name = "getUint")]
  pub fn get_uint(&mut self, width: usize) -> Result<u64, JsError> {
    Buf::try_get_uint(&mut self.inner, width).map_err(JsError::from)
  }

  /// Reads a `width`-byte little-endian unsigned integer (`0 <= width <= 8`).
  #[wasm_bindgen(js_name = "getUintLe")]
  pub fn get_uint_le(&mut self, width: usize) -> Result<u64, JsError> {
    Buf::try_get_uint_le(&mut self.inner, width).map_err(JsError::from)
  }

  /// Reads a `width`-byte native-endian unsigned integer (`0 <= width <= 8`).
  #[wasm_bindgen(js_name = "getUintNe")]
  pub fn get_uint_ne(&mut self, width: usize) -> Result<u64, JsError> {
    Buf::try_get_uint_ne(&mut self.inner, width).map_err(JsError::from)
  }

  /// Reads a `width`-byte big-endian signed integer (`0 <= width <= 8`).
  #[wasm_bindgen(js_name = "getInt")]
  pub fn get_int(&mut self, width: usize) -> Result<i64, JsError> {
    Buf::try_get_int(&mut self.inner, width).map_err(JsError::from)
  }

  /// Reads a `width`-byte little-endian signed integer (`0 <= width <= 8`).
  #[wasm_bindgen(js_name = "getIntLe")]
  pub fn get_int_le(&mut self, width: usize) -> Result<i64, JsError> {
    Buf::try_get_int_le(&mut self.inner, width).map_err(JsError::from)
  }

  /// Reads a `width`-byte native-endian signed integer (`0 <= width <= 8`).
  #[wasm_bindgen(js_name = "getIntNe")]
  pub fn get_int_ne(&mut self, width: usize) -> Result<i64, JsError> {
    Buf::try_get_int_ne(&mut self.inner, width).map_err(JsError::from)
  }

  /// Appends a byte slice (`Uint8Array` in JavaScript) to the buffer.
  #[wasm_bindgen(js_name = "putSlice")]
  pub fn put_slice(&mut self, data: &[u8]) -> Result<(), JsError> {
    self
      .inner
      .try_extend_from_slice(data)
      .map_err(JsError::from)
  }

  /// Appends `count` copies of `value` to the buffer.
  #[wasm_bindgen(js_name = "putBytes")]
  pub fn put_bytes(&mut self, value: u8, count: usize) -> Result<(), JsError> {
    BufMut::try_put_bytes(&mut self.inner, value, count).map_err(JsError::from)
  }

  /// Writes a range-checked `width`-byte big-endian unsigned integer.
  #[wasm_bindgen(js_name = "putUint")]
  pub fn put_uint(&mut self, value: u64, width: usize) -> Result<(), JsError> {
    BufMut::try_put_uint_checked(&mut self.inner, value, width).map_err(JsError::from)
  }

  /// Writes a range-checked `width`-byte little-endian unsigned integer.
  #[wasm_bindgen(js_name = "putUintLe")]
  pub fn put_uint_le(&mut self, value: u64, width: usize) -> Result<(), JsError> {
    BufMut::try_put_uint_checked_le(&mut self.inner, value, width).map_err(JsError::from)
  }

  /// Writes a range-checked `width`-byte native-endian unsigned integer.
  #[wasm_bindgen(js_name = "putUintNe")]
  pub fn put_uint_ne(&mut self, value: u64, width: usize) -> Result<(), JsError> {
    BufMut::try_put_uint_checked_ne(&mut self.inner, value, width).map_err(JsError::from)
  }

  /// Writes a range-checked `width`-byte big-endian signed integer.
  #[wasm_bindgen(js_name = "putInt")]
  pub fn put_int(&mut self, value: i64, width: usize) -> Result<(), JsError> {
    BufMut::try_put_int_checked(&mut self.inner, value, width).map_err(JsError::from)
  }

  /// Writes a range-checked `width`-byte little-endian signed integer.
  #[wasm_bindgen(js_name = "putIntLe")]
  pub fn put_int_le(&mut self, value: i64, width: usize) -> Result<(), JsError> {
    BufMut::try_put_int_checked_le(&mut self.inner, value, width).map_err(JsError::from)
  }

  /// Writes a range-checked `width`-byte native-endian signed integer.
  #[wasm_bindgen(js_name = "putIntNe")]
  pub fn put_int_ne(&mut self, value: i64, width: usize) -> Result<(), JsError> {
    BufMut::try_put_int_checked_ne(&mut self.inner, value, width).map_err(JsError::from)
  }

  /// Appends an unsigned 8-bit integer.
  #[wasm_bindgen(js_name = "putU8")]
  pub fn put_u8(&mut self, val: u8) -> Result<(), JsError> {
    BufMut::try_put_u8(&mut self.inner, val).map_err(JsError::from)
  }

  /// Appends a signed 8-bit integer.
  #[wasm_bindgen(js_name = "putI8")]
  pub fn put_i8(&mut self, val: i8) -> Result<(), JsError> {
    BufMut::try_put_i8(&mut self.inner, val).map_err(JsError::from)
  }

  /// Appends a big-endian `u16`.
  #[wasm_bindgen(js_name = "putU16")]
  pub fn put_u16(&mut self, val: u16) -> Result<(), JsError> {
    BufMut::try_put_u16(&mut self.inner, val).map_err(JsError::from)
  }

  /// Appends a little-endian `u16`.
  #[wasm_bindgen(js_name = "putU16Le")]
  pub fn put_u16_le(&mut self, val: u16) -> Result<(), JsError> {
    BufMut::try_put_u16_le(&mut self.inner, val).map_err(JsError::from)
  }

  /// Appends a big-endian `i16`.
  #[wasm_bindgen(js_name = "putI16")]
  pub fn put_i16(&mut self, val: i16) -> Result<(), JsError> {
    BufMut::try_put_i16(&mut self.inner, val).map_err(JsError::from)
  }

  /// Appends a little-endian `i16`.
  #[wasm_bindgen(js_name = "putI16Le")]
  pub fn put_i16_le(&mut self, val: i16) -> Result<(), JsError> {
    BufMut::try_put_i16_le(&mut self.inner, val).map_err(JsError::from)
  }

  /// Appends a big-endian `u32`.
  #[wasm_bindgen(js_name = "putU32")]
  pub fn put_u32(&mut self, val: u32) -> Result<(), JsError> {
    BufMut::try_put_u32(&mut self.inner, val).map_err(JsError::from)
  }

  /// Appends a little-endian `u32`.
  #[wasm_bindgen(js_name = "putU32Le")]
  pub fn put_u32_le(&mut self, val: u32) -> Result<(), JsError> {
    BufMut::try_put_u32_le(&mut self.inner, val).map_err(JsError::from)
  }

  /// Appends a big-endian `i32`.
  #[wasm_bindgen(js_name = "putI32")]
  pub fn put_i32(&mut self, val: i32) -> Result<(), JsError> {
    BufMut::try_put_i32(&mut self.inner, val).map_err(JsError::from)
  }

  /// Appends a little-endian `i32`.
  #[wasm_bindgen(js_name = "putI32Le")]
  pub fn put_i32_le(&mut self, val: i32) -> Result<(), JsError> {
    BufMut::try_put_i32_le(&mut self.inner, val).map_err(JsError::from)
  }

  /// Appends a big-endian `u64`.
  #[wasm_bindgen(js_name = "putU64")]
  pub fn put_u64(&mut self, val: u64) -> Result<(), JsError> {
    BufMut::try_put_u64(&mut self.inner, val).map_err(JsError::from)
  }

  /// Appends a little-endian `u64`.
  #[wasm_bindgen(js_name = "putU64Le")]
  pub fn put_u64_le(&mut self, val: u64) -> Result<(), JsError> {
    BufMut::try_put_u64_le(&mut self.inner, val).map_err(JsError::from)
  }

  /// Appends a big-endian `i64`.
  #[wasm_bindgen(js_name = "putI64")]
  pub fn put_i64(&mut self, val: i64) -> Result<(), JsError> {
    BufMut::try_put_i64(&mut self.inner, val).map_err(JsError::from)
  }

  /// Appends a little-endian `i64`.
  #[wasm_bindgen(js_name = "putI64Le")]
  pub fn put_i64_le(&mut self, val: i64) -> Result<(), JsError> {
    BufMut::try_put_i64_le(&mut self.inner, val).map_err(JsError::from)
  }

  /// Appends a big-endian IEEE754 `f32`.
  #[wasm_bindgen(js_name = "putF32")]
  pub fn put_f32(&mut self, val: f32) -> Result<(), JsError> {
    BufMut::try_put_f32(&mut self.inner, val).map_err(JsError::from)
  }

  /// Appends a little-endian IEEE754 `f32`.
  #[wasm_bindgen(js_name = "putF32Le")]
  pub fn put_f32_le(&mut self, val: f32) -> Result<(), JsError> {
    BufMut::try_put_f32_le(&mut self.inner, val).map_err(JsError::from)
  }

  /// Appends a big-endian IEEE754 `f64`.
  #[wasm_bindgen(js_name = "putF64")]
  pub fn put_f64(&mut self, val: f64) -> Result<(), JsError> {
    BufMut::try_put_f64(&mut self.inner, val).map_err(JsError::from)
  }

  /// Appends a little-endian IEEE754 `f64`.
  #[wasm_bindgen(js_name = "putF64Le")]
  pub fn put_f64_le(&mut self, val: f64) -> Result<(), JsError> {
    BufMut::try_put_f64_le(&mut self.inner, val).map_err(JsError::from)
  }

  /// Returns a JavaScript-protocol [`ByteIterator`] over a snapshot of the
  /// current visible bytes.
  #[wasm_bindgen(js_name = "iter")]
  pub fn iter(&self) -> ByteIterator {
    ByteIterator::from_vec(self.inner.as_slice().to_vec())
  }
}
