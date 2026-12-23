use super::{
  alloc::{string::String, vec::Vec},
  append_uint8_array, ensure_js_string,
  iter::ByteIterator,
  js_i64, js_int_range, js_u64, js_usize, try_vec_from_uint8_array, try_vec_mut_from_uint8_array,
};
use js_sys::{BigInt, JsString, Uint8Array};
use wasm_bindgen::prelude::*;

use crate::{
  Buf, BufMut, Bytes, BytesMut, ConversionErrorKind, TryPutError, TryReserveError,
  try_checked_range,
};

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

  /// Copies a byte slice into a new `Bytes` handle, using inline storage when
  /// it fits.
  pub fn from_bytes(data: &[u8]) -> Result<WasmBytes, JsError> {
    Bytes::try_copy_from_slice(data)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Copies the visible bytes into a new byte vector.
  pub fn to_bytes(&self) -> Vec<u8> {
    self.inner.as_slice().to_vec()
  }

  /// Advances the read cursor by `cnt` bytes, leaving `self` unchanged on
  /// out-of-bounds error.
  pub fn advance(&mut self, cnt: usize) -> Result<(), JsError> {
    self.inner.try_advance(cnt).map_err(JsError::from)
  }

  /// Shortens the visible window to at most `new_len` bytes.
  pub fn truncate(&mut self, new_len: usize) {
    self.inner.truncate(new_len);
  }

  /// Splits at `at`, returning `[0, at)` and retaining `[at, len)` in `self`.
  pub fn split_to(&mut self, at: usize) -> Result<WasmBytes, JsError> {
    self
      .inner
      .try_split_to(at)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Splits at `at`, returning `[at, len)` and retaining `[0, at)` in `self`.
  pub fn split_off(&mut self, at: usize) -> Result<WasmBytes, JsError> {
    self
      .inner
      .try_split_off(at)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Returns an independent view of `[start, end)`, sharing heap storage when
  /// applicable.
  pub fn slice(&self, start: usize, end: usize) -> Result<WasmBytes, JsError> {
    self
      .inner
      .try_slice(start..end)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Reads a `width`-byte big-endian unsigned integer (`0 <= width <= 8`).
  pub fn get_uint(&mut self, width: usize) -> Result<u64, JsError> {
    Buf::try_get_uint(&mut self.inner, width).map_err(JsError::from)
  }

  /// Reads a `width`-byte little-endian unsigned integer (`0 <= width <= 8`).
  pub fn get_uint_le(&mut self, width: usize) -> Result<u64, JsError> {
    Buf::try_get_uint_le(&mut self.inner, width).map_err(JsError::from)
  }

  /// Reads a `width`-byte native-endian unsigned integer (`0 <= width <= 8`).
  pub fn get_uint_ne(&mut self, width: usize) -> Result<u64, JsError> {
    Buf::try_get_uint_ne(&mut self.inner, width).map_err(JsError::from)
  }

  /// Reads a `width`-byte big-endian signed integer (`0 <= width <= 8`).
  pub fn get_int(&mut self, width: usize) -> Result<i64, JsError> {
    Buf::try_get_int(&mut self.inner, width).map_err(JsError::from)
  }

  /// Reads a `width`-byte little-endian signed integer (`0 <= width <= 8`).
  pub fn get_int_le(&mut self, width: usize) -> Result<i64, JsError> {
    Buf::try_get_int_le(&mut self.inner, width).map_err(JsError::from)
  }

  /// Reads a `width`-byte native-endian signed integer (`0 <= width <= 8`).
  pub fn get_int_ne(&mut self, width: usize) -> Result<i64, JsError> {
    Buf::try_get_int_ne(&mut self.inner, width).map_err(JsError::from)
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

  /// Copies a JavaScript `Uint8Array` into a new `Bytes` handle, using inline
  /// storage when it fits.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "fromBytes")]
  pub fn from_bytes_wasm(data: &Uint8Array) -> Result<WasmBytes, JsError> {
    try_vec_from_uint8_array(data).map(Self::from_inner)
  }

  /// Validates a JavaScript UTF-16 string (rejecting isolated surrogates) and
  /// copies its UTF-8 bytes into a new `Bytes` handle.
  #[wasm_bindgen(js_name = "fromUtf8")]
  pub fn from_utf8(s: &JsString) -> Result<WasmBytes, JsError> {
    Bytes::try_from_js_string(ensure_js_string(s)?)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Copies the visible bytes into a new JavaScript `Uint8Array`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "toBytes")]
  pub fn to_bytes_wasm(&self) -> Uint8Array {
    self.inner.to_uint8_array()
  }

  /// Decodes the visible bytes as UTF-8, returning an error if invalid.
  #[wasm_bindgen(js_name = "decodeUtf8")]
  pub fn decode_utf8(&self) -> Result<String, JsError> {
    let text = crate::utf8::validate_utf8(self.inner.as_slice()).map_err(JsError::from)?;
    let mut out = String::new();
    out
      .try_reserve_exact(text.len())
      .map_err(|_| JsError::from(TryReserveError::AllocError))?;
    out.push_str(text);
    Ok(out)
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
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "advance")]
  pub fn advance_wasm(&mut self, cnt: f64) -> Result<(), JsError> {
    let cnt = js_usize(cnt, "cnt")?;
    self.advance(cnt)
  }

  /// Clears all visible bytes and releases shared storage.
  #[wasm_bindgen(js_name = "clear")]
  pub fn clear(&mut self) {
    self.inner.clear();
  }

  /// Shortens the visible window to at most `new_len` bytes.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "truncate")]
  pub fn truncate_wasm(&mut self, new_len: f64) -> Result<(), JsError> {
    let new_len = js_usize(new_len, "new_len")?;
    self.truncate(new_len);
    Ok(())
  }

  /// Splits at `at`, returning `[0, at)` and retaining `[at, len)` in `self`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "splitTo")]
  pub fn split_to_wasm(&mut self, at: f64) -> Result<WasmBytes, JsError> {
    let at = js_usize(at, "at")?;
    self.split_to(at)
  }

  /// Splits at `at`, returning `[at, len)` and retaining `[0, at)` in `self`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "splitOff")]
  pub fn split_off_wasm(&mut self, at: f64) -> Result<WasmBytes, JsError> {
    let at = js_usize(at, "at")?;
    self.split_off(at)
  }

  /// Returns an independent view of `[start, end)`, sharing heap storage when
  /// applicable.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "slice")]
  pub fn slice_wasm(&self, start: f64, end: f64) -> Result<WasmBytes, JsError> {
    let start = js_usize(start, "start")?;
    let end = js_usize(end, "end")?;
    self.slice(start, end)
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
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "getUint")]
  pub fn get_uint_wasm(&mut self, width: f64) -> Result<u64, JsError> {
    let width = js_usize(width, "width")?;
    self.get_uint(width)
  }

  /// Reads a `width`-byte little-endian unsigned integer (`0 <= width <= 8`).
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "getUintLe")]
  pub fn get_uint_le_wasm(&mut self, width: f64) -> Result<u64, JsError> {
    let width = js_usize(width, "width")?;
    self.get_uint_le(width)
  }

  /// Reads a `width`-byte native-endian unsigned integer (`0 <= width <= 8`).
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "getUintNe")]
  pub fn get_uint_ne_wasm(&mut self, width: f64) -> Result<u64, JsError> {
    let width = js_usize(width, "width")?;
    self.get_uint_ne(width)
  }

  /// Reads a `width`-byte big-endian signed integer (`0 <= width <= 8`).
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "getInt")]
  pub fn get_int_wasm(&mut self, width: f64) -> Result<i64, JsError> {
    let width = js_usize(width, "width")?;
    self.get_int(width)
  }

  /// Reads a `width`-byte little-endian signed integer (`0 <= width <= 8`).
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "getIntLe")]
  pub fn get_int_le_wasm(&mut self, width: f64) -> Result<i64, JsError> {
    let width = js_usize(width, "width")?;
    self.get_int_le(width)
  }

  /// Reads a `width`-byte native-endian signed integer (`0 <= width <= 8`).
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "getIntNe")]
  pub fn get_int_ne_wasm(&mut self, width: f64) -> Result<i64, JsError> {
    let width = js_usize(width, "width")?;
    self.get_int_ne(width)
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

  fn reserve_put(&mut self, count: usize) -> Result<(), JsError> {
    let available = BufMut::remaining_mut(&self.inner);
    if count > available {
      return Err(
        TryPutError {
          requested: count,
          available,
        }
        .into(),
      );
    }
    self.inner.try_reserve(count).map_err(JsError::from)
  }

  /// Creates an empty `BytesMut` buffer with capacity for at least `capacity`
  /// bytes.
  pub fn with_capacity(capacity: usize) -> Result<WasmBytesMut, JsError> {
    BytesMut::try_with_capacity(capacity)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Creates a `BytesMut` buffer initialized with `len` zero bytes.
  pub fn zeroed(len: usize) -> Result<WasmBytesMut, JsError> {
    BytesMut::try_zeroed(len)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Copies a byte slice into a new `BytesMut` buffer, using inline storage
  /// when it fits.
  pub fn from_bytes(data: &[u8]) -> Result<WasmBytesMut, JsError> {
    BytesMut::try_copy_from_slice(data)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Copies the visible bytes into a new byte vector.
  pub fn to_bytes(&self) -> Vec<u8> {
    self.inner.as_slice().to_vec()
  }

  /// Attempts to reclaim consumed prefix space in existing storage to fit
  /// `additional` more bytes without allocating.
  pub fn try_reclaim(&mut self, additional: usize) -> bool {
    self.inner.try_reclaim(additional)
  }

  /// Advances the read cursor by `cnt` bytes, leaving `self` unchanged on
  /// out-of-bounds error.
  pub fn advance(&mut self, cnt: usize) -> Result<(), JsError> {
    self.inner.try_advance(cnt).map_err(JsError::from)
  }

  /// Shortens the initialized view to at most `new_len` bytes.
  pub fn truncate(&mut self, new_len: usize) {
    self.inner.truncate(new_len);
  }

  /// Reserves capacity for at least `additional` more bytes.
  pub fn reserve(&mut self, additional: usize) -> Result<(), JsError> {
    self.inner.try_reserve(additional).map_err(JsError::from)
  }

  /// Resizes the buffer to `new_len` bytes, filling new slots with `value`.
  pub fn resize(&mut self, new_len: usize, value: u8) -> Result<(), JsError> {
    self.inner.try_resize(new_len, value).map_err(JsError::from)
  }

  /// Splits off and returns `[0, at)`, leaving `[at, len)` in `self`.
  pub fn split_to(&mut self, at: usize) -> Result<WasmBytesMut, JsError> {
    self
      .inner
      .try_split_to(at)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Splits at index `at` (`0 <= at <= capacity()`), returning the right view
  /// and keeping capacity `at` in `self`.
  pub fn split_off(&mut self, at: usize) -> Result<WasmBytesMut, JsError> {
    self
      .inner
      .try_split_off(at)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Copies `[start, end)` into an independent mutable `BytesMut`.
  pub fn slice(&self, start: usize, end: usize) -> Result<WasmBytesMut, JsError> {
    let range = try_checked_range(start..end, self.inner.len()).map_err(JsError::from)?;
    BytesMut::try_copy_from_slice(&self.inner.as_slice()[range])
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Reads a `width`-byte big-endian unsigned integer (`0 <= width <= 8`).
  pub fn get_uint(&mut self, width: usize) -> Result<u64, JsError> {
    Buf::try_get_uint(&mut self.inner, width).map_err(JsError::from)
  }

  /// Reads a `width`-byte little-endian unsigned integer (`0 <= width <= 8`).
  pub fn get_uint_le(&mut self, width: usize) -> Result<u64, JsError> {
    Buf::try_get_uint_le(&mut self.inner, width).map_err(JsError::from)
  }

  /// Reads a `width`-byte native-endian unsigned integer (`0 <= width <= 8`).
  pub fn get_uint_ne(&mut self, width: usize) -> Result<u64, JsError> {
    Buf::try_get_uint_ne(&mut self.inner, width).map_err(JsError::from)
  }

  /// Reads a `width`-byte big-endian signed integer (`0 <= width <= 8`).
  pub fn get_int(&mut self, width: usize) -> Result<i64, JsError> {
    Buf::try_get_int(&mut self.inner, width).map_err(JsError::from)
  }

  /// Reads a `width`-byte little-endian signed integer (`0 <= width <= 8`).
  pub fn get_int_le(&mut self, width: usize) -> Result<i64, JsError> {
    Buf::try_get_int_le(&mut self.inner, width).map_err(JsError::from)
  }

  /// Reads a `width`-byte native-endian signed integer (`0 <= width <= 8`).
  pub fn get_int_ne(&mut self, width: usize) -> Result<i64, JsError> {
    Buf::try_get_int_ne(&mut self.inner, width).map_err(JsError::from)
  }

  /// Appends a byte slice to the buffer.
  pub fn put_slice(&mut self, data: &[u8]) -> Result<(), JsError> {
    self
      .inner
      .try_extend_from_slice(data)
      .map_err(JsError::from)
  }

  /// Appends `count` copies of `value` to the buffer.
  pub fn put_bytes(&mut self, value: u8, count: usize) -> Result<(), JsError> {
    self.reserve_put(count)?;
    BufMut::put_bytes(&mut self.inner, value, count);
    Ok(())
  }

  /// Writes a range-checked `width`-byte big-endian unsigned integer.
  pub fn put_uint(&mut self, value: u64, width: usize) -> Result<(), JsError> {
    let mut scratch = [0_u8; 8];
    BufMut::try_put_uint_checked(&mut &mut scratch[..], value, width).map_err(JsError::from)?;
    self.reserve_put(width)?;
    BufMut::put_slice(&mut self.inner, &scratch[..width]);
    Ok(())
  }

  /// Writes a range-checked `width`-byte little-endian unsigned integer.
  pub fn put_uint_le(&mut self, value: u64, width: usize) -> Result<(), JsError> {
    let mut scratch = [0_u8; 8];
    BufMut::try_put_uint_checked_le(&mut &mut scratch[..], value, width).map_err(JsError::from)?;
    self.reserve_put(width)?;
    BufMut::put_slice(&mut self.inner, &scratch[..width]);
    Ok(())
  }

  /// Writes a range-checked `width`-byte native-endian unsigned integer.
  pub fn put_uint_ne(&mut self, value: u64, width: usize) -> Result<(), JsError> {
    let mut scratch = [0_u8; 8];
    BufMut::try_put_uint_checked_ne(&mut &mut scratch[..], value, width).map_err(JsError::from)?;
    self.reserve_put(width)?;
    BufMut::put_slice(&mut self.inner, &scratch[..width]);
    Ok(())
  }

  /// Writes a range-checked `width`-byte big-endian signed integer.
  pub fn put_int(&mut self, value: i64, width: usize) -> Result<(), JsError> {
    let mut scratch = [0_u8; 8];
    BufMut::try_put_int_checked(&mut &mut scratch[..], value, width).map_err(JsError::from)?;
    self.reserve_put(width)?;
    BufMut::put_slice(&mut self.inner, &scratch[..width]);
    Ok(())
  }

  /// Writes a range-checked `width`-byte little-endian signed integer.
  pub fn put_int_le(&mut self, value: i64, width: usize) -> Result<(), JsError> {
    let mut scratch = [0_u8; 8];
    BufMut::try_put_int_checked_le(&mut &mut scratch[..], value, width).map_err(JsError::from)?;
    self.reserve_put(width)?;
    BufMut::put_slice(&mut self.inner, &scratch[..width]);
    Ok(())
  }

  /// Writes a range-checked `width`-byte native-endian signed integer.
  pub fn put_int_ne(&mut self, value: i64, width: usize) -> Result<(), JsError> {
    let mut scratch = [0_u8; 8];
    BufMut::try_put_int_checked_ne(&mut &mut scratch[..], value, width).map_err(JsError::from)?;
    self.reserve_put(width)?;
    BufMut::put_slice(&mut self.inner, &scratch[..width]);
    Ok(())
  }

  /// Appends an unsigned 8-bit integer.
  pub fn put_u8(&mut self, val: u8) -> Result<(), JsError> {
    self.reserve_put(1)?;
    BufMut::put_u8(&mut self.inner, val);
    Ok(())
  }

  /// Appends a signed 8-bit integer.
  pub fn put_i8(&mut self, val: i8) -> Result<(), JsError> {
    self.reserve_put(1)?;
    BufMut::put_i8(&mut self.inner, val);
    Ok(())
  }

  /// Appends a big-endian `u16`.
  pub fn put_u16(&mut self, val: u16) -> Result<(), JsError> {
    self.reserve_put(2)?;
    BufMut::put_u16(&mut self.inner, val);
    Ok(())
  }

  /// Appends a little-endian `u16`.
  pub fn put_u16_le(&mut self, val: u16) -> Result<(), JsError> {
    self.reserve_put(2)?;
    BufMut::put_u16_le(&mut self.inner, val);
    Ok(())
  }

  /// Appends a big-endian `i16`.
  pub fn put_i16(&mut self, val: i16) -> Result<(), JsError> {
    self.reserve_put(2)?;
    BufMut::put_i16(&mut self.inner, val);
    Ok(())
  }

  /// Appends a little-endian `i16`.
  pub fn put_i16_le(&mut self, val: i16) -> Result<(), JsError> {
    self.reserve_put(2)?;
    BufMut::put_i16_le(&mut self.inner, val);
    Ok(())
  }

  /// Appends a big-endian `u32`.
  pub fn put_u32(&mut self, val: u32) -> Result<(), JsError> {
    self.reserve_put(4)?;
    BufMut::put_u32(&mut self.inner, val);
    Ok(())
  }

  /// Appends a little-endian `u32`.
  pub fn put_u32_le(&mut self, val: u32) -> Result<(), JsError> {
    self.reserve_put(4)?;
    BufMut::put_u32_le(&mut self.inner, val);
    Ok(())
  }

  /// Appends a big-endian `i32`.
  pub fn put_i32(&mut self, val: i32) -> Result<(), JsError> {
    self.reserve_put(4)?;
    BufMut::put_i32(&mut self.inner, val);
    Ok(())
  }

  /// Appends a little-endian `i32`.
  pub fn put_i32_le(&mut self, val: i32) -> Result<(), JsError> {
    self.reserve_put(4)?;
    BufMut::put_i32_le(&mut self.inner, val);
    Ok(())
  }

  /// Appends a big-endian `u64`.
  pub fn put_u64(&mut self, val: u64) -> Result<(), JsError> {
    self.reserve_put(8)?;
    BufMut::put_u64(&mut self.inner, val);
    Ok(())
  }

  /// Appends a little-endian `u64`.
  pub fn put_u64_le(&mut self, val: u64) -> Result<(), JsError> {
    self.reserve_put(8)?;
    BufMut::put_u64_le(&mut self.inner, val);
    Ok(())
  }

  /// Appends a big-endian `i64`.
  pub fn put_i64(&mut self, val: i64) -> Result<(), JsError> {
    self.reserve_put(8)?;
    BufMut::put_i64(&mut self.inner, val);
    Ok(())
  }

  /// Appends a little-endian `i64`.
  pub fn put_i64_le(&mut self, val: i64) -> Result<(), JsError> {
    self.reserve_put(8)?;
    BufMut::put_i64_le(&mut self.inner, val);
    Ok(())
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
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "withCapacity")]
  pub fn with_capacity_wasm(capacity: f64) -> Result<WasmBytesMut, JsError> {
    let capacity = js_usize(capacity, "capacity")?;
    Self::with_capacity(capacity)
  }

  /// Creates a `BytesMut` buffer initialized with `len` zero bytes.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "zeroed")]
  pub fn zeroed_wasm(len: f64) -> Result<WasmBytesMut, JsError> {
    let len = js_usize(len, "len")?;
    Self::zeroed(len)
  }

  /// Copies a JavaScript `Uint8Array` into a new `BytesMut` buffer, using
  /// inline storage when it fits.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "fromBytes")]
  pub fn from_bytes_wasm(data: &Uint8Array) -> Result<WasmBytesMut, JsError> {
    try_vec_mut_from_uint8_array(data).map(Self::from_inner)
  }

  /// Validates a JavaScript UTF-16 string (rejecting isolated surrogates) and
  /// copies its UTF-8 bytes into a new `BytesMut` buffer.
  #[wasm_bindgen(js_name = "fromUtf8")]
  pub fn from_utf8(s: &JsString) -> Result<WasmBytesMut, JsError> {
    BytesMut::try_from_js_string(ensure_js_string(s)?)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Copies the visible bytes into a new JavaScript `Uint8Array`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "toBytes")]
  pub fn to_bytes_wasm(&self) -> Uint8Array {
    self.inner.to_uint8_array()
  }

  /// Decodes the visible bytes as UTF-8, returning an error if invalid.
  #[wasm_bindgen(js_name = "decodeUtf8")]
  pub fn decode_utf8(&self) -> Result<String, JsError> {
    let text = crate::utf8::validate_utf8(self.inner.as_slice()).map_err(JsError::from)?;
    let mut out = String::new();
    out
      .try_reserve_exact(text.len())
      .map_err(|_| JsError::from(TryReserveError::AllocError))?;
    out.push_str(text);
    Ok(out)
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
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "tryReclaim")]
  pub fn try_reclaim_wasm(&mut self, additional: f64) -> Result<bool, JsError> {
    let additional = js_usize(additional, "additional")?;
    Ok(self.try_reclaim(additional))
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
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "advance")]
  pub fn advance_wasm(&mut self, cnt: f64) -> Result<(), JsError> {
    let cnt = js_usize(cnt, "cnt")?;
    self.advance(cnt)
  }

  /// Clears all initialized bytes while preserving capacity.
  #[wasm_bindgen(js_name = "clear")]
  pub fn clear(&mut self) {
    self.inner.clear();
  }

  /// Shortens the initialized view to at most `new_len` bytes.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "truncate")]
  pub fn truncate_wasm(&mut self, new_len: f64) -> Result<(), JsError> {
    let new_len = js_usize(new_len, "new_len")?;
    self.truncate(new_len);
    Ok(())
  }

  /// Reserves capacity for at least `additional` more bytes.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "reserve")]
  pub fn reserve_wasm(&mut self, additional: f64) -> Result<(), JsError> {
    let additional = js_usize(additional, "additional")?;
    self.reserve(additional)
  }

  /// Resizes the buffer to `new_len` bytes, filling new slots with `value`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "resize")]
  pub fn resize_wasm(&mut self, new_len: f64, value: f64) -> Result<(), JsError> {
    let new_len = js_usize(new_len, "new_len")?;
    let value = js_int_range(value, 0, i64::from(u8::MAX), "value")? as u8;
    self.resize(new_len, value)
  }

  /// Splits off and returns `[0, at)`, leaving `[at, len)` in `self`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "splitTo")]
  pub fn split_to_wasm(&mut self, at: f64) -> Result<WasmBytesMut, JsError> {
    let at = js_usize(at, "at")?;
    self.split_to(at)
  }

  /// Splits at index `at` (`0 <= at <= capacity()`), returning the right view
  /// and keeping capacity `at` in `self`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "splitOff")]
  pub fn split_off_wasm(&mut self, at: f64) -> Result<WasmBytesMut, JsError> {
    let at = js_usize(at, "at")?;
    self.split_off(at)
  }

  /// Splits all initialized bytes into a new `BytesMut`, leaving `self` empty
  /// with any remaining spare capacity.
  #[wasm_bindgen(js_name = "split")]
  pub fn split(&mut self) -> WasmBytesMut {
    Self::from_inner(self.inner.split())
  }

  /// Moves the bytes of `other` onto the end of `self` and leaves `other` empty. Adjacent heap
  /// views of one allocation join in place, and other bytes are copied. On an error both buffers
  /// keep their bytes.
  #[wasm_bindgen(js_name = "unsplit")]
  pub fn unsplit(&mut self, other: &mut WasmBytesMut) -> Result<(), JsError> {
    if self.inner.is_empty() {
      core::mem::swap(&mut self.inner, &mut other.inner);
      return Ok(());
    }
    if let Err(taken) = self.inner.try_unsplit(core::mem::take(&mut other.inner)) {
      let copied = self.inner.try_extend_from_slice(taken.as_slice());
      if copied.is_err() {
        other.inner = taken;
      }
      copied.map_err(JsError::from)?;
    }
    Ok(())
  }

  /// Copies `[start, end)` into an independent mutable `BytesMut`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "slice")]
  pub fn slice_wasm(&self, start: f64, end: f64) -> Result<WasmBytesMut, JsError> {
    let start = js_usize(start, "start")?;
    let end = js_usize(end, "end")?;
    self.slice(start, end)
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
  /// If freezing fails, on targets without shared allocation ownership or because
  /// memory is refused, `self` is left intact.
  #[wasm_bindgen(js_name = "freeze")]
  pub fn freeze(&mut self) -> Result<WasmBytes, JsError> {
    let current = core::mem::take(&mut self.inner);
    match current.try_freeze() {
      Ok(frozen) => Ok(WasmBytes::from_inner(frozen)),
      Err(error) => {
        let kind = error.kind();
        self.inner = error.into_value();
        Err(match kind {
          ConversionErrorKind::AllocError => JsError::from(TryReserveError::AllocError),
          ConversionErrorKind::Unrepresentable => JsError::from(TryPutError {
            requested: self.inner.len(),
            available: Bytes::copy_limit(),
          }),
        })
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
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "getUint")]
  pub fn get_uint_wasm(&mut self, width: f64) -> Result<u64, JsError> {
    let width = js_usize(width, "width")?;
    self.get_uint(width)
  }

  /// Reads a `width`-byte little-endian unsigned integer (`0 <= width <= 8`).
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "getUintLe")]
  pub fn get_uint_le_wasm(&mut self, width: f64) -> Result<u64, JsError> {
    let width = js_usize(width, "width")?;
    self.get_uint_le(width)
  }

  /// Reads a `width`-byte native-endian unsigned integer (`0 <= width <= 8`).
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "getUintNe")]
  pub fn get_uint_ne_wasm(&mut self, width: f64) -> Result<u64, JsError> {
    let width = js_usize(width, "width")?;
    self.get_uint_ne(width)
  }

  /// Reads a `width`-byte big-endian signed integer (`0 <= width <= 8`).
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "getInt")]
  pub fn get_int_wasm(&mut self, width: f64) -> Result<i64, JsError> {
    let width = js_usize(width, "width")?;
    self.get_int(width)
  }

  /// Reads a `width`-byte little-endian signed integer (`0 <= width <= 8`).
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "getIntLe")]
  pub fn get_int_le_wasm(&mut self, width: f64) -> Result<i64, JsError> {
    let width = js_usize(width, "width")?;
    self.get_int_le(width)
  }

  /// Reads a `width`-byte native-endian signed integer (`0 <= width <= 8`).
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "getIntNe")]
  pub fn get_int_ne_wasm(&mut self, width: f64) -> Result<i64, JsError> {
    let width = js_usize(width, "width")?;
    self.get_int_ne(width)
  }

  /// Appends a JavaScript `Uint8Array` to the buffer.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "putSlice")]
  pub fn put_slice_wasm(&mut self, data: &Uint8Array) -> Result<(), JsError> {
    append_uint8_array(&mut self.inner, data)
  }

  /// Appends `count` copies of `value` to the buffer.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "putBytes")]
  pub fn put_bytes_wasm(&mut self, value: f64, count: f64) -> Result<(), JsError> {
    let value = js_int_range(value, 0, i64::from(u8::MAX), "value")? as u8;
    let count = js_usize(count, "count")?;
    self.put_bytes(value, count)
  }

  /// Writes a range-checked `width`-byte big-endian unsigned integer.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "putUint")]
  pub fn put_uint_wasm(&mut self, value: &BigInt, width: f64) -> Result<(), JsError> {
    let value = js_u64(value, "value")?;
    let width = js_usize(width, "width")?;
    self.put_uint(value, width)
  }

  /// Writes a range-checked `width`-byte little-endian unsigned integer.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "putUintLe")]
  pub fn put_uint_le_wasm(&mut self, value: &BigInt, width: f64) -> Result<(), JsError> {
    let value = js_u64(value, "value")?;
    let width = js_usize(width, "width")?;
    self.put_uint_le(value, width)
  }

  /// Writes a range-checked `width`-byte native-endian unsigned integer.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "putUintNe")]
  pub fn put_uint_ne_wasm(&mut self, value: &BigInt, width: f64) -> Result<(), JsError> {
    let value = js_u64(value, "value")?;
    let width = js_usize(width, "width")?;
    self.put_uint_ne(value, width)
  }

  /// Writes a range-checked `width`-byte big-endian signed integer.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "putInt")]
  pub fn put_int_wasm(&mut self, value: &BigInt, width: f64) -> Result<(), JsError> {
    let value = js_i64(value, "value")?;
    let width = js_usize(width, "width")?;
    self.put_int(value, width)
  }

  /// Writes a range-checked `width`-byte little-endian signed integer.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "putIntLe")]
  pub fn put_int_le_wasm(&mut self, value: &BigInt, width: f64) -> Result<(), JsError> {
    let value = js_i64(value, "value")?;
    let width = js_usize(width, "width")?;
    self.put_int_le(value, width)
  }

  /// Writes a range-checked `width`-byte native-endian signed integer.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "putIntNe")]
  pub fn put_int_ne_wasm(&mut self, value: &BigInt, width: f64) -> Result<(), JsError> {
    let value = js_i64(value, "value")?;
    let width = js_usize(width, "width")?;
    self.put_int_ne(value, width)
  }

  /// Appends an unsigned 8-bit integer.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "putU8")]
  pub fn put_u8_wasm(&mut self, val: f64) -> Result<(), JsError> {
    let val = js_int_range(val, 0, i64::from(u8::MAX), "val")? as u8;
    self.put_u8(val)
  }

  /// Appends a signed 8-bit integer.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "putI8")]
  pub fn put_i8_wasm(&mut self, val: f64) -> Result<(), JsError> {
    let val = js_int_range(val, i64::from(i8::MIN), i64::from(i8::MAX), "val")? as i8;
    self.put_i8(val)
  }

  /// Appends a big-endian `u16`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "putU16")]
  pub fn put_u16_wasm(&mut self, val: f64) -> Result<(), JsError> {
    let val = js_int_range(val, 0, i64::from(u16::MAX), "val")? as u16;
    self.put_u16(val)
  }

  /// Appends a little-endian `u16`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "putU16Le")]
  pub fn put_u16_le_wasm(&mut self, val: f64) -> Result<(), JsError> {
    let val = js_int_range(val, 0, i64::from(u16::MAX), "val")? as u16;
    self.put_u16_le(val)
  }

  /// Appends a big-endian `i16`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "putI16")]
  pub fn put_i16_wasm(&mut self, val: f64) -> Result<(), JsError> {
    let val = js_int_range(val, i64::from(i16::MIN), i64::from(i16::MAX), "val")? as i16;
    self.put_i16(val)
  }

  /// Appends a little-endian `i16`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "putI16Le")]
  pub fn put_i16_le_wasm(&mut self, val: f64) -> Result<(), JsError> {
    let val = js_int_range(val, i64::from(i16::MIN), i64::from(i16::MAX), "val")? as i16;
    self.put_i16_le(val)
  }

  /// Appends a big-endian `u32`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "putU32")]
  pub fn put_u32_wasm(&mut self, val: f64) -> Result<(), JsError> {
    let val = js_int_range(val, 0, i64::from(u32::MAX), "val")? as u32;
    self.put_u32(val)
  }

  /// Appends a little-endian `u32`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "putU32Le")]
  pub fn put_u32_le_wasm(&mut self, val: f64) -> Result<(), JsError> {
    let val = js_int_range(val, 0, i64::from(u32::MAX), "val")? as u32;
    self.put_u32_le(val)
  }

  /// Appends a big-endian `i32`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "putI32")]
  pub fn put_i32_wasm(&mut self, val: f64) -> Result<(), JsError> {
    let val = js_int_range(val, i64::from(i32::MIN), i64::from(i32::MAX), "val")? as i32;
    self.put_i32(val)
  }

  /// Appends a little-endian `i32`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "putI32Le")]
  pub fn put_i32_le_wasm(&mut self, val: f64) -> Result<(), JsError> {
    let val = js_int_range(val, i64::from(i32::MIN), i64::from(i32::MAX), "val")? as i32;
    self.put_i32_le(val)
  }

  /// Appends a big-endian `u64`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "putU64")]
  pub fn put_u64_wasm(&mut self, val: &BigInt) -> Result<(), JsError> {
    let val = js_u64(val, "val")?;
    self.put_u64(val)
  }

  /// Appends a little-endian `u64`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "putU64Le")]
  pub fn put_u64_le_wasm(&mut self, val: &BigInt) -> Result<(), JsError> {
    let val = js_u64(val, "val")?;
    self.put_u64_le(val)
  }

  /// Appends a big-endian `i64`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "putI64")]
  pub fn put_i64_wasm(&mut self, val: &BigInt) -> Result<(), JsError> {
    let val = js_i64(val, "val")?;
    self.put_i64(val)
  }

  /// Appends a little-endian `i64`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "putI64Le")]
  pub fn put_i64_le_wasm(&mut self, val: &BigInt) -> Result<(), JsError> {
    let val = js_i64(val, "val")?;
    self.put_i64_le(val)
  }

  /// Appends a big-endian IEEE754 `f32`.
  #[wasm_bindgen(js_name = "putF32")]
  pub fn put_f32(&mut self, val: f32) -> Result<(), JsError> {
    self.reserve_put(4)?;
    BufMut::put_f32(&mut self.inner, val);
    Ok(())
  }

  /// Appends a little-endian IEEE754 `f32`.
  #[wasm_bindgen(js_name = "putF32Le")]
  pub fn put_f32_le(&mut self, val: f32) -> Result<(), JsError> {
    self.reserve_put(4)?;
    BufMut::put_f32_le(&mut self.inner, val);
    Ok(())
  }

  /// Appends a big-endian IEEE754 `f64`.
  #[wasm_bindgen(js_name = "putF64")]
  pub fn put_f64(&mut self, val: f64) -> Result<(), JsError> {
    self.reserve_put(8)?;
    BufMut::put_f64(&mut self.inner, val);
    Ok(())
  }

  /// Appends a little-endian IEEE754 `f64`.
  #[wasm_bindgen(js_name = "putF64Le")]
  pub fn put_f64_le(&mut self, val: f64) -> Result<(), JsError> {
    self.reserve_put(8)?;
    BufMut::put_f64_le(&mut self.inner, val);
    Ok(())
  }

  /// Returns a JavaScript-protocol [`ByteIterator`] over a snapshot of the
  /// current visible bytes.
  #[wasm_bindgen(js_name = "iter")]
  pub fn iter(&self) -> ByteIterator {
    ByteIterator::from_vec(self.inner.as_slice().to_vec())
  }
}
