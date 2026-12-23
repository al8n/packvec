use core::fmt;

use super::{
  alloc::{
    string::{String, ToString},
    vec::Vec,
  },
  append_js_string, ensure_js_string, insert_js_string,
  iter::CharIterator,
  js_string_to_char, js_usize, replace_range_js_string, try_vec_from_uint8_array,
  try_vec_mut_from_uint8_array,
};
use js_sys::{JsString, Uint8Array};
use wasm_bindgen::prelude::*;

use crate::{
  Bytes, BytesMut, ConversionErrorKind, FromBytesError, TryPutError, TryReserveError, Utf8Bytes,
  Utf8BytesMut,
};

/// Concrete `#[wasm_bindgen]` wrapper around [`Utf8Bytes`], exported to
/// JavaScript under the class name `Utf8Bytes`.
#[wasm_bindgen(js_name = "Utf8Bytes")]
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WasmUtf8Bytes {
  inner: Utf8Bytes,
}

impl WasmUtf8Bytes {
  /// Wraps an existing [`Utf8Bytes`] handle without copying.
  #[inline]
  pub const fn from_inner(inner: Utf8Bytes) -> Self {
    Self { inner }
  }

  /// Unwraps this wrapper into the underlying [`Utf8Bytes`] handle without
  /// copying.
  #[inline]
  pub fn into_inner(self) -> Utf8Bytes {
    self.inner
  }

  /// Borrows the underlying [`Utf8Bytes`] handle.
  #[inline]
  pub const fn as_inner(&self) -> &Utf8Bytes {
    &self.inner
  }

  /// Mutably borrows the underlying [`Utf8Bytes`] handle.
  #[inline]
  pub fn as_inner_mut(&mut self) -> &mut Utf8Bytes {
    &mut self.inner
  }

  /// Borrows the visible contents as a UTF-8 string slice.
  #[inline]
  pub fn as_str(&self) -> &str {
    self.inner.as_str()
  }

  /// Borrows the visible contents as a UTF-8 byte slice.
  #[inline]
  pub fn as_bytes(&self) -> &[u8] {
    self.inner.as_bytes()
  }

  fn decode_lossy_slice(data: &[u8]) -> Result<WasmUtf8Bytes, JsError> {
    let out_len = crate::utf8::lossy_utf8_len(data)
      .ok_or(TryReserveError::CapacityOverflow)
      .map_err(JsError::from)?;
    let available = Utf8Bytes::copy_limit();
    if out_len > available {
      return Err(JsError::from(TryPutError {
        requested: out_len,
        available,
      }));
    }
    if out_len <= Utf8Bytes::INLINE_CAPACITY {
      let mut inline = Utf8BytesMut::new();
      crate::utf8::write_lossy_utf8(data, |piece| inline.push_str(piece));
      debug_assert_eq!(inline.len(), out_len);
      return Ok(Self::from_inner(inline.freeze()));
    }
    #[cfg(packvec_atomic)]
    {
      let mut text = String::new();
      text
        .try_reserve_exact(out_len)
        .map_err(|_| JsError::from(TryReserveError::AllocError))?;
      crate::utf8::write_lossy_utf8(data, |piece| text.push_str(piece));
      debug_assert_eq!(text.len(), out_len);
      Utf8Bytes::try_from_string(text)
        .map(Self::from_inner)
        .map_err(|left| {
          JsError::from(TryPutError {
            requested: left.len(),
            available,
          })
        })
    }
    #[cfg(not(packvec_atomic))]
    {
      unreachable!("without shared storage, copy_limit equals INLINE_CAPACITY")
    }
  }

  /// Validates a byte slice as UTF-8 and copies it into a new `Utf8Bytes`
  /// handle.
  pub fn from_bytes(data: &[u8]) -> Result<WasmUtf8Bytes, JsError> {
    Utf8Bytes::try_from(data)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Decodes a byte slice as UTF-8, replacing malformed byte sequences with
  /// `U+FFFD`.
  pub fn from_bytes_lossy(data: &[u8]) -> Result<WasmUtf8Bytes, JsError> {
    let available = Utf8Bytes::copy_limit();
    if data.len() > available {
      return Err(JsError::from(TryPutError {
        requested: data.len(),
        available,
      }));
    }
    if let Ok(text) = crate::utf8::validate_utf8(data) {
      return Utf8Bytes::try_copy_from_str(text)
        .map(Self::from_inner)
        .map_err(JsError::from);
    }
    Self::decode_lossy_slice(data)
  }

  /// Copies the UTF-8 encoded bytes into a new byte vector.
  pub fn to_bytes(&self) -> Vec<u8> {
    self.inner.as_bytes().to_vec()
  }

  /// Advances the read cursor by `cnt` UTF-8 bytes at a character boundary,
  /// leaving `self` unchanged on error.
  pub fn advance_bytes(&mut self, cnt: usize) -> Result<(), JsError> {
    self.inner.try_advance(cnt).map_err(JsError::from)
  }

  /// Truncates the visible string to `new_len` UTF-8 bytes at a character
  /// boundary, leaving `self` unchanged on error.
  pub fn truncate_bytes(&mut self, new_len: usize) -> Result<(), JsError> {
    self.inner.try_truncate(new_len).map_err(JsError::from)
  }

  /// Splits at UTF-8 byte boundary `at`, returning `[0, at)` and retaining
  /// `[at, len)` in `self`.
  pub fn split_to_bytes(&mut self, at: usize) -> Result<WasmUtf8Bytes, JsError> {
    self
      .inner
      .try_split_to(at)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Splits at UTF-8 byte boundary `at`, returning `[at, len)` and retaining
  /// `[0, at)` in `self`.
  pub fn split_off_bytes(&mut self, at: usize) -> Result<WasmUtf8Bytes, JsError> {
    self
      .inner
      .try_split_off(at)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Returns an independent view of UTF-8 byte range `[start, end)`, sharing
  /// heap storage when applicable.
  pub fn slice_bytes(&self, start: usize, end: usize) -> Result<WasmUtf8Bytes, JsError> {
    self
      .inner
      .try_slice(start..end)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }
}

impl From<Utf8Bytes> for WasmUtf8Bytes {
  #[inline]
  fn from(inner: Utf8Bytes) -> Self {
    Self { inner }
  }
}

impl From<WasmUtf8Bytes> for Utf8Bytes {
  #[inline]
  fn from(wrapper: WasmUtf8Bytes) -> Self {
    wrapper.inner
  }
}

impl AsRef<str> for WasmUtf8Bytes {
  #[inline]
  fn as_ref(&self) -> &str {
    self.inner.as_str()
  }
}

impl AsRef<[u8]> for WasmUtf8Bytes {
  #[inline]
  fn as_ref(&self) -> &[u8] {
    self.inner.as_bytes()
  }
}

impl fmt::Display for WasmUtf8Bytes {
  #[inline]
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Display::fmt(&self.inner, f)
  }
}

#[wasm_bindgen(js_class = "Utf8Bytes")]
impl WasmUtf8Bytes {
  /// Creates an empty `Utf8Bytes` handle without allocating.
  #[wasm_bindgen(constructor)]
  pub fn new() -> Self {
    Self {
      inner: Utf8Bytes::new(),
    }
  }

  /// Validates a JavaScript UTF-16 string (rejecting isolated surrogates
  /// without `U+FFFD` replacement) and converts it into a new `Utf8Bytes`
  /// handle.
  #[wasm_bindgen(js_name = "fromString")]
  pub fn from_string(s: &JsString) -> Result<WasmUtf8Bytes, JsError> {
    Utf8Bytes::try_from_js_string(ensure_js_string(s)?)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Validates a JavaScript `Uint8Array` as UTF-8 and copies it into a new
  /// `Utf8Bytes` handle.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "fromBytes")]
  pub fn from_bytes_wasm(data: &Uint8Array) -> Result<WasmUtf8Bytes, JsError> {
    let raw: Bytes = try_vec_from_uint8_array(data)?;
    Utf8Bytes::from_utf8(raw)
      .map(Self::from_inner)
      .map_err(|err| JsError::from(FromBytesError::InvalidUtf8(err.utf8_error())))
  }

  /// Decodes a JavaScript `Uint8Array` as UTF-8, replacing malformed byte
  /// sequences with `U+FFFD`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "fromBytesLossy")]
  pub fn from_bytes_lossy_wasm(data: &Uint8Array) -> Result<WasmUtf8Bytes, JsError> {
    let raw: Bytes = try_vec_from_uint8_array(data)?;
    match Utf8Bytes::from_utf8(raw) {
      Ok(valid) => Ok(Self::from_inner(valid)),
      Err(err) => Self::decode_lossy_slice(err.as_bytes()),
    }
  }

  /// Returns the visible contents as a JavaScript string.
  #[wasm_bindgen(js_name = "toString")]
  pub fn to_string_wasm(&self) -> String {
    self.inner.as_str().to_string()
  }

  /// Copies the UTF-8 encoded bytes into a new JavaScript `Uint8Array`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "toBytes")]
  pub fn to_bytes_wasm(&self) -> Uint8Array {
    self.inner.to_uint8_array()
  }

  /// Returns the UTF-8 byte length of the visible string.
  #[wasm_bindgen(js_name = "byteLength")]
  pub fn byte_length(&self) -> usize {
    self.inner.len()
  }

  /// Returns the number of Unicode scalar values (`char`s) in the visible
  /// string.
  #[wasm_bindgen(js_name = "charLength")]
  pub fn char_length(&self) -> usize {
    self.inner.as_str().chars().count()
  }

  /// Returns `true` if the visible string has zero bytes.
  #[wasm_bindgen(js_name = "isEmpty")]
  pub fn is_empty(&self) -> bool {
    self.inner.is_empty()
  }

  /// Removes and returns the final Unicode scalar value, or `None` (`undefined`
  /// in JavaScript) if empty.
  #[wasm_bindgen(js_name = "pop")]
  pub fn pop(&mut self) -> Option<String> {
    self.inner.pop().map(|ch| ch.to_string())
  }

  /// Returns `true` if the UTF-8 bytes live inline inside the handle without a
  /// heap allocation.
  #[wasm_bindgen(js_name = "isInline")]
  pub fn is_inline(&self) -> bool {
    self.inner.as_inner().is_inline_storage()
  }

  /// Returns `true` if the UTF-8 bytes reference external or heap storage.
  #[wasm_bindgen(js_name = "isHeap")]
  pub fn is_heap(&self) -> bool {
    !self.inner.as_inner().is_inline_storage()
  }

  /// Returns `true` if this handle is inline or uniquely owns its heap
  /// allocation.
  #[wasm_bindgen(js_name = "isUnique")]
  pub fn is_unique(&self) -> bool {
    self.inner.is_unique()
  }

  /// Returns the number of readable UTF-8 bytes remaining.
  #[wasm_bindgen(js_name = "remainingBytes")]
  pub fn remaining_bytes(&self) -> usize {
    self.inner.len()
  }

  /// Advances the read cursor by `cnt` UTF-8 bytes at a character boundary,
  /// leaving `self` unchanged on error.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "advanceBytes")]
  pub fn advance_bytes_wasm(&mut self, cnt: f64) -> Result<(), JsError> {
    let cnt = js_usize(cnt, "cnt")?;
    self.advance_bytes(cnt)
  }

  /// Clears all visible text and releases shared storage.
  #[wasm_bindgen(js_name = "clear")]
  pub fn clear(&mut self) {
    self.inner.clear();
  }

  /// Truncates the visible string to `new_len` UTF-8 bytes at a character
  /// boundary, leaving `self` unchanged on error.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "truncateBytes")]
  pub fn truncate_bytes_wasm(&mut self, new_len: f64) -> Result<(), JsError> {
    let new_len = js_usize(new_len, "new_len")?;
    self.truncate_bytes(new_len)
  }

  /// Splits at UTF-8 byte boundary `at`, returning `[0, at)` and retaining
  /// `[at, len)` in `self`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "splitToBytes")]
  pub fn split_to_bytes_wasm(&mut self, at: f64) -> Result<WasmUtf8Bytes, JsError> {
    let at = js_usize(at, "at")?;
    self.split_to_bytes(at)
  }

  /// Splits at UTF-8 byte boundary `at`, returning `[at, len)` and retaining
  /// `[0, at)` in `self`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "splitOffBytes")]
  pub fn split_off_bytes_wasm(&mut self, at: f64) -> Result<WasmUtf8Bytes, JsError> {
    let at = js_usize(at, "at")?;
    self.split_off_bytes(at)
  }

  /// Returns an independent view of UTF-8 byte range `[start, end)`, sharing
  /// heap storage when applicable.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "sliceBytes")]
  pub fn slice_bytes_wasm(&self, start: f64, end: f64) -> Result<WasmUtf8Bytes, JsError> {
    let start = js_usize(start, "start")?;
    let end = js_usize(end, "end")?;
    self.slice_bytes(start, end)
  }

  /// Clones this immutable string handle, sharing external or heap storage in
  /// `O(1)`.
  #[wasm_bindgen(js_name = "clone")]
  pub fn clone_wasm(&self) -> WasmUtf8Bytes {
    Self {
      inner: self.inner.clone(),
    }
  }

  /// Copies the visible text into an independent mutable [`WasmUtf8BytesMut`].
  #[wasm_bindgen(js_name = "toMutable")]
  pub fn to_mutable(&self) -> Result<WasmUtf8BytesMut, JsError> {
    Utf8BytesMut::try_copy_from_str(self.inner.as_str())
      .map(WasmUtf8BytesMut::from_inner)
      .map_err(JsError::from)
  }

  /// Returns a JavaScript-protocol [`CharIterator`] sharing this handle's
  /// storage in `O(1)`.
  #[wasm_bindgen(js_name = "iter")]
  pub fn iter(&self) -> CharIterator {
    CharIterator::from_utf8_bytes(self.inner.clone())
  }
}

/// Concrete `#[wasm_bindgen]` wrapper around [`Utf8BytesMut`], exported to
/// JavaScript under the class name `Utf8BytesMut`.
#[wasm_bindgen(js_name = "Utf8BytesMut")]
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WasmUtf8BytesMut {
  inner: Utf8BytesMut,
}

impl WasmUtf8BytesMut {
  /// Wraps an existing [`Utf8BytesMut`] buffer without copying.
  #[inline]
  pub const fn from_inner(inner: Utf8BytesMut) -> Self {
    Self { inner }
  }

  /// Unwraps this wrapper into the underlying [`Utf8BytesMut`] buffer without
  /// copying.
  #[inline]
  pub fn into_inner(self) -> Utf8BytesMut {
    self.inner
  }

  /// Borrows the underlying [`Utf8BytesMut`] buffer.
  #[inline]
  pub const fn as_inner(&self) -> &Utf8BytesMut {
    &self.inner
  }

  /// Mutably borrows the underlying [`Utf8BytesMut`] buffer.
  #[inline]
  pub fn as_inner_mut(&mut self) -> &mut Utf8BytesMut {
    &mut self.inner
  }

  /// Borrows the visible contents as a UTF-8 string slice.
  #[inline]
  pub fn as_str(&self) -> &str {
    self.inner.as_str()
  }

  /// Mutably borrows the visible contents as a UTF-8 string slice.
  #[inline]
  pub fn as_mut_str(&mut self) -> &mut str {
    self.inner.as_mut_str()
  }

  /// Borrows the visible contents as a UTF-8 byte slice.
  #[inline]
  pub fn as_bytes(&self) -> &[u8] {
    self.inner.as_bytes()
  }

  fn decode_lossy_slice(data: &[u8]) -> Result<WasmUtf8BytesMut, JsError> {
    let out_len = crate::utf8::lossy_utf8_len(data)
      .ok_or(TryReserveError::CapacityOverflow)
      .map_err(JsError::from)?;
    let mut out = Utf8BytesMut::try_with_capacity(out_len).map_err(JsError::from)?;
    crate::utf8::write_lossy_utf8(data, |piece| out.push_str(piece));
    debug_assert_eq!(out.len(), out_len);
    Ok(Self::from_inner(out))
  }

  /// Creates an empty `Utf8BytesMut` buffer with capacity for at least
  /// `capacity` UTF-8 bytes.
  pub fn with_capacity(capacity: usize) -> Result<WasmUtf8BytesMut, JsError> {
    Utf8BytesMut::try_with_capacity(capacity)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Validates a byte slice as UTF-8 and copies it into a new `Utf8BytesMut`
  /// buffer.
  pub fn from_bytes(data: &[u8]) -> Result<WasmUtf8BytesMut, JsError> {
    Utf8BytesMut::try_from(data)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Decodes a byte slice as UTF-8, replacing malformed byte sequences with
  /// `U+FFFD`.
  pub fn from_bytes_lossy(data: &[u8]) -> Result<WasmUtf8BytesMut, JsError> {
    if !BytesMut::GROWS && data.len() > Utf8BytesMut::INLINE_CAPACITY {
      return Err(JsError::from(TryReserveError::Bounded(TryPutError {
        requested: data.len(),
        available: Utf8BytesMut::INLINE_CAPACITY,
      })));
    }
    if let Ok(text) = crate::utf8::validate_utf8(data) {
      return Utf8BytesMut::try_copy_from_str(text)
        .map(Self::from_inner)
        .map_err(JsError::from);
    }
    Self::decode_lossy_slice(data)
  }

  /// Copies the UTF-8 encoded bytes into a new byte vector.
  pub fn to_bytes(&self) -> Vec<u8> {
    self.inner.as_bytes().to_vec()
  }

  /// Attempts to reclaim consumed prefix space in existing storage to fit
  /// `additional` more UTF-8 bytes without allocating.
  pub fn try_reclaim(&mut self, additional: usize) -> bool {
    self.inner.try_reclaim(additional)
  }

  /// Advances the read cursor by `count` UTF-8 bytes at a character boundary,
  /// leaving `self` unchanged on error.
  pub fn advance_bytes(&mut self, count: usize) -> Result<(), JsError> {
    self.inner.try_advance(count).map_err(JsError::from)
  }

  /// Inserts a single Unicode scalar value at UTF-8 byte boundary `index`,
  /// leaving `self` unchanged on error.
  pub fn insert_bytes(&mut self, index: usize, ch: &JsString) -> Result<(), JsError> {
    let ch = js_string_to_char(ensure_js_string(ch)?).map_err(JsError::from)?;
    self.inner.try_insert(index, ch).map_err(JsError::from)
  }

  /// Inserts a JavaScript UTF-16 string at UTF-8 byte boundary `index`,
  /// rejecting isolated surrogates and leaving `self` unchanged on error.
  pub fn insert_str_bytes(&mut self, index: usize, s: &JsString) -> Result<(), JsError> {
    insert_js_string(&mut self.inner, index, s)
  }

  /// Replaces UTF-8 byte range `[start, end)` with `replacement`, rejecting
  /// isolated surrogates and non-boundary ranges without modifying `self`.
  pub fn replace_range_bytes(
    &mut self,
    start: usize,
    end: usize,
    replacement: &JsString,
  ) -> Result<(), JsError> {
    replace_range_js_string(&mut self.inner, start, end, replacement)
  }

  /// Removes and returns the Unicode scalar value at UTF-8 byte boundary
  /// `index`, leaving `self` unchanged on error.
  pub fn remove_bytes(&mut self, index: usize) -> Result<String, JsError> {
    self
      .inner
      .try_remove(index)
      .map(|ch| ch.to_string())
      .map_err(JsError::from)
  }

  /// Truncates the visible string to `new_len` UTF-8 bytes at a character
  /// boundary, leaving `self` unchanged on error.
  pub fn truncate_bytes(&mut self, new_len: usize) -> Result<(), JsError> {
    self.inner.try_truncate(new_len).map_err(JsError::from)
  }

  /// Reserves capacity for at least `additional` more UTF-8 bytes.
  pub fn reserve(&mut self, additional: usize) -> Result<(), JsError> {
    self.inner.try_reserve(additional).map_err(JsError::from)
  }

  /// Splits at UTF-8 byte boundary `at`, returning `[0, at)` and retaining
  /// `[at, len)` in `self`.
  pub fn split_to_bytes(&mut self, at: usize) -> Result<WasmUtf8BytesMut, JsError> {
    self
      .inner
      .try_split_to(at)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Splits at UTF-8 byte boundary `at` (`0 <= at <= byteLength()`), returning
  /// `[at, len)` and retaining `[0, at)` in `self`.
  pub fn split_off_bytes(&mut self, at: usize) -> Result<WasmUtf8BytesMut, JsError> {
    self
      .inner
      .try_split_off(at)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Copies UTF-8 byte range `[start, end)` into an independent mutable
  /// `Utf8BytesMut`.
  pub fn slice_bytes(&self, start: usize, end: usize) -> Result<WasmUtf8BytesMut, JsError> {
    let range =
      crate::utf8::checked_char_range(self.inner.as_str(), start..end).map_err(JsError::from)?;
    Utf8BytesMut::try_copy_from_str(&self.inner.as_str()[range])
      .map(Self::from_inner)
      .map_err(JsError::from)
  }
}

impl From<Utf8BytesMut> for WasmUtf8BytesMut {
  #[inline]
  fn from(inner: Utf8BytesMut) -> Self {
    Self { inner }
  }
}

impl From<WasmUtf8BytesMut> for Utf8BytesMut {
  #[inline]
  fn from(wrapper: WasmUtf8BytesMut) -> Self {
    wrapper.inner
  }
}

impl AsRef<str> for WasmUtf8BytesMut {
  #[inline]
  fn as_ref(&self) -> &str {
    self.inner.as_str()
  }
}

impl AsRef<[u8]> for WasmUtf8BytesMut {
  #[inline]
  fn as_ref(&self) -> &[u8] {
    self.inner.as_bytes()
  }
}

impl fmt::Display for WasmUtf8BytesMut {
  #[inline]
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Display::fmt(&self.inner, f)
  }
}

#[wasm_bindgen(js_class = "Utf8BytesMut")]
impl WasmUtf8BytesMut {
  /// Creates an empty `Utf8BytesMut` buffer without allocating.
  #[wasm_bindgen(constructor)]
  pub fn new() -> Self {
    Self {
      inner: Utf8BytesMut::new(),
    }
  }

  /// Creates an empty `Utf8BytesMut` buffer with capacity for at least
  /// `capacity` UTF-8 bytes.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "withCapacity")]
  pub fn with_capacity_wasm(capacity: f64) -> Result<WasmUtf8BytesMut, JsError> {
    let capacity = js_usize(capacity, "capacity")?;
    Self::with_capacity(capacity)
  }

  /// Validates a JavaScript UTF-16 string (rejecting isolated surrogates
  /// without `U+FFFD` replacement) and converts it into a new `Utf8BytesMut`
  /// buffer.
  #[wasm_bindgen(js_name = "fromString")]
  pub fn from_string(s: &JsString) -> Result<WasmUtf8BytesMut, JsError> {
    Utf8BytesMut::try_from_js_string(ensure_js_string(s)?)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Validates a JavaScript `Uint8Array` as UTF-8 and copies it into a new
  /// `Utf8BytesMut` buffer.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "fromBytes")]
  pub fn from_bytes_wasm(data: &Uint8Array) -> Result<WasmUtf8BytesMut, JsError> {
    let raw: BytesMut = try_vec_mut_from_uint8_array(data)?;
    Utf8BytesMut::from_utf8(raw)
      .map(Self::from_inner)
      .map_err(|err| JsError::from(FromBytesError::InvalidUtf8(err.utf8_error())))
  }

  /// Decodes a JavaScript `Uint8Array` as UTF-8, replacing malformed byte
  /// sequences with `U+FFFD`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "fromBytesLossy")]
  pub fn from_bytes_lossy_wasm(data: &Uint8Array) -> Result<WasmUtf8BytesMut, JsError> {
    let raw: BytesMut = try_vec_mut_from_uint8_array(data)?;
    match Utf8BytesMut::from_utf8(raw) {
      Ok(valid) => Ok(Self::from_inner(valid)),
      Err(err) => Self::decode_lossy_slice(err.as_bytes()),
    }
  }

  /// Returns the visible contents as a JavaScript string.
  #[wasm_bindgen(js_name = "toString")]
  pub fn to_string_wasm(&self) -> String {
    self.inner.as_str().to_string()
  }

  /// Copies the UTF-8 encoded bytes into a new JavaScript `Uint8Array`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "toBytes")]
  pub fn to_bytes_wasm(&self) -> Uint8Array {
    self.inner.to_uint8_array()
  }

  /// Returns the UTF-8 byte length of the visible string.
  #[wasm_bindgen(js_name = "byteLength")]
  pub fn byte_length(&self) -> usize {
    self.inner.len()
  }

  /// Returns the number of Unicode scalar values (`char`s) in the visible
  /// string.
  #[wasm_bindgen(js_name = "charLength")]
  pub fn char_length(&self) -> usize {
    self.inner.as_str().chars().count()
  }

  /// Returns `true` if the visible string has zero bytes.
  #[wasm_bindgen(js_name = "isEmpty")]
  pub fn is_empty(&self) -> bool {
    self.inner.is_empty()
  }

  /// Returns the capacity of this view in UTF-8 bytes without reclaiming or
  /// growing.
  #[wasm_bindgen(js_name = "capacity")]
  pub fn capacity(&self) -> usize {
    self.inner.capacity()
  }

  /// Returns `true` if the UTF-8 bytes live inline inside the handle without a
  /// heap allocation.
  #[wasm_bindgen(js_name = "isInline")]
  pub fn is_inline(&self) -> bool {
    self.inner.as_inner().is_inline_storage()
  }

  /// Returns `true` if the UTF-8 bytes live in a heap window.
  #[wasm_bindgen(js_name = "isHeap")]
  pub fn is_heap(&self) -> bool {
    !self.inner.as_inner().is_inline_storage()
  }

  /// Attempts to reclaim consumed prefix space in existing storage to fit
  /// `additional` more UTF-8 bytes without allocating.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "tryReclaim")]
  pub fn try_reclaim_wasm(&mut self, additional: f64) -> Result<bool, JsError> {
    let additional = js_usize(additional, "additional")?;
    Ok(self.try_reclaim(additional))
  }

  /// Returns the number of readable UTF-8 bytes remaining.
  #[wasm_bindgen(js_name = "remainingBytes")]
  pub fn remaining_bytes(&self) -> usize {
    self.inner.len()
  }

  /// Advances the read cursor by `count` UTF-8 bytes at a character boundary,
  /// leaving `self` unchanged on error.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "advanceBytes")]
  pub fn advance_bytes_wasm(&mut self, count: f64) -> Result<(), JsError> {
    let count = js_usize(count, "count")?;
    self.advance_bytes(count)
  }

  /// Appends a single Unicode scalar value decoded from `ch`, rejecting empty
  /// strings, multi-scalar strings, and isolated UTF-16 surrogates without
  /// modifying `self`.
  #[wasm_bindgen(js_name = "push")]
  pub fn push(&mut self, ch: &JsString) -> Result<(), JsError> {
    let ch = js_string_to_char(ensure_js_string(ch)?).map_err(JsError::from)?;
    self.inner.try_push(ch).map_err(JsError::from)
  }

  /// Appends a JavaScript UTF-16 string, rejecting isolated surrogates without
  /// `U+FFFD` replacement and leaving `self` unchanged on error.
  #[wasm_bindgen(js_name = "pushStr")]
  pub fn push_str(&mut self, s: &JsString) -> Result<(), JsError> {
    append_js_string(&mut self.inner, s)
  }

  /// Inserts a single Unicode scalar value at UTF-8 byte boundary `index`,
  /// leaving `self` unchanged on error.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "insertBytes")]
  pub fn insert_bytes_wasm(&mut self, index: f64, ch: &JsString) -> Result<(), JsError> {
    let index = js_usize(index, "index")?;
    self.insert_bytes(index, ch)
  }

  /// Inserts a JavaScript UTF-16 string at UTF-8 byte boundary `index`,
  /// rejecting isolated surrogates and leaving `self` unchanged on error.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "insertStrBytes")]
  pub fn insert_str_bytes_wasm(&mut self, index: f64, s: &JsString) -> Result<(), JsError> {
    let index = js_usize(index, "index")?;
    self.insert_str_bytes(index, s)
  }

  /// Replaces UTF-8 byte range `[start, end)` with `replacement`, rejecting
  /// isolated surrogates and non-boundary ranges without modifying `self`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "replaceRangeBytes")]
  pub fn replace_range_bytes_wasm(
    &mut self,
    start: f64,
    end: f64,
    replacement: &JsString,
  ) -> Result<(), JsError> {
    let start = js_usize(start, "start")?;
    let end = js_usize(end, "end")?;
    self.replace_range_bytes(start, end, replacement)
  }

  /// Removes and returns the Unicode scalar value at UTF-8 byte boundary
  /// `index`, leaving `self` unchanged on error.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "removeBytes")]
  pub fn remove_bytes_wasm(&mut self, index: f64) -> Result<String, JsError> {
    let index = js_usize(index, "index")?;
    self.remove_bytes(index)
  }

  /// Removes and returns the final Unicode scalar value, or `None` (`undefined`
  /// in JavaScript) if empty.
  #[wasm_bindgen(js_name = "pop")]
  pub fn pop(&mut self) -> Option<String> {
    self.inner.pop().map(|ch| ch.to_string())
  }

  /// Clears all visible text while preserving capacity.
  #[wasm_bindgen(js_name = "clear")]
  pub fn clear(&mut self) {
    self.inner.clear();
  }

  /// Truncates the visible string to `new_len` UTF-8 bytes at a character
  /// boundary, leaving `self` unchanged on error.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "truncateBytes")]
  pub fn truncate_bytes_wasm(&mut self, new_len: f64) -> Result<(), JsError> {
    let new_len = js_usize(new_len, "new_len")?;
    self.truncate_bytes(new_len)
  }

  /// Reserves capacity for at least `additional` more UTF-8 bytes.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "reserve")]
  pub fn reserve_wasm(&mut self, additional: f64) -> Result<(), JsError> {
    let additional = js_usize(additional, "additional")?;
    self.reserve(additional)
  }

  /// Splits at UTF-8 byte boundary `at`, returning `[0, at)` and retaining
  /// `[at, len)` in `self`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "splitToBytes")]
  pub fn split_to_bytes_wasm(&mut self, at: f64) -> Result<WasmUtf8BytesMut, JsError> {
    let at = js_usize(at, "at")?;
    self.split_to_bytes(at)
  }

  /// Splits at UTF-8 byte boundary `at` (`0 <= at <= byteLength()`), returning
  /// `[at, len)` and retaining `[0, at)` in `self`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "splitOffBytes")]
  pub fn split_off_bytes_wasm(&mut self, at: f64) -> Result<WasmUtf8BytesMut, JsError> {
    let at = js_usize(at, "at")?;
    self.split_off_bytes(at)
  }

  /// Splits all visible text into a new `Utf8BytesMut`, leaving `self` empty
  /// with any remaining spare capacity.
  #[wasm_bindgen(js_name = "split")]
  pub fn split(&mut self) -> WasmUtf8BytesMut {
    Self::from_inner(self.inner.split())
  }

  /// Moves the text of `other` onto the end of `self` and leaves `other` empty. Adjacent heap
  /// views of one allocation join in place, and other text is copied. On an error both strings
  /// keep their text.
  #[wasm_bindgen(js_name = "unsplit")]
  pub fn unsplit(&mut self, other: &mut WasmUtf8BytesMut) -> Result<(), JsError> {
    if self.inner.is_empty() {
      core::mem::swap(&mut self.inner, &mut other.inner);
      return Ok(());
    }
    if let Err(taken) = self.inner.try_unsplit(core::mem::take(&mut other.inner)) {
      let copied = self.inner.try_push_str(taken.as_str());
      if copied.is_err() {
        other.inner = taken;
      }
      copied.map_err(JsError::from)?;
    }
    Ok(())
  }

  /// Copies UTF-8 byte range `[start, end)` into an independent mutable
  /// `Utf8BytesMut`.
  #[doc(hidden)]
  #[wasm_bindgen(js_name = "sliceBytes")]
  pub fn slice_bytes_wasm(&self, start: f64, end: f64) -> Result<WasmUtf8BytesMut, JsError> {
    let start = js_usize(start, "start")?;
    let end = js_usize(end, "end")?;
    self.slice_bytes(start, end)
  }

  /// Returns an independent mutable clone of the visible string.
  #[wasm_bindgen(js_name = "clone")]
  pub fn clone_wasm(&self) -> WasmUtf8BytesMut {
    Self {
      inner: self.inner.clone(),
    }
  }

  /// Freezes the current contents into an immutable [`WasmUtf8Bytes`] and
  /// resets `self` to empty.
  ///
  /// If freezing fails, on targets without shared allocation ownership or because
  /// memory is refused, `self` is left intact.
  #[wasm_bindgen(js_name = "freeze")]
  pub fn freeze(&mut self) -> Result<WasmUtf8Bytes, JsError> {
    let current = core::mem::take(&mut self.inner);
    match current.try_freeze() {
      Ok(frozen) => Ok(WasmUtf8Bytes::from_inner(frozen)),
      Err(error) => {
        let kind = error.kind();
        self.inner = error.into_value();
        Err(match kind {
          ConversionErrorKind::AllocError => JsError::from(TryReserveError::AllocError),
          ConversionErrorKind::Unrepresentable => JsError::from(TryPutError {
            requested: self.inner.len(),
            available: Utf8Bytes::copy_limit(),
          }),
        })
      }
    }
  }

  /// Alias for [`WasmUtf8BytesMut::freeze`] preserving `freezeShared` method
  /// parity.
  #[wasm_bindgen(js_name = "freezeShared")]
  pub fn freeze_shared(&mut self) -> Result<WasmUtf8Bytes, JsError> {
    self.freeze()
  }

  /// Returns a JavaScript-protocol [`CharIterator`] over a snapshot of the
  /// current visible text.
  #[wasm_bindgen(js_name = "iter")]
  pub fn iter(&self) -> CharIterator {
    CharIterator::from_string(self.inner.as_str().to_string())
  }
}
