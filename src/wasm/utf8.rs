use core::fmt;

use super::{
  alloc::{
    borrow::Cow,
    string::{String, ToString},
    vec::Vec,
  },
  iter::CharIterator,
  js_string_to_char, js_string_to_string,
};
use js_sys::JsString;
use wasm_bindgen::prelude::*;

use crate::{TryPutError, Utf8Bytes, Utf8BytesMut};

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
    Utf8Bytes::try_from_js_string(s)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Validates a byte slice (`Uint8Array` in JavaScript) as UTF-8 and copies it
  /// into a new `Utf8Bytes` handle.
  #[wasm_bindgen(js_name = "fromBytes")]
  pub fn from_bytes(data: &[u8]) -> Result<WasmUtf8Bytes, JsError> {
    let text = crate::utf8::validate_utf8(data).map_err(JsError::from)?;
    Utf8Bytes::try_copy_from_str(text)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Decodes a byte slice (`Uint8Array` in JavaScript) as UTF-8, replacing
  /// malformed byte sequences with `U+FFFD`.
  #[wasm_bindgen(js_name = "fromBytesLossy")]
  pub fn from_bytes_lossy(data: &[u8]) -> Result<WasmUtf8Bytes, JsError> {
    if let Ok(text) = crate::utf8::validate_utf8(data) {
      return Utf8Bytes::try_copy_from_str(text)
        .map(Self::from_inner)
        .map_err(JsError::from);
    }
    match String::from_utf8_lossy(data) {
      Cow::Borrowed(text) => Utf8Bytes::try_copy_from_str(text)
        .map(Self::from_inner)
        .map_err(JsError::from),
      Cow::Owned(text) => {
        if text.len() <= Utf8Bytes::INLINE_CAPACITY {
          return Utf8Bytes::try_copy_from_str(&text)
            .map(Self::from_inner)
            .map_err(JsError::from);
        }
        #[cfg(packvec_atomic)]
        {
          Utf8Bytes::try_from_string(text)
            .map(Self::from_inner)
            .map_err(|left| {
              JsError::from(TryPutError {
                requested: left.len(),
                available: Utf8Bytes::copy_limit(),
              })
            })
        }
        #[cfg(not(packvec_atomic))]
        {
          Err(JsError::from(TryPutError {
            requested: text.len(),
            available: Utf8Bytes::copy_limit(),
          }))
        }
      }
    }
  }

  /// Returns the visible contents as a JavaScript string.
  #[wasm_bindgen(js_name = "toString")]
  pub fn to_string_wasm(&self) -> String {
    self.inner.as_str().to_string()
  }

  /// Copies the UTF-8 encoded bytes into a new byte vector (`Uint8Array` in
  /// JavaScript).
  #[wasm_bindgen(js_name = "toBytes")]
  pub fn to_bytes(&self) -> Vec<u8> {
    self.inner.as_bytes().to_vec()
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
  #[wasm_bindgen(js_name = "advanceBytes")]
  pub fn advance_bytes(&mut self, cnt: usize) -> Result<(), JsError> {
    self.inner.try_advance(cnt).map_err(JsError::from)
  }

  /// Clears all visible text and releases shared storage.
  #[wasm_bindgen(js_name = "clear")]
  pub fn clear(&mut self) {
    self.inner.clear();
  }

  /// Truncates the visible string to `new_len` UTF-8 bytes at a character
  /// boundary, leaving `self` unchanged on error.
  #[wasm_bindgen(js_name = "truncateBytes")]
  pub fn truncate_bytes(&mut self, new_len: usize) -> Result<(), JsError> {
    self.inner.try_truncate(new_len).map_err(JsError::from)
  }

  /// Splits at UTF-8 byte boundary `at`, returning `[0, at)` and retaining
  /// `[at, len)` in `self`.
  #[wasm_bindgen(js_name = "splitToBytes")]
  pub fn split_to_bytes(&mut self, at: usize) -> Result<WasmUtf8Bytes, JsError> {
    self
      .inner
      .try_split_to(at)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Splits at UTF-8 byte boundary `at`, returning `[at, len)` and retaining
  /// `[0, at)` in `self`.
  #[wasm_bindgen(js_name = "splitOffBytes")]
  pub fn split_off_bytes(&mut self, at: usize) -> Result<WasmUtf8Bytes, JsError> {
    self
      .inner
      .try_split_off(at)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Returns an independent view of UTF-8 byte range `[start, end)`, sharing
  /// heap storage when applicable.
  #[wasm_bindgen(js_name = "sliceBytes")]
  pub fn slice_bytes(&self, start: usize, end: usize) -> Result<WasmUtf8Bytes, JsError> {
    self
      .inner
      .try_slice(start..end)
      .map(Self::from_inner)
      .map_err(JsError::from)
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
  #[wasm_bindgen(js_name = "withCapacity")]
  pub fn with_capacity(capacity: usize) -> Result<WasmUtf8BytesMut, JsError> {
    Utf8BytesMut::try_with_capacity(capacity)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Validates a JavaScript UTF-16 string (rejecting isolated surrogates
  /// without `U+FFFD` replacement) and converts it into a new `Utf8BytesMut`
  /// buffer.
  #[wasm_bindgen(js_name = "fromString")]
  pub fn from_string(s: &JsString) -> Result<WasmUtf8BytesMut, JsError> {
    Utf8BytesMut::try_from_js_string(s)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Validates a byte slice (`Uint8Array` in JavaScript) as UTF-8 and copies it
  /// into a new `Utf8BytesMut` buffer.
  #[wasm_bindgen(js_name = "fromBytes")]
  pub fn from_bytes(data: &[u8]) -> Result<WasmUtf8BytesMut, JsError> {
    let text = crate::utf8::validate_utf8(data).map_err(JsError::from)?;
    Utf8BytesMut::try_copy_from_str(text)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Decodes a byte slice (`Uint8Array` in JavaScript) as UTF-8, replacing
  /// malformed byte sequences with `U+FFFD`.
  #[wasm_bindgen(js_name = "fromBytesLossy")]
  pub fn from_bytes_lossy(data: &[u8]) -> Result<WasmUtf8BytesMut, JsError> {
    if let Ok(text) = crate::utf8::validate_utf8(data) {
      return Utf8BytesMut::try_copy_from_str(text)
        .map(Self::from_inner)
        .map_err(JsError::from);
    }
    match String::from_utf8_lossy(data) {
      Cow::Borrowed(text) => Utf8BytesMut::try_copy_from_str(text)
        .map(Self::from_inner)
        .map_err(JsError::from),
      Cow::Owned(text) => {
        if text.len() <= Utf8BytesMut::INLINE_CAPACITY {
          return Utf8BytesMut::try_copy_from_str(&text)
            .map(Self::from_inner)
            .map_err(JsError::from);
        }
        #[cfg(any(feature = "std", feature = "alloc"))]
        {
          Utf8BytesMut::try_from_string(text)
            .map(Self::from_inner)
            .map_err(|left| {
              JsError::from(TryPutError {
                requested: left.len(),
                available: Utf8BytesMut::INLINE_CAPACITY,
              })
            })
        }
        #[cfg(not(any(feature = "std", feature = "alloc")))]
        {
          Err(JsError::from(TryPutError {
            requested: text.len(),
            available: Utf8BytesMut::INLINE_CAPACITY,
          }))
        }
      }
    }
  }

  /// Returns the visible contents as a JavaScript string.
  #[wasm_bindgen(js_name = "toString")]
  pub fn to_string_wasm(&self) -> String {
    self.inner.as_str().to_string()
  }

  /// Copies the UTF-8 encoded bytes into a new byte vector (`Uint8Array` in
  /// JavaScript).
  #[wasm_bindgen(js_name = "toBytes")]
  pub fn to_bytes(&self) -> Vec<u8> {
    self.inner.as_bytes().to_vec()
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
  #[wasm_bindgen(js_name = "tryReclaim")]
  pub fn try_reclaim(&mut self, additional: usize) -> bool {
    self.inner.try_reclaim(additional)
  }

  /// Returns the number of readable UTF-8 bytes remaining.
  #[wasm_bindgen(js_name = "remainingBytes")]
  pub fn remaining_bytes(&self) -> usize {
    self.inner.len()
  }

  /// Advances the read cursor by `count` UTF-8 bytes at a character boundary,
  /// leaving `self` unchanged on error.
  #[wasm_bindgen(js_name = "advanceBytes")]
  pub fn advance_bytes(&mut self, count: usize) -> Result<(), JsError> {
    self.inner.try_advance(count).map_err(JsError::from)
  }

  /// Appends a single Unicode scalar value decoded from `ch`, rejecting empty
  /// strings, multi-scalar strings, and isolated UTF-16 surrogates without
  /// modifying `self`.
  #[wasm_bindgen(js_name = "push")]
  pub fn push(&mut self, ch: &JsString) -> Result<(), JsError> {
    let ch = js_string_to_char(ch).map_err(JsError::from)?;
    self.inner.try_push(ch).map_err(JsError::from)
  }

  /// Appends a JavaScript UTF-16 string, rejecting isolated surrogates without
  /// `U+FFFD` replacement and leaving `self` unchanged on error.
  #[wasm_bindgen(js_name = "pushStr")]
  pub fn push_str(&mut self, s: &JsString) -> Result<(), JsError> {
    let s = js_string_to_string(s).map_err(JsError::from)?;
    self.inner.try_push_str(&s).map_err(JsError::from)
  }

  /// Inserts a single Unicode scalar value at UTF-8 byte boundary `index`,
  /// leaving `self` unchanged on error.
  #[wasm_bindgen(js_name = "insertBytes")]
  pub fn insert_bytes(&mut self, index: usize, ch: &JsString) -> Result<(), JsError> {
    let ch = js_string_to_char(ch).map_err(JsError::from)?;
    self.inner.try_insert(index, ch).map_err(JsError::from)
  }

  /// Inserts a JavaScript UTF-16 string at UTF-8 byte boundary `index`,
  /// rejecting isolated surrogates and leaving `self` unchanged on error.
  #[wasm_bindgen(js_name = "insertStrBytes")]
  pub fn insert_str_bytes(&mut self, index: usize, s: &JsString) -> Result<(), JsError> {
    let s = js_string_to_string(s).map_err(JsError::from)?;
    self.inner.try_insert_str(index, &s).map_err(JsError::from)
  }

  /// Replaces UTF-8 byte range `[start, end)` with `replacement`, rejecting
  /// isolated surrogates and non-boundary ranges without modifying `self`.
  #[wasm_bindgen(js_name = "replaceRangeBytes")]
  pub fn replace_range_bytes(
    &mut self,
    start: usize,
    end: usize,
    replacement: &JsString,
  ) -> Result<(), JsError> {
    let replacement = js_string_to_string(replacement).map_err(JsError::from)?;
    self
      .inner
      .try_replace_range(start..end, &replacement)
      .map_err(JsError::from)
  }

  /// Removes and returns the Unicode scalar value at UTF-8 byte boundary
  /// `index`, leaving `self` unchanged on error.
  #[wasm_bindgen(js_name = "removeBytes")]
  pub fn remove_bytes(&mut self, index: usize) -> Result<String, JsError> {
    self
      .inner
      .try_remove(index)
      .map(|ch| ch.to_string())
      .map_err(JsError::from)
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
  #[wasm_bindgen(js_name = "truncateBytes")]
  pub fn truncate_bytes(&mut self, new_len: usize) -> Result<(), JsError> {
    self.inner.try_truncate(new_len).map_err(JsError::from)
  }

  /// Reserves capacity for at least `additional` more UTF-8 bytes.
  #[wasm_bindgen(js_name = "reserve")]
  pub fn reserve(&mut self, additional: usize) -> Result<(), JsError> {
    self.inner.try_reserve(additional).map_err(JsError::from)
  }

  /// Splits at UTF-8 byte boundary `at`, returning `[0, at)` and retaining
  /// `[at, len)` in `self`.
  #[wasm_bindgen(js_name = "splitToBytes")]
  pub fn split_to_bytes(&mut self, at: usize) -> Result<WasmUtf8BytesMut, JsError> {
    self
      .inner
      .try_split_to(at)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Splits at UTF-8 byte boundary `at` (`0 <= at <= byteLength()`), returning
  /// `[at, len)` and retaining `[0, at)` in `self`.
  #[wasm_bindgen(js_name = "splitOffBytes")]
  pub fn split_off_bytes(&mut self, at: usize) -> Result<WasmUtf8BytesMut, JsError> {
    self
      .inner
      .try_split_off(at)
      .map(Self::from_inner)
      .map_err(JsError::from)
  }

  /// Splits all visible text into a new `Utf8BytesMut`, leaving `self` empty
  /// with any remaining spare capacity.
  #[wasm_bindgen(js_name = "split")]
  pub fn split(&mut self) -> WasmUtf8BytesMut {
    Self::from_inner(self.inner.split())
  }

  /// Appends `other` to `self`, merging adjacent heap views in place when
  /// possible.
  #[wasm_bindgen(js_name = "unsplit")]
  pub fn unsplit(&mut self, other: WasmUtf8BytesMut) -> Result<(), JsError> {
    if self.inner.is_empty() {
      self.inner = other.inner;
      return Ok(());
    }
    if let Err(other_inner) = self.inner.try_unsplit(other.inner) {
      self
        .inner
        .try_push_str(other_inner.as_str())
        .map_err(JsError::from)?;
    }
    Ok(())
  }

  /// Copies UTF-8 byte range `[start, end)` into an independent mutable
  /// `Utf8BytesMut`.
  #[wasm_bindgen(js_name = "sliceBytes")]
  pub fn slice_bytes(&self, start: usize, end: usize) -> Result<WasmUtf8BytesMut, JsError> {
    self
      .inner
      .try_slice(start..end)
      .map(Self::from_inner)
      .map_err(JsError::from)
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
  /// If freezing fails on targets without shared allocation ownership, `self`
  /// is left intact.
  #[wasm_bindgen(js_name = "freeze")]
  pub fn freeze(&mut self) -> Result<WasmUtf8Bytes, JsError> {
    let current = core::mem::take(&mut self.inner);
    match current.try_freeze() {
      Ok(frozen) => Ok(WasmUtf8Bytes::from_inner(frozen)),
      Err(restored) => {
        let requested = restored.len();
        self.inner = restored;
        Err(JsError::from(TryPutError {
          requested,
          available: Utf8Bytes::copy_limit(),
        }))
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
