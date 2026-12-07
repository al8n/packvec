//! WebAssembly and JavaScript interoperability via `wasm-bindgen` and `js-sys`.
//!
//! This module provides:
//!
//! - Strict UTF-16 validation and scalar decoding ([`validate_utf16`],
//!   [`decode_utf16_scalar`], [`js_string_to_string`], and [`js_string_to_char`])
//!   that reject isolated high or low surrogates with [`InvalidUtf16`] or
//!   [`InvalidUtf16Scalar`] instead of silently substituting `U+FFFD`,
//!   preserving the structural UTF-8 invariant of [`Utf8Vec`] and [`Utf8VecMut`].
//! - Direct `js_sys::Uint8Array`, `js_sys::JsString`, and `wasm_bindgen::JsValue`
//!   conversions across [`Vec<u8, S>`](Vec), [`VecMut<u8, S>`](VecMut),
//!   [`Utf8Vec<S>`](Utf8Vec), [`Utf8VecMut<S>`](Utf8VecMut), [`ThinVec<u8>`](ThinVec),
//!   and (with `alloc` or `std`) `LocalVec<u8, S>` and `LocalThinVec<u8>`.
//! - Concrete `#[wasm_bindgen]` wrapper classes for default-budget handles:
//!   [`WasmBytes`] (`Bytes`), [`WasmBytesMut`] (`BytesMut`),
//!   [`WasmUtf8Bytes`] (`Utf8Bytes`), [`WasmUtf8BytesMut`] (`Utf8BytesMut`),
//!   [`ByteIterator`], and [`CharIterator`].
//!
//! # Examples
//!
//! Pure-Rust UTF-16 validation runs on both native and WebAssembly targets:
//!
//! ```
//! use packvec::wasm::{InvalidUtf16Scalar, decode_utf16_scalar, validate_utf16};
//!
//! // "a🚀" in UTF-16: 'a' (1 UTF-8 byte) + U+1F680 surrogate pair (4 UTF-8 bytes).
//! assert_eq!(validate_utf16(&[0x0061, 0xD83D, 0xDE80]), Ok(5));
//!
//! // Unpaired high surrogate is rejected with its exact code-unit index.
//! let err = validate_utf16(&[0x0061, 0xD800]).unwrap_err();
//! assert_eq!(err.index(), 1);
//! assert_eq!(err.code_unit(), 0xD800);
//!
//! assert_eq!(decode_utf16_scalar(&[0xD83D, 0xDE80]), Ok('🚀'));
//! assert_eq!(decode_utf16_scalar(&[]), Err(InvalidUtf16Scalar::Empty));
//! ```
//!
//! Converting between `packvec` handles and JavaScript `Uint8Array` / `JsString`
//! values on WebAssembly targets:
//!
//! ```
//! use js_sys::{JsString, Uint8Array};
//! use packvec::{Bytes, Utf8Bytes, wasm::FromJsStringError};
//!
//! fn roundtrip_bytes(input: &Uint8Array) -> Uint8Array {
//!   let bytes = Bytes::try_from_uint8_array(input).expect("fits in Bytes");
//!   bytes.to_uint8_array()
//! }
//!
//! fn roundtrip_text(input: &JsString) -> Result<JsString, FromJsStringError> {
//!   let text = Utf8Bytes::try_from_js_string(input)?;
//!   Ok(text.to_js_string())
//! }
//! ```

// `wasm-bindgen` and `js-sys` link `alloc` in every build regardless of whether
// `packvec`'s `alloc` or `std` feature is enabled.
extern crate alloc;

mod bytes;
mod iter;
mod utf8;

#[cfg(test)]
mod tests;

use core::{
  fmt,
  panic::{RefUnwindSafe, UnwindSafe},
};

#[cfg(any(feature = "std", feature = "alloc"))]
use alloc::rc::Rc;
use js_sys::{JsString, Uint8Array};
use wasm_bindgen::JsValue;

use crate::{
  FromBytesError, InlineSize, ThinVec, TryPutError, TryReserveError, Utf8Vec, Utf8VecMut, Vec,
  VecMut, WritableSize,
};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::{
  LocalThinVec, LocalVec,
  layout::{class, local::MAX_RC_BYTES},
};

pub use bytes::{WasmBytes, WasmBytesMut};
pub use iter::{ByteIterator, CharIterator};
pub use utf8::{WasmUtf8Bytes, WasmUtf8BytesMut};

/// An unpaired UTF-16 surrogate code unit encountered while validating a
/// UTF-16 sequence or JavaScript string.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InvalidUtf16 {
  index: usize,
  code_unit: u16,
}

impl InvalidUtf16 {
  /// Creates an error recording an unpaired UTF-16 surrogate `code_unit` at
  /// UTF-16 code-unit `index`.
  #[inline]
  pub const fn new(index: usize, code_unit: u16) -> Self {
    Self { index, code_unit }
  }

  /// Returns the zero-based UTF-16 code-unit index of the unpaired surrogate.
  #[inline]
  pub const fn index(&self) -> usize {
    self.index
  }

  /// Returns the unpaired UTF-16 surrogate code unit (`0xD800..=0xDFFF`).
  #[inline]
  pub const fn code_unit(&self) -> u16 {
    self.code_unit
  }
}

impl fmt::Display for InvalidUtf16 {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(
      f,
      "strings must not contain isolated UTF-16 surrogates: unpaired surrogate 0x{:04X} at UTF-16 code unit index {}",
      self.code_unit, self.index
    )
  }
}

impl core::error::Error for InvalidUtf16 {}

#[cfg(feature = "std")]
impl From<InvalidUtf16> for std::io::Error {
  fn from(error: InvalidUtf16) -> Self {
    Self::new(std::io::ErrorKind::InvalidData, error)
  }
}

/// Failure to decode a UTF-16 sequence or JavaScript string as a single Unicode
/// scalar value (`char`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InvalidUtf16Scalar {
  /// The UTF-16 sequence contained zero code units.
  Empty,
  /// The UTF-16 sequence encoded more than one Unicode scalar value.
  MultipleScalars,
  /// The UTF-16 sequence contained an unpaired surrogate code unit.
  InvalidUtf16(InvalidUtf16),
}

impl InvalidUtf16Scalar {
  /// Returns `true` if the input was empty.
  #[inline]
  pub const fn is_empty(&self) -> bool {
    matches!(self, Self::Empty)
  }

  /// Returns `true` if the input encoded multiple Unicode scalar values.
  #[inline]
  pub const fn is_multiple_scalars(&self) -> bool {
    matches!(self, Self::MultipleScalars)
  }

  /// Returns `true` if the input contained an unpaired UTF-16 surrogate.
  #[inline]
  pub const fn is_invalid_utf16(&self) -> bool {
    matches!(self, Self::InvalidUtf16(_))
  }

  /// Returns the underlying [`InvalidUtf16`] error when this failure was caused
  /// by an unpaired surrogate.
  #[inline]
  pub const fn invalid_utf16(&self) -> Option<InvalidUtf16> {
    match self {
      Self::InvalidUtf16(error) => Some(*error),
      Self::Empty | Self::MultipleScalars => None,
    }
  }

  /// Unwraps the underlying [`InvalidUtf16`] error, or returns `Err(self)` if
  /// this error has a different variant.
  #[inline]
  pub const fn try_unwrap_invalid_utf16(self) -> Result<InvalidUtf16, Self> {
    match self {
      Self::InvalidUtf16(error) => Ok(error),
      other => Err(other),
    }
  }

  /// Unwraps the underlying [`InvalidUtf16`] error.
  ///
  /// # Panics
  ///
  /// Panics if `self` is not [`Self::InvalidUtf16`].
  #[inline]
  #[track_caller]
  pub const fn unwrap_invalid_utf16(self) -> InvalidUtf16 {
    match self {
      Self::InvalidUtf16(error) => error,
      Self::Empty | Self::MultipleScalars => {
        panic!("called `InvalidUtf16Scalar::unwrap_invalid_utf16()` on a non-`InvalidUtf16` value")
      }
    }
  }
}

impl fmt::Display for InvalidUtf16Scalar {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Empty => f.write_str("expected a single Unicode scalar value, got an empty string"),
      Self::MultipleScalars => {
        f.write_str("expected a single Unicode scalar value, got multiple scalar values")
      }
      Self::InvalidUtf16(error) => fmt::Display::fmt(error, f),
    }
  }
}

impl core::error::Error for InvalidUtf16Scalar {
  fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
    match self {
      Self::InvalidUtf16(error) => Some(error),
      Self::Empty | Self::MultipleScalars => None,
    }
  }
}

impl From<InvalidUtf16> for InvalidUtf16Scalar {
  #[inline]
  fn from(error: InvalidUtf16) -> Self {
    Self::InvalidUtf16(error)
  }
}

#[cfg(feature = "std")]
impl From<InvalidUtf16Scalar> for std::io::Error {
  fn from(error: InvalidUtf16Scalar) -> Self {
    Self::new(std::io::ErrorKind::InvalidInput, error)
  }
}

/// Failure to convert a JavaScript string (`js_sys::JsString`) into a `packvec`
/// byte or UTF-8 handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FromJsStringError {
  /// The JavaScript string contained an unpaired UTF-16 surrogate.
  InvalidUtf16(InvalidUtf16),
  /// The target handle could not accommodate the encoded UTF-8 byte length.
  Capacity(TryReserveError),
}

impl FromJsStringError {
  /// Returns `true` if conversion failed due to an unpaired UTF-16 surrogate.
  #[inline]
  pub const fn is_invalid_utf16(&self) -> bool {
    matches!(self, Self::InvalidUtf16(_))
  }

  /// Returns `true` if conversion failed due to handle capacity or allocation limits.
  #[inline]
  pub const fn is_capacity(&self) -> bool {
    matches!(self, Self::Capacity(_))
  }

  /// Returns the underlying [`InvalidUtf16`] error, if any.
  #[inline]
  pub const fn invalid_utf16(&self) -> Option<InvalidUtf16> {
    match self {
      Self::InvalidUtf16(error) => Some(*error),
      Self::Capacity(_) => None,
    }
  }

  /// Returns the underlying [`TryReserveError`], if any.
  #[inline]
  pub const fn capacity_error(&self) -> Option<TryReserveError> {
    match self {
      Self::Capacity(error) => Some(*error),
      Self::InvalidUtf16(_) => None,
    }
  }

  /// Unwraps the underlying [`InvalidUtf16`] error, or returns `Err(self)` if
  /// conversion failed due to capacity limits.
  #[inline]
  pub const fn try_unwrap_invalid_utf16(self) -> Result<InvalidUtf16, Self> {
    match self {
      Self::InvalidUtf16(error) => Ok(error),
      other => Err(other),
    }
  }

  /// Unwraps the underlying [`InvalidUtf16`] error.
  ///
  /// # Panics
  ///
  /// Panics if `self` is not [`Self::InvalidUtf16`].
  #[inline]
  #[track_caller]
  pub const fn unwrap_invalid_utf16(self) -> InvalidUtf16 {
    match self {
      Self::InvalidUtf16(error) => error,
      Self::Capacity(_) => {
        panic!("called `FromJsStringError::unwrap_invalid_utf16()` on a `Capacity` value")
      }
    }
  }

  /// Unwraps the underlying [`TryReserveError`], or returns `Err(self)` if
  /// conversion failed due to an unpaired UTF-16 surrogate.
  #[inline]
  pub const fn try_unwrap_capacity(self) -> Result<TryReserveError, Self> {
    match self {
      Self::Capacity(error) => Ok(error),
      other => Err(other),
    }
  }

  /// Unwraps the underlying [`TryReserveError`].
  ///
  /// # Panics
  ///
  /// Panics if `self` is not [`Self::Capacity`].
  #[inline]
  #[track_caller]
  pub const fn unwrap_capacity(self) -> TryReserveError {
    match self {
      Self::Capacity(error) => error,
      Self::InvalidUtf16(_) => {
        panic!("called `FromJsStringError::unwrap_capacity()` on an `InvalidUtf16` value")
      }
    }
  }
}

impl fmt::Display for FromJsStringError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::InvalidUtf16(error) => fmt::Display::fmt(error, f),
      Self::Capacity(error) => fmt::Display::fmt(error, f),
    }
  }
}

impl core::error::Error for FromJsStringError {
  fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
    match self {
      Self::InvalidUtf16(error) => Some(error),
      Self::Capacity(error) => Some(error),
    }
  }
}

impl From<InvalidUtf16> for FromJsStringError {
  #[inline]
  fn from(error: InvalidUtf16) -> Self {
    Self::InvalidUtf16(error)
  }
}

impl From<TryReserveError> for FromJsStringError {
  #[inline]
  fn from(error: TryReserveError) -> Self {
    Self::Capacity(error)
  }
}

impl From<TryPutError> for FromJsStringError {
  #[inline]
  fn from(error: TryPutError) -> Self {
    Self::Capacity(TryReserveError::Bounded(error))
  }
}

#[cfg(feature = "std")]
impl From<FromJsStringError> for std::io::Error {
  fn from(error: FromJsStringError) -> Self {
    Self::new(std::io::ErrorKind::InvalidInput, error)
  }
}

#[inline]
fn validate_utf16_units(
  len: usize,
  mut code_unit: impl FnMut(usize) -> u16,
) -> Result<usize, InvalidUtf16> {
  let mut index = 0;
  let mut utf8_len = 0_usize;

  while index < len {
    let unit = code_unit(index);
    match unit {
      0x0000..=0x007F => {
        utf8_len = utf8_len.saturating_add(1);
        index += 1;
      }
      0x0080..=0x07FF => {
        utf8_len = utf8_len.saturating_add(2);
        index += 1;
      }
      0xD800..=0xDBFF => {
        if index + 1 >= len {
          return Err(InvalidUtf16::new(index, unit));
        }
        let low = code_unit(index + 1);
        if !(0xDC00..=0xDFFF).contains(&low) {
          return Err(InvalidUtf16::new(index, unit));
        }
        utf8_len = utf8_len.saturating_add(4);
        index += 2;
      }
      0xDC00..=0xDFFF => {
        return Err(InvalidUtf16::new(index, unit));
      }
      0x0800..=0xD7FF | 0xE000..=0xFFFF => {
        utf8_len = utf8_len.saturating_add(3);
        index += 1;
      }
    }
  }

  Ok(utf8_len)
}

#[inline]
fn decode_validated_utf16_units(
  len: usize,
  mut code_unit: impl FnMut(usize) -> u16,
  mut on_char: impl FnMut(char),
) {
  let mut index = 0;
  while index < len {
    let unit = code_unit(index);
    if (0xD800..=0xDBFF).contains(&unit) {
      let low = code_unit(index + 1);
      let scalar = 0x1_0000 + (((u32::from(unit) - 0xD800) << 10) | (u32::from(low) - 0xDC00));
      let ch = char::from_u32(scalar).expect("validated UTF-16 surrogate pair is a valid scalar");
      on_char(ch);
      index += 2;
    } else {
      let ch =
        char::from_u32(u32::from(unit)).expect("validated UTF-16 BMP unit is a valid scalar");
      on_char(ch);
      index += 1;
    }
  }
}

#[inline]
fn decode_utf16_scalar_units(
  len: usize,
  mut code_unit: impl FnMut(usize) -> u16,
) -> Result<char, InvalidUtf16Scalar> {
  if len == 0 {
    return Err(InvalidUtf16Scalar::Empty);
  }
  validate_utf16_units(len, &mut code_unit)?;
  if len == 1 {
    let unit = code_unit(0);
    return Ok(
      char::from_u32(u32::from(unit)).expect("validated UTF-16 BMP unit is a valid scalar"),
    );
  }
  if len == 2 {
    let first = code_unit(0);
    if (0xD800..=0xDBFF).contains(&first) {
      let second = code_unit(1);
      let scalar = 0x1_0000 + (((u32::from(first) - 0xD800) << 10) | (u32::from(second) - 0xDC00));
      return Ok(
        char::from_u32(scalar).expect("validated UTF-16 surrogate pair is a valid scalar"),
      );
    }
  }
  Err(InvalidUtf16Scalar::MultipleScalars)
}

/// Validates a UTF-16 code-unit slice, rejecting any unpaired high or low
/// surrogate and returning the exact UTF-8 byte length (saturating at
/// `usize::MAX`).
///
/// # Errors
///
/// Returns [`InvalidUtf16`] carrying the zero-based code-unit index and raw
/// surrogate value of the first unpaired surrogate.
#[inline]
pub fn validate_utf16(units: &[u16]) -> Result<usize, InvalidUtf16> {
  validate_utf16_units(units.len(), |index| units[index])
}

/// Decodes a UTF-16 code-unit slice that encodes exactly one Unicode scalar
/// value (`char`), rejecting empty inputs, multi-scalar inputs, and unpaired
/// surrogates.
///
/// # Errors
///
/// Returns [`InvalidUtf16Scalar::Empty`] when `units` is empty,
/// [`InvalidUtf16Scalar::InvalidUtf16`] when `units` contains an unpaired
/// surrogate, and [`InvalidUtf16Scalar::MultipleScalars`] when `units` encodes
/// two or more scalar values.
#[inline]
pub fn decode_utf16_scalar(units: &[u16]) -> Result<char, InvalidUtf16Scalar> {
  decode_utf16_scalar_units(units.len(), |index| units[index])
}

/// Converts a well-formed JavaScript UTF-16 string into an owned Rust `String`
/// without `U+FFFD` replacement.
///
/// JavaScript strings permit isolated UTF-16 surrogate code units, which
/// `JsValue::as_string` and `String::from(&JsString)` silently replace with
/// `U+FFFD`. This function scans the code units first and rejects any unpaired
/// surrogate.
///
/// # Errors
///
/// Returns [`InvalidUtf16`] if `value` contains an unpaired high or low
/// surrogate.
pub fn js_string_to_string(value: &JsString) -> Result<alloc::string::String, InvalidUtf16> {
  let len = value.length() as usize;
  let code_unit = |index: usize| value.char_code_at(index as u32) as u16;
  let utf8_len = validate_utf16_units(len, code_unit)?;
  if utf8_len == 0 {
    return Ok(alloc::string::String::new());
  }
  if let Some(s) = value.as_string() {
    debug_assert_eq!(s.len(), utf8_len);
    return Ok(s);
  }
  let mut out = alloc::string::String::with_capacity(utf8_len);
  decode_validated_utf16_units(len, code_unit, |ch| out.push(ch));
  debug_assert_eq!(out.len(), utf8_len);
  Ok(out)
}

/// Converts a JavaScript UTF-16 string containing exactly one Unicode scalar
/// value into a Rust `char` without `U+FFFD` replacement.
///
/// # Errors
///
/// Returns [`InvalidUtf16Scalar`] if `value` is empty, contains an unpaired
/// surrogate, or encodes more than one scalar value.
pub fn js_string_to_char(value: &JsString) -> Result<char, InvalidUtf16Scalar> {
  let len = value.length() as usize;
  decode_utf16_scalar_units(len, |index| value.char_code_at(index as u32) as u16)
}

fn utf8_vec_from_utf16_units<S: WritableSize<u8>>(
  len: usize,
  mut code_unit: impl FnMut(usize) -> u16,
  fast_string: impl FnOnce() -> Option<alloc::string::String>,
) -> Result<Utf8Vec<S>, FromJsStringError> {
  let utf8_len = validate_utf16_units(len, &mut code_unit)?;
  if utf8_len <= Utf8Vec::<S>::INLINE_CAPACITY {
    let mut inline = Utf8VecMut::<S>::new();
    decode_validated_utf16_units(len, code_unit, |ch| inline.push(ch));
    debug_assert_eq!(inline.len(), utf8_len);
    return Ok(inline.freeze());
  }
  if utf8_len > isize::MAX as usize {
    return Err(TryReserveError::CapacityOverflow.into());
  }
  let available = Utf8Vec::<S>::copy_limit();
  if utf8_len > available {
    return Err(
      TryPutError {
        requested: utf8_len,
        available,
      }
      .into(),
    );
  }
  #[cfg(packvec_atomic)]
  {
    let text = match fast_string() {
      Some(s) => s,
      None => {
        let mut s = alloc::string::String::new();
        s.try_reserve_exact(utf8_len)
          .map_err(|_| TryReserveError::AllocError)?;
        decode_validated_utf16_units(len, code_unit, |ch| s.push(ch));
        s
      }
    };
    debug_assert_eq!(text.len(), utf8_len);
    Utf8Vec::<S>::try_from_string(text).map_err(|left| {
      TryPutError {
        requested: left.len(),
        available,
      }
      .into()
    })
  }
  #[cfg(not(packvec_atomic))]
  {
    let _ = (code_unit, fast_string);
    unreachable!("without shared storage, copy_limit equals INLINE_CAPACITY")
  }
}

fn utf8_vec_mut_from_utf16_units<S: WritableSize<u8>>(
  len: usize,
  mut code_unit: impl FnMut(usize) -> u16,
  fast_string: impl FnOnce() -> Option<alloc::string::String>,
) -> Result<Utf8VecMut<S>, FromJsStringError> {
  let utf8_len = validate_utf16_units(len, &mut code_unit)?;
  if utf8_len <= Utf8VecMut::<S>::INLINE_CAPACITY {
    let mut inline = Utf8VecMut::<S>::new();
    decode_validated_utf16_units(len, code_unit, |ch| inline.push(ch));
    debug_assert_eq!(inline.len(), utf8_len);
    return Ok(inline);
  }
  if !VecMut::<u8, S>::GROWS {
    return Err(
      TryPutError {
        requested: utf8_len,
        available: Utf8VecMut::<S>::INLINE_CAPACITY,
      }
      .into(),
    );
  }
  if utf8_len > isize::MAX as usize {
    return Err(TryReserveError::CapacityOverflow.into());
  }
  #[cfg(any(feature = "std", feature = "alloc"))]
  {
    let text = match fast_string() {
      Some(s) => s,
      None => {
        let mut s = alloc::string::String::new();
        s.try_reserve_exact(utf8_len)
          .map_err(|_| TryReserveError::AllocError)?;
        decode_validated_utf16_units(len, code_unit, |ch| s.push(ch));
        s
      }
    };
    debug_assert_eq!(text.len(), utf8_len);
    Utf8VecMut::<S>::try_from_string(text).map_err(|left| {
      TryPutError {
        requested: left.len(),
        available: Utf8VecMut::<S>::INLINE_CAPACITY,
      }
      .into()
    })
  }
  #[cfg(not(any(feature = "std", feature = "alloc")))]
  {
    let _ = (code_unit, fast_string);
    unreachable!("VecMut::GROWS is false without std or alloc")
  }
}

// ---------------------------------------------------------------------------
// Inherent `Uint8Array` and `JsString` methods across all handle budgets
// ---------------------------------------------------------------------------

impl<S: InlineSize> Vec<u8, S> {
  /// Copies the visible bytes of this handle into a new JavaScript `Uint8Array`.
  #[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
  #[inline]
  pub fn to_uint8_array(&self) -> Uint8Array {
    Uint8Array::from(self.as_slice())
  }

  /// Copies a JavaScript `Uint8Array` into a new byte handle, storing short
  /// inputs inline without allocating on the Rust heap.
  ///
  /// # Errors
  ///
  /// Returns [`TryPutError`] if the array length exceeds the maximum length
  /// this handle budget can hold on the active feature set.
  #[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
  pub fn try_from_uint8_array(array: &Uint8Array) -> Result<Self, TryPutError>
  where
    S: WritableSize<u8>,
  {
    let len = array.length() as usize;
    if len <= Self::INLINE_CAPACITY {
      let mut inline =
        VecMut::<u8, S>::try_zeroed(len).expect("length within INLINE_CAPACITY always succeeds");
      if len != 0 {
        array.copy_to(inline.as_mut_slice());
      }
      return Ok(inline.freeze());
    }
    let available = Self::copy_limit();
    if len > available {
      return Err(TryPutError {
        requested: len,
        available,
      });
    }
    #[cfg(packvec_atomic)]
    {
      let mut buf = alloc::vec::Vec::new();
      if buf.try_reserve_exact(len).is_err() {
        return Err(TryPutError {
          requested: len,
          available,
        });
      }
      buf.resize(len, 0);
      array.copy_to(&mut buf);
      Self::try_from_vec(buf).map_err(|left| TryPutError {
        requested: left.len(),
        available,
      })
    }
    #[cfg(not(packvec_atomic))]
    {
      unreachable!("without shared storage, copy_limit equals INLINE_CAPACITY")
    }
  }

  /// Validates a JavaScript UTF-16 string and copies its UTF-8 bytes into a new
  /// byte handle, rejecting unpaired surrogates without `U+FFFD` replacement.
  ///
  /// # Errors
  ///
  /// Returns [`FromJsStringError::InvalidUtf16`] if `value` contains an
  /// unpaired surrogate, or [`FromJsStringError::Capacity`] if the encoded
  /// UTF-8 byte length exceeds this handle's capacity.
  #[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
  #[inline]
  pub fn try_from_js_string(value: &JsString) -> Result<Self, FromJsStringError>
  where
    S: WritableSize<u8>,
  {
    Utf8Vec::<S>::try_from_js_string(value).map(Utf8Vec::into_bytes)
  }
}

impl<S: InlineSize> VecMut<u8, S> {
  /// Copies the visible bytes of this buffer into a new JavaScript `Uint8Array`.
  #[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
  #[inline]
  pub fn to_uint8_array(&self) -> Uint8Array {
    Uint8Array::from(self.as_slice())
  }

  /// Copies a JavaScript `Uint8Array` into a new mutable byte buffer, storing
  /// short inputs inline without allocating on the Rust heap.
  ///
  /// # Errors
  ///
  /// Returns [`TryReserveError`] if the array length exceeds this buffer's
  /// capacity limit or allocation fails.
  #[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
  pub fn try_from_uint8_array(array: &Uint8Array) -> Result<Self, TryReserveError>
  where
    S: WritableSize<u8>,
  {
    let len = array.length() as usize;
    let mut buf = Self::try_zeroed(len)?;
    if len != 0 {
      array.copy_to(buf.as_mut_slice());
    }
    Ok(buf)
  }

  /// Validates a JavaScript UTF-16 string and copies its UTF-8 bytes into a new
  /// mutable byte buffer, rejecting unpaired surrogates without `U+FFFD`
  /// replacement.
  ///
  /// # Errors
  ///
  /// Returns [`FromJsStringError::InvalidUtf16`] if `value` contains an
  /// unpaired surrogate, or [`FromJsStringError::Capacity`] if the encoded
  /// UTF-8 byte length exceeds this buffer's capacity.
  #[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
  #[inline]
  pub fn try_from_js_string(value: &JsString) -> Result<Self, FromJsStringError>
  where
    S: WritableSize<u8>,
  {
    Utf8VecMut::<S>::try_from_js_string(value).map(Utf8VecMut::into_bytes)
  }
}

impl<S: InlineSize> Utf8Vec<S> {
  /// Copies the UTF-8 bytes of this string handle into a new JavaScript
  /// `Uint8Array`.
  #[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
  #[inline]
  pub fn to_uint8_array(&self) -> Uint8Array {
    Uint8Array::from(self.as_bytes())
  }

  /// Copies this UTF-8 string handle into a new JavaScript `JsString`.
  #[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
  #[inline]
  pub fn to_js_string(&self) -> JsString {
    JsString::from(self.as_str())
  }

  /// Copies and validates a JavaScript `Uint8Array` as UTF-8 into a new string
  /// handle.
  ///
  /// # Errors
  ///
  /// Returns [`FromBytesError::Capacity`] if the byte length exceeds this
  /// handle's capacity, or [`FromBytesError::InvalidUtf8`] if the bytes are not
  /// valid UTF-8.
  #[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
  pub fn try_from_uint8_array(array: &Uint8Array) -> Result<Self, FromBytesError>
  where
    S: WritableSize<u8>,
  {
    let bytes = Vec::<u8, S>::try_from_uint8_array(array)?;
    Self::from_utf8(bytes).map_err(|err| FromBytesError::InvalidUtf8(err.utf8_error()))
  }

  /// Validates a JavaScript UTF-16 string and converts it into a new UTF-8
  /// handle, rejecting unpaired surrogates without `U+FFFD` replacement.
  ///
  /// Short strings that fit within [`Self::INLINE_CAPACITY`] are decoded
  /// directly into inline storage with zero Rust heap allocations.
  ///
  /// # Errors
  ///
  /// Returns [`FromJsStringError::InvalidUtf16`] if `value` contains an
  /// unpaired surrogate, or [`FromJsStringError::Capacity`] if the encoded
  /// UTF-8 byte length exceeds this handle's capacity.
  #[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
  pub fn try_from_js_string(value: &JsString) -> Result<Self, FromJsStringError>
  where
    S: WritableSize<u8>,
  {
    let len = value.length() as usize;
    utf8_vec_from_utf16_units(
      len,
      |index| value.char_code_at(index as u32) as u16,
      || value.as_string(),
    )
  }
}

impl<S: InlineSize> Utf8VecMut<S> {
  /// Copies the UTF-8 bytes of this mutable string buffer into a new JavaScript
  /// `Uint8Array`.
  #[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
  #[inline]
  pub fn to_uint8_array(&self) -> Uint8Array {
    Uint8Array::from(self.as_bytes())
  }

  /// Copies this mutable UTF-8 string buffer into a new JavaScript `JsString`.
  #[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
  #[inline]
  pub fn to_js_string(&self) -> JsString {
    JsString::from(self.as_str())
  }

  /// Copies and validates a JavaScript `Uint8Array` as UTF-8 into a new mutable
  /// string buffer.
  ///
  /// # Errors
  ///
  /// Returns [`FromBytesError::Capacity`] if the byte length exceeds this
  /// buffer's capacity or fails allocation, or [`FromBytesError::InvalidUtf8`]
  /// if the bytes are not valid UTF-8.
  #[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
  pub fn try_from_uint8_array(array: &Uint8Array) -> Result<Self, FromBytesError>
  where
    S: WritableSize<u8>,
  {
    let bytes = VecMut::<u8, S>::try_from_uint8_array(array)?;
    Self::from_utf8(bytes).map_err(|err| FromBytesError::InvalidUtf8(err.utf8_error()))
  }

  /// Validates a JavaScript UTF-16 string and converts it into a new mutable
  /// UTF-8 buffer, rejecting unpaired surrogates without `U+FFFD` replacement.
  ///
  /// Short strings that fit within [`Self::INLINE_CAPACITY`] are decoded
  /// directly into inline storage with zero Rust heap allocations.
  ///
  /// # Errors
  ///
  /// Returns [`FromJsStringError::InvalidUtf16`] if `value` contains an
  /// unpaired surrogate, or [`FromJsStringError::Capacity`] if the encoded
  /// UTF-8 byte length exceeds this buffer's capacity.
  #[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
  pub fn try_from_js_string(value: &JsString) -> Result<Self, FromJsStringError>
  where
    S: WritableSize<u8>,
  {
    let len = value.length() as usize;
    utf8_vec_mut_from_utf16_units(
      len,
      |index| value.char_code_at(index as u32) as u16,
      || value.as_string(),
    )
  }
}

// ---------------------------------------------------------------------------
// Outgoing `From` conversions to `Uint8Array`, `JsString`, and `JsValue`
// ---------------------------------------------------------------------------

/// Copies the visible bytes into a new `Uint8Array`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize> From<&Vec<u8, S>> for Uint8Array {
  #[inline]
  fn from(bytes: &Vec<u8, S>) -> Self {
    Uint8Array::from(bytes.as_slice())
  }
}

/// Copies the visible bytes into a new `Uint8Array`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize> From<Vec<u8, S>> for Uint8Array {
  #[inline]
  fn from(bytes: Vec<u8, S>) -> Self {
    Uint8Array::from(bytes.as_slice())
  }
}

/// Copies the visible bytes into a new `Uint8Array` as a `JsValue`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize> From<Vec<u8, S>> for JsValue {
  #[inline]
  fn from(bytes: Vec<u8, S>) -> Self {
    Uint8Array::from(bytes.as_slice()).into()
  }
}

/// Copies the visible bytes into a new `Uint8Array`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize> From<&VecMut<u8, S>> for Uint8Array {
  #[inline]
  fn from(bytes: &VecMut<u8, S>) -> Self {
    Uint8Array::from(bytes.as_slice())
  }
}

/// Copies the visible bytes into a new `Uint8Array`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize> From<VecMut<u8, S>> for Uint8Array {
  #[inline]
  fn from(bytes: VecMut<u8, S>) -> Self {
    Uint8Array::from(bytes.as_slice())
  }
}

/// Copies the visible bytes into a new `Uint8Array` as a `JsValue`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize> From<VecMut<u8, S>> for JsValue {
  #[inline]
  fn from(bytes: VecMut<u8, S>) -> Self {
    Uint8Array::from(bytes.as_slice()).into()
  }
}

/// Copies the UTF-8 bytes into a new `Uint8Array`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize> From<&Utf8Vec<S>> for Uint8Array {
  #[inline]
  fn from(text: &Utf8Vec<S>) -> Self {
    Uint8Array::from(text.as_bytes())
  }
}

/// Copies the UTF-8 bytes into a new `Uint8Array`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize> From<Utf8Vec<S>> for Uint8Array {
  #[inline]
  fn from(text: Utf8Vec<S>) -> Self {
    Uint8Array::from(text.as_bytes())
  }
}

/// Copies the string slice into a new `JsString`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize> From<&Utf8Vec<S>> for JsString {
  #[inline]
  fn from(text: &Utf8Vec<S>) -> Self {
    JsString::from(text.as_str())
  }
}

/// Copies the string slice into a new `JsString`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize> From<Utf8Vec<S>> for JsString {
  #[inline]
  fn from(text: Utf8Vec<S>) -> Self {
    JsString::from(text.as_str())
  }
}

/// Copies the string slice into a new JavaScript string `JsValue`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize> From<Utf8Vec<S>> for JsValue {
  #[inline]
  fn from(text: Utf8Vec<S>) -> Self {
    JsValue::from_str(text.as_str())
  }
}

/// Copies the UTF-8 bytes into a new `Uint8Array`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize> From<&Utf8VecMut<S>> for Uint8Array {
  #[inline]
  fn from(text: &Utf8VecMut<S>) -> Self {
    Uint8Array::from(text.as_bytes())
  }
}

/// Copies the UTF-8 bytes into a new `Uint8Array`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize> From<Utf8VecMut<S>> for Uint8Array {
  #[inline]
  fn from(text: Utf8VecMut<S>) -> Self {
    Uint8Array::from(text.as_bytes())
  }
}

/// Copies the string slice into a new `JsString`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize> From<&Utf8VecMut<S>> for JsString {
  #[inline]
  fn from(text: &Utf8VecMut<S>) -> Self {
    JsString::from(text.as_str())
  }
}

/// Copies the string slice into a new `JsString`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize> From<Utf8VecMut<S>> for JsString {
  #[inline]
  fn from(text: Utf8VecMut<S>) -> Self {
    JsString::from(text.as_str())
  }
}

/// Copies the string slice into a new JavaScript string `JsValue`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize> From<Utf8VecMut<S>> for JsValue {
  #[inline]
  fn from(text: Utf8VecMut<S>) -> Self {
    JsValue::from_str(text.as_str())
  }
}

/// Copies the bytes of a [`ThinVec<u8>`](ThinVec) into a new `Uint8Array`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl From<&ThinVec<u8>> for Uint8Array {
  #[inline]
  fn from(bytes: &ThinVec<u8>) -> Self {
    Uint8Array::from(bytes.as_slice())
  }
}

/// Copies the bytes of a [`ThinVec<u8>`](ThinVec) into a new `Uint8Array`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl From<ThinVec<u8>> for Uint8Array {
  #[inline]
  fn from(bytes: ThinVec<u8>) -> Self {
    Uint8Array::from(bytes.as_slice())
  }
}

/// Copies the bytes of a [`ThinVec<u8>`](ThinVec) into a new `Uint8Array` as a
/// `JsValue`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl From<ThinVec<u8>> for JsValue {
  #[inline]
  fn from(bytes: ThinVec<u8>) -> Self {
    Uint8Array::from(bytes.as_slice()).into()
  }
}

/// Copies the visible bytes of a [`LocalVec<u8, S>`](LocalVec) into a new
/// `Uint8Array`.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(
  docsrs,
  doc(cfg(all(feature = "wasm", any(feature = "std", feature = "alloc"))))
)]
impl<S: InlineSize> From<&LocalVec<u8, S>> for Uint8Array {
  #[inline]
  fn from(bytes: &LocalVec<u8, S>) -> Self {
    Uint8Array::from(bytes.as_slice())
  }
}

/// Copies the visible bytes of a [`LocalVec<u8, S>`](LocalVec) into a new
/// `Uint8Array`.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(
  docsrs,
  doc(cfg(all(feature = "wasm", any(feature = "std", feature = "alloc"))))
)]
impl<S: InlineSize> From<LocalVec<u8, S>> for Uint8Array {
  #[inline]
  fn from(bytes: LocalVec<u8, S>) -> Self {
    Uint8Array::from(bytes.as_slice())
  }
}

/// Copies the visible bytes of a [`LocalVec<u8, S>`](LocalVec) into a new
/// `Uint8Array` as a `JsValue`.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(
  docsrs,
  doc(cfg(all(feature = "wasm", any(feature = "std", feature = "alloc"))))
)]
impl<S: InlineSize> From<LocalVec<u8, S>> for JsValue {
  #[inline]
  fn from(bytes: LocalVec<u8, S>) -> Self {
    Uint8Array::from(bytes.as_slice()).into()
  }
}

/// Copies the bytes of a [`LocalThinVec<u8>`](LocalThinVec) into a new
/// `Uint8Array`.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(
  docsrs,
  doc(cfg(all(feature = "wasm", any(feature = "std", feature = "alloc"))))
)]
impl From<&LocalThinVec<u8>> for Uint8Array {
  #[inline]
  fn from(bytes: &LocalThinVec<u8>) -> Self {
    Uint8Array::from(bytes.as_slice())
  }
}

/// Copies the bytes of a [`LocalThinVec<u8>`](LocalThinVec) into a new
/// `Uint8Array`.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(
  docsrs,
  doc(cfg(all(feature = "wasm", any(feature = "std", feature = "alloc"))))
)]
impl From<LocalThinVec<u8>> for Uint8Array {
  #[inline]
  fn from(bytes: LocalThinVec<u8>) -> Self {
    Uint8Array::from(bytes.as_slice())
  }
}

/// Copies the bytes of a [`LocalThinVec<u8>`](LocalThinVec) into a new
/// `Uint8Array` as a `JsValue`.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(
  docsrs,
  doc(cfg(all(feature = "wasm", any(feature = "std", feature = "alloc"))))
)]
impl From<LocalThinVec<u8>> for JsValue {
  #[inline]
  fn from(bytes: LocalThinVec<u8>) -> Self {
    Uint8Array::from(bytes.as_slice()).into()
  }
}

// ---------------------------------------------------------------------------
// Incoming `From` and `TryFrom` conversions from `Uint8Array` and `JsString`
// ---------------------------------------------------------------------------

/// Copies a `Uint8Array` into a new byte handle, storing short inputs inline
/// and larger inputs in shared heap storage.
///
/// # Panics
///
/// Panics if the array length exceeds `isize::MAX` or allocation fails.
/// [`Vec::try_from_uint8_array`] returns [`TryPutError`] instead.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "wasm", packvec_atomic))))]
impl<S: WritableSize<u8> + class::External> From<&Uint8Array> for Vec<u8, S> {
  #[track_caller]
  fn from(array: &Uint8Array) -> Self {
    Self::try_from_uint8_array(array)
      .unwrap_or_else(|_| panic!("Uint8Array length exceeds handle capacity"))
  }
}

/// Copies a `Uint8Array` into a new byte handle.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "wasm", packvec_atomic))))]
impl<S: WritableSize<u8> + class::External> From<Uint8Array> for Vec<u8, S> {
  #[inline]
  #[track_caller]
  fn from(array: Uint8Array) -> Self {
    Self::from(&array)
  }
}

/// Copies a `Uint8Array` into inline storage when shared ownership is
/// unavailable, or returns [`TryPutError`] if it exceeds
/// [`Vec::INLINE_CAPACITY`].
#[cfg(not(packvec_atomic))]
impl<S: WritableSize<u8>> TryFrom<&Uint8Array> for Vec<u8, S> {
  type Error = TryPutError;

  #[inline]
  fn try_from(array: &Uint8Array) -> Result<Self, Self::Error> {
    Self::try_from_uint8_array(array)
  }
}

/// Copies a `Uint8Array` into inline storage when shared ownership is
/// unavailable, or returns [`TryPutError`].
#[cfg(not(packvec_atomic))]
impl<S: WritableSize<u8>> TryFrom<Uint8Array> for Vec<u8, S> {
  type Error = TryPutError;

  #[inline]
  fn try_from(array: Uint8Array) -> Result<Self, Self::Error> {
    Self::try_from_uint8_array(&array)
  }
}

/// Copies a `Uint8Array` into a new growable mutable byte buffer, storing short
/// inputs inline and larger inputs on the heap.
///
/// # Panics
///
/// Panics if the array length exceeds `isize::MAX` or allocation fails.
/// [`VecMut::try_from_uint8_array`] returns [`TryReserveError`] instead.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(
  docsrs,
  doc(cfg(all(feature = "wasm", any(feature = "std", feature = "alloc"))))
)]
impl<S: WritableSize<u8> + class::Growable> From<&Uint8Array> for VecMut<u8, S> {
  #[track_caller]
  fn from(array: &Uint8Array) -> Self {
    Self::try_from_uint8_array(array)
      .unwrap_or_else(|_| panic!("Uint8Array length exceeds buffer capacity"))
  }
}

/// Copies a `Uint8Array` into a new growable mutable byte buffer.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(
  docsrs,
  doc(cfg(all(feature = "wasm", any(feature = "std", feature = "alloc"))))
)]
impl<S: WritableSize<u8> + class::Growable> From<Uint8Array> for VecMut<u8, S> {
  #[inline]
  #[track_caller]
  fn from(array: Uint8Array) -> Self {
    Self::from(&array)
  }
}

/// Copies a `Uint8Array` into inline storage without `alloc` or `std`, or
/// returns [`TryPutError`] if it exceeds [`VecMut::INLINE_CAPACITY`].
#[cfg(not(any(feature = "std", feature = "alloc")))]
impl<S: WritableSize<u8>> TryFrom<&Uint8Array> for VecMut<u8, S> {
  type Error = TryPutError;

  fn try_from(array: &Uint8Array) -> Result<Self, Self::Error> {
    Self::try_from_uint8_array(array).map_err(|_| TryPutError {
      requested: array.length() as usize,
      available: Self::INLINE_CAPACITY,
    })
  }
}

/// Copies a `Uint8Array` into inline storage without `alloc` or `std`, or
/// returns [`TryPutError`].
#[cfg(not(any(feature = "std", feature = "alloc")))]
impl<S: WritableSize<u8>> TryFrom<Uint8Array> for VecMut<u8, S> {
  type Error = TryPutError;

  #[inline]
  fn try_from(array: Uint8Array) -> Result<Self, Self::Error> {
    Self::try_from(&array)
  }
}

/// Copies a `Uint8Array` into a thread-local `Rc<[u8]>`-backed
/// [`LocalVec<u8, S>`](LocalVec), returning [`TryPutError`] if the byte length
/// exceeds the maximum `Rc` allocation size.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(
  docsrs,
  doc(cfg(all(feature = "wasm", any(feature = "std", feature = "alloc"))))
)]
impl<S: InlineSize + class::External> TryFrom<&Uint8Array> for LocalVec<u8, S> {
  type Error = TryPutError;

  fn try_from(array: &Uint8Array) -> Result<Self, Self::Error> {
    let len = array.length() as usize;
    if len > MAX_RC_BYTES {
      return Err(TryPutError {
        requested: len,
        available: MAX_RC_BYTES,
      });
    }
    if len == 0 {
      return Self::try_from_rc(Rc::from(&[][..])).map_err(|_| TryPutError {
        requested: 0,
        available: MAX_RC_BYTES,
      });
    }
    let mut buf = alloc::vec::Vec::new();
    if buf.try_reserve_exact(len).is_err() {
      return Err(TryPutError {
        requested: len,
        available: MAX_RC_BYTES,
      });
    }
    buf.resize(len, 0);
    array.copy_to(&mut buf);
    Self::try_from_rc(Rc::from(buf)).map_err(|bytes| TryPutError {
      requested: bytes.len(),
      available: MAX_RC_BYTES,
    })
  }
}

/// Copies a `Uint8Array` into a thread-local [`LocalVec<u8, S>`](LocalVec).
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(
  docsrs,
  doc(cfg(all(feature = "wasm", any(feature = "std", feature = "alloc"))))
)]
impl<S: InlineSize + class::External> TryFrom<Uint8Array> for LocalVec<u8, S> {
  type Error = TryPutError;

  #[inline]
  fn try_from(array: Uint8Array) -> Result<Self, Self::Error> {
    Self::try_from(&array)
  }
}

/// Copies and validates a `Uint8Array` as UTF-8 into a [`Utf8Vec<S>`](Utf8Vec).
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: WritableSize<u8>> TryFrom<&Uint8Array> for Utf8Vec<S> {
  type Error = FromBytesError;

  #[inline]
  fn try_from(array: &Uint8Array) -> Result<Self, Self::Error> {
    Self::try_from_uint8_array(array)
  }
}

/// Copies and validates a `Uint8Array` as UTF-8 into a [`Utf8Vec<S>`](Utf8Vec).
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: WritableSize<u8>> TryFrom<Uint8Array> for Utf8Vec<S> {
  type Error = FromBytesError;

  #[inline]
  fn try_from(array: Uint8Array) -> Result<Self, Self::Error> {
    Self::try_from_uint8_array(&array)
  }
}

/// Copies and validates a `Uint8Array` as UTF-8 into a
/// [`Utf8VecMut<S>`](Utf8VecMut).
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: WritableSize<u8>> TryFrom<&Uint8Array> for Utf8VecMut<S> {
  type Error = FromBytesError;

  #[inline]
  fn try_from(array: &Uint8Array) -> Result<Self, Self::Error> {
    Self::try_from_uint8_array(array)
  }
}

/// Copies and validates a `Uint8Array` as UTF-8 into a
/// [`Utf8VecMut<S>`](Utf8VecMut).
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: WritableSize<u8>> TryFrom<Uint8Array> for Utf8VecMut<S> {
  type Error = FromBytesError;

  #[inline]
  fn try_from(array: Uint8Array) -> Result<Self, Self::Error> {
    Self::try_from_uint8_array(&array)
  }
}

/// Validates a `JsString` and copies its UTF-8 bytes into a [`Vec<u8, S>`](Vec),
/// rejecting isolated UTF-16 surrogates.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: WritableSize<u8>> TryFrom<&JsString> for Vec<u8, S> {
  type Error = FromJsStringError;

  #[inline]
  fn try_from(value: &JsString) -> Result<Self, Self::Error> {
    Self::try_from_js_string(value)
  }
}

/// Validates a `JsString` and copies its UTF-8 bytes into a [`Vec<u8, S>`](Vec).
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: WritableSize<u8>> TryFrom<JsString> for Vec<u8, S> {
  type Error = FromJsStringError;

  #[inline]
  fn try_from(value: JsString) -> Result<Self, Self::Error> {
    Self::try_from_js_string(&value)
  }
}

/// Validates a `JsString` and copies its UTF-8 bytes into a
/// [`VecMut<u8, S>`](VecMut), rejecting isolated UTF-16 surrogates.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: WritableSize<u8>> TryFrom<&JsString> for VecMut<u8, S> {
  type Error = FromJsStringError;

  #[inline]
  fn try_from(value: &JsString) -> Result<Self, Self::Error> {
    Self::try_from_js_string(value)
  }
}

/// Validates a `JsString` and copies its UTF-8 bytes into a
/// [`VecMut<u8, S>`](VecMut).
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: WritableSize<u8>> TryFrom<JsString> for VecMut<u8, S> {
  type Error = FromJsStringError;

  #[inline]
  fn try_from(value: JsString) -> Result<Self, Self::Error> {
    Self::try_from_js_string(&value)
  }
}

/// Validates a `JsString` and converts it into a [`Utf8Vec<S>`](Utf8Vec),
/// rejecting isolated UTF-16 surrogates without `U+FFFD` replacement.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: WritableSize<u8>> TryFrom<&JsString> for Utf8Vec<S> {
  type Error = FromJsStringError;

  #[inline]
  fn try_from(value: &JsString) -> Result<Self, Self::Error> {
    Self::try_from_js_string(value)
  }
}

/// Validates a `JsString` and converts it into a [`Utf8Vec<S>`](Utf8Vec).
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: WritableSize<u8>> TryFrom<JsString> for Utf8Vec<S> {
  type Error = FromJsStringError;

  #[inline]
  fn try_from(value: JsString) -> Result<Self, Self::Error> {
    Self::try_from_js_string(&value)
  }
}

/// Validates a `JsString` and converts it into a [`Utf8VecMut<S>`](Utf8VecMut),
/// rejecting isolated UTF-16 surrogates without `U+FFFD` replacement.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: WritableSize<u8>> TryFrom<&JsString> for Utf8VecMut<S> {
  type Error = FromJsStringError;

  #[inline]
  fn try_from(value: &JsString) -> Result<Self, Self::Error> {
    Self::try_from_js_string(value)
  }
}

/// Validates a `JsString` and converts it into a [`Utf8VecMut<S>`](Utf8VecMut).
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: WritableSize<u8>> TryFrom<JsString> for Utf8VecMut<S> {
  type Error = FromJsStringError;

  #[inline]
  fn try_from(value: JsString) -> Result<Self, Self::Error> {
    Self::try_from_js_string(&value)
  }
}

const fn assert_unwind_safe<T: UnwindSafe + RefUnwindSafe>() {}
const _: () = {
  assert_unwind_safe::<WasmBytes>();
  assert_unwind_safe::<WasmBytesMut>();
  assert_unwind_safe::<WasmUtf8Bytes>();
  assert_unwind_safe::<WasmUtf8BytesMut>();
  assert_unwind_safe::<ByteIterator>();
  assert_unwind_safe::<CharIterator>();
};
