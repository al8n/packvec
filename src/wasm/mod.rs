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
//!
//! # Targets
//!
//! The module builds on wasm32 and on host targets, and refuses to build on wasm64: it reads a
//! typed array's offset and length as a `u32`, as `js-sys` returns them, and that cannot address
//! a 64-bit memory past 4 GiB.

// A view of this module's memory past 4 GiB would be read at its offset modulo 2^32.
#[cfg(target_arch = "wasm64")]
compile_error!(
  "the `wasm` feature of packvec supports wasm32 only: it reads typed-array offsets and lengths \
   as `u32`, which cannot address a 64-bit memory past 4 GiB"
);

// `wasm-bindgen` and `js-sys` link `alloc` in every build regardless of whether
// `packvec`'s `alloc` or `std` feature is enabled.
extern crate alloc;

mod bytes;
mod iter;
mod utf8;

#[cfg(test)]
mod tests;

use core::{alloc::Allocator, fmt};

#[cfg(any(feature = "std", feature = "alloc"))]
use alloc::rc::Rc;
use js_sys::{JsString, Uint8Array};
use wasm_bindgen::{JsCast, JsError, JsValue};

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
  /// The JavaScript value was not a string.
  InvalidJsString,
  /// The JavaScript string contained an unpaired UTF-16 surrogate.
  InvalidUtf16(InvalidUtf16),
  /// The target handle could not accommodate the encoded UTF-8 byte length.
  Capacity(TryReserveError),
}

impl FromJsStringError {
  /// Returns `true` if the input JavaScript value was not a string.
  #[inline]
  pub const fn is_invalid_js_string(&self) -> bool {
    matches!(self, Self::InvalidJsString)
  }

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
      Self::InvalidJsString | Self::Capacity(_) => None,
    }
  }

  /// Returns the underlying [`TryReserveError`], if any.
  #[inline]
  pub const fn capacity_error(&self) -> Option<TryReserveError> {
    match self {
      Self::Capacity(error) => Some(*error),
      Self::InvalidJsString | Self::InvalidUtf16(_) => None,
    }
  }

  /// Unwraps the underlying [`InvalidUtf16`] error, or returns `Err(self)` if
  /// conversion failed for another reason.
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
      Self::InvalidJsString | Self::Capacity(_) => {
        panic!("called `FromJsStringError::unwrap_invalid_utf16()` on a non-`InvalidUtf16` value")
      }
    }
  }

  /// Unwraps the underlying [`TryReserveError`], or returns `Err(self)` if
  /// conversion failed for another reason.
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
      Self::InvalidJsString | Self::InvalidUtf16(_) => {
        panic!("called `FromJsStringError::unwrap_capacity()` on a non-`Capacity` value")
      }
    }
  }
}

impl fmt::Display for FromJsStringError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::InvalidJsString => f.write_str("expected a JavaScript string"),
      Self::InvalidUtf16(error) => fmt::Display::fmt(error, f),
      Self::Capacity(error) => fmt::Display::fmt(error, f),
    }
  }
}

impl core::error::Error for FromJsStringError {
  fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
    match self {
      Self::InvalidJsString => None,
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

/// Failure to convert a JavaScript `Uint8Array` (`js_sys::Uint8Array`) into a
/// `packvec` byte handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FromUint8ArrayError {
  /// The JavaScript value was not a `Uint8Array`.
  InvalidUint8Array,
  /// The target handle could not accommodate the byte length.
  Capacity(TryReserveError),
}

impl FromUint8ArrayError {
  /// Returns `true` if the input JavaScript value was not a `Uint8Array`.
  #[inline]
  pub const fn is_invalid_uint8_array(&self) -> bool {
    matches!(self, Self::InvalidUint8Array)
  }

  /// Returns `true` if conversion failed due to handle capacity or allocation limits.
  #[inline]
  pub const fn is_capacity(&self) -> bool {
    matches!(self, Self::Capacity(_))
  }

  /// Returns the underlying [`TryReserveError`], if any.
  #[inline]
  pub const fn capacity_error(&self) -> Option<TryReserveError> {
    match self {
      Self::Capacity(error) => Some(*error),
      Self::InvalidUint8Array => None,
    }
  }

  /// Unwraps the underlying [`TryReserveError`], or returns `Err(self)` if the
  /// input was not a `Uint8Array`.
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
      Self::InvalidUint8Array => {
        panic!("called `FromUint8ArrayError::unwrap_capacity()` on an `InvalidUint8Array` value")
      }
    }
  }
}

impl fmt::Display for FromUint8ArrayError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::InvalidUint8Array => f.write_str("expected a Uint8Array"),
      Self::Capacity(error) => fmt::Display::fmt(error, f),
    }
  }
}

impl core::error::Error for FromUint8ArrayError {
  fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
    match self {
      Self::InvalidUint8Array => None,
      Self::Capacity(error) => Some(error),
    }
  }
}

impl From<TryReserveError> for FromUint8ArrayError {
  #[inline]
  fn from(error: TryReserveError) -> Self {
    Self::Capacity(error)
  }
}

impl From<TryPutError> for FromUint8ArrayError {
  #[inline]
  fn from(error: TryPutError) -> Self {
    Self::Capacity(TryReserveError::Bounded(error))
  }
}

#[cfg(feature = "std")]
impl From<FromUint8ArrayError> for std::io::Error {
  fn from(error: FromUint8ArrayError) -> Self {
    Self::new(std::io::ErrorKind::InvalidInput, error)
  }
}

/// Failure to convert and validate a JavaScript `Uint8Array`
/// (`js_sys::Uint8Array`) into a `packvec` UTF-8 handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FromUint8ArrayUtf8Error {
  /// The JavaScript value was not a `Uint8Array`.
  InvalidUint8Array,
  /// The bytes are not valid UTF-8.
  InvalidUtf8(core::str::Utf8Error),
  /// The target handle could not accommodate the byte length.
  Capacity(TryReserveError),
}

impl FromUint8ArrayUtf8Error {
  /// Returns `true` if the input JavaScript value was not a `Uint8Array`.
  #[inline]
  pub const fn is_invalid_uint8_array(&self) -> bool {
    matches!(self, Self::InvalidUint8Array)
  }

  /// Returns `true` if conversion failed due to invalid UTF-8 bytes.
  #[inline]
  pub const fn is_invalid_utf8(&self) -> bool {
    matches!(self, Self::InvalidUtf8(_))
  }

  /// Returns `true` if conversion failed due to handle capacity or allocation limits.
  #[inline]
  pub const fn is_capacity(&self) -> bool {
    matches!(self, Self::Capacity(_))
  }

  /// Returns the underlying [`core::str::Utf8Error`], if any.
  #[inline]
  pub const fn utf8_error(&self) -> Option<core::str::Utf8Error> {
    match self {
      Self::InvalidUtf8(error) => Some(*error),
      Self::InvalidUint8Array | Self::Capacity(_) => None,
    }
  }

  /// Returns the underlying [`TryReserveError`], if any.
  #[inline]
  pub const fn capacity_error(&self) -> Option<TryReserveError> {
    match self {
      Self::Capacity(error) => Some(*error),
      Self::InvalidUint8Array | Self::InvalidUtf8(_) => None,
    }
  }

  /// Unwraps the underlying [`core::str::Utf8Error`], or returns `Err(self)` if
  /// conversion failed for another reason.
  #[inline]
  pub const fn try_unwrap_invalid_utf8(self) -> Result<core::str::Utf8Error, Self> {
    match self {
      Self::InvalidUtf8(error) => Ok(error),
      other => Err(other),
    }
  }

  /// Unwraps the underlying [`core::str::Utf8Error`].
  ///
  /// # Panics
  ///
  /// Panics if `self` is not [`Self::InvalidUtf8`].
  #[inline]
  #[track_caller]
  pub const fn unwrap_invalid_utf8(self) -> core::str::Utf8Error {
    match self {
      Self::InvalidUtf8(error) => error,
      Self::InvalidUint8Array | Self::Capacity(_) => {
        panic!(
          "called `FromUint8ArrayUtf8Error::unwrap_invalid_utf8()` on a non-`InvalidUtf8` value"
        )
      }
    }
  }

  /// Unwraps the underlying [`TryReserveError`], or returns `Err(self)` if
  /// conversion failed for another reason.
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
      Self::InvalidUint8Array | Self::InvalidUtf8(_) => {
        panic!("called `FromUint8ArrayUtf8Error::unwrap_capacity()` on a non-`Capacity` value")
      }
    }
  }
}

impl fmt::Display for FromUint8ArrayUtf8Error {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::InvalidUint8Array => f.write_str("expected a Uint8Array"),
      Self::InvalidUtf8(error) => write!(f, "invalid UTF-8: {error}"),
      Self::Capacity(error) => fmt::Display::fmt(error, f),
    }
  }
}

impl core::error::Error for FromUint8ArrayUtf8Error {
  fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
    match self {
      Self::InvalidUint8Array => None,
      Self::InvalidUtf8(error) => Some(error),
      Self::Capacity(error) => Some(error),
    }
  }
}

impl From<FromUint8ArrayError> for FromUint8ArrayUtf8Error {
  #[inline]
  fn from(error: FromUint8ArrayError) -> Self {
    match error {
      FromUint8ArrayError::InvalidUint8Array => Self::InvalidUint8Array,
      FromUint8ArrayError::Capacity(err) => Self::Capacity(err),
    }
  }
}

impl From<FromBytesError> for FromUint8ArrayUtf8Error {
  #[inline]
  fn from(error: FromBytesError) -> Self {
    match error {
      FromBytesError::InvalidUtf8(err) => Self::InvalidUtf8(err),
      FromBytesError::Capacity(err) => Self::Capacity(err),
    }
  }
}

impl From<core::str::Utf8Error> for FromUint8ArrayUtf8Error {
  #[inline]
  fn from(error: core::str::Utf8Error) -> Self {
    Self::InvalidUtf8(error)
  }
}

impl From<TryReserveError> for FromUint8ArrayUtf8Error {
  #[inline]
  fn from(error: TryReserveError) -> Self {
    Self::Capacity(error)
  }
}

impl From<TryPutError> for FromUint8ArrayUtf8Error {
  #[inline]
  fn from(error: TryPutError) -> Self {
    Self::Capacity(TryReserveError::Bounded(error))
  }
}

#[cfg(feature = "std")]
impl From<FromUint8ArrayUtf8Error> for std::io::Error {
  fn from(error: FromUint8ArrayUtf8Error) -> Self {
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
///
/// # Panics
///
/// Panics if `value` is not a JavaScript string.
pub fn js_string_to_string(value: &JsString) -> Result<alloc::string::String, InvalidUtf16> {
  assert!(value.is_string(), "expected a JavaScript string");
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
///
/// # Panics
///
/// Panics if `value` is not a JavaScript string.
pub fn js_string_to_char(value: &JsString) -> Result<char, InvalidUtf16Scalar> {
  assert!(value.is_string(), "expected a JavaScript string");
  let len = value.length() as usize;
  decode_utf16_scalar_units(len, |index| value.char_code_at(index as u32) as u16)
}

fn utf8_vec_from_utf16_units<S: WritableSize<u8>>(
  len: usize,
  mut code_unit: impl FnMut(usize) -> u16,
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
    let mut text = alloc::string::String::new();
    text
      .try_reserve_exact(utf8_len)
      .map_err(|_| TryReserveError::AllocError)?;
    decode_validated_utf16_units(len, code_unit, |ch| text.push(ch));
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
    let _ = code_unit;
    unreachable!("without shared storage, copy_limit equals INLINE_CAPACITY")
  }
}

fn utf8_vec_mut_from_utf16_units<S: WritableSize<u8>>(
  len: usize,
  mut code_unit: impl FnMut(usize) -> u16,
) -> Result<Utf8VecMut<S>, FromJsStringError> {
  let utf8_len = validate_utf16_units(len, &mut code_unit)?;
  let mut out = Utf8VecMut::<S>::try_with_capacity(utf8_len)?;
  decode_validated_utf16_units(len, code_unit, |ch| out.push(ch));
  debug_assert_eq!(out.len(), utf8_len);
  Ok(out)
}

// ---------------------------------------------------------------------------
// Inherent `Uint8Array` and `JsString` methods across all handle budgets
// ---------------------------------------------------------------------------

fn inspect_uint8_array(array: &Uint8Array) -> Result<Uint8Span, &'static str> {
  if !array.is_instance_of::<Uint8Array>() {
    return Err("expected a Uint8Array");
  }
  // The bounds come first. These getters return numbers, so reading them receives no handle and
  // the view is still the one the caller passed. `byteLength` arrives reduced modulo 2^32.
  let byte_offset = array.byte_offset();
  let short_len = array.byte_length();
  // Receiving an object handle can grow this module's memory, because wasm-bindgen keeps its
  // handle slots in a Rust vector, and growing an unshared memory detaches every view of its
  // previous buffer. The memory's buffer is read before the view's, so growth that either buffer's
  // own handle causes leaves both naming one buffer. Growth that the memory's handle causes, before
  // its buffer is read, detaches the view instead, and the full-width length below reads it empty.
  let memory = wasm_bindgen::memory()
    .dyn_into::<js_sys::WebAssembly::Memory>()
    .ok();
  let module_buffer = memory.as_ref().map(js_sys::WebAssembly::Memory::buffer);
  let view_buffer = array.buffer();
  let same_buffer = module_buffer
    .as_ref()
    .is_some_and(|buffer| js_sys::Object::is(&view_buffer, buffer));

  // `byteLength` at full width. wasm32 memory holds at most 2^32 bytes, so a nonempty `short_len`
  // of a view into it is exact; a view of all 2^32 bytes needs the memory at its maximum, where it
  // cannot grow, so this read still finds it.
  let full_len = if same_buffer && short_len != 0 {
    f64::from(short_len)
  } else {
    js_sys::Reflect::get(array.as_ref(), &JsValue::from_str("byteLength"))
      .ok()
      .and_then(|value| value.as_f64())
      .ok_or("expected a Uint8Array")?
  };
  // Nothing else detaches a buffer while this call runs, and a growable `SharedArrayBuffer` only
  // grows: a view that was nonempty and reads empty now was detached by a handle taken above, so
  // it is a view of this module's memory.
  let detached = short_len != 0 && full_len <= 0.0;
  if let Some(memory) = memory.filter(|_| same_buffer || detached) {
    let len = if short_len != 0 {
      short_len as usize
    } else {
      js_byte_len(full_len)
    };
    return Ok(match u32::try_from(len) {
      Ok(0) => Uint8Span::EMPTY,
      Ok(length) if len <= isize::MAX as usize => Uint8Span {
        len,
        source: Uint8Source::WasmMemory {
          memory,
          byte_offset,
          length,
        },
      },
      // Callers refuse a length past `isize::MAX` before they read the source.
      _ => Uint8Span {
        len,
        source: Uint8Source::Empty,
      },
    });
  }

  let len = js_byte_len(full_len);
  if len == 0 {
    return Ok(Uint8Span::EMPTY);
  }
  if len > isize::MAX as usize {
    return Ok(Uint8Span {
      len,
      source: Uint8Source::Empty,
    });
  }
  let Ok(length) = u32::try_from(len) else {
    return Ok(Uint8Span {
      len: usize::MAX,
      source: Uint8Source::Empty,
    });
  };
  // `subarray(0, length)` supplies an explicit `end`, producing a fixed-length `Uint8Array` view
  // so concurrent `SharedArrayBuffer.prototype.grow` on another worker cannot change the view's
  // length between capacity checks and `copy_to`.
  let fixed = array.subarray(0, length);
  let fixed_len = fixed.byte_length() as usize;
  if fixed_len == 0 {
    return Ok(Uint8Span::EMPTY);
  }
  // A shared memory's `SharedArrayBuffer` changes identity when the memory grows, while one taken
  // before still reads the same bytes. Such a view is not recognized as module memory, so it is
  // marked as one that may read it.
  let shared_module = module_buffer
    .as_ref()
    .is_some_and(|buffer| !buffer.is_instance_of::<js_sys::ArrayBuffer>());
  let may_alias_module = shared_module && !view_buffer.is_instance_of::<js_sys::ArrayBuffer>();
  Ok(Uint8Span {
    len: fixed_len,
    source: Uint8Source::External {
      view: fixed,
      may_alias_module,
    },
  })
}

// A JavaScript byte length as a `usize`, saturating where it does not fit.
fn js_byte_len(len: f64) -> usize {
  if !len.is_finite() || len <= 0.0 {
    0
  } else if len >= 18_446_744_073_709_551_616.0 {
    usize::MAX
  } else {
    usize::try_from(len as u64).unwrap_or(usize::MAX)
  }
}

// Captures the byte length and fixed-length backing source of a `Uint8Array` before destination
// allocation or growth can detach a view into this module's `WebAssembly.Memory`.
struct Uint8Span {
  len: usize,
  source: Uint8Source,
}

impl Uint8Span {
  const EMPTY: Self = Self {
    len: 0,
    source: Uint8Source::Empty,
  };

  #[inline]
  fn try_inspect(array: &Uint8Array) -> Result<Self, &'static str> {
    inspect_uint8_array(array)
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  fn inspect(array: &Uint8Array) -> Self {
    Self::try_inspect(array).expect("expected a Uint8Array")
  }

  #[inline]
  const fn len(&self) -> usize {
    self.len
  }

  #[inline]
  fn into_source(self) -> Uint8Source {
    debug_assert!(self.len <= isize::MAX as usize);
    self.source
  }
}

enum Uint8Source {
  Empty,
  External {
    view: Uint8Array,
    // The view's buffer is a `SharedArrayBuffer` and this module's memory is shared, so the view
    // may read this module's memory at addresses it cannot name.
    may_alias_module: bool,
  },
  // A view of this module's memory, kept as its bounds: growth detaches a view but keeps the
  // bytes at their offsets.
  WasmMemory {
    memory: js_sys::WebAssembly::Memory,
    byte_offset: u32,
    length: u32,
  },
}

impl Uint8Source {
  // The addresses a view of this module's memory reads.
  fn module_range(&self) -> Option<core::ops::Range<u64>> {
    match self {
      Self::WasmMemory {
        byte_offset,
        length,
        ..
      } => Some(u64::from(*byte_offset)..u64::from(*byte_offset) + u64::from(*length)),
      Self::Empty | Self::External { .. } => None,
    }
  }

  fn copy_to(self, dst: &mut [u8]) {
    match self {
      Self::Empty => debug_assert!(dst.is_empty()),
      Self::External { view, .. } => view.copy_to(dst),
      Self::WasmMemory {
        memory,
        byte_offset,
        length,
      } => module_view(&memory, byte_offset, length).copy_to(dst),
    }
  }
}

// A view of `length` bytes at `byte_offset` in this module's memory, over its current buffer.
// Receiving either handle can grow the memory and detach the buffer the handle came from: no view
// can be made over a detached buffer, and a view of one is empty. A pass starts again only after
// such a growth, and the memory grows only up to its maximum, so the loop ends.
fn module_view(memory: &js_sys::WebAssembly::Memory, byte_offset: u32, length: u32) -> Uint8Array {
  loop {
    let buffer = memory.buffer();
    if buffer_detached(&buffer) {
      continue;
    }
    let view = Uint8Array::new_with_byte_offset_and_length(&buffer, byte_offset, length);
    if view.byte_length() == length {
      return view;
    }
  }
}

// Whether a buffer of this module's memory is detached. `byteLength` arrives modulo 2^32, so the
// buffer of a memory at its 4 GiB maximum reads zero too. The full-width read tells them apart, and
// is safe there: that memory cannot grow, so receiving the read's handles cannot detach it.
fn buffer_detached(buffer: &JsValue) -> bool {
  buffer.unchecked_ref::<js_sys::ArrayBuffer>().byte_length() == 0
    && js_sys::Reflect::get(buffer, &JsValue::from_str("byteLength"))
      .ok()
      .and_then(|length| length.as_f64())
      .is_some_and(|length| length <= 0.0)
}

fn vec_from_uint8_span<S: WritableSize<u8>>(
  span: Uint8Span,
) -> Result<Vec<u8, S>, TryReserveError> {
  let len = span.len();
  if len <= Vec::<u8, S>::INLINE_CAPACITY {
    let mut inline =
      VecMut::<u8, S>::try_zeroed(len).expect("length within INLINE_CAPACITY always succeeds");
    if len != 0 {
      span.into_source().copy_to(inline.as_mut_slice());
    }
    return Ok(inline.freeze());
  }
  let available = Vec::<u8, S>::copy_limit();
  if len > available {
    return Err(TryReserveError::Bounded(TryPutError {
      requested: len,
      available,
    }));
  }
  #[cfg(packvec_atomic)]
  {
    let source = span.into_source();
    let mut buf = alloc::vec::Vec::new();
    if buf.try_reserve_exact(len).is_err() {
      return Err(TryReserveError::AllocError);
    }
    buf.resize(len, 0);
    source.copy_to(&mut buf);
    Vec::<u8, S>::try_from_vec(buf).map_err(|error| {
      TryReserveError::Bounded(TryPutError {
        requested: error.unfit().len(),
        available,
      })
    })
  }
  #[cfg(not(packvec_atomic))]
  {
    unreachable!("without shared storage, copy_limit equals INLINE_CAPACITY")
  }
}

fn vec_mut_from_uint8_span<S: WritableSize<u8>>(
  span: Uint8Span,
) -> Result<VecMut<u8, S>, TryReserveError> {
  let len = span.len();
  if len <= VecMut::<u8, S>::INLINE_CAPACITY {
    let mut buf =
      VecMut::<u8, S>::try_zeroed(len).expect("length within INLINE_CAPACITY always succeeds");
    if len != 0 {
      span.into_source().copy_to(buf.as_mut_slice());
    }
    return Ok(buf);
  }
  #[cfg(any(feature = "std", feature = "alloc"))]
  if VecMut::<u8, S>::GROWS {
    if len > isize::MAX as usize {
      return Err(TryReserveError::CapacityOverflow);
    }
    let source = span.into_source();
    let mut buf = VecMut::<u8, S>::try_zeroed(len)?;
    source.copy_to(buf.as_mut_slice());
    return Ok(buf);
  }
  Err(TryReserveError::Bounded(TryPutError {
    requested: len,
    available: VecMut::<u8, S>::INLINE_CAPACITY,
  }))
}

pub(super) fn try_vec_from_uint8_array<S: WritableSize<u8>>(
  array: &Uint8Array,
) -> Result<Vec<u8, S>, JsError> {
  Vec::<u8, S>::try_from_uint8_array(array).map_err(JsError::from)
}

pub(super) fn try_vec_mut_from_uint8_array<S: WritableSize<u8>>(
  array: &Uint8Array,
) -> Result<VecMut<u8, S>, JsError> {
  VecMut::<u8, S>::try_from_uint8_array(array).map_err(JsError::from)
}

pub(super) fn ensure_js_string(value: &JsString) -> Result<&JsString, JsError> {
  if !value.is_string() {
    return Err(JsError::new("expected a string"));
  }
  Ok(value)
}

pub(super) fn append_js_string(
  dst: &mut crate::Utf8BytesMut,
  value: &JsString,
) -> Result<(), JsError> {
  let value = ensure_js_string(value)?;
  let len = value.length() as usize;
  let code_unit = |index: usize| value.char_code_at(index as u32) as u16;
  let utf8_len = validate_utf16_units(len, code_unit).map_err(JsError::from)?;
  if utf8_len == 0 {
    return Ok(());
  }
  dst.try_reserve(utf8_len).map_err(JsError::from)?;
  let before = dst.len();
  decode_validated_utf16_units(len, code_unit, |ch| dst.push(ch));
  debug_assert_eq!(dst.len() - before, utf8_len);
  Ok(())
}

pub(super) fn insert_js_string(
  dst: &mut crate::Utf8BytesMut,
  index: usize,
  value: &JsString,
) -> Result<(), JsError> {
  let value = ensure_js_string(value)?;
  let len = value.length() as usize;
  let code_unit = |index: usize| value.char_code_at(index as u32) as u16;
  let utf8_len = validate_utf16_units(len, code_unit).map_err(JsError::from)?;
  dst
    .try_insert_with_chars(index, utf8_len, |emit| {
      decode_validated_utf16_units(len, code_unit, emit);
    })
    .map_err(JsError::from)
}

pub(super) fn replace_range_js_string(
  dst: &mut crate::Utf8BytesMut,
  start: usize,
  end: usize,
  value: &JsString,
) -> Result<(), JsError> {
  let value = ensure_js_string(value)?;
  let len = value.length() as usize;
  let code_unit = |index: usize| value.char_code_at(index as u32) as u16;
  let utf8_len = validate_utf16_units(len, code_unit).map_err(JsError::from)?;
  dst
    .try_replace_range_with_chars(start..end, utf8_len, |emit| {
      decode_validated_utf16_units(len, code_unit, emit);
    })
    .map_err(JsError::from)
}

pub(super) fn js_usize(value: f64, name: &str) -> Result<usize, JsError> {
  const MAX_SAFE_INTEGER: f64 = 9_007_199_254_740_991.0;
  if !value.is_finite() || value < 0.0 || value > MAX_SAFE_INTEGER {
    return Err(JsError::new(&alloc::format!(
      "{name} must be a finite nonnegative safe integer"
    )));
  }
  let int = value as u64;
  if (int as f64) != value {
    return Err(JsError::new(&alloc::format!("{name} must be an integer")));
  }
  usize::try_from(int)
    .map_err(|_| JsError::new(&alloc::format!("{name} exceeds platform usize range")))
}

pub(super) fn js_u64(value: &js_sys::BigInt, name: &str) -> Result<u64, JsError> {
  <u64 as wasm_bindgen::convert::TryFromJsValue>::try_from_js_value_ref(value).ok_or_else(|| {
    JsError::new(&alloc::format!(
      "{name} must be a BigInt in 0..=18446744073709551615"
    ))
  })
}

pub(super) fn js_i64(value: &js_sys::BigInt, name: &str) -> Result<i64, JsError> {
  <i64 as wasm_bindgen::convert::TryFromJsValue>::try_from_js_value_ref(value).ok_or_else(|| {
    JsError::new(&alloc::format!(
      "{name} must be a BigInt in -9223372036854775808..=9223372036854775807"
    ))
  })
}

pub(super) fn js_int_range(value: f64, min: i64, max: i64, name: &str) -> Result<i64, JsError> {
  if !value.is_finite() || value < (min as f64) || value > (max as f64) {
    return Err(JsError::new(&alloc::format!(
      "{name} must be an integer in {min}..={max}"
    )));
  }
  let int = value as i64;
  if (int as f64) != value {
    return Err(JsError::new(&alloc::format!("{name} must be an integer")));
  }
  Ok(int)
}

pub(super) fn append_uint8_array<S: WritableSize<u8>>(
  dst: &mut VecMut<u8, S>,
  array: &Uint8Array,
) -> Result<(), JsError> {
  let span = Uint8Span::try_inspect(array).map_err(JsError::new)?;
  let len = span.len();
  let available = crate::BufMut::remaining_mut(dst);
  if len > available {
    return Err(
      TryPutError {
        requested: len,
        available,
      }
      .into(),
    );
  }
  if len == 0 {
    return Ok(());
  }
  let old_len = dst.len();
  let new_len = old_len
    .checked_add(len)
    .ok_or(TryReserveError::CapacityOverflow)
    .map_err(JsError::from)?;
  let source = span.into_source();
  // A view of this module's memory can read the receiver itself, in any storage. The spare capacity
  // starts where the elements end, at the address the append writes even when they are empty, where
  // the slice of them may point anywhere.
  let end = dst.spare_capacity_mut().as_ptr() as usize as u64;
  let start = end - old_len as u64;
  let direct = match source.module_range() {
    // The receiver's own elements: copy them within the buffer, which carries them through any
    // move its reserve makes.
    Some(range) if start <= range.start && range.end <= end => {
      let from = (range.start - start) as usize;
      return dst
        .try_extend_from_within(from..from + len)
        .map_err(JsError::from);
    }
    // With room after the elements, the append moves nothing and writes only the `len` bytes past
    // them. A reserve may move the elements over storage the view reads: before them, after
    // them, or in a block it frees.
    Some(range) => {
      len <= dst.capacity() - old_len && (range.end <= end || end + len as u64 <= range.start)
    }
    None => !matches!(
      source,
      Uint8Source::External {
        may_alias_module: true,
        ..
      }
    ),
  };
  if direct {
    dst.try_resize(new_len, 0).map_err(JsError::from)?;
    source.copy_to(&mut dst.as_mut_slice()[old_len..new_len]);
    return Ok(());
  }
  // Otherwise the bytes are copied out before the receiver changes.
  let mut copy = alloc::vec::Vec::<u8>::new();
  copy
    .try_reserve_exact(len)
    .map_err(|_| JsError::from(TryReserveError::AllocError))?;
  copy.resize(len, 0);
  source.copy_to(&mut copy);
  dst.try_extend_from_slice(&copy).map_err(JsError::from)
}

impl<S: InlineSize, A: Allocator> Vec<u8, S, A> {
  /// Copies the visible bytes of this handle into a new JavaScript `Uint8Array`.
  #[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
  #[inline]
  pub fn to_uint8_array(&self) -> Uint8Array {
    Uint8Array::from(self.as_slice())
  }
}

impl<S: InlineSize> Vec<u8, S> {
  /// Copies a JavaScript `Uint8Array` into a new byte handle, storing short
  /// inputs inline without allocating on the Rust heap.
  ///
  /// # Errors
  ///
  /// Returns [`FromUint8ArrayError::InvalidUint8Array`] if `array` is not a
  /// `Uint8Array`, or [`FromUint8ArrayError::Capacity`] if the array length
  /// exceeds this handle's capacity or fails allocation.
  #[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
  pub fn try_from_uint8_array(array: &Uint8Array) -> Result<Self, FromUint8ArrayError>
  where
    S: WritableSize<u8>,
  {
    let span = Uint8Span::try_inspect(array).map_err(|_| FromUint8ArrayError::InvalidUint8Array)?;
    vec_from_uint8_span(span).map_err(FromUint8ArrayError::from)
  }

  /// Validates a JavaScript UTF-16 string and copies its UTF-8 bytes into a new
  /// byte handle, rejecting unpaired surrogates without `U+FFFD` replacement.
  ///
  /// # Errors
  ///
  /// Returns [`FromJsStringError::InvalidJsString`] if `value` is not a string,
  /// [`FromJsStringError::InvalidUtf16`] if `value` contains an unpaired
  /// surrogate, or [`FromJsStringError::Capacity`] if the encoded UTF-8 byte
  /// length exceeds this handle's capacity.
  #[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
  #[inline]
  pub fn try_from_js_string(value: &JsString) -> Result<Self, FromJsStringError>
  where
    S: WritableSize<u8>,
  {
    Utf8Vec::<S>::try_from_js_string(value).map(Utf8Vec::into_bytes)
  }
}

impl<S: InlineSize, A: Allocator> VecMut<u8, S, A> {
  /// Copies the visible bytes of this buffer into a new JavaScript `Uint8Array`.
  #[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
  #[inline]
  pub fn to_uint8_array(&self) -> Uint8Array {
    Uint8Array::from(self.as_slice())
  }
}

impl<S: InlineSize> VecMut<u8, S> {
  /// Copies a JavaScript `Uint8Array` into a new mutable byte buffer, storing
  /// short inputs inline without allocating on the Rust heap.
  ///
  /// # Errors
  ///
  /// Returns [`FromUint8ArrayError::InvalidUint8Array`] if `array` is not a
  /// `Uint8Array`, or [`FromUint8ArrayError::Capacity`] if the array length
  /// exceeds this buffer's capacity limit or allocation fails.
  #[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
  pub fn try_from_uint8_array(array: &Uint8Array) -> Result<Self, FromUint8ArrayError>
  where
    S: WritableSize<u8>,
  {
    let span = Uint8Span::try_inspect(array).map_err(|_| FromUint8ArrayError::InvalidUint8Array)?;
    vec_mut_from_uint8_span(span).map_err(FromUint8ArrayError::from)
  }

  /// Validates a JavaScript UTF-16 string and copies its UTF-8 bytes into a new
  /// mutable byte buffer, rejecting unpaired surrogates without `U+FFFD`
  /// replacement.
  ///
  /// # Errors
  ///
  /// Returns [`FromJsStringError::InvalidJsString`] if `value` is not a string,
  /// [`FromJsStringError::InvalidUtf16`] if `value` contains an unpaired
  /// surrogate, or [`FromJsStringError::Capacity`] if the encoded UTF-8 byte
  /// length exceeds this buffer's capacity.
  #[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
  #[inline]
  pub fn try_from_js_string(value: &JsString) -> Result<Self, FromJsStringError>
  where
    S: WritableSize<u8>,
  {
    Utf8VecMut::<S>::try_from_js_string(value).map(Utf8VecMut::into_bytes)
  }
}

impl<S: InlineSize, A: Allocator> Utf8Vec<S, A> {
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
}

impl<S: InlineSize> Utf8Vec<S> {
  /// Copies and validates a JavaScript `Uint8Array` as UTF-8 into a new string
  /// handle.
  ///
  /// # Errors
  ///
  /// Returns [`FromUint8ArrayUtf8Error::InvalidUint8Array`] if `array` is not a
  /// `Uint8Array`, [`FromUint8ArrayUtf8Error::Capacity`] if the byte length
  /// exceeds this handle's capacity, or [`FromUint8ArrayUtf8Error::InvalidUtf8`]
  /// if the bytes are not valid UTF-8.
  #[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
  pub fn try_from_uint8_array(array: &Uint8Array) -> Result<Self, FromUint8ArrayUtf8Error>
  where
    S: WritableSize<u8>,
  {
    let bytes = Vec::<u8, S>::try_from_uint8_array(array)?;
    Self::from_utf8(bytes).map_err(|err| FromUint8ArrayUtf8Error::InvalidUtf8(err.utf8_error()))
  }

  /// Validates a JavaScript UTF-16 string and converts it into a new UTF-8
  /// handle, rejecting unpaired surrogates without `U+FFFD` replacement.
  ///
  /// Short strings that fit within [`Self::INLINE_CAPACITY`] are decoded
  /// directly into inline storage with zero Rust heap allocations.
  ///
  /// # Errors
  ///
  /// Returns [`FromJsStringError::InvalidJsString`] if `value` is not a string,
  /// [`FromJsStringError::InvalidUtf16`] if `value` contains an unpaired
  /// surrogate, or [`FromJsStringError::Capacity`] if the encoded UTF-8 byte
  /// length exceeds this handle's capacity.
  #[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
  pub fn try_from_js_string(value: &JsString) -> Result<Self, FromJsStringError>
  where
    S: WritableSize<u8>,
  {
    if !value.is_string() {
      return Err(FromJsStringError::InvalidJsString);
    }
    let len = value.length() as usize;
    utf8_vec_from_utf16_units(len, |index| value.char_code_at(index as u32) as u16)
  }
}

impl<S: InlineSize, A: Allocator> Utf8VecMut<S, A> {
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
}

impl<S: InlineSize> Utf8VecMut<S> {
  /// Copies and validates a JavaScript `Uint8Array` as UTF-8 into a new mutable
  /// string buffer.
  ///
  /// # Errors
  ///
  /// Returns [`FromUint8ArrayUtf8Error::InvalidUint8Array`] if `array` is not a
  /// `Uint8Array`, [`FromUint8ArrayUtf8Error::Capacity`] if the byte length
  /// exceeds this buffer's capacity or fails allocation, or
  /// [`FromUint8ArrayUtf8Error::InvalidUtf8`] if the bytes are not valid UTF-8.
  #[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
  pub fn try_from_uint8_array(array: &Uint8Array) -> Result<Self, FromUint8ArrayUtf8Error>
  where
    S: WritableSize<u8>,
  {
    let bytes = VecMut::<u8, S>::try_from_uint8_array(array)?;
    Self::from_utf8(bytes).map_err(|err| FromUint8ArrayUtf8Error::InvalidUtf8(err.utf8_error()))
  }

  /// Validates a JavaScript UTF-16 string and converts it into a new mutable
  /// UTF-8 buffer, rejecting unpaired surrogates without `U+FFFD` replacement.
  ///
  /// Short strings that fit within [`Self::INLINE_CAPACITY`] are decoded
  /// directly into inline storage with zero Rust heap allocations.
  ///
  /// # Errors
  ///
  /// Returns [`FromJsStringError::InvalidJsString`] if `value` is not a string,
  /// [`FromJsStringError::InvalidUtf16`] if `value` contains an unpaired
  /// surrogate, or [`FromJsStringError::Capacity`] if the encoded UTF-8 byte
  /// length exceeds this buffer's capacity.
  #[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
  pub fn try_from_js_string(value: &JsString) -> Result<Self, FromJsStringError>
  where
    S: WritableSize<u8>,
  {
    if !value.is_string() {
      return Err(FromJsStringError::InvalidJsString);
    }
    let len = value.length() as usize;
    utf8_vec_mut_from_utf16_units(len, |index| value.char_code_at(index as u32) as u16)
  }
}

// ---------------------------------------------------------------------------
// Outgoing `From` conversions to `Uint8Array`, `JsString`, and `JsValue`
// ---------------------------------------------------------------------------

/// Copies the visible bytes into a new `Uint8Array`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize, A: Allocator> From<&Vec<u8, S, A>> for Uint8Array {
  #[inline]
  fn from(bytes: &Vec<u8, S, A>) -> Self {
    Uint8Array::from(bytes.as_slice())
  }
}

/// Copies the visible bytes into a new `Uint8Array`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize, A: Allocator> From<Vec<u8, S, A>> for Uint8Array {
  #[inline]
  fn from(bytes: Vec<u8, S, A>) -> Self {
    Uint8Array::from(bytes.as_slice())
  }
}

/// Copies the visible bytes into a new `Uint8Array` as a `JsValue`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize, A: Allocator> From<Vec<u8, S, A>> for JsValue {
  #[inline]
  fn from(bytes: Vec<u8, S, A>) -> Self {
    Uint8Array::from(bytes.as_slice()).into()
  }
}

/// Copies the visible bytes into a new `Uint8Array`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize, A: Allocator> From<&VecMut<u8, S, A>> for Uint8Array {
  #[inline]
  fn from(bytes: &VecMut<u8, S, A>) -> Self {
    Uint8Array::from(bytes.as_slice())
  }
}

/// Copies the visible bytes into a new `Uint8Array`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize, A: Allocator> From<VecMut<u8, S, A>> for Uint8Array {
  #[inline]
  fn from(bytes: VecMut<u8, S, A>) -> Self {
    Uint8Array::from(bytes.as_slice())
  }
}

/// Copies the visible bytes into a new `Uint8Array` as a `JsValue`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize, A: Allocator> From<VecMut<u8, S, A>> for JsValue {
  #[inline]
  fn from(bytes: VecMut<u8, S, A>) -> Self {
    Uint8Array::from(bytes.as_slice()).into()
  }
}

/// Copies the UTF-8 bytes into a new `Uint8Array`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize, A: Allocator> From<&Utf8Vec<S, A>> for Uint8Array {
  #[inline]
  fn from(text: &Utf8Vec<S, A>) -> Self {
    Uint8Array::from(text.as_bytes())
  }
}

/// Copies the UTF-8 bytes into a new `Uint8Array`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize, A: Allocator> From<Utf8Vec<S, A>> for Uint8Array {
  #[inline]
  fn from(text: Utf8Vec<S, A>) -> Self {
    Uint8Array::from(text.as_bytes())
  }
}

/// Copies the string slice into a new `JsString`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize, A: Allocator> From<&Utf8Vec<S, A>> for JsString {
  #[inline]
  fn from(text: &Utf8Vec<S, A>) -> Self {
    JsString::from(text.as_str())
  }
}

/// Copies the string slice into a new `JsString`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize, A: Allocator> From<Utf8Vec<S, A>> for JsString {
  #[inline]
  fn from(text: Utf8Vec<S, A>) -> Self {
    JsString::from(text.as_str())
  }
}

/// Copies the string slice into a new JavaScript string `JsValue`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize, A: Allocator> From<Utf8Vec<S, A>> for JsValue {
  #[inline]
  fn from(text: Utf8Vec<S, A>) -> Self {
    JsValue::from_str(text.as_str())
  }
}

/// Copies the UTF-8 bytes into a new `Uint8Array`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize, A: Allocator> From<&Utf8VecMut<S, A>> for Uint8Array {
  #[inline]
  fn from(text: &Utf8VecMut<S, A>) -> Self {
    Uint8Array::from(text.as_bytes())
  }
}

/// Copies the UTF-8 bytes into a new `Uint8Array`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize, A: Allocator> From<Utf8VecMut<S, A>> for Uint8Array {
  #[inline]
  fn from(text: Utf8VecMut<S, A>) -> Self {
    Uint8Array::from(text.as_bytes())
  }
}

/// Copies the string slice into a new `JsString`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize, A: Allocator> From<&Utf8VecMut<S, A>> for JsString {
  #[inline]
  fn from(text: &Utf8VecMut<S, A>) -> Self {
    JsString::from(text.as_str())
  }
}

/// Copies the string slice into a new `JsString`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize, A: Allocator> From<Utf8VecMut<S, A>> for JsString {
  #[inline]
  fn from(text: Utf8VecMut<S, A>) -> Self {
    JsString::from(text.as_str())
  }
}

/// Copies the string slice into a new JavaScript string `JsValue`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: InlineSize, A: Allocator> From<Utf8VecMut<S, A>> for JsValue {
  #[inline]
  fn from(text: Utf8VecMut<S, A>) -> Self {
    JsValue::from_str(text.as_str())
  }
}

/// Copies the bytes of a [`ThinVec<u8, A>`](ThinVec) into a new `Uint8Array`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<A: Allocator> From<&ThinVec<u8, A>> for Uint8Array {
  #[inline]
  fn from(bytes: &ThinVec<u8, A>) -> Self {
    Uint8Array::from(bytes.as_slice())
  }
}

/// Copies the bytes of a [`ThinVec<u8, A>`](ThinVec) into a new `Uint8Array`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<A: Allocator> From<ThinVec<u8, A>> for Uint8Array {
  #[inline]
  fn from(bytes: ThinVec<u8, A>) -> Self {
    Uint8Array::from(bytes.as_slice())
  }
}

/// Copies the bytes of a [`ThinVec<u8, A>`](ThinVec) into a new `Uint8Array` as a
/// `JsValue`.
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<A: Allocator> From<ThinVec<u8, A>> for JsValue {
  #[inline]
  fn from(bytes: ThinVec<u8, A>) -> Self {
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
impl<S: InlineSize, A: Allocator> From<&LocalVec<u8, S, A>> for Uint8Array {
  #[inline]
  fn from(bytes: &LocalVec<u8, S, A>) -> Self {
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
impl<S: InlineSize, A: Allocator> From<LocalVec<u8, S, A>> for Uint8Array {
  #[inline]
  fn from(bytes: LocalVec<u8, S, A>) -> Self {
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
impl<S: InlineSize, A: Allocator> From<LocalVec<u8, S, A>> for JsValue {
  #[inline]
  fn from(bytes: LocalVec<u8, S, A>) -> Self {
    Uint8Array::from(bytes.as_slice()).into()
  }
}

/// Copies the bytes of a [`LocalThinVec<u8, A>`](LocalThinVec) into a new
/// `Uint8Array`.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(
  docsrs,
  doc(cfg(all(feature = "wasm", any(feature = "std", feature = "alloc"))))
)]
impl<A: Allocator> From<&LocalThinVec<u8, A>> for Uint8Array {
  #[inline]
  fn from(bytes: &LocalThinVec<u8, A>) -> Self {
    Uint8Array::from(bytes.as_slice())
  }
}

/// Copies the bytes of a [`LocalThinVec<u8, A>`](LocalThinVec) into a new
/// `Uint8Array`.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(
  docsrs,
  doc(cfg(all(feature = "wasm", any(feature = "std", feature = "alloc"))))
)]
impl<A: Allocator> From<LocalThinVec<u8, A>> for Uint8Array {
  #[inline]
  fn from(bytes: LocalThinVec<u8, A>) -> Self {
    Uint8Array::from(bytes.as_slice())
  }
}

/// Copies the bytes of a [`LocalThinVec<u8, A>`](LocalThinVec) into a new
/// `Uint8Array` as a `JsValue`.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(
  docsrs,
  doc(cfg(all(feature = "wasm", any(feature = "std", feature = "alloc"))))
)]
impl<A: Allocator> From<LocalThinVec<u8, A>> for JsValue {
  #[inline]
  fn from(bytes: LocalThinVec<u8, A>) -> Self {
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
/// Panics if `array` is not a `Uint8Array` or if the array length exceeds
/// `isize::MAX`. Refused allocations abort via the standard allocation-error
/// handler. [`Vec::try_from_uint8_array`] returns [`FromUint8ArrayError`]
/// instead.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "wasm", packvec_atomic))))]
impl<S: WritableSize<u8> + class::External> From<&Uint8Array> for Vec<u8, S> {
  #[track_caller]
  fn from(array: &Uint8Array) -> Self {
    let span = Uint8Span::inspect(array);
    let len = span.len();
    if len <= Self::INLINE_CAPACITY {
      let mut inline = VecMut::<u8, S>::zeroed(len);
      if len != 0 {
        span.into_source().copy_to(inline.as_mut_slice());
      }
      return inline.freeze();
    }
    if len > Self::copy_limit() {
      panic!("Uint8Array length exceeds handle capacity");
    }
    let source = span.into_source();
    let mut buf = alloc::vec![0_u8; len];
    source.copy_to(&mut buf);
    Self::try_from_vec(buf).unwrap_or_else(|error| {
      drop(error.unfit());
      unreachable!("representable length fits external handle")
    })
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
/// unavailable, or returns [`FromUint8ArrayError`] if `array` is not a
/// `Uint8Array` or exceeds [`Vec::INLINE_CAPACITY`].
#[cfg(not(packvec_atomic))]
impl<S: WritableSize<u8>> TryFrom<&Uint8Array> for Vec<u8, S> {
  type Error = FromUint8ArrayError;

  #[inline]
  fn try_from(array: &Uint8Array) -> Result<Self, Self::Error> {
    Self::try_from_uint8_array(array)
  }
}

/// Copies a `Uint8Array` into inline storage when shared ownership is
/// unavailable, or returns [`FromUint8ArrayError`].
#[cfg(not(packvec_atomic))]
impl<S: WritableSize<u8>> TryFrom<Uint8Array> for Vec<u8, S> {
  type Error = FromUint8ArrayError;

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
/// Panics if `array` is not a `Uint8Array` or if the array length exceeds
/// `isize::MAX`. Refused allocations abort via the standard allocation-error
/// handler. [`VecMut::try_from_uint8_array`] returns [`FromUint8ArrayError`]
/// instead.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(
  docsrs,
  doc(cfg(all(feature = "wasm", any(feature = "std", feature = "alloc"))))
)]
impl<S: WritableSize<u8> + class::Growable> From<&Uint8Array> for VecMut<u8, S> {
  #[track_caller]
  fn from(array: &Uint8Array) -> Self {
    let span = Uint8Span::inspect(array);
    let len = span.len();
    if len <= Self::INLINE_CAPACITY {
      let mut buf = Self::zeroed(len);
      if len != 0 {
        span.into_source().copy_to(buf.as_mut_slice());
      }
      return buf;
    }
    if len > isize::MAX as usize {
      panic!("Uint8Array length exceeds buffer capacity");
    }
    let source = span.into_source();
    let mut buf = Self::zeroed(len);
    source.copy_to(buf.as_mut_slice());
    buf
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
/// returns [`FromUint8ArrayError`] if `array` is not a `Uint8Array` or exceeds
/// [`VecMut::INLINE_CAPACITY`].
#[cfg(not(any(feature = "std", feature = "alloc")))]
impl<S: WritableSize<u8>> TryFrom<&Uint8Array> for VecMut<u8, S> {
  type Error = FromUint8ArrayError;

  #[inline]
  fn try_from(array: &Uint8Array) -> Result<Self, Self::Error> {
    Self::try_from_uint8_array(array)
  }
}

/// Copies a `Uint8Array` into inline storage without `alloc` or `std`, or
/// returns [`FromUint8ArrayError`].
#[cfg(not(any(feature = "std", feature = "alloc")))]
impl<S: WritableSize<u8>> TryFrom<Uint8Array> for VecMut<u8, S> {
  type Error = FromUint8ArrayError;

  #[inline]
  fn try_from(array: Uint8Array) -> Result<Self, Self::Error> {
    Self::try_from(&array)
  }
}

/// Copies a `Uint8Array` into a thread-local `Rc<[u8]>`-backed
/// [`LocalVec<u8, S>`](LocalVec), returning [`FromUint8ArrayError`] if `array`
/// is not a `Uint8Array` or if the byte length exceeds the maximum `Rc`
/// allocation size.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(
  docsrs,
  doc(cfg(all(feature = "wasm", any(feature = "std", feature = "alloc"))))
)]
impl<S: InlineSize + class::External> TryFrom<&Uint8Array> for LocalVec<u8, S> {
  type Error = FromUint8ArrayError;

  fn try_from(array: &Uint8Array) -> Result<Self, Self::Error> {
    let span = Uint8Span::try_inspect(array).map_err(|_| FromUint8ArrayError::InvalidUint8Array)?;
    let len = span.len();
    if len > MAX_RC_BYTES {
      return Err(
        TryPutError {
          requested: len,
          available: MAX_RC_BYTES,
        }
        .into(),
      );
    }
    if len == 0 {
      return Self::try_from_rc(Rc::from(&[][..])).map_err(|_| {
        TryPutError {
          requested: 0,
          available: MAX_RC_BYTES,
        }
        .into()
      });
    }
    let source = span.into_source();
    let mut rc: Rc<[u8]> = core::iter::repeat_n(0_u8, len).collect();
    source.copy_to(Rc::get_mut(&mut rc).expect("fresh Rc allocation is unique"));
    Self::try_from_rc(rc).map_err(|bytes| {
      TryPutError {
        requested: bytes.len(),
        available: MAX_RC_BYTES,
      }
      .into()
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
  type Error = FromUint8ArrayError;

  #[inline]
  fn try_from(array: Uint8Array) -> Result<Self, Self::Error> {
    Self::try_from(&array)
  }
}

/// Copies and validates a `Uint8Array` as UTF-8 into a [`Utf8Vec<S>`](Utf8Vec).
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: WritableSize<u8>> TryFrom<&Uint8Array> for Utf8Vec<S> {
  type Error = FromUint8ArrayUtf8Error;

  #[inline]
  fn try_from(array: &Uint8Array) -> Result<Self, Self::Error> {
    Self::try_from_uint8_array(array)
  }
}

/// Copies and validates a `Uint8Array` as UTF-8 into a [`Utf8Vec<S>`](Utf8Vec).
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: WritableSize<u8>> TryFrom<Uint8Array> for Utf8Vec<S> {
  type Error = FromUint8ArrayUtf8Error;

  #[inline]
  fn try_from(array: Uint8Array) -> Result<Self, Self::Error> {
    Self::try_from_uint8_array(&array)
  }
}

/// Copies and validates a `Uint8Array` as UTF-8 into a
/// [`Utf8VecMut<S>`](Utf8VecMut).
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: WritableSize<u8>> TryFrom<&Uint8Array> for Utf8VecMut<S> {
  type Error = FromUint8ArrayUtf8Error;

  #[inline]
  fn try_from(array: &Uint8Array) -> Result<Self, Self::Error> {
    Self::try_from_uint8_array(array)
  }
}

/// Copies and validates a `Uint8Array` as UTF-8 into a
/// [`Utf8VecMut<S>`](Utf8VecMut).
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
impl<S: WritableSize<u8>> TryFrom<Uint8Array> for Utf8VecMut<S> {
  type Error = FromUint8ArrayUtf8Error;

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
