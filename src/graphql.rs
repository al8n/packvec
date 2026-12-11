//! [`async-graphql`](https://docs.rs/async-graphql) scalar bindings for the byte and UTF-8 handles
//! across every budget.
//!
//! ## Scalar mapping
//!
//! | Rust type | GraphQL scalar | GraphQL value |
//! | --- | --- | --- |
//! | [`Vec<u8, S>`](Vec) / [`VecMut<u8, S>`](VecMut) | `Bytes` | `Value::Binary` |
//! | [`Utf8Vec<S>`](Utf8Vec) / [`Utf8VecMut<S>`](Utf8VecMut) | `String` | `Value::String` |
//!
//! Byte handles register under the `Bytes` scalar (`"Binary data of any length."`, matching
//! `smol-bytes`) and accept only `Value::Binary`. UTF-8 handles reuse GraphQL's built-in `String`
//! scalar (never redeclared in exported SDL) and accept only `Value::String`.
//!
//! Argument parsing resolves on each field's concrete Rust handle type (`InputType::parse` ->
//! `ScalarType::parse`), so a payload exceeding a bounded budget's capacity returns a GraphQL
//! `InputValueError` carrying [`TryPutError`] without panicking.
//!
//! ## Zero-copy and inline allocation behavior
//!
//! - [`Vec<u8, S>`](Vec): empty and short values up to [`Vec::INLINE_CAPACITY`] are stored inline
//!   without retaining the incoming `bytes::Bytes` buffer (empty values allocate nothing in either
//!   direction). With shared ownership enabled on handles of three machine words or more, `parse`
//!   adopts longer incoming `bytes::Bytes` buffers without copying, as [`Vec::try_from_owner`]
//!   adopts an owner, and `to_value` shares static borrows via `bytes::Bytes::from_static` and heap
//!   windows via `bytes::Bytes::from_owner`. A window on a `bytes::Bytes` that `parse` adopted goes
//!   out as a slice of that `bytes::Bytes`, so a value that is parsed and output again and again
//!   nests no owner. Inline handles copy at most [`Vec::INLINE_CAPACITY`] bytes on output.
//! - [`VecMut<u8, S>`](VecMut): `parse` stores short inputs inline without keeping the incoming
//!   heap buffer, and converts longer inputs into a heap window via `std::vec::Vec::from` on
//!   growable budgets.
//! - [`Utf8Vec<S>`](Utf8Vec) and [`Utf8VecMut<S>`](Utf8VecMut): `parse` copies strings up to
//!   `INLINE_CAPACITY` inline (releasing the incoming `String` buffer) and moves longer `String`
//!   allocations directly into shared or mutable heap storage where supported.
//!
//! ## Minimum Supported Rust Version
//!
//! Enabling the `async-graphql` feature requires Rust 1.89 (the MSRV of `async-graphql` 7.2).

use crate::{InlineSize, TryPutError, Utf8Vec, Utf8VecMut, Vec, VecMut, WritableSize};
use async_graphql::{InputValueError, InputValueResult, Scalar, ScalarType, Value};
use std::string::String;
#[cfg(any(feature = "std", feature = "alloc"))]
use std::vec::Vec as StdVec;

/// Binary data of any length.
#[Scalar(name = "Bytes")]
impl<S: InlineSize> ScalarType for Vec<u8, S> {
  fn parse(value: Value) -> InputValueResult<Self> {
    match value {
      Value::Binary(data) => {
        if let Some(inline) = Self::try_from_slice(&data) {
          return Ok(inline);
        }
        #[cfg(packvec_atomic)]
        let data = match Self::try_from_bytes_owner(data) {
          Ok(shared) => return Ok(shared),
          Err(data) => data,
        };
        Self::try_copy_from_slice(&data).map_err(InputValueError::custom)
      }
      _ => Err(InputValueError::expected_type(value)),
    }
  }

  fn is_valid(value: &Value) -> bool {
    matches!(value, Value::Binary(_))
  }

  fn to_value(&self) -> Value {
    if self.is_empty() {
      return Value::Binary(::bytes::Bytes::new());
    }
    if let Some(slice) = self.as_static_slice() {
      return Value::Binary(::bytes::Bytes::from_static(slice));
    }
    if let Some((stored, range)) = self.foreign_bytes() {
      return Value::Binary(stored.slice(range));
    }
    let bytes = match self.clone().try_into_default() {
      Ok(shared) => ::bytes::Bytes::from_owner(shared),
      Err(inline) => ::bytes::Bytes::copy_from_slice(&inline),
    };
    Value::Binary(bytes)
  }
}

/// Binary data of any length.
#[Scalar(name = "Bytes")]
impl<S> ScalarType for VecMut<u8, S>
where
  S: WritableSize<u8>,
  Self: Send + Sync,
{
  fn parse(value: Value) -> InputValueResult<Self> {
    match value {
      Value::Binary(data) => {
        if data.is_empty() {
          return Ok(Self::new());
        }
        if let Some(inline) = Self::try_from_slice(&data) {
          return Ok(inline);
        }
        let requested = data.len();
        #[cfg(any(feature = "std", feature = "alloc"))]
        if Self::GROWS {
          return Self::try_from_vec(StdVec::from(data)).map_err(|_| {
            InputValueError::custom(TryPutError {
              requested,
              available: Self::INLINE_CAPACITY,
            })
          });
        }
        Err(InputValueError::custom(TryPutError {
          requested,
          available: Self::INLINE_CAPACITY,
        }))
      }
      _ => Err(InputValueError::expected_type(value)),
    }
  }

  fn is_valid(value: &Value) -> bool {
    matches!(value, Value::Binary(_))
  }

  fn to_value(&self) -> Value {
    if self.is_empty() {
      return Value::Binary(::bytes::Bytes::new());
    }
    Value::Binary(::bytes::Bytes::copy_from_slice(self.as_slice()))
  }
}

/// UTF-8 text of any length.
#[Scalar(name = "String")]
impl<S: InlineSize> ScalarType for Utf8Vec<S> {
  fn parse(value: Value) -> InputValueResult<Self> {
    match value {
      Value::String(text) => {
        if text.len() <= Self::INLINE_CAPACITY {
          return Self::try_copy_from_str(&text).map_err(InputValueError::custom);
        }
        let requested = text.len();
        #[cfg(packvec_atomic)]
        if let Ok(shared) = Self::try_from_string(text) {
          return Ok(shared);
        }
        Err(InputValueError::custom(TryPutError {
          requested,
          available: Self::copy_limit(),
        }))
      }
      _ => Err(InputValueError::expected_type(value)),
    }
  }

  fn is_valid(value: &Value) -> bool {
    matches!(value, Value::String(_))
  }

  fn to_value(&self) -> Value {
    Value::String(String::from(self.as_str()))
  }
}

/// UTF-8 text of any length.
#[Scalar(name = "String")]
impl<S> ScalarType for Utf8VecMut<S>
where
  S: WritableSize<u8>,
  Self: Send + Sync,
{
  fn parse(value: Value) -> InputValueResult<Self> {
    match value {
      Value::String(text) => {
        if text.len() <= Self::INLINE_CAPACITY {
          return Self::try_copy_from_str(&text).map_err(InputValueError::custom);
        }
        let requested = text.len();
        #[cfg(any(feature = "std", feature = "alloc"))]
        if let Ok(heap) = Self::try_from_string(text) {
          return Ok(heap);
        }
        Err(InputValueError::custom(TryPutError {
          requested,
          available: Self::INLINE_CAPACITY,
        }))
      }
      _ => Err(InputValueError::expected_type(value)),
    }
  }

  fn is_valid(value: &Value) -> bool {
    matches!(value, Value::String(_))
  }

  fn to_value(&self) -> Value {
    Value::String(String::from(self.as_str()))
  }
}
