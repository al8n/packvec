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
//! - [`Vec<u8, S>`](Vec): empty values allocate nothing in either direction. With shared ownership
//!   enabled on handles of three machine words or more, `parse` adopts the incoming `bytes::Bytes`
//!   without copying via [`Vec::try_from_owner`], and `to_value` shares static borrows via
//!   `bytes::Bytes::from_static` and heap windows via `bytes::Bytes::from_owner`. Inline handles
//!   copy at most [`Vec::INLINE_CAPACITY`] bytes on output.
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

// async-graphql is a std crate, which links the standard library in every build.
#[cfg(not(feature = "std"))]
extern crate std;

use crate::{InlineSize, TryPutError, Utf8Vec, Utf8VecMut, Vec, VecMut, WritableSize};
use async_graphql::{
  ContextSelectionSet, InputType, InputValueError, InputValueResult, OutputType, Positioned,
  ScalarType, ServerResult, Value,
  parser::types::Field,
  registry::{MetaType, MetaTypeId, Registry},
};
use std::{borrow::Cow, future::Future, string::String, sync::Arc, vec::Vec as StdVec};

const BYTES_SCALAR: &str = "Bytes";
const BYTES_DESCRIPTION: &str = "Binary data of any length.";

const STRING_SCALAR: &str = "String";
const STRING_DESCRIPTION: &str = "UTF-8 text of any length.";

fn scalar_meta<T: ScalarType + 'static>(name: &'static str, description: &'static str) -> MetaType {
  MetaType::Scalar {
    name: String::from(name),
    description: Some(String::from(description)),
    is_valid: Some(Arc::new(<T as ScalarType>::is_valid)),
    visible: None,
    inaccessible: false,
    tags: StdVec::new(),
    specified_by_url: None,
    directive_invocations: StdVec::new(),
    requires_scopes: StdVec::new(),
  }
}

macro_rules! impl_input_and_output {
  (
    [$($generics:tt)*]
    for $ty:ty
    where [$($bounds:tt)*]
    name = $scalar_name:ident,
    desc = $scalar_desc:ident
  ) => {
    /// Parses and represents this handle as a GraphQL input scalar.
    #[cfg_attr(docsrs, doc(cfg(feature = "async-graphql")))]
    impl<$($generics)*> InputType for $ty
    where
      $($bounds)*
    {
      type RawValueType = Self;

      fn type_name() -> Cow<'static, str> {
        Cow::Borrowed($scalar_name)
      }

      fn create_type_info(registry: &mut Registry) -> String {
        registry.create_input_type::<Self, _>(MetaTypeId::Scalar, |_| {
          scalar_meta::<Self>($scalar_name, $scalar_desc)
        })
      }

      fn parse(value: Option<Value>) -> InputValueResult<Self> {
        <Self as ScalarType>::parse(value.unwrap_or_default())
      }

      fn to_value(&self) -> Value {
        <Self as ScalarType>::to_value(self)
      }

      fn as_raw_value(&self) -> Option<&Self::RawValueType> {
        Some(self)
      }
    }

    /// Resolves and registers this handle as a GraphQL output scalar.
    #[cfg_attr(docsrs, doc(cfg(feature = "async-graphql")))]
    impl<$($generics)*> OutputType for $ty
    where
      $($bounds)*
    {
      fn type_name() -> Cow<'static, str> {
        Cow::Borrowed($scalar_name)
      }

      fn create_type_info(registry: &mut Registry) -> String {
        registry.create_output_type::<Self, _>(MetaTypeId::Scalar, |_| {
          scalar_meta::<Self>($scalar_name, $scalar_desc)
        })
      }

      fn resolve(
        &self,
        _ctx: &ContextSelectionSet<'_>,
        _field: &Positioned<Field>,
      ) -> impl Future<Output = ServerResult<Value>> + Send {
        async move { Ok(<Self as ScalarType>::to_value(self)) }
      }
    }
  };
}

/// Binary data of any length (`Bytes` scalar over `Value::Binary`).
#[cfg_attr(docsrs, doc(cfg(feature = "async-graphql")))]
impl<S: InlineSize> ScalarType for Vec<u8, S> {
  fn parse(value: Value) -> InputValueResult<Self> {
    match value {
      Value::Binary(data) => {
        if data.is_empty() {
          return Ok(Self::new());
        }
        #[cfg(packvec_atomic)]
        let data = match Self::try_from_owner(data) {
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
    let bytes = match self.clone().try_into_default() {
      Ok(shared) => ::bytes::Bytes::from_owner(shared),
      Err(inline) => ::bytes::Bytes::copy_from_slice(&inline),
    };
    Value::Binary(bytes)
  }
}

impl_input_and_output!(
  [S: InlineSize]
  for Vec<u8, S>
  where []
  name = BYTES_SCALAR,
  desc = BYTES_DESCRIPTION
);

/// Binary data of any length (`Bytes` scalar over `Value::Binary`).
#[cfg_attr(docsrs, doc(cfg(feature = "async-graphql")))]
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

impl_input_and_output!(
  [S]
  for VecMut<u8, S>
  where [S: WritableSize<u8>, Self: Send + Sync]
  name = BYTES_SCALAR,
  desc = BYTES_DESCRIPTION
);

/// UTF-8 text of any length (built-in `String` scalar over `Value::String`).
#[cfg_attr(docsrs, doc(cfg(feature = "async-graphql")))]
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

impl_input_and_output!(
  [S: InlineSize]
  for Utf8Vec<S>
  where []
  name = STRING_SCALAR,
  desc = STRING_DESCRIPTION
);

/// UTF-8 text of any length (built-in `String` scalar over `Value::String`).
#[cfg_attr(docsrs, doc(cfg(feature = "async-graphql")))]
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

impl_input_and_output!(
  [S]
  for Utf8VecMut<S>
  where [S: WritableSize<u8>, Self: Send + Sync]
  name = STRING_SCALAR,
  desc = STRING_DESCRIPTION
);
