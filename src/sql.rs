//! [`sqlx`](https://docs.rs/sqlx) `Type`, `Encode`, and `Decode` bindings for the byte and UTF-8
//! handles across every budget.
//!
//! ## Shape
//!
//! Each handle family delegates to the borrowed slice type that every database backend already
//! supports: `[u8]` and `&[u8]` for [`Vec`], [`VecMut`], and (with `alloc` or `std`) `LocalVec`,
//! and `str` and `&str` for [`Utf8Vec`] and [`Utf8VecMut`]. Any `sqlx` driver supporting those
//! primitives (including PostgreSQL, MySQL, SQLite, and `sqlx::Any`) works without enabling
//! driver-specific features on this crate.
//!
//! Decoding borrows directly from the row (`&'r [u8]` or `&'r str`), copying straight into inline
//! storage without allocating when the column fits [`Vec::INLINE_CAPACITY`], and performing a
//! single copy into shared, mutable heap, or `Rc` storage when the column exceeds inline capacity.
//! When a column exceeds what a bounded budget can hold, `Decode::decode` returns the capacity
//! error (`TryPutError` or `TryReserveError`) as a `BoxDynError` without panicking.
//!
//! Only `Encode::encode_by_ref` is implemented (`encode` uses its default delegation): encoding
//! from a borrowed slice writes directly into the driver's argument buffer with a single copy on
//! every backend.
//!
//! ## PostgreSQL and SQLite driver notes
//!
//! - **PostgreSQL prepared queries for byte columns:** `sqlx-postgres` decodes `&[u8]` only from
//!   binary-format `BYTEA` values (prepared statements, which `query`, `query_as`, and `query!`
//!   always use). Simple unprepared text-protocol queries (`raw_sql`) send `BYTEA` as
//!   `\x`-prefixed hex text and must decode to `std::vec::Vec<u8>` first before converting. UTF-8
//!   text handles (`&str`) decode under both protocols.
//! - **SQLite borrowed value handles:** `SqliteValueRef` marks a value handle as borrowed after
//!   lending `&[u8]` or `&str`; each column in a row has its own handle and is decoded once.

use crate::{InlineSize, Utf8Vec, Utf8VecMut, Vec, VecMut, WritableSize};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::{
  LocalVec, TryPutError,
  layout::{class, local::MAX_RC_BYTES},
};
use sqlx::{Database, Decode, Encode, Type, encode::IsNull, error::BoxDynError};
#[cfg(any(feature = "std", feature = "alloc"))]
use std::rc::Rc;

/// Maps [`Vec<u8, S>`](Vec) to the database driver's `[u8]` SQL type.
#[cfg_attr(docsrs, doc(cfg(feature = "sqlx")))]
impl<DB, S: InlineSize> Type<DB> for Vec<u8, S>
where
  DB: Database,
  [u8]: Type<DB>,
{
  fn type_info() -> DB::TypeInfo {
    <&[u8] as Type<DB>>::type_info()
  }

  fn compatible(ty: &DB::TypeInfo) -> bool {
    <&[u8] as Type<DB>>::compatible(ty)
  }
}

/// Encodes [`Vec<u8, S>`](Vec) by borrowing its visible byte slice.
#[cfg_attr(docsrs, doc(cfg(feature = "sqlx")))]
impl<DB, S: InlineSize> Encode<'_, DB> for Vec<u8, S>
where
  DB: Database,
  for<'a> &'a [u8]: Encode<'a, DB>,
{
  fn encode_by_ref(&self, buf: &mut DB::ArgumentBuffer) -> Result<IsNull, BoxDynError> {
    <&[u8] as Encode<'_, DB>>::encode(self.as_slice(), buf)
  }

  fn size_hint(&self) -> usize {
    self.len()
  }
}

/// Decodes [`Vec<u8, S>`](Vec) from a borrowed `&'r [u8]` row slice without an intermediate
/// `std::vec::Vec<u8>` allocation.
///
/// Columns fitting [`Vec::INLINE_CAPACITY`] are copied inline with zero heap allocations. Columns
/// exceeding the budget's copy limit return `TryPutError` boxed in `BoxDynError`; allocation
/// failure returns `TryReserveError`.
#[cfg_attr(docsrs, doc(cfg(feature = "sqlx")))]
impl<'r, DB, S: InlineSize> Decode<'r, DB> for Vec<u8, S>
where
  DB: Database,
  &'r [u8]: Decode<'r, DB>,
{
  fn decode(value: DB::ValueRef<'r>) -> Result<Self, BoxDynError> {
    let bytes = <&'r [u8] as Decode<'r, DB>>::decode(value)?;
    Self::try_copy_from_slice_in(bytes, crate::DEFAULT_ALLOC).map_err(|error| match error {
      crate::TryReserveError::Bounded(put) => put.into(),
      other => other.into(),
    })
  }
}

/// Maps [`VecMut<u8, S>`](VecMut) to the database driver's `[u8]` SQL type.
#[cfg_attr(docsrs, doc(cfg(feature = "sqlx")))]
impl<DB, S: InlineSize> Type<DB> for VecMut<u8, S>
where
  DB: Database,
  [u8]: Type<DB>,
{
  fn type_info() -> DB::TypeInfo {
    <&[u8] as Type<DB>>::type_info()
  }

  fn compatible(ty: &DB::TypeInfo) -> bool {
    <&[u8] as Type<DB>>::compatible(ty)
  }
}

/// Encodes [`VecMut<u8, S>`](VecMut) by borrowing its visible byte slice.
#[cfg_attr(docsrs, doc(cfg(feature = "sqlx")))]
impl<DB, S: InlineSize> Encode<'_, DB> for VecMut<u8, S>
where
  DB: Database,
  for<'a> &'a [u8]: Encode<'a, DB>,
{
  fn encode_by_ref(&self, buf: &mut DB::ArgumentBuffer) -> Result<IsNull, BoxDynError> {
    <&[u8] as Encode<'_, DB>>::encode(self.as_slice(), buf)
  }

  fn size_hint(&self) -> usize {
    self.len()
  }
}

/// Decodes [`VecMut<u8, S>`](VecMut) from a borrowed `&'r [u8]` row slice, storing short columns
/// inline and growing onto the heap where supported.
#[cfg_attr(docsrs, doc(cfg(feature = "sqlx")))]
impl<'r, DB, S: WritableSize<u8>> Decode<'r, DB> for VecMut<u8, S>
where
  DB: Database,
  &'r [u8]: Decode<'r, DB>,
{
  fn decode(value: DB::ValueRef<'r>) -> Result<Self, BoxDynError> {
    let bytes = <&'r [u8] as Decode<'r, DB>>::decode(value)?;
    Self::try_copy_from_slice(bytes).map_err(Into::into)
  }
}

/// Maps [`LocalVec<u8, S>`](LocalVec) to the database driver's `[u8]` SQL type.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(
  docsrs,
  doc(cfg(all(feature = "sqlx", any(feature = "std", feature = "alloc"))))
)]
impl<DB, S: InlineSize> Type<DB> for LocalVec<u8, S>
where
  DB: Database,
  [u8]: Type<DB>,
{
  fn type_info() -> DB::TypeInfo {
    <&[u8] as Type<DB>>::type_info()
  }

  fn compatible(ty: &DB::TypeInfo) -> bool {
    <&[u8] as Type<DB>>::compatible(ty)
  }
}

/// Encodes [`LocalVec<u8, S>`](LocalVec) by borrowing its visible byte slice.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(
  docsrs,
  doc(cfg(all(feature = "sqlx", any(feature = "std", feature = "alloc"))))
)]
impl<DB, S: InlineSize> Encode<'_, DB> for LocalVec<u8, S>
where
  DB: Database,
  for<'a> &'a [u8]: Encode<'a, DB>,
{
  fn encode_by_ref(&self, buf: &mut DB::ArgumentBuffer) -> Result<IsNull, BoxDynError> {
    <&[u8] as Encode<'_, DB>>::encode(self.as_slice(), buf)
  }

  fn size_hint(&self) -> usize {
    self.len()
  }
}

/// Decodes [`LocalVec<u8, S>`](LocalVec) from a borrowed `&'r [u8]` row slice into a new `Rc` on
/// budgets of three machine words or more.
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(
  docsrs,
  doc(cfg(all(feature = "sqlx", any(feature = "std", feature = "alloc"))))
)]
impl<'r, DB, S: InlineSize + class::External> Decode<'r, DB> for LocalVec<u8, S>
where
  DB: Database,
  &'r [u8]: Decode<'r, DB>,
{
  fn decode(value: DB::ValueRef<'r>) -> Result<Self, BoxDynError> {
    let bytes = <&'r [u8] as Decode<'r, DB>>::decode(value)?;
    if bytes.len() > MAX_RC_BYTES {
      return Err(TryPutError::new(bytes.len(), MAX_RC_BYTES).into());
    }
    Self::try_from_rc(Rc::from(bytes)).map_err(|rc| TryPutError::new(rc.len(), MAX_RC_BYTES).into())
  }
}

/// Maps [`Utf8Vec<S>`](Utf8Vec) to the database driver's `str` SQL type.
#[cfg_attr(docsrs, doc(cfg(feature = "sqlx")))]
impl<DB, S: InlineSize> Type<DB> for Utf8Vec<S>
where
  DB: Database,
  str: Type<DB>,
{
  fn type_info() -> DB::TypeInfo {
    <&str as Type<DB>>::type_info()
  }

  fn compatible(ty: &DB::TypeInfo) -> bool {
    <&str as Type<DB>>::compatible(ty)
  }
}

/// Encodes [`Utf8Vec<S>`](Utf8Vec) by borrowing its UTF-8 string slice.
#[cfg_attr(docsrs, doc(cfg(feature = "sqlx")))]
impl<DB, S: InlineSize> Encode<'_, DB> for Utf8Vec<S>
where
  DB: Database,
  for<'a> &'a str: Encode<'a, DB>,
{
  fn encode_by_ref(&self, buf: &mut DB::ArgumentBuffer) -> Result<IsNull, BoxDynError> {
    <&str as Encode<'_, DB>>::encode(self.as_str(), buf)
  }

  fn size_hint(&self) -> usize {
    self.len()
  }
}

/// Decodes [`Utf8Vec<S>`](Utf8Vec) from a driver-validated `&'r str` row slice without an
/// intermediate `String` allocation.
#[cfg_attr(docsrs, doc(cfg(feature = "sqlx")))]
impl<'r, DB, S: InlineSize> Decode<'r, DB> for Utf8Vec<S>
where
  DB: Database,
  &'r str: Decode<'r, DB>,
{
  fn decode(value: DB::ValueRef<'r>) -> Result<Self, BoxDynError> {
    let text = <&'r str as Decode<'r, DB>>::decode(value)?;
    Self::try_copy_from_str_in(text, crate::DEFAULT_ALLOC).map_err(|error| match error {
      crate::TryReserveError::Bounded(put) => put.into(),
      other => other.into(),
    })
  }
}

/// Maps [`Utf8VecMut<S>`](Utf8VecMut) to the database driver's `str` SQL type.
#[cfg_attr(docsrs, doc(cfg(feature = "sqlx")))]
impl<DB, S: InlineSize> Type<DB> for Utf8VecMut<S>
where
  DB: Database,
  str: Type<DB>,
{
  fn type_info() -> DB::TypeInfo {
    <&str as Type<DB>>::type_info()
  }

  fn compatible(ty: &DB::TypeInfo) -> bool {
    <&str as Type<DB>>::compatible(ty)
  }
}

/// Encodes [`Utf8VecMut<S>`](Utf8VecMut) by borrowing its UTF-8 string slice.
#[cfg_attr(docsrs, doc(cfg(feature = "sqlx")))]
impl<DB, S: InlineSize> Encode<'_, DB> for Utf8VecMut<S>
where
  DB: Database,
  for<'a> &'a str: Encode<'a, DB>,
{
  fn encode_by_ref(&self, buf: &mut DB::ArgumentBuffer) -> Result<IsNull, BoxDynError> {
    <&str as Encode<'_, DB>>::encode(self.as_str(), buf)
  }

  fn size_hint(&self) -> usize {
    self.len()
  }
}

/// Decodes [`Utf8VecMut<S>`](Utf8VecMut) from a driver-validated `&'r str` row slice, storing short
/// strings inline and growing onto the heap where supported.
#[cfg_attr(docsrs, doc(cfg(feature = "sqlx")))]
impl<'r, DB, S: WritableSize<u8>> Decode<'r, DB> for Utf8VecMut<S>
where
  DB: Database,
  &'r str: Decode<'r, DB>,
{
  fn decode(value: DB::ValueRef<'r>) -> Result<Self, BoxDynError> {
    let text = <&'r str as Decode<'r, DB>>::decode(value)?;
    Self::try_copy_from_str(text).map_err(Into::into)
  }
}
