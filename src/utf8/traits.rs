use core::{fmt, ops::RangeBounds};

#[cfg(packvec_atomic)]
use super::bytes::Utf8Vec;
use super::{
  bytes::{Utf8Bytes, Utf8BytesN},
  bytes_mut::Utf8BytesMut,
};
use crate::{
  AssocInlineSize, TryPutError, WritableSize,
  error::{Utf8FormatError, Utf8IndexError},
};

mod sealed {
  pub trait Sealed {}
}

/// Common operations for immutable and mutable UTF-8 validated buffer types.
///
/// Implemented by [`Utf8Vec`](crate::Utf8Vec) (including [`Utf8Bytes`]) and
/// [`Utf8VecMut`](crate::Utf8VecMut) (including [`Utf8BytesMut`]). The trait is sealed and cannot
/// be implemented outside this crate.
pub trait Utf8Buf: sealed::Sealed + AsRef<str> + Sized {
  /// Returns the contents as a string slice.
  #[inline]
  fn as_str(&self) -> &str {
    self.as_ref()
  }

  /// Returns the length of the buffer in bytes.
  #[inline]
  fn len(&self) -> usize {
    self.as_str().len()
  }

  /// Returns `true` if the buffer has a length of zero.
  #[inline]
  fn is_empty(&self) -> bool {
    self.len() == 0
  }

  /// Splits the buffer at `at`, returning the prefix `[0..at)` and retaining `[at..)`.
  ///
  /// # Panics
  ///
  /// Panics if `at` exceeds [`Self::len`] or does not lie on a UTF-8 character boundary.
  /// [`Self::try_split_to`] returns an error instead.
  #[must_use = "consider advancing or slicing if the prefix is not needed"]
  #[track_caller]
  fn split_to(&mut self, at: usize) -> Self {
    match self.try_split_to(at) {
      Ok(prefix) => prefix,
      Err(error) => super::panic_utf8_index(error),
    }
  }

  /// Splits the buffer at `at` as [`Self::split_to`] does, returning the prefix or an error.
  ///
  /// # Errors
  ///
  /// Returns [`Utf8IndexError`] if `at` is out of bounds or not on a character boundary, leaving
  /// `self` unchanged.
  fn try_split_to(&mut self, at: usize) -> Result<Self, Utf8IndexError>;

  /// Splits the buffer at `at`, returning the suffix `[at..)` and retaining `[0..at)`.
  ///
  /// # Panics
  ///
  /// Panics if `at` exceeds [`Self::len`] or does not lie on a UTF-8 character boundary.
  /// [`Self::try_split_off`] returns an error instead.
  #[must_use = "consider truncate if the suffix is not needed"]
  #[track_caller]
  fn split_off(&mut self, at: usize) -> Self {
    match self.try_split_off(at) {
      Ok(suffix) => suffix,
      Err(error) => super::panic_utf8_index(error),
    }
  }

  /// Splits the buffer at `at` as [`Self::split_off`] does, returning the suffix or an error.
  ///
  /// # Errors
  ///
  /// Returns [`Utf8IndexError`] if `at` is out of bounds or not on a character boundary, leaving
  /// `self` unchanged.
  fn try_split_off(&mut self, at: usize) -> Result<Self, Utf8IndexError>;

  /// Returns a sub-slice over `range`.
  ///
  /// # Panics
  ///
  /// Panics if `range` is out of bounds or its endpoints do not lie on UTF-8 character boundaries.
  /// [`Self::try_slice`] returns an error instead.
  #[track_caller]
  fn slice(&self, range: impl RangeBounds<usize>) -> Self {
    match self.try_slice(range) {
      Ok(slice) => slice,
      Err(error) => super::panic_utf8_index(error),
    }
  }

  /// Returns a sub-slice over `range`, or an error where [`Self::slice`] panics.
  ///
  /// # Errors
  ///
  /// Returns [`Utf8IndexError`] if `range` is invalid or not on UTF-8 character boundaries.
  fn try_slice(&self, range: impl RangeBounds<usize>) -> Result<Self, Utf8IndexError>;
}

/// Common operations for mutable UTF-8 validated buffer types.
///
/// Implemented by [`Utf8VecMut`](crate::Utf8VecMut) (including [`Utf8BytesMut`]). The trait is
/// sealed and cannot be implemented outside this crate.
pub trait Utf8BufMut: Utf8Buf + AsMut<str> {
  /// The error returned when an append fails due to capacity or allocation limits.
  type CapacityError: core::error::Error;

  /// Returns the contents as a mutable string slice.
  #[inline]
  fn as_mut_str(&mut self) -> &mut str {
    self.as_mut()
  }

  /// Truncates the buffer to `new_len` bytes if `new_len < self.len()`.
  ///
  /// # Panics
  ///
  /// Panics if `new_len` is less than `self.len()` and does not lie on a UTF-8 character boundary.
  /// [`Self::try_truncate`] returns an error instead.
  #[track_caller]
  fn truncate(&mut self, new_len: usize) {
    if let Err(error) = self.try_truncate(new_len) {
      super::panic_utf8_index(error);
    }
  }

  /// Truncates the buffer at a UTF-8 character boundary.
  ///
  /// A length at or beyond [`Self::len`] is a no-op. On error, `self` is unchanged.
  ///
  /// # Errors
  ///
  /// Returns [`Utf8IndexError::InvalidCharBoundary`] if `new_len < self.len()` and `new_len` is
  /// not a UTF-8 character boundary.
  fn try_truncate(&mut self, new_len: usize) -> Result<(), Utf8IndexError>;

  /// Appends a character to the buffer, or returns an error on capacity/allocation failure.
  ///
  /// On error, `self` is unchanged.
  fn try_push(&mut self, ch: char) -> Result<(), Self::CapacityError>;

  /// Appends a string slice to the buffer, or returns an error on capacity/allocation failure.
  ///
  /// On error, `self` is unchanged.
  fn try_push_str(&mut self, s: &str) -> Result<(), Self::CapacityError>;

  /// Appends a character to the buffer.
  ///
  /// # Panics
  ///
  /// Panics if the buffer cannot reserve space for `ch`. [`Self::try_push`] returns an error
  /// instead.
  #[track_caller]
  fn push(&mut self, ch: char) {
    if let Err(error) = self.try_push(ch) {
      panic!("UTF-8 buffer capacity exceeded: {error}");
    }
  }

  /// Appends a string slice to the buffer.
  ///
  /// # Panics
  ///
  /// Panics if the buffer cannot reserve space for `s`. [`Self::try_push_str`] returns an error
  /// instead.
  #[track_caller]
  fn push_str(&mut self, s: &str) {
    if let Err(error) = self.try_push_str(s) {
      panic!("UTF-8 buffer capacity exceeded: {error}");
    }
  }

  /// Clears the buffer, removing all contents while retaining capacity.
  fn clear(&mut self);
}

pub(super) trait SealUtf8Buf: sealed::Sealed {}

impl<T: sealed::Sealed> SealUtf8Buf for T {}

pub(super) use sealed::Sealed;

/// Converts a value implementing [`fmt::Display`] into [`Utf8Bytes`] or [`Utf8BytesN`].
///
/// Works in every feature set, including without an allocator when the formatted output fits inline.
///
/// # Examples
///
/// ```
/// use packvec::ToUtf8Bytes;
///
/// assert_eq!(42.to_utf8bytes().as_str(), "42");
/// ```
pub trait ToUtf8Bytes {
  /// Formats `self` into [`Utf8Bytes`].
  ///
  /// # Panics
  ///
  /// Panics if the [`fmt::Display`] implementation returns an error or the formatted output cannot
  /// fit in [`Utf8Bytes`] on the active feature set. [`Self::try_to_utf8bytes`] returns an error
  /// instead.
  #[must_use = "this returns a new Utf8Bytes without modifying the original"]
  fn to_utf8bytes(&self) -> Utf8Bytes;

  /// Attempts to format `self` into [`Utf8Bytes`].
  ///
  /// # Errors
  ///
  /// Returns [`Utf8FormatError::Formatter`] if [`fmt::Display`] fails, or
  /// [`Utf8FormatError::Capacity`] if the output cannot fit or allocate.
  fn try_to_utf8bytes(&self) -> Result<Utf8Bytes, Utf8FormatError>;

  /// Formats `self` into [`Utf8BytesN<N>`].
  ///
  /// # Panics
  ///
  /// Panics if the [`fmt::Display`] implementation returns an error or the output cannot fit in
  /// [`Utf8BytesN<N>`]. [`Self::try_to_utf8bytes_n`] returns an error instead.
  #[must_use = "this returns a new Utf8BytesN without modifying the original"]
  fn to_utf8bytes_n<const N: usize>(&self) -> Utf8BytesN<N>
  where
    [u8; N]: AssocInlineSize,
    <[u8; N] as AssocInlineSize>::Size: WritableSize<u8>;

  /// Attempts to format `self` into [`Utf8BytesN<N>`].
  ///
  /// # Errors
  ///
  /// Returns [`Utf8FormatError`] on formatting, capacity, or freeze failure.
  fn try_to_utf8bytes_n<const N: usize>(&self) -> Result<Utf8BytesN<N>, Utf8FormatError>
  where
    [u8; N]: AssocInlineSize,
    <[u8; N] as AssocInlineSize>::Size: WritableSize<u8>;
}

impl<T: fmt::Display + ?Sized> ToUtf8Bytes for T {
  #[track_caller]
  fn to_utf8bytes(&self) -> Utf8Bytes {
    match self.try_to_utf8bytes() {
      Ok(bytes) => bytes,
      Err(error) => panic!("to_utf8bytes failed: {error}"),
    }
  }

  fn try_to_utf8bytes(&self) -> Result<Utf8Bytes, Utf8FormatError> {
    let mut buf = Utf8BytesMut::new();
    buf.try_write_fmt(format_args!("{self}"))?;
    buf.try_freeze().map_err(|left| {
      TryPutError {
        requested: left.len(),
        available: Utf8Bytes::copy_limit(),
      }
      .into()
    })
  }

  #[track_caller]
  fn to_utf8bytes_n<const N: usize>(&self) -> Utf8BytesN<N>
  where
    [u8; N]: AssocInlineSize,
    <[u8; N] as AssocInlineSize>::Size: WritableSize<u8>,
  {
    match self.try_to_utf8bytes_n::<N>() {
      Ok(bytes) => bytes,
      Err(error) => panic!("to_utf8bytes_n failed: {error}"),
    }
  }

  fn try_to_utf8bytes_n<const N: usize>(&self) -> Result<Utf8BytesN<N>, Utf8FormatError>
  where
    [u8; N]: AssocInlineSize,
    <[u8; N] as AssocInlineSize>::Size: WritableSize<u8>,
  {
    let mut buf = super::bytes_mut::Utf8VecMut::<<[u8; N] as AssocInlineSize>::Size>::new();
    buf.try_write_fmt(format_args!("{self}"))?;
    buf.try_freeze().map_err(|left| {
      TryPutError {
        requested: left.len(),
        available: Utf8BytesN::<N>::copy_limit(),
      }
      .into()
    })
  }
}

/// Extension methods on [`prim@str`] producing [`Utf8Bytes`].
///
/// This trait is sealed and implemented only for [`prim@str`].
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
pub trait StrExt: str_sealed::Sealed {
  /// Returns the lowercase equivalent as [`Utf8Bytes`].
  ///
  /// # Panics
  ///
  /// Panics if the result exceeds [`Utf8Bytes::INLINE_CAPACITY`] on targets without shared
  /// ownership. [`Self::try_to_lowercase_utf8bytes`] returns an error instead.
  #[must_use = "this returns a new Utf8Bytes without modifying the original"]
  fn to_lowercase_utf8bytes(&self) -> Utf8Bytes;

  /// Attempts to return the lowercase equivalent as [`Utf8Bytes`].
  ///
  /// # Errors
  ///
  /// Returns [`TryPutError`] if the result does not fit in [`Utf8Bytes`].
  fn try_to_lowercase_utf8bytes(&self) -> Result<Utf8Bytes, TryPutError>;

  /// Returns the uppercase equivalent as [`Utf8Bytes`].
  ///
  /// # Panics
  ///
  /// Panics if the result exceeds [`Utf8Bytes::INLINE_CAPACITY`] on targets without shared
  /// ownership. [`Self::try_to_uppercase_utf8bytes`] returns an error instead.
  #[must_use = "this returns a new Utf8Bytes without modifying the original"]
  fn to_uppercase_utf8bytes(&self) -> Utf8Bytes;

  /// Attempts to return the uppercase equivalent as [`Utf8Bytes`].
  ///
  /// # Errors
  ///
  /// Returns [`TryPutError`] if the result does not fit in [`Utf8Bytes`].
  fn try_to_uppercase_utf8bytes(&self) -> Result<Utf8Bytes, TryPutError>;

  /// Returns the ASCII lowercase equivalent as [`Utf8Bytes`].
  ///
  /// # Panics
  ///
  /// Panics if the result exceeds [`Utf8Bytes::INLINE_CAPACITY`] on targets without shared
  /// ownership. [`Self::try_to_ascii_lowercase_utf8bytes`] returns an error instead.
  #[must_use = "this returns a new Utf8Bytes without modifying the original"]
  fn to_ascii_lowercase_utf8bytes(&self) -> Utf8Bytes;

  /// Attempts to return the ASCII lowercase equivalent as [`Utf8Bytes`].
  ///
  /// # Errors
  ///
  /// Returns [`TryPutError`] if the result does not fit in [`Utf8Bytes`].
  fn try_to_ascii_lowercase_utf8bytes(&self) -> Result<Utf8Bytes, TryPutError>;

  /// Returns the ASCII uppercase equivalent as [`Utf8Bytes`].
  ///
  /// # Panics
  ///
  /// Panics if the result exceeds [`Utf8Bytes::INLINE_CAPACITY`] on targets without shared
  /// ownership. [`Self::try_to_ascii_uppercase_utf8bytes`] returns an error instead.
  #[must_use = "this returns a new Utf8Bytes without modifying the original"]
  fn to_ascii_uppercase_utf8bytes(&self) -> Utf8Bytes;

  /// Attempts to return the ASCII uppercase equivalent as [`Utf8Bytes`].
  ///
  /// # Errors
  ///
  /// Returns [`TryPutError`] if the result does not fit in [`Utf8Bytes`].
  fn try_to_ascii_uppercase_utf8bytes(&self) -> Result<Utf8Bytes, TryPutError>;

  /// Replaces every match of `from` with `to`, returning [`Utf8Bytes`].
  ///
  /// # Panics
  ///
  /// Panics if the result exceeds [`Utf8Bytes::INLINE_CAPACITY`] on targets without shared
  /// ownership. [`Self::try_replace_utf8bytes`] returns an error instead.
  #[must_use = "this returns a new Utf8Bytes without modifying the original"]
  fn replace_utf8bytes(&self, from: &str, to: &str) -> Utf8Bytes;

  /// Attempts to replace every match of `from` with `to`, returning [`Utf8Bytes`].
  ///
  /// # Errors
  ///
  /// Returns [`TryPutError`] if the result does not fit in [`Utf8Bytes`].
  fn try_replace_utf8bytes(&self, from: &str, to: &str) -> Result<Utf8Bytes, TryPutError>;

  /// Replaces at most `count` matches of `from` with `to`, returning [`Utf8Bytes`].
  ///
  /// # Panics
  ///
  /// Panics if the result exceeds [`Utf8Bytes::INLINE_CAPACITY`] on targets without shared
  /// ownership. [`Self::try_replacen_utf8bytes`] returns an error instead.
  #[must_use = "this returns a new Utf8Bytes without modifying the original"]
  fn replacen_utf8bytes(&self, from: &str, to: &str, count: usize) -> Utf8Bytes;

  /// Attempts to replace at most `count` matches of `from` with `to`, returning [`Utf8Bytes`].
  ///
  /// # Errors
  ///
  /// Returns [`TryPutError`] if the result does not fit in [`Utf8Bytes`].
  fn try_replacen_utf8bytes(
    &self,
    from: &str,
    to: &str,
    count: usize,
  ) -> Result<Utf8Bytes, TryPutError>;
}

#[cfg(any(feature = "std", feature = "alloc"))]
fn string_to_utf8_bytes(s: std::string::String) -> Result<Utf8Bytes, TryPutError> {
  if s.len() <= Utf8Bytes::INLINE_CAPACITY {
    return Utf8Bytes::try_copy_from_str(&s);
  }
  #[cfg(packvec_atomic)]
  {
    Ok(Utf8Vec::from(s))
  }
  #[cfg(not(packvec_atomic))]
  {
    Err(TryPutError {
      requested: s.len(),
      available: Utf8Bytes::INLINE_CAPACITY,
    })
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl StrExt for str {
  #[inline]
  #[track_caller]
  fn to_lowercase_utf8bytes(&self) -> Utf8Bytes {
    self.try_to_lowercase_utf8bytes().unwrap()
  }

  #[inline]
  fn try_to_lowercase_utf8bytes(&self) -> Result<Utf8Bytes, TryPutError> {
    string_to_utf8_bytes(self.to_lowercase())
  }

  #[inline]
  #[track_caller]
  fn to_uppercase_utf8bytes(&self) -> Utf8Bytes {
    self.try_to_uppercase_utf8bytes().unwrap()
  }

  #[inline]
  fn try_to_uppercase_utf8bytes(&self) -> Result<Utf8Bytes, TryPutError> {
    string_to_utf8_bytes(self.to_uppercase())
  }

  #[inline]
  #[track_caller]
  fn to_ascii_lowercase_utf8bytes(&self) -> Utf8Bytes {
    self.try_to_ascii_lowercase_utf8bytes().unwrap()
  }

  #[inline]
  fn try_to_ascii_lowercase_utf8bytes(&self) -> Result<Utf8Bytes, TryPutError> {
    string_to_utf8_bytes(self.to_ascii_lowercase())
  }

  #[inline]
  #[track_caller]
  fn to_ascii_uppercase_utf8bytes(&self) -> Utf8Bytes {
    self.try_to_ascii_uppercase_utf8bytes().unwrap()
  }

  #[inline]
  fn try_to_ascii_uppercase_utf8bytes(&self) -> Result<Utf8Bytes, TryPutError> {
    string_to_utf8_bytes(self.to_ascii_uppercase())
  }

  #[inline]
  #[track_caller]
  fn replace_utf8bytes(&self, from: &str, to: &str) -> Utf8Bytes {
    self.try_replace_utf8bytes(from, to).unwrap()
  }

  #[inline]
  fn try_replace_utf8bytes(&self, from: &str, to: &str) -> Result<Utf8Bytes, TryPutError> {
    string_to_utf8_bytes(self.replace(from, to))
  }

  #[inline]
  #[track_caller]
  fn replacen_utf8bytes(&self, from: &str, to: &str, count: usize) -> Utf8Bytes {
    self.try_replacen_utf8bytes(from, to, count).unwrap()
  }

  #[inline]
  fn try_replacen_utf8bytes(
    &self,
    from: &str,
    to: &str,
    count: usize,
  ) -> Result<Utf8Bytes, TryPutError> {
    string_to_utf8_bytes(self.replacen(from, to, count))
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
mod str_sealed {
  pub trait Sealed {}
  impl Sealed for str {}
}

/// Formats arguments into [`Utf8Bytes`](crate::Utf8Bytes).
///
/// # Panics
///
/// Panics if formatting fails, or if the formatted string cannot fit into [`Utf8Bytes`] on the
/// active feature set.
///
/// # Examples
///
/// ```
/// use packvec::{format_utf8bytes, Utf8Bytes};
///
/// let name = "Ada";
/// let greeting: Utf8Bytes = format_utf8bytes!("hello, {name}!");
/// assert_eq!(greeting.as_str(), "hello, Ada!");
/// ```
#[macro_export]
macro_rules! format_utf8bytes {
  ($($tt:tt)*) => {{
    let mut value = $crate::Utf8BytesMut::new();
    ::core::fmt::Write::write_fmt(&mut value, ::core::format_args!($($tt)*))
      .expect("a formatting trait implementation returned an error");
    value.freeze()
  }};
}
