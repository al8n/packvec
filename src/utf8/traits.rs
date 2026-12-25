use core::{fmt, ops::RangeBounds};

#[cfg(packvec_atomic)]
use super::bytes::Utf8Vec;
use super::{
  bytes::{Utf8Bytes, Utf8BytesN},
  bytes_mut::{self, Utf8BytesMut},
};
use crate::{
  AssocInlineSize, InlineSize, TryPutError, WritableSize,
  error::{Utf8FormatError, Utf8IndexError},
};

pub(super) mod sealed {
  pub trait Sealed {}
}

/// Common operations for immutable and mutable UTF-8 validated buffer types.
///
/// Implemented by [`Utf8Vec`](crate::Utf8Vec) (including [`Utf8Bytes`]) and
/// [`Utf8VecMut`](crate::Utf8VecMut) (including [`Utf8BytesMut`](crate::Utf8BytesMut)). The trait is sealed and cannot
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
/// Implemented by [`Utf8VecMut`](crate::Utf8VecMut) (including [`Utf8BytesMut`](crate::Utf8BytesMut)). The trait is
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
  /// A length at or beyond [`Utf8Buf::len`] is a no-op. On error, `self` is unchanged.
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
  /// Panics if the buffer cannot hold `ch` within its stated limits. [`Self::try_push`] returns an
  /// error instead. A refused allocation aborts, as the collections of std do.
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
  /// Panics if the buffer cannot hold `s` within its stated limits. [`Self::try_push_str`] returns
  /// an error instead. A refused allocation aborts, as the collections of std do.
  #[track_caller]
  fn push_str(&mut self, s: &str) {
    if let Err(error) = self.try_push_str(s) {
      panic!("UTF-8 buffer capacity exceeded: {error}");
    }
  }

  /// Clears the buffer, removing all contents while retaining capacity.
  fn clear(&mut self);
}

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
  /// instead. A refused allocation aborts, as the collections of std do.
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
  /// [`Utf8BytesN<N>`]. [`Self::try_to_utf8bytes_n`] returns an error instead. A refused
  /// allocation aborts, as the collections of std do.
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

// Formats through a buffer's panicking `push_str`, as `String`'s `fmt::Write` appends: a full
// bounded buffer panics with the buffer's own message and a refused allocation aborts, so the only
// `fmt::Error` that reaches the caller is one that a formatting trait implementation returned.
struct PushStr<'a, S: InlineSize>(&'a mut bytes_mut::Utf8VecMut<S>);

impl<S: InlineSize> fmt::Write for PushStr<'_, S> {
  #[inline]
  fn write_str(&mut self, s: &str) -> fmt::Result {
    self.0.push_str(s);
    Ok(())
  }
}

// The panicking forms' formatting: a formatter's error panics, naming the form.
#[track_caller]
fn write_or_panic<S: InlineSize>(
  buf: &mut bytes_mut::Utf8VecMut<S>,
  args: fmt::Arguments<'_>,
  op: &str,
) {
  if fmt::Write::write_fmt(&mut PushStr(buf), args).is_err() {
    format_failed(op);
  }
}

#[cold]
#[inline(never)]
#[track_caller]
fn format_failed(op: &str) -> ! {
  panic!("{op} failed: a formatting trait implementation returned an error")
}

// A freeze that cannot hold the formatted string, which only a build without shared ownership
// meets, past the inline capacity.
#[cold]
#[inline(never)]
#[track_caller]
fn freeze_refused(op: &str, requested: usize, available: usize) -> ! {
  let error = Utf8FormatError::from(TryPutError {
    requested,
    available,
  });
  panic!("{op} failed: {error}")
}

/// Formats arguments for [`format_utf8bytes!`](crate::format_utf8bytes), which cannot name the
/// private adapter it writes through.
#[doc(hidden)]
#[track_caller]
pub fn __format_utf8bytes(args: fmt::Arguments<'_>) -> Utf8Bytes {
  let mut buf = Utf8BytesMut::new();
  write_or_panic(&mut buf, args, "format_utf8bytes!");
  match buf.try_freeze() {
    Ok(bytes) => bytes,
    Err(left) => freeze_refused(
      "format_utf8bytes!",
      left.unfit().len(),
      Utf8Bytes::copy_limit(),
    ),
  }
}

impl<T: fmt::Display + ?Sized> ToUtf8Bytes for T {
  #[track_caller]
  fn to_utf8bytes(&self) -> Utf8Bytes {
    let mut buf = Utf8BytesMut::new();
    write_or_panic(&mut buf, format_args!("{self}"), "to_utf8bytes");
    match buf.try_freeze() {
      Ok(bytes) => bytes,
      Err(left) => freeze_refused("to_utf8bytes", left.unfit().len(), Utf8Bytes::copy_limit()),
    }
  }

  fn try_to_utf8bytes(&self) -> Result<Utf8Bytes, Utf8FormatError> {
    let mut buf = Utf8BytesMut::new();
    buf.try_write_fmt(format_args!("{self}"))?;
    buf.try_freeze().map_err(|left| {
      TryPutError {
        requested: left.unfit().len(),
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
    let mut buf = bytes_mut::Utf8VecMut::<<[u8; N] as AssocInlineSize>::Size>::new();
    write_or_panic(&mut buf, format_args!("{self}"), "to_utf8bytes_n");
    match buf.try_freeze() {
      Ok(bytes) => bytes,
      Err(left) => freeze_refused(
        "to_utf8bytes_n",
        left.unfit().len(),
        Utf8BytesN::<N>::copy_limit(),
      ),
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
        requested: left.unfit().len(),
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
fn ascii_case_utf8_bytes(
  s: &str,
  uppercase: bool,
  fallible: bool,
) -> Result<Utf8Bytes, TryPutError> {
  let out_len = s.len();
  let available = Utf8Bytes::copy_limit();
  if out_len > available {
    return Err(TryPutError {
      requested: out_len,
      available,
    });
  }
  if out_len <= Utf8Bytes::INLINE_CAPACITY {
    let mut inline = Utf8BytesMut::new();
    inline.push_str(s);
    if uppercase {
      inline.as_mut_str().make_ascii_uppercase();
    } else {
      inline.as_mut_str().make_ascii_lowercase();
    }
    return Ok(inline.freeze());
  }
  #[cfg(packvec_atomic)]
  {
    let mut out = std::string::String::new();
    if fallible {
      out.try_reserve_exact(out_len).map_err(|_| TryPutError {
        requested: out_len,
        available,
      })?;
    } else {
      out.reserve_exact(out_len);
    }
    out.push_str(s);
    if uppercase {
      out.make_ascii_uppercase();
    } else {
      out.make_ascii_lowercase();
    }
    Ok(Utf8Vec::from(out))
  }
  #[cfg(not(packvec_atomic))]
  {
    let _ = fallible;
    unreachable!("without shared storage, copy_limit equals INLINE_CAPACITY")
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
fn uppercase_utf8_bytes(s: &str, fallible: bool) -> Result<Utf8Bytes, TryPutError> {
  let available = Utf8Bytes::copy_limit();
  let mut out_len = 0_usize;
  for ch in s.chars().flat_map(char::to_uppercase) {
    let Some(next) = out_len.checked_add(ch.len_utf8()) else {
      return Err(TryPutError {
        requested: usize::MAX,
        available,
      });
    };
    out_len = next;
  }
  if out_len > available {
    return Err(TryPutError {
      requested: out_len,
      available,
    });
  }
  if out_len <= Utf8Bytes::INLINE_CAPACITY {
    let mut inline = Utf8BytesMut::new();
    for ch in s.chars().flat_map(char::to_uppercase) {
      inline.push(ch);
    }
    debug_assert_eq!(inline.len(), out_len);
    return Ok(inline.freeze());
  }
  #[cfg(packvec_atomic)]
  {
    let mut out = std::string::String::new();
    if fallible {
      out.try_reserve_exact(out_len).map_err(|_| TryPutError {
        requested: out_len,
        available,
      })?;
    } else {
      out.reserve_exact(out_len);
    }
    for ch in s.chars().flat_map(char::to_uppercase) {
      out.push(ch);
    }
    debug_assert_eq!(out.len(), out_len);
    Ok(Utf8Vec::from(out))
  }
  #[cfg(not(packvec_atomic))]
  {
    let _ = fallible;
    unreachable!("without shared storage, copy_limit equals INLINE_CAPACITY")
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
fn lowercase_utf8_bytes(s: &str, fallible: bool) -> Result<Utf8Bytes, TryPutError> {
  let available = Utf8Bytes::copy_limit();
  let mut out_len = 0_usize;
  let mut has_sigma = false;
  for ch in s.chars() {
    if ch == 'Σ' {
      has_sigma = true;
    }
    for lower in ch.to_lowercase() {
      // Both contextual lowercase forms of `Σ` (`σ` and `ς`) encode in 2 UTF-8 bytes.
      let Some(next) = out_len.checked_add(lower.len_utf8()) else {
        return Err(TryPutError {
          requested: usize::MAX,
          available,
        });
      };
      out_len = next;
    }
  }
  if out_len > available {
    return Err(TryPutError {
      requested: out_len,
      available,
    });
  }
  if has_sigma {
    return string_to_utf8_bytes(s.to_lowercase());
  }
  if out_len <= Utf8Bytes::INLINE_CAPACITY {
    let mut inline = Utf8BytesMut::new();
    for ch in s.chars().flat_map(char::to_lowercase) {
      inline.push(ch);
    }
    debug_assert_eq!(inline.len(), out_len);
    return Ok(inline.freeze());
  }
  #[cfg(packvec_atomic)]
  {
    let mut out = std::string::String::new();
    if fallible {
      out.try_reserve_exact(out_len).map_err(|_| TryPutError {
        requested: out_len,
        available,
      })?;
    } else {
      out.reserve_exact(out_len);
    }
    for ch in s.chars().flat_map(char::to_lowercase) {
      out.push(ch);
    }
    debug_assert_eq!(out.len(), out_len);
    Ok(Utf8Vec::from(out))
  }
  #[cfg(not(packvec_atomic))]
  {
    let _ = fallible;
    unreachable!("without shared storage, copy_limit equals INLINE_CAPACITY")
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
fn write_replaced(
  s: &str,
  from: &str,
  to: &str,
  max_matches: Option<usize>,
  mut push: impl FnMut(&str),
) {
  let mut last_end = 0;
  match max_matches {
    Some(limit) => {
      for (start, part) in s.match_indices(from).take(limit) {
        push(&s[last_end..start]);
        push(to);
        last_end = start + part.len();
      }
    }
    None => {
      for (start, part) in s.match_indices(from) {
        push(&s[last_end..start]);
        push(to);
        last_end = start + part.len();
      }
    }
  }
  push(&s[last_end..s.len()]);
}

#[cfg(any(feature = "std", feature = "alloc"))]
fn replace_utf8_bytes_impl(
  s: &str,
  from: &str,
  to: &str,
  max_matches: Option<usize>,
  fallible: bool,
) -> Result<Utf8Bytes, TryPutError> {
  let available = Utf8Bytes::copy_limit();
  let matches = match max_matches {
    Some(limit) => s.matches(from).take(limit).count(),
    None => s.matches(from).count(),
  };
  let kept = s.len() - matches * from.len();
  let Some(out_len) = matches
    .checked_mul(to.len())
    .and_then(|added| kept.checked_add(added))
  else {
    return Err(TryPutError {
      requested: usize::MAX,
      available,
    });
  };
  if out_len > available {
    return Err(TryPutError {
      requested: out_len,
      available,
    });
  }
  if out_len <= Utf8Bytes::INLINE_CAPACITY {
    let mut inline = Utf8BytesMut::new();
    write_replaced(s, from, to, max_matches, |piece| inline.push_str(piece));
    debug_assert_eq!(inline.len(), out_len);
    return Ok(inline.freeze());
  }
  #[cfg(packvec_atomic)]
  {
    let mut out = std::string::String::new();
    if fallible {
      out.try_reserve_exact(out_len).map_err(|_| TryPutError {
        requested: out_len,
        available,
      })?;
    } else {
      out.reserve_exact(out_len);
    }
    write_replaced(s, from, to, max_matches, |piece| out.push_str(piece));
    debug_assert_eq!(out.len(), out_len);
    Ok(Utf8Vec::from(out))
  }
  #[cfg(not(packvec_atomic))]
  {
    let _ = fallible;
    unreachable!("without shared storage, copy_limit equals INLINE_CAPACITY")
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl StrExt for str {
  #[inline]
  #[track_caller]
  fn to_lowercase_utf8bytes(&self) -> Utf8Bytes {
    lowercase_utf8_bytes(self, false).unwrap()
  }

  #[inline]
  fn try_to_lowercase_utf8bytes(&self) -> Result<Utf8Bytes, TryPutError> {
    lowercase_utf8_bytes(self, true)
  }

  #[inline]
  #[track_caller]
  fn to_uppercase_utf8bytes(&self) -> Utf8Bytes {
    uppercase_utf8_bytes(self, false).unwrap()
  }

  #[inline]
  fn try_to_uppercase_utf8bytes(&self) -> Result<Utf8Bytes, TryPutError> {
    uppercase_utf8_bytes(self, true)
  }

  #[inline]
  #[track_caller]
  fn to_ascii_lowercase_utf8bytes(&self) -> Utf8Bytes {
    ascii_case_utf8_bytes(self, false, false).unwrap()
  }

  #[inline]
  fn try_to_ascii_lowercase_utf8bytes(&self) -> Result<Utf8Bytes, TryPutError> {
    ascii_case_utf8_bytes(self, false, true)
  }

  #[inline]
  #[track_caller]
  fn to_ascii_uppercase_utf8bytes(&self) -> Utf8Bytes {
    ascii_case_utf8_bytes(self, true, false).unwrap()
  }

  #[inline]
  fn try_to_ascii_uppercase_utf8bytes(&self) -> Result<Utf8Bytes, TryPutError> {
    ascii_case_utf8_bytes(self, true, true)
  }

  #[inline]
  #[track_caller]
  fn replace_utf8bytes(&self, from: &str, to: &str) -> Utf8Bytes {
    replace_utf8_bytes_impl(self, from, to, None, false).unwrap()
  }

  #[inline]
  fn try_replace_utf8bytes(&self, from: &str, to: &str) -> Result<Utf8Bytes, TryPutError> {
    replace_utf8_bytes_impl(self, from, to, None, true)
  }

  #[inline]
  #[track_caller]
  fn replacen_utf8bytes(&self, from: &str, to: &str, count: usize) -> Utf8Bytes {
    replace_utf8_bytes_impl(self, from, to, Some(count), false).unwrap()
  }

  #[inline]
  fn try_replacen_utf8bytes(
    &self,
    from: &str,
    to: &str,
    count: usize,
  ) -> Result<Utf8Bytes, TryPutError> {
    replace_utf8_bytes_impl(self, from, to, Some(count), true)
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
/// Panics if a formatting trait implementation returns an error, or if the formatted string cannot
/// fit into [`Utf8Bytes`] on the active feature set. A refused allocation aborts, as the
/// collections of std do.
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
  ($($tt:tt)*) => {
    $crate::__format_utf8bytes(::core::format_args!($($tt)*))
  };
}
