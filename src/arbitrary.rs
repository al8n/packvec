//! `arbitrary::Arbitrary` for the byte handles, as smol-bytes implements it.

use crate::{InlineSize, Vec, VecMut, WritableSize};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::{
  LocalVec,
  layout::{class, local::MAX_RC_BYTES},
};
use arbitrary::{Arbitrary, Error, Result, Unstructured};
#[cfg(any(feature = "std", feature = "alloc"))]
use std::rc::Rc;

/// Builds a vector from the data as smol-bytes builds its byte handles.
///
/// Where the budget holds bytes past its inline capacity, a slice of any length that the data
/// allows, as smol-bytes' `Bytes` takes it, so that both inline and heap windows occur; it is cut
/// at the most that [`Vec::try_copy_from_slice`] accepts. Where it holds its inline bytes alone, a
/// length up to the inline capacity, as smol-bytes' inline `Buffer` takes it, and as many of the
/// bytes as the data still has.
impl<'a, S: InlineSize> Arbitrary<'a> for Vec<u8, S> {
  fn arbitrary(u: &mut Unstructured<'a>) -> Result<Self> {
    let bytes = draw(u, Self::INLINE_CAPACITY, Self::copy_limit())?;
    Self::try_copy_from_slice(bytes).map_err(|_| Error::IncorrectFormat)
  }
}

/// Builds a buffer from the data as smol-bytes builds its byte handles: from a slice of any length
/// that the data allows where the buffer grows, as smol-bytes' `BytesMut` takes it, so that both
/// inline and heap windows occur, and otherwise from a length up to the inline capacity, as its
/// inline `Buffer` takes it.
impl<'a, S: WritableSize<u8>> Arbitrary<'a> for VecMut<u8, S> {
  fn arbitrary(u: &mut Unstructured<'a>) -> Result<Self> {
    let limit = if Self::GROWS {
      isize::MAX as usize
    } else {
      Self::INLINE_CAPACITY
    };
    // The bytes are within what the buffer holds, so the copy refuses nothing, and a refused
    // allocation aborts, as the collections of std do.
    let bytes = draw(u, Self::INLINE_CAPACITY, limit)?;
    let mut buffer = Self::with_capacity(bytes.len());
    buffer.extend_from_slice(bytes);
    Ok(buffer)
  }
}

/// Builds a `LocalVec` from a slice of any length that the data allows, as smol-bytes' `Bytes`
/// takes it, in a new `Rc`.
///
/// A `LocalVec` holds nothing but an `Rc`, which a handle of three machine words or more holds, so
/// the budgets of one and two words have no `LocalVec` to build.
#[cfg(any(feature = "std", feature = "alloc"))]
impl<'a, S: InlineSize + class::External> Arbitrary<'a> for LocalVec<u8, S> {
  fn arbitrary(u: &mut Unstructured<'a>) -> Result<Self> {
    let bytes = draw(u, 0, MAX_RC_BYTES)?;
    Self::try_from_rc(Rc::from(bytes)).map_err(|_| Error::IncorrectFormat)
  }
}

// The bytes of a handle that holds `inline` of them inline and `limit` at most. Past the inline
// capacity, a slice as `<&[u8]>::arbitrary` takes it, cut at `limit`, which only a two-word vector
// has short of the data's length. Within it, a length up to `limit` from the data, and as many of
// the bytes as are left.
fn draw<'a>(u: &mut Unstructured<'a>, inline: usize, limit: usize) -> Result<&'a [u8]> {
  if limit > inline {
    let bytes = <&[u8]>::arbitrary(u)?;
    return Ok(&bytes[..bytes.len().min(limit)]);
  }
  let len = u.int_in_range(0..=limit)?;
  u.bytes(len.min(u.len()))
}
