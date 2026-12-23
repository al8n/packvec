//! `BorshSerialize` and `BorshDeserialize` for the byte handles, as smol-bytes implements them: the
//! bytes as borsh writes a `[u8]`, a little-endian `u32` length and then the bytes.

use crate::{InlineSize, Utf8Vec, Utf8VecMut, Vec, VecMut, WritableSize};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::{
  LocalVec,
  layout::{class, local::MAX_RC_BYTES},
};
use core::alloc::Allocator;

use borsh::{
  BorshDeserialize, BorshSerialize,
  io::{Error, ErrorKind, Read, Result, Write},
};
#[cfg(any(feature = "std", feature = "alloc"))]
use std::rc::Rc;

// The most that one read takes, as in smol-bytes, so that a length that the input does not back
// cannot make a deserialization allocate more than this ahead of the bytes that it has.
const CHUNK: usize = 4096;

// The most bytes that an allocation holds.
const ALLOCATION_LIMIT: usize = isize::MAX as usize;

/// Writes the bytes as borsh writes a `[u8]`: their length as a `u32`, then the bytes.
impl<S: InlineSize, A: Allocator> BorshSerialize for Vec<u8, S, A> {
  #[inline]
  fn serialize<W: Write>(&self, writer: &mut W) -> Result<()> {
    self.as_slice().serialize(writer)
  }
}

/// Writes the bytes as borsh writes a `[u8]`: their length as a `u32`, then the bytes.
impl<S: InlineSize, A: Allocator> BorshSerialize for VecMut<u8, S, A> {
  #[inline]
  fn serialize<W: Write>(&self, writer: &mut W) -> Result<()> {
    self.as_slice().serialize(writer)
  }
}

/// Writes the bytes as borsh writes a `[u8]`: their length as a `u32`, then the bytes.
#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: InlineSize, A: Allocator> BorshSerialize for LocalVec<u8, S, A> {
  #[inline]
  fn serialize<W: Write>(&self, writer: &mut W) -> Result<()> {
    self.as_slice().serialize(writer)
  }
}

/// Reads a `u32` length and then that many bytes, as smol-bytes does: straight into inline storage
/// where they fit, and otherwise into a heap window that grows only with bytes that have arrived,
/// which then freezes into shared storage without copying.
///
/// A length past the most that [`Vec::try_copy_from_slice`] takes is an
/// [`ErrorKind::InvalidData`] error, returned before any of the bytes is read. A refused allocation
/// aborts, as the collections of std do.
impl<S: WritableSize<u8>> BorshDeserialize for Vec<u8, S> {
  fn deserialize_reader<R: Read>(reader: &mut R) -> Result<Self> {
    let len = length(reader, Self::copy_limit())?;
    // A buffer within the limit freezes: from inline storage where it fits there, and otherwise,
    // where shared ownership makes the limit longer, from a heap window that it owns alone.
    read::<R, S>(reader, len)?.try_freeze().map_err(|error| {
      error.unfit();
      too_long()
    })
  }
}

/// Reads a `u32` length and then that many bytes, as smol-bytes does: straight into inline storage
/// where they fit, and otherwise into a heap window that grows only with bytes that have arrived.
///
/// A length past what the buffer holds, its inline capacity where it cannot grow and otherwise the
/// most bytes that an allocation holds, is an [`ErrorKind::InvalidData`] error, returned before
/// any of the bytes is read. A refused allocation aborts, as the collections of std do.
impl<S: WritableSize<u8>> BorshDeserialize for VecMut<u8, S> {
  fn deserialize_reader<R: Read>(reader: &mut R) -> Result<Self> {
    let limit = if Self::GROWS {
      ALLOCATION_LIMIT
    } else {
      Self::INLINE_CAPACITY
    };
    let len = length(reader, limit)?;
    read::<R, S>(reader, len)
  }
}

/// Reads a `u32` length and then that many bytes, as the `BorshDeserialize` of [`Vec`] does, into
/// a new `Rc`.
///
/// A length past the most bytes that an `Rc` holds, its allocation's limit less its two counts, is
/// an [`ErrorKind::InvalidData`] error, returned before any of the bytes is read. A refused
/// allocation aborts, as the collections of std do. A `LocalVec` holds nothing but an `Rc`, which a
/// handle of three machine words or more holds, so the budgets of one and two words have no
/// `LocalVec` to deserialize.
#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: InlineSize + class::External> BorshDeserialize for LocalVec<u8, S> {
  fn deserialize_reader<R: Read>(reader: &mut R) -> Result<Self> {
    let len = length(reader, MAX_RC_BYTES)?;
    let bytes = read::<R, typenum::U0>(reader, len)?.into_vec();
    Self::try_from_rc(Rc::from(bytes)).map_err(|_| too_long())
  }
}

// Reads the length, and refuses it past `limit`, the most bytes that the handle holds, before the
// reader is polled for any of the bytes.
fn length<R: Read>(reader: &mut R, limit: usize) -> Result<usize> {
  match usize::try_from(u32::deserialize_reader(reader)?) {
    Ok(len) if len <= limit => Ok(len),
    _ => Err(too_long()),
  }
}

// Reads `len` bytes, within what the buffer holds, into a new buffer: straight into its inline
// storage where they fit, and otherwise as smol-bytes reads them, at most `CHUNK` at a time into a
// scratch array, each piece appended once it has arrived, so that the buffer grows only with bytes
// that the input has.
fn read<R: Read, S: WritableSize<u8>>(reader: &mut R, len: usize) -> Result<VecMut<u8, S>> {
  if len <= VecMut::<u8, S>::INLINE_CAPACITY {
    let mut bytes = VecMut::<u8, S>::zeroed(len);
    reader.read_exact(&mut bytes)?;
    return Ok(bytes);
  }
  let mut bytes = VecMut::<u8, S>::with_capacity(len.min(CHUNK));
  let mut chunk = [0; CHUNK];
  let mut remaining = len;
  while remaining > 0 {
    let piece = remaining.min(CHUNK);
    reader.read_exact(&mut chunk[..piece])?;
    bytes.extend_from_slice(&chunk[..piece]);
    remaining -= piece;
  }
  Ok(bytes)
}

// The error of a length that the handle cannot hold, or bytes that fail UTF-8 validation. It
// carries no message, so that it allocates nothing.
fn too_long() -> Error {
  ErrorKind::InvalidData.into()
}

/// Writes the UTF-8 contents as borsh writes a `str`: a `u32` byte length, then the UTF-8 bytes.
impl<S: InlineSize, A: Allocator> BorshSerialize for Utf8Vec<S, A> {
  #[inline]
  fn serialize<W: Write>(&self, writer: &mut W) -> Result<()> {
    self.as_str().serialize(writer)
  }
}

/// Writes the UTF-8 contents as borsh writes a `str`: a `u32` byte length, then the UTF-8 bytes.
impl<S: InlineSize, A: Allocator> BorshSerialize for Utf8VecMut<S, A> {
  #[inline]
  fn serialize<W: Write>(&self, writer: &mut W) -> Result<()> {
    self.as_str().serialize(writer)
  }
}

/// Reads a `u32` byte length and that many UTF-8 bytes into [`Utf8Vec`].
///
/// Lengths exceeding the budget's copy limit are rejected with [`ErrorKind::InvalidData`] before
/// any payload bytes are read. Invalid UTF-8 payloads are likewise rejected with
/// [`ErrorKind::InvalidData`].
impl<S: WritableSize<u8>> BorshDeserialize for Utf8Vec<S> {
  fn deserialize_reader<R: Read>(reader: &mut R) -> Result<Self> {
    let len = length(reader, Self::copy_limit())?;
    let bytes = read::<R, S>(reader, len)?;
    let utf8 = Utf8VecMut::from_utf8(bytes).map_err(|_| too_long())?;
    utf8.try_freeze().map_err(|error| {
      error.unfit();
      too_long()
    })
  }
}

/// Reads a `u32` byte length and that many UTF-8 bytes into [`Utf8VecMut`].
///
/// Lengths exceeding the budget's limit are rejected with [`ErrorKind::InvalidData`] before any
/// payload bytes are read. Invalid UTF-8 payloads are likewise rejected with
/// [`ErrorKind::InvalidData`].
impl<S: WritableSize<u8>> BorshDeserialize for Utf8VecMut<S> {
  fn deserialize_reader<R: Read>(reader: &mut R) -> Result<Self> {
    let limit = if VecMut::<u8, S>::GROWS {
      ALLOCATION_LIMIT
    } else {
      Self::INLINE_CAPACITY
    };
    let len = length(reader, limit)?;
    let bytes = read::<R, S>(reader, len)?;
    Self::from_utf8(bytes).map_err(|_| too_long())
  }
}
