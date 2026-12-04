//! `BorshSerialize` and `BorshDeserialize` for the byte handles, as smol-bytes implements them: the
//! bytes as borsh writes a `[u8]`, a little-endian `u32` length and then the bytes.

use crate::{InlineSize, TryReserveError, Vec, VecMut, WritableSize};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::{LocalVec, layout::class};
use borsh::{
  BorshDeserialize, BorshSerialize,
  io::{Error, ErrorKind, Read, Result, Write},
};
#[cfg(any(feature = "std", feature = "alloc"))]
use std::rc::Rc;

// The most that one read appends, as in smol-bytes, so that a length that the input does not back
// cannot make a deserialization allocate more than this ahead of the bytes.
const CHUNK: usize = 4096;

/// Writes the bytes as borsh writes a `[u8]`: their length as a `u32`, then the bytes.
impl<S: InlineSize> BorshSerialize for Vec<u8, S> {
  #[inline]
  fn serialize<W: Write>(&self, writer: &mut W) -> Result<()> {
    self.as_slice().serialize(writer)
  }
}

/// Writes the bytes as borsh writes a `[u8]`: their length as a `u32`, then the bytes.
impl<S: InlineSize> BorshSerialize for VecMut<u8, S> {
  #[inline]
  fn serialize<W: Write>(&self, writer: &mut W) -> Result<()> {
    self.as_slice().serialize(writer)
  }
}

/// Writes the bytes as borsh writes a `[u8]`: their length as a `u32`, then the bytes.
#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: InlineSize> BorshSerialize for LocalVec<u8, S> {
  #[inline]
  fn serialize<W: Write>(&self, writer: &mut W) -> Result<()> {
    self.as_slice().serialize(writer)
  }
}

/// Reads a `u32` length and then that many bytes, as smol-bytes does: into inline storage where
/// they fit, and otherwise into a heap window that grows as the bytes arrive, which then freezes
/// into shared storage without copying.
///
/// A length past the most that [`Vec::try_copy_from_slice`] accepts is an
/// [`ErrorKind::InvalidData`] error, returned before any of the bytes is read.
impl<S: WritableSize<u8>> BorshDeserialize for Vec<u8, S> {
  fn deserialize_reader<R: Read>(reader: &mut R) -> Result<Self> {
    let len = u32::deserialize_reader(reader)? as usize;
    if len > Self::copy_limit() {
      return Err(too_long());
    }
    // A buffer within the limit freezes: from inline storage where it fits there, and otherwise,
    // where shared ownership makes the limit longer, from a heap window that it owns alone.
    read::<R, S>(reader, len)?
      .try_freeze()
      .map_err(|_| too_long())
  }
}

/// Reads a `u32` length and then that many bytes, as smol-bytes does: into inline storage where
/// they fit, and otherwise into a heap window that grows as the bytes arrive.
///
/// A length past the inline capacity of a buffer that cannot grow is an
/// [`ErrorKind::InvalidData`] error, returned before any of the bytes is read.
impl<S: WritableSize<u8>> BorshDeserialize for VecMut<u8, S> {
  fn deserialize_reader<R: Read>(reader: &mut R) -> Result<Self> {
    let len = u32::deserialize_reader(reader)? as usize;
    if !Self::GROWS && len > Self::INLINE_CAPACITY {
      return Err(too_long());
    }
    read::<R, S>(reader, len)
  }
}

/// Reads a `u32` length and then that many bytes, as the `BorshDeserialize` of [`Vec`] does, into
/// a new `Rc`.
///
/// A `LocalVec` holds nothing but an `Rc`, which a handle of three machine words or more holds, so
/// the budgets of one and two words have no `LocalVec` to deserialize.
#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: InlineSize + class::External> BorshDeserialize for LocalVec<u8, S> {
  fn deserialize_reader<R: Read>(reader: &mut R) -> Result<Self> {
    let len = u32::deserialize_reader(reader)? as usize;
    let bytes = read::<R, typenum::U0>(reader, len)?.into_vec();
    Self::try_from_rc(Rc::from(bytes)).map_err(|_| too_long())
  }
}

// Reads `len` bytes into a new buffer, at most `CHUNK` more at a time, so that it grows only as the
// bytes arrive. Bytes that fit inline are read straight into the inline storage.
fn read<R: Read, S: WritableSize<u8>>(reader: &mut R, len: usize) -> Result<VecMut<u8, S>> {
  let mut bytes = VecMut::<u8, S>::new();
  let mut filled = 0;
  while filled < len {
    let end = filled + (len - filled).min(CHUNK);
    bytes.try_resize(end, 0).map_err(|error| match error {
      TryReserveError::AllocError => Error::new(
        ErrorKind::OutOfMemory,
        "the allocator refused the memory for the bytes",
      ),
      TryReserveError::CapacityOverflow | TryReserveError::Bounded(_) => too_long(),
    })?;
    reader.read_exact(&mut bytes[filled..end])?;
    filled = end;
  }
  Ok(bytes)
}

fn too_long() -> Error {
  Error::new(
    ErrorKind::InvalidData,
    "the length is past the most that the handle holds",
  )
}
