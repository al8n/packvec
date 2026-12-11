//! `Serialize` and `Deserialize` for the byte handles, as smol-bytes implements them.
//!
//! A handle serializes with `serialize_bytes`, which a format without a byte type, such as JSON,
//! writes as a sequence of numbers. It deserializes from bytes, from the UTF-8 bytes of a string,
//! or from a sequence of numbers, and refuses input longer than the handle holds with the
//! deserializer's custom error. A refused allocation aborts, as the collections of std do.

use crate::{InlineSize, ThinVec, TryPutError, Utf8Vec, Utf8VecMut, Vec, VecMut, WritableSize};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::{
  LocalThinVec, LocalVec, TryReserveError,
  layout::{class, local::MAX_RC_BYTES},
};
use core::{fmt, marker::PhantomData};
use serde_core::{
  Deserialize, Deserializer, Serialize, Serializer,
  de::{Error, SeqAccess, Unexpected, Visitor},
};
#[cfg(any(feature = "std", feature = "alloc"))]
use std::{rc::Rc, string::String, vec::Vec as StdVec};

// The most that a sequence's size hint preallocates, as in smol-bytes, so that a hint the input
// does not back cannot make a deserialization allocate more.
const PREALLOCATED: usize = 4096;

// The most bytes that an allocation holds.
const ALLOCATION_LIMIT: usize = isize::MAX as usize;

/// Serializes the bytes with `serialize_bytes`, as smol-bytes does.
impl<S: InlineSize> Serialize for Vec<u8, S> {
  #[inline]
  fn serialize<Ser: Serializer>(&self, serializer: Ser) -> Result<Ser::Ok, Ser::Error> {
    serializer.serialize_bytes(self.as_slice())
  }
}

/// Serializes the bytes with `serialize_bytes`, as smol-bytes does.
impl<S: InlineSize> Serialize for VecMut<u8, S> {
  #[inline]
  fn serialize<Ser: Serializer>(&self, serializer: Ser) -> Result<Ser::Ok, Ser::Error> {
    serializer.serialize_bytes(self.as_slice())
  }
}

/// Serializes the bytes with `serialize_bytes`, as smol-bytes does.
#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: InlineSize> Serialize for LocalVec<u8, S> {
  #[inline]
  fn serialize<Ser: Serializer>(&self, serializer: Ser) -> Result<Ser::Ok, Ser::Error> {
    serializer.serialize_bytes(self.as_slice())
  }
}

/// Deserializes from bytes, from the UTF-8 bytes of a string, or from a sequence of numbers, as
/// smol-bytes does.
///
/// Bytes that fit inline are copied there, and longer ones are copied into shared storage as
/// [`Vec::try_copy_from_slice`] copies them. A byte buffer or a string that the format hands over
/// is kept without copying where shared ownership is available. Input longer than the most that
/// `try_copy_from_slice` takes is an error, whose message is the [`TryPutError`] it returns. A
/// refused allocation aborts, as the collections of std do.
impl<'de, S: WritableSize<u8>> Deserialize<'de> for Vec<u8, S> {
  fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
    deserializer.deserialize_byte_buf(BytesVisitor(PhantomData))
  }
}

/// Deserializes from bytes, from the UTF-8 bytes of a string, or from a sequence of numbers, as
/// smol-bytes does.
///
/// Bytes that fit inline are copied there, and longer ones into a heap window. A byte buffer or a
/// string that the format hands over becomes the heap window without copying. Input past what the
/// buffer holds, its inline capacity where it cannot grow and otherwise the most bytes that an
/// allocation holds, is an error, whose message is a [`TryPutError`]. A refused allocation aborts,
/// as the collections of std do.
impl<'de, S: WritableSize<u8>> Deserialize<'de> for VecMut<u8, S> {
  fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
    deserializer.deserialize_byte_buf(BytesMutVisitor(PhantomData))
  }
}

/// Deserializes from bytes, from the UTF-8 bytes of a string, or from a sequence of numbers, as
/// the `Deserialize` of [`Vec`] does, into a new `Rc`.
///
/// Input past the most bytes that an `Rc` holds, its allocation's limit less its two counts, is an
/// error, whose message is a [`TryPutError`], and a refused allocation aborts, as the collections
/// of std do. A `LocalVec` holds nothing but an `Rc`, which a handle of three machine words or more
/// holds, so the budgets of one and two words have no `LocalVec` to deserialize.
#[cfg(any(feature = "std", feature = "alloc"))]
impl<'de, S: InlineSize + class::External> Deserialize<'de> for LocalVec<u8, S> {
  fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
    deserializer.deserialize_byte_buf(LocalBytesVisitor(PhantomData))
  }
}

struct BytesVisitor<S>(PhantomData<S>);

impl<'de, S: WritableSize<u8>> Visitor<'de> for BytesVisitor<S> {
  type Value = Vec<u8, S>;

  fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
    formatter.write_str("byte array")
  }

  fn visit_bytes<E: Error>(self, bytes: &[u8]) -> Result<Self::Value, E> {
    Vec::<u8, S>::try_copy_from_slice(bytes).map_err(E::custom)
  }

  fn visit_str<E: Error>(self, text: &str) -> Result<Self::Value, E> {
    self.visit_bytes(text.as_bytes())
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  fn visit_byte_buf<E: Error>(self, bytes: StdVec<u8>) -> Result<Self::Value, E> {
    adopt::<S>(bytes).map_err(E::custom)
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  fn visit_string<E: Error>(self, text: String) -> Result<Self::Value, E> {
    self.visit_byte_buf(text.into_bytes())
  }

  fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
    let limit = Vec::<u8, S>::copy_limit();
    // A buffer within the limit freezes: from inline storage where it fits there, and otherwise,
    // where shared ownership makes the limit longer, from a heap window that it owns alone.
    collect::<A, S>(seq, limit)?.try_freeze().map_err(|buffer| {
      A::Error::custom(TryPutError {
        requested: buffer.len(),
        available: limit,
      })
    })
  }
}

struct BytesMutVisitor<S>(PhantomData<S>);

impl<'de, S: WritableSize<u8>> Visitor<'de> for BytesMutVisitor<S> {
  type Value = VecMut<u8, S>;

  fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
    formatter.write_str("byte array")
  }

  fn visit_bytes<E: Error>(self, bytes: &[u8]) -> Result<Self::Value, E> {
    buffer::<S>(bytes).map_err(E::custom)
  }

  fn visit_str<E: Error>(self, text: &str) -> Result<Self::Value, E> {
    self.visit_bytes(text.as_bytes())
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  fn visit_byte_buf<E: Error>(self, bytes: StdVec<u8>) -> Result<Self::Value, E> {
    // As smol-bytes' `From<Vec<u8>>`: bytes that fit inline are copied there, and a longer vector
    // becomes the heap window, which only a one-word buffer cannot hold.
    if let Some(inline) = VecMut::<u8, S>::try_from_slice(&bytes) {
      return Ok(inline);
    }
    let requested = bytes.len();
    VecMut::<u8, S>::try_from_vec(bytes).map_err(|_| {
      E::custom(TryPutError {
        requested,
        available: VecMut::<u8, S>::INLINE_CAPACITY,
      })
    })
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  fn visit_string<E: Error>(self, text: String) -> Result<Self::Value, E> {
    self.visit_byte_buf(text.into_bytes())
  }

  fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
    collect::<A, S>(seq, buffer_limit::<S>())
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
struct LocalBytesVisitor<S>(PhantomData<S>);

#[cfg(any(feature = "std", feature = "alloc"))]
impl<'de, S: InlineSize + class::External> Visitor<'de> for LocalBytesVisitor<S> {
  type Value = LocalVec<u8, S>;

  fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
    formatter.write_str("byte array")
  }

  fn visit_bytes<E: Error>(self, bytes: &[u8]) -> Result<Self::Value, E> {
    local::<S, E>(bytes)
  }

  fn visit_str<E: Error>(self, text: &str) -> Result<Self::Value, E> {
    self.visit_bytes(text.as_bytes())
  }

  fn visit_byte_buf<E: Error>(self, bytes: StdVec<u8>) -> Result<Self::Value, E> {
    local::<S, E>(&bytes)
  }

  fn visit_string<E: Error>(self, text: String) -> Result<Self::Value, E> {
    self.visit_byte_buf(text.into_bytes())
  }

  fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
    let bytes = collect::<A, typenum::U0>(seq, MAX_RC_BYTES)?;
    local::<S, A::Error>(&bytes)
  }
}

// The vector of a byte buffer that the format hands over, as smol-bytes' `From<Vec<u8>>` makes it:
// bytes that fit inline are copied there, and a longer vector is kept without copying where shared
// ownership is available and the budget holds its length.
#[cfg(any(feature = "std", feature = "alloc"))]
fn adopt<S: InlineSize>(bytes: StdVec<u8>) -> Result<Vec<u8, S>, TryPutError> {
  if let Some(inline) = Vec::<u8, S>::try_from_slice(&bytes) {
    return Ok(inline);
  }
  let requested = bytes.len();
  #[cfg(packvec_atomic)]
  if let Ok(vector) = Vec::<u8, S>::try_from_vec(bytes) {
    return Ok(vector);
  }
  Err(TryPutError {
    requested,
    available: Vec::<u8, S>::copy_limit(),
  })
}

// The `LocalVec` of `bytes`, copied into a new `Rc`, or the error that refuses more bytes than an
// `Rc` holds. Every budget of three words or more holds an `Rc` of any length.
#[cfg(any(feature = "std", feature = "alloc"))]
fn local<S: InlineSize, E: Error>(bytes: &[u8]) -> Result<LocalVec<u8, S>, E> {
  let refused = |requested| {
    E::custom(TryPutError {
      requested,
      available: MAX_RC_BYTES,
    })
  };
  if bytes.len() > MAX_RC_BYTES {
    return Err(refused(bytes.len()));
  }
  LocalVec::<u8, S>::try_from_rc(Rc::from(bytes)).map_err(|bytes| refused(bytes.len()))
}

// Collects a sequence of bytes into a new buffer, and refuses more than `limit` of them, which
// the buffer holds: at once for a size hint past it, and otherwise at the first byte past it.
fn collect<'de, A, S>(
  mut seq: A,
  limit: usize,
) -> Result<VecMut<u8, S>, <A as SeqAccess<'de>>::Error>
where
  A: SeqAccess<'de>,
  S: WritableSize<u8>,
{
  let hint = seq.size_hint().unwrap_or(0);
  if hint > limit {
    return Err(A::Error::custom(TryPutError {
      requested: hint,
      available: limit,
    }));
  }
  let mut bytes = VecMut::<u8, S>::with_capacity(hint.min(PREALLOCATED));
  while let Some(byte) = seq.next_element::<u8>()? {
    if bytes.len() == limit {
      return Err(A::Error::custom(TryPutError {
        requested: limit.saturating_add(1),
        available: limit,
      }));
    }
    bytes.extend_from_slice(&[byte]);
  }
  Ok(bytes)
}

// The most bytes that a buffer of `S` holds: its inline capacity where it cannot grow, and
// otherwise the most that an allocation holds.
fn buffer_limit<S: InlineSize>() -> usize {
  if VecMut::<u8, S>::GROWS {
    ALLOCATION_LIMIT
  } else {
    VecMut::<u8, S>::INLINE_CAPACITY
  }
}

// A new buffer of `bytes`, or the error that refuses more bytes than it holds.
fn buffer<S: WritableSize<u8>>(bytes: &[u8]) -> Result<VecMut<u8, S>, TryPutError> {
  let limit = buffer_limit::<S>();
  if bytes.len() > limit {
    return Err(TryPutError {
      requested: bytes.len(),
      available: limit,
    });
  }
  let mut copy = VecMut::<u8, S>::with_capacity(bytes.len());
  copy.extend_from_slice(bytes);
  Ok(copy)
}

/// Serializes the elements as a sequence, as `[T]` does.
impl<T: Serialize> Serialize for ThinVec<T> {
  #[inline]
  fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
    self.as_slice().serialize(serializer)
  }
}

/// Serializes the elements as a sequence, as `[T]` does.
#[cfg(any(feature = "std", feature = "alloc"))]
impl<T: Serialize> Serialize for LocalThinVec<T> {
  #[inline]
  fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
    self.as_slice().serialize(serializer)
  }
}

/// Deserializes a sequence into a [`ThinVec`].
///
/// An empty sequence deserializes into [`ThinVec::empty`] with zero heap allocations. Non-empty
/// sequences require shared ownership (`alloc` or `std` with pointer-width atomics, or
/// `extra-platforms`); without it, a non-empty sequence returns the deserializer's custom error.
impl<'de, T: Deserialize<'de>> Deserialize<'de> for ThinVec<T> {
  fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
    deserializer.deserialize_seq(ThinVecVisitor(PhantomData))
  }
}

/// Deserializes a sequence into a [`LocalThinVec`].
///
/// An empty sequence deserializes into [`LocalThinVec::empty`] with zero heap allocations.
#[cfg(any(feature = "std", feature = "alloc"))]
impl<'de, T: Deserialize<'de>> Deserialize<'de> for LocalThinVec<T> {
  fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
    deserializer.deserialize_seq(LocalThinVecVisitor(PhantomData))
  }
}

struct ThinVecVisitor<T>(PhantomData<T>);

impl<'de, T: Deserialize<'de>> Visitor<'de> for ThinVecVisitor<T> {
  type Value = ThinVec<T>;

  fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
    formatter.write_str("a sequence")
  }

  #[cfg(packvec_atomic)]
  fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
    collect_thin_seq(seq, ThinVec::empty(), ThinVec::try_from_vec)
  }

  #[cfg(not(packvec_atomic))]
  fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
    if seq.next_element::<T>()?.is_none() {
      Ok(ThinVec::empty())
    } else {
      Err(A::Error::custom(
        "non-empty ThinVec requires alloc or std with pointer-width atomics or extra-platforms",
      ))
    }
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
struct LocalThinVecVisitor<T>(PhantomData<T>);

#[cfg(any(feature = "std", feature = "alloc"))]
impl<'de, T: Deserialize<'de>> Visitor<'de> for LocalThinVecVisitor<T> {
  type Value = LocalThinVec<T>;

  fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
    formatter.write_str("a sequence")
  }

  fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
    collect_thin_seq(seq, LocalThinVec::empty(), LocalThinVec::try_from_vec)
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
fn collect_thin_seq<'de, T, A, H>(
  mut seq: A,
  empty: H,
  build: fn(StdVec<T>) -> Result<H, TryReserveError>,
) -> Result<H, A::Error>
where
  T: Deserialize<'de>,
  A: SeqAccess<'de>,
{
  let Some(first) = seq.next_element::<T>()? else {
    return Ok(empty);
  };
  let max_elems = if size_of::<T>() == 0 {
    ALLOCATION_LIMIT
  } else {
    ALLOCATION_LIMIT / size_of::<T>()
  };
  let prealloc_elems = if size_of::<T>() == 0 {
    PREALLOCATED
  } else {
    PREALLOCATED / size_of::<T>()
  };
  let hint = seq.size_hint().unwrap_or(0);
  let initial = hint
    .min(prealloc_elems)
    .saturating_add(1)
    .min(max_elems.max(1));
  let mut vec = StdVec::new();
  vec
    .try_reserve(initial)
    .map_err(|_| A::Error::custom(TryReserveError::AllocError))?;
  vec.push(first);
  while let Some(elem) = seq.next_element::<T>()? {
    if vec.len() >= max_elems {
      return Err(A::Error::custom(TryReserveError::CapacityOverflow));
    }
    if vec.len() == vec.capacity() {
      let next_len = vec.len() + 1;
      let next_cap = vec
        .capacity()
        .saturating_mul(2)
        .max(next_len)
        .min(max_elems);
      vec
        .try_reserve_exact(next_cap - vec.len())
        .map_err(|_| A::Error::custom(TryReserveError::AllocError))?;
    }
    vec.push(elem);
  }
  build(vec).map_err(A::Error::custom)
}

/// Serializes the UTF-8 contents as a string with `serialize_str`.
impl<S: InlineSize> Serialize for Utf8Vec<S> {
  #[inline]
  fn serialize<Ser: Serializer>(&self, serializer: Ser) -> Result<Ser::Ok, Ser::Error> {
    serializer.serialize_str(self.as_str())
  }
}

/// Serializes the UTF-8 contents as a string with `serialize_str`.
impl<S: InlineSize> Serialize for Utf8VecMut<S> {
  #[inline]
  fn serialize<Ser: Serializer>(&self, serializer: Ser) -> Result<Ser::Ok, Ser::Error> {
    serializer.serialize_str(self.as_str())
  }
}

/// Deserializes a UTF-8 string into [`Utf8Vec`].
///
/// Strings that fit inline are copied there, and longer strings are adopted or copied into shared
/// storage where supported. Input longer than [`Vec::try_copy_from_slice`] allows fails with
/// [`TryPutError`]; invalid UTF-8 byte inputs fail with `Unexpected::Bytes`.
impl<'de, S: InlineSize> Deserialize<'de> for Utf8Vec<S> {
  fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
    deserializer.deserialize_string(Utf8BytesVisitor(PhantomData))
  }
}

/// Deserializes a UTF-8 string into [`Utf8VecMut`].
///
/// Strings that fit inline are copied there, and longer strings are placed into a heap window
/// where the budget can grow. Input longer than the buffer holds fails with [`TryPutError`];
/// invalid UTF-8 byte inputs fail with `Unexpected::Bytes`.
impl<'de, S: WritableSize<u8>> Deserialize<'de> for Utf8VecMut<S> {
  fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
    deserializer.deserialize_string(Utf8BytesMutVisitor(PhantomData))
  }
}

struct Utf8BytesVisitor<S>(PhantomData<S>);

impl<S: InlineSize> Visitor<'_> for Utf8BytesVisitor<S> {
  type Value = Utf8Vec<S>;

  fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
    formatter.write_str("a string")
  }

  fn visit_str<E: Error>(self, text: &str) -> Result<Self::Value, E> {
    Utf8Vec::<S>::try_copy_from_str(text).map_err(E::custom)
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  fn visit_string<E: Error>(self, text: String) -> Result<Self::Value, E> {
    if text.len() <= Utf8Vec::<S>::INLINE_CAPACITY {
      return Utf8Vec::<S>::try_copy_from_str(&text).map_err(E::custom);
    }
    let requested = text.len();
    #[cfg(packvec_atomic)]
    if let Ok(utf8) = Utf8Vec::<S>::try_from_string(text) {
      return Ok(utf8);
    }
    #[cfg(not(packvec_atomic))]
    let _ = text;
    Err(E::custom(TryPutError {
      requested,
      available: Utf8Vec::<S>::copy_limit(),
    }))
  }

  fn visit_bytes<E: Error>(self, bytes: &[u8]) -> Result<Self::Value, E> {
    let text = crate::utf8::validate_utf8(bytes)
      .map_err(|_| E::invalid_value(Unexpected::Bytes(bytes), &self))?;
    self.visit_str(text)
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  fn visit_byte_buf<E: Error>(self, bytes: StdVec<u8>) -> Result<Self::Value, E> {
    if bytes.len() <= Utf8Vec::<S>::INLINE_CAPACITY {
      let text = crate::utf8::validate_utf8(&bytes)
        .map_err(|_| E::invalid_value(Unexpected::Bytes(&bytes), &self))?;
      return Utf8Vec::<S>::try_copy_from_str(text).map_err(E::custom);
    }
    let requested = bytes.len();
    #[cfg(packvec_atomic)]
    let bytes = match Vec::<u8, S>::try_from_vec(bytes) {
      Ok(vec) => {
        return Utf8Vec::<S>::from_utf8(vec)
          .map_err(|err| E::invalid_value(Unexpected::Bytes(err.as_bytes()), &self));
      }
      Err(bytes) => bytes,
    };
    crate::utf8::validate_utf8(&bytes)
      .map_err(|_| E::invalid_value(Unexpected::Bytes(&bytes), &self))?;
    Err(E::custom(TryPutError {
      requested,
      available: Utf8Vec::<S>::copy_limit(),
    }))
  }
}

struct Utf8BytesMutVisitor<S>(PhantomData<S>);

impl<S: WritableSize<u8>> Visitor<'_> for Utf8BytesMutVisitor<S> {
  type Value = Utf8VecMut<S>;

  fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
    formatter.write_str("a string")
  }

  fn visit_str<E: Error>(self, text: &str) -> Result<Self::Value, E> {
    let bytes = buffer::<S>(text.as_bytes()).map_err(E::custom)?;
    // SAFETY: `bytes` contains the exact bytes of `text: &str`.
    Ok(unsafe { Utf8VecMut::from_utf8_unchecked(bytes) })
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  fn visit_string<E: Error>(self, text: String) -> Result<Self::Value, E> {
    if text.len() <= Utf8VecMut::<S>::INLINE_CAPACITY {
      return Utf8VecMut::<S>::try_copy_from_str(&text).map_err(E::custom);
    }
    let requested = text.len();
    Utf8VecMut::<S>::try_from_string(text).map_err(|_| {
      E::custom(TryPutError {
        requested,
        available: Utf8VecMut::<S>::INLINE_CAPACITY,
      })
    })
  }

  fn visit_bytes<E: Error>(self, bytes: &[u8]) -> Result<Self::Value, E> {
    let text = crate::utf8::validate_utf8(bytes)
      .map_err(|_| E::invalid_value(Unexpected::Bytes(bytes), &self))?;
    self.visit_str(text)
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  fn visit_byte_buf<E: Error>(self, bytes: StdVec<u8>) -> Result<Self::Value, E> {
    if bytes.len() <= Utf8VecMut::<S>::INLINE_CAPACITY {
      let text = crate::utf8::validate_utf8(&bytes)
        .map_err(|_| E::invalid_value(Unexpected::Bytes(&bytes), &self))?;
      return Utf8VecMut::<S>::try_copy_from_str(text).map_err(E::custom);
    }
    let requested = bytes.len();
    match VecMut::<u8, S>::try_from_vec(bytes) {
      Ok(vec) => Utf8VecMut::<S>::from_utf8(vec)
        .map_err(|err| E::invalid_value(Unexpected::Bytes(err.as_bytes()), &self)),
      Err(bytes) => {
        crate::utf8::validate_utf8(&bytes)
          .map_err(|_| E::invalid_value(Unexpected::Bytes(&bytes), &self))?;
        Err(E::custom(TryPutError {
          requested,
          available: Utf8VecMut::<S>::INLINE_CAPACITY,
        }))
      }
    }
  }
}
