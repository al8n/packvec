//! `Serialize` and `Deserialize` for the byte handles, as smol-bytes implements them, and for the
//! thin slices, as std's `Vec` implements them.
//!
//! A byte handle serializes with `serialize_bytes`, which a format without a byte type, such as
//! JSON, writes as a sequence of numbers. It deserializes from bytes, from the UTF-8 bytes of a
//! string, or from a sequence of numbers. A thin slice serializes as a sequence of its elements and
//! deserializes from one.
//!
//! One rule holds for every handle: input longer than the handle holds is refused with the
//! deserializer's custom error, and a refused allocation aborts, as the collections of std do.

use crate::{InlineSize, ThinVec, TryPutError, Utf8Vec, Utf8VecMut, Vec, VecMut, WritableSize};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::{
  LocalThinVec, LocalVec, TryReserveError,
  layout::{class, local::MAX_RC_BYTES},
};
use core::{alloc::Allocator, fmt, marker::PhantomData};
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
impl<S: InlineSize, A: Allocator> Serialize for Vec<u8, S, A> {
  #[inline]
  fn serialize<Ser: Serializer>(&self, serializer: Ser) -> Result<Ser::Ok, Ser::Error> {
    serializer.serialize_bytes(self.as_slice())
  }
}

/// Serializes the bytes with `serialize_bytes`, as smol-bytes does.
impl<S: InlineSize, A: Allocator> Serialize for VecMut<u8, S, A> {
  #[inline]
  fn serialize<Ser: Serializer>(&self, serializer: Ser) -> Result<Ser::Ok, Ser::Error> {
    serializer.serialize_bytes(self.as_slice())
  }
}

/// Serializes the bytes with `serialize_bytes`, as smol-bytes does.
#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: InlineSize, A: Allocator> Serialize for LocalVec<u8, S, A> {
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
    collect::<A, S>(seq, limit)?.try_freeze().map_err(|error| {
      A::Error::custom(TryPutError {
        requested: error.unfit().len(),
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
    if let Some(inline) = VecMut::<u8, S>::try_inline_from_slice(&bytes) {
      return Ok(inline);
    }
    let requested = bytes.len();
    VecMut::<u8, S>::try_from_vec(bytes).map_err(|error| {
      drop(error.unfit());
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
  if let Some(inline) = Vec::<u8, S>::try_inline_from_slice(&bytes) {
    return Ok(inline);
  }
  let requested = bytes.len();
  #[cfg(packvec_atomic)]
  match Vec::<u8, S>::try_from_vec(bytes) {
    Ok(vector) => return Ok(vector),
    Err(error) => drop(error.unfit()),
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
impl<T: Serialize, A: Allocator> Serialize for ThinVec<T, A> {
  #[inline]
  fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
    self.as_slice().serialize(serializer)
  }
}

/// Serializes the elements as a sequence, as `[T]` does.
#[cfg(any(feature = "std", feature = "alloc"))]
impl<T: Serialize, A: Allocator> Serialize for LocalThinVec<T, A> {
  #[inline]
  fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
    self.as_slice().serialize(serializer)
  }
}

/// Deserializes a sequence into a [`ThinVec`], as std's `Vec` does.
///
/// An empty sequence deserializes into [`ThinVec::empty`] without allocating. A sequence longer
/// than one block holds, `isize::MAX` bytes with its header, is refused with the deserializer's
/// custom error, whose message is that of a
/// [capacity overflow](crate::TryReserveError::CapacityOverflow), and a refused allocation aborts,
/// as the collections of std do. Without shared ownership (`alloc` or `std` with pointer-width
/// atomics, or `extra-platforms`) a `ThinVec` holds no elements, and a non-empty sequence is
/// refused with the deserializer's custom error.
impl<'de, T: Deserialize<'de>> Deserialize<'de> for ThinVec<T> {
  fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
    deserializer.deserialize_seq(ThinVecVisitor(PhantomData))
  }
}

/// Deserializes a sequence into a [`LocalThinVec`], as std's `Vec` does.
///
/// An empty sequence deserializes into [`LocalThinVec::empty`] without allocating. A sequence
/// longer than one block holds, `isize::MAX` bytes with its header, is refused with the
/// deserializer's custom error, whose message is that of a
/// [capacity overflow](crate::TryReserveError::CapacityOverflow), and a refused allocation aborts,
/// as the collections of std do.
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
    collect_thin_seq(seq, <ThinVec<T>>::MAX_LEN).map(ThinVec::from)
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
    collect_thin_seq(seq, <LocalThinVec<T>>::MAX_LEN).map(LocalThinVec::from)
  }
}

// Collects the elements of a thin slice, and refuses more than `limit` of them, the most that one
// block holds, at the first element past it. The handle's `From<Vec<T>>` then has nothing left to
// refuse: it can only fail to allocate, which aborts. Nothing is allocated before the first element
// is read, so `[]` allocates nothing whatever its size hint claims, and the hint preallocates at
// most `PREALLOCATED` bytes. Growth aborts on a refused allocation, as the collections of std do.
#[cfg(any(feature = "std", feature = "alloc"))]
fn collect_thin_seq<'de, T, A>(mut seq: A, limit: usize) -> Result<StdVec<T>, A::Error>
where
  T: Deserialize<'de>,
  A: SeqAccess<'de>,
{
  let mut values = StdVec::new();
  while let Some(value) = seq.next_element::<T>()? {
    if values.len() == limit {
      return Err(A::Error::custom(TryReserveError::CapacityOverflow));
    }
    // A vector of zero-sized elements reports a capacity of `usize::MAX` and never gets here.
    if values.len() == values.capacity() {
      if values.is_empty() {
        let preallocated = PREALLOCATED / size_of::<T>().max(1);
        let hint = seq.size_hint().unwrap_or(0);
        values.reserve(hint.min(preallocated).saturating_add(1).min(limit));
      } else {
        // Doubles as `push` does, but never past `limit`: `push` doubles past `isize::MAX` bytes
        // into a capacity-overflow panic, even where `limit` still has room for the element.
        let capacity = values.capacity().saturating_mul(2).min(limit);
        values.reserve_exact(capacity - values.len());
      }
    }
    values.push(value);
  }
  Ok(values)
}

/// Serializes the UTF-8 contents as a string with `serialize_str`.
impl<S: InlineSize, A: Allocator> Serialize for Utf8Vec<S, A> {
  #[inline]
  fn serialize<Ser: Serializer>(&self, serializer: Ser) -> Result<Ser::Ok, Ser::Error> {
    serializer.serialize_str(self.as_str())
  }
}

/// Serializes the UTF-8 contents as a string with `serialize_str`.
impl<S: InlineSize, A: Allocator> Serialize for Utf8VecMut<S, A> {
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
    let available = Utf8Vec::<S>::copy_limit();
    if bytes.len() > available {
      return Err(E::custom(TryPutError {
        requested: bytes.len(),
        available,
      }));
    }
    let text = crate::utf8::validate_utf8(bytes)
      .map_err(|_| E::invalid_value(Unexpected::Bytes(bytes), &self))?;
    self.visit_str(text)
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  fn visit_byte_buf<E: Error>(self, bytes: StdVec<u8>) -> Result<Self::Value, E> {
    let available = Utf8Vec::<S>::copy_limit();
    if bytes.len() > available {
      return Err(E::custom(TryPutError {
        requested: bytes.len(),
        available,
      }));
    }
    if bytes.len() <= Utf8Vec::<S>::INLINE_CAPACITY {
      let text = crate::utf8::validate_utf8(&bytes)
        .map_err(|_| E::invalid_value(Unexpected::Bytes(&bytes), &self))?;
      return Utf8Vec::<S>::try_copy_from_str(text).map_err(E::custom);
    }
    #[cfg(packvec_atomic)]
    {
      let requested = bytes.len();
      match Vec::<u8, S>::try_from_vec(bytes) {
        Ok(vec) => Utf8Vec::<S>::from_utf8(vec)
          .map_err(|err| E::invalid_value(Unexpected::Bytes(err.as_bytes()), &self)),
        Err(error) => {
          drop(error.unfit());
          Err(E::custom(TryPutError {
            requested,
            available,
          }))
        }
      }
    }
    #[cfg(not(packvec_atomic))]
    {
      unreachable!("without shared storage, copy_limit equals INLINE_CAPACITY")
    }
  }
}

struct Utf8BytesMutVisitor<S>(PhantomData<S>);

impl<S: WritableSize<u8>> Visitor<'_> for Utf8BytesMutVisitor<S> {
  type Value = Utf8VecMut<S>;

  fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
    formatter.write_str("a string")
  }

  fn visit_str<E: Error>(self, text: &str) -> Result<Self::Value, E> {
    let limit = buffer_limit::<S>();
    if text.len() > limit {
      return Err(E::custom(TryPutError {
        requested: text.len(),
        available: limit,
      }));
    }
    Ok(Utf8VecMut::copy_in(text, crate::DEFAULT_ALLOC))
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
    let limit = buffer_limit::<S>();
    if bytes.len() > limit {
      return Err(E::custom(TryPutError {
        requested: bytes.len(),
        available: limit,
      }));
    }
    let text = crate::utf8::validate_utf8(bytes)
      .map_err(|_| E::invalid_value(Unexpected::Bytes(bytes), &self))?;
    Ok(Utf8VecMut::copy_in(text, crate::DEFAULT_ALLOC))
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  fn visit_byte_buf<E: Error>(self, bytes: StdVec<u8>) -> Result<Self::Value, E> {
    let limit = buffer_limit::<S>();
    if bytes.len() > limit {
      return Err(E::custom(TryPutError {
        requested: bytes.len(),
        available: limit,
      }));
    }
    if bytes.len() <= Utf8VecMut::<S>::INLINE_CAPACITY {
      let text = crate::utf8::validate_utf8(&bytes)
        .map_err(|_| E::invalid_value(Unexpected::Bytes(&bytes), &self))?;
      return Utf8VecMut::<S>::try_copy_from_str(text).map_err(E::custom);
    }
    let requested = bytes.len();
    match VecMut::<u8, S>::try_from_vec(bytes) {
      Ok(vec) => Utf8VecMut::<S>::from_utf8(vec)
        .map_err(|err| E::invalid_value(Unexpected::Bytes(err.as_bytes()), &self)),
      Err(error) => {
        drop(error.unfit());
        Err(E::custom(TryPutError {
          requested,
          available: limit,
        }))
      }
    }
  }
}

#[cfg(all(test, any(feature = "std", feature = "alloc")))]
mod tests;
