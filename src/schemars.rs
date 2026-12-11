//! `JsonSchema` for the byte handles, as smol-bytes implements it: the schema of their serde
//! representation, an array of bytes, and on input a string as well.

// schemars links `alloc` in every build, and its names come from it.
#[cfg(not(any(feature = "std", feature = "alloc")))]
extern crate alloc as std;

use crate::{DefaultSize, InlineSize, Utf8Vec, Utf8VecMut, Vec, VecMut};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::{
  LocalVec,
  layout::{class, local::MAX_RC_BYTES},
};
use schemars::{JsonSchema, Schema, SchemaGenerator, json_schema};
use std::borrow::Cow;

// The most elements that an allocation holds. A handle that holds this many states no limit.
const UNBOUNDED: usize = isize::MAX as usize;

/// The schema of the serde representation, as smol-bytes states it: an array of bytes, which a
/// value serializes to, and on input a string as well, whose UTF-8 bytes it takes.
///
/// The default budget's schema is named `Bytes`, and each other budget's after its bytes, such as
/// `BytesN8` for [`BytesN<8>`](crate::BytesN). A budget states the most bytes that it holds as
/// `maxItems`, unless it holds as many as an allocation can: on output the most that a value
/// holds, which the static and heap windows of three machine words or more never limit, and on
/// input the most that [`Vec::try_copy_from_slice`] takes, stated as `maxLength` as well.
impl<S: InlineSize> JsonSchema for Vec<u8, S> {
  fn schema_name() -> Cow<'static, str> {
    name::<S>("Bytes")
  }

  fn schema_id() -> Cow<'static, str> {
    id::<S>("Bytes")
  }

  fn json_schema(generator: &mut SchemaGenerator) -> Schema {
    let read = Self::copy_limit();
    let written = if S::HANDLE_BYTES >= 3 * size_of::<usize>() {
      UNBOUNDED
    } else {
      read
    };
    byte_schema(generator, written, read)
  }
}

/// The schema of the serde representation, as smol-bytes states it: an array of bytes, which a
/// value serializes to, and on input a string as well, whose UTF-8 bytes it takes.
///
/// The default budget's schema is named `BytesMut`, and each other budget's after its bytes, such
/// as `BytesMutN8` for [`BytesMutN<8>`](crate::BytesMutN). A buffer that cannot grow states its
/// inline capacity as `maxItems`, and on input as `maxLength` as well.
impl<S: InlineSize> JsonSchema for VecMut<u8, S> {
  fn schema_name() -> Cow<'static, str> {
    name::<S>("BytesMut")
  }

  fn schema_id() -> Cow<'static, str> {
    id::<S>("BytesMut")
  }

  fn json_schema(generator: &mut SchemaGenerator) -> Schema {
    let limit = if Self::GROWS {
      UNBOUNDED
    } else {
      Self::INLINE_CAPACITY
    };
    byte_schema(generator, limit, limit)
  }
}

/// The schema of the serde representation, as smol-bytes states it: an array of bytes, which a
/// value serializes to, and on input a string as well, whose UTF-8 bytes it takes.
///
/// The default budget's schema is named `LocalBytes`, and each other budget's after its bytes,
/// such as `LocalBytesN64` for [`LocalVecN<u8, 64>`](crate::LocalVecN). On input it states the
/// most bytes that a deserialization takes, the most that an `Rc` holds, its allocation's limit
/// less its two counts, as `maxItems` and `maxLength`. On output it states no limit: a value over a
/// custom owner holds more. A `LocalVec` needs a handle of three machine words or more, so the
/// budgets of one and two words, which have no `LocalVec`, have no schema either.
#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: InlineSize + class::External> JsonSchema for LocalVec<u8, S> {
  fn schema_name() -> Cow<'static, str> {
    name::<S>("LocalBytes")
  }

  fn schema_id() -> Cow<'static, str> {
    id::<S>("LocalBytes")
  }

  fn json_schema(generator: &mut SchemaGenerator) -> Schema {
    byte_schema(generator, UNBOUNDED, MAX_RC_BYTES)
  }
}

// The schema of the bytes as `serialize_bytes` writes them, which JSON writes as an array of
// numbers, and on input a string as well. `written` is the most bytes that a value holds, and
// `read` the most that a deserialization takes, each stated unless it is `UNBOUNDED`. A string of
// at most `read` bytes has at most `read` characters, so `maxLength` holds for every string taken.
fn byte_schema(generator: &mut SchemaGenerator, written: usize, read: usize) -> Schema {
  let items = generator.subschema_for::<u8>();
  if generator.contract().is_deserialize() {
    let mut schema = json_schema!({
      "type": ["array", "string"],
      "items": items,
    });
    if read < UNBOUNDED {
      schema.insert("maxItems".into(), (read as u64).into());
      schema.insert("maxLength".into(), (read as u64).into());
    }
    schema
  } else {
    let mut schema = json_schema!({
      "type": "array",
      "items": items,
    });
    if written < UNBOUNDED {
      schema.insert("maxItems".into(), (written as u64).into());
    }
    schema
  }
}

// The name of a budget's schema: `base` for the default budget, and `base`, `N` and the budget's
// bytes for the others, as their aliases spell them.
fn name<S: InlineSize>(base: &'static str) -> Cow<'static, str> {
  let budget = <S as typenum::Unsigned>::USIZE;
  if budget == <DefaultSize as typenum::Unsigned>::USIZE {
    Cow::Borrowed(base)
  } else {
    Cow::Owned(std::format!("{base}N{budget}"))
  }
}

// A budget's schema differs from every other budget's whenever their limits do, so its identity
// is its name's.
fn id<S: InlineSize>(base: &'static str) -> Cow<'static, str> {
  Cow::Owned(std::format!("packvec::{}", name::<S>(base)))
}

/// The JSON schema of [`Utf8Vec`]: a string, with `maxLength` where bounded.
///
/// The default budget's schema is named `Utf8Bytes`, and each other budget's after its bytes, such
/// as `Utf8BytesN8` for [`Utf8BytesN<8>`](crate::Utf8BytesN). Because each UTF-8 character is at
/// least one byte, a string within `limit` bytes has at most `limit` characters, so `maxLength`
/// holds whenever the budget's byte limit is below `isize::MAX`.
impl<S: InlineSize> JsonSchema for Utf8Vec<S> {
  fn schema_name() -> Cow<'static, str> {
    name::<S>("Utf8Bytes")
  }

  fn schema_id() -> Cow<'static, str> {
    id::<S>("Utf8Bytes")
  }

  fn json_schema(generator: &mut SchemaGenerator) -> Schema {
    let read = Self::copy_limit();
    let written = if S::HANDLE_BYTES >= 3 * size_of::<usize>() {
      UNBOUNDED
    } else {
      read
    };
    utf8_schema(generator, written, read)
  }
}

/// The JSON schema of [`Utf8VecMut`]: a string, with `maxLength` where bounded.
///
/// The default budget's schema is named `Utf8BytesMut`, and each other budget's after its bytes,
/// such as `Utf8BytesMutN8` for [`Utf8BytesMutN<8>`](crate::Utf8BytesMutN). A buffer that cannot
/// grow states its inline capacity as `maxLength`.
impl<S: InlineSize> JsonSchema for Utf8VecMut<S> {
  fn schema_name() -> Cow<'static, str> {
    name::<S>("Utf8BytesMut")
  }

  fn schema_id() -> Cow<'static, str> {
    id::<S>("Utf8BytesMut")
  }

  fn json_schema(generator: &mut SchemaGenerator) -> Schema {
    let limit = if VecMut::<u8, S>::GROWS {
      UNBOUNDED
    } else {
      Self::INLINE_CAPACITY
    };
    utf8_schema(generator, limit, limit)
  }
}

fn utf8_schema(generator: &mut SchemaGenerator, written: usize, read: usize) -> Schema {
  let limit = if generator.contract().is_deserialize() {
    read
  } else {
    written
  };
  let mut schema = json_schema!({
    "type": "string",
  });
  if limit < UNBOUNDED {
    schema.insert("maxLength".into(), (limit as u64).into());
  }
  schema
}
