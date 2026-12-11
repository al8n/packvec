//! The `schemars` integration. Each handle's schema states its serde representation, an array of
//! bytes and on input a string as well, under a name of its budget, with the most bytes that the
//! budget holds where that is fewer than an allocation can hold.

#![cfg(feature = "schemars")]

use packvec::{
  Bytes, BytesMut, BytesMutN, BytesN, Utf8Bytes, Utf8BytesMut, Utf8BytesMutN, Utf8BytesN,
};
#[cfg(any(feature = "std", feature = "alloc"))]
use packvec::{LocalVec, LocalVecN};
use schemars::{JsonSchema, Schema, generate::SchemaSettings};
use serde_json::{Value, json};

// A machine word: the budgets whose class depends on the target's width are written in words.
const WORD: usize = size_of::<usize>();

// Whether a `Vec` has shared ownership, and so takes input past its inline capacity.
const SHARED: bool = cfg!(packvec_atomic);

// Whether a `VecMut` past one word grows past its inline capacity.
const GROWS: bool = cfg!(any(feature = "std", feature = "alloc"));

// The root schema of `T`, for output, or for input with `deserialize`.
fn schema<T: JsonSchema>(deserialize: bool) -> Schema {
  let settings = SchemaSettings::draft2020_12();
  let settings = if deserialize {
    settings.for_deserialize()
  } else {
    settings.for_serialize()
  };
  settings.into_generator().into_root_schema_for::<T>()
}

// The schema of a byte, which a handle's schema takes for its items.
fn byte() -> Value {
  SchemaSettings::draft2020_12()
    .into_generator()
    .subschema_for::<u8>()
    .to_value()
}

// `T`'s schema is titled `title`, and states `written` bytes at most on output and `read` on input,
// or no limit for `None`.
fn check<T: JsonSchema>(title: &str, written: Option<usize>, read: Option<usize>) {
  let output = schema::<T>(false);
  assert_eq!(output.get("title"), Some(&json!(title)));
  assert_eq!(output.get("type"), Some(&json!("array")));
  assert_eq!(output.get("items"), Some(&byte()));
  assert_eq!(
    output.get("maxItems"),
    written.map(|max| json!(max)).as_ref()
  );
  assert_eq!(output.get("maxLength"), None);

  let input = schema::<T>(true);
  assert_eq!(input.get("title"), Some(&json!(title)));
  assert_eq!(input.get("type"), Some(&json!(["array", "string"])));
  assert_eq!(input.get("items"), Some(&byte()));
  assert_eq!(input.get("maxItems"), read.map(|max| json!(max)).as_ref());
  assert_eq!(input.get("maxLength"), read.map(|max| json!(max)).as_ref());
}

#[test]
fn vectors() {
  // Three words and more hold a static window of any length, and take input of any length with
  // shared ownership. Fewer hold their inline bytes alone without it.
  let read = |inline: usize| (!SHARED).then_some(inline);
  check::<Bytes>("Bytes", None, read(Bytes::INLINE_CAPACITY));
  check::<BytesN<0>>("BytesN0", None, read(0));
  check::<BytesN<64>>("BytesN64", None, read(BytesN::<64>::INLINE_CAPACITY));
  let one_word = Some(BytesN::<WORD>::INLINE_CAPACITY);
  check::<BytesN<WORD>>(&format!("BytesN{WORD}"), one_word, one_word);
}

#[test]
fn a_two_word_vector_states_the_length_of_its_vector() {
  // With shared ownership two words hold a vector, of a length short of an allocation's.
  let inline = BytesN::<{ 2 * WORD }>::INLINE_CAPACITY;
  for deserialize in [false, true] {
    let schema = schema::<BytesN<{ 2 * WORD }>>(deserialize);
    assert_eq!(
      schema.get("title"),
      Some(&json!(format!("BytesN{}", 2 * WORD)))
    );
    let max = schema.get("maxItems").and_then(Value::as_u64).unwrap();
    assert_eq!(max > inline as u64, SHARED);
    assert!(max >= inline as u64);
  }
}

#[test]
fn buffers() {
  let max = |inline: usize| (!GROWS).then_some(inline);
  let default = max(BytesMut::INLINE_CAPACITY);
  check::<BytesMut>("BytesMut", default, default);
  check::<BytesMutN<0>>("BytesMutN0", max(0), max(0));
  let wide = max(BytesMutN::<64>::INLINE_CAPACITY);
  check::<BytesMutN<64>>("BytesMutN64", wide, wide);
  let one_word = Some(BytesMutN::<WORD>::INLINE_CAPACITY);
  check::<BytesMutN<WORD>>(&format!("BytesMutN{WORD}"), one_word, one_word);
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn local_vectors() {
  // The most bytes that an `Rc<[u8]>` holds: its two counts and the bytes, padded to the counts'
  // alignment, within `isize::MAX`.
  let rc = (isize::MAX as usize & !(align_of::<usize>() - 1)) - 2 * size_of::<usize>();
  if cfg!(target_pointer_width = "32") {
    assert_eq!(rc, 2_147_483_636);
  }
  // A value over a custom owner holds more than that, so output states no limit.
  check::<LocalVec<u8>>("LocalBytes", None, Some(rc));
  check::<LocalVecN<u8, 0>>("LocalBytesN0", None, Some(rc));
  check::<LocalVecN<u8, 64>>("LocalBytesN64", None, Some(rc));
}

#[test]
fn each_budget_is_its_own_definition() {
  let mut generator = SchemaSettings::draft2020_12().into_generator();
  let default = generator.subschema_for::<Bytes>();
  let one_word = generator.subschema_for::<BytesN<WORD>>();
  let buffer = generator.subschema_for::<BytesMut>();
  assert_eq!(generator.subschema_for::<Bytes>(), default);
  assert_ne!(default, one_word);
  assert_ne!(default, buffer);
  let definitions = generator.definitions();
  assert_eq!(definitions.len(), 3);
  assert!(definitions.contains_key("Bytes"));
  assert!(definitions.contains_key(&format!("BytesN{WORD}")));
  assert!(definitions.contains_key("BytesMut"));
}

fn check_utf8<T: JsonSchema>(title: &str, written: Option<usize>, read: Option<usize>) {
  let output = schema::<T>(false);
  assert_eq!(output.get("title"), Some(&json!(title)));
  assert_eq!(output.get("type"), Some(&json!("string")));
  assert_eq!(output.get("items"), None);
  assert_eq!(
    output.get("maxLength"),
    written.map(|max| json!(max)).as_ref()
  );

  let input = schema::<T>(true);
  assert_eq!(input.get("title"), Some(&json!(title)));
  assert_eq!(input.get("type"), Some(&json!("string")));
  assert_eq!(input.get("items"), None);
  assert_eq!(input.get("maxLength"), read.map(|max| json!(max)).as_ref());
}

#[test]
fn utf8_vectors_and_buffers_have_string_schemas() {
  let read = |inline: usize| (!SHARED).then_some(inline);
  check_utf8::<Utf8Bytes>("Utf8Bytes", None, read(Utf8Bytes::INLINE_CAPACITY));
  check_utf8::<Utf8BytesN<0>>("Utf8BytesN0", None, read(0));
  check_utf8::<Utf8BytesN<64>>(
    "Utf8BytesN64",
    None,
    read(Utf8BytesN::<64>::INLINE_CAPACITY),
  );
  let one_word = Some(Utf8BytesN::<WORD>::INLINE_CAPACITY);
  check_utf8::<Utf8BytesN<WORD>>(&format!("Utf8BytesN{WORD}"), one_word, one_word);

  let mut_max = |inline: usize| (!GROWS).then_some(inline);
  let default = mut_max(Utf8BytesMut::INLINE_CAPACITY);
  check_utf8::<Utf8BytesMut>("Utf8BytesMut", default, default);
  check_utf8::<Utf8BytesMutN<0>>("Utf8BytesMutN0", mut_max(0), mut_max(0));
  let wide = mut_max(Utf8BytesMutN::<64>::INLINE_CAPACITY);
  check_utf8::<Utf8BytesMutN<64>>("Utf8BytesMutN64", wide, wide);
  let one_word_mut = Some(Utf8BytesMutN::<WORD>::INLINE_CAPACITY);
  check_utf8::<Utf8BytesMutN<WORD>>(&format!("Utf8BytesMutN{WORD}"), one_word_mut, one_word_mut);

  let two_word_inline = Utf8BytesN::<{ 2 * WORD }>::INLINE_CAPACITY;
  for deserialize in [false, true] {
    let schema = schema::<Utf8BytesN<{ 2 * WORD }>>(deserialize);
    assert_eq!(
      schema.get("title"),
      Some(&json!(format!("Utf8BytesN{}", 2 * WORD)))
    );
    let max = schema.get("maxLength").and_then(Value::as_u64).unwrap();
    assert_eq!(max > two_word_inline as u64, SHARED);
    assert!(max >= two_word_inline as u64);
  }
}
