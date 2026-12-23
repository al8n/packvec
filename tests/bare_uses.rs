//! Every `const fn` in a `const` item, and every alias without its parameters. It holds that a new
//! parameter with a default does not break the inference of a bare use.

#![allow(
  clippy::declare_interior_mutable_const,
  clippy::borrow_interior_mutable_const,
  reason = "each constant is a value that no use changes"
)]

use packvec::{
  Bytes, BytesMut, BytesMutN, BytesN, ThinVec, Utf8Bytes, Utf8BytesMut, Utf8BytesMutN, Utf8BytesN,
  Utf8Vec, Utf8VecMut, Vec, VecMut, VecMutN, VecN, typenum::U0,
};
use std::hint::black_box;

const NEW: Vec<u16> = Vec::new();
const STATIC: Bytes = Bytes::from_static(b"static");
const TRY_STATIC: Option<Bytes> = Bytes::try_from_static(b"static");
const EMPTY: Vec<String, U0> = Vec::empty();
const NEW_MUT: BytesMut = BytesMut::new();
const EMPTY_MUT: VecMut<String, U0> = VecMut::empty();
const UTF8: Utf8Bytes = Utf8Bytes::new();
const UTF8_STATIC: Utf8Bytes = Utf8Bytes::from_static("static");
const UTF8_TRY_STATIC: Option<Utf8Bytes> = Utf8Bytes::try_from_static("static");
const UTF8_EMPTY: Utf8Vec<U0> = Utf8Vec::empty();
const UTF8_MUT: Utf8BytesMut = Utf8BytesMut::new();
const UTF8_EMPTY_MUT: Utf8VecMut<U0> = Utf8VecMut::empty();
// SAFETY: No byte is valid UTF-8.
const UTF8_UNCHECKED: Utf8Bytes = unsafe { Utf8Bytes::from_utf8_unchecked(Bytes::new()) };
// SAFETY: No byte is valid UTF-8.
const UTF8_MUT_UNCHECKED: Utf8BytesMut =
  unsafe { Utf8BytesMut::from_utf8_unchecked(BytesMut::new()) };
const THIN: ThinVec<String> = ThinVec::new();
const THIN_EMPTY: ThinVec<String> = ThinVec::empty();
const CAPACITIES: [usize; 4] = [
  Bytes::INLINE_CAPACITY,
  BytesMut::INLINE_CAPACITY,
  Utf8Bytes::INLINE_CAPACITY,
  Utf8BytesMut::INLINE_CAPACITY,
];

const fn lengths(bytes: &Bytes, text: &Utf8Bytes) -> [(usize, bool); 2] {
  [
    (bytes.len(), bytes.is_empty()),
    (text.len(), text.is_empty()),
  ]
}

const fn inner(text: &Utf8Bytes) -> &Bytes {
  text.as_inner()
}

const fn inner_mut(text: &Utf8BytesMut) -> &BytesMut {
  text.as_inner()
}

#[test]
fn const_functions_stay_const() {
  assert!(NEW.is_empty() && EMPTY.is_empty());
  assert!(NEW_MUT.is_empty() && EMPTY_MUT.is_empty());
  assert_eq!(lengths(&STATIC, &UTF8_STATIC), [(6, false); 2]);
  assert_eq!(TRY_STATIC, Some(STATIC));
  assert_eq!(UTF8_TRY_STATIC, Some(UTF8_STATIC));
  assert!(UTF8.is_empty() && UTF8_EMPTY.is_empty());
  assert!(UTF8_MUT.is_empty() && UTF8_EMPTY_MUT.is_empty());
  assert!(UTF8_UNCHECKED.is_empty() && UTF8_MUT_UNCHECKED.is_empty());
  assert!(THIN.is_empty() && THIN_EMPTY.is_empty());
  assert!(CAPACITIES.iter().all(|&capacity| capacity == CAPACITIES[0]));
  assert!(inner(&UTF8).is_empty() && inner_mut(&UTF8_MUT).is_empty());
}

#[test]
fn bare_aliases_infer() {
  let _ = black_box((Bytes::new(), Bytes::default(), Bytes::try_from_slice(b"ab")));
  let _ = black_box((
    BytesMut::new(),
    BytesMut::default(),
    BytesMut::with_capacity(8),
  ));
  let _ = black_box((BytesMut::zeroed(8), BytesMut::try_from_slice(b"ab")));
  let _ = black_box((BytesN::<8>::new(), BytesMutN::<8>::new()));
  let _ = black_box((VecN::<u16, 32>::new(), VecMutN::<u16, 32>::INLINE_CAPACITY));
  let _ = black_box((
    VecMut::<u8>::new(),
    VecMut::<u8, U0>::new(),
    Vec::<u8>::new(),
  ));
  let _ = black_box((Utf8Bytes::new(), Utf8Bytes::default(), Utf8Vec::<U0>::new()));
  let _ = black_box((Utf8BytesMut::with_capacity(8), Utf8BytesMut::default()));
  let _ = black_box((Utf8BytesN::<16>::new(), Utf8BytesMutN::<16>::new()));
  let collected = b"ab".iter().copied().collect::<BytesMut>();
  assert_eq!(collected, *b"ab");
  let inferred: BytesMut = b"ab".iter().collect();
  assert_eq!(inferred, collected);
  assert_eq!(inferred.clone().freeze(), Bytes::from_static(b"ab"));
}

#[test]
fn the_methods_of_the_buffer_traits_infer() {
  use packvec::{Buf, BufMut};

  let bytes = Bytes::from_static(b"ab");
  assert_eq!(
    (Bytes::remaining(&bytes), Bytes::chunk(&bytes)),
    (2, &b"ab"[..])
  );
  let mut buffer = BytesMut::new();
  BytesMut::put_u8(&mut buffer, 1);
  assert_eq!(BytesMut::remaining(&buffer), 1);
  assert!(BytesMut::remaining_mut(&buffer) > 0);
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn bare_aliases_infer_with_an_allocator() {
  use packvec::{LocalThinVec, LocalVec};

  const LOCAL_THIN: LocalThinVec<String> = LocalThinVec::new();
  const LOCAL_THIN_EMPTY: LocalThinVec<String> = LocalThinVec::empty();
  const fn length(vector: &LocalVec<u8>) -> (usize, bool) {
    (vector.len(), vector.is_empty())
  }

  assert!(LOCAL_THIN.is_empty() && LOCAL_THIN_EMPTY.is_empty());
  assert_eq!(length(&LocalVec::from_rc([1u8, 2].into())), (2, false));
  assert_eq!(BytesMut::from(&b"ab"[..]), *b"ab");
  assert_eq!(VecMut::<_, U0>::from(vec![1, 2]), [1, 2]);
  assert_eq!(BytesMut::try_from_vec(vec![1, 2]).unwrap(), [1, 2]);
  let values: std::vec::Vec<u8> = BytesMut::from(&b"ab"[..]).into();
  assert_eq!(values, b"ab");
  assert_eq!([1, 2].into_iter().collect::<LocalThinVec<u8>>(), [1, 2]);
}

// A trait with a function that takes no handle stays on the default allocator, so that these infer.

#[cfg(feature = "schemars")]
#[test]
fn a_bare_schema_infers() {
  use schemars::JsonSchema;
  assert_eq!(Bytes::schema_name(), "Bytes");
  assert_eq!(Utf8Bytes::schema_name(), "Utf8Bytes");
}

#[cfg(feature = "serde")]
#[test]
fn a_bare_deserialize_infers() {
  use serde_core::Deserialize;
  let mut input = serde_json::Deserializer::from_str("[97, 98]");
  assert_eq!(Bytes::deserialize(&mut input).unwrap(), *b"ab");
  let mut input = serde_json::Deserializer::from_str("\"ab\"");
  assert_eq!(Utf8Bytes::deserialize(&mut input).unwrap(), *"ab");
}

#[cfg(feature = "borsh")]
#[test]
fn a_bare_deserialize_reader_infers() {
  use borsh::BorshDeserialize;
  let input = b"\x02\0\0\0ab";
  assert_eq!(Bytes::deserialize_reader(&mut &input[..]).unwrap(), *b"ab");
  assert_eq!(
    BytesMut::deserialize_reader(&mut &input[..]).unwrap(),
    *b"ab"
  );
}

#[cfg(feature = "arbitrary")]
#[test]
fn a_bare_arbitrary_infers() {
  use arbitrary::{Arbitrary, Unstructured};
  let mut data = Unstructured::new(&[1; 64]);
  assert!(Bytes::arbitrary(&mut data).is_ok());
  assert!(Utf8Bytes::arbitrary(&mut data).is_ok());
}

// The constant names no allocator, so it needs the type written out, which applies the default.
#[cfg(feature = "vitrina")]
#[test]
fn a_named_viewer_infers() {
  use vitrina::ConstViewableMut;
  let _ = black_box(<Bytes as ConstViewableMut>::VIEWER_MUT);
  let _ = black_box(<Utf8Bytes as ConstViewableMut>::VIEWER_MUT);
  #[cfg(any(feature = "std", feature = "alloc"))]
  let _ = black_box(<packvec::LocalVec<u8> as ConstViewableMut>::VIEWER_MUT);
}
