//! Zero-inline (`U0`) `From` and `TryFrom` conversions paired with the default-budget impls (#51).

use packvec::{Bytes, BytesN, Utf8Bytes, Utf8BytesN, Vec, VecN, typenum::U0};

#[test]
fn static_slice_and_str_u0_conversions_borrow_without_copy() {
  static BYTES: &[u8] = b"hello";
  static NUMBERS: &[u32] = &[10, 20, 30];
  static TEXT: &str = "zero-inline text";

  let bytes_u0: BytesN<0> = BYTES.into();
  assert_eq!(bytes_u0.as_slice(), BYTES);
  assert_eq!(bytes_u0.as_slice().as_ptr(), BYTES.as_ptr());

  let empty_bytes_u0 = BytesN::<0>::from(&b""[..]);
  assert!(empty_bytes_u0.is_empty());
  assert_eq!(empty_bytes_u0.as_slice().as_ptr(), b"".as_ptr());

  let nums_u0 = VecN::<u32, 0>::from(NUMBERS);
  assert_eq!(nums_u0.as_slice(), NUMBERS);
  assert_eq!(nums_u0.as_slice().as_ptr(), NUMBERS.as_ptr());

  let str_bytes_u0 = BytesN::<0>::from(TEXT);
  assert_eq!(str_bytes_u0.as_slice(), TEXT.as_bytes());
  assert_eq!(str_bytes_u0.as_slice().as_ptr(), TEXT.as_ptr());

  let utf8_u0 = Utf8BytesN::<0>::from(TEXT);
  assert_eq!(utf8_u0.as_str(), TEXT);
  assert_eq!(utf8_u0.as_bytes().as_ptr(), TEXT.as_ptr());

  let empty_utf8_u0 = Utf8BytesN::<0>::from("");
  assert!(empty_utf8_u0.is_empty());

  // Generic `impl Into<BytesN<0>>` / `impl Into<Utf8BytesN<0>>` call sites.
  fn accept_bytes(input: impl Into<BytesN<0>>) -> BytesN<0> {
    input.into()
  }
  fn accept_utf8(input: impl Into<Utf8BytesN<0>>) -> Utf8BytesN<0> {
    input.into()
  }
  assert_eq!(accept_bytes(BYTES).as_slice().as_ptr(), BYTES.as_ptr());
  assert_eq!(accept_bytes(TEXT).as_slice().as_ptr(), TEXT.as_ptr());
  assert_eq!(accept_utf8(TEXT).as_bytes().as_ptr(), TEXT.as_ptr());

  // Default-budget aliases continue to infer without extra type annotations.
  assert_eq!(Bytes::from(BYTES), *BYTES);
  assert_eq!(Bytes::from(TEXT), *TEXT.as_bytes());
  assert_eq!(Utf8Bytes::from(TEXT), TEXT);
}

#[test]
#[should_panic(expected = "static slice length exceeds isize::MAX")]
fn static_zst_slice_past_isize_max_panics_for_u0() {
  static OVERSIZED: &[()] = &[(); isize::MAX as usize + 1];
  let _ = Vec::<(), U0>::from(OVERSIZED);
}

#[cfg(packvec_atomic)]
#[test]
fn string_and_thin_vec_u0_conversions_adopt_without_copy() {
  use packvec::ThinVec;

  let empty_string = String::new();
  let empty_u0 = BytesN::<0>::from(empty_string);
  assert!(empty_u0.is_empty());
  assert!(empty_u0.allocator().is_none());

  let owned = String::from("owned string kept at stable address");
  let ptr = owned.as_ptr();
  let adopted = BytesN::<0>::from(owned);
  assert_eq!(adopted.as_slice(), b"owned string kept at stable address");
  assert_eq!(adopted.as_slice().as_ptr(), ptr);

  let short = String::from("hi");
  let short_ptr = short.as_ptr();
  let short_u0 = BytesN::<0>::from(short);
  assert_eq!(short_u0.as_slice(), b"hi");
  assert_eq!(short_u0.as_slice().as_ptr(), short_ptr);

  let empty_thin = ThinVec::<u8>::empty();
  let empty_thin_u0 = BytesN::<0>::from(empty_thin);
  assert!(empty_thin_u0.is_empty());
  assert!(empty_thin_u0.allocator().is_none());

  let thin = ThinVec::from_slice(&[1u32, 2, 3, 4]);
  let thin_ptr = thin.as_slice().as_ptr();
  let thin_u0 = VecN::<u32, 0>::from(thin);
  assert_eq!(thin_u0.as_slice(), &[1, 2, 3, 4]);
  assert_eq!(thin_u0.as_slice().as_ptr(), thin_ptr);

  // Default-budget aliases infer without extra type annotations.
  assert_eq!(Bytes::from(String::from("default")), *b"default");
  assert_eq!(
    Vec::<u32>::from(ThinVec::from_slice(&[5u32, 6])).as_slice(),
    &[5, 6]
  );
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn local_thin_vec_u0_conversion_adopts_without_copy() {
  use packvec::{LocalThinVec, LocalVec, LocalVecN};

  let empty_u0 = LocalVecN::<u8, 0>::from(LocalThinVec::<u8>::empty());
  assert!(empty_u0.is_empty());

  let thin = LocalThinVec::from_slice(&[7u32, 8, 9]);
  let thin_ptr = thin.as_slice().as_ptr();
  let adopted = LocalVecN::<u32, 0>::from(thin);
  assert_eq!(adopted.as_slice(), &[7, 8, 9]);
  assert_eq!(adopted.as_slice().as_ptr(), thin_ptr);
  assert!(adopted.try_into_original_rc().is_err());

  // Default-budget alias infers without extra type annotations.
  let default_local = LocalVec::<u32>::from(LocalThinVec::from_slice(&[10u32, 11]));
  assert_eq!(default_local.as_slice(), &[10, 11]);
}

#[cfg(all(feature = "bytes", packvec_atomic))]
#[test]
fn bytes_crate_u0_conversions_adopt_and_round_trip() {
  use packvec::{BytesMut, BytesMutN, Global, Utf8BytesMut, Utf8BytesMutN};

  // From<bytes::Bytes> for Vec<u8, U0> (#4)
  let empty = BytesN::<0>::from(bytes::Bytes::new());
  assert!(empty.is_empty() && empty.allocator().is_none());

  for payload in [b"hi".as_slice(), &[b'a'; 96][..]] {
    let src = bytes::Bytes::copy_from_slice(payload);
    let ptr = src.as_ptr();
    let u0 = BytesN::<0>::from(src);
    assert_eq!(u0.as_slice(), payload);
    assert_eq!(u0.as_slice().as_ptr(), ptr);
    let back = bytes::Bytes::from(u0);
    assert!(back.is_unique());
    assert_eq!(back.as_ptr(), ptr);
  }

  // From<bytes::BytesMut> for Vec<u8, U0> (#6)
  let empty = BytesN::<0>::from(bytes::BytesMut::new());
  assert!(empty.is_empty() && empty.allocator().is_none());

  for payload in [b"hi".as_slice(), &[b'b'; 96][..]] {
    let src = bytes::BytesMut::from(payload);
    let ptr = src.as_ptr();
    let u0 = BytesN::<0>::from(src);
    assert_eq!(u0.as_slice(), payload);
    assert_eq!(u0.as_slice().as_ptr(), ptr);
    let back = bytes::Bytes::from(u0);
    assert!(back.is_unique());
    assert_eq!(back.as_ptr(), ptr);
  }

  // From<VecMut<u8, U0, A>> for bytes::Bytes (#7)
  let empty_mut = BytesMutN::<0>::new();
  assert!(bytes::Bytes::from(empty_mut).is_empty());

  let mut buf = BytesMutN::<0>::new();
  buf.extend_from_slice(b"mutable zero-inline");
  let ptr = buf.as_slice().as_ptr();
  let frozen = bytes::Bytes::from(buf);
  assert_eq!(frozen.as_ref(), b"mutable zero-inline");
  assert_eq!(frozen.as_ptr(), ptr);

  let mut custom_buf = BytesMutN::<0, Global>::new_in(Global);
  custom_buf.extend_from_slice(b"custom alloc");
  let custom_ptr = custom_buf.as_slice().as_ptr();
  let custom_frozen = bytes::Bytes::from(custom_buf);
  assert_eq!(custom_frozen.as_ref(), b"custom alloc");
  assert_eq!(custom_frozen.as_ptr(), custom_ptr);

  // From<Utf8VecMut<U0, A>> for bytes::Bytes (#8)
  let empty_utf8_mut = Utf8BytesMutN::<0>::new();
  assert!(bytes::Bytes::from(empty_utf8_mut).is_empty());

  let mut utf8_buf = Utf8BytesMutN::<0>::new();
  utf8_buf.push_str("utf8 mutable zero-inline");
  let ptr = utf8_buf.as_bytes().as_ptr();
  let frozen = bytes::Bytes::from(utf8_buf);
  assert_eq!(frozen.as_ref(), b"utf8 mutable zero-inline");
  assert_eq!(frozen.as_ptr(), ptr);

  let mut custom_utf8 = Utf8BytesMutN::<0, Global>::new_in(Global);
  custom_utf8.push_str("utf8 custom");
  let custom_ptr = custom_utf8.as_bytes().as_ptr();
  let custom_frozen = bytes::Bytes::from(custom_utf8);
  assert_eq!(custom_frozen.as_ref(), b"utf8 custom");
  assert_eq!(custom_frozen.as_ptr(), custom_ptr);

  // TryFrom<bytes::Bytes> for Utf8Vec<U0> (#9)
  let src = bytes::Bytes::copy_from_slice(b"valid utf8");
  let ptr = src.as_ptr();
  let text = Utf8BytesN::<0>::try_from(src).unwrap();
  assert_eq!(text.as_str(), "valid utf8");
  assert_eq!(text.as_bytes().as_ptr(), ptr);
  let back = bytes::Bytes::from(text);
  assert!(back.is_unique());
  assert_eq!(back.as_ptr(), ptr);

  let invalid = bytes::Bytes::copy_from_slice(&[0xff, b'x']);
  let invalid_ptr = invalid.as_ptr();
  let err = Utf8BytesN::<0>::try_from(invalid).unwrap_err();
  assert_eq!(err.into_bytes().as_ptr(), invalid_ptr);

  // TryFrom<bytes::BytesMut> for Utf8Vec<U0> (#10)
  let src = bytes::BytesMut::from(&b"valid mut utf8"[..]);
  let ptr = src.as_ptr();
  let text = Utf8BytesN::<0>::try_from(src).unwrap();
  assert_eq!(text.as_str(), "valid mut utf8");
  assert_eq!(text.as_bytes().as_ptr(), ptr);
  let back = bytes::Bytes::from(text);
  assert!(back.is_unique());
  assert_eq!(back.as_ptr(), ptr);

  let invalid_mut = bytes::BytesMut::from(&[0xfe, b'y'][..]);
  let invalid_ptr = invalid_mut.as_ptr();
  let err = Utf8BytesN::<0>::try_from(invalid_mut).unwrap_err();
  assert_eq!(err.into_bytes().as_ptr(), invalid_ptr);

  // Default-budget aliases continue to infer without extra type annotations.
  assert_eq!(Bytes::from(bytes::Bytes::from_static(b"ok")), *b"ok");
  assert_eq!(Bytes::from(bytes::BytesMut::from(&b"ok"[..])), *b"ok");
  assert!(bytes::Bytes::from(BytesMut::new()).is_empty());
  assert!(bytes::Bytes::from(Utf8BytesMut::new()).is_empty());
  assert_eq!(
    Utf8Bytes::try_from(bytes::Bytes::from_static(b"ok")).unwrap(),
    "ok"
  );
  assert_eq!(
    Utf8Bytes::try_from(bytes::BytesMut::from(&b"ok"[..])).unwrap(),
    "ok"
  );
}
