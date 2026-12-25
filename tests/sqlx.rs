//! Integration tests for optional `sqlx` 0.9 `Type`, `Encode`, and `Decode` bindings.

#![cfg(feature = "sqlx")]

#[cfg(any(feature = "std", feature = "alloc"))]
use std::rc::Rc;

use packvec::{
  Bytes, BytesMut, BytesMutN, BytesN, TryPutError, TryReserveError, Utf8Bytes, Utf8BytesMut,
  Utf8BytesMutN, Utf8BytesN,
};
#[cfg(any(feature = "std", feature = "alloc"))]
use packvec::{LocalVec, LocalVecN};
use sqlx::{
  Any, Arguments, Database, Decode, Encode, Type, Value,
  any::{AnyArguments, AnyTypeInfo, AnyTypeInfoKind, AnyValue},
  encode::IsNull,
};

const WORD: usize = size_of::<usize>();
const TWO_WORDS: usize = 2 * WORD;

fn blob_value(bytes: &[u8]) -> (AnyValue, *const u8) {
  let mut args = AnyArguments::default();
  args.add(bytes).unwrap();
  let val = AnyValue {
    kind: args.values.0.pop().unwrap(),
  };
  let ptr = <&[u8] as Decode<'_, Any>>::decode(val.as_ref())
    .unwrap()
    .as_ptr();
  (val, ptr)
}

fn text_value(text: &str) -> (AnyValue, *const u8) {
  let mut args = AnyArguments::default();
  args.add(text).unwrap();
  let val = AnyValue {
    kind: args.values.0.pop().unwrap(),
  };
  let ptr = <&str as Decode<'_, Any>>::decode(val.as_ref())
    .unwrap()
    .as_ptr();
  (val, ptr)
}

fn int_value(n: i32) -> AnyValue {
  let mut args = AnyArguments::default();
  args.add(n).unwrap();
  AnyValue {
    kind: args.values.0.pop().unwrap(),
  }
}

/// Pins the borrowed-slice decode delegates at compile time: callers offering only `&'r [u8]` and
/// `&'r str` satisfy every `Decode` implementation without `std::vec::Vec<u8>` or `String` bounds.
fn _decode_delegates_are_borrows<'r, DB>()
where
  DB: Database,
  &'r [u8]: Decode<'r, DB>,
  &'r str: Decode<'r, DB>,
{
  let _ = <Bytes as Decode<'r, DB>>::decode;
  let _ = <BytesN<0> as Decode<'r, DB>>::decode;
  let _ = <BytesN<WORD> as Decode<'r, DB>>::decode;
  let _ = <BytesN<TWO_WORDS> as Decode<'r, DB>>::decode;
  let _ = <BytesN<64> as Decode<'r, DB>>::decode;
  let _ = <BytesMut as Decode<'r, DB>>::decode;
  let _ = <BytesMutN<0> as Decode<'r, DB>>::decode;
  let _ = <BytesMutN<WORD> as Decode<'r, DB>>::decode;
  let _ = <BytesMutN<TWO_WORDS> as Decode<'r, DB>>::decode;
  let _ = <BytesMutN<64> as Decode<'r, DB>>::decode;
  let _ = <Utf8Bytes as Decode<'r, DB>>::decode;
  let _ = <Utf8BytesN<0> as Decode<'r, DB>>::decode;
  let _ = <Utf8BytesN<WORD> as Decode<'r, DB>>::decode;
  let _ = <Utf8BytesN<TWO_WORDS> as Decode<'r, DB>>::decode;
  let _ = <Utf8BytesN<64> as Decode<'r, DB>>::decode;
  let _ = <Utf8BytesMut as Decode<'r, DB>>::decode;
  let _ = <Utf8BytesMutN<0> as Decode<'r, DB>>::decode;
  let _ = <Utf8BytesMutN<WORD> as Decode<'r, DB>>::decode;
  let _ = <Utf8BytesMutN<TWO_WORDS> as Decode<'r, DB>>::decode;
  let _ = <Utf8BytesMutN<64> as Decode<'r, DB>>::decode;
  #[cfg(any(feature = "std", feature = "alloc"))]
  {
    let _ = <LocalVec<u8> as Decode<'r, DB>>::decode;
    let _ = <LocalVecN<u8, 0> as Decode<'r, DB>>::decode;
    let _ = <LocalVecN<u8, 64> as Decode<'r, DB>>::decode;
  }
}

#[test]
fn type_info_and_compatibility_match_byte_and_text_primitives() {
  let blob_info = AnyTypeInfo {
    kind: AnyTypeInfoKind::Blob,
  };
  let text_info = AnyTypeInfo {
    kind: AnyTypeInfoKind::Text,
  };
  let int_info = AnyTypeInfo {
    kind: AnyTypeInfoKind::Integer,
  };

  assert_eq!(<Bytes as Type<Any>>::type_info(), blob_info);
  assert_eq!(<BytesN<0> as Type<Any>>::type_info(), blob_info);
  assert_eq!(<BytesN<WORD> as Type<Any>>::type_info(), blob_info);
  assert_eq!(<BytesN<64> as Type<Any>>::type_info(), blob_info);
  assert_eq!(<BytesMut as Type<Any>>::type_info(), blob_info);
  assert_eq!(<BytesMutN<WORD> as Type<Any>>::type_info(), blob_info);
  assert!(<Bytes as Type<Any>>::compatible(&blob_info));
  assert!(!<Bytes as Type<Any>>::compatible(&text_info));
  assert!(!<Bytes as Type<Any>>::compatible(&int_info));
  assert!(<BytesMut as Type<Any>>::compatible(&blob_info));
  assert!(!<BytesMut as Type<Any>>::compatible(&text_info));

  assert_eq!(<Utf8Bytes as Type<Any>>::type_info(), text_info);
  assert_eq!(<Utf8BytesN<0> as Type<Any>>::type_info(), text_info);
  assert_eq!(<Utf8BytesN<WORD> as Type<Any>>::type_info(), text_info);
  assert_eq!(<Utf8BytesN<64> as Type<Any>>::type_info(), text_info);
  assert_eq!(<Utf8BytesMut as Type<Any>>::type_info(), text_info);
  assert_eq!(<Utf8BytesMutN<WORD> as Type<Any>>::type_info(), text_info);
  assert!(<Utf8Bytes as Type<Any>>::compatible(&text_info));
  assert!(!<Utf8Bytes as Type<Any>>::compatible(&blob_info));
  assert!(!<Utf8Bytes as Type<Any>>::compatible(&int_info));
  assert!(<Utf8BytesMut as Type<Any>>::compatible(&text_info));
  assert!(!<Utf8BytesMut as Type<Any>>::compatible(&blob_info));

  #[cfg(any(feature = "std", feature = "alloc"))]
  {
    assert_eq!(<LocalVec<u8> as Type<Any>>::type_info(), blob_info);
    assert_eq!(<LocalVecN<u8, WORD> as Type<Any>>::type_info(), blob_info);
    assert_eq!(<LocalVecN<u8, 64> as Type<Any>>::type_info(), blob_info);
    assert!(<LocalVec<u8> as Type<Any>>::compatible(&blob_info));
    assert!(!<LocalVec<u8> as Type<Any>>::compatible(&text_info));
  }
}

#[test]
fn inline_decode_allocates_zero_heap_bytes() {
  let empty_blob = blob_value(b"").0;
  let inline_payload = vec![0x5au8; Bytes::INLINE_CAPACITY];
  let (inline_blob, _) = blob_value(&inline_payload);

  let empty_allocs = allocation_counter::measure(|| {
    let b: Bytes = empty_blob.try_decode().unwrap();
    assert!(b.is_empty());
    let bm: BytesMut = empty_blob.try_decode().unwrap();
    assert!(bm.is_empty());
  });
  assert_eq!(empty_allocs.count_total, 0);

  let inline_allocs = allocation_counter::measure(|| {
    let b = <Bytes as Decode<'_, Any>>::decode(inline_blob.as_ref()).unwrap();
    assert_eq!(b.as_slice(), inline_payload.as_slice());
    let bm = <BytesMut as Decode<'_, Any>>::decode(inline_blob.as_ref()).unwrap();
    assert_eq!(bm.as_slice(), inline_payload.as_slice());
  });
  assert_eq!(inline_allocs.count_total, 0);

  let inline_str = "é".repeat(Utf8Bytes::INLINE_CAPACITY / 2);
  assert_eq!(inline_str.len(), Utf8Bytes::INLINE_CAPACITY);
  let (inline_text, _) = text_value(&inline_str);
  let empty_text = text_value("").0;

  let empty_text_allocs = allocation_counter::measure(|| {
    let s: Utf8Bytes = empty_text.try_decode().unwrap();
    assert!(s.is_empty());
    let sm: Utf8BytesMut = empty_text.try_decode().unwrap();
    assert!(sm.is_empty());
  });
  assert_eq!(empty_text_allocs.count_total, 0);

  let inline_text_allocs = allocation_counter::measure(|| {
    let s = <Utf8Bytes as Decode<'_, Any>>::decode(inline_text.as_ref()).unwrap();
    assert_eq!(s.as_str(), inline_str);
    let sm = <Utf8BytesMut as Decode<'_, Any>>::decode(inline_text.as_ref()).unwrap();
    assert_eq!(sm.as_str(), inline_str);
  });
  assert_eq!(inline_text_allocs.count_total, 0);
}

#[test]
fn encode_and_decode_round_trip_across_handles_slices_and_options() {
  let mut bytes = Bytes::try_copy_from_slice(b"pre:window").unwrap();
  bytes.advance(4);
  assert_eq!(<Bytes as Encode<'_, Any>>::size_hint(&bytes), 6);

  let mut bytes_mut = BytesMut::try_copy_from_slice(b"cut:payload").unwrap();
  bytes_mut.advance(4);
  assert_eq!(<BytesMut as Encode<'_, Any>>::size_hint(&bytes_mut), 7);

  let mut utf8 = Utf8Bytes::try_copy_from_str("skip:aé🦀!").unwrap();
  utf8.advance(5);
  assert_eq!(<Utf8Bytes as Encode<'_, Any>>::size_hint(&utf8), 8);

  let mut utf8_mut = Utf8BytesMut::try_copy_from_str("trim-aé🦀").unwrap();
  utf8_mut.advance(5);
  assert_eq!(<Utf8BytesMut as Encode<'_, Any>>::size_hint(&utf8_mut), 7);

  let mut buf = <Any as Database>::ArgumentBuffer::default();
  assert!(matches!(
    <Bytes as Encode<'_, Any>>::encode_by_ref(&bytes, &mut buf).unwrap(),
    IsNull::No
  ));
  assert!(matches!(
    <BytesMut as Encode<'_, Any>>::encode(bytes_mut.clone(), &mut buf).unwrap(),
    IsNull::No
  ));
  assert!(matches!(
    <Utf8Bytes as Encode<'_, Any>>::encode_by_ref(&utf8, &mut buf).unwrap(),
    IsNull::No
  ));
  assert!(matches!(
    <Utf8BytesMut as Encode<'_, Any>>::encode(utf8_mut.clone(), &mut buf).unwrap(),
    IsNull::No
  ));

  let mut args = AnyArguments::default();
  args.add(&bytes).unwrap();
  args.add(&bytes_mut).unwrap();
  args.add(Some(bytes.clone())).unwrap();
  args.add(Option::<Bytes>::None).unwrap();
  args.add(&utf8).unwrap();
  args.add(&utf8_mut).unwrap();
  args.add(Some(utf8.clone())).unwrap();
  args.add(Option::<Utf8Bytes>::None).unwrap();
  assert_eq!(args.len(), 8);

  let mut values = args
    .values
    .0
    .into_iter()
    .map(|kind| AnyValue { kind })
    .collect::<Vec<_>>();

  let none_utf8: Option<Utf8Bytes> = values.pop().unwrap().try_decode().unwrap();
  assert_eq!(none_utf8, None);

  let some_utf8: Option<Utf8Bytes> = values.pop().unwrap().try_decode().unwrap();
  assert_eq!(some_utf8.as_deref(), Some("aé🦀!"));

  let got_utf8_mut: Utf8BytesMut = values.pop().unwrap().try_decode().unwrap();
  assert_eq!(got_utf8_mut.as_str(), "aé🦀");

  let got_utf8: Utf8Bytes = values.pop().unwrap().try_decode().unwrap();
  assert_eq!(got_utf8.as_str(), "aé🦀!");

  let none_bytes: Option<Bytes> = values.pop().unwrap().try_decode().unwrap();
  assert_eq!(none_bytes, None);

  let some_bytes: Option<Bytes> = values.pop().unwrap().try_decode().unwrap();
  assert_eq!(
    some_bytes.as_ref().map(Bytes::as_slice),
    Some(b"window".as_slice())
  );

  let got_bytes_mut: BytesMut = values.pop().unwrap().try_decode().unwrap();
  assert_eq!(got_bytes_mut.as_slice(), b"payload");

  let got_bytes: Bytes = values.pop().unwrap().try_decode().unwrap();
  assert_eq!(got_bytes.as_slice(), b"window");
}

#[cfg(packvec_atomic)]
#[test]
fn heap_sized_decode_copies_into_distinct_shared_storage() {
  let payload = vec![0xa5u8; 256];
  let (blob, row_ptr) = blob_value(&payload);

  let decoded: Bytes = blob.try_decode().unwrap();
  assert_eq!(decoded.as_slice(), payload.as_slice());
  assert_ne!(decoded.as_slice().as_ptr(), row_ptr);

  let decoded_u0: BytesN<0> = blob.try_decode().unwrap();
  assert_eq!(decoded_u0.as_slice(), payload.as_slice());
  assert_ne!(decoded_u0.as_slice().as_ptr(), row_ptr);

  let decoded_two: BytesN<TWO_WORDS> = blob.try_decode().unwrap();
  assert_eq!(decoded_two.as_slice(), payload.as_slice());
  assert_ne!(decoded_two.as_slice().as_ptr(), row_ptr);

  let decoded_wide: BytesN<64> = blob.try_decode().unwrap();
  assert_eq!(decoded_wide.as_slice(), payload.as_slice());
  assert_ne!(decoded_wide.as_slice().as_ptr(), row_ptr);

  let text_payload = "é🦀".repeat(64);
  let (text, text_row_ptr) = text_value(&text_payload);

  let decoded_text: Utf8Bytes = text.try_decode().unwrap();
  assert_eq!(decoded_text.as_str(), text_payload);
  assert_ne!(decoded_text.as_str().as_ptr(), text_row_ptr);

  let decoded_text_u0: Utf8BytesN<0> = text.try_decode().unwrap();
  assert_eq!(decoded_text_u0.as_str(), text_payload);
  assert_ne!(decoded_text_u0.as_str().as_ptr(), text_row_ptr);

  let decoded_text_two: Utf8BytesN<TWO_WORDS> = text.try_decode().unwrap();
  assert_eq!(decoded_text_two.as_str(), text_payload);
  assert_ne!(decoded_text_two.as_str().as_ptr(), text_row_ptr);

  let decoded_text_wide: Utf8BytesN<64> = text.try_decode().unwrap();
  assert_eq!(decoded_text_wide.as_str(), text_payload);
  assert_ne!(decoded_text_wide.as_str().as_ptr(), text_row_ptr);
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn growable_mutable_and_local_handles_round_trip_heap_columns() {
  let payload = vec![0x3cu8; 256];
  let (blob, row_ptr) = blob_value(&payload);

  let bm: BytesMut = blob.try_decode().unwrap();
  assert_eq!(bm.as_slice(), payload.as_slice());
  assert_ne!(bm.as_slice().as_ptr(), row_ptr);

  let bm_u0: BytesMutN<0> = blob.try_decode().unwrap();
  assert_eq!(bm_u0.as_slice(), payload.as_slice());

  let bm_two: BytesMutN<TWO_WORDS> = blob.try_decode().unwrap();
  assert_eq!(bm_two.as_slice(), payload.as_slice());

  let bm_wide: BytesMutN<64> = blob.try_decode().unwrap();
  assert_eq!(bm_wide.as_slice(), payload.as_slice());

  let local: LocalVec<u8> = blob.try_decode().unwrap();
  assert_eq!(local.as_slice(), payload.as_slice());
  assert_ne!(local.as_slice().as_ptr(), row_ptr);

  let local_u0: LocalVecN<u8, 0> = blob.try_decode().unwrap();
  assert_eq!(local_u0.as_slice(), payload.as_slice());

  let mut local_wide: LocalVecN<u8, 64> = blob.try_decode().unwrap();
  local_wide.advance(16);
  assert_eq!(
    <LocalVecN<u8, 64> as Encode<'_, Any>>::size_hint(&local_wide),
    240
  );

  let mut args = AnyArguments::default();
  args.add(&local_wide).unwrap();
  let encoded = AnyValue {
    kind: args.values.0.pop().unwrap(),
  };
  let round_trip: LocalVec<u8> = encoded.try_decode().unwrap();
  assert_eq!(round_trip.as_slice(), &payload[16..]);

  let empty_local = LocalVec::<u8>::try_from_rc(Rc::from(&b""[..])).unwrap();
  let mut empty_buf = <Any as Database>::ArgumentBuffer::default();
  assert!(matches!(
    <LocalVec<u8> as Encode<'_, Any>>::encode_by_ref(&empty_local, &mut empty_buf).unwrap(),
    IsNull::No
  ));

  let text_payload = "aé🦀".repeat(64);
  let (text, text_row_ptr) = text_value(&text_payload);

  let sm: Utf8BytesMut = text.try_decode().unwrap();
  assert_eq!(sm.as_str(), text_payload);
  assert_ne!(sm.as_str().as_ptr(), text_row_ptr);

  let sm_u0: Utf8BytesMutN<0> = text.try_decode().unwrap();
  assert_eq!(sm_u0.as_str(), text_payload);

  let sm_two: Utf8BytesMutN<TWO_WORDS> = text.try_decode().unwrap();
  assert_eq!(sm_two.as_str(), text_payload);

  let sm_wide: Utf8BytesMutN<64> = text.try_decode().unwrap();
  assert_eq!(sm_wide.as_str(), text_payload);
}

#[test]
fn bounded_budgets_and_mismatched_column_types_return_errors_without_panicking() {
  let cap_one = BytesN::<WORD>::INLINE_CAPACITY;
  let fits_one = vec![b'a'; cap_one];
  let over_one = vec![b'a'; cap_one + 1];

  let ok_one: BytesN<WORD> = blob_value(&fits_one).0.try_decode().unwrap();
  assert_eq!(ok_one.as_slice(), fits_one.as_slice());

  let err =
    <BytesN<WORD> as Decode<'_, Any>>::decode(blob_value(&over_one).0.as_ref()).unwrap_err();
  assert_eq!(
    err.downcast_ref::<TryPutError>(),
    Some(&TryPutError {
      requested: cap_one + 1,
      available: cap_one,
    })
  );

  let err_mut_one =
    <BytesMutN<WORD> as Decode<'_, Any>>::decode(blob_value(&over_one).0.as_ref()).unwrap_err();
  assert_eq!(
    err_mut_one.downcast_ref::<TryReserveError>(),
    Some(&TryReserveError::Bounded(TryPutError {
      requested: cap_one + 1,
      available: cap_one,
    }))
  );

  let str_fits = "x".repeat(Utf8BytesN::<WORD>::INLINE_CAPACITY);
  let str_over = "x".repeat(Utf8BytesN::<WORD>::INLINE_CAPACITY + 1);
  let ok_utf8: Utf8BytesN<WORD> = text_value(&str_fits).0.try_decode().unwrap();
  assert_eq!(ok_utf8.as_str(), str_fits);

  let err_utf8 =
    <Utf8BytesN<WORD> as Decode<'_, Any>>::decode(text_value(&str_over).0.as_ref()).unwrap_err();
  assert_eq!(
    err_utf8.downcast_ref::<TryPutError>(),
    Some(&TryPutError {
      requested: str_over.len(),
      available: Utf8BytesN::<WORD>::INLINE_CAPACITY,
    })
  );

  let err_utf8_mut =
    <Utf8BytesMutN<WORD> as Decode<'_, Any>>::decode(text_value(&str_over).0.as_ref()).unwrap_err();
  assert_eq!(
    err_utf8_mut.downcast_ref::<TryReserveError>(),
    Some(&TryReserveError::Bounded(TryPutError {
      requested: str_over.len(),
      available: Utf8BytesMutN::<WORD>::INLINE_CAPACITY,
    }))
  );

  #[cfg(not(packvec_atomic))]
  {
    let cap_two = BytesN::<TWO_WORDS>::INLINE_CAPACITY;
    let over_two = vec![b'b'; cap_two + 1];
    let err_two =
      <BytesN<TWO_WORDS> as Decode<'_, Any>>::decode(blob_value(&over_two).0.as_ref()).unwrap_err();
    assert_eq!(
      err_two.downcast_ref::<TryPutError>(),
      Some(&TryPutError {
        requested: cap_two + 1,
        available: cap_two,
      })
    );

    let over_default = vec![b'z'; Bytes::INLINE_CAPACITY + 1];
    let err_default =
      <Bytes as Decode<'_, Any>>::decode(blob_value(&over_default).0.as_ref()).unwrap_err();
    assert_eq!(
      err_default.downcast_ref::<TryPutError>(),
      Some(&TryPutError {
        requested: Bytes::INLINE_CAPACITY + 1,
        available: Bytes::INLINE_CAPACITY,
      })
    );
    assert!(blob_value(b"x").0.try_decode::<BytesN<0>>().is_err());

    let over_str_two = "y".repeat(Utf8BytesN::<TWO_WORDS>::INLINE_CAPACITY + 1);
    assert!(
      text_value(&over_str_two)
        .0
        .try_decode::<Utf8BytesN<TWO_WORDS>>()
        .is_err()
    );

    let over_str_default = "z".repeat(Utf8Bytes::INLINE_CAPACITY + 1);
    assert!(
      text_value(&over_str_default)
        .0
        .try_decode::<Utf8Bytes>()
        .is_err()
    );
    assert!(text_value("x").0.try_decode::<Utf8BytesN<0>>().is_err());
  }

  #[cfg(not(any(feature = "std", feature = "alloc")))]
  {
    let over_mut = vec![b'm'; BytesMut::INLINE_CAPACITY + 1];
    assert!(blob_value(&over_mut).0.try_decode::<BytesMut>().is_err());
    let over_str_mut = "m".repeat(Utf8BytesMut::INLINE_CAPACITY + 1);
    assert!(
      text_value(&over_str_mut)
        .0
        .try_decode::<Utf8BytesMut>()
        .is_err()
    );
  }

  // Column type mismatches fail cleanly in both `Value::try_decode` and `Decode::decode`.
  let text = text_value("not-a-blob").0;
  let blob = blob_value(b"\xff\xfe").0;
  let integer = int_value(99);

  assert!(text.try_decode::<Bytes>().is_err());
  assert!(<Bytes as Decode<'_, Any>>::decode(text.as_ref()).is_err());
  assert!(<BytesMut as Decode<'_, Any>>::decode(integer.as_ref()).is_err());
  assert!(blob.try_decode::<Utf8Bytes>().is_err());
  assert!(<Utf8Bytes as Decode<'_, Any>>::decode(blob.as_ref()).is_err());
  assert!(<Utf8BytesMut as Decode<'_, Any>>::decode(blob.as_ref()).is_err());
  #[cfg(any(feature = "std", feature = "alloc"))]
  assert!(<LocalVec<u8> as Decode<'_, Any>>::decode(text.as_ref()).is_err());
}
