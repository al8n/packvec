use core::{
  error::Error as _,
  panic::{RefUnwindSafe, UnwindSafe},
};

use super::{
  ByteIterator, CharIterator, FromJsStringError, FromUint8ArrayError, FromUint8ArrayUtf8Error,
  InvalidUtf16, InvalidUtf16Scalar, WasmBytes, WasmBytesMut, WasmUtf8Bytes, WasmUtf8BytesMut,
  alloc::{format, string::String, string::ToString, vec::Vec as AllocVec},
  decode_utf16_scalar, utf8_vec_from_utf16_units, utf8_vec_mut_from_utf16_units, validate_utf16,
};
use crate::{
  AssocInlineSize, Bytes, BytesMut, TryPutError, TryReserveError, Utf8Bytes, Utf8BytesMut,
  Utf8BytesMutN, Utf8BytesN, WritableSize,
};

const WORD: usize = size_of::<usize>();

fn encode_utf16(s: &str) -> AllocVec<u16> {
  s.encode_utf16().collect()
}

#[test]
fn validate_utf16_boundaries_and_surrogates() {
  assert_eq!(validate_utf16(&[]), Ok(0));
  assert_eq!(validate_utf16(&[0x0000]), Ok(1));
  assert_eq!(validate_utf16(&[0x007F]), Ok(1));
  assert_eq!(validate_utf16(&[0x0080]), Ok(2));
  assert_eq!(validate_utf16(&[0x07FF]), Ok(2));
  assert_eq!(validate_utf16(&[0x0800]), Ok(3));
  assert_eq!(validate_utf16(&[0xD7FF]), Ok(3));
  assert_eq!(validate_utf16(&[0xE000]), Ok(3));
  assert_eq!(validate_utf16(&[0xFFFD]), Ok(3));
  assert_eq!(validate_utf16(&[0xFFFF]), Ok(3));
  assert_eq!(validate_utf16(&[0xD800, 0xDC00]), Ok(4));
  assert_eq!(validate_utf16(&[0xDBFF, 0xDFFF]), Ok(4));

  let sample = "hello é 中 🚀🦀!";
  let units = encode_utf16(sample);
  assert_eq!(validate_utf16(&units), Ok(sample.len()));

  assert_eq!(validate_utf16(&[0xD800]), Err(InvalidUtf16::new(0, 0xD800)));
  assert_eq!(validate_utf16(&[0xDBFF]), Err(InvalidUtf16::new(0, 0xDBFF)));
  assert_eq!(validate_utf16(&[0xDC00]), Err(InvalidUtf16::new(0, 0xDC00)));
  assert_eq!(validate_utf16(&[0xDFFF]), Err(InvalidUtf16::new(0, 0xDFFF)));
  assert_eq!(
    validate_utf16(&[0xDC00, 0xD800]),
    Err(InvalidUtf16::new(0, 0xDC00))
  );
  assert_eq!(
    validate_utf16(&[0xD800, 0x0061]),
    Err(InvalidUtf16::new(0, 0xD800))
  );
  assert_eq!(
    validate_utf16(&[0xD800, 0xD801, 0xDC00]),
    Err(InvalidUtf16::new(0, 0xD800))
  );
  assert_eq!(
    validate_utf16(&[0x0061, 0xD83D, 0xDE80, 0xD800]),
    Err(InvalidUtf16::new(3, 0xD800))
  );
  assert_eq!(
    validate_utf16(&[0x0061, 0xDFFF, 0x0062]),
    Err(InvalidUtf16::new(1, 0xDFFF))
  );
}

#[test]
fn decode_utf16_scalar_valid_and_invalid_cases() {
  assert_eq!(decode_utf16_scalar(&[]), Err(InvalidUtf16Scalar::Empty));
  assert_eq!(decode_utf16_scalar(&[0x0000]), Ok('\0'));
  assert_eq!(decode_utf16_scalar(&[0x0061]), Ok('a'));
  assert_eq!(decode_utf16_scalar(&[0x00E9]), Ok('é'));
  assert_eq!(decode_utf16_scalar(&[0x4E2D]), Ok('中'));
  assert_eq!(decode_utf16_scalar(&[0xD7FF]), Ok('\u{D7FF}'));
  assert_eq!(decode_utf16_scalar(&[0xE000]), Ok('\u{E000}'));
  assert_eq!(decode_utf16_scalar(&[0xFFFF]), Ok('\u{FFFF}'));
  assert_eq!(decode_utf16_scalar(&[0xD800, 0xDC00]), Ok('\u{10000}'));
  assert_eq!(decode_utf16_scalar(&[0xD83D, 0xDE80]), Ok('🚀'));
  assert_eq!(decode_utf16_scalar(&[0xDBFF, 0xDFFF]), Ok('\u{10FFFF}'));

  assert_eq!(
    decode_utf16_scalar(&[0x0061, 0x0062]),
    Err(InvalidUtf16Scalar::MultipleScalars)
  );
  assert_eq!(
    decode_utf16_scalar(&[0xD83D, 0xDE80, 0x0061]),
    Err(InvalidUtf16Scalar::MultipleScalars)
  );
  assert_eq!(
    decode_utf16_scalar(&[0xD83D, 0xDE80, 0xD83E, 0xDD80]),
    Err(InvalidUtf16Scalar::MultipleScalars)
  );

  assert_eq!(
    decode_utf16_scalar(&[0xD800]),
    Err(InvalidUtf16Scalar::InvalidUtf16(InvalidUtf16::new(
      0, 0xD800
    )))
  );
  assert_eq!(
    decode_utf16_scalar(&[0xDC00]),
    Err(InvalidUtf16Scalar::InvalidUtf16(InvalidUtf16::new(
      0, 0xDC00
    )))
  );
  assert_eq!(
    decode_utf16_scalar(&[0xDC00, 0xD800]),
    Err(InvalidUtf16Scalar::InvalidUtf16(InvalidUtf16::new(
      0, 0xDC00
    )))
  );
  assert_eq!(
    decode_utf16_scalar(&[0x0061, 0xD800]),
    Err(InvalidUtf16Scalar::InvalidUtf16(InvalidUtf16::new(
      1, 0xD800
    )))
  );
}

#[test]
fn utf16_to_utf8_handles_inline_heap_and_bounded_budgets() {
  fn check_inline<const N: usize>()
  where
    [u8; N]: AssocInlineSize,
    <[u8; N] as AssocInlineSize>::Size: WritableSize<u8>,
  {
    let cap = Utf8BytesN::<N>::INLINE_CAPACITY;
    assert_eq!(Utf8BytesMutN::<N>::INLINE_CAPACITY, cap);
    let text: String = "a".repeat(cap);
    let units = encode_utf16(&text);

    let imm =
      utf8_vec_from_utf16_units::<<[u8; N] as AssocInlineSize>::Size>(units.len(), |i| units[i])
        .unwrap();
    assert_eq!(imm.as_str(), text.as_str());
    assert!(imm.as_inner().is_inline_storage());

    let mutable =
      utf8_vec_mut_from_utf16_units::<<[u8; N] as AssocInlineSize>::Size>(units.len(), |i| {
        units[i]
      })
      .unwrap();
    assert_eq!(mutable.as_str(), text.as_str());
    assert!(mutable.as_inner().is_inline_storage());
  }

  check_inline::<0>();
  check_inline::<{ WORD }>();
  check_inline::<{ 2 * WORD }>();
  check_inline::<{ 4 * WORD }>();
  check_inline::<64>();

  // One-word handles never grow onto the heap: exceeding inline capacity returns Bounded.
  let one_word_cap = Utf8BytesN::<WORD>::INLINE_CAPACITY;
  let too_long: String = "x".repeat(one_word_cap + 1);
  let too_long_units = encode_utf16(&too_long);

  let imm_err =
    utf8_vec_from_utf16_units::<<[u8; WORD] as AssocInlineSize>::Size>(too_long_units.len(), |i| {
      too_long_units[i]
    })
    .unwrap_err();
  assert!(imm_err.is_capacity());
  assert_eq!(
    imm_err.capacity_error(),
    Some(TryReserveError::Bounded(TryPutError::new(
      one_word_cap + 1,
      one_word_cap
    )))
  );

  let mut_err = utf8_vec_mut_from_utf16_units::<<[u8; WORD] as AssocInlineSize>::Size>(
    too_long_units.len(),
    |i| too_long_units[i],
  )
  .unwrap_err();
  assert!(mut_err.is_capacity());
  assert_eq!(
    mut_err.capacity_error(),
    Some(TryReserveError::Bounded(TryPutError::new(
      one_word_cap + 1,
      one_word_cap
    )))
  );

  // Surrogate errors take precedence even on a zero-inline handle.
  let bad_units = [0x0061_u16, 0xD800];
  let bad_imm =
    utf8_vec_from_utf16_units::<typenum::U0>(bad_units.len(), |i| bad_units[i]).unwrap_err();
  assert_eq!(
    bad_imm,
    FromJsStringError::InvalidUtf16(InvalidUtf16::new(1, 0xD800))
  );

  let bad_mut =
    utf8_vec_mut_from_utf16_units::<typenum::U0>(bad_units.len(), |i| bad_units[i]).unwrap_err();
  assert_eq!(
    bad_mut,
    FromJsStringError::InvalidUtf16(InvalidUtf16::new(1, 0xD800))
  );

  #[cfg(packvec_atomic)]
  {
    let long_text = "🚀🦀 packvec wasm ".repeat(12);
    let long_units = encode_utf16(&long_text);

    let imm_decoded =
      utf8_vec_from_utf16_units::<crate::DefaultSize>(long_units.len(), |i| long_units[i]).unwrap();
    assert_eq!(imm_decoded.as_str(), long_text);
    assert!(!imm_decoded.as_inner().is_inline_storage());
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  {
    let long_text = "🚀🦀 mutable wasm ".repeat(12);
    let long_units = encode_utf16(&long_text);

    let mut_decoded =
      utf8_vec_mut_from_utf16_units::<crate::DefaultSize>(long_units.len(), |i| long_units[i])
        .unwrap();
    assert_eq!(mut_decoded.as_str(), long_text);
    assert!(!mut_decoded.as_inner().is_inline_storage());
  }
}

#[test]
fn error_types_display_source_and_predicates() {
  let utf16_err = InvalidUtf16::new(4, 0xDC01);
  assert_eq!(utf16_err.index(), 4);
  assert_eq!(utf16_err.code_unit(), 0xDC01);
  assert!(utf16_err.source().is_none());
  let msg = utf16_err.to_string();
  assert!(msg.contains("isolated UTF-16 surrogates"));
  assert!(msg.contains("0xDC01"));
  assert!(msg.contains("4"));

  let empty = InvalidUtf16Scalar::Empty;
  assert!(empty.is_empty());
  assert!(!empty.is_multiple_scalars());
  assert!(!empty.is_invalid_utf16());
  assert_eq!(empty.invalid_utf16(), None);
  assert!(empty.source().is_none());
  assert!(empty.to_string().contains("empty"));

  let multi = InvalidUtf16Scalar::MultipleScalars;
  assert!(!multi.is_empty());
  assert!(multi.is_multiple_scalars());
  assert!(!multi.is_invalid_utf16());
  assert_eq!(multi.invalid_utf16(), None);
  assert!(multi.source().is_none());
  assert!(multi.to_string().contains("multiple"));

  let scalar_surrogate = InvalidUtf16Scalar::from(utf16_err);
  assert!(scalar_surrogate.is_invalid_utf16());
  assert_eq!(scalar_surrogate.invalid_utf16(), Some(utf16_err));
  assert_eq!(scalar_surrogate.try_unwrap_invalid_utf16(), Ok(utf16_err));
  assert_eq!(scalar_surrogate.unwrap_invalid_utf16(), utf16_err);
  assert_eq!(empty.try_unwrap_invalid_utf16(), Err(empty));
  assert!(scalar_surrogate.source().is_some());
  assert_eq!(scalar_surrogate.to_string(), msg);

  let js_surrogate = FromJsStringError::from(utf16_err);
  assert!(js_surrogate.is_invalid_utf16());
  assert!(!js_surrogate.is_capacity());
  assert_eq!(js_surrogate.invalid_utf16(), Some(utf16_err));
  assert_eq!(js_surrogate.capacity_error(), None);
  assert_eq!(js_surrogate.try_unwrap_invalid_utf16(), Ok(utf16_err));
  assert_eq!(js_surrogate.unwrap_invalid_utf16(), utf16_err);
  assert_eq!(js_surrogate.try_unwrap_capacity(), Err(js_surrogate));
  assert!(js_surrogate.source().is_some());
  assert_eq!(js_surrogate.to_string(), msg);

  let put_err = TryPutError::new(20, 8);
  let js_cap = FromJsStringError::from(put_err);
  assert!(js_cap.is_capacity());
  assert!(!js_cap.is_invalid_utf16());
  assert_eq!(js_cap.invalid_utf16(), None);
  assert_eq!(
    js_cap.capacity_error(),
    Some(TryReserveError::Bounded(put_err))
  );
  assert_eq!(js_cap.try_unwrap_invalid_utf16(), Err(js_cap));
  assert_eq!(
    js_cap.try_unwrap_capacity(),
    Ok(TryReserveError::Bounded(put_err))
  );
  assert_eq!(js_cap.unwrap_capacity(), TryReserveError::Bounded(put_err));
  assert!(js_cap.source().is_some());
  assert_eq!(js_cap.to_string(), put_err.to_string());

  let js_overflow = FromJsStringError::from(TryReserveError::CapacityOverflow);
  assert!(js_overflow.is_capacity());
  assert_eq!(
    js_overflow.capacity_error(),
    Some(TryReserveError::CapacityOverflow)
  );

  let js_invalid = FromJsStringError::InvalidJsString;
  assert!(js_invalid.is_invalid_js_string());
  assert!(!js_invalid.is_invalid_utf16());
  assert!(!js_invalid.is_capacity());
  assert_eq!(js_invalid.invalid_utf16(), None);
  assert_eq!(js_invalid.capacity_error(), None);
  assert_eq!(js_invalid.try_unwrap_invalid_utf16(), Err(js_invalid));
  assert_eq!(js_invalid.try_unwrap_capacity(), Err(js_invalid));
  assert!(js_invalid.source().is_none());
  assert!(js_invalid.to_string().contains("string"));

  let u8_invalid = FromUint8ArrayError::InvalidUint8Array;
  assert!(u8_invalid.is_invalid_uint8_array());
  assert!(!u8_invalid.is_capacity());
  assert_eq!(u8_invalid.capacity_error(), None);
  assert_eq!(u8_invalid.try_unwrap_capacity(), Err(u8_invalid));
  assert!(u8_invalid.source().is_none());
  assert_eq!(u8_invalid.to_string(), "expected a Uint8Array");

  let u8_cap = FromUint8ArrayError::from(put_err);
  assert!(u8_cap.is_capacity());
  assert!(!u8_cap.is_invalid_uint8_array());
  assert_eq!(
    u8_cap.capacity_error(),
    Some(TryReserveError::Bounded(put_err))
  );
  assert_eq!(
    u8_cap.try_unwrap_capacity(),
    Ok(TryReserveError::Bounded(put_err))
  );
  assert_eq!(u8_cap.unwrap_capacity(), TryReserveError::Bounded(put_err));
  assert!(u8_cap.source().is_some());

  let u8_utf8_invalid = FromUint8ArrayUtf8Error::from(u8_invalid);
  assert!(u8_utf8_invalid.is_invalid_uint8_array());
  assert!(!u8_utf8_invalid.is_invalid_utf8());
  assert!(!u8_utf8_invalid.is_capacity());
  assert_eq!(u8_utf8_invalid.utf8_error(), None);
  assert_eq!(u8_utf8_invalid.capacity_error(), None);
  assert!(u8_utf8_invalid.source().is_none());

  let bad_utf8 = core::str::from_utf8(core::hint::black_box(&[0xFF][..])).unwrap_err();
  let u8_utf8_err = FromUint8ArrayUtf8Error::from(bad_utf8);
  assert!(u8_utf8_err.is_invalid_utf8());
  assert_eq!(u8_utf8_err.utf8_error(), Some(bad_utf8));
  assert_eq!(u8_utf8_err.try_unwrap_invalid_utf8(), Ok(bad_utf8));
  assert_eq!(u8_utf8_err.unwrap_invalid_utf8(), bad_utf8);
  assert!(u8_utf8_err.source().is_some());

  let u8_utf8_cap = FromUint8ArrayUtf8Error::from(u8_cap);
  assert!(u8_utf8_cap.is_capacity());
  assert_eq!(
    u8_utf8_cap.unwrap_capacity(),
    TryReserveError::Bounded(put_err)
  );

  #[cfg(feature = "std")]
  {
    let io1 = std::io::Error::from(utf16_err);
    assert_eq!(io1.kind(), std::io::ErrorKind::InvalidData);
    let io2 = std::io::Error::from(multi);
    assert_eq!(io2.kind(), std::io::ErrorKind::InvalidInput);
    let io3 = std::io::Error::from(js_cap);
    assert_eq!(io3.kind(), std::io::ErrorKind::InvalidInput);
    let io4 = std::io::Error::from(u8_cap);
    assert_eq!(io4.kind(), std::io::ErrorKind::InvalidInput);
    let io5 = std::io::Error::from(u8_utf8_cap);
    assert_eq!(io5.kind(), std::io::ErrorKind::InvalidInput);
  }
}

#[test]
fn wasm_bytes_and_bytes_mut_pure_rust_operations() {
  let empty = WasmBytes::new();
  assert_eq!(empty, WasmBytes::default());
  assert!(empty.is_empty());
  assert_eq!(empty.len(), 0);
  assert!(empty.is_inline());
  assert!(!empty.is_heap());
  assert!(empty.is_unique());
  assert_eq!(empty.remaining(), 0);

  let mut inline = WasmBytes::from_bytes(b"hello!").unwrap();
  assert_eq!(inline.len(), 6);
  assert!(!inline.is_empty());
  assert!(inline.is_inline());
  assert_eq!(inline.as_slice(), b"hello!");
  assert_eq!(inline.as_ref(), b"hello!");
  assert_eq!(inline.to_bytes(), b"hello!");
  assert_eq!(inline.decode_utf8().unwrap(), "hello!");

  let mut iter: ByteIterator = inline.iter();
  assert_eq!(iter.remaining(), 6);
  let mut collected = AllocVec::new();
  while let Some(b) = iter.next_byte() {
    collected.push(b);
  }
  assert_eq!(collected, b"hello!");
  assert_eq!(iter.remaining(), 0);
  assert_eq!(iter.next_byte(), None);

  let sliced = inline.slice(1, 5).unwrap();
  assert_eq!(sliced.as_slice(), b"ello");
  let prefix = inline.split_to(2).unwrap();
  assert_eq!(prefix.as_slice(), b"he");
  assert_eq!(inline.as_slice(), b"llo!");
  let suffix = inline.split_off(2).unwrap();
  assert_eq!(inline.as_slice(), b"ll");
  assert_eq!(suffix.as_slice(), b"o!");

  let mut cloned = suffix.clone_wasm();
  cloned.advance(1).unwrap();
  assert_eq!(cloned.as_slice(), b"!");
  cloned.truncate(0);
  assert!(cloned.is_empty());
  cloned.clear();

  let mut mutable = prefix.to_mutable().unwrap();
  assert_eq!(mutable.as_slice(), b"he");
  mutable.put_slice(b"llo").unwrap();
  mutable.put_bytes(b'!', 2).unwrap();
  assert_eq!(mutable.decode_utf8().unwrap(), "hello!!");

  let mut iter_mut = mutable.iter();
  assert_eq!(iter_mut.remaining(), 7);
  assert_eq!(iter_mut.next_byte(), Some(b'h'));

  mutable.advance(1).unwrap();
  assert!(mutable.try_reclaim(1));
  mutable.reserve(2).unwrap();
  mutable.resize(8, b'?').unwrap();
  assert_eq!(mutable.as_slice(), b"ello!!??");
  mutable.truncate(6);
  assert_eq!(mutable.as_slice(), b"ello!!");

  let mut left = mutable.split_to(4).unwrap();
  assert_eq!(left.as_slice(), b"ello");
  assert_eq!(mutable.as_slice(), b"!!");
  left.unsplit(&mut mutable).unwrap();
  assert_eq!(left.as_slice(), b"ello!!");
  assert!(mutable.is_empty());

  let sub = left.slice(0, 4).unwrap();
  assert_eq!(sub.as_slice(), b"ello");
  let taken = left.split();
  assert!(left.is_empty());
  assert_eq!(taken.as_slice(), b"ello!!");

  let mut to_freeze = taken.clone_wasm();
  let frozen = to_freeze.freeze().unwrap();
  assert!(to_freeze.is_empty());
  assert_eq!(frozen.as_slice(), b"ello!!");

  let mut to_freeze_shared = WasmBytesMut::from_bytes(b"ok").unwrap();
  let frozen_shared = to_freeze_shared.freeze_shared().unwrap();
  assert_eq!(frozen_shared.as_slice(), b"ok");

  let zeroed = WasmBytesMut::zeroed(4).unwrap();
  assert_eq!(zeroed.as_slice(), &[0, 0, 0, 0]);
  let with_cap = WasmBytesMut::with_capacity(4).unwrap();
  assert!(with_cap.capacity() >= 4);

  let raw_bytes: Bytes = frozen.into();
  let wrapped = WasmBytes::from(raw_bytes);
  assert_eq!(wrapped.as_inner().as_slice(), b"ello!!");
  let raw_mut: BytesMut = WasmBytesMut::from_bytes(b"xy").unwrap().into();
  let mut wrapped_mut = WasmBytesMut::from(raw_mut);
  wrapped_mut.as_mut_slice()[0] = b'z';
  assert_eq!(wrapped_mut.as_mut(), b"zy");
  assert_eq!(wrapped_mut.as_inner().as_slice(), b"zy");
}

#[test]
fn wasm_bytes_and_bytes_mut_numeric_getters_and_putters() {
  // Fit inline on both 32-bit (INLINE_CAPACITY == 15) and 64-bit (INLINE_CAPACITY == 31)
  // so this test runs even under `--no-default-features --features wasm`.
  let mut buf = WasmBytesMut::new();
  buf.put_u8(0x12).unwrap();
  buf.put_i8(-7).unwrap();
  buf.put_u16(0x1234).unwrap();
  buf.put_u16_le(0x5678).unwrap();
  buf.put_i16(-1234).unwrap();
  buf.put_i16_le(-5678).unwrap();
  buf.put_u32(0x89AB_CDEF).unwrap();
  assert_eq!(buf.len(), 14);
  assert!(buf.remaining_mut() > 0);

  let mut r = buf.clone_wasm();
  assert_eq!(r.get_u8().unwrap(), 0x12);
  assert_eq!(r.get_i8().unwrap(), -7);
  assert_eq!(r.get_u16().unwrap(), 0x1234);
  assert_eq!(r.get_u16_le().unwrap(), 0x5678);
  assert_eq!(r.get_i16().unwrap(), -1234);
  assert_eq!(r.get_i16_le().unwrap(), -5678);
  assert_eq!(r.get_u32().unwrap(), 0x89AB_CDEF);
  assert_eq!(r.remaining(), 0);

  let mut frozen = buf.freeze().unwrap();
  assert_eq!(frozen.get_u8().unwrap(), 0x12);
  assert_eq!(frozen.get_i8().unwrap(), -7);
  assert_eq!(frozen.get_u16().unwrap(), 0x1234);
  assert_eq!(frozen.get_u16_le().unwrap(), 0x5678);
  assert_eq!(frozen.get_i16().unwrap(), -1234);
  assert_eq!(frozen.get_i16_le().unwrap(), -5678);
  assert_eq!(frozen.get_u32().unwrap(), 0x89AB_CDEF);
  assert_eq!(frozen.remaining(), 0);

  let mut b2 = WasmBytesMut::new();
  b2.put_u32_le(0x0102_0304).unwrap();
  b2.put_i32(-100_000).unwrap();
  b2.put_i32_le(-200_000).unwrap();
  assert_eq!(b2.get_u32_le().unwrap(), 0x0102_0304);
  assert_eq!(b2.get_i32().unwrap(), -100_000);
  assert_eq!(b2.get_i32_le().unwrap(), -200_000);

  let mut b2f = WasmBytes::from_bytes(&[
    0x04, 0x03, 0x02, 0x01, 0xFF, 0xFE, 0x79, 0x60, 0xC0, 0xF2, 0xFC, 0xFF,
  ])
  .unwrap();
  assert_eq!(b2f.get_u32_le().unwrap(), 0x0102_0304);
  assert_eq!(b2f.get_i32().unwrap(), -100_000);
  assert_eq!(b2f.get_i32_le().unwrap(), -200_000);

  let mut b3 = WasmBytesMut::new();
  b3.put_u64(0x0102_0304_0506_0708).unwrap();
  let mut b3f = b3.clone_wasm().freeze().unwrap();
  assert_eq!(b3.get_u64().unwrap(), 0x0102_0304_0506_0708);
  assert_eq!(b3f.get_u64().unwrap(), 0x0102_0304_0506_0708);

  let mut b4 = WasmBytesMut::new();
  b4.put_u64_le(0x0102_0304_0506_0708).unwrap();
  let mut b4f = b4.clone_wasm().freeze().unwrap();
  assert_eq!(b4.get_u64_le().unwrap(), 0x0102_0304_0506_0708);
  assert_eq!(b4f.get_u64_le().unwrap(), 0x0102_0304_0506_0708);

  let mut b5 = WasmBytesMut::new();
  b5.put_i64(-9_000_000_000).unwrap();
  let mut b5f = b5.clone_wasm().freeze().unwrap();
  assert_eq!(b5.get_i64().unwrap(), -9_000_000_000);
  assert_eq!(b5f.get_i64().unwrap(), -9_000_000_000);

  let mut b6 = WasmBytesMut::new();
  b6.put_i64_le(-9_000_000_000).unwrap();
  let mut b6f = b6.clone_wasm().freeze().unwrap();
  assert_eq!(b6.get_i64_le().unwrap(), -9_000_000_000);
  assert_eq!(b6f.get_i64_le().unwrap(), -9_000_000_000);

  let mut bf = WasmBytesMut::new();
  bf.put_f32(1.5).unwrap();
  bf.put_f32_le(-2.25).unwrap();
  let mut bff = bf.clone_wasm().freeze().unwrap();
  assert_eq!(bf.get_f32().unwrap(), 1.5);
  assert_eq!(bf.get_f32_le().unwrap(), -2.25);
  assert_eq!(bff.get_f32().unwrap(), 1.5);
  assert_eq!(bff.get_f32_le().unwrap(), -2.25);

  let mut bd = WasmBytesMut::new();
  bd.put_f64(3.125).unwrap();
  let mut bdf = bd.clone_wasm().freeze().unwrap();
  assert_eq!(bd.get_f64().unwrap(), 3.125);
  assert_eq!(bdf.get_f64().unwrap(), 3.125);

  let mut bd_le = WasmBytesMut::new();
  bd_le.put_f64_le(-6.5).unwrap();
  let mut bd_lef = bd_le.clone_wasm().freeze().unwrap();
  assert_eq!(bd_le.get_f64_le().unwrap(), -6.5);
  assert_eq!(bd_lef.get_f64_le().unwrap(), -6.5);

  let mut bv = WasmBytesMut::new();
  bv.put_uint(0x0001_0203, 3).unwrap();
  bv.put_uint_le(0x0004_0506, 3).unwrap();
  bv.put_uint_ne(0x0007_0809, 3).unwrap();
  bv.put_int(-500, 2).unwrap();
  bv.put_int_le(-600, 2).unwrap();
  bv.put_int_ne(-700, 2).unwrap();
  let mut bvf = bv.clone_wasm().freeze().unwrap();

  assert_eq!(bv.get_uint(3).unwrap(), 0x0001_0203);
  assert_eq!(bv.get_uint_le(3).unwrap(), 0x0004_0506);
  assert_eq!(bv.get_uint_ne(3).unwrap(), 0x0007_0809);
  assert_eq!(bv.get_int(2).unwrap(), -500);
  assert_eq!(bv.get_int_le(2).unwrap(), -600);
  assert_eq!(bv.get_int_ne(2).unwrap(), -700);

  assert_eq!(bvf.get_uint(3).unwrap(), 0x0001_0203);
  assert_eq!(bvf.get_uint_le(3).unwrap(), 0x0004_0506);
  assert_eq!(bvf.get_uint_ne(3).unwrap(), 0x0007_0809);
  assert_eq!(bvf.get_int(2).unwrap(), -500);
  assert_eq!(bvf.get_int_le(2).unwrap(), -600);
  assert_eq!(bvf.get_int_ne(2).unwrap(), -700);
}

#[test]
fn wasm_utf8_bytes_and_utf8_bytes_mut_pure_rust_operations() {
  let empty = WasmUtf8Bytes::new();
  assert_eq!(empty, WasmUtf8Bytes::default());
  assert!(empty.is_empty());
  assert_eq!(empty.byte_length(), 0);
  assert_eq!(empty.char_length(), 0);
  assert!(empty.is_inline());
  assert!(!empty.is_heap());
  assert!(empty.is_unique());

  let mut text = WasmUtf8Bytes::from_bytes("aé🚀".as_bytes()).unwrap();
  assert_eq!(text.as_str(), "aé🚀");
  assert_eq!(text.as_bytes(), "aé🚀".as_bytes());
  assert_eq!(<WasmUtf8Bytes as AsRef<str>>::as_ref(&text), "aé🚀");
  assert_eq!(
    <WasmUtf8Bytes as AsRef<[u8]>>::as_ref(&text),
    "aé🚀".as_bytes()
  );
  assert_eq!(format!("{text}"), "aé🚀");
  assert_eq!(text.to_string_wasm(), "aé🚀");
  assert_eq!(text.to_bytes(), "aé🚀".as_bytes());
  assert_eq!(text.byte_length(), 7);
  assert_eq!(text.remaining_bytes(), 7);
  assert_eq!(text.char_length(), 3);

  let mut chars: CharIterator = text.iter();
  assert_eq!(chars.remaining_bytes(), 7);
  assert_eq!(chars.next_str(), Some("a"));
  assert_eq!(chars.next_str(), Some("é"));
  assert_eq!(chars.next_str(), Some("🚀"));
  assert_eq!(chars.remaining_bytes(), 0);
  assert_eq!(chars.next_str(), None);

  let sub = text.slice_bytes(1, 7).unwrap();
  assert_eq!(sub.as_str(), "é🚀");
  let popped = text.pop();
  assert_eq!(popped.as_deref(), Some("🚀"));
  assert_eq!(text.as_str(), "aé");

  let mut split_src = WasmUtf8Bytes::from_bytes("aé🚀!".as_bytes()).unwrap();
  let left = split_src.split_to_bytes(3).unwrap();
  assert_eq!(left.as_str(), "aé");
  assert_eq!(split_src.as_str(), "🚀!");
  let right = split_src.split_off_bytes(4).unwrap();
  assert_eq!(split_src.as_str(), "🚀");
  assert_eq!(right.as_str(), "!");

  let mut copy = left.clone_wasm();
  copy.advance_bytes(1).unwrap();
  assert_eq!(copy.as_str(), "é");
  copy.truncate_bytes(0).unwrap();
  assert!(copy.is_empty());
  copy.clear();

  let lossy = WasmUtf8Bytes::from_bytes_lossy(b"ok\xff!").unwrap();
  assert_eq!(lossy.as_str(), "ok\u{FFFD}!");

  let mut mutable = WasmUtf8Bytes::from_bytes("aé🚀".as_bytes())
    .unwrap()
    .to_mutable()
    .unwrap();
  assert_eq!(mutable.as_str(), "aé🚀");
  assert_eq!(format!("{mutable}"), "aé🚀");
  assert_eq!(mutable.to_string_wasm(), "aé🚀");
  assert_eq!(mutable.to_bytes(), "aé🚀".as_bytes());
  assert_eq!(mutable.byte_length(), 7);
  assert_eq!(mutable.remaining_bytes(), 7);
  assert_eq!(mutable.char_length(), 3);
  assert!(mutable.capacity() >= 7);

  let mut mut_chars = mutable.iter();
  assert_eq!(mut_chars.next_str(), Some("a"));
  assert_eq!(mut_chars.next_str(), Some("é"));
  assert_eq!(mut_chars.next_str(), Some("🚀"));
  assert_eq!(mut_chars.next_str(), None);

  let removed = mutable.remove_bytes(1).unwrap();
  assert_eq!(removed, "é");
  assert_eq!(mutable.as_str(), "a🚀");
  assert_eq!(mutable.pop().as_deref(), Some("🚀"));
  assert_eq!(mutable.as_str(), "a");

  let mut lossy_mut = WasmUtf8BytesMut::from_bytes_lossy(b"hi\xff!").unwrap();
  assert_eq!(lossy_mut.as_str(), "hi\u{FFFD}!");
  lossy_mut.advance_bytes(2).unwrap();
  assert!(lossy_mut.try_reclaim(2));
  lossy_mut.reserve(2).unwrap();
  lossy_mut.truncate_bytes(3).unwrap();
  assert_eq!(lossy_mut.as_str(), "\u{FFFD}");

  let mut m2 = WasmUtf8BytesMut::from_bytes("ab🚀cd".as_bytes()).unwrap();
  let mut m_left = m2.split_to_bytes(2).unwrap();
  assert_eq!(m_left.as_str(), "ab");
  let mut m_right = m2.split_off_bytes(4).unwrap();
  assert_eq!(m2.as_str(), "🚀");
  assert_eq!(m_right.as_str(), "cd");

  let mut joined = WasmUtf8BytesMut::new();
  joined.unsplit(&mut m_left).unwrap();
  joined.unsplit(&mut m2).unwrap();
  joined.unsplit(&mut m_right).unwrap();
  assert_eq!(joined.as_str(), "ab🚀cd");
  assert!(m_left.is_empty() && m2.is_empty() && m_right.is_empty());

  let m_slice = joined.slice_bytes(2, 6).unwrap();
  assert_eq!(m_slice.as_str(), "🚀");
  let taken = joined.split();
  assert!(joined.is_empty());
  assert_eq!(taken.as_str(), "ab🚀cd");

  let mut cloned_mut = taken.clone_wasm();
  let frozen = cloned_mut.freeze().unwrap();
  assert!(cloned_mut.is_empty());
  assert_eq!(frozen.as_str(), "ab🚀cd");

  let mut shared_mut = WasmUtf8BytesMut::with_capacity(4).unwrap();
  shared_mut.clear();
  let frozen_empty = shared_mut.freeze_shared().unwrap();
  assert!(frozen_empty.is_empty());

  let raw_utf8: Utf8Bytes = frozen.into();
  let wrapped_utf8 = WasmUtf8Bytes::from(raw_utf8);
  assert_eq!(wrapped_utf8.as_inner().as_str(), "ab🚀cd");

  let raw_utf8_mut: Utf8BytesMut = WasmUtf8BytesMut::from_bytes(b"AB").unwrap().into();
  let mut wrapped_utf8_mut = WasmUtf8BytesMut::from(raw_utf8_mut);
  wrapped_utf8_mut.as_mut_str().make_ascii_lowercase();
  assert_eq!(wrapped_utf8_mut.as_str(), "ab");

  #[cfg(packvec_atomic)]
  {
    let mut heap_bytes = super::alloc::vec![b'x'; 80];
    heap_bytes.push(0xFF);
    let heap_lossy = WasmUtf8Bytes::from_bytes_lossy(&heap_bytes).unwrap();
    assert!(heap_lossy.is_heap());
    assert!(heap_lossy.as_str().ends_with('\u{FFFD}'));

    let heap_lossy_mut = WasmUtf8BytesMut::from_bytes_lossy(&heap_bytes).unwrap();
    assert!(heap_lossy_mut.is_heap());
    assert!(heap_lossy_mut.as_str().ends_with('\u{FFFD}'));
  }
}

#[test]
fn wasm_wrappers_and_errors_are_unwind_safe() {
  fn assert_unwind_safe<T: UnwindSafe + RefUnwindSafe>() {}

  assert_unwind_safe::<WasmBytes>();
  assert_unwind_safe::<WasmBytesMut>();
  assert_unwind_safe::<WasmUtf8Bytes>();
  assert_unwind_safe::<WasmUtf8BytesMut>();
  assert_unwind_safe::<ByteIterator>();
  assert_unwind_safe::<CharIterator>();
  assert_unwind_safe::<InvalidUtf16>();
  assert_unwind_safe::<InvalidUtf16Scalar>();
  assert_unwind_safe::<FromJsStringError>();
  assert_unwind_safe::<FromUint8ArrayError>();
  assert_unwind_safe::<FromUint8ArrayUtf8Error>();
}

#[test]
fn uint8_span_oversized_length_reports_capacity_overflow() {
  let oversized = || super::Uint8Span {
    len: (isize::MAX as usize) + 1,
    source: super::Uint8Source::Empty,
  };

  assert_eq!(
    super::vec_from_uint8_span::<crate::DefaultSize>(oversized()),
    Err(TryReserveError::CapacityOverflow)
  );
  assert_eq!(
    super::vec_from_uint8_span::<typenum::U0>(oversized()),
    Err(TryReserveError::CapacityOverflow)
  );
  assert_eq!(
    super::vec_from_uint8_span::<<[u8; WORD] as AssocInlineSize>::Size>(oversized()),
    Err(TryReserveError::CapacityOverflow)
  );

  #[cfg(any(feature = "std", feature = "alloc"))]
  {
    assert_eq!(
      super::vec_mut_from_uint8_span::<crate::DefaultSize>(oversized()),
      Err(TryReserveError::CapacityOverflow)
    );
    assert_eq!(
      super::vec_mut_from_uint8_span::<typenum::U0>(oversized()),
      Err(TryReserveError::CapacityOverflow)
    );
  }

  let bounded_span = super::Uint8Span {
    len: WORD,
    source: super::Uint8Source::Empty,
  };
  assert_eq!(
    super::vec_from_uint8_span::<<[u8; WORD] as AssocInlineSize>::Size>(bounded_span),
    Err(TryReserveError::Bounded(TryPutError::new(WORD, WORD - 1)))
  );
}

#[test]
fn external_view_bounds_reject_high_offsets_and_overflow() {
  assert_eq!(super::validate_external_view_bounds(0.0, 4, 4.0), Ok(0));
  assert_eq!(super::validate_external_view_bounds(16.0, 4, 20.0), Ok(16));
  assert_eq!(
    super::validate_external_view_bounds(f64::from(u32::MAX), 4, 5_000_000_000.0),
    Ok(u32::MAX)
  );

  // Offsets past `u32::MAX`, negative, non-finite, or fractional are rejected as bad views.
  assert!(super::validate_external_view_bounds(4_294_967_296.0, 4, 8_000_000_000.0).is_err());
  assert!(super::validate_external_view_bounds(-1.0, 4, 16.0).is_err());
  assert!(super::validate_external_view_bounds(1.5, 4, 16.0).is_err());
  assert!(super::validate_external_view_bounds(f64::NAN, 4, 16.0).is_err());
  assert!(super::validate_external_view_bounds(f64::INFINITY, 4, 16.0).is_err());

  // Views that extend past their backing buffer (including detached zero-length buffers) fail.
  assert!(super::validate_external_view_bounds(16.0, 5, 20.0).is_err());
  assert!(super::validate_external_view_bounds(0.0, 1, 0.0).is_err());
  assert!(super::validate_external_view_bounds(0.0, 4, -1.0).is_err());
  assert!(super::validate_external_view_bounds(0.0, 4, f64::NAN).is_err());
}
