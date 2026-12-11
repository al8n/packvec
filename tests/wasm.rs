//! Integration tests for optional `wasm` (`wasm-bindgen` + `js-sys`) interoperability.

#![cfg(feature = "wasm")]

use js_sys::{JsString, Uint8Array};
use packvec::{
  Bytes, BytesMut, BytesMutN, BytesN, FromBytesError, ThinVec, TryPutError, Utf8Bytes,
  Utf8BytesMut, Utf8BytesMutN, Utf8BytesN,
  wasm::{
    FromJsStringError, InvalidUtf16, InvalidUtf16Scalar, WasmBytes, WasmBytesMut, WasmUtf8Bytes,
    WasmUtf8BytesMut, decode_utf16_scalar, validate_utf16,
  },
};
#[cfg(any(feature = "std", feature = "alloc"))]
use packvec::{LocalThinVec, LocalVec, LocalVecN};
use wasm_bindgen::JsValue;

const WORD: usize = size_of::<usize>();

#[cfg_attr(not(target_arch = "wasm32"), test)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn utf16_single_unit_exhaustive_oracle() {
  #[cfg(not(miri))]
  let ranges: &[(u16, u16)] = &[(0x0000, 0xFFFF)];
  #[cfg(miri)]
  let ranges: &[(u16, u16)] = &[
    (0x0000, 0x00FF),
    (0x07F0, 0x0810),
    (0xD7F0, 0xE010),
    (0xFFF0, 0xFFFF),
  ];

  for &(start, end) in ranges {
    for unit in start..=end {
      let slice = [unit];
      match char::from_u32(u32::from(unit)) {
        Some(ch) => {
          assert_eq!(validate_utf16(&slice), Ok(ch.len_utf8()));
          assert_eq!(decode_utf16_scalar(&slice), Ok(ch));
        }
        None => {
          let expected = InvalidUtf16::new(0, unit);
          assert_eq!(validate_utf16(&slice), Err(expected));
          assert_eq!(
            decode_utf16_scalar(&slice),
            Err(InvalidUtf16Scalar::InvalidUtf16(expected))
          );
        }
      }
    }
  }
}

#[cfg_attr(not(target_arch = "wasm32"), test)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn trait_conversions_compile_across_budgets_and_tiers() {
  fn assert_from<Src, Dst: From<Src>>() {}
  fn assert_try_from<Src, Dst: TryFrom<Src, Error = Err>, Err>() {}

  // Outgoing conversions to `Uint8Array`, `JsString`, and `JsValue` across budgets.
  assert_from::<&Bytes, Uint8Array>();
  assert_from::<Bytes, Uint8Array>();
  assert_from::<Bytes, JsValue>();
  assert_from::<&BytesN<0>, Uint8Array>();
  assert_from::<BytesN<0>, Uint8Array>();
  assert_from::<BytesN<0>, JsValue>();
  assert_from::<&BytesN<WORD>, Uint8Array>();
  assert_from::<BytesN<WORD>, Uint8Array>();
  assert_from::<BytesN<WORD>, JsValue>();
  assert_from::<&BytesN<64>, Uint8Array>();
  assert_from::<BytesN<64>, JsValue>();

  assert_from::<&BytesMut, Uint8Array>();
  assert_from::<BytesMut, Uint8Array>();
  assert_from::<BytesMut, JsValue>();
  assert_from::<&BytesMutN<0>, Uint8Array>();
  assert_from::<BytesMutN<0>, JsValue>();
  assert_from::<&BytesMutN<WORD>, Uint8Array>();
  assert_from::<BytesMutN<WORD>, JsValue>();

  assert_from::<&Utf8Bytes, Uint8Array>();
  assert_from::<Utf8Bytes, Uint8Array>();
  assert_from::<&Utf8Bytes, JsString>();
  assert_from::<Utf8Bytes, JsString>();
  assert_from::<Utf8Bytes, JsValue>();
  assert_from::<&Utf8BytesN<0>, JsString>();
  assert_from::<Utf8BytesN<WORD>, JsString>();
  assert_from::<Utf8BytesN<WORD>, JsValue>();

  assert_from::<&Utf8BytesMut, Uint8Array>();
  assert_from::<Utf8BytesMut, Uint8Array>();
  assert_from::<&Utf8BytesMut, JsString>();
  assert_from::<Utf8BytesMut, JsString>();
  assert_from::<Utf8BytesMut, JsValue>();
  assert_from::<&Utf8BytesMutN<0>, JsString>();
  assert_from::<Utf8BytesMutN<WORD>, JsString>();
  assert_from::<Utf8BytesMutN<WORD>, JsValue>();

  assert_from::<&ThinVec<u8>, Uint8Array>();
  assert_from::<ThinVec<u8>, Uint8Array>();
  assert_from::<ThinVec<u8>, JsValue>();

  #[cfg(any(feature = "std", feature = "alloc"))]
  {
    assert_from::<&LocalVec<u8>, Uint8Array>();
    assert_from::<LocalVec<u8>, Uint8Array>();
    assert_from::<LocalVec<u8>, JsValue>();
    assert_from::<&LocalVecN<u8, 0>, Uint8Array>();
    assert_from::<LocalVecN<u8, 0>, JsValue>();

    assert_from::<&LocalThinVec<u8>, Uint8Array>();
    assert_from::<LocalThinVec<u8>, Uint8Array>();
    assert_from::<LocalThinVec<u8>, JsValue>();

    assert_try_from::<&Uint8Array, LocalVec<u8>, TryPutError>();
    assert_try_from::<Uint8Array, LocalVec<u8>, TryPutError>();
    assert_try_from::<&Uint8Array, LocalVecN<u8, 0>, TryPutError>();
  }

  // Incoming `Uint8Array` conversions across `packvec_atomic` and `std`/`alloc` tiers.
  #[cfg(packvec_atomic)]
  {
    assert_from::<&Uint8Array, Bytes>();
    assert_from::<Uint8Array, Bytes>();
    assert_from::<&Uint8Array, BytesN<0>>();
    assert_from::<Uint8Array, BytesN<64>>();
  }
  #[cfg(not(packvec_atomic))]
  {
    assert_try_from::<&Uint8Array, Bytes, TryPutError>();
    assert_try_from::<Uint8Array, Bytes, TryPutError>();
    assert_try_from::<&Uint8Array, BytesN<WORD>, TryPutError>();
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  {
    assert_from::<&Uint8Array, BytesMut>();
    assert_from::<Uint8Array, BytesMut>();
    assert_from::<&Uint8Array, BytesMutN<0>>();
    assert_from::<Uint8Array, BytesMutN<{ 2 * WORD }>>();
  }
  #[cfg(not(any(feature = "std", feature = "alloc")))]
  {
    assert_try_from::<&Uint8Array, BytesMut, TryPutError>();
    assert_try_from::<Uint8Array, BytesMut, TryPutError>();
    assert_try_from::<&Uint8Array, BytesMutN<WORD>, TryPutError>();
  }

  // Incoming `Uint8Array` -> `Utf8Vec`/`Utf8VecMut` and `JsString` -> all 4 handles.
  assert_try_from::<&Uint8Array, Utf8Bytes, FromBytesError>();
  assert_try_from::<Uint8Array, Utf8Bytes, FromBytesError>();
  assert_try_from::<&Uint8Array, Utf8BytesN<WORD>, FromBytesError>();
  assert_try_from::<&Uint8Array, Utf8BytesMut, FromBytesError>();
  assert_try_from::<Uint8Array, Utf8BytesMut, FromBytesError>();
  assert_try_from::<&Uint8Array, Utf8BytesMutN<WORD>, FromBytesError>();

  assert_try_from::<&JsString, Bytes, FromJsStringError>();
  assert_try_from::<JsString, Bytes, FromJsStringError>();
  assert_try_from::<&JsString, BytesN<WORD>, FromJsStringError>();
  assert_try_from::<&JsString, BytesMut, FromJsStringError>();
  assert_try_from::<JsString, BytesMut, FromJsStringError>();
  assert_try_from::<&JsString, BytesMutN<WORD>, FromJsStringError>();
  assert_try_from::<&JsString, Utf8Bytes, FromJsStringError>();
  assert_try_from::<JsString, Utf8Bytes, FromJsStringError>();
  assert_try_from::<&JsString, Utf8BytesN<WORD>, FromJsStringError>();
  assert_try_from::<&JsString, Utf8BytesMut, FromJsStringError>();
  assert_try_from::<JsString, Utf8BytesMut, FromJsStringError>();
  assert_try_from::<&JsString, Utf8BytesMutN<WORD>, FromJsStringError>();
}

#[cfg_attr(not(target_arch = "wasm32"), test)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn wrapper_inner_accessors_and_storage_tiers() {
  let mut wb = WasmBytes::from_bytes(b"packvec").unwrap();
  wb.as_inner_mut().advance(4);
  assert_eq!(wb.into_inner().as_slice(), b"vec");

  let mut wbm = WasmBytesMut::from_bytes(b"pack").unwrap();
  wbm.as_inner_mut().extend_from_slice(b"vec");
  assert_eq!(wbm.into_inner().as_slice(), b"packvec");

  let mut wu = WasmUtf8Bytes::from_bytes(b"packvec").unwrap();
  wu.as_inner_mut().advance(4);
  assert_eq!(wu.into_inner().as_str(), "vec");

  let mut wum = WasmUtf8BytesMut::from_bytes(b"pack").unwrap();
  wum.as_inner_mut().push_str("vec");
  assert_eq!(wum.into_inner().as_str(), "packvec");

  #[cfg(all(feature = "std", not(miri)))]
  {
    let allocs = allocation_counter::measure(|| {
      let b = WasmBytes::from_bytes(b"short").unwrap();
      assert!(b.is_inline());
      let u = WasmUtf8Bytes::from_bytes(b"short").unwrap();
      assert!(u.is_inline());
    });
    assert_eq!(allocs.count_total, 0);
  }

  #[cfg(packvec_atomic)]
  {
    let long = [b'z'; 96];
    let wb_heap = WasmBytes::from_bytes(&long).unwrap();
    assert!(wb_heap.is_heap());
    assert!(!wb_heap.is_inline());
    assert!(wb_heap.is_unique());
    let wb_clone = wb_heap.clone_wasm();
    assert!(!wb_heap.is_unique());
    assert_eq!(wb_clone.as_slice(), &long[..]);

    let mut wbm_heap = WasmBytesMut::from_bytes(&long).unwrap();
    assert!(wbm_heap.is_heap());
    let mut left = wbm_heap.split_to(32).unwrap();
    // Adjacent heap windows from the same allocation merge in place without copying.
    let ptr_before = left.as_slice().as_ptr();
    left.unsplit(wbm_heap).unwrap();
    assert_eq!(left.as_slice().as_ptr(), ptr_before);
    assert_eq!(left.len(), 96);
  }
}

#[cfg(target_arch = "wasm32")]
mod wasm32_js_tests {
  use js_sys::{JsString, Reflect, Uint8Array};
  use packvec::{
    Bytes, BytesMut, BytesMutN, BytesN, FromBytesError, ThinVec, TryPutError, TryReserveError,
    Utf8Bytes, Utf8BytesMut, Utf8BytesMutN, Utf8BytesN,
    wasm::{
      FromJsStringError, InvalidUtf16, InvalidUtf16Scalar, WasmBytes, WasmBytesMut, WasmUtf8Bytes,
      WasmUtf8BytesMut, js_string_to_char, js_string_to_string,
    },
  };
  #[cfg(any(feature = "std", feature = "alloc"))]
  use packvec::{LocalThinVec, LocalVec};
  use wasm_bindgen::{JsCast, JsValue};
  use wasm_bindgen_test::wasm_bindgen_test;

  const WORD: usize = size_of::<usize>();

  #[wasm_bindgen_test]
  fn uint8_array_roundtrips_and_inline_zero_alloc() {
    let short = b"inline-wasm";
    let js_short = Uint8Array::from(&short[..]);

    #[cfg(feature = "std")]
    {
      let info = allocation_counter::measure(|| {
        let b = Bytes::try_from_uint8_array(&js_short).unwrap();
        assert_eq!(b.as_slice(), short);
      });
      assert_eq!(info.count_total, 0);
    }

    let b = Bytes::try_from_uint8_array(&js_short).unwrap();
    assert_eq!(b.as_slice(), short);
    assert_eq!(b.to_uint8_array().to_vec(), short);
    assert_eq!(Uint8Array::from(&b).to_vec(), short);
    assert_eq!(Uint8Array::from(b.clone()).to_vec(), short);
    let jv = JsValue::from(b);
    assert_eq!(jv.dyn_into::<Uint8Array>().unwrap().to_vec(), short);

    let mut bm = BytesMut::try_from_uint8_array(&js_short).unwrap();
    bm.extend_from_slice(b"!");
    assert_eq!(bm.to_uint8_array().to_vec(), b"inline-wasm!");
    assert_eq!(Uint8Array::from(&bm).to_vec(), b"inline-wasm!");
    let jv_mut = JsValue::from(bm);
    assert_eq!(
      jv_mut.dyn_into::<Uint8Array>().unwrap().to_vec(),
      b"inline-wasm!"
    );

    // Empty `Uint8Array` roundtrip.
    let js_empty = Uint8Array::new_with_length(0);
    assert!(Bytes::try_from_uint8_array(&js_empty).unwrap().is_empty());
    assert!(
      BytesMut::try_from_uint8_array(&js_empty)
        .unwrap()
        .is_empty()
    );
    assert!(
      Utf8Bytes::try_from_uint8_array(&js_empty)
        .unwrap()
        .is_empty()
    );
    assert!(
      Utf8BytesMut::try_from_uint8_array(&js_empty)
        .unwrap()
        .is_empty()
    );

    // Bounded one-word handle rejects inputs exceeding inline capacity.
    let one_word_cap = BytesN::<WORD>::INLINE_CAPACITY;
    let over = std::vec![0xAB_u8; one_word_cap + 1];
    let js_over = Uint8Array::from(over.as_slice());
    assert_eq!(
      BytesN::<WORD>::try_from_uint8_array(&js_over),
      Err(TryPutError {
        requested: one_word_cap + 1,
        available: one_word_cap,
      })
    );
    assert_eq!(
      BytesMutN::<WORD>::try_from_uint8_array(&js_over),
      Err(TryReserveError::Bounded(TryPutError {
        requested: one_word_cap + 1,
        available: one_word_cap,
      }))
    );

    // Invalid UTF-8 bytes in `Uint8Array` are rejected for `Utf8Bytes` and `Utf8BytesMut`.
    let js_bad_utf8 = Uint8Array::from(&b"hello\xFFworld"[..]);
    assert!(matches!(
      Utf8Bytes::try_from(&js_bad_utf8),
      Err(FromBytesError::InvalidUtf8(_))
    ));
    assert!(matches!(
      Utf8BytesMut::try_from(js_bad_utf8),
      Err(FromBytesError::InvalidUtf8(_))
    ));

    let empty_thin = ThinVec::<u8>::empty();
    assert!(Uint8Array::from(&empty_thin).to_vec().is_empty());
    assert!(
      JsValue::from(empty_thin)
        .dyn_into::<Uint8Array>()
        .unwrap()
        .to_vec()
        .is_empty()
    );

    #[cfg(any(feature = "std", feature = "alloc"))]
    {
      let long: std::vec::Vec<u8> = (0_u8..120).collect();
      let js_long = Uint8Array::from(long.as_slice());

      let bm_long = BytesMut::from(&js_long);
      assert_eq!(bm_long.as_slice(), long.as_slice());

      let local = LocalVec::<u8>::try_from(&js_long).unwrap();
      assert_eq!(local.as_slice(), long.as_slice());
      assert_eq!(Uint8Array::from(&local).to_vec(), long);
      assert_eq!(
        JsValue::from(local)
          .dyn_into::<Uint8Array>()
          .unwrap()
          .to_vec(),
        long
      );

      let local_empty = LocalVec::<u8>::try_from(&js_empty).unwrap();
      assert!(local_empty.is_empty());

      let local_thin = LocalThinVec::<u8>::from_slice(&[1, 2, 3, 4]);
      assert_eq!(Uint8Array::from(&local_thin).to_vec(), &[1, 2, 3, 4]);
      assert_eq!(
        JsValue::from(local_thin)
          .dyn_into::<Uint8Array>()
          .unwrap()
          .to_vec(),
        &[1, 2, 3, 4]
      );
    }

    #[cfg(packvec_atomic)]
    {
      let long: std::vec::Vec<u8> = (0_u8..120).collect();
      let js_long = Uint8Array::from(long.as_slice());
      let b_long = Bytes::from(&js_long);
      assert_eq!(b_long.as_slice(), long.as_slice());
      let b_owned = Bytes::from(js_long);
      assert_eq!(b_owned.as_slice(), long.as_slice());

      let thin = ThinVec::<u8>::from_slice(&[9, 8, 7]);
      assert_eq!(Uint8Array::from(thin).to_vec(), &[9, 8, 7]);
    }

    #[cfg(not(packvec_atomic))]
    {
      let cap = Bytes::INLINE_CAPACITY;
      let over = std::vec![b'q'; cap + 1];
      let js_over = Uint8Array::from(over.as_slice());
      assert_eq!(
        Bytes::try_from(&js_over),
        Err(TryPutError {
          requested: cap + 1,
          available: cap,
        })
      );
    }
  }

  #[wasm_bindgen_test]
  fn js_string_strict_surrogate_rejection_and_astral_roundtrips() {
    let valid_inline = JsString::from("hé🚀!");

    #[cfg(feature = "std")]
    {
      let info = allocation_counter::measure(|| {
        let u = Utf8Bytes::try_from_js_string(&valid_inline).unwrap();
        assert_eq!(u.as_str(), "hé🚀!");
      });
      assert_eq!(info.count_total, 0);
    }

    let u = Utf8Bytes::try_from(&valid_inline).unwrap();
    assert_eq!(u.as_str(), "hé🚀!");
    assert_eq!(u.to_js_string(), valid_inline);
    assert_eq!(JsString::from(&u), valid_inline);
    assert_eq!(
      JsValue::from(u.clone()).as_string().as_deref(),
      Some("hé🚀!")
    );
    assert_eq!(u.to_uint8_array().to_vec(), "hé🚀!".as_bytes());

    let um = Utf8BytesMut::try_from(&valid_inline).unwrap();
    assert_eq!(um.as_str(), "hé🚀!");
    assert_eq!(um.to_js_string(), valid_inline);
    assert_eq!(JsString::from(&um), valid_inline);
    assert_eq!(JsValue::from(um).as_string().as_deref(), Some("hé🚀!"));

    let b = Bytes::try_from(&valid_inline).unwrap();
    assert_eq!(b.as_slice(), "hé🚀!".as_bytes());
    let bm = BytesMut::try_from(&valid_inline).unwrap();
    assert_eq!(bm.as_slice(), "hé🚀!".as_bytes());

    assert_eq!(
      js_string_to_char(&JsString::from_char_code(&[0xD83D, 0xDE80])),
      Ok('🚀')
    );
    assert_eq!(
      js_string_to_char(&JsString::from("")),
      Err(InvalidUtf16Scalar::Empty)
    );
    assert_eq!(
      js_string_to_char(&JsString::from("ab")),
      Err(InvalidUtf16Scalar::MultipleScalars)
    );

    // Every malformed surrogate shape must be rejected across every JS-string entry point
    // without substituting U+FFFD or mutating any target buffer.
    let malformed_cases: &[(&[u16], InvalidUtf16)] = &[
      (&[0xD800], InvalidUtf16::new(0, 0xD800)),
      (&[0xDBFF], InvalidUtf16::new(0, 0xDBFF)),
      (&[0xDC00], InvalidUtf16::new(0, 0xDC00)),
      (&[0xDFFF], InvalidUtf16::new(0, 0xDFFF)),
      (&[0xDC00, 0xD800], InvalidUtf16::new(0, 0xDC00)),
      (&[0xD800, 0x0061], InvalidUtf16::new(0, 0xD800)),
      (
        &[0x0061, 0xD83D, 0xDE80, 0xD800],
        InvalidUtf16::new(3, 0xD800),
      ),
      (&[0x0061, 0xDC42, 0x0062], InvalidUtf16::new(1, 0xDC42)),
    ];

    for &(units, expected) in malformed_cases {
      let bad_js = JsString::from_char_code(units);

      assert_eq!(js_string_to_string(&bad_js), Err(expected));
      assert_eq!(
        js_string_to_char(&bad_js),
        Err(InvalidUtf16Scalar::InvalidUtf16(expected))
      );

      let expected_from = FromJsStringError::InvalidUtf16(expected);
      assert_eq!(Bytes::try_from(&bad_js), Err(expected_from));
      assert_eq!(BytesMut::try_from(&bad_js), Err(expected_from));
      assert_eq!(Utf8Bytes::try_from(&bad_js), Err(expected_from));
      assert_eq!(Utf8BytesMut::try_from(&bad_js), Err(expected_from));
      assert_eq!(Utf8BytesN::<0>::try_from(&bad_js), Err(expected_from));
      assert_eq!(Utf8BytesMutN::<WORD>::try_from(&bad_js), Err(expected_from));

      assert!(WasmBytes::from_utf8(&bad_js).is_err());
      assert!(WasmBytesMut::from_utf8(&bad_js).is_err());
      assert!(WasmUtf8Bytes::from_string(&bad_js).is_err());
      assert!(WasmUtf8BytesMut::from_string(&bad_js).is_err());

      let mut buf = WasmUtf8BytesMut::from_bytes(b"intact").unwrap();
      assert!(buf.push(&bad_js).is_err());
      assert_eq!(buf.as_str(), "intact");
      assert!(buf.push_str(&bad_js).is_err());
      assert_eq!(buf.as_str(), "intact");
      assert!(buf.insert_bytes(0, &bad_js).is_err());
      assert_eq!(buf.as_str(), "intact");
      assert!(buf.insert_str_bytes(3, &bad_js).is_err());
      assert_eq!(buf.as_str(), "intact");
      assert!(buf.replace_range_bytes(0, 3, &bad_js).is_err());
      assert_eq!(buf.as_str(), "intact");
    }

    #[cfg(packvec_atomic)]
    {
      let long_str = "🚀🦀 packvec utf8 over wasm ".repeat(10);
      let js_long = JsString::from(long_str.as_str());
      let u_long = Utf8Bytes::try_from(&js_long).unwrap();
      assert_eq!(u_long.as_str(), long_str);
      let um_long = Utf8BytesMut::try_from(&js_long).unwrap();
      assert_eq!(um_long.as_str(), long_str);
    }
  }

  #[wasm_bindgen_test]
  fn wasm_wrapper_error_paths_and_js_iterators() {
    // `WasmBytes` and `WasmBytesMut` error paths leave receivers untouched.
    let mut wb = WasmBytes::from_utf8(&JsString::from("abc")).unwrap();
    assert!(wb.advance(4).is_err());
    assert_eq!(wb.as_slice(), b"abc");
    assert!(wb.split_to(4).is_err());
    assert!(wb.split_off(4).is_err());
    assert!(wb.slice(2, 1).is_err());
    assert!(wb.slice(0, 4).is_err());
    assert!(wb.get_u32().is_err());
    assert!(wb.get_uint(9).is_err());
    assert_eq!(wb.remaining(), 3);

    let bad_bytes = WasmBytes::from_bytes(&[0xFF, 0xFE]).unwrap();
    assert!(bad_bytes.decode_utf8().is_err());

    let mut wbm = WasmBytesMut::from_utf8(&JsString::from("xy")).unwrap();
    assert!(wbm.advance(3).is_err());
    assert!(wbm.split_to(3).is_err());
    let cap = wbm.capacity();
    assert!(wbm.split_off(cap + 1).is_err());
    assert!(wbm.slice(2, 1).is_err());
    assert!(wbm.get_u32().is_err());
    // Checked variable-width integer puts reject out-of-range values and widths > 8.
    assert!(wbm.put_uint(256, 1).is_err());
    assert!(wbm.put_uint(0, 9).is_err());
    assert!(wbm.put_int(128, 1).is_err());
    assert!(wbm.put_int(-129, 1).is_err());
    assert_eq!(wbm.as_slice(), b"xy");

    // `ByteIterator::next()` follows JS `{ value, done }` protocol.
    let mut b_iter = wb.iter();
    for expected in [b'a', b'b', b'c'] {
      let step = b_iter.next();
      assert_eq!(
        Reflect::get(&step, &JsValue::from_str("done")).unwrap(),
        JsValue::FALSE
      );
      assert_eq!(
        Reflect::get(&step, &JsValue::from_str("value")).unwrap(),
        JsValue::from(expected)
      );
    }
    let done = b_iter.next();
    assert_eq!(
      Reflect::get(&done, &JsValue::from_str("done")).unwrap(),
      JsValue::TRUE
    );

    // `WasmUtf8Bytes` and `WasmUtf8BytesMut` JS mutations, boundary errors, and `CharIterator`.
    assert!(WasmUtf8Bytes::from_bytes(&[0xFF]).is_err());
    assert!(WasmUtf8BytesMut::from_bytes(&[0xFF]).is_err());

    let mut wu = WasmUtf8Bytes::from_string(&JsString::from("a🚀b")).unwrap();
    assert!(wu.advance_bytes(2).is_err());
    assert!(wu.truncate_bytes(2).is_err());
    assert!(wu.split_to_bytes(2).is_err());
    assert!(wu.split_off_bytes(2).is_err());
    assert!(wu.slice_bytes(0, 2).is_err());
    assert_eq!(wu.as_str(), "a🚀b");

    let mut c_iter = wu.iter();
    for expected in ["a", "🚀", "b"] {
      let step = c_iter.next();
      assert_eq!(
        Reflect::get(&step, &JsValue::from_str("done")).unwrap(),
        JsValue::FALSE
      );
      assert_eq!(
        Reflect::get(&step, &JsValue::from_str("value"))
          .unwrap()
          .as_string()
          .as_deref(),
        Some(expected)
      );
    }
    let c_done = c_iter.next();
    assert_eq!(
      Reflect::get(&c_done, &JsValue::from_str("done")).unwrap(),
      JsValue::TRUE
    );

    let mut wum = WasmUtf8BytesMut::from_string(&JsString::from("a")).unwrap();
    wum.push(&JsString::from("🚀")).unwrap();
    wum.push_str(&JsString::from("b")).unwrap();
    wum.insert_bytes(1, &JsString::from("é")).unwrap();
    wum.insert_str_bytes(0, &JsString::from("[")).unwrap();
    wum.replace_range_bytes(0, 1, &JsString::from("<")).unwrap();
    wum.push(&JsString::from(">")).unwrap();
    assert_eq!(wum.as_str(), "<aé🚀b>");

    // Multi-scalar and non-boundary edits fail cleanly without mutating `wum`.
    assert!(wum.push(&JsString::from("")).is_err());
    assert!(wum.push(&JsString::from("xy")).is_err());
    assert!(wum.insert_bytes(3, &JsString::from("z")).is_err());
    assert!(wum.insert_str_bytes(3, &JsString::from("z")).is_err());
    assert!(wum.replace_range_bytes(2, 3, &JsString::from("z")).is_err());
    assert!(wum.remove_bytes(3).is_err());
    assert!(wum.truncate_bytes(3).is_err());
    assert!(wum.advance_bytes(3).is_err());
    assert_eq!(wum.as_str(), "<aé🚀b>");

    #[cfg(not(packvec_atomic))]
    {
      // Under `--cfg packvec_no_atomic`, freezing a heap-backed buffer fails cleanly and
      // leaves `self` intact rather than dropping its contents.
      let long_bytes = std::vec![b'k'; Bytes::INLINE_CAPACITY + 8];
      let mut heap_mut = WasmBytesMut::from_bytes(&long_bytes).unwrap();
      assert!(heap_mut.is_heap());
      assert!(heap_mut.freeze().is_err());
      assert_eq!(heap_mut.as_slice(), long_bytes.as_slice());

      let long_str = "s".repeat(Utf8Bytes::INLINE_CAPACITY + 8);
      let mut heap_utf8_mut =
        WasmUtf8BytesMut::from_string(&JsString::from(long_str.as_str())).unwrap();
      assert!(heap_utf8_mut.is_heap());
      assert!(heap_utf8_mut.freeze().is_err());
      assert_eq!(heap_utf8_mut.as_str(), long_str);
    }
  }
}
