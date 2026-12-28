//! Integration tests for optional `wasm` (`wasm-bindgen` + `js-sys`) interoperability.

#![cfg(feature = "wasm")]

use js_sys::{JsString, Uint8Array};
use packvec::{
  Bytes, BytesMut, BytesMutN, BytesN, ThinVec, Utf8Bytes, Utf8BytesMut, Utf8BytesMutN, Utf8BytesN,
  wasm::{
    FromJsStringError, FromUint8ArrayError, FromUint8ArrayUtf8Error, InvalidUtf16,
    InvalidUtf16Scalar, WasmBytes, WasmBytesMut, WasmUtf8Bytes, WasmUtf8BytesMut,
    decode_utf16_scalar, validate_utf16,
  },
};
#[cfg(any(feature = "std", feature = "alloc"))]
use packvec::{LocalThinVec, LocalVec, LocalVecN};
#[cfg(target_arch = "wasm32")]
use packvec::{TryPutError, TryReserveError};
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

    assert_try_from::<&Uint8Array, LocalVec<u8>, FromUint8ArrayError>();
    assert_try_from::<Uint8Array, LocalVec<u8>, FromUint8ArrayError>();
    assert_try_from::<&Uint8Array, LocalVecN<u8, 0>, FromUint8ArrayError>();
  }

  // Incoming `Uint8Array` conversions are fallible `TryFrom` across every budget and tier.
  assert_try_from::<&Uint8Array, Bytes, FromUint8ArrayError>();
  assert_try_from::<Uint8Array, Bytes, FromUint8ArrayError>();
  assert_try_from::<&Uint8Array, BytesN<0>, FromUint8ArrayError>();
  assert_try_from::<&Uint8Array, BytesN<WORD>, FromUint8ArrayError>();
  assert_try_from::<Uint8Array, BytesN<64>, FromUint8ArrayError>();

  assert_try_from::<&Uint8Array, BytesMut, FromUint8ArrayError>();
  assert_try_from::<Uint8Array, BytesMut, FromUint8ArrayError>();
  assert_try_from::<&Uint8Array, BytesMutN<0>, FromUint8ArrayError>();
  assert_try_from::<&Uint8Array, BytesMutN<WORD>, FromUint8ArrayError>();
  assert_try_from::<Uint8Array, BytesMutN<{ 2 * WORD }>, FromUint8ArrayError>();

  // Incoming `Uint8Array` -> `Utf8Vec`/`Utf8VecMut` and `JsString` -> all 4 handles.
  assert_try_from::<&Uint8Array, Utf8Bytes, FromUint8ArrayUtf8Error>();
  assert_try_from::<Uint8Array, Utf8Bytes, FromUint8ArrayUtf8Error>();
  assert_try_from::<&Uint8Array, Utf8BytesN<WORD>, FromUint8ArrayUtf8Error>();
  assert_try_from::<&Uint8Array, Utf8BytesMut, FromUint8ArrayUtf8Error>();
  assert_try_from::<Uint8Array, Utf8BytesMut, FromUint8ArrayUtf8Error>();
  assert_try_from::<&Uint8Array, Utf8BytesMutN<WORD>, FromUint8ArrayUtf8Error>();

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
    left.unsplit(&mut wbm_heap).unwrap();
    assert_eq!(left.as_slice().as_ptr(), ptr_before);
    assert_eq!(left.len(), 96);
    assert!(wbm_heap.is_empty());
  }
}

#[cfg(target_arch = "wasm32")]
mod wasm32_js_tests {
  use js_sys::{JsString, Reflect, Uint8Array};
  use packvec::{
    Bytes, BytesMut, BytesMutN, BytesN, ThinVec, TryPutError, TryReserveError, Utf8Bytes,
    Utf8BytesMut, Utf8BytesMutN, Utf8BytesN,
    wasm::{
      FromJsStringError, FromUint8ArrayError, FromUint8ArrayUtf8Error, InvalidUtf16,
      InvalidUtf16Scalar, WasmBytes, WasmBytesMut, WasmUtf8Bytes, WasmUtf8BytesMut,
      js_string_to_char, js_string_to_string,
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
      Err(FromUint8ArrayError::Capacity(TryReserveError::Bounded(
        TryPutError::new(one_word_cap + 1, one_word_cap)
      )))
    );
    assert_eq!(
      BytesMutN::<WORD>::try_from_uint8_array(&js_over),
      Err(FromUint8ArrayError::Capacity(TryReserveError::Bounded(
        TryPutError::new(one_word_cap + 1, one_word_cap)
      )))
    );

    // Invalid UTF-8 bytes in `Uint8Array` are rejected for `Utf8Bytes` and `Utf8BytesMut`.
    let js_bad_utf8 = Uint8Array::from(&b"hello\xFFworld"[..]);
    assert!(matches!(
      Utf8Bytes::try_from(&js_bad_utf8),
      Err(FromUint8ArrayUtf8Error::InvalidUtf8(_))
    ));
    assert!(matches!(
      Utf8BytesMut::try_from(js_bad_utf8),
      Err(FromUint8ArrayUtf8Error::InvalidUtf8(_))
    ));

    // Non-`Uint8Array` and non-string JS values passed via unchecked `RefFromWasmAbi` casts return
    // typed errors rather than trapping.
    let dv_buf = js_sys::ArrayBuffer::new(4);
    let data_view = js_sys::DataView::new(&dv_buf, 0, 4);
    let u16_view = js_sys::Uint16Array::new(&dv_buf);
    for fake_u8 in [
      AsRef::<JsValue>::as_ref(&data_view).unchecked_ref::<Uint8Array>(),
      AsRef::<JsValue>::as_ref(&u16_view).unchecked_ref::<Uint8Array>(),
    ] {
      assert_eq!(
        Bytes::try_from_uint8_array(fake_u8),
        Err(FromUint8ArrayError::InvalidUint8Array)
      );
      assert_eq!(
        BytesMut::try_from_uint8_array(fake_u8),
        Err(FromUint8ArrayError::InvalidUint8Array)
      );
      assert_eq!(
        Utf8Bytes::try_from_uint8_array(fake_u8),
        Err(FromUint8ArrayUtf8Error::InvalidUint8Array)
      );
      assert_eq!(
        Utf8BytesMut::try_from_uint8_array(fake_u8),
        Err(FromUint8ArrayUtf8Error::InvalidUint8Array)
      );
      #[cfg(any(feature = "std", feature = "alloc"))]
      assert_eq!(
        LocalVec::<u8>::try_from(fake_u8).unwrap_err(),
        FromUint8ArrayError::InvalidUint8Array
      );
    }

    let fake_str_val: JsValue = js_short.clone().into();
    let fake_str: &JsString = fake_str_val.unchecked_ref();
    assert_eq!(
      Bytes::try_from_js_string(fake_str),
      Err(FromJsStringError::InvalidJsString)
    );
    assert_eq!(
      BytesMut::try_from_js_string(fake_str),
      Err(FromJsStringError::InvalidJsString)
    );
    assert_eq!(
      Utf8Bytes::try_from_js_string(fake_str),
      Err(FromJsStringError::InvalidJsString)
    );
    assert_eq!(
      Utf8BytesMut::try_from_js_string(fake_str),
      Err(FromJsStringError::InvalidJsString)
    );

    let empty_thin = ThinVec::<u8>::new();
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

      let bm_long = BytesMut::try_from(&js_long).unwrap();
      assert_eq!(bm_long.as_slice(), long.as_slice());

      let local = LocalVec::<u8>::try_from(&js_long).unwrap();
      assert_eq!(local.as_slice(), long.as_slice());
      assert_eq!(Uint8Array::from(&local).to_vec(), long);
      let sub_rc = local
        .slice(1..)
        .try_into_original_rc()
        .unwrap_or_else(|_| panic!("expected LocalVec subslice to recover original Rc"));
      assert_eq!(&*sub_rc, long.as_slice());
      drop(sub_rc);
      let unique_rc = local
        .try_into_original_rc()
        .unwrap_or_else(|_| panic!("expected single-allocation LocalVec to recover original Rc"));
      assert_eq!(std::rc::Rc::strong_count(&unique_rc), 1);
      assert_eq!(&*unique_rc, long.as_slice());
      drop(unique_rc);
      let local = LocalVec::<u8>::try_from(&js_long).unwrap();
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
      let b_long = Bytes::try_from(&js_long).unwrap();
      assert_eq!(b_long.as_slice(), long.as_slice());
      let b_owned = Bytes::try_from(js_long).unwrap();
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
        Err(FromUint8ArrayError::Capacity(TryReserveError::Bounded(
          TryPutError::new(cap + 1, cap)
        )))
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
    let max_rem = (isize::MAX as usize) - wbm.len();
    assert!(wbm.put_bytes(0xAA, max_rem + 1).is_err());
    assert!(wbm.put_bytes(0xAA, usize::MAX).is_err());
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
    assert!(wum.slice_bytes(0, 3).is_err());
    assert!(wum.slice_bytes(4, 1).is_err());
    assert!(wum.remove_bytes(3).is_err());
    assert!(wum.truncate_bytes(3).is_err());
    assert!(wum.advance_bytes(3).is_err());
    assert_eq!(wum.as_str(), "<aé🚀b>");
    assert_eq!(wum.slice_bytes(1, 8).unwrap().as_str(), "aé🚀");
    let long_tail = "🦀🚀".repeat(10);
    let mut wum_long = wum.clone_wasm();
    wum_long
      .push_str(&JsString::from(long_tail.as_str()))
      .unwrap();
    assert_eq!(
      wum_long
        .slice_bytes(0, wum_long.byte_length())
        .unwrap()
        .as_str(),
      wum_long.as_str()
    );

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

#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(not(target_arch = "wasm32"), test)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn wasm_bytes_mut_putters_grow_full_buffers_fallibly() {
  let mut inner = BytesMut::with_capacity(64);
  let cap = inner.capacity();
  inner.resize(cap, b'A');
  assert_eq!(inner.len(), inner.capacity());

  let mut wbm = WasmBytesMut::from_inner(inner);
  let fill_to_cap = |buf: &mut WasmBytesMut| {
    let rem = buf.capacity() - buf.len();
    if rem > 0 {
      buf.put_bytes(0, rem).unwrap();
    }
    assert_eq!(buf.len(), buf.capacity());
  };

  wbm.put_bytes(0x11, 2).unwrap();
  assert_eq!(&wbm.as_slice()[cap..], &[0x11, 0x11]);

  fill_to_cap(&mut wbm);
  let before = wbm.len();
  wbm.put_u8(0x21).unwrap();
  wbm.put_i8(-2).unwrap();
  assert_eq!(&wbm.as_slice()[before..], &[0x21, 0xFE]);

  fill_to_cap(&mut wbm);
  let before = wbm.len();
  wbm.put_u16(0x0102).unwrap();
  wbm.put_u16_le(0x0102).unwrap();
  wbm.put_i16(-2).unwrap();
  wbm.put_i16_le(-2).unwrap();
  assert_eq!(wbm.len() - before, 8);

  fill_to_cap(&mut wbm);
  let before = wbm.len();
  wbm.put_u32(0x0102_0304).unwrap();
  wbm.put_u32_le(0x0102_0304).unwrap();
  wbm.put_i32(-2).unwrap();
  wbm.put_i32_le(-2).unwrap();
  wbm.put_f32(1.5).unwrap();
  wbm.put_f32_le(1.5).unwrap();
  assert_eq!(wbm.len() - before, 24);

  fill_to_cap(&mut wbm);
  let before = wbm.len();
  wbm.put_u64(0x0102_0304_0506_0708).unwrap();
  wbm.put_u64_le(0x0102_0304_0506_0708).unwrap();
  wbm.put_i64(-2).unwrap();
  wbm.put_i64_le(-2).unwrap();
  wbm.put_f64(2.25).unwrap();
  wbm.put_f64_le(2.25).unwrap();
  assert_eq!(wbm.len() - before, 48);

  fill_to_cap(&mut wbm);
  let before = wbm.len();
  wbm.put_uint(0x0001_0203, 3).unwrap();
  wbm.put_uint_le(0x0001_0203, 3).unwrap();
  wbm.put_uint_ne(0x0001_0203, 3).unwrap();
  wbm.put_int(-2, 3).unwrap();
  wbm.put_int_le(-2, 3).unwrap();
  wbm.put_int_ne(-2, 3).unwrap();
  assert_eq!(wbm.len() - before, 18);
}

#[cfg(all(target_arch = "wasm32", any(feature = "std", feature = "alloc")))]
#[wasm_bindgen_test::wasm_bindgen_test]
fn uint8_array_views_into_wasm_memory_survive_linear_memory_growth() {
  use wasm_bindgen::JsCast;

  // 4 MiB (64 Wasm pages) combined with draining free `dlmalloc` pages beforehand guarantees that
  // allocating each Rust destination invokes `memory.grow` and detaches any non-shared
  // `WebAssembly.Memory.prototype.buffer` view taken before the call.
  const LEN: usize = 4 * 1024 * 1024;
  let wasm_mem = || -> js_sys::WebAssembly::Memory {
    wasm_bindgen::memory()
      .dyn_into::<js_sys::WebAssembly::Memory>()
      .unwrap()
  };
  let drain_free_pages = |ballast: &mut std::vec::Vec<std::vec::Vec<u8>>| {
    let mem = wasm_mem();
    let start_buf = mem.buffer();
    while js_sys::Object::is(&mem.buffer(), &start_buf) {
      ballast.push(std::vec![0x5Au8; 64 * 1024]);
    }
  };
  let make_view = |backing: &[u8]| -> Uint8Array {
    let mem = wasm_mem();
    let offset = u32::try_from(backing.as_ptr() as usize).unwrap();
    let length = u32::try_from(backing.len()).unwrap();
    Uint8Array::new_with_byte_offset_and_length(&mem.buffer(), offset, length)
  };

  let raw_source: std::vec::Vec<u8> = (0..LEN).map(|i| (i % 251) as u8).collect();
  let ascii_source: std::vec::Vec<u8> = (0..LEN).map(|i| b'a' + (i % 26) as u8).collect();

  let mut ballast = std::vec::Vec::<std::vec::Vec<u8>>::new();
  let mut retained = std::vec::Vec::<BytesMut>::new();

  drain_free_pages(&mut ballast);
  let view_mut_try = make_view(&raw_source);
  let bm_try = BytesMut::try_from_uint8_array(&view_mut_try).unwrap();
  assert_eq!(
    view_mut_try.byte_length(),
    0,
    "expected memory.grow to detach view"
  );
  assert_eq!(bm_try.as_slice(), raw_source.as_slice());
  retained.push(bm_try);

  drain_free_pages(&mut ballast);
  let view_mut_from = make_view(&raw_source);
  let bm_from = BytesMut::try_from(&view_mut_from).unwrap();
  assert_eq!(view_mut_from.byte_length(), 0);
  assert_eq!(bm_from.as_slice(), raw_source.as_slice());
  retained.push(bm_from);

  #[cfg(packvec_atomic)]
  let mut retained_shared = std::vec::Vec::<Bytes>::new();

  #[cfg(packvec_atomic)]
  {
    drain_free_pages(&mut ballast);
    let view_try = make_view(&raw_source);
    let b_try = Bytes::try_from_uint8_array(&view_try).unwrap();
    assert_eq!(view_try.byte_length(), 0);
    assert_eq!(b_try.as_slice(), raw_source.as_slice());
    retained_shared.push(b_try);

    drain_free_pages(&mut ballast);
    let view_from = make_view(&raw_source);
    let b_from = Bytes::try_from(&view_from).unwrap();
    assert_eq!(view_from.byte_length(), 0);
    assert_eq!(b_from.as_slice(), raw_source.as_slice());
    retained_shared.push(b_from);
  }

  drain_free_pages(&mut ballast);
  let view_utf8_mut = make_view(&ascii_source);
  let um = Utf8BytesMut::try_from_uint8_array(&view_utf8_mut).unwrap();
  assert_eq!(view_utf8_mut.byte_length(), 0);
  assert_eq!(um.as_bytes(), ascii_source.as_slice());
  retained.push(um.into_bytes());

  #[cfg(packvec_atomic)]
  {
    drain_free_pages(&mut ballast);
    let view_utf8 = make_view(&ascii_source);
    let u = Utf8Bytes::try_from_uint8_array(&view_utf8).unwrap();
    assert_eq!(view_utf8.byte_length(), 0);
    assert_eq!(u.as_bytes(), ascii_source.as_slice());
    retained_shared.push(u.into_bytes());
  }

  // Test `LocalVec` last among Rust constructors because `Rc::from(Vec<u8>)` copies and frees its
  // temporary `Vec<u8>`.
  drain_free_pages(&mut ballast);
  let view_local = make_view(&raw_source);
  let local = LocalVec::<u8>::try_from(&view_local).unwrap();
  assert_eq!(view_local.byte_length(), 0);
  assert_eq!(local.as_slice(), raw_source.as_slice());

  // Also test the exported JavaScript static/prototype methods (`fromBytes`, `fromBytesLossy`,
  // `putSlice`) through their generated JS glue so linear-memory growth cannot detach a Wasm-memory
  // `Uint8Array` before Rust captures its span.
  let call_js_1 = |receiver: &JsValue, method: &str, arg: &JsValue| -> JsValue {
    let func: js_sys::Function = js_sys::Reflect::get(receiver, &JsValue::from_str(method))
      .unwrap()
      .dyn_into()
      .unwrap();
    func
      .apply(receiver, &js_sys::Array::of1(arg))
      .expect("JS boundary call should succeed")
  };
  let call_js_0 = |receiver: &JsValue, method: &str| -> JsValue {
    let func: js_sys::Function = js_sys::Reflect::get(receiver, &JsValue::from_str(method))
      .unwrap()
      .dyn_into()
      .unwrap();
    func
      .call(receiver, ())
      .expect("JS zero-arg method should succeed")
  };

  let bytes_mut_sample: JsValue = WasmBytesMut::new().into();
  let bytes_mut_ctor: JsValue =
    js_sys::Object::constructor(bytes_mut_sample.unchecked_ref::<js_sys::Object>()).into();
  let utf8_mut_sample: JsValue = WasmUtf8BytesMut::new().into();
  let utf8_mut_ctor: JsValue =
    js_sys::Object::constructor(utf8_mut_sample.unchecked_ref::<js_sys::Object>()).into();

  let mut js_retained = std::vec::Vec::<JsValue>::new();

  drain_free_pages(&mut ballast);
  let js_view_bm = make_view(&raw_source);
  let js_bm = call_js_1(&bytes_mut_ctor, "fromBytes", js_view_bm.as_ref());
  assert_eq!(js_view_bm.byte_length(), 0);
  assert_eq!(call_js_0(&js_bm, "len").as_f64(), Some(LEN as f64));
  js_retained.push(js_bm);

  drain_free_pages(&mut ballast);
  let js_put_dst: JsValue = WasmBytesMut::from_bytes(b"head").unwrap().into();
  let js_view_put = make_view(&raw_source);
  let _ = call_js_1(&js_put_dst, "putSlice", js_view_put.as_ref());
  assert_eq!(js_view_put.byte_length(), 0);
  assert_eq!(
    call_js_0(&js_put_dst, "len").as_f64(),
    Some((4 + LEN) as f64)
  );
  js_retained.push(js_put_dst);

  drain_free_pages(&mut ballast);
  let js_view_um = make_view(&ascii_source);
  let js_um = call_js_1(&utf8_mut_ctor, "fromBytes", js_view_um.as_ref());
  assert_eq!(js_view_um.byte_length(), 0);
  assert_eq!(call_js_0(&js_um, "byteLength").as_f64(), Some(LEN as f64));
  js_retained.push(js_um);

  drain_free_pages(&mut ballast);
  let js_view_um_lossy = make_view(&ascii_source);
  let js_um_lossy = call_js_1(&utf8_mut_ctor, "fromBytesLossy", js_view_um_lossy.as_ref());
  assert_eq!(js_view_um_lossy.byte_length(), 0);
  assert_eq!(
    call_js_0(&js_um_lossy, "byteLength").as_f64(),
    Some(LEN as f64)
  );
  js_retained.push(js_um_lossy);

  #[cfg(packvec_atomic)]
  {
    let bytes_sample: JsValue = WasmBytes::new().into();
    let bytes_ctor: JsValue =
      js_sys::Object::constructor(bytes_sample.unchecked_ref::<js_sys::Object>()).into();
    let utf8_sample: JsValue = WasmUtf8Bytes::new().into();
    let utf8_ctor: JsValue =
      js_sys::Object::constructor(utf8_sample.unchecked_ref::<js_sys::Object>()).into();

    drain_free_pages(&mut ballast);
    let js_view_b = make_view(&raw_source);
    let js_b = call_js_1(&bytes_ctor, "fromBytes", js_view_b.as_ref());
    assert_eq!(js_view_b.byte_length(), 0);
    assert_eq!(call_js_0(&js_b, "len").as_f64(), Some(LEN as f64));
    js_retained.push(js_b);

    drain_free_pages(&mut ballast);
    let js_view_u = make_view(&ascii_source);
    let js_u = call_js_1(&utf8_ctor, "fromBytes", js_view_u.as_ref());
    assert_eq!(js_view_u.byte_length(), 0);
    assert_eq!(call_js_0(&js_u, "byteLength").as_f64(), Some(LEN as f64));
    js_retained.push(js_u);

    drain_free_pages(&mut ballast);
    let js_view_u_lossy = make_view(&ascii_source);
    let js_u_lossy = call_js_1(&utf8_ctor, "fromBytesLossy", js_view_u_lossy.as_ref());
    assert_eq!(js_view_u_lossy.byte_length(), 0);
    assert_eq!(
      call_js_0(&js_u_lossy, "byteLength").as_f64(),
      Some(LEN as f64)
    );
    js_retained.push(js_u_lossy);
  }

  assert_eq!(retained.len(), 3);
  drop(js_retained);
  drop(local);
  drop(ballast);
}

// wasm-bindgen keeps the handle of each object it passes to Rust in a slot of a Rust vector, which
// grows by `max(128, len)` slots when it is full. With no slot free, it is full exactly when the
// live count is 128 times a power of two, and counting up to one that no other test holds at once
// uses up the free slots on the way. Growing the vector then grows linear memory, which detaches
// the view, when no free block can hold the vector.
#[cfg(all(
  target_arch = "wasm32",
  target_feature = "reference-types",
  any(feature = "std", feature = "alloc")
))]
#[wasm_bindgen_test::wasm_bindgen_test]
fn module_memory_view_keeps_its_bounds_when_receiving_a_handle_grows_memory() {
  use core::arch::wasm32::memory_size;
  use wasm_bindgen::JsCast;

  const FULL: u32 = 1 << 15;
  // An inline destination: the conversion allocates no Rust memory, so only a handle can grow the
  // memory during it.
  let len = BytesMut::INLINE_CAPACITY;
  assert!(len != 0);
  let source: std::vec::Vec<u8> = (0..len)
    .map(|i| (i as u8).wrapping_mul(37) ^ 0x5A)
    .collect();
  let mut held = std::vec::Vec::with_capacity(FULL as usize);
  // Making the view takes three handles: the memory, its buffer and the view.
  while wasm_bindgen::externref_heap_live_count() < FULL - 3 {
    held.push(JsValue::from_f64(0.0));
  }
  // Once the memory has grown under 64 KiB requests, no free block holds the 256 KiB the slot
  // vector asks for next.
  let mut ballast = std::vec::Vec::with_capacity(1 << 14);
  let pages = memory_size::<0>();
  while memory_size::<0>() == pages {
    ballast.push(std::vec![0_u8; 64 * 1024]);
  }
  let memory = wasm_bindgen::memory().unchecked_into::<js_sys::WebAssembly::Memory>();
  let buffer = memory.buffer();
  let view = Uint8Array::new_with_byte_offset_and_length(
    &buffer,
    u32::try_from(source.as_ptr() as usize).unwrap(),
    u32::try_from(source.len()).unwrap(),
  );
  assert_eq!(wasm_bindgen::externref_heap_live_count(), FULL);

  let pages = memory_size::<0>();
  let imported = BytesMut::try_from_uint8_array(&view).unwrap();
  assert_ne!(memory_size::<0>(), pages, "no handle grew the memory");
  assert_eq!(view.byte_length(), 0, "the view was not detached");
  assert_eq!(imported.as_slice(), source.as_slice());
  drop((held, ballast, view, buffer, memory));
}

// `putSlice` appends what a view of this module's memory shows when it is called, a view of the
// receiver's own storage included, which the append may move, reuse or fill.
#[cfg(all(target_arch = "wasm32", any(feature = "std", feature = "alloc")))]
#[wasm_bindgen_test::wasm_bindgen_test]
fn put_slice_reads_a_view_of_the_receiver_before_changing_it() {
  use wasm_bindgen::JsCast;

  let view_at = |address: usize, len: usize| -> Uint8Array {
    let memory = wasm_bindgen::memory().unchecked_into::<js_sys::WebAssembly::Memory>();
    Uint8Array::new_with_byte_offset_and_length(
      &memory.buffer(),
      u32::try_from(address).unwrap(),
      u32::try_from(len).unwrap(),
    )
  };
  // A full heap buffer with its first half consumed: appending as much again compacts the
  // elements to the front of the allocation, then fills the rest.
  let half_consumed = || -> (WasmBytesMut, std::vec::Vec<u8>) {
    let mut buf = WasmBytesMut::with_capacity(128).unwrap();
    let cap = buf.capacity();
    assert_eq!(cap % 2, 0);
    let pattern: std::vec::Vec<u8> = (0..cap).map(|i| (i as u8).wrapping_mul(13) | 1).collect();
    buf.put_slice(&pattern).unwrap();
    buf.advance(cap / 2).unwrap();
    (buf, pattern)
  };

  // The view covers the elements.
  let (mut buf, _) = half_consumed();
  let elements = buf.as_slice().to_vec();
  let view = view_at(buf.as_slice().as_ptr() as usize, elements.len());
  buf.put_slice_wasm(&view).unwrap();
  assert_eq!(buf.as_slice(), [&elements[..], &elements[..]].concat());

  // The view covers the consumed prefix.
  let (mut buf, pattern) = half_consumed();
  let elements = buf.as_slice().to_vec();
  let prefix = &pattern[..pattern.len() / 2];
  let view = view_at(
    buf.as_slice().as_ptr() as usize - prefix.len(),
    prefix.len(),
  );
  buf.put_slice_wasm(&view).unwrap();
  assert_eq!(buf.as_slice(), [&elements[..], prefix].concat());

  // The view straddles the prefix and the elements.
  let (mut buf, pattern) = half_consumed();
  let elements = buf.as_slice().to_vec();
  let half = pattern.len() / 2;
  let view = view_at(buf.as_slice().as_ptr() as usize - 8, 16);
  buf.put_slice_wasm(&view).unwrap();
  assert_eq!(
    buf.as_slice(),
    [&elements[..], &pattern[half - 8..half + 8]].concat()
  );

  // The view covers spare capacity that the append fills without a reserve.
  let mut buf = WasmBytesMut::with_capacity(64).unwrap();
  buf.put_slice(b"head").unwrap();
  let marks: std::vec::Vec<u8> = (0..8_u8).map(|i| 0xC0 | i).collect();
  for (slot, &mark) in buf
    .as_inner_mut()
    .spare_capacity_mut()
    .iter_mut()
    .zip(&marks)
  {
    slot.write(mark);
  }
  let view = view_at(buf.as_slice().as_ptr() as usize + buf.len(), marks.len());
  buf.put_slice_wasm(&view).unwrap();
  assert_eq!(buf.as_slice(), [&b"head"[..], &marks[..]].concat());

  // The same over a heap receiver that shares its allocation with the window split off it.
  let mut buf = WasmBytesMut::with_capacity(64).unwrap();
  buf.put_slice(b"shared").unwrap();
  let sibling = buf.split_off(32).unwrap();
  for (slot, &mark) in buf
    .as_inner_mut()
    .spare_capacity_mut()
    .iter_mut()
    .zip(&marks)
  {
    slot.write(mark);
  }
  let view = view_at(buf.as_slice().as_ptr() as usize + buf.len(), marks.len());
  buf.put_slice_wasm(&view).unwrap();
  assert_eq!(buf.as_slice(), [&b"shared"[..], &marks[..]].concat());
  drop(sibling);

  // The view covers the bytes of an inline receiver that has been cleared, which the append writes
  // over: an empty inline receiver's slice does not point at its storage.
  let held: std::vec::Vec<u8> = (0..BytesMut::INLINE_CAPACITY)
    .map(|i| (i as u8) ^ 0x5C)
    .collect();
  let mut buf = WasmBytesMut::from_bytes(&held).unwrap();
  assert!(buf.is_inline());
  let address = buf.as_slice().as_ptr() as usize;
  buf.clear();
  let view = view_at(address, held.len());
  buf.put_slice_wasm(&view).unwrap();
  assert_eq!(buf.as_slice(), &held[..]);

  // The view covers inline elements that the append moves to the heap.
  let inline: std::vec::Vec<u8> = (0..BytesMut::INLINE_CAPACITY)
    .map(|i| (i as u8) ^ 0x33)
    .collect();
  let mut buf = WasmBytesMut::from_bytes(&inline).unwrap();
  assert!(buf.is_inline());
  let view = view_at(buf.as_slice().as_ptr() as usize, inline.len());
  buf.put_slice_wasm(&view).unwrap();
  assert_eq!(buf.as_slice(), [&inline[..], &inline[..]].concat());

  // The view covers other memory, and the append reserves.
  let other: std::vec::Vec<u8> = (0..200_u8).collect();
  let (mut buf, _) = half_consumed();
  let elements = buf.as_slice().to_vec();
  let view = view_at(other.as_ptr() as usize, other.len());
  buf.put_slice_wasm(&view).unwrap();
  assert_eq!(buf.as_slice(), [&elements[..], &other[..]].concat());
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn four_gib_uint8_array_is_rejected_without_u32_wraparound() {
  use wasm_bindgen::JsCast;

  let sample = Uint8Array::new_with_length(0);
  let uint8_ctor = js_sys::Object::constructor(sample.as_ref());
  let Ok(maybe_array) = js_sys::Reflect::construct(
    &uint8_ctor,
    &js_sys::Array::of1(&JsValue::from_f64(4_294_967_296.0)),
  ) else {
    return;
  };
  let four_gib: Uint8Array = maybe_array.dyn_into().unwrap();
  // `js-sys`'s `u32` getter wraps `2 ** 32` to `0`, whereas `packvec` reads the untruncated
  // intrinsic `byteLength` and rejects the oversized array across every constructor.
  assert_eq!(four_gib.byte_length(), 0);

  let err_b = Bytes::try_from_uint8_array(&four_gib).unwrap_err();
  assert_eq!(
    err_b,
    FromUint8ArrayError::Capacity(TryReserveError::CapacityOverflow)
  );

  let err_bm = BytesMut::try_from_uint8_array(&four_gib).unwrap_err();
  assert!(matches!(
    err_bm,
    FromUint8ArrayError::Capacity(TryReserveError::CapacityOverflow | TryReserveError::Bounded(_))
  ));

  let err_bm_word = BytesMutN::<WORD>::try_from_uint8_array(&four_gib).unwrap_err();
  assert_eq!(
    err_bm_word,
    FromUint8ArrayError::Capacity(TryReserveError::Bounded(TryPutError::new(
      usize::MAX,
      BytesMutN::<WORD>::INLINE_CAPACITY
    )))
  );

  #[cfg(any(feature = "std", feature = "alloc"))]
  {
    let err_local = LocalVec::<u8>::try_from(&four_gib).unwrap_err();
    assert!(matches!(
      err_local,
      FromUint8ArrayError::Capacity(TryReserveError::Bounded(error)) if error.requested() == usize::MAX
    ));
  }

  assert!(matches!(
    Utf8Bytes::try_from_uint8_array(&four_gib),
    Err(FromUint8ArrayUtf8Error::Capacity(_))
  ));
  assert!(matches!(
    Utf8BytesMut::try_from_uint8_array(&four_gib),
    Err(FromUint8ArrayUtf8Error::Capacity(_))
  ));
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn wasm_js_boundary_rejects_wrapping_sizes_and_imports_resizable_buffers() {
  use wasm_bindgen::JsCast;

  let call_js =
    |receiver: &JsValue, method: &str, args: &js_sys::Array| -> Result<JsValue, JsValue> {
      let func: js_sys::Function = js_sys::Reflect::get(receiver, &JsValue::from_str(method))
        .unwrap()
        .dyn_into()
        .unwrap();
      func.apply(receiver, args)
    };
  let js_len = |receiver: &JsValue, method: &str| -> f64 {
    call_js(receiver, method, &js_sys::Array::new())
      .unwrap()
      .as_f64()
      .unwrap()
  };

  let two_pow_32 = JsValue::from_f64(4_294_967_296.0);
  let two_pow_32_plus_1 = JsValue::from_f64(4_294_967_297.0);

  // 1. JS sizes, offsets, counts, and widths >= 2^32, negative, fractional, or NaN are rejected
  //    before narrowing to `usize` or mutating the receiver.
  let js_wbm: JsValue = WasmBytesMut::from_bytes(b"abcd").unwrap().into();
  let wbm_ctor: JsValue =
    js_sys::Object::constructor(js_wbm.unchecked_ref::<js_sys::Object>()).into();
  assert!(call_js(&wbm_ctor, "withCapacity", &js_sys::Array::of1(&two_pow_32)).is_err());
  assert!(call_js(&wbm_ctor, "zeroed", &js_sys::Array::of1(&two_pow_32)).is_err());

  for bad in [
    two_pow_32.clone(),
    two_pow_32_plus_1.clone(),
    JsValue::from_f64(-1.0),
    JsValue::from_f64(1.5),
    JsValue::from_f64(f64::NAN),
    JsValue::from_f64(f64::INFINITY),
  ] {
    assert!(
      call_js(
        &js_wbm,
        "resize",
        &js_sys::Array::of2(&bad, &JsValue::from(0))
      )
      .is_err()
    );
    assert!(
      call_js(
        &js_wbm,
        "putBytes",
        &js_sys::Array::of2(&JsValue::from(0xAA), &bad)
      )
      .is_err()
    );
    assert!(
      call_js(
        &js_wbm,
        "putUint",
        &js_sys::Array::of2(&js_sys::BigInt::from(1_u32).into(), &bad),
      )
      .is_err()
    );
    assert!(call_js(&js_wbm, "truncate", &js_sys::Array::of1(&bad)).is_err());
    assert!(call_js(&js_wbm, "advance", &js_sys::Array::of1(&bad)).is_err());
    assert!(call_js(&js_wbm, "reserve", &js_sys::Array::of1(&bad)).is_err());
    assert!(call_js(&js_wbm, "tryReclaim", &js_sys::Array::of1(&bad)).is_err());
    assert!(call_js(&js_wbm, "splitTo", &js_sys::Array::of1(&bad)).is_err());
    assert!(call_js(&js_wbm, "splitOff", &js_sys::Array::of1(&bad)).is_err());
    assert!(
      call_js(
        &js_wbm,
        "slice",
        &js_sys::Array::of2(&JsValue::from(0), &bad)
      )
      .is_err()
    );
    assert!(call_js(&js_wbm, "getUint", &js_sys::Array::of1(&bad)).is_err());
    assert_eq!(js_len(&js_wbm, "len"), 4.0);
  }

  // Out-of-range JS BigInts and fixed-width JS integers are rejected without modular narrowing.
  let two_pow_64 = JsValue::bigint_from_str("18446744073709551616");
  let neg_one_big = JsValue::bigint_from_str("-1");
  let two_pow_63 = JsValue::bigint_from_str("9223372036854775808");
  let below_i64_min = JsValue::bigint_from_str("-9223372036854775809");
  for method in ["putUint", "putUintLe", "putUintNe"] {
    for bad_big in [&two_pow_64, &neg_one_big] {
      assert!(
        call_js(
          &js_wbm,
          method,
          &js_sys::Array::of2(bad_big, &JsValue::from(1)),
        )
        .is_err()
      );
    }
  }
  for method in ["putInt", "putIntLe", "putIntNe"] {
    for bad_big in [&two_pow_63, &below_i64_min] {
      assert!(
        call_js(
          &js_wbm,
          method,
          &js_sys::Array::of2(bad_big, &JsValue::from(1)),
        )
        .is_err()
      );
    }
  }
  assert!(call_js(&js_wbm, "putU64", &js_sys::Array::of1(&two_pow_64)).is_err());
  assert!(call_js(&js_wbm, "putU64Le", &js_sys::Array::of1(&neg_one_big)).is_err());
  assert!(call_js(&js_wbm, "putI64", &js_sys::Array::of1(&two_pow_63)).is_err());
  assert!(call_js(&js_wbm, "putI64Le", &js_sys::Array::of1(&below_i64_min)).is_err());
  assert!(call_js(&js_wbm, "putU8", &js_sys::Array::of1(&JsValue::from(256))).is_err());
  assert!(call_js(&js_wbm, "putI8", &js_sys::Array::of1(&JsValue::from(128))).is_err());
  assert!(
    call_js(
      &js_wbm,
      "putU16",
      &js_sys::Array::of1(&JsValue::from(65_536))
    )
    .is_err()
  );
  assert!(call_js(&js_wbm, "putU32", &js_sys::Array::of1(&two_pow_32)).is_err());
  assert!(
    call_js(
      &js_wbm,
      "putBytes",
      &js_sys::Array::of2(&JsValue::from(256), &JsValue::from(1)),
    )
    .is_err()
  );
  assert!(
    call_js(
      &js_wbm,
      "resize",
      &js_sys::Array::of2(&JsValue::from(6), &JsValue::from(256)),
    )
    .is_err()
  );
  assert!(
    call_js(
      &js_wbm,
      "resize",
      &js_sys::Array::of2(&JsValue::from(6), &JsValue::from(-1)),
    )
    .is_err()
  );
  assert_eq!(js_len(&js_wbm, "len"), 4.0);

  let js_wb: JsValue = WasmBytes::from_bytes(b"abcd").unwrap().into();
  assert!(call_js(&js_wb, "truncate", &js_sys::Array::of1(&two_pow_32)).is_err());
  assert!(call_js(&js_wb, "advance", &js_sys::Array::of1(&two_pow_32)).is_err());
  assert!(
    call_js(
      &js_wb,
      "slice",
      &js_sys::Array::of2(&JsValue::from(0), &two_pow_32),
    )
    .is_err()
  );
  assert!(call_js(&js_wb, "getUint", &js_sys::Array::of1(&two_pow_32_plus_1)).is_err());
  assert_eq!(js_len(&js_wb, "len"), 4.0);

  let js_wu: JsValue = WasmUtf8Bytes::from_bytes(b"abcd").unwrap().into();
  assert!(call_js(&js_wu, "truncateBytes", &js_sys::Array::of1(&two_pow_32)).is_err());
  assert!(call_js(&js_wu, "advanceBytes", &js_sys::Array::of1(&two_pow_32)).is_err());
  assert!(
    call_js(
      &js_wu,
      "sliceBytes",
      &js_sys::Array::of2(&JsValue::from(0), &two_pow_32),
    )
    .is_err()
  );
  assert_eq!(js_len(&js_wu, "byteLength"), 4.0);

  let js_wum: JsValue = WasmUtf8BytesMut::from_bytes(b"abcd").unwrap().into();
  let wum_ctor: JsValue =
    js_sys::Object::constructor(js_wum.unchecked_ref::<js_sys::Object>()).into();
  assert!(call_js(&wum_ctor, "withCapacity", &js_sys::Array::of1(&two_pow_32)).is_err());
  assert!(call_js(&js_wum, "truncateBytes", &js_sys::Array::of1(&two_pow_32)).is_err());
  assert!(call_js(&js_wum, "advanceBytes", &js_sys::Array::of1(&two_pow_32)).is_err());
  assert!(
    call_js(
      &js_wum,
      "insertBytes",
      &js_sys::Array::of2(&two_pow_32, &JsValue::from_str("x")),
    )
    .is_err()
  );
  assert!(
    call_js(
      &js_wum,
      "replaceRangeBytes",
      &js_sys::Array::of3(&JsValue::from(0), &two_pow_32, &JsValue::from_str("x")),
    )
    .is_err()
  );
  assert!(call_js(&js_wum, "removeBytes", &js_sys::Array::of1(&two_pow_32)).is_err());
  assert_eq!(js_len(&js_wum, "byteLength"), 4.0);

  // 2. Length-tracking views over external resizable `ArrayBuffer` (and `SharedArrayBuffer` when
  //    enabled in the host JS runtime) copy cleanly.
  let ab_sample = js_sys::ArrayBuffer::new(0);
  let ab_ctor = js_sys::Object::constructor(ab_sample.as_ref());
  let opts = js_sys::Object::new();
  js_sys::Reflect::set(
    &opts,
    &JsValue::from_str("maxByteLength"),
    &JsValue::from(64),
  )
  .unwrap();
  if let Ok(rab) =
    js_sys::Reflect::construct(&ab_ctor, &js_sys::Array::of2(&JsValue::from(8), &opts))
  {
    let u8_ctor = js_sys::Object::constructor(Uint8Array::new_with_length(0).as_ref());
    let full = Uint8Array::new(&rab);
    full.copy_from(b"01234567");
    let tracking: Uint8Array =
      js_sys::Reflect::construct(&u8_ctor, &js_sys::Array::of2(&rab, &JsValue::from(2)))
        .unwrap()
        .dyn_into()
        .unwrap();
    assert_eq!(
      Bytes::try_from_uint8_array(&tracking).unwrap().as_slice(),
      b"234567"
    );
    assert_eq!(
      BytesMut::try_from_uint8_array(&tracking)
        .unwrap()
        .as_slice(),
      b"234567"
    );
    let _ = call_js(&js_wbm, "putSlice", &js_sys::Array::of1(tracking.as_ref())).unwrap();
    assert_eq!(js_len(&js_wbm, "len"), 10.0);
  }

  if let Ok(sab_ctor_val) =
    js_sys::Reflect::get(&js_sys::global(), &JsValue::from_str("SharedArrayBuffer"))
    && let Ok(sab_ctor) = sab_ctor_val.dyn_into::<js_sys::Function>()
    && let Ok(sab) =
      js_sys::Reflect::construct(&sab_ctor, &js_sys::Array::of2(&JsValue::from(8), &opts))
  {
    let u8_ctor = js_sys::Object::constructor(Uint8Array::new_with_length(0).as_ref());
    let full = Uint8Array::new(&sab);
    full.copy_from(b"abcdefgh");
    let tracking: Uint8Array =
      js_sys::Reflect::construct(&u8_ctor, &js_sys::Array::of2(&sab, &JsValue::from(2)))
        .unwrap()
        .dyn_into()
        .unwrap();
    assert_eq!(
      Bytes::try_from_uint8_array(&tracking).unwrap().as_slice(),
      b"cdefgh"
    );
    let _ = call_js(&sab, "grow", &js_sys::Array::of1(&JsValue::from(12))).unwrap();
    assert_eq!(
      BytesMut::try_from_uint8_array(&tracking)
        .unwrap()
        .as_slice(),
      b"cdefgh\0\0\0\0"
    );
    let js_from_sab = call_js(
      &wbm_ctor,
      "fromBytes",
      &js_sys::Array::of1(tracking.as_ref()),
    )
    .unwrap();
    let js_sab_out: Uint8Array = call_js(&js_from_sab, "toBytes", &js_sys::Array::new())
      .unwrap()
      .dyn_into()
      .unwrap();
    assert_eq!(js_sab_out.to_vec(), b"cdefgh\0\0\0\0");
  }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
fn uint8_array_subclass_species_does_not_truncate_copy() {
  use wasm_bindgen::JsCast;

  let fn_ctor: js_sys::Function =
    js_sys::Reflect::get(&js_sys::global(), &JsValue::from_str("Function"))
      .unwrap()
      .dyn_into()
      .unwrap();
  let make_framed: js_sys::Function = js_sys::Reflect::construct(
    &fn_ctor,
    &js_sys::Array::of1(&JsValue::from_str(
      "class Framed extends Uint8Array {
         constructor(buf, off, len) {
           if (buf instanceof ArrayBuffer && arguments.length === 3) {
             super(buf, off + 1, Math.max(0, len - 1));
           } else {
             super(...arguments);
           }
         }
       }
       return new Framed([10, 20, 30, 40]);",
    )),
  )
  .unwrap()
  .dyn_into()
  .unwrap();
  let framed: Uint8Array = make_framed
    .call0(&JsValue::UNDEFINED)
    .unwrap()
    .dyn_into()
    .unwrap();
  assert_eq!(framed.byte_length(), 4);
  assert_eq!(framed.subarray(0, 4).to_vec(), [20, 30, 40]);

  assert_eq!(
    Bytes::try_from_uint8_array(&framed).unwrap().as_slice(),
    &[10, 20, 30, 40]
  );
  assert_eq!(
    BytesMut::try_from_uint8_array(&framed).unwrap().as_slice(),
    &[10, 20, 30, 40]
  );
  assert_eq!(
    WasmBytes::from_bytes_wasm(&framed).unwrap().as_slice(),
    &[10, 20, 30, 40]
  );
}

#[cfg(all(feature = "std", not(miri)))]
#[cfg_attr(not(target_arch = "wasm32"), test)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn short_lossy_and_str_ext_inline_operations_do_not_allocate() {
  use packvec::StrExt;

  let bad_inline = Bytes::try_inline_from_slice(b"a\xffb").unwrap();
  let bad_inline_copy = bad_inline.clone();
  let info = allocation_counter::measure(|| {
    let try_lossy = Utf8Bytes::try_from_utf8_lossy(bad_inline).unwrap();
    assert_eq!(try_lossy.as_str(), "a\u{FFFD}b");
    let lossy = Utf8Bytes::from_utf8_lossy(bad_inline_copy);
    assert_eq!(lossy.as_str(), "a\u{FFFD}b");
    let replaced = "ab".try_replace_utf8bytes("a", "xy").unwrap();
    assert_eq!(replaced.as_str(), "xyb");
    let lower = "CAFÉ".try_to_lowercase_utf8bytes().unwrap();
    assert_eq!(lower.as_str(), "café");
  });
  assert_eq!(info.count_total, 0);
  assert_eq!(
    "ὈΔΥΣΣΕΎΣ".try_to_lowercase_utf8bytes().unwrap().as_str(),
    "ὀδυσσεύς"
  );
}
