//! `from_shared_bytes`, `from_shared_bytes_mut`, `try_from_shared_bytes`, and
//! `try_from_shared_bytes_mut` across `SharedSize` budgets (`U0`, `DefaultSize`, and wider).

#![cfg(all(feature = "bytes", packvec_atomic))]

use packvec::{Bytes, BytesN, Utf8Bytes, Utf8BytesN};

const SHORT: &[u8] = b"hello";
const LONG: &[u8] = &[b'x'; 128];

#[test]
fn u0_from_shared_bytes_adopts_without_copy_and_round_trips() {
  let empty = bytes::Bytes::new();
  let mut empty_handle = None;
  let empty_allocs = allocation_counter::measure(|| {
    empty_handle = Some(BytesN::<0>::from_shared_bytes(empty));
  });
  assert_eq!(empty_allocs.count_total, 0);
  let empty_handle = empty_handle.unwrap();
  assert!(empty_handle.is_empty() && empty_handle.allocator().is_none());

  for payload in [SHORT, LONG] {
    let source = bytes::Bytes::copy_from_slice(payload);
    let src_ptr = source.as_ptr();
    // Promote `bytes::Bytes` to its shared form before measuring packvec's own adoption cost.
    let source_u0 = source.clone();
    let source_default = source.clone();

    let mut u0_handle = None;
    let u0_allocs = allocation_counter::measure(|| {
      u0_handle = Some(BytesN::<0>::from_shared_bytes(source_u0));
    });
    let u0_handle = u0_handle.unwrap();
    assert_eq!(u0_handle.as_slice(), payload);
    assert_eq!(u0_handle.as_slice().as_ptr(), src_ptr);

    if payload.len() == LONG.len() {
      let mut default_handle = None;
      let default_allocs = allocation_counter::measure(|| {
        default_handle = Some(Bytes::from(source_default));
      });
      assert_eq!(u0_allocs.count_total, default_allocs.count_total);
      assert_eq!(default_handle.unwrap().as_slice().as_ptr(), src_ptr);
    }

    let sliced = u0_handle.slice(1..4);
    let mut back = None;
    let round_trip = allocation_counter::measure(|| {
      back = Some(bytes::Bytes::from(sliced));
    });
    assert_eq!(round_trip.count_total, 0);
    let back = back.unwrap();
    assert_eq!(back.as_ref(), &payload[1..4]);
    assert_eq!(back.as_ptr(), src_ptr.wrapping_add(1));
  }
}

#[test]
fn u0_from_shared_bytes_mut_adopts_without_copy_and_round_trips() {
  let empty = bytes::BytesMut::new();
  let mut empty_handle = None;
  let empty_allocs = allocation_counter::measure(|| {
    empty_handle = Some(BytesN::<0>::from_shared_bytes_mut(empty));
  });
  assert_eq!(empty_allocs.count_total, 0);
  let empty_handle = empty_handle.unwrap();
  assert!(empty_handle.is_empty() && empty_handle.allocator().is_none());

  for payload in [SHORT, LONG] {
    let source = bytes::BytesMut::from(payload);
    let src_ptr = source.as_ptr();

    let handle = BytesN::<0>::from_shared_bytes_mut(source);
    assert_eq!(handle.as_slice(), payload);
    assert_eq!(handle.as_slice().as_ptr(), src_ptr);

    // The first return to `bytes` promotes the frozen vector inside `bytes` to its shared form;
    // once `handle` drops, the resulting handle is `bytes`' own unique handle with no nested
    // packvec owner.
    let sliced = handle.slice(1..4);
    drop(handle);
    let back = bytes::Bytes::from(sliced);
    assert!(back.is_unique());
    assert_eq!(back.as_ref(), &payload[1..4]);
    assert_eq!(back.as_ptr(), src_ptr.wrapping_add(1));

    let again = BytesN::<0>::from_shared_bytes(back);
    let mut back2 = None;
    let round_trip = allocation_counter::measure(|| {
      back2 = Some(bytes::Bytes::from(again));
    });
    assert_eq!(round_trip.count_total, 0);
    let back2 = back2.unwrap();
    assert!(back2.is_unique());
    assert_eq!(back2.as_ref(), &payload[1..4]);
    assert_eq!(back2.as_ptr(), src_ptr.wrapping_add(1));
  }
}

#[test]
fn default_and_wide_budgets_match_from_behavior() {
  let short = bytes::Bytes::copy_from_slice(SHORT);
  let short_default = Bytes::from_shared_bytes(short.clone());
  assert_eq!(short_default.as_slice(), SHORT);
  assert!(short_default.allocator().is_none());

  let short_wide = BytesN::<64>::from_shared_bytes(short);
  assert_eq!(short_wide.as_slice(), SHORT);
  assert!(short_wide.allocator().is_none());

  let long = bytes::Bytes::copy_from_slice(LONG);
  let long_ptr = long.as_ptr();
  let long_default = Bytes::from_shared_bytes(long.clone());
  assert_eq!(long_default.as_slice().as_ptr(), long_ptr);
  let long_wide = BytesN::<64>::from_shared_bytes(long);
  assert_eq!(long_wide.as_slice().as_ptr(), long_ptr);

  let short_mut = bytes::BytesMut::from(SHORT);
  let short_mut_default = Bytes::from_shared_bytes_mut(short_mut);
  assert_eq!(short_mut_default.as_slice(), SHORT);
  assert!(short_mut_default.allocator().is_none());
}

#[test]
fn utf8_try_from_shared_bytes_and_mut_round_trip_and_return_invalid_input() {
  let empty = bytes::Bytes::new();
  let mut empty_text = None;
  let empty_allocs = allocation_counter::measure(|| {
    empty_text = Some(Utf8BytesN::<0>::try_from_shared_bytes(empty).unwrap());
  });
  assert_eq!(empty_allocs.count_total, 0);
  assert!(empty_text.unwrap().is_empty());

  let empty_mut = bytes::BytesMut::new();
  let mut empty_mut_text = None;
  let empty_mut_allocs = allocation_counter::measure(|| {
    empty_mut_text = Some(Utf8BytesN::<0>::try_from_shared_bytes_mut(empty_mut).unwrap());
  });
  assert_eq!(empty_mut_allocs.count_total, 0);
  assert!(empty_mut_text.unwrap().is_empty());

  for payload in [SHORT, LONG] {
    let source = bytes::Bytes::copy_from_slice(payload);
    let src_ptr = source.as_ptr();
    let text = Utf8BytesN::<0>::try_from_shared_bytes(source.clone()).unwrap();
    assert_eq!(text.as_bytes(), payload);
    assert_eq!(text.as_bytes().as_ptr(), src_ptr);

    let mut back = None;
    let round_trip = allocation_counter::measure(|| {
      back = Some(bytes::Bytes::from(text));
    });
    assert_eq!(round_trip.count_total, 0);
    assert_eq!(back.unwrap().as_ptr(), src_ptr);

    let buf = bytes::BytesMut::from(payload);
    let buf_ptr = buf.as_ptr();
    let text = Utf8BytesN::<0>::try_from_shared_bytes_mut(buf).unwrap();
    assert_eq!(text.as_bytes(), payload);
    assert_eq!(text.as_bytes().as_ptr(), buf_ptr);
    let back = bytes::Bytes::from(text);
    assert!(back.is_unique());
    assert_eq!(back.as_ptr(), buf_ptr);

    let again = Utf8BytesN::<0>::try_from_shared_bytes(back).unwrap();
    let mut back2 = None;
    let round_trip = allocation_counter::measure(|| {
      back2 = Some(bytes::Bytes::from(again));
    });
    assert_eq!(round_trip.count_total, 0);
    let back2 = back2.unwrap();
    assert!(back2.is_unique());
    assert_eq!(back2.as_ptr(), buf_ptr);
  }

  // Default budget mirrors `TryFrom<bytes::Bytes>` and `TryFrom<bytes::BytesMut>`.
  let short_default =
    Utf8Bytes::try_from_shared_bytes(bytes::Bytes::copy_from_slice(SHORT)).unwrap();
  assert_eq!(short_default.as_str(), "hello");
  assert!(short_default.allocator().is_none());

  let invalid_bytes = bytes::Bytes::copy_from_slice(&[0xff, 0xfe, b'a']);
  let ptr = invalid_bytes.as_ptr();
  let mut err = None;
  let allocs = allocation_counter::measure(|| {
    err = Some(Utf8BytesN::<0>::try_from_shared_bytes(invalid_bytes).unwrap_err());
  });
  assert_eq!(allocs.count_total, 0);
  let err = err.unwrap();
  assert_eq!(err.as_bytes(), &[0xff, 0xfe, b'a']);
  assert_eq!(err.into_bytes().as_ptr(), ptr);

  let invalid_mut = bytes::BytesMut::from(&[0xff, 0xfe, b'a'][..]);
  let ptr = invalid_mut.as_ptr();
  let mut err = None;
  let allocs = allocation_counter::measure(|| {
    err = Some(Utf8BytesN::<0>::try_from_shared_bytes_mut(invalid_mut).unwrap_err());
  });
  assert_eq!(allocs.count_total, 0);
  let err = err.unwrap();
  assert_eq!(err.as_bytes(), &[0xff, 0xfe, b'a']);
  assert_eq!(err.into_bytes().as_ptr(), ptr);
}

#[test]
fn u0_string_and_static_str_zero_copy_idioms() {
  let static_text: &'static str = "hello static";
  let borrowed = BytesN::<0>::try_from_static(static_text.as_bytes()).unwrap();
  assert_eq!(borrowed.as_slice().as_ptr(), static_text.as_ptr());

  let owned = String::from("hello owned string");
  let owned_ptr = owned.as_ptr();
  let mut adopted = None;
  let allocs = allocation_counter::measure(|| {
    adopted = Some(BytesN::<0>::from(owned.into_bytes()));
  });
  assert_eq!(allocs.count_total, 0);
  assert_eq!(adopted.unwrap().as_slice().as_ptr(), owned_ptr);
}
