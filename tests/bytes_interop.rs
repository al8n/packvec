//! Integration tests for optional `bytes` 1.12 interoperability and `packvec::compat`.

#![cfg(feature = "bytes")]

#[cfg(feature = "std")]
use std::io::{IoSlice, Read, Write};
#[cfg(packvec_atomic)]
use std::sync::{
  Arc,
  atomic::{AtomicUsize, Ordering},
};
use std::{
  mem::MaybeUninit,
  panic::{AssertUnwindSafe, catch_unwind},
  ptr,
};

#[cfg(packvec_atomic)]
use packvec::{AssocInlineSize, FromUtf8Error, Utf8Bytes, Utf8BytesMut, Utf8BytesN};
use packvec::{
  Buf, BufMut, Bytes, BytesMut, BytesMutN, BytesN, InvalidIntegerLength, TryCopyToBytesError,
  TryGetError, TryGetIntegerError, TryPutError,
  compat::{BytesBuf, PackvecBuf},
};

const WORD: usize = size_of::<usize>();
static INPUT: &[u8] = b"\xffFqrjrDqPhvTc45vvq33f6bJrUtyHESuTeklWKgYd64xgzxJwvAkpYYnpNJyZSRn";

#[cfg(packvec_atomic)]
#[derive(Debug)]
struct DropTrackOwner {
  data: std::vec::Vec<u8>,
  drops: Arc<AtomicUsize>,
}

#[cfg(packvec_atomic)]
impl DropTrackOwner {
  fn new(data: std::vec::Vec<u8>, drops: Arc<AtomicUsize>) -> Self {
    Self { data, drops }
  }
}

#[cfg(packvec_atomic)]
impl AsRef<[u8]> for DropTrackOwner {
  fn as_ref(&self) -> &[u8] {
    &self.data
  }
}

#[cfg(packvec_atomic)]
impl Drop for DropTrackOwner {
  fn drop(&mut self) {
    self.drops.fetch_add(1, Ordering::SeqCst);
  }
}

fn read_with_bytes_buf<B: bytes::Buf>(buf: &mut B) -> (u8, u16, u32, std::vec::Vec<u8>) {
  let first = buf.get_u8();
  let second = buf.get_u16();
  let third = buf.get_u32_le();
  let tail = buf.copy_to_bytes(buf.remaining()).to_vec();
  (first, second, third, tail)
}

fn write_with_bytes_buf_mut<B: bytes::BufMut>(buf: &mut B, payload: &[u8]) {
  buf.put_u8(0x7f);
  buf.put_u16(0x1234);
  buf.put_slice(payload);
  buf.put_bytes(b'!', 2);
}

#[test]
fn try_get_error_bidirectional_conversion() {
  let pv = TryGetError {
    requested: 16,
    available: 5,
  };
  let b: bytes::TryGetError = pv.into();
  assert_eq!(b.requested, 16);
  assert_eq!(b.available, 5);
  let back: TryGetError = b.into();
  assert_eq!(back, pv);
}

#[test]
fn direct_bytes_buf_on_inline_and_static_vec() {
  let mut inline = Bytes::try_copy_from_slice(b"\x01\x02\x03\x04\x05\x06\x07ok").unwrap();
  assert_eq!(bytes::Buf::remaining(&inline), 9);
  assert!(bytes::Buf::has_remaining(&inline));
  assert_eq!(
    bytes::Buf::chunk(&inline),
    b"\x01\x02\x03\x04\x05\x06\x07ok"
  );
  let parsed = read_with_bytes_buf(&mut inline);
  assert_eq!(parsed, (1, 0x0203, 0x0706_0504, b"ok".to_vec()));
  assert!(!bytes::Buf::has_remaining(&inline));

  static STATIC_DATA: &[u8] = b"static-payload-longer-than-thirty-two-bytes-for-zero-copy";
  let mut st = Bytes::from_static(STATIC_DATA);
  let expected_ptr = STATIC_DATA.as_ptr();
  let empty = bytes::Buf::copy_to_bytes(&mut st, 0);
  assert!(empty.is_empty());
  assert_eq!(bytes::Buf::remaining(&st), STATIC_DATA.len());

  let head = bytes::Buf::copy_to_bytes(&mut st, 15);
  assert_eq!(&head[..], &STATIC_DATA[..15]);
  assert_eq!(head.as_ptr(), expected_ptr);
  assert_eq!(bytes::Buf::remaining(&st), STATIC_DATA.len() - 15);

  let st_wide = BytesN::<64>::try_from_static(STATIC_DATA).unwrap();
  let st_bb = bytes::Bytes::from(st_wide);
  assert_eq!(&st_bb[..], STATIC_DATA);
  assert_eq!(st_bb.as_ptr(), expected_ptr);

  #[cfg(feature = "std")]
  {
    let empty_allocs = allocation_counter::measure(|| {
      let empty_bb = bytes::Bytes::from(Bytes::new());
      assert!(empty_bb.is_empty());
    });
    assert_eq!(empty_allocs.count_total, 0);

    let static_allocs = allocation_counter::measure(|| {
      let mut s = Bytes::from_static(STATIC_DATA);
      let head = bytes::Buf::copy_to_bytes(&mut s, 20);
      assert_eq!(head.as_ptr(), expected_ptr);
      let rest = bytes::Bytes::from(s);
      assert_eq!(rest.as_ptr(), unsafe { expected_ptr.add(20) });
    });
    assert_eq!(static_allocs.count_total, 0);
  }

  let mut dst = [0u8; 4];
  bytes::Buf::copy_to_slice(&mut st, &mut dst);
  assert_eq!(&dst, &STATIC_DATA[15..19]);

  assert!(
    catch_unwind(AssertUnwindSafe(|| {
      let rem = bytes::Buf::remaining(&st);
      bytes::Buf::advance(&mut st, rem + 1);
    }))
    .is_err()
  );
  assert!(
    catch_unwind(AssertUnwindSafe(|| {
      let mut too_big = [0u8; 128];
      bytes::Buf::copy_to_slice(&mut st, &mut too_big);
    }))
    .is_err()
  );
  assert!(
    catch_unwind(AssertUnwindSafe(|| {
      let rem = bytes::Buf::remaining(&st);
      let _ = bytes::Buf::copy_to_bytes(&mut st, rem + 1);
    }))
    .is_err()
  );

  // Non-default inline budget past Bytes::INLINE_CAPACITY still converts via copy_to_bytes even
  // when `packvec_atomic` is disabled.
  let long_inline = [b'x'; 80];
  let mut wide_inline = BytesN::<128>::try_inline_from_slice(&long_inline).unwrap();
  let copied = bytes::Buf::copy_to_bytes(&mut wide_inline, 80);
  assert_eq!(&copied[..], &long_inline[..]);
  assert_eq!(bytes::Buf::remaining(&wide_inline), 0);
}

#[cfg(packvec_atomic)]
#[test]
fn direct_bytes_buf_and_from_zero_copy_on_heap_vec() {
  fn check_budget<const N: usize>()
  where
    [u8; N]: AssocInlineSize,
  {
    let drops = Arc::new(AtomicUsize::new(0));
    let raw: std::vec::Vec<u8> = (0..80).collect();
    let ptr = raw.as_ptr();
    let owner = DropTrackOwner::new(raw, Arc::clone(&drops));
    let mut handle = BytesN::<N>::try_from_owner(owner).unwrap();

    let first_half = bytes::Buf::copy_to_bytes(&mut handle, 35);
    assert_eq!(first_half.as_ptr(), ptr);
    assert_eq!(&first_half[..], &(0..35).collect::<std::vec::Vec<u8>>()[..]);

    let second_half: bytes::Bytes = handle.into();
    assert_eq!(second_half.as_ptr(), unsafe { ptr.add(35) });
    assert_eq!(drops.load(Ordering::SeqCst), 0);

    drop(first_half);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    drop(second_half);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
  }

  check_budget::<{ 4 * WORD }>();
  check_budget::<0>();
  check_budget::<{ 3 * WORD }>();
  check_budget::<64>();

  // Empty conversion does not wrap/retain an owner.
  let drops = Arc::new(AtomicUsize::new(0));
  let owner = DropTrackOwner::new(vec![1, 2, 3], Arc::clone(&drops));
  let empty_handle = Bytes::from_owner(owner).slice(0..0);
  let converted: bytes::Bytes = empty_handle.into();
  assert!(converted.is_empty());
  assert_eq!(drops.load(Ordering::SeqCst), 1);

  // Two-word vector budget also preserves heap buffer zero-copy via split_to_default / From.
  let two_word_vec: std::vec::Vec<u8> = (0..48).collect();
  let ptr = two_word_vec.as_ptr();
  let mut handle = BytesN::<{ 2 * WORD }>::try_from_vec(two_word_vec).unwrap();
  let frame = bytes::Buf::copy_to_bytes(&mut handle, 24);
  assert_eq!(frame.as_ptr(), ptr);
  let rest: bytes::Bytes = handle.into();
  assert_eq!(rest.as_ptr(), unsafe { ptr.add(24) });
  assert_eq!(&frame[..], &(0..24).collect::<std::vec::Vec<u8>>()[..]);
  assert_eq!(&rest[..], &(24..48).collect::<std::vec::Vec<u8>>()[..]);
}

#[test]
fn direct_bytes_buf_mut_bounded_reclaim_and_safety_checks() {
  let mut buf = BytesMutN::<WORD>::new();
  let cap = BytesMutN::<WORD>::INLINE_CAPACITY;
  assert_eq!(bytes::BufMut::remaining_mut(&buf), cap);
  assert!(bytes::BufMut::has_remaining_mut(&buf));

  if cap >= 7 {
    write_with_bytes_buf_mut(&mut buf, &[]);
    assert_eq!(bytes::BufMut::remaining_mut(&buf), cap - 5);
    assert_eq!(bytes::Buf::chunk(&buf), &[0x7f, 0x12, 0x34, b'!', b'!']);

    // Advance front, fill remaining tail slots, then verify front-prefix reclaim on the next `chunk_mut`.
    bytes::Buf::advance(&mut buf, 3);
    assert_eq!(bytes::BufMut::remaining_mut(&buf), cap - 2);
    let chunk = bytes::BufMut::chunk_mut(&mut buf);
    assert_eq!(chunk.len(), cap - 5);
    chunk[..2].copy_from_slice(b"XY");
    // SAFETY: Just initialized the first 2 bytes of `chunk_mut`.
    unsafe { bytes::BufMut::advance_mut(&mut buf, 2) };
    assert_eq!(bytes::Buf::chunk(&buf), b"!!XY");

    let reclaimed = bytes::BufMut::chunk_mut(&mut buf);
    assert_eq!(reclaimed.len(), cap - 4);
    reclaimed[..3].copy_from_slice(b"123");
    // SAFETY: Just initialized the 3 reclaimed slots of `chunk_mut`.
    unsafe { bytes::BufMut::advance_mut(&mut buf, 3) };
    assert_eq!(bytes::Buf::chunk(&buf), b"!!XY123");
  } else {
    bytes::BufMut::put_bytes(&mut buf, b'a', cap);
    bytes::Buf::advance(&mut buf, 1);
    assert_eq!(bytes::BufMut::remaining_mut(&buf), 1);
    let chunk = bytes::BufMut::chunk_mut(&mut buf);
    assert_eq!(chunk.len(), 1);
    chunk.write_byte(0, b'z');
    // SAFETY: Just initialized the reclaimed slot.
    unsafe { bytes::BufMut::advance_mut(&mut buf, 1) };
    assert_eq!(bytes::Buf::chunk(&buf)[cap - 1], b'z');
  }

  let mut full = BytesMutN::<WORD>::new();
  bytes::BufMut::put_bytes(&mut full, b'a', cap);
  assert_eq!(bytes::BufMut::remaining_mut(&full), 0);
  assert!(!bytes::BufMut::has_remaining_mut(&full));
  assert_eq!(bytes::BufMut::chunk_mut(&mut full).len(), 0);

  assert!(
    catch_unwind(AssertUnwindSafe(|| {
      bytes::BufMut::put_u8(&mut full, b'z');
    }))
    .is_err()
  );
  assert!(
    catch_unwind(AssertUnwindSafe(|| {
      // SAFETY: `cnt` exceeds zero remaining spare capacity; testing panic behavior.
      unsafe { bytes::BufMut::advance_mut(&mut full, 1) };
    }))
    .is_err()
  );

  // Larger inline buffer (works in no-alloc too) via `copy_to_bytes`.
  let mut large_inline = BytesMutN::<128>::new();
  let payload = [b'k'; 80];
  bytes::BufMut::put_slice(&mut large_inline, &payload);
  let frame = bytes::Buf::copy_to_bytes(&mut large_inline, 80);
  assert_eq!(&frame[..], &payload[..]);
  assert_eq!(bytes::Buf::remaining(&large_inline), 0);
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn direct_bytes_buf_mut_growable_and_ported_scenarios() {
  let mut buf = BytesMut::new();
  assert_eq!(bytes::BufMut::remaining_mut(&buf), isize::MAX as usize);
  let chunk = bytes::BufMut::chunk_mut(&mut buf);
  assert_eq!(chunk.len(), BytesMut::INLINE_CAPACITY);

  let mut zero_inline = BytesMutN::<0>::new();
  assert!(bytes::BufMut::chunk_mut(&mut zero_inline).len() >= 64);

  // Put from bytes::Bytes, bytes::BytesMut, and disjoint Chain.
  bytes::BufMut::put(&mut buf, bytes::Bytes::from_static(b"hello "));
  let mut part = bytes::BytesMut::from(&b"world"[..]);
  bytes::BufMut::put(&mut buf, &mut part);
  assert_eq!(bytes::Buf::remaining(&part), 0);
  let chained = bytes::Buf::chain(&b"!"[..], &b"?"[..]);
  bytes::BufMut::put(&mut buf, chained);
  assert_eq!(&buf[..], b"hello world!?");

  // Ported byte write / read sequences from bytes::test_buf_mut.
  let mut seq = BytesMut::new();
  for byte in 0..=255u8 {
    bytes::BufMut::put_u8(&mut seq, byte);
  }
  assert_eq!(seq.len(), 256);
  for byte in 0..=255u8 {
    assert_eq!(bytes::Buf::get_u8(&mut seq), byte);
  }

  let mut nums = BytesMut::new();
  bytes::BufMut::put_i8(&mut nums, -1);
  bytes::BufMut::put_i8(&mut nums, i8::MIN);
  bytes::BufMut::put_u16(&mut nums, 0x1234);
  bytes::BufMut::put_u16_le(&mut nums, 0x1234);
  bytes::BufMut::put_uint(&mut nums, 0x010203, 3);
  bytes::BufMut::put_int_le(&mut nums, -1, 3);
  bytes::BufMut::put_f32(&mut nums, 1.25);
  bytes::BufMut::put_f64_le(&mut nums, -2.5);
  assert_eq!(bytes::Buf::get_i8(&mut nums), -1);
  assert_eq!(bytes::Buf::get_i8(&mut nums), i8::MIN);
  assert_eq!(bytes::Buf::get_u16(&mut nums), 0x1234);
  assert_eq!(bytes::Buf::get_u16_le(&mut nums), 0x1234);
  assert_eq!(bytes::Buf::get_uint(&mut nums, 3), 0x010203);
  assert_eq!(bytes::Buf::get_int_le(&mut nums, 3), -1);
  assert_eq!(bytes::Buf::get_f32(&mut nums), 1.25);
  assert_eq!(bytes::Buf::get_f64_le(&mut nums), -2.5);
  assert!(!bytes::Buf::has_remaining(&nums));

  // Uninit chunk writes with advance_mut.
  let mut raw = BytesMut::with_capacity(8);
  let slice = bytes::BufMut::chunk_mut(&mut raw);
  slice[..4].copy_from_slice(b"ABCD");
  // SAFETY: Initialized first 4 bytes of `chunk_mut`.
  unsafe { bytes::BufMut::advance_mut(&mut raw, 4) };
  assert_eq!(&raw[..], b"ABCD");
}

#[cfg(packvec_atomic)]
#[test]
fn direct_bytes_buf_copy_to_bytes_mut_heap_zero_copy() {
  let mut buf = BytesMut::with_capacity(128);
  let payload: std::vec::Vec<u8> = (0..96).collect();
  bytes::BufMut::put_slice(&mut buf, &payload);
  let ptr = buf.as_ptr();

  let frame = bytes::Buf::copy_to_bytes(&mut buf, 48);
  assert_eq!(frame.as_ptr(), ptr);
  assert_eq!(&frame[..], &payload[..48]);
  assert_eq!(bytes::Buf::chunk(&buf), &payload[48..]);
}

#[test]
fn reverse_packvec_buf_on_bytes_and_bytes_mut() {
  let mut b = bytes::Bytes::from_static(INPUT);
  assert_eq!(Buf::remaining(&b), 64);
  assert_eq!(Buf::chunk(&b), INPUT);
  assert!(Buf::has_remaining(&b));
  assert_eq!(Buf::try_get_u8(&mut b), Ok(0xff));
  assert_eq!(Buf::try_get_int(&mut b, 2), Ok(i64::from(0x4671_i16)));
  assert_eq!(
    Buf::try_get_uint(&mut b, 9),
    Err(TryGetIntegerError::InvalidLength(InvalidIntegerLength(9)))
  );
  assert_eq!(Buf::remaining(&b), 61);
  assert_eq!(Buf::try_advance(&mut b, 1), Ok(()));
  assert_eq!(
    Buf::try_advance(&mut b, 100),
    Err(packvec::OutOfBounds::new(100, 60))
  );

  let empty = Buf::try_copy_to_bytes(&mut b, 0).unwrap();
  assert!(empty.is_empty());

  // A frame that fits inline is copied, as the crate's own `copy_to_bytes` copies it.
  let small_ptr = b.as_ptr();
  let small = Buf::copy_to_bytes(&mut b, 10);
  assert_eq!(&small[..], &INPUT[4..14]);
  assert_ne!(small.as_ptr(), small_ptr);

  // Past inline capacity checks atomic vs non-atomic copy limit behavior.
  let long = &INPUT[14..];
  assert!(long.len() > Bytes::INLINE_CAPACITY);
  let long_ptr = b.as_ptr();
  #[cfg(packvec_atomic)]
  {
    let frame = Buf::try_copy_to_bytes(&mut b, long.len()).unwrap();
    assert_eq!(&frame[..], long);
    assert_eq!(frame.as_ptr(), long_ptr);
    assert_eq!(Buf::remaining(&b), 0);
  }
  #[cfg(not(packvec_atomic))]
  {
    let _ = long_ptr;
    assert_eq!(
      Buf::try_copy_to_bytes(&mut b, long.len()),
      Err(TryCopyToBytesError::Capacity(TryPutError {
        requested: long.len(),
        available: Bytes::INLINE_CAPACITY,
      }))
    );
    assert_eq!(Buf::remaining(&b), long.len());
  }

  let mut bm = bytes::BytesMut::from(INPUT);
  let bm_ptr = bm.as_ptr();
  let bm_first = Buf::copy_to_bytes(&mut bm, 12);
  assert_eq!(&bm_first[..], &INPUT[..12]);
  assert_ne!(bm_first.as_ptr(), bm_ptr);
  assert_eq!(Buf::remaining(&bm), 52);
  #[cfg(packvec_atomic)]
  {
    let frame_ptr = bm.as_ptr();
    let frame = Buf::copy_to_bytes(&mut bm, Bytes::INLINE_CAPACITY + 1);
    assert_eq!(frame.as_ptr(), frame_ptr);
    assert_eq!(Buf::remaining(&bm), 51 - Bytes::INLINE_CAPACITY);
  }
  let left = Buf::remaining(&bm);
  assert_eq!(
    Buf::try_copy_to_bytes(&mut bm, left + 1),
    Err(TryCopyToBytesError::NotEnoughBytes(TryGetError {
      requested: left + 1,
      available: left,
    }))
  );
}

#[test]
fn reverse_packvec_buf_mut_on_bytes_mut() {
  let mut dst = bytes::BytesMut::with_capacity(8);
  assert_eq!(BufMut::remaining_mut(&dst), isize::MAX as usize);
  assert!(BufMut::has_remaining_mut(&dst));

  // `try_advance_mut` MUST check current spare capacity (8), NOT `remaining_mut()` (isize::MAX).
  assert_eq!(
    // SAFETY: `cnt` exceeds spare capacity; verifying non-panicking bounds check leaves buffer clean.
    unsafe { BufMut::try_advance_mut(&mut dst, 9) },
    Err(TryPutError {
      requested: 9,
      available: 8,
    })
  );
  assert_eq!(dst.len(), 0);

  let chunk = BufMut::chunk_mut(&mut dst);
  assert!(chunk.len() >= 8);
  chunk[..4].copy_from_slice(b"test");
  // SAFETY: First 4 bytes of `chunk_mut` were just initialized.
  assert_eq!(unsafe { BufMut::try_advance_mut(&mut dst, 4) }, Ok(()));
  assert_eq!(&dst[..], b"test");

  assert_eq!(BufMut::try_put_u16(&mut dst, 0xabcd), Ok(()));
  assert_eq!(BufMut::try_put_bytes(&mut dst, b'.', 2), Ok(()));
  assert_eq!(&dst[..], b"test\xab\xcd..");

  // Checked integer writes via packvec::BufMut on bytes::BytesMut.
  assert!(BufMut::try_put_uint_checked(&mut dst, 256, 1).is_err());
  assert_eq!(BufMut::try_put_uint_checked(&mut dst, 255, 1), Ok(()));
  assert_eq!(&dst[dst.len() - 1..], &[255]);

  // Broken Buf contract stops cleanly in `try_put` without panicking or looping forever.
  struct Stall;
  impl Buf for Stall {
    fn remaining(&self) -> usize {
      4
    }

    fn chunk(&self) -> &[u8] {
      &[]
    }

    fn advance(&mut self, _: usize) {}
  }

  let before = dst.len();
  assert_eq!(
    BufMut::try_put(&mut dst, Stall),
    Err(TryPutError {
      requested: 4,
      available: BufMut::remaining_mut(&dst),
    })
  );
  assert_eq!(dst.len(), before);

  // Source reporting more than `remaining_mut()` (saturated Chain-style count) is refused cleanly.
  struct Saturated;
  impl Buf for Saturated {
    fn remaining(&self) -> usize {
      usize::MAX
    }

    fn chunk(&self) -> &[u8] {
      b"ab"
    }

    fn advance(&mut self, _: usize) {}
  }

  assert_eq!(
    BufMut::try_put(&mut dst, Saturated),
    Err(TryPutError {
      requested: usize::MAX,
      available: BufMut::remaining_mut(&dst),
    })
  );
  assert_eq!(dst.len(), before);

  // Source whose `remaining()` fails to drop by `cnt` stops cleanly after partial write.
  struct StickyCount(usize);
  impl Buf for StickyCount {
    fn remaining(&self) -> usize {
      self.0
    }

    fn chunk(&self) -> &[u8] {
      b"ab"
    }

    fn advance(&mut self, _: usize) {
      // Drops by 1 instead of 2.
      self.0 = self.0.saturating_sub(1);
    }
  }

  assert!(BufMut::try_put(&mut dst, StickyCount(4)).is_err());

  // Good `packvec::Bytes` into `bytes::BytesMut` via `BufMut::put`.
  let mut out = bytes::BytesMut::new();
  BufMut::put(&mut out, Bytes::from_static(b"from-packvec"));
  assert_eq!(&out[..], b"from-packvec");

  // Consumed prefix (`advance` on `KIND_VEC` and `split_to` on unique `KIND_ARC`) preserves
  // `remaining_mut()` bounds and grows/reclaims across every `BufMut` write entry point.
  let mut prefixed = bytes::BytesMut::with_capacity(8);
  prefixed.extend_from_slice(b"12345678");
  Buf::advance(&mut prefixed, 3);
  assert_eq!(
    BufMut::remaining_mut(&prefixed),
    (isize::MAX as usize) - prefixed.len()
  );
  let over = BufMut::remaining_mut(&prefixed) + 1;
  assert_eq!(
    BufMut::try_put_bytes(&mut prefixed, b'x', over),
    Err(TryPutError {
      requested: over,
      available: BufMut::remaining_mut(&prefixed),
    })
  );
  assert!(BufMut::chunk_mut(&mut prefixed).len() >= 64);
  assert_eq!(BufMut::try_put_u8(&mut prefixed, b'!'), Ok(()));
  assert_eq!(BufMut::try_put_i8(&mut prefixed, b'?' as i8), Ok(()));
  assert_eq!(BufMut::try_put_slice(&mut prefixed, b"-slice"), Ok(()));
  assert_eq!(BufMut::try_put_bytes(&mut prefixed, b'.', 4), Ok(()));
  assert_eq!(
    BufMut::try_put(&mut prefixed, Buf::chain(&b"A"[..], &b"B"[..])),
    Ok(())
  );
  assert_eq!(&prefixed[..], b"45678!?-slice....AB");

  let split_head = prefixed.split_to(5);
  drop(split_head);
  assert_eq!(BufMut::try_put_slice(&mut prefixed, b"-tail"), Ok(()));
  assert_eq!(&prefixed[..], b"!?-slice....AB-tail");
}

// `BytesBuf` grows a wrapped `bytes::BytesMut` through `bytes`, which counts the consumed prefix in
// the vector it grows, as the `compat` module documentation says.
#[test]
#[should_panic(expected = "capacity overflow")]
fn bytes_buf_grows_a_wrapped_bytes_mut_as_bytes_does() {
  let mut inner = bytes::BytesMut::from(&b"ab"[..]);
  Buf::advance(&mut inner, 1);
  let mut buf = BytesBuf::new(inner);
  let _ = BufMut::try_put_bytes(&mut buf, 0, isize::MAX as usize - 1);
}

#[cfg(packvec_atomic)]
#[test]
fn zero_copy_from_and_utf8_conversions() {
  // 1. bytes::Bytes -> packvec::Bytes -> bytes::Bytes keeps owner alive and address identical.
  let drops = Arc::new(AtomicUsize::new(0));
  let data = (0..128).collect::<std::vec::Vec<u8>>();
  let ptr = data.as_ptr();
  let bb = bytes::Bytes::from_owner(DropTrackOwner::new(data, Arc::clone(&drops)));

  let pv = Bytes::from(bb);
  assert_eq!(pv.as_ptr(), ptr);
  let slice = pv.slice(16..64);
  let bb2 = bytes::Bytes::from(pv);
  assert_eq!(bb2.as_ptr(), ptr);
  assert_eq!(drops.load(Ordering::SeqCst), 0);

  drop(bb2);
  assert_eq!(drops.load(Ordering::SeqCst), 0);
  drop(slice);
  assert_eq!(drops.load(Ordering::SeqCst), 1);

  // A value that fits inline is copied, and the source is released at once.
  let short_drops = Arc::new(AtomicUsize::new(0));
  let short_bb = bytes::Bytes::from_owner(DropTrackOwner::new(
    b"short".to_vec(),
    Arc::clone(&short_drops),
  ));
  let short_ptr = short_bb.as_ptr();
  let pv_short = Bytes::from(short_bb);
  assert_eq!(&pv_short[..], b"short");
  assert_ne!(pv_short.as_ptr(), short_ptr);
  assert!(pv_short.is_unique());
  assert_eq!(short_drops.load(Ordering::SeqCst), 1);
  let short_mut = Bytes::from(bytes::BytesMut::from(&b"short-mut"[..]));
  assert_eq!(&short_mut[..], b"short-mut");
  assert!(short_mut.is_unique());

  // Empty fast path does not retain empty bytes::Bytes / bytes::BytesMut owners.
  let empty_drops = Arc::new(AtomicUsize::new(0));
  let empty_bb = bytes::Bytes::from_owner(DropTrackOwner::new(
    b"unused".to_vec(),
    Arc::clone(&empty_drops),
  ))
  .slice(0..0);
  let pv_empty = Bytes::from(empty_bb);
  assert!(pv_empty.is_empty());
  assert_eq!(empty_drops.load(Ordering::SeqCst), 1);

  // 2. bytes::BytesMut -> packvec::Bytes zero-copy freeze.
  let bmut = bytes::BytesMut::from(&b"freeze-from-bytes-mut-zero-copy-check"[..]);
  let bmut_ptr = bmut.as_ptr();
  let pv_from_mut = Bytes::from(bmut);
  assert_eq!(pv_from_mut.as_ptr(), bmut_ptr);
  assert_eq!(&pv_from_mut[..], b"freeze-from-bytes-mut-zero-copy-check");

  let empty_mut = Bytes::from(bytes::BytesMut::with_capacity(64));
  assert!(empty_mut.is_empty());

  // 3. packvec::BytesMut -> bytes::Bytes zero-copy freeze.
  let mut pv_mut = BytesMut::with_capacity(64);
  pv_mut.extend_from_slice(b"freeze-from-packvec-mut-zero-copy-check");
  let pv_mut_ptr = pv_mut.as_ptr();
  let bb_from_pv_mut = bytes::Bytes::from(pv_mut);
  assert_eq!(bb_from_pv_mut.as_ptr(), pv_mut_ptr);
  assert_eq!(
    &bb_from_pv_mut[..],
    b"freeze-from-packvec-mut-zero-copy-check"
  );

  let empty_bb_from_pv = bytes::Bytes::from(BytesMut::with_capacity(64));
  assert!(empty_bb_from_pv.is_empty());

  // 4. UTF-8 conversions.
  let text_bb = bytes::Bytes::from_static(b"caf\xc3\xa9-zero-copy-utf8-string-past-inline");
  let text_ptr = text_bb.as_ptr();
  let u = Utf8Bytes::try_from(text_bb).unwrap();
  assert_eq!(u.as_ptr(), text_ptr);
  let u_bb = bytes::Bytes::from(u);
  assert_eq!(u_bb.as_ptr(), text_ptr);

  let bad_bb = bytes::Bytes::from_static(b"bad-\xff-bytes");
  let bad_ptr = bad_bb.as_ptr();
  let err: FromUtf8Error<bytes::Bytes> = Utf8Bytes::try_from(bad_bb).unwrap_err();
  assert_eq!(err.utf8_error().valid_up_to(), 4);
  assert_eq!(err.into_bytes().as_ptr(), bad_ptr);

  let mut text_bmut = bytes::BytesMut::from(&b"mutable-utf8-zero-copy-payload-past-inline"[..]);
  let text_bmut_ptr = text_bmut.as_ptr();
  let u2 = Utf8Bytes::try_from(text_bmut).unwrap();
  assert_eq!(u2.as_ptr(), text_bmut_ptr);

  text_bmut = bytes::BytesMut::from(&b"bad-\xfe"[..]);
  let bad_mut_err = Utf8Bytes::try_from(text_bmut).unwrap_err();
  assert_eq!(bad_mut_err.as_bytes(), b"bad-\xfe");

  let pv_utf8_mut = Utf8BytesMut::copy_from_str("hello-utf8-mut-with-heap-storage-bytes");
  let pv_utf8_ptr = pv_utf8_mut.as_ptr();
  let bb_from_utf8_mut = bytes::Bytes::from(pv_utf8_mut);
  assert_eq!(bb_from_utf8_mut.as_ptr(), pv_utf8_ptr);

  let u_narrow = Utf8BytesN::<0>::try_inline_from_str("").unwrap();
  assert!(bytes::Bytes::from(u_narrow).is_empty());
}

#[test]
fn compat_from_bytes_and_to_bytes_full_surface_and_nbytes_parity() {
  // Fixed-width + float + variable-width reads through BytesBuf and PackvecBuf.
  let mut payload = [0u8; 64];
  {
    let mut w = PackvecBuf::new(BytesMutN::<128>::new());
    bytes::BufMut::put_u8(&mut w, 0x11);
    bytes::BufMut::put_i8(&mut w, -2);
    bytes::BufMut::put_u16(&mut w, 0x1234);
    bytes::BufMut::put_u16_le(&mut w, 0x5678);
    bytes::BufMut::put_u32_ne(&mut w, 0x89ab_cdef);
    bytes::BufMut::put_i64(&mut w, -0x0102_0304_0506_0708);
    bytes::BufMut::put_u128_le(&mut w, 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10);
    bytes::BufMut::put_uint(&mut w, 0xabcdef, 3);
    bytes::BufMut::put_int_le(&mut w, -42, 2);
    bytes::BufMut::put_f32(&mut w, 3.5);
    bytes::BufMut::put_f64_le(&mut w, -12.75);
    let inner = w.into_inner();
    let written = inner.len();
    payload[..written].copy_from_slice(&inner);

    let mut r = BytesBuf::new(&payload[..written]);
    assert_eq!(Buf::get_u8(&mut r), 0x11);
    assert_eq!(Buf::get_i8(&mut r), -2);
    assert_eq!(Buf::get_u16(&mut r), 0x1234);
    assert_eq!(Buf::get_u16_le(&mut r), 0x5678);
    assert_eq!(Buf::get_u32_ne(&mut r), 0x89ab_cdef);
    assert_eq!(Buf::get_i64(&mut r), -0x0102_0304_0506_0708);
    assert_eq!(
      Buf::get_u128_le(&mut r),
      0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10
    );
    assert_eq!(Buf::try_get_uint(&mut r, 3), Ok(0xabcdef));
    assert_eq!(Buf::try_get_int_le(&mut r, 2), Ok(-42));
    assert_eq!(Buf::get_f32(&mut r), 3.5);
    assert_eq!(Buf::get_f64_le(&mut r), -12.75);
    assert_eq!(Buf::remaining(&r), 0);
  }

  // `BytesBuf::try_get_uint*`/`try_get_int*` NEVER panic on `nbytes > 8` (even if buffer is empty
  // or large!), whereas `PackvecBuf::try_get_uint*`/`try_get_int*` map InvalidLength -> panic and
  // NotEnoughBytes -> bytes::TryGetError.
  for buf in [&b""[..], &b"0123456789ab"[..]] {
    let mut fb = BytesBuf::new(buf);
    let before = Buf::remaining(&fb);
    assert_eq!(
      Buf::try_get_uint(&mut fb, 9),
      Err(TryGetIntegerError::InvalidLength(InvalidIntegerLength(9)))
    );
    assert_eq!(
      Buf::try_get_uint_le(&mut fb, 12),
      Err(TryGetIntegerError::InvalidLength(InvalidIntegerLength(12)))
    );
    assert_eq!(
      Buf::try_get_uint_ne(&mut fb, 9),
      Err(TryGetIntegerError::InvalidLength(InvalidIntegerLength(9)))
    );
    assert_eq!(
      Buf::try_get_int(&mut fb, 9),
      Err(TryGetIntegerError::InvalidLength(InvalidIntegerLength(9)))
    );
    assert_eq!(
      Buf::try_get_int_le(&mut fb, 9),
      Err(TryGetIntegerError::InvalidLength(InvalidIntegerLength(9)))
    );
    assert_eq!(
      Buf::try_get_int_ne(&mut fb, 9),
      Err(TryGetIntegerError::InvalidLength(InvalidIntegerLength(9)))
    );
    assert_eq!(Buf::remaining(&fb), before);
  }

  let mut short_fb = BytesBuf::new(&b"\x01\x02"[..]);
  assert_eq!(
    Buf::try_get_uint(&mut short_fb, 4),
    Err(TryGetIntegerError::NotEnoughBytes(TryGetError {
      requested: 4,
      available: 2,
    }))
  );

  let mut tb = PackvecBuf::new(&b"\x01\x02\x03"[..]);
  assert_eq!(
    bytes::Buf::try_get_uint(&mut tb, 4),
    Err(bytes::TryGetError {
      requested: 4,
      available: 3,
    })
  );
  assert_eq!(bytes::Buf::try_get_int_le(&mut tb, 3), Ok(0x0003_0201_i64));

  // Zero-byte signed reads and negative 3-byte sign extension through BytesBuf and PackvecBuf.
  let mut empty_fb = BytesBuf::new(&b""[..]);
  assert_eq!(Buf::try_get_int(&mut empty_fb, 0), Ok(0));
  assert_eq!(Buf::try_get_int_le(&mut empty_fb, 0), Ok(0));
  assert_eq!(Buf::get_int(&mut empty_fb, 0), 0);
  assert_eq!(Buf::get_int_le(&mut empty_fb, 0), 0);

  let mut empty_tb = PackvecBuf::new(&b""[..]);
  assert_eq!(bytes::Buf::try_get_int(&mut empty_tb, 0), Ok(0));
  assert_eq!(bytes::Buf::try_get_int_le(&mut empty_tb, 0), Ok(0));
  assert_eq!(bytes::Buf::get_int(&mut empty_tb, 0), 0);
  assert_eq!(bytes::Buf::get_int_le(&mut empty_tb, 0), 0);

  let mut neg_fb = BytesBuf::new(&b"\xab\xcd\xef\xef\xcd\xab\xff\xff\xff"[..]);
  assert_eq!(Buf::try_get_int(&mut neg_fb, 0), Ok(0));
  assert_eq!(Buf::get_int(&mut neg_fb, 0), 0);
  assert_eq!(Buf::remaining(&neg_fb), 9);
  assert_eq!(Buf::try_get_int(&mut neg_fb, 3), Ok(-0x54_3211));
  assert_eq!(Buf::try_get_int_le(&mut neg_fb, 3), Ok(-0x54_3211));
  assert_eq!(Buf::try_get_int(&mut neg_fb, 3), Ok(-1));
  assert_eq!(Buf::remaining(&neg_fb), 0);

  let mut neg_tb = PackvecBuf::new(&b"\xab\xcd\xef\xef\xcd\xab\xff\xff\xff"[..]);
  assert_eq!(bytes::Buf::try_get_int(&mut neg_tb, 0), Ok(0));
  assert_eq!(bytes::Buf::get_int(&mut neg_tb, 0), 0);
  assert_eq!(bytes::Buf::remaining(&neg_tb), 9);
  assert_eq!(bytes::Buf::try_get_int(&mut neg_tb, 3), Ok(-0x54_3211));
  assert_eq!(bytes::Buf::try_get_int_le(&mut neg_tb, 3), Ok(-0x54_3211));
  assert_eq!(bytes::Buf::try_get_int_le(&mut neg_tb, 3), Ok(-1));
  assert_eq!(bytes::Buf::remaining(&neg_tb), 0);

  let panic = catch_unwind(AssertUnwindSafe(|| {
    let mut tb2 = PackvecBuf::new(&b"0123456789"[..]);
    let _ = bytes::Buf::try_get_uint(&mut tb2, 9);
  }))
  .unwrap_err();
  let msg = panic
    .downcast_ref::<String>()
    .map(String::as_str)
    .or_else(|| panic.downcast_ref::<&'static str>().copied())
    .unwrap_or("");
  assert!(
    msg.contains("size too large: the integer type can fit 8 bytes, but nbytes is 9"),
    "unexpected panic message: {msg}"
  );

  // `PackvecBuf::copy_to_bytes` works even past `Bytes::INLINE_CAPACITY` without `packvec_atomic`
  // when wrapping `&[u8]`, and preserves static zero-copy pointers on `packvec::Bytes`.
  let long_slice = [b'z'; 64];
  let mut tb_slice = PackvecBuf::new(&long_slice[..]);
  let gathered = bytes::Buf::copy_to_bytes(&mut tb_slice, 64);
  assert_eq!(&gathered[..], &long_slice[..]);
  assert_eq!(bytes::Buf::remaining(&tb_slice), 0);

  let mut tb_static = PackvecBuf::new(Bytes::from_static(INPUT));
  let zc = bytes::Buf::copy_to_bytes(&mut tb_static, 32);
  assert_eq!(zc.as_ptr(), INPUT.as_ptr());

  // `BytesBuf::try_copy_to_bytes` vs `copy_to_bytes`.
  let mut fb_bytes = BytesBuf::new(bytes::Bytes::from_static(INPUT));
  assert_eq!(
    Buf::try_copy_to_bytes(&mut fb_bytes, 65),
    Err(TryCopyToBytesError::NotEnoughBytes(TryGetError {
      requested: 65,
      available: 64,
    }))
  );
  #[cfg(packvec_atomic)]
  {
    let frame = Buf::try_copy_to_bytes(&mut fb_bytes, 40).unwrap();
    assert_eq!(frame.as_ptr(), INPUT.as_ptr());
  }
  #[cfg(not(packvec_atomic))]
  {
    assert_eq!(
      Buf::try_copy_to_bytes(&mut fb_bytes, 40),
      Err(TryCopyToBytesError::Capacity(TryPutError {
        requested: 40,
        available: Bytes::INLINE_CAPACITY,
      }))
    );
    let inline_frame = Buf::try_copy_to_bytes(&mut fb_bytes, 4).unwrap();
    assert_eq!(&inline_frame[..], &INPUT[..4]);
  }

  // `BytesBuf::try_copy_to_bytes` checks `Bytes::copy_limit()` even when `remaining() >= len`
  // (such as a multi-chunk `Chain` saturating `remaining()` to `usize::MAX`).
  struct HugeBytesBuf;
  impl bytes::Buf for HugeBytesBuf {
    fn remaining(&self) -> usize {
      usize::MAX
    }

    fn chunk(&self) -> &[u8] {
      b"ab"
    }

    fn advance(&mut self, _: usize) {
      panic!("must not advance when capacity check fails");
    }
  }

  let mut huge_fb = BytesBuf::new(HugeBytesBuf);
  let over_limit = (isize::MAX as usize) + 1;
  assert_eq!(
    Buf::try_copy_to_bytes(&mut huge_fb, over_limit),
    Err(TryCopyToBytesError::Capacity(TryPutError {
      requested: over_limit,
      available: if cfg!(packvec_atomic) {
        isize::MAX as usize
      } else {
        Bytes::INLINE_CAPACITY
      },
    }))
  );

  // Stalled `packvec::Buf` wrapped in `PackvecBuf` panics cleanly on `copy_to_bytes` past
  // `INLINE_CAPACITY` instead of looping forever.
  struct StalledPackvecBuf;
  impl Buf for StalledPackvecBuf {
    fn remaining(&self) -> usize {
      64
    }

    fn chunk(&self) -> &[u8] {
      &[]
    }

    fn advance(&mut self, _: usize) {}
  }

  assert!(
    catch_unwind(AssertUnwindSafe(|| {
      let mut stalled_tb = PackvecBuf::new(StalledPackvecBuf);
      let _ = bytes::Buf::copy_to_bytes(&mut stalled_tb, 64);
    }))
    .is_err()
  );
}

#[test]
fn compat_preserves_custom_buf_and_bufmut_overrides() {
  #[derive(Default)]
  struct TrackBytesBuf {
    data: &'static [u8],
    pos: usize,
    has_rem_calls: core::cell::Cell<usize>,
    copy_slice_calls: usize,
    try_copy_slice_calls: usize,
    get_u16_calls: usize,
    try_get_u16_calls: usize,
    get_uint_calls: usize,
    try_get_uint_calls: usize,
    copy_to_bytes_calls: usize,
  }

  impl bytes::Buf for TrackBytesBuf {
    fn remaining(&self) -> usize {
      self.data.len() - self.pos
    }

    fn chunk(&self) -> &[u8] {
      &self.data[self.pos..]
    }

    fn advance(&mut self, cnt: usize) {
      assert!(cnt <= self.remaining());
      self.pos += cnt;
    }

    fn has_remaining(&self) -> bool {
      self.has_rem_calls.set(self.has_rem_calls.get() + 1);
      self.remaining() > 0
    }

    fn copy_to_slice(&mut self, dst: &mut [u8]) {
      self.copy_slice_calls += 1;
      dst.copy_from_slice(&self.chunk()[..dst.len()]);
      self.pos += dst.len();
    }

    fn try_copy_to_slice(&mut self, dst: &mut [u8]) -> Result<(), bytes::TryGetError> {
      self.try_copy_slice_calls += 1;
      if self.remaining() < dst.len() {
        return Err(bytes::TryGetError {
          requested: dst.len(),
          available: self.remaining(),
        });
      }
      dst.copy_from_slice(&self.chunk()[..dst.len()]);
      self.pos += dst.len();
      Ok(())
    }

    fn get_u16(&mut self) -> u16 {
      self.get_u16_calls += 1;
      let val = u16::from_be_bytes([self.chunk()[0], self.chunk()[1]]);
      self.pos += 2;
      val
    }

    fn try_get_u16(&mut self) -> Result<u16, bytes::TryGetError> {
      self.try_get_u16_calls += 1;
      let mut arr = [0u8; 2];
      self.try_copy_to_slice(&mut arr)?;
      Ok(u16::from_be_bytes(arr))
    }

    fn get_uint(&mut self, nbytes: usize) -> u64 {
      self.get_uint_calls += 1;
      assert!(nbytes <= 8);
      let mut buf = [0u8; 8];
      buf[8 - nbytes..].copy_from_slice(&self.chunk()[..nbytes]);
      self.pos += nbytes;
      u64::from_be_bytes(buf)
    }

    fn try_get_uint(&mut self, nbytes: usize) -> Result<u64, bytes::TryGetError> {
      self.try_get_uint_calls += 1;
      assert!(nbytes <= 8);
      let mut buf = [0u8; 8];
      self.try_copy_to_slice(&mut buf[8 - nbytes..])?;
      Ok(u64::from_be_bytes(buf))
    }

    fn copy_to_bytes(&mut self, len: usize) -> bytes::Bytes {
      self.copy_to_bytes_calls += 1;
      let slice = &self.data[self.pos..self.pos + len];
      self.pos += len;
      bytes::Bytes::from_static(slice)
    }
  }

  let mut fb = BytesBuf::new(TrackBytesBuf {
    data: b"\x01\x02\x03\x04\x05\x06\x07\x08abcd",
    ..TrackBytesBuf::default()
  });
  assert!(Buf::has_remaining(&fb));
  assert_eq!(Buf::get_u16(&mut fb), 0x0102);
  assert_eq!(Buf::try_get_u16(&mut fb), Ok(0x0304));
  assert_eq!(Buf::get_uint(&mut fb, 1), 5);
  assert_eq!(Buf::try_get_uint(&mut fb, 1), Ok(6));
  let mut two = [0u8; 2];
  Buf::copy_to_slice(&mut fb, &mut two);
  assert_eq!(&two, b"\x07\x08");
  let frame = Buf::copy_to_bytes(&mut fb, 4);
  assert_eq!(&frame[..], b"abcd");
  let inner = fb.into_inner();
  assert_eq!(inner.has_rem_calls.get(), 1);
  assert_eq!(inner.get_u16_calls, 1);
  assert_eq!(inner.try_get_u16_calls, 1);
  assert_eq!(inner.get_uint_calls, 1);
  assert_eq!(inner.try_get_uint_calls, 1);
  assert_eq!(inner.copy_slice_calls, 1);
  // 1 from try_get_u16 + 1 from try_get_uint
  assert_eq!(inner.try_copy_slice_calls, 2);
  assert_eq!(inner.copy_to_bytes_calls, 1);

  // Custom bytes::BufMut override survival through BytesBuf<B>.
  struct TrackBytesBufMut {
    out: [u8; 16],
    len: usize,
    put_u8_calls: usize,
    put_u64_calls: usize,
    put_slice_calls: usize,
    put_bytes_calls: usize,
    put_calls: usize,
  }

  unsafe impl bytes::BufMut for TrackBytesBufMut {
    fn remaining_mut(&self) -> usize {
      self.out.len() - self.len
    }

    unsafe fn advance_mut(&mut self, cnt: usize) {
      assert!(cnt <= self.remaining_mut());
      self.len += cnt;
    }

    fn chunk_mut(&mut self) -> &mut bytes::buf::UninitSlice {
      bytes::buf::UninitSlice::new(&mut self.out[self.len..])
    }

    fn put<T: bytes::Buf>(&mut self, mut src: T)
    where
      Self: Sized,
    {
      self.put_calls += 1;
      while src.has_remaining() {
        let s = src.chunk();
        let n = s.len();
        self.out[self.len..self.len + n].copy_from_slice(s);
        self.len += n;
        src.advance(n);
      }
    }

    fn put_slice(&mut self, src: &[u8]) {
      self.put_slice_calls += 1;
      self.out[self.len..self.len + src.len()].copy_from_slice(src);
      self.len += src.len();
    }

    fn put_bytes(&mut self, val: u8, cnt: usize) {
      self.put_bytes_calls += 1;
      self.out[self.len..self.len + cnt].fill(val);
      self.len += cnt;
    }

    fn put_u8(&mut self, n: u8) {
      self.put_u8_calls += 1;
      self.out[self.len] = n;
      self.len += 1;
    }

    fn put_u64(&mut self, n: u64) {
      self.put_u64_calls += 1;
      self.out[self.len..self.len + 8].copy_from_slice(&n.to_be_bytes());
      self.len += 8;
    }
  }

  let mut fm = BytesBuf::new(TrackBytesBufMut {
    out: [0; 16],
    len: 0,
    put_u8_calls: 0,
    put_u64_calls: 0,
    put_slice_calls: 0,
    put_bytes_calls: 0,
    put_calls: 0,
  });
  BufMut::put_u8(&mut fm, b'a');
  BufMut::put_u64(&mut fm, 0x0102_0304_0506_0708);
  BufMut::put_slice(&mut fm, b"bc");
  BufMut::put_bytes(&mut fm, b'd', 2);
  BufMut::put(&mut fm, Bytes::from_static(b"ef"));
  assert_eq!(fm.get_ref().len, 15);
  assert_eq!(
    &fm.get_ref().out[..15],
    b"a\x01\x02\x03\x04\x05\x06\x07\x08bcddef"
  );
  assert_eq!(fm.get_ref().put_u8_calls, 1);
  assert_eq!(fm.get_ref().put_u64_calls, 1);
  assert_eq!(fm.get_ref().put_slice_calls, 1);
  assert_eq!(fm.get_ref().put_bytes_calls, 1);
  assert_eq!(fm.get_ref().put_calls, 0);

  // `BytesBuf::put` routes through checked `try_put` and panics on a stalled source instead of
  // spinning forever in `bytes::BufMut::put`'s default loop.
  struct StalledSource;
  impl Buf for StalledSource {
    fn remaining(&self) -> usize {
      2
    }
    fn chunk(&self) -> &[u8] {
      &[]
    }
    fn advance(&mut self, _: usize) {}
  }
  let stalled = std::panic::catch_unwind(|| {
    let mut dst = BytesBuf::new(bytes::BytesMut::with_capacity(4));
    BufMut::put(&mut dst, StalledSource);
  });
  assert!(stalled.is_err());

  // `try_put` past remaining_mut refuses cleanly before calling put/mutating dst.
  assert_eq!(
    BufMut::try_put(&mut fm, Bytes::from_static(b"12")),
    Err(TryPutError {
      requested: 2,
      available: 1,
    })
  );
  assert_eq!(fm.get_ref().len, 15);

  // Custom packvec::Buf & packvec::BufMut override survival through PackvecBuf<B>.
  struct TrackPackvecBuf {
    data: &'static [u8],
    pos: usize,
    get_u16_calls: usize,
    try_get_u16_calls: usize,
    try_get_uint_calls: usize,
    try_copy_slice_calls: usize,
    copy_to_bytes_calls: usize,
  }

  impl Buf for TrackPackvecBuf {
    fn remaining(&self) -> usize {
      self.data.len() - self.pos
    }

    fn chunk(&self) -> &[u8] {
      &self.data[self.pos..]
    }

    fn advance(&mut self, cnt: usize) {
      self.pos += cnt;
    }

    fn try_copy_to_slice(&mut self, dst: &mut [u8]) -> Result<(), TryGetError> {
      self.try_copy_slice_calls += 1;
      if self.remaining() < dst.len() {
        return Err(TryGetError {
          requested: dst.len(),
          available: self.remaining(),
        });
      }
      dst.copy_from_slice(&self.chunk()[..dst.len()]);
      self.pos += dst.len();
      Ok(())
    }

    fn get_u16(&mut self) -> u16 {
      self.get_u16_calls += 1;
      let v = u16::from_be_bytes([self.chunk()[0], self.chunk()[1]]);
      self.pos += 2;
      v
    }

    fn try_get_u16(&mut self) -> Result<u16, TryGetError> {
      self.try_get_u16_calls += 1;
      let mut arr = [0u8; 2];
      self.try_copy_to_slice(&mut arr)?;
      Ok(u16::from_be_bytes(arr))
    }

    fn try_get_uint(&mut self, nbytes: usize) -> Result<u64, TryGetIntegerError> {
      self.try_get_uint_calls += 1;
      if nbytes > 8 {
        return Err(InvalidIntegerLength(nbytes).into());
      }
      let mut arr = [0u8; 8];
      self.try_copy_to_slice(&mut arr[8 - nbytes..])?;
      Ok(u64::from_be_bytes(arr))
    }

    fn copy_to_bytes(&mut self, len: usize) -> Bytes {
      self.copy_to_bytes_calls += 1;
      let s = &self.data[self.pos..self.pos + len];
      self.pos += len;
      Bytes::from_static(s)
    }

    fn try_copy_to_bytes(&mut self, len: usize) -> Result<Bytes, TryCopyToBytesError> {
      Ok(self.copy_to_bytes(len))
    }
  }

  let mut tb = PackvecBuf::new(TrackPackvecBuf {
    data: b"\x01\x02\x03\x04\x05xyz",
    pos: 0,
    get_u16_calls: 0,
    try_get_u16_calls: 0,
    try_get_uint_calls: 0,
    try_copy_slice_calls: 0,
    copy_to_bytes_calls: 0,
  });
  assert_eq!(bytes::Buf::get_u16(&mut tb), 0x0102);
  assert_eq!(bytes::Buf::try_get_u16(&mut tb), Ok(0x0304));
  assert_eq!(bytes::Buf::try_get_uint(&mut tb, 1), Ok(5));
  let zc = bytes::Buf::copy_to_bytes(&mut tb, 3);
  assert_eq!(&zc[..], b"xyz");
  let inner_tb = tb.into_inner();
  assert_eq!(inner_tb.get_u16_calls, 1);
  assert_eq!(inner_tb.try_get_u16_calls, 1);
  assert_eq!(inner_tb.try_get_uint_calls, 1);
  assert_eq!(inner_tb.try_copy_slice_calls, 2);
  assert_eq!(inner_tb.copy_to_bytes_calls, 1);

  struct TrackPackvecBufMut {
    buf: [MaybeUninit<u8>; 16],
    len: usize,
    put_calls: usize,
    put_u16_le_calls: usize,
  }

  unsafe impl BufMut for TrackPackvecBufMut {
    fn remaining_mut(&self) -> usize {
      self.buf.len() - self.len
    }

    unsafe fn advance_mut(&mut self, cnt: usize) {
      assert!(cnt <= self.remaining_mut());
      self.len += cnt;
    }

    fn chunk_mut(&mut self) -> &mut packvec::buf::UninitSlice {
      (&mut self.buf[self.len..]).into()
    }

    fn put<T: Buf>(&mut self, src: T)
    where
      Self: Sized,
    {
      self.put_calls += 1;
      self.try_put(src).unwrap();
    }

    fn put_u16_le(&mut self, n: u16) {
      self.put_u16_le_calls += 1;
      self.put_slice(&n.to_le_bytes());
    }
  }

  let mut tm = PackvecBuf::new(TrackPackvecBufMut {
    buf: [MaybeUninit::uninit(); 16],
    len: 0,
    put_calls: 0,
    put_u16_le_calls: 0,
  });
  bytes::BufMut::put_u16_le(&mut tm, 0x3344);
  bytes::BufMut::put(&mut tm, bytes::Bytes::from_static(b"hi"));
  let res = tm.into_inner();
  assert_eq!(res.put_u16_le_calls, 1);
  assert_eq!(res.put_calls, 1);
  assert_eq!(res.len, 4);
  // SAFETY: First 4 slots initialized by `put_u16_le` + `put`.
  let init: &[u8] = unsafe { core::slice::from_raw_parts(res.buf.as_ptr().cast(), res.len) };
  assert_eq!(init, &[0x44, 0x33, b'h', b'i']);
}

#[test]
fn cross_trait_put_transfers_and_accessors() {
  // Wrapper accessors + trait derives coverage.
  let mut fb = BytesBuf::new(10u32);
  *fb.get_mut() += 5;
  assert_eq!(*fb.get_ref(), 15);
  assert_eq!(fb.into_inner(), 15);

  let mut tb = PackvecBuf::from(20u32);
  *tb.get_mut() += 1;
  assert_eq!(*tb.get_ref(), 21);
  assert_eq!(tb.into_inner(), 21);

  // The adapters derive `Debug` and `Clone` only, as the crate's other adapters do.
  assert_eq!(BytesBuf::new(7u8).clone().into_inner(), 7);
  assert_eq!(format!("{:?}", PackvecBuf::new(1u8)), "PackvecBuf(1)");

  // Cross-trait transfers: zero-capacity empty `bytes::BytesMut` + non-empty `packvec::Bytes`.
  let mut empty_dst = bytes::BytesMut::new();
  <bytes::BytesMut as BufMut>::put(&mut empty_dst, Bytes::new());
  assert!(empty_dst.is_empty());

  let mut bytes_mut_dst = BytesBuf::new(bytes::BytesMut::new());
  BufMut::put(&mut bytes_mut_dst, Bytes::from_static(b"abc"));
  BufMut::put(
    &mut bytes_mut_dst,
    BytesMut::try_inline_from_slice(b"def").unwrap(),
  );
  assert_eq!(&bytes_mut_dst.into_inner()[..], b"abcdef");

  let mut pv_dst = PackvecBuf::new(BytesMut::new());
  bytes::BufMut::put(&mut pv_dst, bytes::Bytes::from_static(b"123"));
  bytes::BufMut::put(&mut pv_dst, bytes::BytesMut::from(&b"456"[..]));
  assert_eq!(&pv_dst.into_inner()[..], b"123456");

  // UninitSlice pointer writes via chunk_mut & advance_mut under Miri (both directions).
  let mut pv_uninit = BytesMut::new();
  {
    let chunk = bytes::BufMut::chunk_mut(&mut pv_uninit);
    let len = chunk.len();
    assert!(len >= 3);
    // SAFETY: Writing 3 initialized bytes into the first 3 slots of `chunk_mut`.
    unsafe { ptr::copy_nonoverlapping(b"raw".as_ptr(), chunk.as_mut_ptr(), 3) };
  }
  // SAFETY: First 3 slots were initialized in the scope above.
  unsafe { bytes::BufMut::advance_mut(&mut pv_uninit, 3) };
  assert_eq!(&pv_uninit[..], b"raw");

  let mut bytes_uninit = bytes::BytesMut::new();
  {
    let chunk = BufMut::chunk_mut(&mut bytes_uninit);
    // SAFETY: Writing 3 initialized bytes into the first 3 slots of `chunk_mut`.
    unsafe { ptr::copy_nonoverlapping(b"vec".as_ptr(), chunk.as_mut_ptr(), 3) };
  }
  // SAFETY: First 3 slots were initialized in the scope above.
  unsafe { BufMut::advance_mut(&mut bytes_uninit, 3) };
  assert_eq!(&bytes_uninit[..], b"vec");
}

// The adapters' four `unsafe` forwards, `chunk_mut` and `advance_mut` on each side, lend the
// wrapped buffer's own chunk and expose what was written there. Miri checks each raw write against
// the wrapped buffer's storage.
#[test]
fn adapters_forward_chunk_mut_and_advance_mut() {
  // Writes `data` through packvec's `chunk_mut` and `advance_mut`.
  fn put_raw<B: BufMut>(buf: &mut B, data: &[u8]) {
    let chunk = BufMut::chunk_mut(buf);
    assert!(chunk.len() >= data.len());
    // SAFETY: `data.len()` slots of the chunk are written, and nothing else is.
    unsafe { ptr::copy_nonoverlapping(data.as_ptr(), chunk.as_mut_ptr(), data.len()) };
    // SAFETY: The first `data.len()` slots of the chunk were just written.
    unsafe { BufMut::advance_mut(buf, data.len()) };
  }

  // Writes `data` through `bytes`' `chunk_mut` and `advance_mut`.
  fn put_raw_bytes<B: bytes::BufMut>(buf: &mut B, data: &[u8]) {
    let chunk = bytes::BufMut::chunk_mut(buf);
    assert!(chunk.len() >= data.len());
    // SAFETY: `data.len()` slots of the chunk are written, and nothing else is.
    unsafe { ptr::copy_nonoverlapping(data.as_ptr(), chunk.as_mut_ptr(), data.len()) };
    // SAFETY: The first `data.len()` slots of the chunk were just written.
    unsafe { bytes::BufMut::advance_mut(buf, data.len()) };
  }

  // `BytesBuf` over three buffers of the `bytes` crate's `BufMut`.
  let mut over_bytes_mut = BytesBuf::new(bytes::BytesMut::with_capacity(8));
  put_raw(&mut over_bytes_mut, b"bm");
  put_raw(&mut over_bytes_mut, b"-2");
  assert_eq!(&over_bytes_mut.into_inner()[..], b"bm-2");

  let mut over_vec = BytesBuf::new(std::vec::Vec::<u8>::with_capacity(8));
  put_raw(&mut over_vec, b"vec");
  assert_eq!(over_vec.into_inner(), b"vec");

  let mut slots = [0u8; 4];
  let mut over_slice = BytesBuf::new(&mut slots[..]);
  put_raw(&mut over_slice, b"sl");
  assert_eq!(over_slice.into_inner().len(), 2);
  assert_eq!(&slots[..2], b"sl");

  // `PackvecBuf` over three buffers of this crate's `BufMut`.
  let mut over_vec_mut = PackvecBuf::new(BytesMut::new());
  put_raw_bytes(&mut over_vec_mut, b"pv");
  put_raw_bytes(&mut over_vec_mut, b"-2");
  assert_eq!(&over_vec_mut.into_inner()[..], b"pv-2");

  let mut over_one_word = PackvecBuf::new(BytesMutN::<WORD>::new());
  put_raw_bytes(&mut over_one_word, b"1w");
  assert_eq!(&over_one_word.into_inner()[..], b"1w");

  let mut uninit = [MaybeUninit::<u8>::uninit(); 4];
  let mut over_uninit = PackvecBuf::new(&mut uninit[..]);
  put_raw_bytes(&mut over_uninit, b"mu");
  assert_eq!(over_uninit.into_inner().len(), 2);
  // SAFETY: The first two slots were written above.
  assert_eq!(
    unsafe { [uninit[0].assume_init(), uninit[1].assume_init()] },
    *b"mu"
  );

  // `try_put` through `BytesBuf` copies a source of several chunks through the forwards.
  let mut dst = BytesBuf::new(bytes::BytesMut::new());
  let src = Buf::chain(&b"one-"[..], &b"two"[..]);
  assert_eq!(BufMut::try_put(&mut dst, src), Ok(()));
  assert_eq!(&dst.into_inner()[..], b"one-two");

  // `limit` over each adapter writes through its chunk, as `put_slice` does by default.
  let mut limited = BufMut::limit(BytesBuf::new(bytes::BytesMut::new()), 4);
  BufMut::put_slice(&mut limited, b"abc");
  assert_eq!(BufMut::remaining_mut(&limited), 1);
  assert_eq!(&limited.into_inner().into_inner()[..], b"abc");

  let mut limited_pv = bytes::BufMut::limit(PackvecBuf::new(BytesMut::new()), 4);
  bytes::BufMut::put_slice(&mut limited_pv, b"xyz");
  assert_eq!(bytes::BufMut::remaining_mut(&limited_pv), 1);
  assert_eq!(&limited_pv.into_inner().into_inner()[..], b"xyz");
}

#[cfg(feature = "std")]
#[test]
fn std_chunks_vectored_reader_and_writer() {
  // Direct chunks_vectored parity.
  let pv = Bytes::from_static(b"vectored-packvec");
  let mut pv_ios = [IoSlice::new(&[]); 4];
  let n = bytes::Buf::chunks_vectored(&pv, &mut pv_ios);
  assert_eq!(n, 1);
  assert_eq!(&*pv_ios[0], b"vectored-packvec");

  let bb = bytes::Bytes::from_static(b"vectored-bytes");
  let mut bb_ios = [IoSlice::new(&[]); 4];
  let n = Buf::chunks_vectored(&bb, &mut bb_ios);
  assert_eq!(n, 1);
  assert_eq!(&*bb_ios[0], b"vectored-bytes");

  // Adapter chunks_vectored over disjoint Chain.
  let chain = bytes::Buf::chain(&b"left-"[..], &b"right"[..]);
  let fb = BytesBuf::new(chain);
  let mut ios = [IoSlice::new(&[]); 4];
  let cnt = Buf::chunks_vectored(&fb, &mut ios);
  assert_eq!(cnt, 2);
  let mut combined = std::vec::Vec::new();
  for s in &ios[..cnt] {
    combined.extend_from_slice(s);
  }
  assert_eq!(&combined, b"left-right");

  let pv_chain = Buf::chain(&b"top-"[..], &b"bottom"[..]);
  let tb = PackvecBuf::new(pv_chain);
  let mut tb_ios = [IoSlice::new(&[]); 4];
  let tb_cnt = bytes::Buf::chunks_vectored(&tb, &mut tb_ios);
  assert_eq!(tb_cnt, 2);

  // Reader and Writer interop.
  let mut reader = Buf::reader(bytes::Bytes::from_static(b"stream"));
  let mut read_back = std::vec::Vec::new();
  reader.read_to_end(&mut read_back).unwrap();
  assert_eq!(&read_back, b"stream");

  let mut writer = BufMut::writer(bytes::BytesMut::new());
  writer.write_all(b"written").unwrap();
  assert_eq!(&writer.into_inner()[..], b"written");

  let mut b_writer = bytes::BufMut::writer(BytesMut::new());
  b_writer.write_all(b"bytes-writer").unwrap();
  assert_eq!(&b_writer.into_inner()[..], b"bytes-writer");

  // Verify custom `chunks_vectored` overrides survive through both `BytesBuf` and `PackvecBuf`.
  struct VectoredBytes {
    calls: core::cell::Cell<usize>,
  }
  impl bytes::Buf for VectoredBytes {
    fn remaining(&self) -> usize {
      4
    }
    fn chunk(&self) -> &[u8] {
      b"abcd"
    }
    fn advance(&mut self, _: usize) {}
    fn chunks_vectored<'a>(&'a self, dst: &mut [IoSlice<'a>]) -> usize {
      self.calls.set(self.calls.get() + 1);
      dst[0] = IoSlice::new(b"ab");
      dst[1] = IoSlice::new(b"cd");
      2
    }
  }
  let v_fb = BytesBuf::new(VectoredBytes {
    calls: core::cell::Cell::new(0),
  });
  let mut custom_ios = [IoSlice::new(&[]); 2];
  assert_eq!(Buf::chunks_vectored(&v_fb, &mut custom_ios), 2);
  assert_eq!(v_fb.get_ref().calls.get(), 1);

  struct VectoredPackvec {
    calls: core::cell::Cell<usize>,
  }
  impl Buf for VectoredPackvec {
    fn remaining(&self) -> usize {
      4
    }
    fn chunk(&self) -> &[u8] {
      b"wxyz"
    }
    fn advance(&mut self, _: usize) {}
    fn chunks_vectored<'a>(&'a self, dst: &mut [IoSlice<'a>]) -> usize {
      self.calls.set(self.calls.get() + 1);
      dst[0] = IoSlice::new(b"wx");
      dst[1] = IoSlice::new(b"yz");
      2
    }
  }
  let v_tb = PackvecBuf::new(VectoredPackvec {
    calls: core::cell::Cell::new(0),
  });
  assert_eq!(bytes::Buf::chunks_vectored(&v_tb, &mut custom_ios), 2);
  assert_eq!(v_tb.get_ref().calls.get(), 1);
}

// Each crossing from this crate into `bytes` takes out a `bytes::Bytes` that this crate adopted
// instead of wrapping it in a second owner. A value passed back and forth then keeps a bounded
// depth, and its final drop no longer recurses once per crossing.

/// Round trips in each direction. Miri interprets every turn, so it runs fewer: the depth checks
/// count allocations, and one turn is enough to see a level that a turn adds.
#[cfg(packvec_atomic)]
const ROUND_TRIPS: usize = if cfg!(miri) { 64 } else { 10_000 };

/// Longer than every inline capacity, so each crossing adopts storage, and distinct at every
/// position, so a wrong window shows.
#[cfg(packvec_atomic)]
fn payload() -> std::vec::Vec<u8> {
  (0..=255).collect()
}

/// Drops `value` on a thread with a 64 KiB stack. A chain that is freed by one recursion per
/// crossing overflows it long before `ROUND_TRIPS` levels. Miri does not model the stack size, so
/// there the allocation counts carry the check.
#[cfg(packvec_atomic)]
fn drop_on_a_small_stack<T: Send + 'static>(value: T) {
  std::thread::Builder::new()
    .stack_size(64 * 1024)
    .spawn(move || drop(value))
    .expect("spawn a thread with a small stack")
    .join()
    .expect("the final drop returns");
}

#[cfg(packvec_atomic)]
#[test]
fn round_trips_from_bytes_keep_one_level() {
  let original = bytes::Bytes::from(payload());
  let base = original.as_ptr();
  // The first turn makes `bytes` promote its vector to the shared form, an allocation that stays.
  let mut value = bytes::Bytes::from(Bytes::from(original));
  let turns = allocation_counter::measure(|| {
    for _ in 1..ROUND_TRIPS {
      value = bytes::Bytes::from(Bytes::from(core::mem::take(&mut value)));
    }
  });
  // A turn adopts the value in one owner and frees that owner when it takes the value out again.
  // A turn that nested would leave two allocations live: that owner, and the box in which `bytes`
  // wraps the packvec handle.
  assert_eq!(turns.count_current, 0, "{turns:?}");
  assert!(turns.count_max <= 1, "{turns:?}");
  assert_eq!(value.as_ptr(), base);
  assert_eq!(value, payload());
  // The value is `bytes`' own handle on the original buffer, held once, so it is unique, which a
  // `bytes::Bytes` wrapped around a packvec handle never is.
  assert!(value.is_unique());
  drop_on_a_small_stack(value);
}

#[cfg(packvec_atomic)]
#[test]
fn round_trips_from_packvec_keep_two_levels() {
  let original = Bytes::from(payload());
  let base = original.as_ptr();
  // The first turn puts the packvec handle in one `bytes` box and that `bytes::Bytes` in one packvec
  // owner: the two levels that stay.
  let mut value = Bytes::from(bytes::Bytes::from(original));
  let turns = allocation_counter::measure(|| {
    for _ in 1..ROUND_TRIPS {
      value = Bytes::from(bytes::Bytes::from(core::mem::take(&mut value)));
    }
  });
  // A later turn takes the `bytes::Bytes` out of its owner, frees that owner, and adopts the
  // `bytes::Bytes` in a new one. A turn that nested would leave two more allocations live.
  assert_eq!(turns.count_current, 0, "{turns:?}");
  assert!(turns.count_max <= 1, "{turns:?}");
  assert_eq!(value.as_ptr(), base);
  assert_eq!(value.as_slice(), &payload()[..]);
  drop_on_a_small_stack(value);
}

#[cfg(packvec_atomic)]
#[test]
fn a_strip_keeps_the_window_and_its_offset() {
  let original = bytes::Bytes::from(payload());
  let base = original.as_ptr();
  let mut handle = Bytes::from(original);
  handle.advance(10);
  handle.truncate(200);
  let middle = handle.slice(5..150);
  let frame = handle.split_to(40);
  let windows = [
    (bytes::Bytes::from(middle), 15..160),
    (bytes::Bytes::from(frame), 10..50),
    (bytes::Bytes::from(handle), 50..210),
  ];
  for (stripped, range) in &windows {
    assert_eq!(stripped.as_ptr(), base.wrapping_add(range.start));
    assert_eq!(stripped[..], payload()[range.clone()]);
  }
  // Each is `bytes`' own handle on the original buffer, so the last one left is unique.
  let [(first, _), (second, _), (last, _)] = windows;
  drop((first, second));
  assert!(last.is_unique());
}

#[cfg(packvec_atomic)]
#[test]
fn a_slice_that_came_out_crosses_again_on_the_same_buffer() {
  let original = bytes::Bytes::from(payload());
  let base = original.as_ptr();
  let handle = Bytes::from(original);
  // A packvec slice of a `bytes` buffer comes out as a slice of that buffer.
  let out = bytes::Bytes::from(handle.slice(32..96));
  assert_eq!(out.as_ptr(), base.wrapping_add(32));
  assert_eq!(out[..], payload()[32..96]);
  // A `bytes` slice of that crosses in, is sliced again, and comes out on the same buffer.
  let again = bytes::Bytes::from(Bytes::from(out.slice(8..40)).slice(4..20));
  assert_eq!(again.as_ptr(), base.wrapping_add(44));
  assert_eq!(again[..], payload()[44..60]);
  drop((handle, out));
  assert!(again.is_unique());
}

#[cfg(packvec_atomic)]
#[test]
fn a_bytes_mut_source_comes_back_as_bytes_own_handle() {
  let mut source = bytes::BytesMut::with_capacity(512);
  source.extend_from_slice(&payload());
  let base = source.as_ptr();
  let handle = Bytes::from(source);
  let out = bytes::Bytes::from(handle.slice(1..));
  assert_eq!(out.as_ptr(), base.wrapping_add(1));
  assert_eq!(out[..], payload()[1..]);
  drop(handle);
  // Unique once the packvec handle is gone, `bytes`' own handle thaws where it is.
  let thawed = out.try_into_mut().expect("bytes' own handle thaws");
  assert_eq!(thawed.as_ptr(), base.wrapping_add(1));

  // A frame that packvec's `Buf` takes from a `bytes::BytesMut` comes back the same way.
  let mut source = bytes::BytesMut::from(&payload()[..]);
  let base = source.as_ptr();
  let frame = <bytes::BytesMut as Buf>::try_copy_to_bytes(&mut source, 100).unwrap();
  let out = bytes::Bytes::from(frame);
  assert_eq!(out.as_ptr(), base);
  assert_eq!(out[..], payload()[..100]);
  drop(source);
  assert!(out.is_unique());
}

#[cfg(packvec_atomic)]
#[test]
fn frames_taken_through_either_buf_come_back_as_bytes_own_handles() {
  // `bytes::Buf::copy_to_bytes` on a packvec handle that adopted a `bytes` buffer.
  let original = bytes::Bytes::from(payload());
  let base = original.as_ptr();
  let mut handle = Bytes::from(original);
  let frame = bytes::Buf::copy_to_bytes(&mut handle, 64);
  assert_eq!(frame.as_ptr(), base);
  let mut wrapped = PackvecBuf::new(handle);
  let second = bytes::Buf::copy_to_bytes(&mut wrapped, 64);
  assert_eq!(second.as_ptr(), base.wrapping_add(64));
  assert_eq!(second[..], payload()[64..128]);
  let rest = bytes::Bytes::from(wrapped.into_inner());
  assert_eq!(rest.as_ptr(), base.wrapping_add(128));
  drop((rest, second));
  assert!(frame.is_unique());

  // `packvec::Buf::try_copy_to_bytes` on a `bytes::Bytes`, and back.
  let mut source = bytes::Bytes::from(payload());
  let base = source.as_ptr();
  let frame = <bytes::Bytes as Buf>::try_copy_to_bytes(&mut source, 100).unwrap();
  let out = bytes::Bytes::from(frame);
  assert_eq!(out.as_ptr(), base);
  drop(source);
  assert!(out.is_unique());
}

#[cfg(packvec_atomic)]
#[test]
fn utf8_handles_come_back_as_bytes_own_handles() {
  let text = "packvec, bytes, é and 🦀 ".repeat(8);
  let original = bytes::Bytes::from(text.clone().into_bytes());
  let base = original.as_ptr();
  let handle = Utf8Bytes::try_from(original).unwrap();
  let start = text.find('é').unwrap();
  let out = bytes::Bytes::from(handle.slice(start..));
  assert_eq!(out.as_ptr(), base.wrapping_add(start));
  assert_eq!(out[..], text.as_bytes()[start..]);
  drop(handle);
  assert!(out.is_unique());

  // A `bytes::BytesMut` that `TryFrom` freezes and adopts comes back the same way.
  let source = bytes::BytesMut::from(text.as_bytes());
  let base = source.as_ptr();
  let handle = Utf8Bytes::try_from(source).unwrap();
  let mut value = bytes::Bytes::from(handle.clone());
  assert_eq!(value.as_ptr(), base);
  drop(handle);
  assert!(value.is_unique());

  // Round trips through the UTF-8 handles keep one level, as through the byte handles.
  let turns = allocation_counter::measure(|| {
    for _ in 0..ROUND_TRIPS {
      let utf8 = Utf8Bytes::try_from(core::mem::take(&mut value)).unwrap();
      value = bytes::Bytes::from(utf8);
    }
  });
  assert_eq!(turns.count_current, 0, "{turns:?}");
  assert_eq!(value.as_ptr(), base);
  assert!(value.is_unique());
  drop_on_a_small_stack(value);
}
