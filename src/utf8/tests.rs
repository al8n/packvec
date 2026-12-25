use super::{
  ToUtf8Bytes, Utf8Buf, Utf8BufMut, Utf8Bytes, Utf8BytesMut, Utf8BytesMutN, Utf8BytesN, Utf8Vec,
};
use crate::{
  Bytes, BytesMut, BytesMutN, BytesN, FromBytesError, InvalidCharBoundary, OutOfBounds,
  RangeOutOfBounds, TryPutError, TryReserveError, Utf8EditError, Utf8FormatError, Utf8IndexError,
};
use core::{
  borrow::Borrow,
  fmt::{self, Write as _},
  hash::{Hash, Hasher},
  mem::forget,
};

#[test]
fn size_alignment_and_option_niche_match_byte_handles() {
  assert_eq!(size_of::<Utf8Bytes>(), size_of::<Bytes>());
  assert_eq!(size_of::<Option<Utf8Bytes>>(), size_of::<Bytes>());
  assert_eq!(align_of::<Utf8Bytes>(), align_of::<Bytes>());
  assert_eq!(size_of::<Utf8BytesMut>(), size_of::<BytesMut>());
  assert_eq!(size_of::<Option<Utf8BytesMut>>(), size_of::<BytesMut>());
  assert_eq!(align_of::<Utf8BytesMut>(), align_of::<BytesMut>());
  assert_eq!(size_of::<Utf8BytesN<0>>(), size_of::<crate::BytesN<0>>());
  assert_eq!(size_of::<Utf8BytesMutN<8>>(), size_of::<BytesMutN<8>>());
  assert_eq!(
    size_of::<Option<Utf8BytesMutN<8>>>(),
    size_of::<BytesMutN<8>>()
  );
}

#[test]
fn drain_partial_double_ended_and_mem_forget_preserve_utf8() {
  let mut buf = Utf8BytesMutN::<16>::try_copy_from_str("aéz🦀b").unwrap();
  {
    let mut d = buf.drain(1..8);
    assert_eq!(d.as_str(), "éz🦀");
    assert_eq!(d.size_hint(), (7_usize.div_ceil(4), Some(7)));
    assert_eq!(d.next(), Some('é'));
    assert_eq!(d.next_back(), Some('🦀'));
    assert_eq!(d.as_str(), "z");
  }
  assert_eq!(buf.as_str(), "ab");

  // Partly consumed drain dropped early removes entire selected range.
  let mut buf = Utf8BytesMutN::<16>::try_copy_from_str("aé🦀z").unwrap();
  {
    let mut d = buf.drain(1..7);
    assert_eq!(d.next(), Some('é'));
  }
  assert_eq!(buf.as_str(), "az");

  // Full consumption returns None and fuses cleanly.
  let mut buf = Utf8BytesMutN::<16>::try_copy_from_str("xéz").unwrap();
  {
    let mut d = buf.drain(1..3);
    assert_eq!(d.next(), Some('é'));
    assert_eq!(d.next(), None);
    assert_eq!(d.next(), None);
    assert_eq!(d.next_back(), None);
  }
  assert_eq!(buf.as_str(), "xz");

  // Forgetting a drain mid-iteration leaves the original buffer whole and valid UTF-8.
  let mut buf = Utf8BytesMutN::<16>::try_copy_from_str("aéz🦀b").unwrap();
  let mut d = buf.drain(1..8);
  assert_eq!(d.next(), Some('é'));
  assert_eq!(d.next_back(), Some('🦀'));
  forget(d);
  assert_eq!(buf.as_str(), "aéz🦀b");
  assert!(core::str::from_utf8(buf.as_bytes()).is_ok());

  // Invalid boundary on drain leaves buffer intact.
  assert!(matches!(
    buf.try_drain(2..8),
    Err(Utf8IndexError::InvalidCharBoundary(e)) if e == InvalidCharBoundary::new(2)
  ));
  assert!(matches!(
    buf.try_drain(1..6),
    Err(Utf8IndexError::InvalidCharBoundary(e)) if e == InvalidCharBoundary::new(6)
  ));
  assert_eq!(buf.as_str(), "aéz🦀b");
}

#[test]
fn all_or_nothing_bounded_edits_and_split_off_len_bound() {
  const WORD: usize = size_of::<usize>();
  type Tiny = Utf8BytesMutN<WORD>;
  assert_eq!(Tiny::INLINE_CAPACITY, WORD - 1);

  let mut buf = Tiny::try_copy_from_str("aé").unwrap();
  assert_eq!(buf.len(), 3);

  assert!(matches!(
    buf.try_push_str("12345"),
    Err(TryReserveError::Bounded(TryPutError {
      requested: 5,
      available,
    })) if available == Tiny::INLINE_CAPACITY - 3
  ));
  assert_eq!(buf.as_str(), "aé");

  if Tiny::INLINE_CAPACITY >= 7 {
    // On 64-bit (7-byte inline), pushing a 4-byte emoji succeeds once then fails cleanly.
    assert!(buf.try_push('🦀').is_ok());
    assert_eq!(buf.as_str(), "aé🦀");
  }
  assert!(buf.try_push('🦀').is_err());

  // Growing replacement past inline fails without partial writes.
  assert!(matches!(
    buf.try_replace_range(1..3, "1234567"),
    Err(Utf8EditError::Capacity(TryReserveError::Bounded(_)))
  ));

  // Boundary error leaves buffer unchanged.
  assert!(matches!(
    buf.try_insert_str(2, "x"),
    Err(Utf8EditError::Index(Utf8IndexError::InvalidCharBoundary(_)))
  ));
  assert!(matches!(
    buf.try_insert(2, 'x'),
    Err(Utf8EditError::Index(Utf8IndexError::InvalidCharBoundary(_)))
  ));

  let mut multi_buf = Utf8BytesMutN::<16>::try_copy_from_str("aé🦀").unwrap();
  assert!(matches!(
    multi_buf.try_replace_range(1..5, ""),
    Err(Utf8EditError::Index(Utf8IndexError::InvalidCharBoundary(_)))
  ));
  assert!(matches!(
    multi_buf.try_extend_from_within(2..3),
    Err(Utf8EditError::Index(Utf8IndexError::InvalidCharBoundary(_)))
  ));
  assert_eq!(multi_buf.as_str(), "aé🦀");

  // `split_off` rejects indices past `len()` even when `capacity() > len()`.
  let mut partial = Tiny::with_capacity(Tiny::INLINE_CAPACITY);
  partial.push_str("ab");
  assert_eq!(partial.capacity(), Tiny::INLINE_CAPACITY);
  assert_eq!(
    partial.try_split_off(3).err(),
    Some(Utf8IndexError::IndexOutOfBounds(OutOfBounds::new(3, 2)))
  );
  assert_eq!(partial.as_str(), "ab");

  // Reclaim skipped prefix space within bounded buffer.
  let head = partial.split_to(1);
  assert_eq!(head.as_str(), "a");
  assert_eq!(partial.as_str(), "b");
  assert!(partial.try_reclaim(Tiny::INLINE_CAPACITY - 1));
  partial.push('c');
  assert_eq!(partial.as_str(), "bc");

  // `try_extend` rolls back partial chars when capacity runs out mid-iterator.
  let mut tiny = Tiny::try_copy_from_str("hi").unwrap();
  assert!(tiny.try_extend(['a', 'é', '🦀']).is_err());
  assert_eq!(tiny.as_str(), "hi");

  // `remove`, `pop`, and `retain` keep multi-byte characters valid.
  let mut multi = Utf8BytesMutN::<16>::try_copy_from_str("aéb").unwrap();
  assert_eq!(multi.try_remove(1), Ok('é'));
  assert_eq!(multi.as_str(), "ab");
  assert_eq!(multi.try_remove(2), Err(OutOfBounds::new(2, 2).into()));
  assert_eq!(multi.pop(), Some('b'));
  assert_eq!(multi.as_str(), "a");

  let mut retain_buf = Utf8BytesMutN::<16>::try_copy_from_str("aé🦀").unwrap();
  retain_buf.retain(|ch| ch != 'é');
  assert_eq!(retain_buf.as_str(), "a🦀");
}

#[test]
fn try_write_fmt_on_bytes_mut_and_utf8_bytes_mut_is_all_or_nothing() {
  const WORD: usize = size_of::<usize>();

  struct MultiChunkFail;
  impl fmt::Display for MultiChunkFail {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
      f.write_str("x")?;
      Err(fmt::Error)
    }
  }

  struct SwallowError;
  impl fmt::Display for SwallowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
      let _ = f.write_str("1234567890");
      Ok(())
    }
  }

  let mut raw = BytesMutN::<WORD>::new();
  raw.extend_from_slice(b"ok");
  assert_eq!(
    raw.try_write_fmt(format_args!("{}", MultiChunkFail)),
    Err(Utf8FormatError::Formatter(fmt::Error))
  );
  assert_eq!(raw.as_slice(), b"ok");

  assert!(matches!(
    raw.try_write_fmt(format_args!("{}", SwallowError)),
    Err(Utf8FormatError::Capacity(TryReserveError::Bounded(_)))
  ));
  assert_eq!(raw.as_slice(), b"ok");

  assert!(raw.try_write_fmt(format_args!("{}", 'c')).is_ok());
  assert_eq!(raw.as_slice(), b"okc");

  let mut utf8 = Utf8BytesMutN::<WORD>::try_copy_from_str("a").unwrap();
  assert_eq!(
    utf8.try_write_fmt(format_args!("b{}", MultiChunkFail)),
    Err(Utf8FormatError::Formatter(fmt::Error))
  );
  assert_eq!(utf8.as_str(), "a");

  assert!(matches!(
    utf8.try_write_fmt(format_args!("b{}", SwallowError)),
    Err(Utf8FormatError::Capacity(TryReserveError::Bounded(_)))
  ));
  assert_eq!(utf8.as_str(), "a");

  // `fmt::Write::write_str` returns `fmt::Error` without panicking on capacity limits.
  assert!(utf8.write_str("123456789").is_err());
  assert_eq!(utf8.as_str(), "a");
  assert!(utf8.write_str("é").is_ok());
  assert_eq!(utf8.as_str(), "aé");
}

#[test]
fn immutable_constructors_conversions_and_borrow_hash_coherence() {
  let static_val = const { Utf8Bytes::from_static("hello, 🦀") };
  assert_eq!(static_val.as_str(), "hello, 🦀");
  assert!(Utf8BytesN::<8>::try_from_static("hi").is_none());
  assert!(Utf8Bytes::try_from_static("hi").is_some());
  assert!(Utf8Vec::<typenum::U0>::empty().is_empty());

  // Unchecked constructor contract when caller validates UTF-8.
  let raw = Bytes::from_static(b"caf\xc3\xa9");
  // SAFETY: `raw` contains valid UTF-8 bytes for `"café"`.
  let unchecked = unsafe { Utf8Bytes::from_utf8_unchecked(raw) };
  assert_eq!(unchecked.as_str(), "café");

  // `from_utf8` preserves original Bytes untouched on failure.
  let bad_raw = BytesMutN::<8>::try_inline_from_slice(&[b'a', 0xff, b'b']).unwrap();
  let err = Utf8BytesMutN::<8>::from_utf8(bad_raw).unwrap_err();
  assert_eq!(err.as_bytes(), &[b'a', 0xff, b'b']);
  assert_eq!(err.utf8_error().valid_up_to(), 1);
  assert_eq!(err.into_bytes().as_slice(), &[b'a', 0xff, b'b']);

  // Slice ref preserves view / static pointer and handles empty subsets.
  let view = Utf8Bytes::from_static("  café  ");
  let trimmed = view.slice_ref(view.as_str().trim());
  assert_eq!(trimmed.as_str(), "café");
  assert_eq!(trimmed.as_bytes().as_ptr(), view.as_bytes()[2..7].as_ptr());
  assert!(view.try_slice_ref("café").is_none());
  assert_eq!(view.try_slice_ref(""), Some(Utf8Bytes::new()));

  // `Borrow<str>` Hash equivalence with `str`.
  #[derive(Default)]
  struct Fnv(u64);
  impl Hasher for Fnv {
    fn finish(&self) -> u64 {
      self.0
    }
    fn write(&mut self, bytes: &[u8]) {
      for &b in bytes {
        self.0 = self.0.wrapping_mul(1099511628211) ^ u64::from(b);
      }
    }
  }
  let mut h1 = Fnv::default();
  let mut h2 = Fnv::default();
  let val = Utf8Bytes::from_static("borrow-key-é");
  val.hash(&mut h1);
  <Utf8Bytes as Borrow<str>>::borrow(&val).hash(&mut h2);
  assert_eq!(h1.finish(), h2.finish());

  // `ToUtf8Bytes` works inline in core-only builds.
  let small = 42_u32.try_to_utf8bytes_n::<8>().unwrap();
  assert_eq!(small.as_str(), "42");
  let formatted = 42_u32.to_utf8bytes();
  assert_eq!(formatted.as_str(), "42");

  // Trait dispatch via `Utf8Buf` / `Utf8BufMut`.
  fn read_len<B: Utf8Buf>(buf: &B) -> usize {
    buf.len()
  }
  fn helper<B: Utf8BufMut>(buf: &mut B) -> Result<(), B::CapacityError> {
    buf.push_str("a");
    buf.try_push('é')?;
    assert_eq!(buf.as_mut_str().len(), 3);
    Ok(())
  }
  assert_eq!(read_len(&val), "borrow-key-é".len());
  let mut small_mut = Utf8BytesMutN::<8>::new();
  assert!(helper(&mut small_mut).is_ok());
  assert_eq!(read_len(&small_mut), 3);
  assert_eq!(small_mut.as_str(), "aé");
}

#[test]
fn error_values_expose_details_cleanly() {
  let e1 = InvalidCharBoundary::new(3);
  assert_eq!(e1.index(), 3);
  let idx_err: Utf8IndexError = e1.into();
  assert!(matches!(idx_err, Utf8IndexError::InvalidCharBoundary(x) if x.index() == 3));
  let idx_oob: Utf8IndexError = OutOfBounds::new(9, 4).into();
  assert!(matches!(idx_oob, Utf8IndexError::IndexOutOfBounds(x) if x.requested == 9));
  let range_oob: Utf8IndexError = RangeOutOfBounds::new(2, 5, 3).into();
  assert!(matches!(range_oob, Utf8IndexError::RangeOutOfBounds(x) if x.end == 5));
  let edit_idx: Utf8EditError = e1.into();
  assert!(matches!(edit_idx, Utf8EditError::Index(_)));
  let edit_cap: Utf8EditError = TryReserveError::AllocError.into();
  assert!(matches!(
    edit_cap,
    Utf8EditError::Capacity(TryReserveError::AllocError)
  ));
}

const MULTIBYTE_UNIT_13: &[u8; 13] = b"a\xc3\xa9\xe4\xb8\xad\xf0\x9f\xa6\x80\xc3\x9f-";

const fn build_ascii_64k() -> [u8; 65536] {
  let mut buf = [0u8; 65536];
  let mut i = 0;
  while i < buf.len() {
    buf[i] = b'!' + ((i % 94) as u8);
    i += 1;
  }
  buf
}

const fn build_multibyte_64k() -> [u8; 65536] {
  let mut buf = [b'x'; 65536];
  let mut pos = 0;
  while pos + MULTIBYTE_UNIT_13.len() <= buf.len() {
    let mut j = 0;
    while j < MULTIBYTE_UNIT_13.len() {
      buf[pos + j] = MULTIBYTE_UNIT_13[j];
      j += 1;
    }
    pos += MULTIBYTE_UNIT_13.len();
  }
  buf
}

static VALID_ASCII_64K: [u8; 65536] = build_ascii_64k();
static VALID_MULTIBYTE_64K: [u8; 65536] = build_multibyte_64k();

struct StackDisplay {
  buf: [u8; 160],
  len: usize,
}

impl StackDisplay {
  const fn new() -> Self {
    Self {
      buf: [0; 160],
      len: 0,
    }
  }

  fn as_bytes(&self) -> &[u8] {
    &self.buf[..self.len]
  }
}

impl fmt::Write for StackDisplay {
  fn write_str(&mut self, s: &str) -> fmt::Result {
    let bytes = s.as_bytes();
    let end = self.len.checked_add(bytes.len()).ok_or(fmt::Error)?;
    if end > self.buf.len() {
      return Err(fmt::Error);
    }
    self.buf[self.len..end].copy_from_slice(bytes);
    self.len = end;
    Ok(())
  }
}

fn assert_utf8_error_parity(got: core::str::Utf8Error, expected: core::str::Utf8Error) {
  assert_eq!(got.valid_up_to(), expected.valid_up_to());
  assert_eq!(got.error_len(), expected.error_len());
  assert_eq!(got, expected);
  let mut got_disp = StackDisplay::new();
  let mut exp_disp = StackDisplay::new();
  write!(got_disp, "{got}").unwrap();
  write!(exp_disp, "{expected}").unwrap();
  assert_eq!(got_disp.as_bytes(), exp_disp.as_bytes());
}

fn assert_core_utf8_parity(bytes: &[u8]) {
  let expected = core::str::from_utf8(bytes);
  match (super::validate_utf8(bytes), expected) {
    (Ok(got), Ok(exp)) => assert_eq!(got, exp),
    (Err(got), Err(exp)) => assert_utf8_error_parity(got, exp),
    (got, exp) => panic!("validate_utf8 mismatch: got {got:?}, expected {exp:?}"),
  }

  if let Some(raw) = Bytes::try_inline_from_slice(bytes) {
    match (Utf8Bytes::from_utf8(raw), expected) {
      (Ok(got), Ok(exp)) => assert_eq!(got.as_str(), exp),
      (Err(got), Err(exp)) => {
        assert_eq!(got.as_bytes(), bytes);
        assert_utf8_error_parity(got.utf8_error(), exp);
      }
      _ => panic!("Utf8Bytes::from_utf8 parity mismatch"),
    }
  }
  if let Some(raw) = BytesMut::try_inline_from_slice(bytes) {
    match (Utf8BytesMut::from_utf8(raw), expected) {
      (Ok(got), Ok(exp)) => assert_eq!(got.as_str(), exp),
      (Err(got), Err(exp)) => {
        assert_eq!(got.as_bytes(), bytes);
        assert_utf8_error_parity(got.utf8_error(), exp);
      }
      _ => panic!("Utf8BytesMut::from_utf8 parity mismatch"),
    }
  }

  if let Some(raw) = BytesN::<256>::try_inline_from_slice(bytes) {
    match (Utf8BytesN::<256>::from_utf8(raw), expected) {
      (Ok(got), Ok(exp)) => assert_eq!(got.as_str(), exp),
      (Err(got), Err(exp)) => {
        assert_eq!(got.as_bytes(), bytes);
        assert_utf8_error_parity(got.utf8_error(), exp);
      }
      _ => panic!("Utf8BytesN::<256>::from_utf8 parity mismatch"),
    }
    match (Utf8BytesN::<256>::try_from(bytes), expected) {
      (Ok(got), Ok(exp)) => assert_eq!(got.as_str(), exp),
      (Err(FromBytesError::InvalidUtf8(got)), Err(exp)) => assert_utf8_error_parity(got, exp),
      (got, exp) => panic!("Utf8BytesN::<256>::try_from mismatch: got {got:?}, expected {exp:?}"),
    }
  }
  if let Some(raw) = BytesMutN::<256>::try_inline_from_slice(bytes) {
    match (Utf8BytesMutN::<256>::from_utf8(raw), expected) {
      (Ok(got), Ok(exp)) => assert_eq!(got.as_str(), exp),
      (Err(got), Err(exp)) => {
        assert_eq!(got.as_bytes(), bytes);
        assert_utf8_error_parity(got.utf8_error(), exp);
      }
      _ => panic!("Utf8BytesMutN::<256>::from_utf8 parity mismatch"),
    }
    match (Utf8BytesMutN::<256>::try_from(bytes), expected) {
      (Ok(got), Ok(exp)) => assert_eq!(got.as_str(), exp),
      (Err(FromBytesError::InvalidUtf8(got)), Err(exp)) => assert_utf8_error_parity(got, exp),
      (got, exp) => {
        panic!("Utf8BytesMutN::<256>::try_from mismatch: got {got:?}, expected {exp:?}")
      }
    }
  }

  if let Err(exp) = expected {
    if bytes.len() <= Utf8Bytes::copy_limit() {
      match Utf8Bytes::try_from(bytes) {
        Err(FromBytesError::InvalidUtf8(got)) => assert_utf8_error_parity(got, exp),
        other => panic!("expected InvalidUtf8 from Utf8Bytes::try_from, got {other:?}"),
      }
    } else {
      assert!(matches!(
        Utf8Bytes::try_from(bytes),
        Err(FromBytesError::Capacity(_))
      ));
    }
    if BytesMut::GROWS || bytes.len() <= Utf8BytesMut::INLINE_CAPACITY {
      match Utf8BytesMut::try_from(bytes) {
        Err(FromBytesError::InvalidUtf8(got)) => assert_utf8_error_parity(got, exp),
        other => panic!("expected InvalidUtf8 from Utf8BytesMut::try_from, got {other:?}"),
      }
    } else {
      assert!(matches!(
        Utf8BytesMut::try_from(bytes),
        Err(FromBytesError::Capacity(_))
      ));
    }
  }
}

fn fill_multibyte_slice(dst: &mut [u8]) {
  dst.fill(b'x');
  let mut pos = 0;
  while pos + MULTIBYTE_UNIT_13.len() <= dst.len() {
    dst[pos..pos + MULTIBYTE_UNIT_13.len()].copy_from_slice(MULTIBYTE_UNIT_13);
    pos += MULTIBYTE_UNIT_13.len();
  }
}

#[test]
fn validate_utf8_and_handle_parity_across_sizes_lanes_and_error_classes() {
  // Empty and 1..=64B inline / SIMD-threshold ASCII and multibyte payloads.
  // Under Miri (`simdutf8` is disabled), test representative inline and word/lane boundaries
  // up to 256B instead of interpreting multi-kilobyte and 64 KiB loops byte-by-byte.
  assert_core_utf8_parity(b"");
  let mut multibyte_buf = [0u8; 1024];
  if cfg!(miri) {
    for len in [1_usize, 2, 3, 4, 7, 8, 15, 16, 23, 24, 31, 32, 63, 64] {
      assert_core_utf8_parity(&VALID_ASCII_64K[..len]);
      fill_multibyte_slice(&mut multibyte_buf[..len]);
      assert_core_utf8_parity(&multibyte_buf[..len]);
    }
  } else {
    for len in 1..=64 {
      assert_core_utf8_parity(&VALID_ASCII_64K[..len]);
      fill_multibyte_slice(&mut multibyte_buf[..len]);
      assert_core_utf8_parity(&multibyte_buf[..len]);
    }
  }

  // 65B, 128B, 1 KiB, and 64 KiB ASCII and multibyte payloads (including static Bytes).
  let medium_lens: &[usize] = if cfg!(miri) {
    &[65, 128, 256]
  } else {
    &[65, 128, 252, 1024]
  };
  for &len in medium_lens {
    assert_core_utf8_parity(&VALID_ASCII_64K[..len]);
    fill_multibyte_slice(&mut multibyte_buf[..len]);
    assert_core_utf8_parity(&multibyte_buf[..len]);
  }
  let static_ascii = if cfg!(miri) {
    &VALID_ASCII_64K[..256]
  } else {
    &VALID_ASCII_64K[..]
  };
  let static_multibyte = if cfg!(miri) {
    &VALID_MULTIBYTE_64K[..MULTIBYTE_UNIT_13.len() * 19]
  } else {
    &VALID_MULTIBYTE_64K[..]
  };
  assert_eq!(
    super::validate_utf8(static_ascii).unwrap().len(),
    static_ascii.len()
  );
  assert_eq!(
    super::validate_utf8(static_multibyte).unwrap().len(),
    static_multibyte.len()
  );
  assert_eq!(
    Utf8Bytes::from_utf8(Bytes::from_static(static_ascii))
      .unwrap()
      .len(),
    static_ascii.len()
  );
  assert_eq!(
    Utf8Bytes::from_utf8(Bytes::from_static(static_multibyte))
      .unwrap()
      .len(),
    static_multibyte.len()
  );

  // Multibyte 2B, 3B, and 4B scalars straddling 16B, 32B, and 64B SIMD lane boundaries.
  let scalars: [&[u8]; 3] = [
    "\u{00E9}".as_bytes(),
    "\u{4E2D}".as_bytes(),
    "\u{1F980}".as_bytes(),
  ];
  let boundaries: &[usize] = if cfg!(miri) {
    &[16, 64]
  } else {
    &[16, 32, 64, 128]
  };
  for &boundary in boundaries {
    for scalar in scalars {
      for delta in 0..=scalar.len() {
        let start = boundary - delta;
        let total = (boundary + 64).max(96);
        let mut lane_buf = [b'a'; 192];
        lane_buf[start..start + scalar.len()].copy_from_slice(scalar);
        assert_core_utf8_parity(&lane_buf[..total]);

        // Corrupt each byte of the lane-straddling scalar in turn.
        for corrupt_idx in 0..scalar.len() {
          let mut broken = lane_buf;
          broken[start + corrupt_idx] = if corrupt_idx == 0 { 0x80 } else { b'Z' };
          assert_core_utf8_parity(&broken[..total]);
        }
      }
    }
  }

  // Malformed UTF-8 taxonomy: truncated sequences, overlong 2B/3B/4B encodings, UTF-16 surrogates,
  // out-of-range > U+10FFFF sequences, and unexpected/invalid continuation bytes.
  let malformed_sequences: [&[u8]; 30] = [
    // Truncated 2B / 3B / 4B leads
    &[0xC3],
    &[0xE4],
    &[0xE4, 0xB8],
    &[0xF0],
    &[0xF0, 0x9F],
    &[0xF0, 0x9F, 0xA6],
    // Overlong 2B, 3B, and 4B encodings
    &[0xC0, 0x80],
    &[0xC1, 0xBF],
    &[0xE0, 0x80, 0x80],
    &[0xE0, 0x9F, 0xBF],
    &[0xF0, 0x80, 0x80, 0x80],
    &[0xF0, 0x8F, 0xBF, 0xBF],
    // UTF-16 surrogates U+D800..=U+DFFF
    &[0xED, 0xA0, 0x80],
    &[0xED, 0xAF, 0xBF],
    &[0xED, 0xB0, 0x80],
    &[0xED, 0xBF, 0xBF],
    // Out-of-range > U+10FFFF and invalid high leads
    &[0xF4, 0x90, 0x80, 0x80],
    &[0xF5, 0x80, 0x80, 0x80],
    &[0xF7, 0xBF, 0xBF, 0xBF],
    &[0xF8],
    &[0xFE],
    &[0xFF],
    // Lone / invalid continuation bytes
    &[0x80],
    &[0xBF],
    &[0xC3, 0x20],
    &[0xC3, 0x7F],
    &[0xE4, 0x20, 0xAD],
    &[0xE4, 0xB8, 0x20],
    &[0xF0, 0x20, 0xA6, 0x80],
    &[0xF0, 0x9F, 0xA6, 0x20],
  ];

  let offsets: &[usize] = if cfg!(miri) {
    &[0, 15, 16, 63, 64]
  } else {
    &[0, 1, 14, 15, 16, 30, 31, 32, 62, 63, 64, 65, 127, 128]
  };
  for seq in malformed_sequences {
    for &offset in offsets {
      let mut scratch = [b'a'; 200];
      // At EOF (exposes `error_len() == None` on truncated multi-byte leads).
      let eof_len = offset + seq.len();
      scratch[offset..eof_len].copy_from_slice(seq);
      assert_core_utf8_parity(&scratch[..eof_len]);

      // Followed by ASCII tail inside >= 80B buffer so SIMD lane validation runs first.
      let simd_len = (eof_len + 16).max(80);
      for b in &mut scratch[eof_len..simd_len] {
        *b = b'z';
      }
      assert_core_utf8_parity(&scratch[..simd_len]);

      // Followed immediately by another valid 2-byte sequence to test `error_len()` resync.
      scratch[eof_len] = 0xC3;
      scratch[eof_len + 1] = 0xA9;
      assert_core_utf8_parity(&scratch[..simd_len]);
    }
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
mod alloc_tests {
  use super::super::StrExt;
  use super::*;
  use std::{format, string::String, vec::Vec as StdVec};

  #[test]
  fn lossy_and_str_ext_preserve_utf8_across_tiers() {
    let raw = BytesMut::from(&b"hi\xffthere"[..]);
    let mut lossy_mut = Utf8BytesMut::from_utf8_lossy(raw);
    assert_eq!(lossy_mut.as_str(), "hi\u{FFFD}there");
    assert_eq!(lossy_mut.pop(), Some('e'));

    let valid_static = Bytes::from_static(b"valid-caf\xc3\xa9");
    let valid_static_ptr = valid_static.as_ptr();
    let valid = Utf8Bytes::from_utf8_lossy(valid_static);
    assert_eq!(valid.as_str(), "valid-café");
    assert_eq!(valid.as_bytes().as_ptr(), valid_static_ptr);

    #[cfg(packvec_atomic)]
    {
      let long = "café-".repeat(16);
      let valid_heap = Bytes::copy_from_slice(long.as_bytes());
      let valid_heap_ptr = valid_heap.as_ptr();
      let valid = Utf8Bytes::from_utf8_lossy(valid_heap);
      assert_eq!(valid.as_str(), long);
      assert_eq!(valid.as_bytes().as_ptr(), valid_heap_ptr);
    }

    const WORD: usize = core::mem::size_of::<usize>();
    assert!(
      Utf8BytesN::<WORD>::try_from_utf8_lossy(
        BytesN::<WORD>::try_inline_from_slice(&[0xff, 0xff, 0xff]).unwrap(),
      )
      .is_err()
    );

    assert_eq!("RÜST".to_lowercase_utf8bytes().as_str(), "rüst");
    assert_eq!("straße".to_uppercase_utf8bytes().as_str(), "STRASSE");
    assert_eq!("RuSt".to_ascii_lowercase_utf8bytes().as_str(), "rust");
    assert_eq!("RuSt".to_ascii_uppercase_utf8bytes().as_str(), "RUST");
    assert_eq!(
      "one one".replace_utf8bytes("one", "two").as_str(),
      "two two"
    );
    assert_eq!(
      "one one".replacen_utf8bytes("one", "two", 1).as_str(),
      "two one"
    );

    let big = "A".repeat(40);
    assert_eq!(
      big.try_to_lowercase_utf8bytes().is_ok(),
      cfg!(packvec_atomic)
    );
  }

  #[test]
  fn drain_mem_forget_on_heap_buffer_keeps_heap_valid() {
    let long = format!("prefix-{}🦀-suffix", "é".repeat(32));
    let mut buf = Utf8BytesMut::from(long.as_str());
    let start = "prefix-".len();
    let end = start + "é".repeat(32).len() + "🦀".len();
    let mut drain = buf.drain(start..end);
    assert_eq!(drain.next(), Some('é'));
    assert_eq!(drain.next_back(), Some('🦀'));
    forget(drain);
    assert_eq!(buf.as_str(), long);

    let mut drain2 = buf.drain(start..end);
    let _ = drain2.next();
    drop(drain2);
    assert_eq!(buf.as_str(), "prefix--suffix");
  }

  #[test]
  fn try_write_fmt_grows_heap_and_utf8_debug_matches_str() {
    let mut buf = Utf8BytesMut::from("head:");
    let tail = "é".repeat(30);
    buf.try_write_fmt(format_args!("{tail}")).unwrap();
    assert_eq!(buf.as_str(), format!("head:{tail}"));
    assert_eq!(format!("{buf:?}"), format!("{:?}", buf.as_str()));

    let mut owned = StdVec::from(b"valid-\xc3\xa9".as_slice());
    let from_vec = Utf8BytesMutN::<16>::try_from(owned.clone()).unwrap();
    assert_eq!(from_vec.as_str(), "valid-é");
    owned.push(0xff);
    let bad = Utf8BytesMutN::<16>::try_from(owned).unwrap_err();
    assert_eq!(bad.utf8_error().valid_up_to(), 8);
    assert_eq!(String::from(from_vec), "valid-é");
  }

  #[test]
  fn heap_unsplit_merges_or_appends_safely() {
    let mut left = Utf8BytesMut::from("hello, 🦀 world!".repeat(4).as_str());
    let mid = left.split_off(7);
    assert_eq!(left.as_str(), "hello, ");
    assert!(mid.starts_with('🦀'));
    assert!(core::str::from_utf8(mid.as_bytes()).is_ok());
    left.unsplit(mid);
    assert_eq!(left.as_str(), "hello, 🦀 world!".repeat(4));
  }

  fn check_alloc_utf8_case(bytes: &[u8]) {
    let expected = core::str::from_utf8(bytes);
    let expected_lossy = String::from_utf8_lossy(bytes);

    let raw_mut = BytesMut::from(bytes);
    let raw_mut_ptr = raw_mut.as_ptr();
    let keep_mut_ptr = bytes.len() > BytesMut::INLINE_CAPACITY;
    match (Utf8BytesMut::from_utf8(raw_mut), expected) {
      (Ok(got), Ok(exp)) => {
        assert_eq!(got.as_str(), exp);
        if keep_mut_ptr {
          assert_eq!(got.as_bytes().as_ptr(), raw_mut_ptr);
        }
      }
      (Err(got), Err(exp)) => {
        assert_eq!(got.as_bytes(), bytes);
        assert_utf8_error_parity(got.utf8_error(), exp);
        assert_eq!(format!("{}", got.utf8_error()), format!("{exp}"));
      }
      _ => panic!("Utf8BytesMut::from_utf8 parity mismatch"),
    }

    match (Utf8BytesMut::try_from(bytes), expected) {
      (Ok(got), Ok(exp)) => assert_eq!(got.as_str(), exp),
      (Err(FromBytesError::InvalidUtf8(got)), Err(exp)) => {
        assert_utf8_error_parity(got, exp);
        assert_eq!(format!("{got}"), format!("{exp}"));
      }
      (got, exp) => panic!("Utf8BytesMut::try_from(&[u8]) mismatch: {got:?} vs {exp:?}"),
    }

    match (Utf8BytesMut::try_from(bytes.to_vec()), expected) {
      (Ok(got), Ok(exp)) => assert_eq!(got.as_str(), exp),
      (Err(got), Err(exp)) => {
        assert_eq!(got.as_bytes(), bytes);
        assert_utf8_error_parity(got.utf8_error(), exp);
      }
      _ => panic!("Utf8BytesMut::try_from(Vec<u8>) mismatch"),
    }

    let lossy_in = BytesMut::from(bytes);
    let lossy_ptr = lossy_in.as_ptr();
    let lossy_mut = Utf8BytesMut::try_from_utf8_lossy(lossy_in).unwrap();
    assert_eq!(lossy_mut.as_str(), expected_lossy.as_ref());
    if expected.is_ok() && keep_mut_ptr {
      assert_eq!(lossy_mut.as_bytes().as_ptr(), lossy_ptr);
    }

    #[cfg(packvec_atomic)]
    {
      let raw = Bytes::copy_from_slice(bytes);
      let raw_ptr = raw.as_ptr();
      let keep_ptr = bytes.len() > Bytes::INLINE_CAPACITY;
      match (Utf8Bytes::from_utf8(raw), expected) {
        (Ok(got), Ok(exp)) => {
          assert_eq!(got.as_str(), exp);
          if keep_ptr {
            assert_eq!(got.as_bytes().as_ptr(), raw_ptr);
          }
        }
        (Err(got), Err(exp)) => {
          assert_eq!(got.as_bytes(), bytes);
          assert_utf8_error_parity(got.utf8_error(), exp);
          assert_eq!(format!("{}", got.utf8_error()), format!("{exp}"));
        }
        _ => panic!("Utf8Bytes::from_utf8 parity mismatch"),
      }

      match (Utf8Bytes::try_from(bytes), expected) {
        (Ok(got), Ok(exp)) => assert_eq!(got.as_str(), exp),
        (Err(FromBytesError::InvalidUtf8(got)), Err(exp)) => {
          assert_utf8_error_parity(got, exp);
        }
        (got, exp) => panic!("Utf8Bytes::try_from(&[u8]) mismatch: {got:?} vs {exp:?}"),
      }

      match (Utf8Bytes::try_from(bytes.to_vec()), expected) {
        (Ok(got), Ok(exp)) => assert_eq!(got.as_str(), exp),
        (Err(got), Err(exp)) => {
          assert_eq!(got.as_bytes(), bytes);
          assert_utf8_error_parity(got.utf8_error(), exp);
        }
        _ => panic!("Utf8Bytes::try_from(Vec<u8>) mismatch"),
      }

      match (Utf8Vec::<typenum::U0>::try_from(bytes.to_vec()), expected) {
        (Ok(got), Ok(exp)) => assert_eq!(got.as_str(), exp),
        (Err(got), Err(exp)) => {
          assert_eq!(got.as_bytes(), bytes);
          assert_utf8_error_parity(got.utf8_error(), exp);
        }
        _ => panic!("Utf8Vec::<U0>::try_from(Vec<u8>) mismatch"),
      }

      let lossy_ro_in = Bytes::copy_from_slice(bytes);
      let lossy_ro_ptr = lossy_ro_in.as_ptr();
      let lossy_ro = Utf8Bytes::try_from_utf8_lossy(lossy_ro_in).unwrap();
      assert_eq!(lossy_ro.as_str(), expected_lossy.as_ref());
      if expected.is_ok() && keep_ptr {
        assert_eq!(lossy_ro.as_bytes().as_ptr(), lossy_ro_ptr);
      }
    }
  }

  #[test]
  fn heap_and_lossy_utf8_validation_parity_up_to_64k() {
    let valid_lens: &[usize] = if cfg!(miri) {
      &[0, 16, 31, 63, 64, 65, 128, 247, 256]
    } else {
      &[0, 16, 30, 31, 63, 64, 65, 128, 1024, 65536]
    };
    for &len in valid_lens {
      check_alloc_utf8_case(&VALID_ASCII_64K[..len]);
      check_alloc_utf8_case(&VALID_MULTIBYTE_64K[..len]);
    }

    // Large 1 KiB and 64 KiB malformed inputs at front, lane boundaries, middle, and EOF
    // (scaled to <= 256B under Miri where simdutf8 is disabled).
    let malformed_cases: &[(usize, usize, &[u8])] = if cfg!(miri) {
      &[
        (128_usize, 0_usize, &[0xFF_u8][..]),
        (128, 63, &[0xE4, 0xB8]),
        (256, 0, &[0xC0, 0x80]),
        (256, 63, &[0xF4, 0x90, 0x80, 0x80]),
        (256, 127, &[0xED, 0xBF, 0xBF]),
        (256, 253, &[0xF0, 0x9F, 0xA6]),
      ]
    } else {
      &[
        (1024_usize, 0_usize, &[0xFF_u8][..]),
        (1024, 63, &[0xE4, 0xB8]),
        (1024, 511, &[0xED, 0xA0, 0x80]),
        (1024, 1022, &[0xF0, 0x9F]),
        (65536, 0, &[0xC0, 0x80]),
        (65536, 63, &[0xF4, 0x90, 0x80, 0x80]),
        (65536, 32767, &[0xED, 0xBF, 0xBF]),
        (65536, 65533, &[0xF0, 0x9F, 0xA6]),
      ]
    };
    for &(len, offset, bad) in malformed_cases {
      let mut payload = VALID_ASCII_64K[..len].to_vec();
      payload[offset..offset + bad.len()].copy_from_slice(bad);
      check_alloc_utf8_case(&payload);
    }
  }

  #[test]
  fn lossy_utf8_decoding_preserves_inline_and_bounded_errors() {
    const WORD: usize = size_of::<usize>();
    fn lives_inline<H>(handle: &H, bytes: &[u8]) -> bool {
      let base = core::ptr::from_ref(handle).addr();
      let addr = bytes.as_ptr().addr();
      (base..base + size_of::<H>()).contains(&addr)
    }

    let short_mut = Utf8BytesMut::try_from_utf8_lossy(BytesMut::from(&b"\xff"[..])).unwrap();
    assert_eq!(short_mut.as_str(), "\u{FFFD}");
    assert!(lives_inline(&short_mut, short_mut.as_bytes()));

    let short_ro =
      Utf8Bytes::try_from_utf8_lossy(Bytes::try_copy_from_slice(b"\xff").unwrap()).unwrap();
    assert_eq!(short_ro.as_str(), "\u{FFFD}");
    assert!(lives_inline(&short_ro, short_ro.as_bytes()));

    let short_ro_infallible =
      Utf8Bytes::from_utf8_lossy(Bytes::try_inline_from_slice(b"a\xff\xe2\x82z").unwrap());
    assert_eq!(short_ro_infallible.as_str(), "a\u{FFFD}\u{FFFD}z");
    assert!(lives_inline(
      &short_ro_infallible,
      short_ro_infallible.as_bytes()
    ));

    let short_word =
      Utf8BytesN::<WORD>::from_utf8_lossy(BytesN::<WORD>::try_inline_from_slice(b"\xff").unwrap());
    assert_eq!(short_word.as_str(), "\u{FFFD}");
    assert!(lives_inline(&short_word, short_word.as_bytes()));

    let cap_word = BytesMutN::<WORD>::INLINE_CAPACITY;
    let mut bounded_mut = BytesMutN::<WORD>::new();
    bounded_mut.resize(cap_word, 0xFF);
    let returned_mut = Utf8BytesMutN::<WORD>::try_from_utf8_lossy(bounded_mut).unwrap_err();
    assert_eq!(returned_mut.len(), cap_word);
    assert!(returned_mut.as_slice().iter().all(|&b| b == 0xFF));

    let bounded_ro = BytesN::<WORD>::try_inline_from_slice(&[0xFF; 3]).unwrap();
    let returned_ro = Utf8BytesN::<WORD>::try_from_utf8_lossy(bounded_ro).unwrap_err();
    assert_eq!(returned_ro.as_slice(), &[0xFF; 3]);
  }

  #[test]
  fn str_ext_checked_replacements_and_case_conversions() {
    fn lives_inline<H>(handle: &H, bytes: &[u8]) -> bool {
      let base = core::ptr::from_ref(handle).addr();
      let addr = bytes.as_ptr().addr();
      (base..base + size_of::<H>()).contains(&addr)
    }

    let rep_empty = "ab".replace_utf8bytes("", "-");
    assert_eq!(rep_empty.as_str(), "-a-b-");
    assert!(lives_inline(&rep_empty, rep_empty.as_bytes()));

    assert_eq!(
      "ab".try_replace_utf8bytes("", "-").unwrap().as_str(),
      "-a-b-"
    );
    assert_eq!("ab".replacen_utf8bytes("", "-", 2).as_str(), "-a-b");
    assert_eq!("ab".replacen_utf8bytes("", "-", 0).as_str(), "ab");
    assert_eq!(
      "ab".try_replacen_utf8bytes("", "-", 2).unwrap().as_str(),
      "-a-b"
    );
    assert_eq!(
      "ab".try_replacen_utf8bytes("", "-", 0).unwrap().as_str(),
      "ab"
    );
    assert_eq!("".try_replace_utf8bytes("", "xyz").unwrap().as_str(), "xyz");

    // Greek final-sigma and sharp-s multi-byte case expansions.
    let lower = "ὈΔΥΣΣΕΎΣ".to_lowercase_utf8bytes();
    assert_eq!(lower.as_str(), "ὀδυσσεύς");
    assert_eq!(
      "ὈΔΥΣΣΕΎΣ".try_to_lowercase_utf8bytes().unwrap().as_str(),
      "ὀδυσσεύς"
    );
    assert_eq!("Σ".to_lowercase_utf8bytes().as_str(), "σ");
    assert_eq!("ΑΣ ".to_lowercase_utf8bytes().as_str(), "ας ");
    assert_eq!("ΑΣ-Β".to_lowercase_utf8bytes().as_str(), "ας-β");
    assert_eq!("ß!".to_uppercase_utf8bytes().as_str(), "SS!");
    assert_eq!("ß!".try_to_uppercase_utf8bytes().unwrap().as_str(), "SS!");
    assert_eq!("HeLLo".to_ascii_lowercase_utf8bytes().as_str(), "hello");
    assert_eq!("HeLLo".to_ascii_uppercase_utf8bytes().as_str(), "HELLO");

    #[cfg(not(packvec_atomic))]
    {
      let big_rep = "x".repeat(Utf8Bytes::INLINE_CAPACITY);
      let err = "aa".try_replace_utf8bytes("a", &big_rep).unwrap_err();
      assert_eq!(
        err,
        TryPutError {
          requested: 2 * Utf8Bytes::INLINE_CAPACITY,
          available: Utf8Bytes::INLINE_CAPACITY,
        }
      );
      let err_n = "aaa".try_replacen_utf8bytes("a", &big_rep, 2).unwrap_err();
      assert_eq!(
        err_n,
        TryPutError {
          requested: 2 * Utf8Bytes::INLINE_CAPACITY + 1,
          available: Utf8Bytes::INLINE_CAPACITY,
        }
      );
    }
  }
}

#[cfg(feature = "std")]
mod std_tests {
  use super::*;
  use core::fmt;
  use std::panic::{AssertUnwindSafe, catch_unwind};
  use std::string::String;

  #[test]
  fn retain_and_try_write_fmt_unwind_safely_on_panic() {
    // Mid-iteration panic inside `retain` compacts kept prefix + unvisited tail.
    let mut text = Utf8BytesMut::from("a🦀é中z!");
    let res = catch_unwind(AssertUnwindSafe(|| {
      text.retain(|ch| match ch {
        'a' => false,
        '🦀' => true,
        'é' => panic!("boom during retain"),
        _ => true,
      });
    }));
    assert!(res.is_err());
    assert!(core::str::from_utf8(text.as_bytes()).is_ok());
    assert_eq!(text.as_str(), "🦀é中z!");

    // Mid-formatting panic inside `try_write_fmt` rolls back partial writes cleanly.
    struct PanicDisplay;
    impl fmt::Display for PanicDisplay {
      fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("🦀partial")?;
        panic!("boom during format")
      }
    }

    let mut raw = BytesMut::from(&b"prefix:"[..]);
    let res = catch_unwind(AssertUnwindSafe(|| {
      let _ = raw.try_write_fmt(format_args!("{}", PanicDisplay));
    }));
    assert!(res.is_err());
    assert_eq!(raw.as_slice(), b"prefix:");

    let mut utf8 = Utf8BytesMut::from("prefix:");
    let res = catch_unwind(AssertUnwindSafe(|| {
      let _ = utf8.try_write_fmt(format_args!("{}", PanicDisplay));
    }));
    assert!(res.is_err());
    assert_eq!(utf8.as_str(), "prefix:");
  }

  #[test]
  fn os_str_and_path_as_ref_and_error_to_io_error() {
    let s = Utf8Bytes::from_static("dir/café.txt");
    let os: &std::ffi::OsStr = s.as_ref();
    let path: &std::path::Path = s.as_ref();
    assert_eq!(os, "dir/café.txt");
    assert_eq!(path, std::path::Path::new("dir/café.txt"));

    let mut m = Utf8BytesMut::from("dir/🦀.txt");
    let m_os: &std::ffi::OsStr = m.as_ref();
    let m_path: &std::path::Path = m.as_ref();
    assert_eq!(m_os, "dir/🦀.txt");
    assert_eq!(m_path, std::path::Path::new("dir/🦀.txt"));
    m.clear();
    assert!(m.is_empty());

    let io_err: std::io::Error = InvalidCharBoundary::new(1).into();
    assert_eq!(io_err.kind(), std::io::ErrorKind::InvalidInput);

    let utf8_err = Utf8Bytes::from_utf8(Bytes::from_static(b"\xff")).unwrap_err();
    let io_utf8: std::io::Error = utf8_err.into();
    assert_eq!(io_utf8.kind(), std::io::ErrorKind::InvalidData);
    assert_eq!(String::from("ok".to_utf8bytes()), "ok");
  }
}

#[cfg(packvec_atomic)]
mod atomic_tests {
  use super::*;
  use std::{boxed::Box, string::String};

  #[test]
  fn from_owner_and_zero_copy_string_adoption() {
    #[cfg(target_has_atomic = "ptr")]
    {
      use core::{
        cell::Cell,
        sync::atomic::{AtomicUsize, Ordering},
      };
      use std::sync::Arc;

      // Address-sensitive custom owner (`Send`, `!Sync`) is pinned in heap before `as_ref`.
      struct PinnedOwner {
        text: Box<str>,
        stack_addr: usize,
        projected_addr: Arc<AtomicUsize>,
        dropped_addr: Arc<AtomicUsize>,
        _not_sync: core::marker::PhantomData<Cell<()>>,
      }
      impl AsRef<str> for PinnedOwner {
        fn as_ref(&self) -> &str {
          let current = &raw const *self as usize;
          assert_ne!(current, self.stack_addr);
          self.projected_addr.store(current, Ordering::Relaxed);
          &self.text
        }
      }
      impl Drop for PinnedOwner {
        fn drop(&mut self) {
          self
            .dropped_addr
            .store(&raw const *self as usize, Ordering::Relaxed);
        }
      }

      let boxed: Box<str> = "pinned custom UTF-8 owner payload with 🦀".into();
      let ptr = boxed.as_ptr();
      let projected_addr = Arc::new(AtomicUsize::new(0));
      let dropped_addr = Arc::new(AtomicUsize::new(0));
      let mut owner = PinnedOwner {
        text: boxed,
        stack_addr: 0,
        projected_addr: Arc::clone(&projected_addr),
        dropped_addr: Arc::clone(&dropped_addr),
        _not_sync: core::marker::PhantomData,
      };
      owner.stack_addr = &raw const owner as usize;
      let owned = Utf8Bytes::from_owner(owner);
      let seen = projected_addr.load(Ordering::Relaxed);
      assert_ne!(seen, 0);
      assert_eq!(dropped_addr.load(Ordering::Relaxed), 0);
      assert_eq!(owned.as_bytes().as_ptr(), ptr);
      assert!(!owned.is_unique());
      let slice = owned.slice(7..13);
      assert_eq!(slice.as_str(), "custom");
      drop(owned);
      assert_eq!(dropped_addr.load(Ordering::Relaxed), 0);
      drop(slice);
      assert_eq!(dropped_addr.load(Ordering::Relaxed), seen);
    }

    struct StrHolder(Box<str>);
    impl AsRef<str> for StrHolder {
      fn as_ref(&self) -> &str {
        &self.0
      }
    }
    let small_err = Utf8BytesN::<8>::try_from_owner(StrHolder("too small".into()));
    if let Err(holder) = small_err {
      assert_eq!(holder.0.as_ref(), "too small");
    } else {
      panic!("expected one-word budget to reject custom owner");
    }

    // `From<String>` preserves allocation pointer when longer than inline capacity.
    let heap = String::from("a string well beyond inline capacity 🦀🦀🦀🦀");
    let heap_ptr = heap.as_ptr();
    let shared = Utf8Bytes::from(heap);
    assert_eq!(shared.as_bytes().as_ptr(), heap_ptr);
    assert!(shared.is_unique());
    let thawed = shared.try_into_mut().unwrap();
    assert_eq!(thawed.as_bytes().as_ptr(), heap_ptr);
    let frozen: Utf8Bytes = thawed.into();
    assert_eq!(frozen.as_bytes().as_ptr(), heap_ptr);

    let mut clone = frozen.clone();
    assert!(!frozen.is_unique());
    assert!(clone.try_advance(2).is_ok());
    let back = clone.try_into_mut();
    assert!(back.is_err());
  }
}
