use super::{
  ToUtf8Bytes, Utf8Buf, Utf8BufMut, Utf8Bytes, Utf8BytesMut, Utf8BytesMutN, Utf8BytesN, Utf8Vec,
};
use crate::{
  Bytes, BytesMut, BytesMutN, InvalidCharBoundary, OutOfBounds, RangeOutOfBounds, TryPutError,
  TryReserveError, Utf8EditError, Utf8FormatError, Utf8IndexError,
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
  let mut buf = Utf8BytesMutN::<16>::copy_from_str("aéz🦀b");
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
  let mut buf = Utf8BytesMutN::<16>::copy_from_str("aé🦀z");
  {
    let mut d = buf.drain(1..7);
    assert_eq!(d.next(), Some('é'));
  }
  assert_eq!(buf.as_str(), "az");

  // Full consumption returns None and fuses cleanly.
  let mut buf = Utf8BytesMutN::<16>::copy_from_str("xéz");
  {
    let mut d = buf.drain(1..3);
    assert_eq!(d.next(), Some('é'));
    assert_eq!(d.next(), None);
    assert_eq!(d.next(), None);
    assert_eq!(d.next_back(), None);
  }
  assert_eq!(buf.as_str(), "xz");

  // Forgetting a drain mid-iteration leaves the original buffer whole and valid UTF-8.
  let mut buf = Utf8BytesMutN::<16>::copy_from_str("aéz🦀b");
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

  let mut buf = Tiny::copy_from_str("aé");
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

  let mut multi_buf = Utf8BytesMutN::<16>::copy_from_str("aé🦀");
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
  let mut tiny = Tiny::copy_from_str("hi");
  assert!(tiny.try_extend(['a', 'é', '🦀']).is_err());
  assert_eq!(tiny.as_str(), "hi");

  // `remove`, `pop`, and `retain` keep multi-byte characters valid.
  let mut multi = Utf8BytesMutN::<16>::copy_from_str("aéb");
  assert_eq!(multi.try_remove(1), Ok('é'));
  assert_eq!(multi.as_str(), "ab");
  assert_eq!(multi.try_remove(2), Err(OutOfBounds::new(2, 2).into()));
  assert_eq!(multi.pop(), Some('b'));
  assert_eq!(multi.as_str(), "a");

  let mut retain_buf = Utf8BytesMutN::<16>::copy_from_str("aé🦀");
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

  let mut utf8 = Utf8BytesMutN::<WORD>::copy_from_str("a");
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
  let bad_raw = BytesMutN::<8>::try_from_slice(&[b'a', 0xff, b'b']).unwrap();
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

#[cfg(any(feature = "std", feature = "alloc"))]
mod alloc_tests {
  use super::super::StrExt;
  use super::*;
  use crate::BytesN;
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

    assert!(
      Utf8BytesN::<8>::try_from_utf8_lossy(
        BytesN::<8>::try_from_slice(&[0xff, 0xff, 0xff]).unwrap(),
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
    let mut buf = Utf8BytesMut::copy_from_str("head:");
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
    let mut text = Utf8BytesMut::copy_from_str("a🦀é中z!");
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
