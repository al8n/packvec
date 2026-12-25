//! Public integration tests for UTF-8 handles, traits, macros, and invariant contracts.

use core::borrow::Borrow;
use core::fmt::{self, Write as _};
#[cfg(any(feature = "std", feature = "alloc"))]
use packvec::StrExt;
use packvec::{
  Bytes, BytesMut, BytesMutN, BytesN, DefaultSize, FromBytesError, InlineSize, InvalidCharBoundary,
  ToUtf8Bytes, TryReserveError, Utf8Buf, Utf8BufMut, Utf8Bytes, Utf8BytesMut, Utf8BytesMutN,
  Utf8BytesN, Utf8EditError, Utf8FormatError, Utf8IndexError, Utf8Vec, Utf8VecMut,
  format_utf8bytes,
};
use std::collections::BTreeSet;
use std::panic::{AssertUnwindSafe, catch_unwind};

#[cfg(any(feature = "std", feature = "alloc"))]
use std::borrow::Cow;

fn panic_message(op: impl FnOnce()) -> String {
  let payload = catch_unwind(AssertUnwindSafe(op)).expect_err("expected panic");
  match payload.downcast::<&str>() {
    Ok(msg) => (*msg).to_owned(),
    Err(payload) => *payload.downcast::<String>().expect("string panic payload"),
  }
}

#[test]
fn default_utf8_aliases_require_no_type_annotations() {
  let empty = Utf8Bytes::new();
  assert!(empty.is_empty());
  let static_text = Utf8Bytes::from("hello, 🦀");
  assert_eq!(static_text, "hello, 🦀");

  let mut buf = Utf8BytesMut::new();
  buf.push_str("café");
  assert_eq!(buf, "café");

  let inline_reserved = Utf8BytesMut::with_capacity(8);
  assert!(inline_reserved.capacity() >= 8);

  #[cfg(any(feature = "std", feature = "alloc"))]
  {
    let reserved = Utf8BytesMut::with_capacity(64);
    assert!(reserved.capacity() >= 64);
  }
  #[cfg(not(any(feature = "std", feature = "alloc")))]
  assert!(Utf8BytesMut::try_with_capacity(64).is_err());

  let read_alias: Utf8Vec<DefaultSize> = Utf8Bytes::new();
  let write_alias: Utf8VecMut<DefaultSize> = Utf8BytesMut::new();
  assert_eq!(read_alias, write_alias);
}

#[test]
fn multi_byte_char_boundaries_reject_splits_slices_and_edits() {
  let text = "aéb🦀c"; // indices: a[0..1], é[1..3], b[3..4], 🦀[4..8], c[8..9]
  let utf8 = Utf8Bytes::try_copy_from_str(text).unwrap();

  for bad in [2_usize, 5, 6, 7] {
    assert!(matches!(
      utf8.try_slice(bad..),
      Err(Utf8IndexError::InvalidCharBoundary(e)) if e == InvalidCharBoundary::new(bad)
    ));
    assert!(matches!(
      utf8.try_slice(..bad),
      Err(Utf8IndexError::InvalidCharBoundary(e)) if e == InvalidCharBoundary::new(bad)
    ));
    let mut clone = utf8.clone();
    assert!(clone.try_split_to(bad).is_err());
    assert_eq!(clone, text);
    assert!(clone.try_split_off(bad).is_err());
    assert_eq!(clone, text);
    assert!(clone.try_advance(bad).is_err());
    assert_eq!(clone, text);
    assert!(clone.try_truncate(bad).is_err());
    assert_eq!(clone, text);

    let _ = panic_message(|| {
      let _ = utf8.slice(bad..);
    });
    let _ = panic_message(|| {
      let mut c = utf8.clone();
      let _ = c.split_to(bad);
    });
    let _ = panic_message(|| {
      let mut c = utf8.clone();
      let _ = c.split_off(bad);
    });
    let _ = panic_message(|| {
      let mut c = utf8.clone();
      c.advance(bad);
    });
    let _ = panic_message(|| {
      let mut c = utf8.clone();
      c.truncate(bad);
    });
  }

  let mut buf = Utf8BytesMut::try_copy_from_str(text).unwrap();
  for bad in [2_usize, 5, 6, 7] {
    assert!(matches!(
      buf.try_insert(bad, 'x'),
      Err(Utf8EditError::Index(Utf8IndexError::InvalidCharBoundary(_)))
    ));
    assert!(matches!(
      buf.try_insert_str(bad, "x"),
      Err(Utf8EditError::Index(Utf8IndexError::InvalidCharBoundary(_)))
    ));
    assert!(buf.try_replace_range(bad..9, "x").is_err());
    assert!(buf.try_replace_range(0..bad, "x").is_err());
    assert!(buf.try_extend_from_within(bad..9).is_err());
    assert!(buf.try_remove(bad).is_err());
    assert!(buf.try_drain(bad..9).is_err());
    assert_eq!(buf, text);

    let _ = panic_message(|| {
      let mut b = buf.clone();
      b.insert(bad, 'x');
    });
    let _ = panic_message(|| {
      let mut b = buf.clone();
      b.replace_range(bad..9, "x");
    });
    let _ = panic_message(|| {
      let mut b = buf.clone();
      let _ = b.remove(bad);
    });
    let _ = panic_message(|| {
      let mut b = buf.clone();
      let _ = b.drain(bad..9);
    });
  }

  // Valid multi-byte operations succeed.
  let crab = utf8.slice(4..8);
  assert_eq!(crab, "🦀");
  let mut mut_copy = buf.slice(1..8);
  assert_eq!(mut_copy, "éb🦀");
  mut_copy.insert_str(2, "-");
  assert_eq!(mut_copy, "é-b🦀");
  mut_copy.replace_range(2..4, "中");
  assert_eq!(mut_copy, "é中🦀");
  mut_copy.extend_from_within(0..2);
  assert_eq!(mut_copy, "é中🦀é");
}

#[test]
fn utf8_buf_and_utf8_buf_mut_traits_work_generically() {
  fn count_words_and_take_prefix<B: Utf8Buf>(buf: &mut B, at: usize) -> B {
    assert!(!buf.is_empty());
    buf.split_to(at)
  }

  fn edit_generic<B: Utf8BufMut>(buf: &mut B) -> Result<(), B::CapacityError> {
    buf.try_push('a')?;
    buf.try_push_str("éb")?;
    buf.as_mut_str()[0..1].make_ascii_uppercase();
    assert_eq!(buf.as_str(), "Aéb");
    buf.try_truncate(3).unwrap();
    assert_eq!(buf.as_str(), "Aé");
    Ok(())
  }

  let mut ro = Utf8Bytes::from_static("hello world");
  let prefix = count_words_and_take_prefix(&mut ro, 5);
  assert_eq!(prefix, "hello");
  assert_eq!(ro, " world");

  let mut rw = Utf8BytesMutN::<8>::new();
  edit_generic(&mut rw).unwrap();
  assert_eq!(rw, "Aé");
  let suffix = rw.split_off(1);
  assert_eq!(rw, "A");
  assert_eq!(suffix, "é");
  rw.clear();
  assert!(rw.is_empty());
}

#[test]
fn drain_and_mem_forget_preserve_utf8_across_storage_modes() {
  let mut small = Utf8BytesMutN::<16>::try_copy_from_str("h🦀i").unwrap();
  let mut d = small.drain(1..5);
  assert_eq!(d.next(), Some('🦀'));
  core::mem::forget(d);
  assert_eq!(small.as_str(), "h🦀i");

  let removed: String = small.drain(1..5).collect();
  assert_eq!(removed, "🦀");
  assert_eq!(small.as_str(), "hi");

  #[cfg(any(feature = "std", feature = "alloc"))]
  {
    let text = format!("head-{}-tail", "🦀".repeat(12));
    let mut heap = Utf8BytesMut::from(text.as_str());
    let mut d = heap.drain(5..5 + 48);
    assert_eq!(d.next(), Some('🦀'));
    assert_eq!(d.next_back(), Some('🦀'));
    core::mem::forget(d);
    assert_eq!(heap.as_str(), text);

    let drained: String = heap.drain(5..5 + 48).collect();
    assert_eq!(drained, "🦀".repeat(12));
    assert_eq!(heap.as_str(), "head--tail");
  }
}

#[test]
fn try_write_fmt_rollbacks_and_format_macro_work() {
  let formatted: Utf8Bytes = format_utf8bytes!("hi, {}!", "🦀");
  assert_eq!(formatted, "hi, 🦀!");

  struct BuggyDisplay(bool);
  impl fmt::Display for BuggyDisplay {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
      f.write_str("x")?;
      if self.0 {
        let _ = f.write_str("oversized-tail");
        Ok(())
      } else {
        Err(fmt::Error)
      }
    }
  }

  const WORD: usize = size_of::<usize>();
  let mut raw = BytesMutN::<WORD>::new();
  raw.extend_from_slice(b"ab");
  assert_eq!(
    raw.try_write_fmt(format_args!("{}", BuggyDisplay(false))),
    Err(Utf8FormatError::Formatter(fmt::Error))
  );
  assert_eq!(raw.as_slice(), b"ab");

  assert!(matches!(
    raw.try_write_fmt(format_args!("{}", BuggyDisplay(true))),
    Err(Utf8FormatError::Capacity(TryReserveError::Bounded(_)))
  ));
  assert_eq!(raw.as_slice(), b"ab");

  let mut utf8 = Utf8BytesMutN::<WORD>::try_copy_from_str("a").unwrap();
  assert!(matches!(
    utf8.try_write_fmt(format_args!("{}", BuggyDisplay(true))),
    Err(Utf8FormatError::Capacity(TryReserveError::Bounded(_)))
  ));
  assert_eq!(utf8.as_str(), "a");
}

#[test]
fn comparisons_indexing_borrow_and_conversions_match_str() {
  let ro = Utf8Bytes::from_static("bcd");
  let rw = Utf8BytesMut::try_copy_from_str("bcd").unwrap();
  let wide = Utf8BytesN::<24>::try_from_static("bcd").unwrap();

  assert_eq!(ro, rw);
  assert_eq!(rw, ro);
  assert_eq!(ro, wide);
  assert_eq!(ro, "bcd");
  assert_eq!("bcd", ro);
  assert_eq!(*"bcd", ro);
  assert_eq!(rw, "bcd");
  assert_eq!("bcd", rw);
  assert!(ro < "bce");
  assert!("bcc" < ro);
  assert_eq!(&ro[0..2], "bc");
  assert_eq!(&rw[1..3], "cd");

  #[allow(clippy::mutable_key_type)]
  let mut set: BTreeSet<Utf8Bytes> = BTreeSet::new();
  set.insert(Utf8Bytes::from_static("alpha"));
  set.insert(Utf8Bytes::from_static("beta"));
  assert!(set.contains("alpha"));
  assert_eq!(<Utf8Bytes as Borrow<str>>::borrow(&ro), "bcd");

  const WORD: usize = size_of::<usize>();
  // `TryFrom<&[u8]>` distinguishes invalid UTF-8 from capacity errors.
  assert!(matches!(
    Utf8BytesN::<WORD>::try_from(b"a\xffb".as_slice()),
    Err(FromBytesError::InvalidUtf8(_))
  ));
  assert!(matches!(
    Utf8BytesN::<WORD>::try_from(b"12345678".as_slice()),
    Err(FromBytesError::Capacity(_))
  ));
  assert!(matches!(
    Utf8BytesMutN::<WORD>::try_from(b"12345678".as_slice()),
    Err(FromBytesError::Capacity(_))
  ));
  assert!(matches!(
    Utf8BytesN::<WORD>::try_from(b"1234567\xff".as_slice()),
    Err(FromBytesError::Capacity(_))
  ));
  assert!(matches!(
    Utf8BytesMutN::<WORD>::try_from(b"1234567\xff".as_slice()),
    Err(FromBytesError::Capacity(_))
  ));
  assert_eq!(
    Utf8BytesN::<8>::try_from(b"a\xc3\xa9".as_slice()).unwrap(),
    "aé"
  );

  // `FromStr` and `FromIterator` / `Extend` work on bounded and unbounded budgets.
  assert_eq!("aé".parse::<Utf8BytesN<WORD>>().unwrap(), "aé");
  assert!("12345678".parse::<Utf8BytesN<WORD>>().is_err());
  assert_eq!("aé".parse::<Utf8BytesMutN<WORD>>().unwrap(), "aé");

  let collected: Utf8BytesMutN<8> = ['x', 'é', 'z'].into_iter().collect();
  assert_eq!(collected.as_str(), "xéz");
  let frozen_one_word: Utf8BytesN<WORD> = ['a', 'b'].into_iter().collect();
  assert_eq!(frozen_one_word.as_str(), "ab");

  // `into_bytes` preserves original bytes, `From<Utf8Vec<S>> for Vec<u8, S>` too.
  let raw_bytes: Bytes = ro.clone().into_bytes();
  assert_eq!(raw_bytes.as_slice(), b"bcd");
  let raw_bytes2: Bytes = ro.into();
  assert_eq!(raw_bytes2.as_slice(), b"bcd");

  // `fmt::Write` on `Utf8BytesMut` never panics on bounded failure.
  let mut tiny = Utf8BytesMutN::<WORD>::new();
  let fill = "a".repeat(Utf8BytesMutN::<WORD>::INLINE_CAPACITY);
  assert!(write!(tiny, "{fill}").is_ok());
  assert!(write!(tiny, "8").is_err());
  assert_eq!(tiny.as_str(), fill);

  assert_eq!(42_i32.to_utf8bytes(), "42");
  assert_eq!(42_i32.to_utf8bytes_n::<WORD>(), "42");
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn alloc_comparisons_conversions_and_str_ext() {
  let ro = Utf8Bytes::try_copy_from_str("hello").unwrap();
  let mut rw = Utf8BytesMut::from("hello");
  let owned = String::from("hello");
  let cow_borrowed = Cow::Borrowed("hello");
  let cow_owned: Cow<'_, str> = Cow::Owned(String::from("hello"));

  assert_eq!(ro, owned);
  assert_eq!(owned, ro);
  assert_eq!(ro, cow_borrowed);
  assert_eq!(cow_borrowed, ro);
  assert_eq!(rw, owned);
  assert_eq!(rw, cow_owned);

  rw.extend([Cow::Borrowed("-"), Cow::Owned(String::from("world"))]);
  assert_eq!(rw.as_str(), "hello-world");

  assert_eq!("Hello".to_lowercase_utf8bytes(), "hello");
  assert_eq!("Hello".to_uppercase_utf8bytes(), "HELLO");
  assert_eq!("Hello".to_ascii_lowercase_utf8bytes(), "hello");
  assert_eq!("Hello".to_ascii_uppercase_utf8bytes(), "HELLO");
  assert_eq!("foo-foo".replace_utf8bytes("foo", "bar"), "bar-bar");
  assert_eq!("foo-foo".replacen_utf8bytes("foo", "bar", 1), "bar-foo");

  let s: String = ro.into_string();
  assert_eq!(s, "hello");

  let bad_bytes = Bytes::try_copy_from_slice(&[b'h', b'i', 0xff]).unwrap();
  assert_eq!(Utf8Bytes::from_utf8_lossy(bad_bytes), "hi\u{FFFD}");

  // `into_mut` works across inline and static backings.
  let static_ro = Utf8Bytes::from_static("static text");
  let mut thawed = static_ro.into_mut();
  thawed.push('!');
  assert_eq!(thawed, "static text!");

  // `into_bytes` / `try_into_string` on UTF-8 mut buffer.
  let rw_mut = Utf8BytesMut::from("café");
  let raw: BytesMut = rw_mut.into();
  assert_eq!(raw.as_slice(), "café".as_bytes());
}

#[cfg(packvec_atomic)]
#[test]
fn shared_ownership_from_owner_and_freeze_thaw_round_trips() {
  use core::cell::Cell;

  struct PinnedStringOwner {
    buf: Box<str>,
    _not_sync: core::marker::PhantomData<Cell<()>>,
  }
  impl AsRef<str> for PinnedStringOwner {
    fn as_ref(&self) -> &str {
      &self.buf
    }
  }

  let boxed: Box<str> = "owner-backed utf8 handle with 🦀 and more text".into();
  let ptr = boxed.as_ptr();
  let handle = Utf8Bytes::from_owner(PinnedStringOwner {
    buf: boxed,
    _not_sync: core::marker::PhantomData,
  });
  assert_eq!(handle.as_bytes().as_ptr(), ptr);
  let slice = handle.slice_ref(&handle.as_str()[6..12]);
  assert_eq!(slice, "backed");
  assert_eq!(slice.as_bytes().as_ptr(), handle.as_bytes()[6..12].as_ptr());

  let s = String::from("shared heap string longer than inline capacity 🦀");
  let s_ptr = s.as_ptr();
  let from_s = Utf8Bytes::from(s);
  assert_eq!(from_s.as_bytes().as_ptr(), s_ptr);
  let cow_owned: Utf8Bytes =
    Cow::<str>::Owned(String::from("another long heap string 🦀🦀🦀🦀🦀🦀")).into();
  assert!(cow_owned.len() > Utf8Bytes::INLINE_CAPACITY);

  let mut buf = Utf8BytesMut::with_capacity(80);
  buf.push_str(&"x".repeat(64));
  let buf_ptr = buf.as_bytes().as_ptr();
  let frozen: Utf8Bytes = buf.into();
  assert_eq!(frozen.as_bytes().as_ptr(), buf_ptr);
  let mut back = frozen.try_into_mut().unwrap();
  assert_eq!(back.as_bytes().as_ptr(), buf_ptr);
  back.push('!');
  let recovered = back.freeze().try_into_string().unwrap();
  assert_eq!(recovered.len(), 65);
  assert_eq!(recovered.as_ptr(), buf_ptr);
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn short_owned_strings_and_vecs_copy_inline_and_drop_large_allocations() {
  const WORD: usize = size_of::<usize>();
  let huge_cap: usize = if cfg!(miri) { 4096 } else { 1 << 20 };

  fn lives_inline<H>(handle: &H, bytes: &[u8]) -> bool {
    let base = core::ptr::from_ref(handle).addr();
    let addr = bytes.as_ptr().addr();
    (base..base + size_of::<H>()).contains(&addr)
  }

  let make_short_string = || {
    let mut s = String::with_capacity(huge_cap);
    s.push('x');
    s
  };
  let make_short_vec = || {
    let mut v = Vec::with_capacity(huge_cap);
    v.push(b'x');
    v
  };

  let mut_try = Utf8BytesMut::try_from_string(make_short_string()).unwrap();
  assert_eq!(mut_try.as_str(), "x");
  assert!(lives_inline(&mut_try, mut_try.as_bytes()));
  assert_eq!(mut_try.capacity(), Utf8BytesMut::INLINE_CAPACITY);

  let mut_from = Utf8BytesMut::from(make_short_string());
  assert_eq!(mut_from.as_str(), "x");
  assert!(lives_inline(&mut_from, mut_from.as_bytes()));
  assert_eq!(mut_from.capacity(), Utf8BytesMut::INLINE_CAPACITY);

  let mut_box = Utf8BytesMut::from(Box::<str>::from("x"));
  assert_eq!(mut_box.as_str(), "x");
  assert!(lives_inline(&mut_box, mut_box.as_bytes()));

  let mut_cow = Utf8BytesMut::from(Cow::<str>::Owned(make_short_string()));
  assert_eq!(mut_cow.as_str(), "x");
  assert!(lives_inline(&mut_cow, mut_cow.as_bytes()));
  assert_eq!(mut_cow.capacity(), Utf8BytesMut::INLINE_CAPACITY);

  let mut_vec = Utf8BytesMut::try_from(make_short_vec()).unwrap();
  assert_eq!(mut_vec.as_str(), "x");
  assert!(lives_inline(&mut_vec, mut_vec.as_bytes()));
  assert_eq!(mut_vec.capacity(), Utf8BytesMut::INLINE_CAPACITY);

  let mut_u0_empty =
    Utf8VecMut::<packvec::typenum::U0>::try_from_string(String::with_capacity(huge_cap)).unwrap();
  assert!(mut_u0_empty.is_empty());
  assert_eq!(mut_u0_empty.capacity(), 0);

  let mut_u0_from_empty = Utf8VecMut::<packvec::typenum::U0>::from(String::with_capacity(huge_cap));
  assert!(mut_u0_from_empty.is_empty());
  assert_eq!(mut_u0_from_empty.capacity(), 0);

  // Strings exceeding `INLINE_CAPACITY` still adopt their heap allocation and spare capacity.
  let mut long_mut_s = String::with_capacity(huge_cap);
  long_mut_s.push_str(&"y".repeat(Utf8BytesMut::INLINE_CAPACITY + 1));
  let long_mut_ptr = long_mut_s.as_ptr();
  let long_mut_cap = long_mut_s.capacity();
  let adopted_mut = Utf8BytesMut::try_from_string(long_mut_s).unwrap();
  assert_eq!(adopted_mut.as_bytes().as_ptr(), long_mut_ptr);
  assert_eq!(adopted_mut.capacity(), long_mut_cap);

  // Oversized bounded `try_from_string` returns the original `String` untouched.
  let mut over_word = String::with_capacity(huge_cap);
  over_word.push_str(&"z".repeat(Utf8BytesMutN::<WORD>::INLINE_CAPACITY + 1));
  let over_ptr = over_word.as_ptr();
  let over_cap = over_word.capacity();
  let err_mut = Utf8BytesMutN::<WORD>::try_from_string(over_word).unwrap_err();
  assert_eq!(err_mut.as_ptr(), over_ptr);
  assert_eq!(err_mut.capacity(), over_cap);

  #[cfg(packvec_atomic)]
  {
    let ro_try = Utf8Bytes::try_from_string(make_short_string()).unwrap();
    assert_eq!(ro_try.as_str(), "x");
    assert!(lives_inline(&ro_try, ro_try.as_bytes()));
    assert!(ro_try.into_string().capacity() < huge_cap);

    let ro_from = Utf8Bytes::from(make_short_string());
    assert_eq!(ro_from.as_str(), "x");
    assert!(lives_inline(&ro_from, ro_from.as_bytes()));
    assert!(ro_from.into_string().capacity() < huge_cap);

    let ro_box = Utf8Bytes::from(Box::<str>::from("x"));
    assert_eq!(ro_box.as_str(), "x");
    assert!(lives_inline(&ro_box, ro_box.as_bytes()));

    let ro_cow = Utf8Bytes::from(Cow::<str>::Owned(make_short_string()));
    assert_eq!(ro_cow.as_str(), "x");
    assert!(lives_inline(&ro_cow, ro_cow.as_bytes()));

    let ro_vec = Utf8Bytes::try_from(make_short_vec()).unwrap();
    assert_eq!(ro_vec.as_str(), "x");
    assert!(lives_inline(&ro_vec, ro_vec.as_bytes()));
    assert!(ro_vec.into_string().capacity() < huge_cap);

    let ro_u0_empty = Utf8Vec::<packvec::typenum::U0>::from(String::with_capacity(huge_cap));
    assert!(ro_u0_empty.is_empty());
    assert_eq!(ro_u0_empty.into_string().capacity(), 0);

    let ro_u0_vec_empty =
      Utf8Vec::<packvec::typenum::U0>::try_from(Vec::<u8>::with_capacity(huge_cap)).unwrap();
    assert!(ro_u0_vec_empty.is_empty());
    assert_eq!(ro_u0_vec_empty.into_string().capacity(), 0);

    let non_empty_u0 = make_short_string();
    let non_empty_u0_ptr = non_empty_u0.as_ptr();
    let ro_u0_one = Utf8Vec::<packvec::typenum::U0>::from(non_empty_u0);
    assert_eq!(ro_u0_one.as_bytes().as_ptr(), non_empty_u0_ptr);

    let mut over_ro_word = String::with_capacity(huge_cap);
    over_ro_word.push_str(&"z".repeat(Utf8BytesN::<WORD>::INLINE_CAPACITY + 1));
    let over_ro_ptr = over_ro_word.as_ptr();
    let over_ro_cap = over_ro_word.capacity();
    let err_ro = Utf8BytesN::<WORD>::try_from_string(over_ro_word).unwrap_err();
    assert_eq!(err_ro.as_ptr(), over_ro_ptr);
    assert_eq!(err_ro.capacity(), over_ro_cap);
  }
}

#[test]
fn verify_budget_helper_bounds() {
  fn check<const N: usize>()
  where
    [u8; N]: packvec::AssocInlineSize,
    <[u8; N] as packvec::AssocInlineSize>::Size: InlineSize,
  {
    let a = Utf8BytesN::<N>::new();
    assert!(a.is_empty());
  }
  check::<0>();
  check::<8>();
  check::<16>();
  check::<24>();
  check::<64>();
}

const MULTIBYTE_BLOCK_13: &[u8; 13] = b"a\xc3\xa9\xe4\xb8\xad\xf0\x9f\xa6\x80\xc3\x9f-";

const fn make_ascii_64k() -> [u8; 65536] {
  let mut out = [0u8; 65536];
  let mut i = 0;
  while i < out.len() {
    out[i] = b'0' + ((i % 75) as u8);
    i += 1;
  }
  out
}

const fn make_multibyte_64k() -> [u8; 65536] {
  let mut out = [b'x'; 65536];
  let mut pos = 0;
  while pos + MULTIBYTE_BLOCK_13.len() <= out.len() {
    let mut j = 0;
    while j < MULTIBYTE_BLOCK_13.len() {
      out[pos + j] = MULTIBYTE_BLOCK_13[j];
      j += 1;
    }
    pos += MULTIBYTE_BLOCK_13.len();
  }
  out
}

static PUBLIC_ASCII_64K: [u8; 65536] = make_ascii_64k();
static PUBLIC_MULTIBYTE_64K: [u8; 65536] = make_multibyte_64k();

fn assert_public_utf8_error_eq(got: core::str::Utf8Error, expected: core::str::Utf8Error) {
  assert_eq!(got.valid_up_to(), expected.valid_up_to());
  assert_eq!(got.error_len(), expected.error_len());
  assert_eq!(got, expected);
  assert_eq!(got.to_string(), expected.to_string());
}

fn check_public_utf8_parity(bytes: &[u8]) {
  let expected = core::str::from_utf8(bytes);

  if let Some(raw) = Bytes::try_inline_from_slice(bytes) {
    match (Utf8Bytes::from_utf8(raw), expected) {
      (Ok(got), Ok(exp)) => assert_eq!(got.as_str(), exp),
      (Err(got), Err(exp)) => {
        assert_eq!(got.as_bytes(), bytes);
        assert_public_utf8_error_eq(got.utf8_error(), exp);
      }
      _ => panic!("Utf8Bytes::from_utf8 inline mismatch"),
    }
  }
  if let Some(raw) = BytesMut::try_inline_from_slice(bytes) {
    match (Utf8BytesMut::from_utf8(raw), expected) {
      (Ok(got), Ok(exp)) => assert_eq!(got.as_str(), exp),
      (Err(got), Err(exp)) => {
        assert_eq!(got.as_bytes(), bytes);
        assert_public_utf8_error_eq(got.utf8_error(), exp);
      }
      _ => panic!("Utf8BytesMut::from_utf8 inline mismatch"),
    }
  }

  if let Some(raw) = BytesN::<256>::try_inline_from_slice(bytes) {
    match (Utf8BytesN::<256>::from_utf8(raw), expected) {
      (Ok(got), Ok(exp)) => assert_eq!(got.as_str(), exp),
      (Err(got), Err(exp)) => {
        assert_eq!(got.as_bytes(), bytes);
        assert_public_utf8_error_eq(got.utf8_error(), exp);
      }
      _ => panic!("Utf8BytesN::<256>::from_utf8 mismatch"),
    }
    match (Utf8BytesN::<256>::try_from(bytes), expected) {
      (Ok(got), Ok(exp)) => assert_eq!(got.as_str(), exp),
      (Err(FromBytesError::InvalidUtf8(got)), Err(exp)) => assert_public_utf8_error_eq(got, exp),
      (got, exp) => panic!("Utf8BytesN::<256>::try_from mismatch: {got:?} vs {exp:?}"),
    }
  }
  if let Some(raw) = BytesMutN::<256>::try_inline_from_slice(bytes) {
    match (Utf8BytesMutN::<256>::from_utf8(raw), expected) {
      (Ok(got), Ok(exp)) => assert_eq!(got.as_str(), exp),
      (Err(got), Err(exp)) => {
        assert_eq!(got.as_bytes(), bytes);
        assert_public_utf8_error_eq(got.utf8_error(), exp);
      }
      _ => panic!("Utf8BytesMutN::<256>::from_utf8 mismatch"),
    }
    match (Utf8BytesMutN::<256>::try_from(bytes), expected) {
      (Ok(got), Ok(exp)) => assert_eq!(got.as_str(), exp),
      (Err(FromBytesError::InvalidUtf8(got)), Err(exp)) => assert_public_utf8_error_eq(got, exp),
      (got, exp) => panic!("Utf8BytesMutN::<256>::try_from mismatch: {got:?} vs {exp:?}"),
    }
  }

  if let Err(exp) = expected {
    if Bytes::try_copy_from_slice(bytes).is_ok() {
      match Utf8Bytes::try_from(bytes) {
        Err(FromBytesError::InvalidUtf8(got)) => assert_public_utf8_error_eq(got, exp),
        other => panic!("expected InvalidUtf8 from Utf8Bytes::try_from, got {other:?}"),
      }
    } else {
      assert!(matches!(
        Utf8Bytes::try_from(bytes),
        Err(FromBytesError::Capacity(_))
      ));
    }
    if BytesMut::try_copy_from_slice(bytes).is_ok() {
      match Utf8BytesMut::try_from(bytes) {
        Err(FromBytesError::InvalidUtf8(got)) => assert_public_utf8_error_eq(got, exp),
        other => panic!("expected InvalidUtf8 from Utf8BytesMut::try_from, got {other:?}"),
      }
    } else {
      assert!(matches!(
        Utf8BytesMut::try_from(bytes),
        Err(FromBytesError::Capacity(_))
      ));
    }
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  {
    let expected_lossy = String::from_utf8_lossy(bytes);
    match (Utf8BytesMut::from_utf8(BytesMut::from(bytes)), expected) {
      (Ok(got), Ok(exp)) => assert_eq!(got.as_str(), exp),
      (Err(got), Err(exp)) => {
        assert_eq!(got.as_bytes(), bytes);
        assert_public_utf8_error_eq(got.utf8_error(), exp);
      }
      _ => panic!("Utf8BytesMut::from_utf8 heap mismatch"),
    }
    match (Utf8BytesMut::try_from(bytes), expected) {
      (Ok(got), Ok(exp)) => assert_eq!(got.as_str(), exp),
      (Err(FromBytesError::InvalidUtf8(got)), Err(exp)) => assert_public_utf8_error_eq(got, exp),
      (got, exp) => panic!("Utf8BytesMut::try_from mismatch: {got:?} vs {exp:?}"),
    }
    let lossy_mut = Utf8BytesMut::try_from_utf8_lossy(BytesMut::from(bytes)).unwrap();
    assert_eq!(lossy_mut.as_str(), expected_lossy.as_ref());
  }

  #[cfg(packvec_atomic)]
  {
    let expected_lossy = String::from_utf8_lossy(bytes);
    match (
      Utf8Bytes::from_utf8(Bytes::copy_from_slice(bytes)),
      expected,
    ) {
      (Ok(got), Ok(exp)) => assert_eq!(got.as_str(), exp),
      (Err(got), Err(exp)) => {
        assert_eq!(got.as_bytes(), bytes);
        assert_public_utf8_error_eq(got.utf8_error(), exp);
      }
      _ => panic!("Utf8Bytes::from_utf8 heap mismatch"),
    }
    match (Utf8Bytes::try_from(bytes), expected) {
      (Ok(got), Ok(exp)) => assert_eq!(got.as_str(), exp),
      (Err(FromBytesError::InvalidUtf8(got)), Err(exp)) => assert_public_utf8_error_eq(got, exp),
      (got, exp) => panic!("Utf8Bytes::try_from mismatch: {got:?} vs {exp:?}"),
    }
    match (Utf8Bytes::try_from(bytes.to_vec()), expected) {
      (Ok(got), Ok(exp)) => assert_eq!(got.as_str(), exp),
      (Err(got), Err(exp)) => {
        assert_eq!(got.as_bytes(), bytes);
        assert_public_utf8_error_eq(got.utf8_error(), exp);
      }
      _ => panic!("Utf8Bytes::try_from(Vec<u8>) mismatch"),
    }
    let lossy = Utf8Bytes::try_from_utf8_lossy(Bytes::copy_from_slice(bytes)).unwrap();
    assert_eq!(lossy.as_str(), expected_lossy.as_ref());
  }
}

fn make_multibyte_vec(len: usize) -> Vec<u8> {
  let mut out = vec![b'x'; len];
  let mut pos = 0;
  while pos + MULTIBYTE_BLOCK_13.len() <= len {
    out[pos..pos + MULTIBYTE_BLOCK_13.len()].copy_from_slice(MULTIBYTE_BLOCK_13);
    pos += MULTIBYTE_BLOCK_13.len();
  }
  out
}

#[test]
fn utf8_validation_parity_across_sizes_simd_lanes_and_error_classes() {
  check_public_utf8_parity(b"");
  if cfg!(miri) {
    for len in [1_usize, 2, 3, 4, 7, 8, 15, 16, 23, 24, 31, 32, 63, 64] {
      check_public_utf8_parity(&PUBLIC_ASCII_64K[..len]);
      let multi = make_multibyte_vec(len);
      check_public_utf8_parity(&multi);
    }
  } else {
    for len in 1..=64 {
      check_public_utf8_parity(&PUBLIC_ASCII_64K[..len]);
      let multi = make_multibyte_vec(len);
      check_public_utf8_parity(&multi);
    }
  }
  let large_lens: &[usize] = if cfg!(miri) {
    &[128, 256]
  } else {
    &[128, 1024, 65536]
  };
  for &len in large_lens {
    check_public_utf8_parity(&PUBLIC_ASCII_64K[..len]);
    let multi = make_multibyte_vec(len);
    check_public_utf8_parity(&multi);
  }
  let static_ascii = if cfg!(miri) {
    &PUBLIC_ASCII_64K[..256]
  } else {
    &PUBLIC_ASCII_64K[..]
  };
  let static_multibyte = if cfg!(miri) {
    &PUBLIC_MULTIBYTE_64K[..MULTIBYTE_BLOCK_13.len() * 19]
  } else {
    &PUBLIC_MULTIBYTE_64K[..]
  };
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

  // Multibyte characters straddling 16B, 32B, and 64B SIMD lanes (valid + broken mid-character).
  let boundaries: &[usize] = if cfg!(miri) {
    &[16, 64]
  } else {
    &[16, 32, 64, 128]
  };
  for &boundary in boundaries {
    for ch in ["é", "中", "🦀"] {
      let encoded = ch.as_bytes();
      for delta in 0..=encoded.len() {
        let start = boundary - delta;
        let mut buf = vec![b'a'; boundary + 64];
        buf[start..start + encoded.len()].copy_from_slice(encoded);
        check_public_utf8_parity(&buf);

        for i in 0..encoded.len() {
          let mut broken = buf.clone();
          broken[start + i] = if i == 0 { 0x80 } else { b'!' };
          check_public_utf8_parity(&broken);
        }
      }
    }
  }

  // Error classes across inline, SIMD lane boundaries, 128B, 1 KiB, and 64 KiB payloads.
  let bad_sequences: &[&[u8]] = &[
    &[0xC3],
    &[0xE4, 0xB8],
    &[0xF0, 0x9F, 0xA6],
    &[0xC0, 0x80],
    &[0xC1, 0xBF],
    &[0xE0, 0x80, 0x80],
    &[0xE0, 0x9F, 0xBF],
    &[0xF0, 0x80, 0x80, 0x80],
    &[0xF0, 0x8F, 0xBF, 0xBF],
    &[0xED, 0xA0, 0x80],
    &[0xED, 0xBF, 0xBF],
    &[0xF4, 0x90, 0x80, 0x80],
    &[0xF5, 0x80, 0x80, 0x80],
    &[0xFF],
    &[0x80],
    &[0xBF],
    &[0xC3, 0x20],
    &[0xE4, 0xB8, 0x7F],
    &[0xF0, 0x9F, 0x20, 0x80],
  ];
  let offsets: &[usize] = if cfg!(miri) {
    &[0, 15, 16, 32, 63, 64]
  } else {
    &[0, 15, 16, 31, 32, 63, 64, 127]
  };
  for seq in bad_sequences {
    for &offset in offsets {
      let mut eof_buf = vec![b'a'; offset + seq.len()];
      eof_buf[offset..].copy_from_slice(seq);
      check_public_utf8_parity(&eof_buf);

      let mut mid_buf = vec![b'a'; (offset + seq.len() + 32).max(128)];
      mid_buf[offset..offset + seq.len()].copy_from_slice(seq);
      check_public_utf8_parity(&mid_buf);
    }
  }

  let large_malformed: &[(usize, usize, &[u8])] = if cfg!(miri) {
    &[
      (256_usize, 63_usize, &[0xED_u8, 0xA0, 0x80][..]),
      (256, 253, &[0xF0, 0x9F, 0xA6]),
      (256, 0, &[0xC0, 0x80]),
      (256, 254, &[0xE4, 0xB8]),
    ]
  } else {
    &[
      (1024_usize, 63_usize, &[0xED_u8, 0xA0, 0x80][..]),
      (1024, 1021, &[0xF0, 0x9F, 0xA6]),
      (65536, 63, &[0xC0, 0x80]),
      (65536, 65534, &[0xE4, 0xB8]),
    ]
  };
  for &(len, offset, bad) in large_malformed {
    let mut large = PUBLIC_ASCII_64K[..len].to_vec();
    large[offset..offset + bad.len()].copy_from_slice(bad);
    check_public_utf8_parity(&large);
  }
}
