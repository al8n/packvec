//! The `quickcheck` integration. Each handle generates its bytes as smol-bytes does, at lengths that
//! cross its inline capacity, at the default budget, at the one-word, two-word, zero and a wide
//! budget, and as `LocalVec`, and shrinks as the vector of its bytes shrinks.

#![cfg(feature = "quickcheck")]

use packvec::{
  Bytes, BytesMut, BytesMutN, BytesN, Utf8Bytes, Utf8BytesMut, Utf8BytesMutN, Utf8BytesN,
};
#[cfg(any(feature = "std", feature = "alloc"))]
use packvec::{InlineSize, LocalVec};
use quickcheck::{Arbitrary, Gen, QuickCheck};

// A machine word: the budgets whose class depends on the target's width are written in words.
const WORD: usize = size_of::<usize>();

// The values that each check draws.
const DRAWS: usize = if cfg!(miri) { 48 } else { 512 };

// A generator of quickcheck's default size, with a seed, so that every run draws the same values.
fn seeded() -> Gen {
  Gen::from_size_and_seed(100, 0x5eed_0001)
}

// The values of `T` hold at most `limit` bytes, and some hold at most `inline` where that is not
// zero; where the handle holds more than `inline`, others hold more. Each shrinks to the handles of
// the vectors that its bytes shrink to.
fn generates<T: Arbitrary>(inline: usize, limit: usize, bytes: fn(&T) -> &[u8]) {
  let mut g = seeded();
  let (mut inline_windows, mut heap_windows) = (0, 0);
  for draw in 0..DRAWS {
    let value = T::arbitrary(&mut g);
    let len = bytes(&value).len();
    assert!(len <= limit);
    if len <= inline {
      inline_windows += 1;
    } else {
      heap_windows += 1;
    }
    if draw < 8 {
      let expected: Vec<Vec<u8>> = bytes(&value).to_vec().shrink().take(32).collect();
      let shrunk: Vec<Vec<u8>> = value
        .shrink()
        .take(32)
        .map(|value| bytes(&value).to_vec())
        .collect();
      assert_eq!(shrunk, expected);
    }
  }
  assert!(inline_windows > 0 || inline == 0);
  assert_eq!(heap_windows > 0, limit > inline);
}

// The vectors and buffers of a budget. Whether it holds bytes past its inline capacity is whether
// its copying constructor takes them.
macro_rules! budget {
  ($name:ident, $bytes:expr) => {
    mod $name {
      use super::*;

      #[test]
      fn vectors() {
        type Vector = BytesN<{ $bytes }>;
        let inline = Vector::INLINE_CAPACITY;
        let limit = match Vector::try_copy_from_slice(&[0; 1024]) {
          Ok(_) => 1024,
          Err(error) => error.available(),
        };
        generates::<Vector>(inline, limit, Vector::as_slice);
      }

      #[test]
      fn buffers() {
        type Buffer = BytesMutN<{ $bytes }>;
        let inline = Buffer::INLINE_CAPACITY;
        let limit = if Buffer::try_copy_from_slice(&[0; 1024]).is_ok() {
          1024
        } else {
          inline
        };
        generates::<Buffer>(inline, limit, Buffer::as_slice);
      }
    }
  };
}

budget!(default_budget, 4 * WORD);
budget!(one_word, WORD);
budget!(two_words, 2 * WORD);
budget!(zero, 0);
budget!(wide, 64);

#[test]
fn heap_windows_take_shared_ownership_or_growth() {
  let mut g = seeded();
  let shared = cfg!(packvec_atomic);
  let grows = cfg!(any(feature = "std", feature = "alloc"));
  let vectors: Vec<Bytes> = (0..DRAWS).map(|_| Bytes::arbitrary(&mut g)).collect();
  let buffers: Vec<BytesMut> = (0..DRAWS).map(|_| BytesMut::arbitrary(&mut g)).collect();
  let inline = Bytes::INLINE_CAPACITY;
  assert_eq!(vectors.iter().any(|value| value.len() > inline), shared);
  assert_eq!(buffers.iter().any(|value| value.len() > inline), grows);
}

#[test]
fn a_wide_budget_draws_past_the_generator_size() {
  // Twice the inline capacity of 256 bytes is past the generator's size of 100.
  let mut g = seeded();
  let grows = cfg!(any(feature = "std", feature = "alloc"));
  let longest = (0..DRAWS)
    .map(|_| BytesMutN::<256>::arbitrary(&mut g).len())
    .max()
    .unwrap();
  assert!(longest > 100);
  assert_eq!(longest > BytesMutN::<256>::INLINE_CAPACITY, grows);
}

#[test]
fn the_generator_size_scales_the_length() {
  // At size 1, a budget of 8192 bytes, 8188 of them inline, takes its lengths below
  // 2 * 8189 / 100 = 163, the hundredth of the 16,378 that it reaches at the default size.
  let inline = BytesMutN::<8192>::INLINE_CAPACITY;
  let mut g = Gen::from_size_and_seed(1, 0x5eed_0002);
  for _ in 0..DRAWS {
    assert!(BytesMutN::<8192>::arbitrary(&mut g).len() < 2 * (inline + 1) / 100);
  }
  // At size 1 the default budget takes no byte, as quickcheck's vectors do.
  let mut g = Gen::from_size_and_seed(1, 0x5eed_0003);
  for _ in 0..DRAWS {
    assert!(Bytes::arbitrary(&mut g).is_empty());
  }
}

#[test]
fn a_window_past_the_copy_limit_shrinks_to_its_own_prefixes_and_suffixes() {
  // Without shared ownership a zero budget copies no byte, and a static window of two bytes still
  // shrinks to each of them.
  let value = BytesN::<0>::try_from_static(&b"ab"[..]).unwrap();
  let shrunk: Vec<Vec<u8>> = value.shrink().map(|value| value.to_vec()).collect();
  assert!(shrunk.contains(&b"a".to_vec()));
  assert!(shrunk.contains(&b"b".to_vec()));
}

#[test]
fn properties_take_the_handles() {
  fn copies(value: Bytes) -> bool {
    Bytes::try_copy_from_slice(&value).is_ok_and(|copy| copy == value)
  }
  fn shrinks(value: BytesMut) -> bool {
    value.shrink().all(|shrunk| shrunk.len() <= value.len())
  }
  let tests = if cfg!(miri) { 8 } else { 100 };
  QuickCheck::new()
    .rng(seeded())
    .tests(tests)
    .quickcheck(copies as fn(Bytes) -> bool);
  QuickCheck::new()
    .rng(seeded())
    .tests(tests)
    .quickcheck(shrinks as fn(BytesMut) -> bool);
}

#[cfg(any(feature = "std", feature = "alloc"))]
fn local<S: InlineSize>()
where
  LocalVec<u8, S>: Arbitrary,
{
  generates::<LocalVec<u8, S>>(0, 1024, LocalVec::<u8, S>::as_slice);
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn local_vectors() {
  local::<packvec::DefaultSize>();
  local::<packvec::typenum::U0>();
  local::<packvec::typenum::U64>();
}

fn generates_utf8<T: Arbitrary>(inline: usize, limit: usize, as_str: fn(&T) -> &str) {
  let mut g = seeded();
  let (mut inline_windows, mut heap_windows) = (0, 0);
  for draw in 0..DRAWS {
    let value = T::arbitrary(&mut g);
    let text = as_str(&value);
    assert!(core::str::from_utf8(text.as_bytes()).is_ok());
    assert!(text.len() <= limit);
    if text.len() <= inline {
      inline_windows += 1;
    } else {
      heap_windows += 1;
    }
    if draw < 8 {
      for shrunk in value.shrink().take(16) {
        let s = as_str(&shrunk);
        assert!(core::str::from_utf8(s.as_bytes()).is_ok());
        assert!(s.len() <= limit);
      }
    }
  }
  assert!(inline_windows > 0 || inline == 0);
  assert_eq!(heap_windows > 0, limit > inline);
}

macro_rules! utf8_budget {
  ($name:ident, $bytes:expr) => {
    mod $name {
      use super::*;

      #[test]
      fn vectors() {
        type Vector = Utf8BytesN<{ $bytes }>;
        let inline = Vector::INLINE_CAPACITY;
        let limit = match Vector::try_copy_from_str(&"a".repeat(1024)) {
          Ok(_) => 1024,
          Err(error) => error.available(),
        };
        generates_utf8::<Vector>(inline, limit, Vector::as_str);
      }

      #[test]
      fn buffers() {
        type Buffer = Utf8BytesMutN<{ $bytes }>;
        let inline = Buffer::INLINE_CAPACITY;
        let limit = if Buffer::try_copy_from_str(&"a".repeat(1024)).is_ok() {
          1024
        } else {
          inline
        };
        generates_utf8::<Buffer>(inline, limit, Buffer::as_str);
      }
    }
  };
}

utf8_budget!(utf8_default_budget, 4 * WORD);
utf8_budget!(utf8_one_word, WORD);
utf8_budget!(utf8_two_words, 2 * WORD);
utf8_budget!(utf8_zero, 0);
utf8_budget!(utf8_wide, 64);

#[test]
fn utf8_static_window_shrinks_along_char_boundaries() {
  let value = Utf8BytesN::<0>::try_from_static("aé🦀").unwrap();
  let shrunk: Vec<String> = value.shrink().map(|v| v.as_str().to_owned()).collect();
  assert!(
    shrunk
      .iter()
      .all(|s| core::str::from_utf8(s.as_bytes()).is_ok())
  );
  assert!(shrunk.iter().any(|s| s == "a" || s == "aé"));
  assert!(shrunk.iter().any(|s| s == "é🦀" || s == "🦀"));
}

#[test]
fn utf8_properties_take_the_handles() {
  fn copies(value: Utf8Bytes) -> bool {
    Utf8Bytes::try_copy_from_str(&value).is_ok_and(|copy| copy == value)
  }
  fn shrinks(value: Utf8BytesMut) -> bool {
    value.shrink().all(|shrunk| shrunk.len() <= value.len())
  }
  let tests = if cfg!(miri) { 8 } else { 100 };
  QuickCheck::new()
    .rng(seeded())
    .tests(tests)
    .quickcheck(copies as fn(Utf8Bytes) -> bool);
  QuickCheck::new()
    .rng(seeded())
    .tests(tests)
    .quickcheck(shrinks as fn(Utf8BytesMut) -> bool);
}
