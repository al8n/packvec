//! The `proptest` integration. Each handle's strategy draws bytes at lengths in its range, cut at the
//! most that the handle holds, and `any` draws lengths that cross the inline capacity, at the
//! default budget, at the one-word, two-word, zero and a wide budget, and as `LocalVec`. Values
//! shrink as a vector of their bytes shrinks.

#![cfg(feature = "proptest")]

use core::ops::RangeInclusive;
#[cfg(any(feature = "std", feature = "alloc"))]
use packvec::LocalVec;
use packvec::proptest::{bytes, bytes_mut, utf8_bytes, utf8_bytes_mut};
use packvec::{
  AssocInlineSize, Bytes, BytesMut, BytesMutN, BytesN, Utf8Bytes, Utf8BytesMut, Utf8BytesMutN,
  Utf8BytesN,
};
#[cfg(packvec_atomic)]
use packvec::{SharedSize, proptest::local_bytes};
use proptest::{
  arbitrary::{Arbitrary, any},
  strategy::{Strategy, ValueTree},
  test_runner::{Config, TestRunner},
};

// A machine word: the budgets whose class depends on the target's width are written in words.
const WORD: usize = size_of::<usize>();

// The values that each check draws.
const DRAWS: usize = if cfg!(miri) { 32 } else { 512 };

// The bytes of each value that `strategy` draws from a runner with a fixed seed, so that every run
// draws the same values.
fn draw<S: Strategy>(strategy: &S, bytes: impl Fn(&S::Value) -> &[u8]) -> Vec<Vec<u8>> {
  let mut runner = TestRunner::deterministic();
  (0..DRAWS)
    .map(|_| bytes(&strategy.new_tree(&mut runner).unwrap().current()).to_vec())
    .collect()
}

// The values of `any::<T>()` hold at most `limit` bytes, and some hold at most `inline` where that
// is not zero; where the handle holds more than `inline`, others hold more.
fn arbitrary<T: Arbitrary>(inline: usize, limit: usize, bytes: fn(&T) -> &[u8]) {
  let values = draw(&any::<T>(), bytes);
  assert!(values.iter().all(|value| value.len() <= limit));
  assert!(inline == 0 || values.iter().any(|value| value.len() <= inline));
  assert_eq!(
    values.iter().any(|value| value.len() > inline),
    limit > inline
  );
}

// The values of `strategy` hold as many bytes as `lengths` allows, and outside Miri, which draws
// fewer, both of its ends occur.
fn ranged<S: Strategy>(
  strategy: &S,
  lengths: RangeInclusive<usize>,
  bytes: fn(&S::Value) -> &[u8],
) {
  let values = draw(strategy, bytes);
  assert!(values.iter().all(|value| lengths.contains(&value.len())));
  if !cfg!(miri) {
    assert!(values.iter().any(|value| value.len() == *lengths.start()));
    assert!(values.iter().any(|value| value.len() == *lengths.end()));
  }
}

// A value of `strategy` that takes every simplification ends at zero bytes, as many as the shortest
// length of its range, and no simplification makes it longer.
fn shrinks<S: Strategy>(strategy: &S, shortest: usize, bytes: fn(&S::Value) -> &[u8]) {
  let mut runner = TestRunner::deterministic();
  let mut tree = strategy.new_tree(&mut runner).unwrap();
  let mut len = bytes(&tree.current()).len();
  while tree.simplify() {
    let simpler = bytes(&tree.current()).len();
    assert!(simpler <= len);
    len = simpler;
  }
  assert_eq!(bytes(&tree.current()), vec![0; shortest]);
}

// The vectors and buffers of a budget. Whether it holds bytes past its inline capacity is whether
// its copying constructor takes them.
macro_rules! budget {
  ($name:ident, $bytes:expr) => {
    mod $name {
      use super::*;

      type Budget = <[u8; $bytes] as AssocInlineSize>::Size;
      type Vector = BytesN<{ $bytes }>;
      type Buffer = BytesMutN<{ $bytes }>;

      #[test]
      fn vectors() {
        let inline = Vector::INLINE_CAPACITY;
        let limit = match Vector::try_copy_from_slice(&[0; 1024]) {
          Ok(_) => 1024,
          Err(error) => error.available(),
        };
        arbitrary::<Vector>(inline, limit, Vector::as_slice);
        // A range past the most that the vector takes is cut at it.
        let lengths = limit.min(10)..=limit.min(19);
        ranged(&bytes::<Budget>(10..20), lengths, Vector::as_slice);
        shrinks(&bytes::<Budget>(5..50), limit.min(5), Vector::as_slice);
        shrinks(&any::<Vector>(), 0, Vector::as_slice);
      }

      #[test]
      fn buffers() {
        let inline = Buffer::INLINE_CAPACITY;
        let limit = if Buffer::try_copy_from_slice(&[0; 1024]).is_ok() {
          1024
        } else {
          inline
        };
        arbitrary::<Buffer>(inline, limit, Buffer::as_slice);
        let lengths = limit.min(10)..=limit.min(19);
        ranged(&bytes_mut::<Budget>(10..20), lengths, Buffer::as_slice);
        shrinks(&bytes_mut::<Budget>(5..50), limit.min(5), Buffer::as_slice);
        shrinks(&any::<Buffer>(), 0, Buffer::as_slice);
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
  let shared = cfg!(packvec_atomic);
  let grows = cfg!(any(feature = "std", feature = "alloc"));
  let inline = Bytes::INLINE_CAPACITY;
  let vectors = draw(&any::<Bytes>(), Bytes::as_slice);
  let buffers = draw(&any::<BytesMut>(), BytesMut::as_slice);
  assert_eq!(vectors.iter().any(|value| value.len() > inline), shared);
  assert_eq!(buffers.iter().any(|value| value.len() > inline), grows);
}

#[test]
fn a_wide_budget_draws_past_the_default_size_range() {
  // Twice the inline capacity of 256 bytes is past the default range of 100.
  let grows = cfg!(any(feature = "std", feature = "alloc"));
  let inline = BytesMutN::<256>::INLINE_CAPACITY;
  let values = draw(&any::<BytesMutN<256>>(), BytesMutN::<256>::as_slice);
  let longest = values.iter().map(Vec::len).max().unwrap();
  assert!(longest > 100);
  assert_eq!(longest > inline, grows);
}

#[test]
fn an_empty_or_reversed_range_panics_before_any_draw() {
  use std::panic::catch_unwind;

  for (start, end) in [(1_usize, 0_usize), (5, 5)] {
    assert!(catch_unwind(|| bytes::<packvec::DefaultSize>(start..end)).is_err());
    assert!(catch_unwind(|| bytes_mut::<packvec::DefaultSize>(start..end)).is_err());
    #[cfg(packvec_atomic)]
    assert!(catch_unwind(|| local_bytes::<packvec::DefaultSize>(start..end)).is_err());
  }
}

proptest::proptest! {
  #![proptest_config(Config::with_cases(if cfg!(miri) { 4 } else { 64 }))]

  #[test]
  fn values_copy(value in any::<Bytes>()) {
    proptest::prop_assert_eq!(Bytes::try_copy_from_slice(&value).unwrap(), value);
  }

  #[test]
  fn values_extend(mut buffer in any::<BytesMut>(), tail in bytes_mut::<packvec::DefaultSize>(0..8)) {
    let len = buffer.len();
    if buffer.try_extend_from_slice(&tail).is_ok() {
      proptest::prop_assert_eq!(&buffer[len..], &tail[..]);
    }
  }
}

// `collection::vec` reserves a shrink tree of a byte for each byte of the length that it draws, so
// the strategies cut a length at `isize::MAX` over the tree's size, 715,827,882 bytes on a 32-bit
// target. A buffer that grows, and a vector or a `LocalVec` with shared storage, hold more, and their
// strategies stop at that length before they draw any byte.
#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn lengths_stop_where_the_shrink_trees_fit() {
  use proptest::arbitrary::StrategyFor;

  let tree = size_of::<<StrategyFor<u8> as Strategy>::Tree>();
  let trees = isize::MAX as usize / tree;
  assert!(trees * tree <= isize::MAX as usize);
  assert!((trees + 1) * tree > isize::MAX as usize);
  if cfg!(target_pointer_width = "32") {
    assert_eq!(trees, 715_827_882);
  }
  let cut = format!("size: SizeRange({}..{})", trees, trees + 1);
  let past = usize::MAX - 1..=usize::MAX - 1;
  let strategy = bytes_mut::<packvec::DefaultSize>(past.clone());
  assert!(format!("{strategy:?}").contains(&cut));
  #[cfg(packvec_atomic)]
  {
    let strategy = local_bytes::<packvec::DefaultSize>(past.clone());
    assert!(format!("{strategy:?}").contains(&cut));
    let strategy = bytes::<packvec::DefaultSize>(past);
    assert!(format!("{strategy:?}").contains(&cut));
  }
}

#[cfg(packvec_atomic)]
fn local<S: SharedSize>()
where
  LocalVec<u8, S>: Arbitrary,
{
  arbitrary::<LocalVec<u8, S>>(0, 1024, LocalVec::<u8, S>::as_slice);
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn local_vectors() {
  #[cfg(packvec_atomic)]
  {
    local::<packvec::DefaultSize>();
    local::<packvec::typenum::U0>();
    local::<packvec::typenum::U64>();
    type Wide = packvec::typenum::U64;
    ranged(
      &local_bytes::<Wide>(10..20),
      10..=19,
      LocalVec::<u8, Wide>::as_slice,
    );
    shrinks(
      &local_bytes::<Wide>(5..50),
      5,
      LocalVec::<u8, Wide>::as_slice,
    );
  }
  let value = LocalVec::<u8>::from_rc(std::rc::Rc::from(&b"\x01\x02\x03"[..]));
  assert_eq!(format!("{value:?}"), "[1, 2, 3]");
}

fn arbitrary_utf8<T: Arbitrary>(inline: usize, limit: usize, as_str: fn(&T) -> &str) {
  let values = draw(&any::<T>(), |v| as_str(v).as_bytes());
  assert!(
    values
      .iter()
      .all(|v| core::str::from_utf8(v).is_ok() && v.len() <= limit)
  );
  assert!(inline == 0 || values.iter().any(|v| v.len() <= inline));
  assert_eq!(values.iter().any(|v| v.len() > inline), limit > inline);
}

fn shrinks_utf8<S: Strategy>(
  strategy: &S,
  min_chars: usize,
  max_bytes: usize,
  as_str: fn(&S::Value) -> &str,
) {
  let mut runner = TestRunner::deterministic();
  let mut tree = strategy.new_tree(&mut runner).unwrap();
  while tree.simplify() {
    let current = tree.current();
    let s = as_str(&current);
    assert!(core::str::from_utf8(s.as_bytes()).is_ok());
    assert!(s.len() <= max_bytes);
  }
  let current = tree.current();
  let final_str = as_str(&current);
  assert!(core::str::from_utf8(final_str.as_bytes()).is_ok());
  assert!(final_str.chars().count() <= min_chars);
}

macro_rules! utf8_budget {
  ($name:ident, $bytes:expr) => {
    mod $name {
      use super::*;

      type Budget = <[u8; $bytes] as AssocInlineSize>::Size;
      type Vector = Utf8BytesN<{ $bytes }>;
      type Buffer = Utf8BytesMutN<{ $bytes }>;

      #[test]
      fn vectors() {
        let inline = Vector::INLINE_CAPACITY;
        let limit = match Vector::try_copy_from_str(&"a".repeat(1024)) {
          Ok(_) => 1024,
          Err(error) => error.available(),
        };
        arbitrary_utf8::<Vector>(inline, limit, Vector::as_str);
        shrinks_utf8(
          &utf8_bytes::<Budget>(5..50),
          limit.min(5),
          limit,
          Vector::as_str,
        );
        shrinks_utf8(&any::<Vector>(), 0, limit, Vector::as_str);
      }

      #[test]
      fn buffers() {
        let inline = Buffer::INLINE_CAPACITY;
        let limit = if Buffer::try_copy_from_str(&"a".repeat(1024)).is_ok() {
          1024
        } else {
          inline
        };
        arbitrary_utf8::<Buffer>(inline, limit, Buffer::as_str);
        shrinks_utf8(
          &utf8_bytes_mut::<Budget>(5..50),
          limit.min(5),
          limit,
          Buffer::as_str,
        );
        shrinks_utf8(&any::<Buffer>(), 0, limit, Buffer::as_str);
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
fn utf8_empty_or_reversed_range_panics_before_any_draw() {
  use std::panic::catch_unwind;

  for (start, end) in [(1_usize, 0_usize), (5, 5)] {
    assert!(catch_unwind(|| utf8_bytes::<packvec::DefaultSize>(start..end)).is_err());
    assert!(catch_unwind(|| utf8_bytes_mut::<packvec::DefaultSize>(start..end)).is_err());
  }
}

proptest::proptest! {
  #![proptest_config(Config::with_cases(if cfg!(miri) { 4 } else { 64 }))]

  #[test]
  fn utf8_values_copy_and_push(
    value in any::<Utf8Bytes>(),
    mut buf in any::<Utf8BytesMut>(),
    tail in utf8_bytes_mut::<packvec::DefaultSize>(0..8),
  ) {
    proptest::prop_assert_eq!(Utf8Bytes::try_copy_from_str(&value).unwrap(), value);
    let before = buf.as_str().to_owned();
    if buf.try_push_str(&tail).is_ok() {
      let expected = format!("{before}{tail}");
      proptest::prop_assert_eq!(buf.as_str(), expected.as_str());
    } else {
      proptest::prop_assert_eq!(buf.as_str(), before.as_str());
    }
  }
}
