//! `SharedSize`: the budgets on which a copy of borrowed input takes shared storage at any length.

use core::marker::PhantomData;
use packvec::{AssocInlineSize, InlineSize, SharedSize, TryPutError, Utf8Vec, Vec};
use std::{panic::catch_unwind, vec::Vec as StdVec};

// The type-level budget of `N` bytes.
type Budget<const N: usize> = <[u8; N] as AssocInlineSize>::Size;

// A machine word: the budgets whose class depends on the target's width are written in words.
const WORD: usize = size_of::<usize>();

// A length that no inline capacity reaches, for slices of zero-sized elements, which cost nothing.
const FAR: usize = 100_000;

// Bytes that do not repeat at any power of two, so that a misplaced window cannot read back equal.
fn bytes(len: usize) -> StdVec<u8> {
  (0..len).map(|index| (index % 251) as u8).collect()
}

// Text of at least `len` bytes, with characters of each encoded width.
fn text(len: usize) -> String {
  let mut text = String::new();
  while text.len() < len {
    text.push_str("plain, héllo wörld, ✓ 日本語, 😀. ");
  }
  text
}

// Every constructor the trait promises, at the lengths around the inline capacity and far past it.
#[cfg(packvec_atomic)]
fn reads_back<S: SharedSize>() {
  let capacity = Vec::<u8, S>::INLINE_CAPACITY;
  for len in [0, capacity, capacity + 1, capacity + 4096] {
    let source = bytes(len);
    let copied = Vec::<u8, S>::copy_from_slice(&source);
    assert_eq!(copied.len(), len);
    assert_eq!(copied.as_slice(), source.as_slice());
    let tried = Vec::<u8, S>::try_copy_from_slice(&source).unwrap();
    assert_eq!(tried.as_slice(), source.as_slice());
    let aliased = Vec::<u8, S>::from_slice(&source);
    assert_eq!(aliased.as_slice(), source.as_slice());
  }

  let capacity = Vec::<u32, S>::INLINE_CAPACITY;
  for len in [0, capacity, capacity + 1, capacity + 1024] {
    let source: StdVec<u32> = (0..len as u32)
      .map(|index| index.wrapping_mul(2_654_435_761))
      .collect();
    let copied = Vec::<u32, S>::copy_from_slice(&source);
    assert_eq!(copied.as_slice(), source.as_slice());
    let tried = Vec::<u32, S>::try_copy_from_slice(&source).unwrap();
    assert_eq!(tried.as_slice(), source.as_slice());
  }
}

#[cfg(packvec_atomic)]
fn utf8_reads_back<S: SharedSize>() {
  let capacity = Vec::<u8, S>::INLINE_CAPACITY;
  for len in [0, capacity, capacity + 1, capacity + 4096] {
    let source = text(len);
    let copied = Utf8Vec::<S>::copy_from_str(&source);
    assert_eq!(copied.as_str(), source.as_str());
    let tried = Utf8Vec::<S>::try_copy_from_str(&source).unwrap();
    assert_eq!(tried.as_str(), source.as_str());
  }
}

// Each budget below implements `SharedSize` where the build has shared ownership. They cover the
// layouts of an external handle: three words, the compact limit of four, the first sparse size, the
// limit of the one-byte cursor at 128 and the first size past it, and the largest handle.
macro_rules! shared_budgets {
  ($($name:ident: $budget:ty),+ $(,)?) => {
    $(
      #[cfg(packvec_atomic)]
      #[test]
      fn $name() {
        reads_back::<$budget>();
        utf8_reads_back::<$budget>();
      }
    )+
  };
}

shared_budgets! {
  zero: Budget<0>,
  default_budget: packvec::DefaultSize,
  three_words: Budget<{ 3 * WORD }>,
  four_words: Budget<{ 4 * WORD }>,
  five_words: Budget<{ 5 * WORD }>,
  bytes_32: Budget<32>,
  bytes_40: Budget<40>,
  bytes_64: Budget<64>,
  bytes_128: Budget<128>,
  bytes_136: Budget<136>,
  bytes_1024: Budget<1024>,
  largest: Budget<{ packvec::MAX_HANDLE_BYTES }>,
}

// Whether a budget implements `SharedSize`. The inherent constant applies only where the bound
// holds, and the trait's default stands where it does not.
#[allow(dead_code, reason = "the struct is named in types and never built")]
struct Probe<S>(PhantomData<S>);

trait NotShared {
  const SHARED: bool = false;
}

impl<S> NotShared for Probe<S> {}

#[allow(
  dead_code,
  reason = "no budget implements the trait without shared ownership"
)]
impl<S: SharedSize> Probe<S> {
  const SHARED: bool = true;
}

// Whether a copy of a slice of zero-sized elements, longer than any inline capacity, succeeds. Only
// shared storage holds it: a two-word vector holds nonzero-sized elements alone.
fn long_zero_sized_copy_succeeds<S: InlineSize>() -> bool {
  Vec::<(), S>::try_copy_from_slice(&[(); FAR]).is_ok()
}

fn assert_class(name: &str, shared: bool, copies: bool, expected: bool) {
  assert_eq!(shared, expected, "{name} implements SharedSize");
  assert_eq!(copies, expected, "{name} takes a long copy");
}

macro_rules! classify {
  ($($budget:ty => $expected:expr),+ $(,)?) => {
    $(
      assert_class(
        stringify!($budget),
        Probe::<$budget>::SHARED,
        long_zero_sized_copy_succeeds::<$budget>(),
        $expected,
      );
    )+
  };
}

#[test]
fn a_budget_is_shared_when_its_handle_holds_three_words_and_shared_ownership_exists() {
  // Shared ownership is `packvec_atomic`: `alloc` or `std`, and atomics or `extra-platforms`.
  const OWNERSHIP: bool = cfg!(packvec_atomic);
  classify! {
    Budget<WORD> => false,
    Budget<{ 2 * WORD }> => false,
    Budget<{ 3 * WORD }> => OWNERSHIP,
    Budget<{ 4 * WORD }> => OWNERSHIP,
    Budget<0> => OWNERSHIP,
    packvec::DefaultSize => OWNERSHIP,
    Budget<128> => OWNERSHIP,
    Budget<{ packvec::MAX_HANDLE_BYTES }> => OWNERSHIP,
  }
}

// A one-word handle stores inline only, and a two-word handle holds nonzero-sized elements up to a
// limit, so a long slice of zero-sized elements is refused by both, in every build.
fn refuses_long_copies<S: InlineSize>() {
  let capacity = Vec::<(), S>::INLINE_CAPACITY;
  let source = [(); FAR];
  assert_eq!(
    Vec::<(), S>::try_copy_from_slice(&source).err(),
    Some(TryPutError {
      requested: FAR,
      available: capacity
    })
  );
  assert!(catch_unwind(|| Vec::<(), S>::copy_from_slice(&source)).is_err());
}

#[test]
fn one_and_two_word_budgets_refuse_a_long_copy() {
  refuses_long_copies::<Budget<WORD>>();
  refuses_long_copies::<Budget<{ 2 * WORD }>>();
}

#[test]
fn a_one_word_budget_refuses_every_copy_past_its_inline_capacity() {
  type One = Budget<WORD>;
  let capacity = Vec::<u8, One>::INLINE_CAPACITY;
  for len in [capacity + 1, capacity + 4096] {
    let source = bytes(len);
    assert_eq!(
      Vec::<u8, One>::try_copy_from_slice(&source).err(),
      Some(TryPutError {
        requested: len,
        available: capacity
      })
    );
    assert!(catch_unwind(|| Vec::<u8, One>::copy_from_slice(&source)).is_err());

    let string = text(len);
    assert!(Utf8Vec::<One>::try_copy_from_str(&string).is_err());
    assert!(catch_unwind(|| Utf8Vec::<One>::copy_from_str(&string)).is_err());
  }
  let inline = bytes(capacity);
  assert_eq!(
    Vec::<u8, One>::copy_from_slice(&inline).as_slice(),
    inline.as_slice()
  );
}

// The vector that a two-word handle holds has 15 bits of length on a 32-bit target, which a copy
// can pass: the limit that keeps the budget out of `SharedSize` is real. A 64-bit target's limit,
// 2,147,483,647 elements, is past what a test can allocate.
#[cfg(all(packvec_atomic, target_pointer_width = "32"))]
#[test]
fn a_two_word_budget_refuses_a_vector_past_its_length_limit() {
  type Two = Budget<{ 2 * WORD }>;
  let source = bytes(32_768);
  let error = Vec::<u8, Two>::try_copy_from_slice(&source).unwrap_err();
  assert_eq!(error.requested, 32_768);
  assert!(error.available <= 32_767);
  assert!(catch_unwind(|| Vec::<u8, Two>::copy_from_slice(&source)).is_err());
}
