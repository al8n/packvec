//! Strategies for the byte and UTF-8 handles, and their `proptest::arbitrary::Arbitrary`.
//!
//! [`fn@bytes`], [`bytes_mut`], [`utf8_bytes`], and [`utf8_bytes_mut`], plus `local_bytes` with
//! `alloc` or `std`, make handles with lengths in a range, each end of which they cut at the most
//! that the handle holds, and at the generator's own limit: `collection::vec` reserves a shrink
//! tree for each byte or char of the length that it draws, so a length is at most `isize::MAX`
//! over the size of that tree, three bytes for `u8` in proptest 1.11 and 1.12, which on a 32-bit
//! target is 715,827,882. `any::<T>()` takes its lengths from proptest's default size range for
//! collections, `0..100` unless it is configured, widened to twice the inline capacity of the
//! budget, so that both inline and heap windows occur. Every byte strategy shrinks a value as a
//! vector of its bytes shrinks: toward fewer bytes, and toward smaller ones; UTF-8 strategies
//! shrink as a vector of `char`s truncated to the budget's byte limit.
//!
//! The feature builds proptest with its `std` feature, and turns on neither `std` nor `alloc` of
//! this crate. proptest seeds from `getrandom`, which on wasm32-unknown-unknown needs a backend that
//! the application selects.

// proptest is built with its `std` feature, which links the standard library in every build.
#[cfg(not(feature = "std"))]
extern crate std;

use crate::{InlineSize, Utf8Vec, Utf8VecMut, Vec, VecMut, WritableSize};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::{
  LocalVec,
  layout::{class, local::MAX_RC_BYTES},
};
use core::fmt;
use proptest::{
  arbitrary::{Arbitrary, StrategyFor, any},
  collection::{self, SizeRange, VecStrategy},
  strategy::{Map, NewTree, Strategy, ValueTree},
  test_runner::TestRunner,
};
#[cfg(any(feature = "std", feature = "alloc"))]
use std::rc::Rc;
use std::{string::String, vec::Vec as StdVec};

macro_rules! opaque_strategy {
  (
    $(#[$meta:meta])*
    $vis:vis struct $strategy:ident / $tree:ident => $output:ty, $elem:ty;
    strategy_doc = $sdoc:literal;
    tree_doc = $tdoc:literal;
  ) => {
    $(#[$meta])*
    #[doc = $sdoc]
    $vis struct $strategy<S: InlineSize>(
      Map<VecStrategy<StrategyFor<$elem>>, fn(StdVec<$elem>) -> $output>,
    );

    $(#[$meta])*
    #[doc = $tdoc]
    $vis struct $tree<S: InlineSize>(
      <Map<VecStrategy<StrategyFor<$elem>>, fn(StdVec<$elem>) -> $output> as Strategy>::Tree,
    );

    $(#[$meta])*
    impl<S: InlineSize> fmt::Debug for $strategy<S> {
      fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple(stringify!($strategy)).field(&self.0).finish()
      }
    }

    $(#[$meta])*
    impl<S: InlineSize> Clone for $strategy<S> {
      fn clone(&self) -> Self {
        Self(self.0.clone())
      }
    }

    $(#[$meta])*
    impl<S: InlineSize> fmt::Debug for $tree<S> {
      fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple(stringify!($tree)).field(&self.0).finish()
      }
    }

    $(#[$meta])*
    impl<S: InlineSize> ValueTree for $tree<S> {
      type Value = $output;

      fn current(&self) -> Self::Value {
        self.0.current()
      }

      fn simplify(&mut self) -> bool {
        self.0.simplify()
      }

      fn complicate(&mut self) -> bool {
        self.0.complicate()
      }
    }

    $(#[$meta])*
    impl<S: InlineSize> Strategy for $strategy<S> {
      type Tree = $tree<S>;
      type Value = $output;

      fn new_tree(&self, runner: &mut TestRunner) -> NewTree<Self> {
        self.0.new_tree(runner).map($tree)
      }
    }
  };
}

opaque_strategy! {
  pub struct BytesStrategy / BytesValueTree => Vec<u8, S>, u8;
  strategy_doc = "The strategy of [`fn@bytes`], which `any::<Vec<u8, S>>()` returns too.";
  tree_doc = "The shrink tree produced by [`BytesStrategy`].";
}

opaque_strategy! {
  pub struct BytesMutStrategy / BytesMutValueTree => VecMut<u8, S>, u8;
  strategy_doc = "The strategy of [`bytes_mut`], which `any::<VecMut<u8, S>>()` returns too.";
  tree_doc = "The shrink tree produced by [`BytesMutStrategy`].";
}

opaque_strategy! {
  #[cfg(any(feature = "std", feature = "alloc"))]
  pub struct LocalBytesStrategy / LocalBytesValueTree => LocalVec<u8, S>, u8;
  strategy_doc = "The strategy of [`local_bytes`], which `any::<LocalVec<u8, S>>()` returns too.";
  tree_doc = "The shrink tree produced by [`LocalBytesStrategy`].";
}

/// A strategy for vectors of bytes on budget `S`, at lengths in `size`, each end of which is cut at
/// the most that [`Vec::try_copy_from_slice`] takes and at the generator's limit, which the
/// [module](self) states. The bytes are copied as `try_copy_from_slice` copies them: inline at up
/// to [`Vec::INLINE_CAPACITY`] of them, and into shared storage past it.
///
/// # Panics
///
/// Panics if `size` is empty or reversed, a logic error of the caller's, as slicing with such a
/// range panics. The panic comes when the strategy is made, before it draws any value.
#[track_caller]
pub fn bytes<S: InlineSize>(size: impl Into<SizeRange>) -> BytesStrategy<S> {
  let size = capped_with(size.into(), Vec::<u8, S>::copy_limit(), MAX_TREES);
  BytesStrategy(
    collection::vec(any::<u8>(), size).prop_map(vector::<S> as fn(StdVec<u8>) -> Vec<u8, S>),
  )
}

/// A strategy for buffers of bytes on budget `S`, at lengths in `size`, each end of which is cut at
/// the inline capacity of a buffer that cannot grow and at the generator's limit, which the
/// [module](self) states. The bytes are copied inline where they fit, and into a heap window past
/// that.
///
/// # Panics
///
/// Panics if `size` is empty or reversed, a logic error of the caller's, as slicing with such a
/// range panics. The panic comes when the strategy is made, before it draws any value.
#[track_caller]
pub fn bytes_mut<S: WritableSize<u8>>(size: impl Into<SizeRange>) -> BytesMutStrategy<S> {
  let size = capped_with(size.into(), buffer_limit::<S>(), MAX_TREES);
  BytesMutStrategy(
    collection::vec(any::<u8>(), size).prop_map(buffer::<S> as fn(StdVec<u8>) -> VecMut<u8, S>),
  )
}

opaque_strategy! {
  pub struct Utf8BytesStrategy / Utf8BytesValueTree => Utf8Vec<S>, char;
  strategy_doc = "The strategy of [`utf8_bytes`], which `any::<Utf8Vec<S>>()` returns too.";
  tree_doc = "The shrink tree produced by [`Utf8BytesStrategy`].";
}

opaque_strategy! {
  pub struct Utf8BytesMutStrategy / Utf8BytesMutValueTree => Utf8VecMut<S>, char;
  strategy_doc = "The strategy of [`utf8_bytes_mut`], which `any::<Utf8VecMut<S>>()` returns too.";
  tree_doc = "The shrink tree produced by [`Utf8BytesMutStrategy`].";
}

/// A strategy for immutable UTF-8 handles on budget `S`.
///
/// Character counts in `size` are clamped at the handle's byte copy limit and the generator's shrink
/// tree limit; multi-byte characters are further truncated at a character boundary if their encoded
/// byte length exceeds the budget's byte copy limit.
///
/// # Panics
///
/// Panics if `size` is empty or reversed.
#[track_caller]
pub fn utf8_bytes<S: InlineSize>(size: impl Into<SizeRange>) -> Utf8BytesStrategy<S> {
  let size = capped_with(size.into(), Utf8Vec::<S>::copy_limit(), MAX_CHAR_TREES);
  Utf8BytesStrategy(
    collection::vec(any::<char>(), size)
      .prop_map(utf8_vector::<S> as fn(StdVec<char>) -> Utf8Vec<S>),
  )
}

/// A strategy for mutable UTF-8 buffers on budget `S`.
///
/// Character counts in `size` are clamped at the buffer's byte limit and the generator's shrink
/// tree limit; multi-byte characters are further truncated at a character boundary if their encoded
/// byte length exceeds the buffer's byte limit.
///
/// # Panics
///
/// Panics if `size` is empty or reversed.
#[track_caller]
pub fn utf8_bytes_mut<S: WritableSize<u8>>(size: impl Into<SizeRange>) -> Utf8BytesMutStrategy<S> {
  let size = capped_with(size.into(), buffer_limit::<S>(), MAX_CHAR_TREES);
  Utf8BytesMutStrategy(
    collection::vec(any::<char>(), size)
      .prop_map(utf8_buffer::<S> as fn(StdVec<char>) -> Utf8VecMut<S>),
  )
}

/// A strategy for `LocalVec`s of bytes on budget `S`, at lengths in `size`, each in a new `Rc`, and
/// each end of `size` cut at the most bytes that an `Rc` holds and at the generator's limit, which
/// the [module](self) states.
///
/// A `LocalVec` holds nothing but an `Rc`, which a handle of three machine words or more holds, so
/// the budgets of one and two words have no strategy. The bound that says so is a sealed class of
/// the layout, which code outside this crate cannot name, so a caller names a concrete budget,
/// such as `local_bytes::<DefaultSize>(0..64)`, and code generic over the budget cannot forward
/// one.
///
/// # Panics
///
/// Panics if `size` is empty or reversed, a logic error of the caller's, as slicing with such a
/// range panics. The panic comes when the strategy is made, before it draws any value.
#[cfg(any(feature = "std", feature = "alloc"))]
#[allow(
  private_bounds,
  reason = "the budgets that hold an `Rc` are a sealed class of the layout"
)]
#[track_caller]
pub fn local_bytes<S: InlineSize + class::External>(
  size: impl Into<SizeRange>,
) -> LocalBytesStrategy<S> {
  let size = capped_with(size.into(), MAX_RC_BYTES, MAX_TREES);
  LocalBytesStrategy(
    collection::vec(any::<u8>(), size).prop_map(local::<S> as fn(StdVec<u8>) -> LocalVec<u8, S>),
  )
}

/// The values of [`fn@bytes`], at lengths in proptest's default size range for collections widened to
/// twice [`Vec::INLINE_CAPACITY`], so that both inline and heap windows occur, and cut at the most
/// that the vector takes.
impl<S: InlineSize> Arbitrary for Vec<u8, S> {
  type Parameters = ();
  type Strategy = BytesStrategy<S>;

  fn arbitrary_with(_: Self::Parameters) -> Self::Strategy {
    bytes(default_size(Self::INLINE_CAPACITY))
  }
}

/// The values of [`bytes_mut`], at lengths in proptest's default size range for collections
/// widened to twice the inline capacity, so that both inline and heap windows occur, and cut at
/// the inline capacity of a buffer that cannot grow.
impl<S: WritableSize<u8>> Arbitrary for VecMut<u8, S> {
  type Parameters = ();
  type Strategy = BytesMutStrategy<S>;

  fn arbitrary_with(_: Self::Parameters) -> Self::Strategy {
    bytes_mut(default_size(Self::INLINE_CAPACITY))
  }
}

/// The values of [`local_bytes`], at lengths in proptest's default size range for collections.
///
/// A `LocalVec` holds nothing but an `Rc`, which a handle of three machine words or more holds, so
/// the budgets of one and two words have no `LocalVec` to draw.
#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: InlineSize + class::External> Arbitrary for LocalVec<u8, S> {
  type Parameters = ();
  type Strategy = LocalBytesStrategy<S>;

  fn arbitrary_with(_: Self::Parameters) -> Self::Strategy {
    local_bytes(default_size(0))
  }
}

// proptest's default size range for collections, widened to twice `inline`.
fn default_size(inline: usize) -> SizeRange {
  let end = SizeRange::default().end_excl().max(2 * (inline + 1));
  SizeRange::from(0..end)
}

// The longest vector whose shrink trees, one for each byte or char, `collection::vec` can reserve.
const MAX_TREES: usize = isize::MAX as usize / size_of::<<StrategyFor<u8> as Strategy>::Tree>();
const MAX_CHAR_TREES: usize =
  isize::MAX as usize / size_of::<<StrategyFor<char> as Strategy>::Tree>();

// `size` with each end cut at `limit`, the most elements that the handle holds, and at `max_trees`.
// An empty or reversed range panics: `collection::vec` refuses an empty one alone, and a reversed
// one would make it draw lengths up to `usize::MAX`.
#[track_caller]
fn capped_with(size: SizeRange, limit: usize, max_trees: usize) -> SizeRange {
  let (start, end) = (size.start(), size.end_excl());
  assert!(start < end, "the size range {start}..{end} is empty");
  let limit = limit.min(max_trees);
  SizeRange::new(start.min(limit)..=(end - 1).min(limit))
}

// The most bytes that a buffer of `S` holds.
fn buffer_limit<S: InlineSize>() -> usize {
  if VecMut::<u8, S>::GROWS {
    isize::MAX as usize
  } else {
    VecMut::<u8, S>::INLINE_CAPACITY
  }
}

fn vector<S: InlineSize>(bytes: StdVec<u8>) -> Vec<u8, S> {
  Vec::<u8, S>::try_copy_from_slice(&bytes)
    .expect("the length is at most the bytes that the vector takes")
}

// A new buffer of `bytes`, whose lengths the strategy keeps within what the buffer holds. A refused
// allocation aborts, as the collections of std do.
fn buffer<S: WritableSize<u8>>(bytes: StdVec<u8>) -> VecMut<u8, S> {
  let mut copy = VecMut::<u8, S>::with_capacity(bytes.len());
  copy.extend_from_slice(&bytes);
  copy
}

#[cfg(any(feature = "std", feature = "alloc"))]
fn local<S: InlineSize>(bytes: StdVec<u8>) -> LocalVec<u8, S> {
  LocalVec::<u8, S>::try_from_rc(Rc::from(bytes))
    .expect("an `Rc` fits a handle of three words or more")
}

/// The values of [`utf8_bytes`], at char counts in proptest's default size range widened to twice
/// [`Utf8Vec::INLINE_CAPACITY`], truncated to the handle's byte copy limit on character boundaries.
impl<S: InlineSize> Arbitrary for Utf8Vec<S> {
  type Parameters = ();
  type Strategy = Utf8BytesStrategy<S>;

  fn arbitrary_with(_: Self::Parameters) -> Self::Strategy {
    utf8_bytes(default_size(Self::INLINE_CAPACITY))
  }
}

/// The values of [`utf8_bytes_mut`], at char counts in proptest's default size range widened to twice
/// [`Utf8VecMut::INLINE_CAPACITY`], truncated to the buffer's byte limit on character boundaries.
impl<S: WritableSize<u8>> Arbitrary for Utf8VecMut<S> {
  type Parameters = ();
  type Strategy = Utf8BytesMutStrategy<S>;

  fn arbitrary_with(_: Self::Parameters) -> Self::Strategy {
    utf8_bytes_mut(default_size(Self::INLINE_CAPACITY))
  }
}

fn utf8_vector<S: InlineSize>(chars: StdVec<char>) -> Utf8Vec<S> {
  let limit = Utf8Vec::<S>::copy_limit();
  let mut text = String::new();
  for ch in chars {
    if text.len() + ch.len_utf8() > limit {
      break;
    }
    text.push(ch);
  }
  if text.len() <= Utf8Vec::<S>::INLINE_CAPACITY {
    return Utf8Vec::<S>::try_copy_from_str(&text)
      .expect("the UTF-8 string length is within inline capacity");
  }
  #[cfg(packvec_atomic)]
  {
    Utf8Vec::<S>::try_from_string(text)
      .expect("the UTF-8 string length is within the vector copy limit")
  }
  #[cfg(not(packvec_atomic))]
  {
    unreachable!("without shared ownership, copy_limit equals INLINE_CAPACITY")
  }
}

fn utf8_buffer<S: WritableSize<u8>>(chars: StdVec<char>) -> Utf8VecMut<S> {
  let limit = buffer_limit::<S>();
  let mut buf = Utf8VecMut::<S>::new();
  for ch in chars {
    if buf.len() + ch.len_utf8() > limit {
      break;
    }
    buf.push(ch);
  }
  buf
}
