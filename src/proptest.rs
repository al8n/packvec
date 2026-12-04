//! Strategies for the byte handles, and their `proptest::arbitrary::Arbitrary`.
//!
//! [`bytes`] and [`bytes_mut`], and `local_bytes` with `alloc` or `std`, make handles of bytes
//! with lengths in a range, each end of which they cut at the most that the handle holds, and at
//! the generator's own limit: `collection::vec` reserves a shrink tree for each byte of the length
//! that it draws, so a length is at most `isize::MAX` over the size of a byte's tree, three bytes
//! in proptest 1.11 and 1.12, which on a 32-bit target is 715,827,882. `any::<T>()` takes its
//! lengths from proptest's default size range for collections, `0..100` unless it is configured,
//! widened to twice the inline capacity of the budget, so that both inline and heap windows occur.
//! Every strategy shrinks a value as a vector of its bytes shrinks: toward fewer bytes, and toward
//! smaller ones.
//!
//! The feature builds proptest with its `std` feature, and turns on neither `std` nor `alloc` of
//! this crate. It needs Rust 1.88 under a resolution that ignores `rust-version`, which can take
//! proptest 1.12; proptest 1.11 is the release that builds at this crate's 1.85, and an MSRV-aware
//! resolver takes it there. proptest seeds from `getrandom`, which on wasm32-unknown-unknown needs
//! a backend that the application selects.

// proptest is built with its `std` feature, which links the standard library in every build.
#[cfg(not(feature = "std"))]
extern crate std;

use crate::{InlineSize, Vec, VecMut, WritableSize};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::{
  LocalVec,
  layout::{class, local::MAX_RC_BYTES},
};
use proptest::{
  arbitrary::{Arbitrary, StrategyFor, any},
  collection::{self, SizeRange, VecStrategy},
  strategy::{Map, Strategy},
};
#[cfg(any(feature = "std", feature = "alloc"))]
use std::rc::Rc;
use std::vec::Vec as StdVec;

/// The strategy of [`bytes`], which `any::<Vec<u8, S>>()` returns too.
pub type BytesStrategy<S> = Map<VecStrategy<StrategyFor<u8>>, fn(StdVec<u8>) -> Vec<u8, S>>;

/// The strategy of [`bytes_mut`], which `any::<VecMut<u8, S>>()` returns too.
pub type BytesMutStrategy<S> = Map<VecStrategy<StrategyFor<u8>>, fn(StdVec<u8>) -> VecMut<u8, S>>;

/// The strategy of [`local_bytes`], which `any::<LocalVec<u8, S>>()` returns too.
#[cfg(any(feature = "std", feature = "alloc"))]
pub type LocalBytesStrategy<S> =
  Map<VecStrategy<StrategyFor<u8>>, fn(StdVec<u8>) -> LocalVec<u8, S>>;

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
  let size = capped(size.into(), Vec::<u8, S>::copy_limit());
  collection::vec(any::<u8>(), size).prop_map(vector::<S> as fn(StdVec<u8>) -> Vec<u8, S>)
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
  let size = capped(size.into(), buffer_limit::<S>());
  collection::vec(any::<u8>(), size).prop_map(buffer::<S> as fn(StdVec<u8>) -> VecMut<u8, S>)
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
  let size = capped(size.into(), MAX_RC_BYTES);
  collection::vec(any::<u8>(), size).prop_map(local::<S> as fn(StdVec<u8>) -> LocalVec<u8, S>)
}

/// The values of [`bytes`], at lengths in proptest's default size range for collections widened to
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

// The longest vector whose shrink trees, one for each byte, `collection::vec` can reserve: it
// reserves them for the length that it draws, and panics on a reservation past `isize::MAX` bytes.
const MAX_TREES: usize = isize::MAX as usize / size_of::<<StrategyFor<u8> as Strategy>::Tree>();

// `size` with each end cut at `limit`, the most bytes that the handle holds, and at `MAX_TREES`.
// An empty or reversed range panics: `collection::vec` refuses an empty one alone, and a reversed
// one would make it draw lengths up to `usize::MAX`.
#[track_caller]
fn capped(size: SizeRange, limit: usize) -> SizeRange {
  let (start, end) = (size.start(), size.end_excl());
  assert!(start < end, "the size range {start}..{end} is empty");
  let limit = limit.min(MAX_TREES);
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
