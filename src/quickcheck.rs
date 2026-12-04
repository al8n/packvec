//! `quickcheck::Arbitrary` for the byte handles, as smol-bytes implements it, with lengths that
//! cross the inline capacity of every budget.

// quickcheck is a std crate, which links the standard library in every build.
#[cfg(not(feature = "std"))]
extern crate std;

use crate::{InlineSize, Vec, VecMut, WritableSize};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::{
  LocalVec,
  layout::{class, local::MAX_RC_BYTES},
};
use quickcheck::{Arbitrary, Gen};
#[cfg(any(feature = "std", feature = "alloc"))]
use std::rc::Rc;
use std::{boxed::Box, vec::Vec as StdVec};

/// Generates bytes as smol-bytes does, at a uniform length below the generator's size scaled by
/// the budget, `size * max(100, 2 * (inline + 1)) / 100` with `inline` the inline capacity. At
/// quickcheck's default size of 100 that bound is the size itself, as quickcheck's vectors take
/// theirs, or twice the inline capacity where that is more, so that both inline and heap windows
/// occur; a smaller size makes shorter values in proportion. The length is at most the bytes that
/// [`Vec::try_copy_from_slice`] accepts, so a vector that holds its inline bytes alone takes its
/// length up to its inline capacity, as smol-bytes' inline `Buffer` does. Shrinks as the vector of
/// its bytes shrinks.
impl<S: InlineSize> Arbitrary for Vec<u8, S> {
  fn arbitrary(g: &mut Gen) -> Self {
    let bytes = draw(g, Self::INLINE_CAPACITY, Self::copy_limit());
    Self::try_copy_from_slice(&bytes)
      .expect("the length is at most the bytes that the vector takes")
  }

  fn shrink(&self) -> Box<dyn Iterator<Item = Self>> {
    let shrunk = StdVec::from(self.as_slice()).shrink();
    Box::new(shrunk.filter_map(|bytes| Self::try_copy_from_slice(&bytes).ok()))
  }
}

/// Generates bytes as the `Arbitrary` of [`Vec`] does, at a length bound that the generator's size
/// scales, and at most the inline capacity of a buffer that cannot grow. Shrinks as the vector of
/// its bytes shrinks.
impl<S: WritableSize<u8>> Arbitrary for VecMut<u8, S> {
  fn arbitrary(g: &mut Gen) -> Self {
    let limit = if Self::GROWS {
      isize::MAX as usize
    } else {
      Self::INLINE_CAPACITY
    };
    buffer::<S>(&draw(g, Self::INLINE_CAPACITY, limit))
  }

  fn shrink(&self) -> Box<dyn Iterator<Item = Self>> {
    // A shrunk vector is no longer than the buffer, which holds it.
    let shrunk = StdVec::from(self.as_slice()).shrink();
    Box::new(shrunk.map(|bytes| buffer::<S>(&bytes)))
  }
}

/// Generates bytes as the `Arbitrary` of [`Vec`] does, in a new `Rc`. Shrinks as the vector of its
/// bytes shrinks.
///
/// A `LocalVec` holds nothing but an `Rc`, which a handle of three machine words or more holds, so
/// the budgets of one and two words have no `LocalVec` to generate.
#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: InlineSize + class::External> Arbitrary for LocalVec<u8, S> {
  fn arbitrary(g: &mut Gen) -> Self {
    let bytes = draw(g, 0, MAX_RC_BYTES);
    Self::try_from_rc(Rc::from(bytes)).expect("an `Rc` fits a handle of three words or more")
  }

  fn shrink(&self) -> Box<dyn Iterator<Item = Self>> {
    let shrunk = StdVec::from(self.as_slice()).shrink();
    Box::new(shrunk.filter_map(|bytes| Self::try_from_rc(Rc::from(bytes)).ok()))
  }
}

// A new buffer of `bytes`, which its callers keep within what the buffer holds. A refused
// allocation aborts, as the collections of std do.
fn buffer<S: WritableSize<u8>>(bytes: &[u8]) -> VecMut<u8, S> {
  let mut copy = VecMut::<u8, S>::with_capacity(bytes.len());
  copy.extend_from_slice(bytes);
  copy
}

// The bytes of a handle that holds `inline` of them inline and `limit` at most, at a length below
// the generator's size scaled by `max(100, 2 * (inline + 1)) / 100`, and at most `limit`.
fn draw(g: &mut Gen, inline: usize, limit: usize) -> StdVec<u8> {
  let scale = (2 * (inline + 1)).max(100);
  let span = (g.size().saturating_mul(scale) / 100).clamp(1, limit + 1);
  let len = usize::arbitrary(g) % span;
  (0..len).map(|_| u8::arbitrary(g)).collect()
}
