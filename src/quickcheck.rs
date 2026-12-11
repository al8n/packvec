//! `quickcheck::Arbitrary` for the byte handles, as smol-bytes implements it, with lengths that
//! cross the inline capacity of every budget.

// quickcheck is a std crate, which links the standard library in every build.
#[cfg(not(feature = "std"))]
extern crate std;

use crate::{InlineSize, Utf8Vec, Utf8VecMut, Vec, VecMut, WritableSize};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::{
  LocalVec,
  layout::{class, local::MAX_RC_BYTES},
};
use quickcheck::{Arbitrary, Gen};
#[cfg(any(feature = "std", feature = "alloc"))]
use std::rc::Rc;
use std::{
  boxed::Box,
  string::{String, ToString},
  vec::Vec as StdVec,
};

/// Generates bytes as smol-bytes does, at a length below a bound that the generator's size scales
/// by the budget, `size * max(100, 2 * (inline + 1)) / 100` with `inline` the inline capacity. At
/// quickcheck's default size of 100 that bound is the size itself, as quickcheck's vectors take
/// theirs, or twice the inline capacity where that is more, so that both inline and heap windows
/// occur; a smaller size makes shorter values in proportion. The length is `usize::arbitrary`
/// reduced into the bound, as smol-bytes' inline `Buffer` draws its own, so it keeps that draw's
/// weight on `0`, `1` and `usize::MAX`. It is at most the bytes that [`Vec::try_copy_from_slice`]
/// accepts, so a vector that holds its inline bytes alone takes its length up to its inline
/// capacity, as `Buffer` does.
///
/// Shrinks as the vector of its bytes shrinks, keeping the candidates that the budget can copy. A
/// value longer than that, such as a long static window, first shrinks to shorter prefixes and
/// suffixes of its own storage: its halves and the windows one byte shorter.
impl<S: InlineSize> Arbitrary for Vec<u8, S> {
  fn arbitrary(g: &mut Gen) -> Self {
    let bytes = draw(g, Self::INLINE_CAPACITY, Self::copy_limit());
    Self::try_copy_from_slice(&bytes)
      .expect("the length is at most the bytes that the vector takes")
  }

  fn shrink(&self) -> Box<dyn Iterator<Item = Self>> {
    let copies = StdVec::from(self.as_slice())
      .shrink()
      .filter_map(|bytes| Self::try_copy_from_slice(&bytes).ok());
    let len = self.len();
    if len <= Self::copy_limit() {
      return Box::new(copies);
    }
    let mut windows: StdVec<Self> = StdVec::new();
    for keep in [len / 2, len - 1] {
      if keep != 0 && windows.iter().all(|window| window.len() != keep) {
        windows.push(self.slice(..keep));
        windows.push(self.slice(len - keep..));
      }
    }
    Box::new(windows.into_iter().chain(copies))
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
// `span`.
fn draw(g: &mut Gen, inline: usize, limit: usize) -> StdVec<u8> {
  let len = usize::arbitrary(g) % span(g.size(), inline, limit);
  (0..len).map(|_| u8::arbitrary(g)).collect()
}

// The bound below the length: the generator's size scaled by `max(100, 2 * (inline + 1)) / 100`,
// and at least one and at most `limit + 1`. The product and the quotient are taken in `u128`, so
// that the bound reaches the handle's limit on a 32-bit target too.
fn span(size: usize, inline: usize, limit: usize) -> usize {
  let scale = (2 * (inline as u128 + 1)).max(100);
  let bound = (size as u128 * scale / 100).clamp(1, limit as u128 + 1);
  // The clamp keeps it at most `limit + 1`, which `limit`, at most `isize::MAX`, leaves a `usize`.
  bound as usize
}

/// Generates valid UTF-8 strings bounded by the budget's copy limit and scaled by `g.size()`.
///
/// Shrinks via `String::shrink()` while staying within `copy_limit()`. Values exceeding
/// `copy_limit()` (such as static strings on narrow budgets) shrink first along character
/// boundaries to shorter prefixes and suffixes of their own storage.
impl<S: InlineSize> Arbitrary for Utf8Vec<S> {
  fn arbitrary(g: &mut Gen) -> Self {
    let text = draw_str(g, Self::INLINE_CAPACITY, Self::copy_limit());
    Self::try_copy_from_str(&text).expect("the UTF-8 string length is within the vector copy limit")
  }

  fn shrink(&self) -> Box<dyn Iterator<Item = Self>> {
    let s = self.as_str().to_string();
    let copies = s
      .shrink()
      .filter_map(|shrunk| Self::try_copy_from_str(&shrunk).ok());
    let len = self.len();
    if len <= Self::copy_limit() {
      return Box::new(copies);
    }
    let mut windows: StdVec<Self> = StdVec::new();
    let text = self.as_str();
    for keep in [len / 2, len - 1] {
      if keep == 0 {
        continue;
      }
      let prefix_end = floor_char_boundary(text, keep);
      if prefix_end != 0 && windows.iter().all(|window| window.len() != prefix_end) {
        windows.push(self.slice(..prefix_end));
      }
      let suffix_start = ceil_char_boundary(text, len - keep);
      let suffix_len = len - suffix_start;
      if suffix_start < len && windows.iter().all(|window| window.len() != suffix_len) {
        windows.push(self.slice(suffix_start..));
      }
    }
    Box::new(windows.into_iter().chain(copies))
  }
}

/// Generates valid UTF-8 mutable buffers scaled by `g.size()` and bounded by capacity.
///
/// Shrinks via `String::shrink()` while respecting the buffer's storage limit.
impl<S: WritableSize<u8>> Arbitrary for Utf8VecMut<S> {
  fn arbitrary(g: &mut Gen) -> Self {
    let limit = if VecMut::<u8, S>::GROWS {
      isize::MAX as usize
    } else {
      Self::INLINE_CAPACITY
    };
    utf8_buffer::<S>(&draw_str(g, Self::INLINE_CAPACITY, limit))
  }

  fn shrink(&self) -> Box<dyn Iterator<Item = Self>> {
    let shrunk = self.as_str().to_string().shrink();
    Box::new(shrunk.filter_map(|text| Self::try_copy_from_str(&text).ok()))
  }
}

fn utf8_buffer<S: WritableSize<u8>>(text: &str) -> Utf8VecMut<S> {
  let mut copy = Utf8VecMut::<S>::with_capacity(text.len());
  copy.push_str(text);
  copy
}

fn draw_str(g: &mut Gen, inline: usize, limit: usize) -> String {
  let max_bytes = usize::arbitrary(g) % span(g.size(), inline, limit);
  let mut out = String::new();
  while out.len() < max_bytes {
    let ch = char::arbitrary(g);
    if out.len() + ch.len_utf8() > max_bytes {
      break;
    }
    out.push(ch);
  }
  out
}

fn floor_char_boundary(s: &str, index: usize) -> usize {
  let mut idx = index.min(s.len());
  while !s.is_char_boundary(idx) {
    idx -= 1;
  }
  idx
}

fn ceil_char_boundary(s: &str, index: usize) -> usize {
  let mut idx = index.min(s.len());
  while !s.is_char_boundary(idx) {
    idx += 1;
  }
  idx
}

#[cfg(test)]
mod tests;
