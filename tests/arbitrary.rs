//! The `arbitrary` integration. Each handle is built from the data as smol-bytes builds its own, at
//! the default budget, at the one-word, two-word, zero and a wide budget, and as `LocalVec`. Over
//! many inputs, both inline and heap windows occur at a budget that has both.

#![cfg(feature = "arbitrary")]

use arbitrary::{Arbitrary, Unstructured};
use packvec::{Bytes, BytesMut, BytesMutN, BytesN};
#[cfg(any(feature = "std", feature = "alloc"))]
use packvec::{InlineSize, LocalVec};

// A machine word: the budgets whose class depends on the target's width are written in words.
const WORD: usize = size_of::<usize>();

// Data of 256 lengths, up to 765 bytes, from a xorshift generator, so that every run sees the same.
// Miri, which interprets every byte, takes every eighth length.
fn inputs() -> impl Iterator<Item = Vec<u8>> {
  let mut state = 0x9e37_79b9_7f4a_7c15_u64;
  let step = if cfg!(miri) { 8 } else { 1 };
  (0..256).step_by(step).map(move |index| {
    (0..index * 3)
      .map(|_| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state as u8
      })
      .collect()
  })
}

// At a budget that holds bytes past its inline capacity, a value takes the slice that
// `<&[u8]>::arbitrary` takes from the same data, as smol-bytes' `Bytes` and `BytesMut` do, and both
// inline and heap windows occur.
fn takes_slices<T: for<'a> Arbitrary<'a>>(inline: usize, bytes: fn(&T) -> &[u8]) {
  let (mut inline_windows, mut heap_windows) = (0, 0);
  for data in inputs() {
    let value = T::arbitrary(&mut Unstructured::new(&data)).unwrap();
    let slice = <&[u8]>::arbitrary(&mut Unstructured::new(&data)).unwrap();
    assert_eq!(bytes(&value), slice);
    if slice.len() <= inline {
      inline_windows += 1;
    } else {
      heap_windows += 1;
    }
  }
  assert!(inline_windows > 0 && heap_windows > 0);
}

// At a budget that holds its inline bytes alone, a value holds at most `inline` bytes, at lengths
// spread up to that, as smol-bytes' inline `Buffer` takes them, and the bytes come from the data.
fn takes_inline_lengths<T: for<'a> Arbitrary<'a>>(inline: usize, bytes: fn(&T) -> &[u8]) {
  let (mut shortest, mut longest) = (usize::MAX, 0);
  for data in inputs() {
    let value = T::arbitrary(&mut Unstructured::new(&data)).unwrap();
    let value = bytes(&value);
    assert!(value.len() <= inline);
    assert!(value.is_empty() || data.windows(value.len()).any(|window| window == value));
    shortest = shortest.min(value.len());
    longest = longest.max(value.len());
  }
  assert!(inline == 0 || (shortest < inline.div_ceil(2) && longest > inline / 2));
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
        if Vector::try_copy_from_slice(&[0; 1024]).is_ok() {
          takes_slices::<Vector>(inline, Vector::as_slice);
        } else {
          takes_inline_lengths::<Vector>(inline, Vector::as_slice);
        }
        let empty = Vector::arbitrary(&mut Unstructured::new(&[])).unwrap();
        assert!(empty.is_empty());
      }

      #[test]
      fn buffers() {
        type Buffer = BytesMutN<{ $bytes }>;
        let inline = Buffer::INLINE_CAPACITY;
        if Buffer::try_copy_from_slice(&[0; 1024]).is_ok() {
          takes_slices::<Buffer>(inline, Buffer::as_slice);
        } else {
          takes_inline_lengths::<Buffer>(inline, Buffer::as_slice);
        }
        let empty = Buffer::arbitrary(&mut Unstructured::new(&[])).unwrap();
        assert!(empty.is_empty());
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
  // `<&[u8]>::arbitrary` takes the length of 200 bytes from the last one: 199 of them here.
  let mut data = [7; 200];
  data[199] = 199;
  let shared = cfg!(packvec_atomic);
  let grows = cfg!(any(feature = "std", feature = "alloc"));
  let vector = Bytes::arbitrary(&mut Unstructured::new(&data)).unwrap();
  let buffer = BytesMut::arbitrary(&mut Unstructured::new(&data)).unwrap();
  assert_eq!(vector.len() > Bytes::INLINE_CAPACITY, shared);
  assert_eq!(buffer.len() > BytesMut::INLINE_CAPACITY, grows);
  let one_word = BytesN::<WORD>::arbitrary(&mut Unstructured::new(&data)).unwrap();
  assert!(one_word.len() < WORD);
}

#[cfg(any(feature = "std", feature = "alloc"))]
fn local<S: InlineSize>()
where
  for<'a> LocalVec<u8, S>: Arbitrary<'a>,
{
  takes_slices::<LocalVec<u8, S>>(0, LocalVec::<u8, S>::as_slice);
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn local_vectors() {
  local::<packvec::DefaultSize>();
  local::<packvec::typenum::U0>();
  local::<packvec::typenum::U64>();
}
