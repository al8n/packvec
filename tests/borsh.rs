//! The `borsh` integration. Each handle writes its bytes as borsh writes a `[u8]` and reads them
//! back, at the default budget, at the one-word, two-word, zero and a wide budget, and as
//! `LocalVec`. A length past what a budget holds is refused before a byte of it is read.

#![cfg(feature = "borsh")]

use borsh::{
  BorshDeserialize,
  io::{ErrorKind, Read, Result},
};
use core::fmt;
use packvec::{
  Bytes, BytesMut, BytesMutN, BytesN, TryReserveError, Utf8Bytes, Utf8BytesMut, Utf8BytesMutN,
  Utf8BytesN,
};
#[cfg(any(feature = "std", feature = "alloc"))]
use packvec::{InlineSize, LocalVec};
#[cfg(any(feature = "std", feature = "alloc"))]
use std::rc::Rc;

// A machine word: the budgets whose class depends on the target's width are written in words.
const WORD: usize = size_of::<usize>();

// Bytes at each length that the tests take: empty, inline at every budget but zero, past the inline
// capacity of every budget below 102 bytes, and longer than one read of a deserialization.
fn inputs() -> [Vec<u8>; 4] {
  [
    Vec::new(),
    b"abc".to_vec(),
    (0..100).collect(),
    (0..10_000_u32).map(|index| index as u8).collect(),
  ]
}

// The encoding of `bytes` as borsh writes a `[u8]`.
fn encoding(bytes: &[u8]) -> Vec<u8> {
  borsh::to_vec(bytes).unwrap()
}

// The vectors and buffers of a budget, at each length: those that the copying constructor builds
// round-trip, and the length of the others is refused before any of the bytes is read.
macro_rules! budget {
  ($name:ident, $bytes:expr) => {
    mod $name {
      use super::*;

      #[test]
      fn vectors() {
        for bytes in inputs() {
          let encoded = encoding(&bytes);
          match BytesN::<{ $bytes }>::try_copy_from_slice(&bytes) {
            Ok(value) => {
              assert_eq!(borsh::to_vec(&value).unwrap(), encoded);
              assert_eq!(
                borsh::from_slice::<BytesN<{ $bytes }>>(&encoded).unwrap(),
                value
              );
            }
            Err(_) => {
              let error = borsh::from_slice::<BytesN<{ $bytes }>>(&encoded[..4]).unwrap_err();
              assert_eq!(error.kind(), ErrorKind::InvalidData);
            }
          }
        }
      }

      #[test]
      fn buffers() {
        for bytes in inputs() {
          let encoded = encoding(&bytes);
          match BytesMutN::<{ $bytes }>::try_copy_from_slice(&bytes) {
            Ok(value) => {
              assert_eq!(borsh::to_vec(&value).unwrap(), encoded);
              assert_eq!(
                borsh::from_slice::<BytesMutN<{ $bytes }>>(&encoded).unwrap(),
                value
              );
            }
            Err(TryReserveError::Bounded(_)) => {
              let error = borsh::from_slice::<BytesMutN<{ $bytes }>>(&encoded[..4]).unwrap_err();
              assert_eq!(error.kind(), ErrorKind::InvalidData);
            }
            Err(error) => panic!("{error}"),
          }
        }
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
fn a_one_word_budget_holds_its_inline_bytes_alone() {
  let inline = encoding(&[7; WORD][1..]);
  assert_eq!(
    borsh::from_slice::<BytesN<WORD>>(&inline).unwrap(),
    [7; WORD][1..]
  );
  assert_eq!(
    borsh::from_slice::<BytesMutN<WORD>>(&inline).unwrap(),
    [7; WORD][1..]
  );
  let past = encoding(&[7; WORD]);
  let error = borsh::from_slice::<BytesN<WORD>>(&past).unwrap_err();
  assert_eq!(error.kind(), ErrorKind::InvalidData);
  let error = borsh::from_slice::<BytesMutN<WORD>>(&past).unwrap_err();
  assert_eq!(error.kind(), ErrorKind::InvalidData);
}

#[test]
fn long_input_takes_shared_ownership_or_growth() {
  let encoded = encoding(&[7; 100]);
  let shared = cfg!(packvec_atomic);
  let grows = cfg!(any(feature = "std", feature = "alloc"));
  assert_eq!(borsh::from_slice::<Bytes>(&encoded).is_ok(), shared);
  assert_eq!(borsh::from_slice::<BytesN<0>>(&encoded).is_ok(), shared);
  assert_eq!(borsh::from_slice::<BytesMut>(&encoded).is_ok(), grows);
  assert_eq!(borsh::from_slice::<BytesMutN<0>>(&encoded).is_ok(), grows);
}

#[test]
fn a_length_that_the_input_does_not_back_allocates_nothing_ahead() {
  // A length of nearly 2 GiB and no bytes: the first read fails, before the length is allocated.
  let prefix = [0xff, 0xff, 0xff, 0x7f];
  assert!(borsh::from_slice::<Bytes>(&prefix).is_err());
  assert!(borsh::from_slice::<BytesMut>(&prefix).is_err());
  #[cfg(any(feature = "std", feature = "alloc"))]
  assert!(borsh::from_slice::<LocalVec<u8>>(&prefix).is_err());
}

// A reader of a length alone. Polled for any byte past it, it fails the test where `strict`, and
// otherwise reports the end of the input.
struct Length {
  bytes: [u8; 4],
  read: usize,
  strict: bool,
}

impl Read for Length {
  fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
    let left = &self.bytes[self.read..];
    assert!(
      !self.strict || buf.is_empty() || !left.is_empty(),
      "polled past the length"
    );
    let len = buf.len().min(left.len());
    buf[..len].copy_from_slice(&left[..len]);
    self.read += len;
    Ok(len)
  }
}

// A length of `len` bytes is refused from the length alone, before the reader is polled again.
fn refused_at_the_length<T: BorshDeserialize + fmt::Debug>(len: u32) {
  let mut reader = Length {
    bytes: len.to_le_bytes(),
    read: 0,
    strict: true,
  };
  let error = T::deserialize_reader(&mut reader).unwrap_err();
  assert_eq!(error.kind(), ErrorKind::InvalidData);
}

// A length of `len` bytes is taken, and its bytes are read, which the input then lacks.
#[cfg(all(target_pointer_width = "32", any(feature = "std", feature = "alloc")))]
fn taken_at_the_length<T: BorshDeserialize + fmt::Debug>(len: u32) {
  let mut reader = Length {
    bytes: len.to_le_bytes(),
    read: 0,
    strict: false,
  };
  let error = T::deserialize_reader(&mut reader).unwrap_err();
  assert_ne!(error.kind(), ErrorKind::InvalidData);
}

#[test]
fn a_length_past_what_the_handle_holds_is_refused_before_its_bytes() {
  refused_at_the_length::<BytesN<WORD>>(WORD as u32);
  refused_at_the_length::<BytesMutN<WORD>>(WORD as u32);
  if !cfg!(packvec_atomic) {
    refused_at_the_length::<Bytes>(Bytes::INLINE_CAPACITY as u32 + 1);
  }
  if !cfg!(any(feature = "std", feature = "alloc")) {
    refused_at_the_length::<BytesMut>(BytesMut::INLINE_CAPACITY as u32 + 1);
  }
}

// On a 32-bit target a `u32` length can be past the most bytes that an allocation holds.
#[cfg(target_pointer_width = "32")]
#[test]
fn a_length_past_an_allocation_is_refused_before_its_bytes() {
  refused_at_the_length::<Bytes>(u32::MAX);
  refused_at_the_length::<BytesMut>(u32::MAX);
  #[cfg(any(feature = "std", feature = "alloc"))]
  refused_at_the_length::<LocalVec<u8>>(u32::MAX);
}

// On a 32-bit target an `Rc<[u8]>` holds at most 2,147,483,636 bytes: its two counts and the
// bytes, padded to four, within `isize::MAX`. A `LocalVec` takes that length, and refuses one more
// before the reader is polled for its bytes.
#[cfg(all(target_pointer_width = "32", any(feature = "std", feature = "alloc")))]
#[test]
fn a_local_vector_takes_what_an_rc_holds() {
  taken_at_the_length::<LocalVec<u8>>(2_147_483_636);
  refused_at_the_length::<LocalVec<u8>>(2_147_483_637);
}

#[test]
fn a_static_window_writes_at_any_length() {
  let bytes = [7; 100];
  let value = Bytes::from_static(&[7; 100]);
  assert_eq!(borsh::to_vec(&value).unwrap(), encoding(&bytes));
}

#[cfg(any(feature = "std", feature = "alloc"))]
fn local_round_trip<S: InlineSize>()
where
  LocalVec<u8, S>: borsh::BorshDeserialize,
{
  for bytes in inputs() {
    let value = LocalVec::<u8, S>::try_from_rc(Rc::from(&bytes[..])).unwrap();
    let encoded = borsh::to_vec(&value).unwrap();
    assert_eq!(encoded, encoding(&bytes));
    let read = borsh::from_slice::<LocalVec<u8, S>>(&encoded).unwrap();
    assert_eq!(read.as_slice(), bytes);
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn local_vectors() {
  local_round_trip::<packvec::DefaultSize>();
  local_round_trip::<packvec::typenum::U0>();
  local_round_trip::<packvec::typenum::U64>();
}

fn utf8_inputs() -> [String; 4] {
  [
    String::new(),
    String::from("aéb"),
    "é".repeat(60),
    "🦀".repeat(1200),
  ]
}

macro_rules! utf8_budget {
  ($name:ident, $bytes:expr) => {
    mod $name {
      use super::*;

      #[test]
      fn vectors() {
        for text in utf8_inputs() {
          let encoded = borsh::to_vec(text.as_str()).unwrap();
          match Utf8BytesN::<{ $bytes }>::try_copy_from_str(&text) {
            Ok(value) => {
              assert_eq!(borsh::to_vec(&value).unwrap(), encoded);
              assert_eq!(
                borsh::from_slice::<Utf8BytesN<{ $bytes }>>(&encoded).unwrap(),
                value
              );
            }
            Err(_) => {
              let error = borsh::from_slice::<Utf8BytesN<{ $bytes }>>(&encoded[..4]).unwrap_err();
              assert_eq!(error.kind(), ErrorKind::InvalidData);
            }
          }
        }
        let invalid = encoding(&[0xff, 0xfe]);
        assert_eq!(
          borsh::from_slice::<Utf8BytesN<{ $bytes }>>(&invalid)
            .unwrap_err()
            .kind(),
          ErrorKind::InvalidData
        );
      }

      #[test]
      fn buffers() {
        for text in utf8_inputs() {
          let encoded = borsh::to_vec(text.as_str()).unwrap();
          match Utf8BytesMutN::<{ $bytes }>::try_copy_from_str(&text) {
            Ok(value) => {
              assert_eq!(borsh::to_vec(&value).unwrap(), encoded);
              assert_eq!(
                borsh::from_slice::<Utf8BytesMutN<{ $bytes }>>(&encoded).unwrap(),
                value
              );
            }
            Err(TryReserveError::Bounded(_)) => {
              let error =
                borsh::from_slice::<Utf8BytesMutN<{ $bytes }>>(&encoded[..4]).unwrap_err();
              assert_eq!(error.kind(), ErrorKind::InvalidData);
            }
            Err(error) => panic!("{error}"),
          }
        }
        let invalid = encoding(&[0xf0, 0x9f, 0xa6]);
        assert_eq!(
          borsh::from_slice::<Utf8BytesMutN<{ $bytes }>>(&invalid)
            .unwrap_err()
            .kind(),
          ErrorKind::InvalidData
        );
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
fn utf8_lengths_are_checked_before_polling_bytes() {
  refused_at_the_length::<Utf8BytesN<WORD>>(WORD as u32);
  refused_at_the_length::<Utf8BytesMutN<WORD>>(WORD as u32);
  if !cfg!(packvec_atomic) {
    refused_at_the_length::<Utf8Bytes>(Utf8Bytes::INLINE_CAPACITY as u32 + 1);
  }
  if !cfg!(any(feature = "std", feature = "alloc")) {
    refused_at_the_length::<Utf8BytesMut>(Utf8BytesMut::INLINE_CAPACITY as u32 + 1);
  }
}
