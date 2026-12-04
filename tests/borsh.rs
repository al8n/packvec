//! The `borsh` integration. Each handle writes its bytes as borsh writes a `[u8]` and reads them
//! back, at the default budget, at the one-word, two-word, zero and a wide budget, and as
//! `LocalVec`. A length past what a budget holds is refused before a byte of it is read.

#![cfg(feature = "borsh")]

use borsh::io::ErrorKind;
use packvec::{Bytes, BytesMut, BytesMutN, BytesN, TryReserveError};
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
