//! The `serde` integration. Each handle serializes its bytes with `serialize_bytes` and
//! deserializes from every form they take, through serde_test's tokens and through JSON, at the
//! default budget, at the one-word, two-word, zero and a wide budget, and as `LocalVec`. Input past
//! what a budget holds is refused with the error of the handle's copying constructor.

#![cfg(feature = "serde")]

use core::fmt;
use packvec::{
  Bytes, BytesMut, BytesMutN, BytesN, TryPutError, TryReserveError, Utf8Bytes, Utf8BytesMut,
  Utf8BytesMutN, Utf8BytesN,
};
#[cfg(any(feature = "std", feature = "alloc"))]
use packvec::{InlineSize, LocalVec};
use serde_core::{Deserialize, Serialize};
#[cfg(any(feature = "std", feature = "alloc"))]
use serde_core::{Deserializer, Serializer};
use serde_test::{
  Token, assert_de_tokens, assert_de_tokens_error, assert_ser_tokens, assert_tokens,
};
#[cfg(any(feature = "std", feature = "alloc"))]
use std::rc::Rc;

// A machine word: the budgets whose class depends on the target's width are written in words.
const WORD: usize = size_of::<usize>();

// Text that every budget but zero holds inline.
const SHORT: &str = "abc";

// Text past the inline capacity of every budget below 102 bytes.
const LONG: &str = concat!(
  "0123456789",
  "0123456789",
  "0123456789",
  "0123456789",
  "0123456789",
  "0123456789",
  "0123456789",
  "0123456789",
  "0123456789",
  "0123456789",
);

// The tokens of a sequence of `bytes`, with its length or without it.
fn seq(bytes: &[u8], with_len: bool) -> Vec<Token> {
  let mut tokens = vec![Token::Seq {
    len: with_len.then_some(bytes.len()),
  }];
  tokens.extend(bytes.iter().map(|&byte| Token::U8(byte)));
  tokens.push(Token::SeqEnd);
  tokens
}

// What the tests below do through JSON runs outside Miri. serde_json's reader calls memchr, whose
// SIMD loads (x86_64) and word-wise reverse search (the other targets) read through a pointer that
// `-Zmiri-symbolic-alignment-check` takes to be unaligned, so Miri stops in a dependency's code and
// not in this crate's. The serde_test tokens run under Miri and reach every impl that JSON does.

// `value`, whose bytes are those of `text`, round-trips through JSON as the bytes, and
// deserializes from the JSON string of `text`.
#[cfg(not(miri))]
fn json_round_trip<T>(value: &T, text: &str)
where
  T: Serialize + for<'de> Deserialize<'de> + PartialEq + fmt::Debug,
{
  let bytes = text.as_bytes();
  let json = serde_json::to_string(value).unwrap();
  assert_eq!(json, serde_json::to_string(bytes).unwrap());
  assert_eq!(serde_json::from_str::<T>(&json).unwrap(), *value);
  let string = serde_json::to_string(text).unwrap();
  assert_eq!(serde_json::from_str::<T>(&string).unwrap(), *value);
}

// JSON refuses the bytes of `text`, as a string and as an array.
#[cfg(not(miri))]
fn json_refuses<T>(text: &str)
where
  T: for<'de> Deserialize<'de>,
{
  let string = serde_json::to_string(text).unwrap();
  assert!(serde_json::from_str::<T>(&string).is_err());
  let array = serde_json::to_string(text.as_bytes()).unwrap();
  assert!(serde_json::from_str::<T>(&array).is_err());
}

// `value`, whose bytes are those of `text`, serializes as them and deserializes from each form they
// take: bytes, borrowed or handed over, text in the same three ways, and a sequence with its
// length or without it. Outside Miri it round-trips through JSON as well, and deserializes from a
// JSON string.
fn round_trip<T>(value: &T, text: &'static str)
where
  T: Serialize + for<'de> Deserialize<'de> + PartialEq + fmt::Debug,
{
  let bytes = text.as_bytes();
  assert_tokens(value, &[Token::Bytes(bytes)]);
  assert_de_tokens(value, &[Token::BorrowedBytes(bytes)]);
  assert_de_tokens(value, &[Token::ByteBuf(bytes)]);
  assert_de_tokens(value, &[Token::Str(text)]);
  assert_de_tokens(value, &[Token::BorrowedStr(text)]);
  assert_de_tokens(value, &[Token::String(text)]);
  assert_de_tokens(value, &seq(bytes, true));
  assert_de_tokens(value, &seq(bytes, false));

  #[cfg(not(miri))]
  json_round_trip(value, text);
}

// Each form of the bytes of `text` is refused with the message of `error`, which a handle's
// copying constructor returned for them. A sequence with its length is refused at the length, and
// one without it at the byte past the most the handle holds.
fn refuses<T>(text: &'static str, error: TryPutError)
where
  T: for<'de> Deserialize<'de>,
{
  let bytes = text.as_bytes();
  assert_eq!(error.requested, bytes.len());
  let message = error.to_string();
  assert_de_tokens_error::<T>(&[Token::Bytes(bytes)], &message);
  assert_de_tokens_error::<T>(&[Token::BorrowedBytes(bytes)], &message);
  assert_de_tokens_error::<T>(&[Token::ByteBuf(bytes)], &message);
  assert_de_tokens_error::<T>(&[Token::Str(text)], &message);
  assert_de_tokens_error::<T>(&[Token::BorrowedStr(text)], &message);
  assert_de_tokens_error::<T>(&[Token::String(text)], &message);
  assert_de_tokens_error::<T>(
    &[Token::Seq {
      len: Some(bytes.len()),
    }],
    &message,
  );

  let past = &bytes[..=error.available];
  let message = TryPutError {
    requested: past.len(),
    available: error.available,
  }
  .to_string();
  assert_de_tokens_error::<T>(&seq(past, false), &message);

  #[cfg(not(miri))]
  json_refuses::<T>(text);
}

// The vectors and buffers of a budget, at each length: those that the copying constructor builds
// round-trip, and the others are refused with the error it returns.
macro_rules! budget {
  ($name:ident, $bytes:expr) => {
    mod $name {
      use super::*;

      #[test]
      fn vectors() {
        for text in ["", SHORT, LONG] {
          match BytesN::<{ $bytes }>::try_copy_from_slice(text.as_bytes()) {
            Ok(value) => round_trip(&value, text),
            Err(error) => refuses::<BytesN<{ $bytes }>>(text, error),
          }
        }
      }

      #[test]
      fn buffers() {
        for text in ["", SHORT, LONG] {
          match BytesMutN::<{ $bytes }>::try_copy_from_slice(text.as_bytes()) {
            Ok(value) => round_trip(&value, text),
            Err(TryReserveError::Bounded(error)) => refuses::<BytesMutN<{ $bytes }>>(text, error),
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
  let text = &"aaaaaaaa"[..WORD];
  let error = TryPutError {
    requested: WORD,
    available: WORD - 1,
  };
  refuses::<BytesN<WORD>>(text, error);
  refuses::<BytesMutN<WORD>>(text, error);
  round_trip(
    &BytesN::<WORD>::try_copy_from_slice(&text.as_bytes()[1..]).unwrap(),
    &text[1..],
  );
}

// Through JSON alone, so it does not run under Miri. Under it the `budget!` modules cover the same
// handles and budgets with serde_test: `LONG` is past every budget's inline capacity, so each of
// them round-trips it or refuses it with the error of its copying constructor.
#[test]
#[cfg_attr(
  miri,
  ignore = "serde_json reaches memchr's SIMD loads, which Miri's alignment check rejects; serde_test covers these impls under Miri"
)]
fn long_input_takes_shared_ownership_or_growth() {
  let json = serde_json::to_string(LONG).unwrap();
  let shared = cfg!(packvec_atomic);
  let grows = cfg!(any(feature = "std", feature = "alloc"));
  assert_eq!(serde_json::from_str::<Bytes>(&json).is_ok(), shared);
  assert_eq!(serde_json::from_str::<BytesN<0>>(&json).is_ok(), shared);
  assert_eq!(serde_json::from_str::<BytesMut>(&json).is_ok(), grows);
  assert_eq!(serde_json::from_str::<BytesMutN<0>>(&json).is_ok(), grows);
  assert!(serde_json::from_str::<BytesMutN<WORD>>(&json).is_err());
}

#[test]
fn a_static_window_serializes_at_any_length() {
  let value = Bytes::from_static(LONG.as_bytes());
  assert_ser_tokens(&value, &[Token::Bytes(LONG.as_bytes())]);
  assert_eq!(
    serde_json::to_string(&value).unwrap(),
    serde_json::to_string(LONG.as_bytes()).unwrap(),
  );
}

// A `LocalVec` that compares and prints as its bytes, which the handle itself does not.
#[cfg(any(feature = "std", feature = "alloc"))]
struct Local<S: InlineSize>(LocalVec<u8, S>);

#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: InlineSize> Local<S> {
  fn new(text: &str) -> Self {
    Self(LocalVec::try_from_rc(Rc::from(text.as_bytes())).unwrap())
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: InlineSize> PartialEq for Local<S> {
  fn eq(&self, other: &Self) -> bool {
    self.0.as_slice() == other.0.as_slice()
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: InlineSize> fmt::Debug for Local<S> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Debug::fmt(self.0.as_slice(), f)
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: InlineSize> Serialize for Local<S> {
  fn serialize<Ser: Serializer>(&self, serializer: Ser) -> Result<Ser::Ok, Ser::Error> {
    self.0.serialize(serializer)
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<'de, S: InlineSize> Deserialize<'de> for Local<S>
where
  LocalVec<u8, S>: Deserialize<'de>,
{
  fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
    LocalVec::<u8, S>::deserialize(deserializer).map(Self)
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn local_vectors() {
  for text in ["", SHORT, LONG] {
    round_trip(&Local::<packvec::DefaultSize>::new(text), text);
    round_trip(&Local::<packvec::typenum::U0>::new(text), text);
    round_trip(&Local::<packvec::typenum::U64>::new(text), text);
  }
}

fn utf8_round_trip<T>(value: &T, text: &'static str)
where
  T: Serialize + for<'de> Deserialize<'de> + PartialEq + fmt::Debug,
{
  let bytes = text.as_bytes();
  assert_tokens(value, &[Token::Str(text)]);
  assert_de_tokens(value, &[Token::BorrowedStr(text)]);
  assert_de_tokens(value, &[Token::String(text)]);
  assert_de_tokens(value, &[Token::Bytes(bytes)]);
  assert_de_tokens(value, &[Token::BorrowedBytes(bytes)]);
  assert_de_tokens(value, &[Token::ByteBuf(bytes)]);

  #[cfg(not(miri))]
  {
    let json = serde_json::to_string(value).unwrap();
    assert_eq!(json, serde_json::to_string(text).unwrap());
    assert_eq!(serde_json::from_str::<T>(&json).unwrap(), *value);
  }
}

fn utf8_refuses<T>(text: &'static str, error: TryPutError)
where
  T: for<'de> Deserialize<'de>,
{
  let bytes = text.as_bytes();
  let message = error.to_string();
  assert_de_tokens_error::<T>(&[Token::Str(text)], &message);
  assert_de_tokens_error::<T>(&[Token::BorrowedStr(text)], &message);
  assert_de_tokens_error::<T>(&[Token::String(text)], &message);
  assert_de_tokens_error::<T>(&[Token::Bytes(bytes)], &message);
  assert_de_tokens_error::<T>(&[Token::BorrowedBytes(bytes)], &message);
  assert_de_tokens_error::<T>(&[Token::ByteBuf(bytes)], &message);

  #[cfg(not(miri))]
  {
    let json = serde_json::to_string(text).unwrap();
    assert!(serde_json::from_str::<T>(&json).is_err());
  }
}

fn utf8_vec_rejects_invalid_bytes<const N: usize>()
where
  [u8; N]: packvec::AssocInlineSize,
  <[u8; N] as packvec::AssocInlineSize>::Size: packvec::WritableSize<u8>,
{
  const MSG: &str = "invalid value: byte array, expected a string";
  const OVER: &[u8] = &[0xff; 80];
  for invalid in [&[0xff_u8, 0xfe][..], &[0xf0, 0x9f, 0xa6][..], OVER] {
    match BytesN::<N>::try_copy_from_slice(invalid) {
      Ok(_) => {
        assert_de_tokens_error::<Utf8BytesN<N>>(&[Token::Bytes(invalid)], MSG);
        assert_de_tokens_error::<Utf8BytesN<N>>(&[Token::BorrowedBytes(invalid)], MSG);
        assert_de_tokens_error::<Utf8BytesN<N>>(&[Token::ByteBuf(invalid)], MSG);
      }
      Err(put_err) => {
        let msg = put_err.to_string();
        assert_de_tokens_error::<Utf8BytesN<N>>(&[Token::Bytes(invalid)], &msg);
        assert_de_tokens_error::<Utf8BytesN<N>>(&[Token::BorrowedBytes(invalid)], &msg);
        assert_de_tokens_error::<Utf8BytesN<N>>(&[Token::ByteBuf(invalid)], &msg);
      }
    }
  }
}

fn utf8_buf_rejects_invalid_bytes<const N: usize>()
where
  [u8; N]: packvec::AssocInlineSize,
  <[u8; N] as packvec::AssocInlineSize>::Size: packvec::WritableSize<u8>,
{
  const MSG: &str = "invalid value: byte array, expected a string";
  const OVER: &[u8] = &[0xff; 80];
  for invalid in [&[0xff_u8, 0xfe][..], &[0xf0, 0x9f, 0xa6][..], OVER] {
    match BytesMutN::<N>::try_copy_from_slice(invalid) {
      Ok(_) => {
        assert_de_tokens_error::<Utf8BytesMutN<N>>(&[Token::Bytes(invalid)], MSG);
        assert_de_tokens_error::<Utf8BytesMutN<N>>(&[Token::BorrowedBytes(invalid)], MSG);
        assert_de_tokens_error::<Utf8BytesMutN<N>>(&[Token::ByteBuf(invalid)], MSG);
      }
      Err(TryReserveError::Bounded(put_err)) => {
        let msg = put_err.to_string();
        assert_de_tokens_error::<Utf8BytesMutN<N>>(&[Token::Bytes(invalid)], &msg);
        assert_de_tokens_error::<Utf8BytesMutN<N>>(&[Token::BorrowedBytes(invalid)], &msg);
        assert_de_tokens_error::<Utf8BytesMutN<N>>(&[Token::ByteBuf(invalid)], &msg);
      }
      Err(other) => panic!("{other}"),
    }
  }
}

macro_rules! utf8_budget {
  ($name:ident, $bytes:expr) => {
    mod $name {
      use super::*;

      #[test]
      fn vectors() {
        for text in ["", SHORT, "aéb🦀", LONG] {
          match Utf8BytesN::<{ $bytes }>::try_copy_from_str(text) {
            Ok(value) => utf8_round_trip(&value, text),
            Err(error) => utf8_refuses::<Utf8BytesN<{ $bytes }>>(text, error),
          }
        }
        utf8_vec_rejects_invalid_bytes::<{ $bytes }>();
      }

      #[test]
      fn buffers() {
        for text in ["", SHORT, "aéb🦀", LONG] {
          match Utf8BytesMutN::<{ $bytes }>::try_copy_from_str(text) {
            Ok(value) => utf8_round_trip(&value, text),
            Err(TryReserveError::Bounded(error)) => {
              utf8_refuses::<Utf8BytesMutN<{ $bytes }>>(text, error)
            }
            Err(error) => panic!("{error}"),
          }
        }
        utf8_buf_rejects_invalid_bytes::<{ $bytes }>();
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
fn utf8_long_input_and_static_serialization() {
  let json = serde_json::to_string(LONG).unwrap();
  #[cfg(not(miri))]
  {
    let shared = cfg!(packvec_atomic);
    let grows = cfg!(any(feature = "std", feature = "alloc"));
    assert_eq!(serde_json::from_str::<Utf8Bytes>(&json).is_ok(), shared);
    assert_eq!(serde_json::from_str::<Utf8BytesN<0>>(&json).is_ok(), shared);
    assert_eq!(serde_json::from_str::<Utf8BytesMut>(&json).is_ok(), grows);
    assert_eq!(
      serde_json::from_str::<Utf8BytesMutN<0>>(&json).is_ok(),
      grows
    );
    assert!(serde_json::from_str::<Utf8BytesMutN<WORD>>(&json).is_err());
  }

  let static_val = Utf8Bytes::from_static(LONG);
  assert_ser_tokens(&static_val, &[Token::Str(LONG)]);
  assert_eq!(serde_json::to_string(&static_val).unwrap(), json);
}
