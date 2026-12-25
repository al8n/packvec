//! The integrations that read a handle, over a caller's allocator.
#![cfg(any(feature = "std", feature = "alloc"))]

mod support;

#[cfg(all(
  packvec_atomic,
  any(feature = "serde", feature = "borsh", feature = "vitrina")
))]
use packvec::Utf8Bytes;
#[cfg(any(feature = "serde", feature = "borsh", feature = "vitrina"))]
use packvec::Utf8BytesMut;
use packvec::{Allocator, BytesMut, DefaultSize, LocalThinVec, LocalVec};
#[cfg(packvec_atomic)]
use packvec::{Bytes, ThinVec};
use support::{Book, Ledger};

const TEXT: &str = "a text that is longer than the inline capacity of the default budget";

fn vector<A: Allocator>(alloc: A) -> Vec<u8, A> {
  let mut values = Vec::with_capacity_in(TEXT.len(), alloc);
  values.extend_from_slice(TEXT.as_bytes());
  values
}

fn local(alloc: Ledger) -> LocalVec<u8, DefaultSize, Ledger> {
  LocalVec::try_from_vec(vector(alloc)).unwrap()
}

fn buffer(alloc: Ledger) -> BytesMut<Ledger> {
  BytesMut::try_copy_from_slice_in(TEXT.as_bytes(), alloc).unwrap()
}

#[cfg(feature = "serde")]
#[test]
fn an_arenas_handle_serializes_with_serde_as_any_other() {
  use serde_test::{Token, assert_ser_tokens};
  let book = Book::new();
  let bytes = [Token::Bytes(TEXT.as_bytes())];
  let text = [Token::Str(TEXT)];
  assert_ser_tokens(&BytesMut::from(TEXT.as_bytes()), &bytes);
  assert_ser_tokens(&buffer(book.ledger()), &bytes);
  assert_ser_tokens(&local(book.ledger()), &bytes);
  assert_ser_tokens(
    &Utf8BytesMut::try_copy_from_str_in(TEXT, book.ledger()).unwrap(),
    &text,
  );
  #[cfg(packvec_atomic)]
  {
    assert_ser_tokens(
      &Bytes::copy_from_slice_in(TEXT.as_bytes(), book.ledger()),
      &bytes,
    );
    assert_ser_tokens(&Utf8Bytes::copy_from_str_in(TEXT, book.ledger()), &text);
  }
  book.check();
}

#[cfg(feature = "borsh")]
#[test]
fn an_arenas_handle_serializes_with_borsh_as_any_other() {
  use borsh::BorshSerialize;
  fn written(value: &impl BorshSerialize) -> Vec<u8> {
    let mut out = Vec::new();
    value.serialize(&mut out).unwrap();
    out
  }
  let book = Book::new();
  // Bytes and text have one form.
  let expected = written(&BytesMut::from(TEXT.as_bytes()));
  assert_eq!(written(&buffer(book.ledger())), expected);
  assert_eq!(written(&local(book.ledger())), expected);
  let text = Utf8BytesMut::try_copy_from_str_in(TEXT, book.ledger()).unwrap();
  assert_eq!(written(&text), expected);
  drop(text);
  #[cfg(packvec_atomic)]
  {
    let bytes = Bytes::copy_from_slice_in(TEXT.as_bytes(), book.ledger());
    assert_eq!(written(&bytes), expected);
    let text = Utf8Bytes::copy_from_str_in(TEXT, book.ledger());
    assert_eq!(written(&text), expected);
  }
  book.check();
}

#[cfg(feature = "vitrina")]
#[test]
fn vitrina_walks_an_arenas_handle() {
  use vitrina::{ConstViewableMut, Nested, Viewable, ViewableMut};

  fn walk<L: Nested<Inside = u8> + Viewable>(handle: &L) {
    let mut seen = Vec::new();
    assert!(!L::visit(handle, &mut |byte: &u8| {
      seen.push(*byte);
      false
    }));
    assert_eq!(seen, TEXT.as_bytes());
    let mut count = 0;
    assert!(L::visit(handle, &mut |byte: &u8| {
      count += 1;
      *byte == b't'
    }));
    assert_eq!(Some(count - 1), TEXT.find('t'));
  }
  fn viewable<T: Viewable + ViewableMut>(_: &T) {}
  fn constant<T: ConstViewableMut>(_: &T) {}

  let book = Book::new();
  walk(&buffer(book.ledger()));
  walk(&local(book.ledger()));
  constant(&local(book.ledger()));
  viewable(&Utf8BytesMut::try_copy_from_str_in(TEXT, book.ledger()).unwrap());
  #[cfg(packvec_atomic)]
  {
    let bytes = Bytes::copy_from_slice_in(TEXT.as_bytes(), book.ledger());
    walk(&bytes);
    constant(&bytes);
    constant(&Utf8Bytes::copy_from_str_in(TEXT, book.ledger()));
  }
  book.check();
}

#[test]
fn handles_compare_over_two_allocators() {
  macro_rules! both {
    ($left:expr, $right:expr) => {
      assert!($left == $right);
      assert!($right == $left);
      assert_eq!($left.partial_cmp(&$right), Some(std::cmp::Ordering::Equal));
    };
  }
  let book = Book::new();
  let local_thin = LocalThinVec::from(vector(book.ledger()));
  let mutable = buffer(book.ledger());
  let local = local(book.ledger());

  let plain_local_thin = LocalThinVec::from(vector(packvec::Global));
  let plain_mutable = BytesMut::from(TEXT.as_bytes());
  let plain_local = LocalVec::<u8>::from_owner(TEXT.as_bytes());

  both!(local_thin, plain_local_thin);
  both!(local_thin, plain_mutable);
  both!(plain_local_thin, mutable);
  both!(local_thin, plain_local);
  both!(plain_local_thin, local);
  both!(mutable, plain_mutable);
  #[cfg(packvec_atomic)]
  {
    let bytes = Bytes::copy_from_slice_in(TEXT.as_bytes(), book.ledger());
    let plain_bytes = Bytes::copy_from_slice(TEXT.as_bytes());
    both!(bytes, plain_bytes);
    both!(bytes, plain_mutable);
    both!(plain_bytes, mutable);

    let thin = ThinVec::from(vector(book.ledger()));
    let plain_thin = ThinVec::from(vector(packvec::Global));
    both!(thin, plain_thin);
    both!(thin, plain_local_thin);
    both!(plain_thin, local_thin);
    both!(thin, plain_mutable);
    both!(plain_thin, mutable);
    both!(thin, plain_local);
    both!(plain_thin, local);
    both!(thin, plain_bytes);
    both!(plain_thin, bytes);
    both!(local_thin, plain_bytes);
    both!(plain_local_thin, bytes);
  }
  let other = LocalThinVec::<u8>::from(vec![1]);
  assert!(other != local_thin && local_thin != other);
  drop((local_thin, mutable, local));
  book.check();
}
