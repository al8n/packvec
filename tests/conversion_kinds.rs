//! Why a conversion is refused: each pair of a conversion and a kind in the table of
//! [`ConversionErrorKind`]. `tests/allocators.rs` has the proof that the value comes back whole.
#![cfg(any(feature = "std", feature = "alloc"))]

mod support;

use packvec::{
  Bytes, BytesMut, ConversionError,
  ConversionErrorKind::{self, AllocError, ReadOnly, Shared, Unrepresentable},
  LocalThinVec, LocalVecN, TryReserveError, VecMutN,
};
#[cfg(packvec_atomic)]
use packvec::{
  Global, InlineSize, ThinVec, Utf8Bytes, Utf8BytesMutN, Utf8BytesN, Vec as Handle, VecN,
};
use std::sync::Arc;
use support::{Book, Ledger};

const WORD: usize = size_of::<usize>();
const LEN: usize = 100;

/// A vector without spare capacity, so that a handle over it asks for a block.
fn vector(book: &Arc<Book>) -> Vec<u8, Ledger> {
  let mut values = Vec::with_capacity_in(LEN, book.ledger());
  values.resize(LEN, 7);
  assert_eq!(values.capacity(), LEN);
  values
}

/// The value that comes back with an error of this kind.
#[track_caller]
fn refused<T, V>(result: Result<T, ConversionError<V>>, kind: ConversionErrorKind) -> V {
  match result {
    Ok(_) => panic!("the conversion was made, and not refused as {kind:?}"),
    Err(error) => {
      assert_eq!(error.kind(), kind);
      error.into_value()
    }
  }
}

/// As [`refused`], for a conversion whose first request for memory is refused.
#[track_caller]
fn starved<T, V>(book: &Book, convert: impl FnOnce() -> Result<T, ConversionError<V>>) -> V {
  book.refuse(Some(0));
  let value = refused(convert(), AllocError);
  book.refuse(None);
  value
}

#[test]
fn each_kind_has_words_of_its_own() {
  for (kind, words) in [
    (Unrepresentable, "the target cannot hold the value"),
    (Shared, "other handles share the storage"),
    (ReadOnly, "the storage is read-only"),
    (AllocError, &*TryReserveError::AllocError.to_string()),
  ] {
    assert_eq!(kind.to_string(), words);
  }
}

#[test]
fn a_local_handle_or_a_buffer_has_no_room_or_no_memory() {
  type Small<A> = LocalVecN<u8, { 2 * WORD }, A>;
  type Large<A> = LocalVecN<u8, { 4 * WORD }, A>;
  let book = Book::new();

  let values = refused(Small::try_from_vec(vector(&book)), Unrepresentable);
  let values = refused(
    VecMutN::<u8, WORD, _>::try_from_vec(values),
    Unrepresentable,
  );
  let values = starved(&book, || Large::try_from_vec(values));
  let values = starved(&book, || BytesMut::try_from_vec(values));
  assert_eq!(values, [7; LEN]);

  let owner = refused(
    Small::try_from_owner_in([7; LEN], book.ledger()),
    Unrepresentable,
  );
  let owner = starved(&book, || Large::try_from_owner_in(owner, book.ledger()));
  assert_eq!(owner, [7; LEN]);

  drop(values);
  book.check();
}

#[cfg(packvec_atomic)]
#[test]
fn a_shared_handle_has_no_room_or_no_memory() {
  type One<A> = VecN<u8, WORD, A>;
  type Two<A> = VecN<u8, { 2 * WORD }, A>;
  let book = Book::new();

  let values = refused(One::try_from_vec(vector(&book)), Unrepresentable);
  let values = refused(One::try_from_shared_vec(values), Unrepresentable);
  let values = values.into_boxed_slice();
  let values = refused(One::try_from_boxed_slice(values), Unrepresentable);
  let values = refused(One::try_from(values), Unrepresentable);

  let mut values = values.into_vec();
  values = starved(&book, || Two::try_from_vec(values));
  values = starved(&book, || Two::try_from_shared_vec(values));
  values = starved(&book, || Bytes::try_from_vec(values));
  values = starved(&book, || Bytes::try_from_shared_vec(values));
  let values = values.into_boxed_slice();
  let values = starved(&book, || Bytes::try_from_boxed_slice(values));
  let values = starved(&book, || Bytes::try_from(values));
  assert_eq!(*values, [7; LEN]);

  let owner = refused(
    Two::try_from_owner_in([7; LEN], book.ledger()),
    Unrepresentable,
  );
  let owner = starved(&book, || Bytes::try_from_owner_in(owner, book.ledger()));
  assert_eq!(owner, [7; LEN]);

  let owner = refused(
    Utf8BytesN::<{ 2 * WORD }, _>::try_from_owner_in("text", book.ledger()),
    Unrepresentable,
  );
  let owner = starved(&book, || Utf8Bytes::try_from_owner_in(owner, book.ledger()));
  assert_eq!(owner, "text");

  drop(values);
  book.check();
}

/// A handle over a vector or a frozen buffer waits for its peers, and then needs memory.
#[cfg(packvec_atomic)]
#[test]
fn an_immutable_handle_is_shared_or_lacks_memory() {
  fn check<S: InlineSize>(book: &Arc<Book>, handle: Handle<u8, S, Ledger>) {
    let peer = handle.clone();
    let handle = refused(handle.try_into_mut_in(book.ledger()), Shared);
    let handle = refused(handle.try_into_vec_in(book.ledger()), Shared);
    drop(peer);
    let handle = starved(book, || handle.try_into_mut_in(book.ledger()));
    let peer = handle.clone();
    drop(handle);
    let buffer = peer.try_into_mut_in(book.ledger()).unwrap();
    assert_eq!(buffer.as_slice(), [7; LEN]);
  }

  fn check_vec<S: InlineSize>(book: &Arc<Book>, handle: Handle<u8, S, Ledger>) {
    drop(handle.clone());
    let values = handle.try_into_vec_in(book.ledger()).unwrap();
    assert_eq!(values, [7; LEN]);
  }

  macro_rules! at_each_budget {
    ($book:expr, $($budget:expr),+) => {$(
      let adopted = || VecN::<u8, { $budget }, _>::try_from_vec(vector($book)).unwrap();
      let frozen = || VecMutN::<u8, { $budget }, _>::try_from_vec(vector($book)).unwrap().freeze();
      check($book, adopted());
      check($book, frozen());
      check_vec($book, adopted());
      check_vec($book, frozen());
    )+};
  }
  let book = Book::new();
  at_each_budget!(&book, 2 * WORD, 3 * WORD, 4 * WORD, 136);

  let text = Utf8Bytes::copy_from_str_in(&"text ".repeat(20), book.ledger());
  let peer = text.clone();
  let text = refused(text.try_into_mut_in(book.ledger()), Shared);
  drop(peer);
  let text = starved(&book, || text.try_into_mut_in(book.ledger()));
  text.try_into_mut_in(book.ledger()).unwrap();

  // Without a peer a vector takes the buffer over. Only these two need a new one.
  let inline = Bytes::copy_from_slice_in(b"inline", book.ledger());
  starved(&book, || inline.try_into_vec_in(book.ledger()));
  let mut left = BytesMut::try_from_vec(vector(&book)).unwrap();
  let right = left.split_off(LEN / 2);
  let left = left.freeze();
  let left = starved(&book, || left.try_into_vec_in(book.ledger()));
  assert_eq!(left.try_into_vec_in(book.ledger()).unwrap(), [7; LEN / 2]);

  drop(right);
  book.check();
}

/// Nothing changes that for these handles, so they do not say that they are shared.
#[cfg(packvec_atomic)]
#[test]
fn storage_that_is_not_the_handles_own_is_read_only() {
  fn check<S: InlineSize>(handle: Handle<u8, S>) {
    for handle in [handle.clone(), handle] {
      let handle = refused(handle.try_into_mut_in(Global), ReadOnly);
      let handle = refused(handle.try_into_vec_in(Global), ReadOnly);
      assert_eq!(handle.as_slice(), [7; LEN]);
    }
  }

  macro_rules! at_each_budget {
    ($($budget:expr),+) => {$(
      check(VecN::<u8, { $budget }>::try_from_static(&[7; LEN]).unwrap());
      check(VecN::<u8, { $budget }>::try_from_arc(Arc::from([7; LEN])).unwrap());
      check(VecN::<u8, { $budget }>::try_from_owner_in([7; LEN], Global).unwrap());
    )+};
  }
  at_each_budget!(3 * WORD, 4 * WORD, 136);

  for text in [
    Utf8Bytes::from_static("text"),
    Utf8Bytes::from_owner("text"),
  ] {
    let text = refused(text.try_into_mut_in(Global), ReadOnly);
    assert_eq!(text.as_str(), "text");
  }
}

#[cfg(packvec_atomic)]
#[test]
fn a_two_word_buffer_waits_for_its_siblings_unless_the_start_is_theirs() {
  type Buffer<A> = VecMutN<u8, { 2 * WORD }, A>;
  type Text<A> = Utf8BytesMutN<{ 2 * WORD }, A>;
  let book = Book::new();

  let mut left = Buffer::try_from_vec(vector(&book)).unwrap();
  let right = left.split_off(LEN / 2);
  let left = refused(left.try_freeze(), Shared);
  let left = refused(left.try_freeze_shared(), Shared);
  let right = refused(right.try_freeze(), Unrepresentable);
  let right = refused(right.try_freeze_shared(), Unrepresentable);
  drop(right);
  assert_eq!(left.try_freeze().unwrap().as_slice(), [7; LEN / 2]);

  let mut right = Buffer::try_from_vec(vector(&book)).unwrap();
  drop(right.split_to(LEN / 2));
  refused(right.try_freeze(), Unrepresentable);

  let buffer = Buffer::try_from_vec(vector(&book)).unwrap();
  let buffer = starved(&book, || buffer.try_freeze());
  let buffer = starved(&book, || buffer.try_freeze_shared());
  assert_eq!(buffer.freeze().as_slice(), [7; LEN]);

  let text = || Text::try_copy_from_str_in(&"text ".repeat(20), book.ledger()).unwrap();
  let mut left = text();
  let right = left.split_off(50);
  let left = refused(left.try_freeze(), Shared);
  let left = refused(left.try_freeze_shared(), Shared);
  let right = refused(right.try_freeze(), Unrepresentable);
  let right = refused(right.try_freeze_shared(), Unrepresentable);
  drop(left);
  drop(refused(right.try_freeze(), Unrepresentable));

  // Inline elements have no block, and a handle of so few words no place for one.
  let inline = Buffer::try_copy_from_slice_in(b"inline", book.ledger()).unwrap();
  refused(inline.try_freeze_shared(), Unrepresentable);
  let inline = VecMutN::<u8, WORD, _>::try_copy_from_slice_in(b"abc", book.ledger()).unwrap();
  refused(inline.try_freeze_shared(), Unrepresentable);

  book.check();
}

#[cfg(packvec_atomic)]
#[test]
fn a_wider_buffer_does_not_wait_and_needs_memory() {
  let book = Book::new();
  let mut left = BytesMut::try_from_vec(vector(&book)).unwrap();
  let right = left.split_off(LEN / 2);
  let left = starved(&book, || left.try_freeze());
  let left = starved(&book, || left.try_freeze_shared());
  let (left, right) = (left.try_freeze().unwrap(), right.try_freeze().unwrap());
  assert_eq!((left.len(), right.len()), (LEN / 2, LEN / 2));

  let mut text = Utf8BytesMutN::<{ 4 * WORD }, _>::new_in(book.ledger());
  text.push_str(&"text ".repeat(20));
  let text = starved(&book, || text.try_freeze());
  let text = starved(&book, || text.try_freeze_shared());
  assert_eq!(text.freeze().len(), 100);

  drop((left, right));
  book.check();
}

macro_rules! a_thin_handle {
  ($($(#[$attribute:meta])* $name:ident: $handle:ident;)+) => {$(
    $(#[$attribute])*
    #[test]
    fn $name() {
      let book = Book::new();

      // The length of a block has to fit, and a vector of units can be longer.
      let units = refused($handle::try_from_vec(vec![(); usize::MAX]), Unrepresentable);
      let units = units.into_boxed_slice();
      let units = refused($handle::try_from_boxed_slice(units), Unrepresentable);
      assert_eq!(units.len(), usize::MAX);

      let values = vector(&book);
      let values = starved(&book, || $handle::try_from_vec(values));
      let values = values.into_boxed_slice();
      let values = starved(&book, || $handle::try_from_boxed_slice(values));

      let handle = $handle::try_from_boxed_slice(values).unwrap();
      let peer = handle.clone();
      let handle = refused(handle.try_unwrap_into_vec(), Shared);
      drop(peer);
      let handle = starved(&book, || handle.try_unwrap_into_vec());
      assert_eq!(handle.try_unwrap_into_vec().unwrap(), [7; LEN]);

      let empty = $handle::<u8, Ledger>::new_in(book.ledger());
      let empty = refused(empty.try_unwrap_into_vec(), Unrepresentable);
      assert!(empty.is_empty());

      book.check();
    }
  )+};
}
a_thin_handle! {
  #[cfg(packvec_atomic)]
  a_thin_handle_is_empty_shared_or_lacks_memory: ThinVec;
  a_local_thin_handle_is_empty_shared_or_lacks_memory: LocalThinVec;
}

#[cfg(not(packvec_atomic))]
#[test]
fn without_shared_ownership_a_buffer_stays_mutable_and_a_static_slice_read_only() {
  let book = Book::new();
  let buffer = BytesMut::try_from_vec(vector(&book)).unwrap();
  let buffer = refused(buffer.try_freeze(), Unrepresentable);
  assert_eq!(buffer.as_slice(), [7; LEN]);

  let fixed = Bytes::from_static_in(&[7; LEN], book.ledger());
  let fixed = refused(fixed.try_into_mut_in(book.ledger()), ReadOnly);
  let fixed = refused(fixed.try_into_vec_in(book.ledger()), ReadOnly);
  assert_eq!(fixed.as_slice(), [7; LEN]);

  drop(buffer);
  book.check();
}
