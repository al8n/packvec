//! The `cower` integration: cows whose owned half is a handle, immutable under `Packed` and mutable
//! under `PackedMut`.

#![cfg(feature = "cower")]

use cower::{Cow, CowRepr};
#[cfg(packvec_atomic)]
use packvec::Bytes;
#[cfg(any(feature = "std", feature = "alloc"))]
use packvec::BytesMut;
#[cfg(packvec_atomic)]
use packvec::typenum::U0;
use packvec::{AssocInlineSize, Packed, PackedMut, Utf8Bytes, Utf8BytesMut, Utf8Vec, Utf8VecMut};
use std::{
  collections::hash_map::DefaultHasher,
  hash::{Hash, Hasher},
};

// The budget of one word, whose handles hold only what fits inline.
type OneWord = <[u8; size_of::<usize>()] as AssocInlineSize>::Size;

// Longer than every inline capacity of the default budget.
const LONG: &str = "a text that is longer than the inline capacity of the default budget";

fn hash<T: Hash + ?Sized>(value: &T) -> u64 {
  let mut hasher = DefaultHasher::new();
  value.hash(&mut hasher);
  hasher.finish()
}

fn requests(run: impl FnOnce()) -> u64 {
  allocation_counter::measure(run).count_total
}

#[test]
fn a_borrow_stays_a_borrow() {
  let source = LONG.to_owned();
  let mut copies = None;
  let count = requests(|| {
    let text: Cow<'_, str, Packed> = Cow::borrowed(&source);
    copies = Some((text.clone(), text));
  });
  assert_eq!(count, 0);
  let (clone, text) = copies.unwrap();
  for cow in [clone, text] {
    assert!(cow.is_borrowed());
    assert!(core::ptr::eq(cow.as_borrowed().unwrap(), source.as_str()));
  }
}

#[cfg(packvec_atomic)]
#[test]
fn a_short_copy_is_inline() {
  let source = String::from("tea");
  let count = requests(|| {
    let text: Cow<'_, str, Packed> = Cow::borrowed(&source);
    let bytes: Cow<'_, [u8], Packed> = Cow::borrowed(source.as_bytes());
    let text: Utf8Bytes = text.into_owned();
    let bytes: Bytes = bytes.into_owned();
    assert_eq!(text.clone(), "tea");
    assert_eq!(bytes.clone(), *b"tea");
  });
  assert_eq!(count, 0);
}

#[cfg(packvec_atomic)]
#[test]
fn a_long_copy_asks_once_and_its_clones_never() {
  let source = LONG.to_owned();
  let mut text: Cow<'_, str, Packed> = Cow::borrowed(&source);
  let count = requests(|| {
    text.to_mut();
  });
  assert_eq!(count, 1);
  assert!(text.is_owned());
  assert_ne!(text.as_ref().as_ptr(), source.as_ptr());

  let count = requests(|| {
    let clone = text.clone();
    assert_eq!(clone.as_ref().as_ptr(), text.as_ref().as_ptr());
    let owned = clone.into_owned();
    assert_eq!(owned.as_ptr(), text.as_ref().as_ptr());
  });
  assert_eq!(count, 0);

  let elements = [7_u32; 64];
  let list: Cow<'_, [u32], Packed> = Cow::borrowed(&elements);
  let mut owned = None;
  assert_eq!(requests(|| owned = Some(list.into_owned())), 1);
  let owned = owned.unwrap();
  assert_eq!(requests(|| drop(owned.clone())), 0);
  assert_eq!(owned.as_slice(), elements);
}

// One word promotes nothing by itself: the caller copies, and learns that it did not fit.
#[test]
fn a_small_budget_takes_a_copy_that_the_caller_made() {
  let copy = Utf8Vec::<OneWord>::try_copy_from_str("tea").unwrap();
  let text: Cow<'_, str, Packed<OneWord>> = Cow::owned(copy);
  assert_eq!(text.clone(), text);
  assert_eq!(text, "tea");
  assert!(Utf8Vec::<OneWord>::try_copy_from_str(LONG).is_err());
  let borrowed: Cow<'_, str, Packed<OneWord>> = Cow::borrowed(LONG);
  assert!(borrowed.clone().is_borrowed());
  assert!(borrowed != text);
}

#[cfg(packvec_atomic)]
#[test]
fn a_budget_without_inline_bytes_copies_into_shared_storage() {
  let text: Cow<'_, str, Packed<U0>> = Cow::borrowed("tea");
  let owned = text.into_owned();
  assert_eq!(owned, "tea");
}

#[cfg(packvec_atomic)]
#[test]
fn to_mut_gives_the_immutable_handle() {
  let mut text: Cow<'_, str, Packed> = Cow::borrowed("teapot");
  text.to_mut().truncate(3);
  assert!(text.is_owned());
  assert_eq!(text, "tea");

  let mut list: Cow<'_, [u8], Packed> = Cow::from(b"teapot");
  list.to_mut().advance(3);
  assert_eq!(list.as_ref(), b"pot");
}

#[test]
fn equality_hash_and_formatting_are_the_contents() {
  let borrowed: Cow<'_, str, Packed> = Cow::borrowed("tea");
  let owned: Cow<'_, str, Packed> = Cow::owned(Utf8Bytes::from("tea"));
  assert_eq!(borrowed, owned);
  assert_eq!(owned, "tea");
  assert_eq!(hash(&borrowed), hash("tea"));
  assert_eq!(hash(&owned), hash("tea"));
  assert_eq!(owned.to_string(), "tea");
  assert_eq!(format!("{borrowed:?} {owned:?}"), "\"tea\" \"tea\"");
  let greater: Cow<'_, str, Packed> = Cow::borrowed("tee");
  assert!(owned < greater);

  match owned.into_repr() {
    CowRepr::Owned(value) => assert_eq!(value, "tea"),
    CowRepr::Borrowed(_) => panic!("an owned cow"),
  }
  let empty: Cow<'_, str, Packed> = Cow::default();
  assert!(empty.is_owned() && empty.is_empty());
}

#[test]
fn a_mutable_borrow_stays_a_borrow() {
  let source = LONG.to_owned();
  let count = requests(|| {
    let text: Cow<'_, str, PackedMut> = Cow::borrowed(&source);
    let clone = text.clone();
    assert!(clone.is_borrowed());
    assert!(core::ptr::eq(clone.as_borrowed().unwrap(), source.as_str()));
  });
  assert_eq!(count, 0);
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn a_short_mutable_copy_is_edited_inline() {
  let source = String::from("tea");
  let count = requests(|| {
    let mut text: Cow<'_, str, PackedMut> = Cow::borrowed(&source);
    text.to_mut().push_str("pot");
    let mut clone = text.clone();
    clone.to_mut().make_ascii_uppercase();
    assert_eq!(text, "teapot");
    assert_eq!(clone, "TEAPOT");

    let bytes: Cow<'_, [u8], PackedMut> = Cow::borrowed(source.as_bytes());
    let mut bytes: BytesMut = bytes.into_owned();
    bytes.extend_from_slice(b"cup");
    assert_eq!(bytes.as_slice(), b"teacup");

    let mut list: Cow<'_, [u32], PackedMut> = Cow::borrowed(&[1, 2]);
    list.to_mut().as_mut_slice()[0] = 3;
    assert_eq!(list.as_ref(), [3, 2]);
  });
  assert_eq!(count, 0);
  assert_eq!(source, "tea");
}

// A heap buffer is two requests: its block and its elements.
#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn a_clone_of_a_long_mutable_copy_copies() {
  let source = LONG.to_owned();
  let mut text: Cow<'_, str, PackedMut> = Cow::borrowed(&source);
  let count = requests(|| {
    text.to_mut();
  });
  assert_eq!(count, 2);
  assert!(text.is_owned());

  let mut clone = None;
  assert_eq!(requests(|| clone = Some(text.clone())), 2);
  let mut clone = clone.unwrap();
  assert_ne!(clone.as_ref().as_ptr(), text.as_ref().as_ptr());

  let count = requests(|| clone.to_mut().make_ascii_uppercase());
  assert_eq!(count, 0);
  assert_eq!(clone.as_ref(), LONG.to_ascii_uppercase());
  assert_eq!(text, LONG);
  assert_eq!(source, LONG);

  clone.to_mut().push('!');
  assert!(clone.ends_with('!'));
  let owned: Utf8BytesMut = text.into_owned();
  assert_eq!(owned.as_str(), LONG);

  let elements = [7_u32; 64];
  let mut list: Cow<'_, [u32], PackedMut> = Cow::borrowed(&elements);
  assert_eq!(
    requests(|| {
      list.to_mut();
    }),
    2
  );
  let mut other = list.clone();
  other.to_mut().as_mut_slice()[0] = 8;
  assert_eq!(list.as_ref(), elements);
  assert_eq!(other.as_ref()[0], 8);
}

// No buffer grows here, so `into_owned` is not there, and the fallible form is.
#[cfg(not(any(feature = "std", feature = "alloc")))]
#[test]
fn a_mutable_copy_without_an_allocator_can_fail() {
  let short: Cow<'_, str, PackedMut> = Cow::borrowed("tea");
  assert_eq!(short.try_into_owned().unwrap(), *"tea");
  let mut long: Cow<'_, str, PackedMut> = Cow::borrowed(LONG);
  assert!(long.try_to_mut().is_err());
  assert!(long.is_borrowed());
}

#[test]
fn a_small_mutable_budget_takes_a_copy_that_the_caller_made() {
  let copy = Utf8VecMut::<OneWord>::try_copy_from_str("te").unwrap();
  let text: Cow<'_, str, PackedMut<OneWord>> = Cow::owned(copy);
  assert_eq!(text.clone(), text);
  assert_eq!(text, "te");
  assert!(Utf8VecMut::<OneWord>::try_copy_from_str(LONG).is_err());
}

#[test]
fn mutable_cows_compare_hash_and_format_by_their_contents() {
  let borrowed: Cow<'_, str, PackedMut> = Cow::borrowed("tea");
  let owned: Cow<'_, str, PackedMut> = Cow::owned(Utf8BytesMut::try_copy_from_str("tea").unwrap());
  assert_eq!(borrowed, owned);
  assert_eq!(hash(&owned), hash("tea"));
  assert_eq!(owned.to_string(), "tea");
  assert_eq!(format!("{borrowed:?} {owned:?}"), "\"tea\" \"tea\"");
}
