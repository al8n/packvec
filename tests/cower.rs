//! The `cower` integration: cows whose owned half is an immutable handle.

#![cfg(feature = "cower")]

use cower::{Cow, CowRepr};
#[cfg(packvec_atomic)]
use packvec::typenum::U0;
use packvec::{Bytes, Packed, Utf8Bytes};
use std::{
  collections::hash_map::DefaultHasher,
  hash::{Hash, Hasher},
};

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

// Without shared ownership a handle holds only what fits inline.
#[cfg(not(packvec_atomic))]
#[test]
#[should_panic(expected = "slice does not fit this handle")]
fn a_long_copy_panics_without_shared_ownership() {
  let text: Cow<'_, str, Packed> = Cow::borrowed(LONG);
  let _ = text.into_owned();
}

#[cfg(packvec_atomic)]
#[test]
fn a_budget_without_inline_bytes_copies_into_shared_storage() {
  let text: Cow<'_, str, Packed<U0>> = Cow::borrowed("tea");
  let owned = text.into_owned();
  assert_eq!(owned, "tea");
}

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
