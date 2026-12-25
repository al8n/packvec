//! `Vec::blank` and `Utf8Vec::blank`: allocator-free `const` empty handles across budgets and
//! allocators, including non-`Default` and borrowed allocators.

#![allow(
  clippy::declare_interior_mutable_const,
  clippy::borrow_interior_mutable_const,
  reason = "each constant is an empty handle that no use mutates"
)]

mod support;

use packvec::{
  Allocator, DefaultAlloc, DefaultSize, InlineSize, Utf8Vec, Vec as Handle, VecN,
  typenum::{U0, U8, U16, U24, U64},
};
use support::{Book, Bump, Ledger, Token};

const fn make_vec<T, S: InlineSize, A: Allocator>() -> Handle<T, S, A> {
  Handle::blank()
}

const fn make_utf8<S: InlineSize, A: Allocator>() -> Utf8Vec<S, A> {
  Utf8Vec::blank()
}

const DEFAULT_VEC: Handle<u8, DefaultSize, DefaultAlloc> = Handle::blank();
const ZERO_VEC: Handle<String, U0, Ledger> = Handle::blank();
const TOKEN_VEC: Handle<u16, U24, Token> = Handle::blank();
const WIDE_VEC: Handle<u8, U64, Token> = make_vec();
const ONE_WORD_VEC: VecN<u8, 8, Ledger> = Handle::blank();
const TWO_WORD_VEC: Handle<u8, U16, Ledger> = Handle::blank();
const DEFAULT_UTF8: Utf8Vec<DefaultSize, DefaultAlloc> = Utf8Vec::blank();
const ZERO_UTF8: Utf8Vec<U0, Ledger> = Utf8Vec::blank();
const TOKEN_UTF8: Utf8Vec<U24, Token> = make_utf8();
const ONE_WORD_UTF8: Utf8Vec<U8, Ledger> = Utf8Vec::blank();

#[test]
fn const_blank_handles_are_empty_and_hold_no_allocator() {
  assert!(DEFAULT_VEC.is_empty() && DEFAULT_VEC.allocator().is_none());
  assert!(ZERO_VEC.is_empty() && ZERO_VEC.allocator().is_none());
  assert!(TOKEN_VEC.is_empty() && TOKEN_VEC.allocator().is_none());
  assert!(WIDE_VEC.is_empty() && WIDE_VEC.allocator().is_none());
  assert!(ONE_WORD_VEC.is_empty() && ONE_WORD_VEC.allocator().is_none());
  assert!(TWO_WORD_VEC.is_empty() && TWO_WORD_VEC.allocator().is_none());
  assert!(DEFAULT_UTF8.is_empty() && DEFAULT_UTF8.allocator().is_none());
  assert!(ZERO_UTF8.is_empty() && ZERO_UTF8.allocator().is_none());
  assert!(TOKEN_UTF8.is_empty() && TOKEN_UTF8.allocator().is_none());
  assert!(ONE_WORD_UTF8.is_empty() && ONE_WORD_UTF8.allocator().is_none());
}

#[test]
fn blank_works_for_borrowed_non_default_allocators_without_allocating() {
  fn empty_pair<A: Allocator>() -> (Handle<String, U0, A>, Utf8Vec<DefaultSize, A>) {
    (Handle::blank(), Utf8Vec::blank())
  }

  let arena = Bump::new();
  let (vec_ref, utf8_ref) = empty_pair::<&Bump>();
  assert!(vec_ref.is_empty() && vec_ref.allocator().is_none());
  assert!(utf8_ref.is_empty() && utf8_ref.allocator().is_none());
  assert_eq!(arena.live_blocks(), 0);

  let book = Book::new();
  {
    let (vec_ledger, utf8_ledger) = empty_pair::<Ledger>();
    assert!(vec_ledger.is_empty() && vec_ledger.allocator().is_none());
    assert!(utf8_ledger.is_empty() && utf8_ledger.allocator().is_none());
    assert_eq!(book.requests(), 0);
  }
  book.check();
}
