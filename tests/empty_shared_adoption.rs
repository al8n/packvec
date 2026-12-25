//! Empty vectors and boxed slices with `capacity == 0` return the empty handle in
//! `try_from_shared_vec` and `try_from_boxed_slice` for every allocator (issue #46).

#![cfg(packvec_atomic)]

mod support;

use packvec::{
  AssocInlineSize, DefaultSize, InlineSize, Vec as Handle,
  typenum::{U0, U64},
};
use support::{Book, Ledger, TlsBump};

const WORD: usize = size_of::<usize>();
type TwoWord = <[u8; 2 * WORD] as AssocInlineSize>::Size;
type ThreeWord = <[u8; 3 * WORD] as AssocInlineSize>::Size;

fn check_global<S: InlineSize>() {
  let vec: Vec<u32> = Vec::new();
  let base = vec.as_ptr();
  let mut handle = None;
  let adopt = allocation_counter::measure(|| {
    handle = Some(Handle::<u32, S>::try_from_shared_vec(vec).unwrap());
  });
  assert_eq!(adopt.count_total, 0);
  let handle = handle.unwrap();
  assert!(handle.is_empty());
  assert!(handle.allocator().is_none());
  assert!(handle.is_unique());

  let mut clone = None;
  let cloned = allocation_counter::measure(|| {
    clone = Some(handle.clone());
  });
  assert_eq!(cloned.count_total, 0);
  drop(clone);

  let mut recovered = None;
  let take = allocation_counter::measure(|| {
    recovered = Some(handle.try_into_vec().ok().unwrap());
  });
  assert_eq!(take.count_total, 0);
  let recovered = recovered.unwrap();
  assert_eq!(
    (recovered.as_ptr(), recovered.len(), recovered.capacity()),
    (base, 0, 0)
  );

  let boxed: Box<[u32]> = Vec::<u32>::new().into_boxed_slice();
  let base = boxed.as_ptr();
  let mut handle = None;
  let adopt = allocation_counter::measure(|| {
    handle = Some(Handle::<u32, S>::try_from_boxed_slice(boxed).unwrap());
  });
  assert_eq!(adopt.count_total, 0);
  let handle = handle.unwrap();
  assert!(handle.is_empty());
  assert!(handle.allocator().is_none());

  let mut clone = None;
  let cloned = allocation_counter::measure(|| {
    clone = Some(handle.clone());
  });
  assert_eq!(cloned.count_total, 0);
  drop(clone);

  let mut recovered = None;
  let take = allocation_counter::measure(|| {
    recovered = Some(handle.try_into_vec().ok().unwrap());
  });
  assert_eq!(take.count_total, 0);
  let recovered = recovered.unwrap();
  assert_eq!(
    (recovered.as_ptr(), recovered.len(), recovered.capacity()),
    (base, 0, 0)
  );

  let mut buf = None;
  let thaw = allocation_counter::measure(|| {
    let empty = Handle::<u32, S>::try_from_shared_vec(Vec::new()).unwrap();
    buf = Some(empty.try_into_mut().ok().unwrap());
  });
  assert_eq!(thaw.count_total, 0);
  assert!(buf.unwrap().is_empty());
}

fn check_sized_allocator<S: InlineSize>() {
  let book = Book::new();

  let vec: Vec<u32, Ledger> = Vec::new_in(book.ledger());
  let base = vec.as_ptr();
  let handle = Handle::<u32, S, Ledger>::try_from_shared_vec(vec).unwrap();
  assert_eq!(book.requests(), 0);
  assert!(handle.is_empty());
  assert!(handle.allocator().is_none());
  assert!(handle.is_unique());
  let clone = handle.clone();
  assert_eq!(book.requests(), 0);
  drop(clone);
  let recovered = handle.try_into_vec_in(book.ledger()).ok().unwrap();
  assert_eq!(book.requests(), 0);
  assert_eq!(
    (recovered.as_ptr(), recovered.len(), recovered.capacity()),
    (base, 0, 0)
  );
  drop(recovered);

  let boxed: Box<[u32], Ledger> = Vec::<u32, Ledger>::new_in(book.ledger()).into_boxed_slice();
  let base = boxed.as_ptr();
  let handle = Handle::<u32, S, Ledger>::try_from_boxed_slice(boxed).unwrap();
  assert_eq!(book.requests(), 0);
  assert!(handle.is_empty());
  assert!(handle.allocator().is_none());
  let clone = handle.clone();
  assert_eq!(book.requests(), 0);
  drop(clone);
  let recovered = handle.try_into_vec_in(book.ledger()).ok().unwrap();
  assert_eq!(book.requests(), 0);
  assert_eq!(
    (recovered.as_ptr(), recovered.len(), recovered.capacity()),
    (base, 0, 0)
  );
  drop(recovered);

  book.check();
}

fn check_zst_allocator<S: InlineSize>() {
  let before = TlsBump::requests();
  let vec: Vec<u32, TlsBump> = Vec::new_in(TlsBump::new());
  let base = vec.as_ptr();
  let handle = Handle::<u32, S, TlsBump>::try_from_shared_vec(vec).unwrap();
  assert_eq!(TlsBump::requests(), before);
  assert!(handle.allocator().is_none());
  let clone = handle.clone();
  assert_eq!(TlsBump::requests(), before);
  drop(clone);
  let recovered = handle.try_into_vec_in(TlsBump::new()).ok().unwrap();
  assert_eq!(TlsBump::requests(), before);
  assert_eq!(
    (recovered.as_ptr(), recovered.len(), recovered.capacity()),
    (base, 0, 0)
  );
  drop(recovered);

  let boxed: Box<[u32], TlsBump> = Vec::<u32, TlsBump>::new_in(TlsBump::new()).into_boxed_slice();
  let base = boxed.as_ptr();
  let handle = Handle::<u32, S, TlsBump>::try_from_boxed_slice(boxed).unwrap();
  assert_eq!(TlsBump::requests(), before);
  assert!(handle.allocator().is_none());
  let clone = handle.clone();
  assert_eq!(TlsBump::requests(), before);
  drop(clone);
  let recovered = handle.try_into_vec_in(TlsBump::new()).ok().unwrap();
  assert_eq!(TlsBump::requests(), before);
  assert_eq!(
    (recovered.as_ptr(), recovered.len(), recovered.capacity()),
    (base, 0, 0)
  );
}

#[test]
fn unallocated_empty_shared_vec_and_boxed_slice_return_empty_handle() {
  check_global::<U0>();
  check_global::<DefaultSize>();
  check_global::<TwoWord>();
  check_global::<ThreeWord>();
  check_global::<U64>();

  check_sized_allocator::<U0>();
  check_sized_allocator::<DefaultSize>();
  check_sized_allocator::<TwoWord>();
  check_sized_allocator::<ThreeWord>();
  check_sized_allocator::<U64>();

  check_zst_allocator::<U0>();
  check_zst_allocator::<DefaultSize>();
  check_zst_allocator::<TwoWord>();
  check_zst_allocator::<ThreeWord>();
  check_zst_allocator::<U64>();
}

#[test]
fn empty_allocated_vector_still_keeps_its_allocation() {
  let book = Book::new();
  let vec: Vec<u32, Ledger> = Vec::with_capacity_in(4, book.ledger());
  let base = vec.as_ptr();
  let cap = vec.capacity();
  assert!(cap >= 4);
  let handle = Handle::<u32, U0, Ledger>::try_from_shared_vec(vec).unwrap();
  assert!(handle.is_empty());
  assert!(handle.allocator().is_some());
  let recovered = handle.try_into_vec_in(book.ledger()).ok().unwrap();
  assert_eq!(
    (recovered.as_ptr(), recovered.len(), recovered.capacity()),
    (base, 0, cap)
  );
  drop(recovered);
  book.check();
}
