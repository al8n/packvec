//! The handles over a caller's allocator: each block goes back to the allocator that made it, in
//! every order, with memory refused, and with a panic in a clone or a destructor.
#![cfg(any(feature = "std", feature = "alloc"))]
#![allow(
  clippy::type_complexity,
  reason = "tables of functions, each used where it is written"
)]

mod support;

use packvec::{
  Allocator, BytesMut, BytesMutN, ConversionErrorKind, DefaultSize, InlineSize, LocalThinVec,
  VecMut, WritableSize,
  typenum::{U0, U136},
};
use std::{
  cell::Cell,
  fmt::Debug,
  marker::PhantomData,
  panic::{AssertUnwindSafe, catch_unwind},
  sync::Arc,
};
use support::{Bomb, Book, Bump, Fuse, Ledger, TlsBump};

const WORD: usize = size_of::<usize>();
type Words<const N: usize> = <[u8; N] as packvec::AssocInlineSize>::Size;

type Boxes<A> = VecMut<Box<u64>, U0, A>;

#[allow(
  clippy::vec_box,
  reason = "each element is a heap block, so that a leak or a second drop shows"
)]
fn boxes(numbers: impl IntoIterator<Item = u64>) -> Vec<Box<u64>> {
  numbers.into_iter().map(Box::new).collect()
}

// ---- every sequence of operations, up to a depth ----

/// Where the allocators of one sequence come from.
trait Source {
  type Alloc<'a>: Allocator + Clone
  where
    Self: 'a;
  fn new() -> Self;
  fn alloc(&self) -> Self::Alloc<'_>;
  /// Every block went back to its maker.
  fn check(&self);
}

impl Source for Arc<Book> {
  type Alloc<'a> = Ledger;
  fn new() -> Self {
    Book::new()
  }
  fn alloc(&self) -> Ledger {
    self.ledger()
  }
  fn check(&self) {
    Book::check(self);
  }
}

impl Source for Bump {
  type Alloc<'a> = &'a Bump;
  fn new() -> Self {
    Bump::new()
  }
  fn alloc(&self) -> &Bump {
    self
  }
  fn check(&self) {
    assert_eq!(self.live_blocks(), 0);
  }
}

struct Tls;

impl Source for Tls {
  type Alloc<'a> = TlsBump;
  fn new() -> Self {
    Tls
  }
  fn alloc(&self) -> TlsBump {
    TlsBump::new()
  }
  fn check(&self) {
    assert_eq!(TlsBump::live_blocks(), 0);
  }
}

trait Element: Clone + PartialEq + Debug {
  fn make(n: u8) -> Self;
}

#[repr(align(64))]
#[derive(Clone, Copy, PartialEq, Debug)]
struct Wide(u8);

impl Element for u8 {
  fn make(n: u8) -> Self {
    n
  }
}
impl Element for u16 {
  fn make(n: u8) -> Self {
    n.into()
  }
}
impl Element for usize {
  fn make(n: u8) -> Self {
    n.into()
  }
}
impl Element for () {
  fn make(_: u8) {}
}
impl Element for Wide {
  fn make(n: u8) -> Self {
    Self(n)
  }
}
impl Element for Box<u8> {
  fn make(n: u8) -> Self {
    Box::new(n)
  }
}

/// The choices of one sequence. `next` moves on to the next sequence that differs from it.
#[derive(Default)]
struct Path {
  // Each step's choice, and how many it had.
  steps: Vec<(usize, usize)>,
  at: usize,
}

impl Path {
  fn choose(&mut self, of: usize) -> usize {
    if self.at == self.steps.len() {
      self.steps.push((0, of));
    }
    let (choice, seen) = self.steps[self.at];
    assert_eq!(seen, of, "a sequence runs the same way each time");
    self.at += 1;
    choice
  }

  fn next(&mut self) -> bool {
    self.at = 0;
    while let Some((choice, of)) = self.steps.pop() {
      if choice + 1 < of {
        self.steps.push((choice + 1, of));
        return true;
      }
    }
    false
  }
}

const OPERATIONS: usize = 13;
const HANDLES: usize = 4;

struct Part<T, S: InlineSize, A: Allocator> {
  handle: VecMut<T, S, A>,
  model: Vec<T>,
}

fn step<T: Element, S: WritableSize<T>, A: Allocator + Clone>(
  parts: &mut Vec<Part<T, S, A>>,
  choice: usize,
  next: &mut u8,
  fresh: impl FnOnce() -> A,
) {
  let (operation, index) = (choice % OPERATIONS, choice / OPERATIONS);
  let mut make = || {
    *next += 1;
    T::make(*next)
  };
  if operation == 0 {
    if parts.len() < HANDLES {
      parts.push(Part {
        handle: VecMut::with_capacity_in(4, fresh()),
        model: Vec::new(),
      });
    }
    return;
  }
  let room = parts.len() < HANDLES;
  let joined = operation == 1 && index + 1 < parts.len();
  if joined {
    let right = parts.remove(index + 1);
    let left = &mut parts[index];
    left.handle.unsplit(right.handle);
    left.model.extend(right.model);
    return;
  }
  let Some(Part { handle, model }) = parts.get_mut(index) else {
    return;
  };
  match operation {
    2 => {
      let values = [make(), make()];
      model.extend(values.iter().cloned());
      handle.extend(values);
    }
    3 => handle.reserve(32),
    4 if room && handle.capacity() >= 1 => {
      let rest = Part {
        handle: handle.split_off(1),
        model: model.split_off(model.len().min(1)),
      };
      parts.insert(index + 1, rest);
    }
    5 if room && !model.is_empty() => {
      let rest = model.split_off(1);
      let front = Part {
        handle: handle.split_to(1),
        model: std::mem::replace(model, rest),
      };
      parts.insert(index, front);
    }
    6 if room => {
      let front = Part {
        handle: handle.split(),
        model: std::mem::take(model),
      };
      parts.insert(index, front);
    }
    7 if !model.is_empty() => {
      handle.advance(1);
      model.remove(0);
    }
    8 => {
      handle.truncate(1);
      model.truncate(1);
    }
    9 => {
      if handle.try_reclaim(2) {
        assert!(handle.capacity() - handle.len() >= 2);
      }
    }
    10 if room => {
      let clone = Part {
        handle: handle.clone(),
        model: model.clone(),
      };
      parts.push(clone);
    }
    11 => {
      let Part { handle, model } = parts.remove(index);
      let values = handle.into_vec();
      assert_eq!(values.as_slice(), model);
      let handle = VecMut::try_from_vec(values).unwrap();
      parts.insert(index, Part { handle, model });
    }
    12 => drop(parts.remove(index)),
    _ => {}
  }
}

fn drive<E: Source, T: Element, S: WritableSize<T>>(depth: usize) {
  let mut path = Path::default();
  loop {
    let source = E::new();
    {
      let capacity = [4, 40][path.choose(2)];
      let mut next = 3;
      let model: Vec<T> = (1..=next).map(T::make).collect();
      let mut handle = VecMut::<T, S, _>::with_capacity_in(capacity, source.alloc());
      handle.extend(model.iter().cloned());
      let mut parts = vec![Part { handle, model }];
      for _ in 0..depth {
        let choice = path.choose(OPERATIONS * parts.len().max(1));
        step(&mut parts, choice, &mut next, || source.alloc());
        for Part { handle, model } in &parts {
          assert_eq!(handle.as_slice(), model, "{:?}", path.steps);
          assert!(handle.len() <= handle.capacity(), "{:?}", path.steps);
        }
      }
    }
    source.check();
    if !path.next() {
      return;
    }
  }
}

// From one buffer there are 468 sequences of two steps, 11,232 of three and 349,362 of four.
const SHALLOW: usize = if cfg!(any(miri, debug_assertions)) {
  2
} else {
  3
};
// Miri gives few freed addresses out again, and all tests of this file share one process, so on 32
// bits the deepest sequences would use up the address space. Miri takes them on 64 bits.
const DEEP: usize = if cfg!(all(miri, target_pointer_width = "32")) {
  SHALLOW
} else {
  SHALLOW + 1
};

fn drive_sources<T: Element, S: WritableSize<T>>(depth: usize) {
  drive::<Arc<Book>, T, S>(depth);
  // Under Miri the sequences are slow, and the book is the one that knows each maker.
  let depth = if cfg!(miri) { SHALLOW } else { depth };
  drive::<Bump, T, S>(depth);
  drive::<Tls, T, S>(depth);
}

fn drive_budgets<T: Element + Copy>() {
  drive_sources::<T, Words<{ 2 * WORD }>>(SHALLOW);
  drive_sources::<T, Words<{ 3 * WORD }>>(SHALLOW);
  drive_sources::<T, Words<{ 4 * WORD }>>(SHALLOW);
  drive_sources::<T, U136>(SHALLOW);
  drive_sources::<T, U0>(SHALLOW);
}

#[test]
fn every_sequence_over_bytes() {
  drive_sources::<u8, DefaultSize>(DEEP);
  drive_budgets::<u8>();
}

#[test]
fn every_sequence_over_words() {
  drive_budgets::<usize>();
}

#[test]
fn every_sequence_over_units() {
  drive_budgets::<()>();
}

#[test]
fn every_sequence_over_aligned_elements() {
  drive_budgets::<Wide>();
}

#[test]
fn every_sequence_over_boxes() {
  drive_sources::<Box<u8>, U0>(DEEP);
}

// ---- refused memory ----

type Bytes = BytesMut<Ledger>;

fn heap(book: &Arc<Book>, len: u8, capacity: usize) -> Bytes {
  let mut buffer = BytesMut::with_capacity_in(capacity, book.ledger());
  buffer.extend(0..len);
  buffer
}

#[test]
fn a_refused_request_changes_nothing() {
  // Each state, with what has to live beside it.
  const STATES: [fn(&Arc<Book>) -> (Bytes, Option<Bytes>); 4] = [
    |book| {
      let mut inline = BytesMut::new_in(book.ledger());
      inline.extend([0u8, 1, 2]);
      (inline, None)
    },
    |book| (heap(book, 40, 64), None),
    |book| {
      let mut left = heap(book, 40, 64);
      let right = left.split_off(20);
      (left, Some(right))
    },
    |book| {
      let mut left = heap(book, 40, 64);
      drop(left.split_off(20));
      (left, None)
    },
  ];
  const GROWTHS: [fn(&mut Bytes) -> bool; 4] = [
    |buffer| buffer.try_reserve(500).is_ok(),
    |buffer| buffer.try_extend_from_slice(&[7; 500]).is_ok(),
    |buffer| buffer.try_extend((0..500).map(|_| 7)).is_ok(),
    |buffer| buffer.try_resize(500, 7).is_ok(),
  ];
  for state in STATES {
    for grow in GROWTHS {
      for n in 0..=3 {
        let book = Book::new();
        let (mut buffer, sibling) = state(&book);
        let before = buffer.as_slice().to_vec();
        let place = (buffer.as_slice().as_ptr(), buffer.capacity());
        let blocks = book.live_blocks();
        book.refuse(Some(n));
        let grown = grow(&mut buffer);
        book.refuse(None);
        assert!(grown || n < 3);
        assert_eq!(&buffer[..before.len()], before);
        if n == 0 {
          assert!(!grown);
          assert_eq!(buffer.len(), before.len());
          assert_eq!((buffer.as_slice().as_ptr(), buffer.capacity()), place);
        }
        if !grown {
          assert_eq!(buffer.len(), before.len());
          assert_eq!(book.live_blocks(), blocks);
        }
        drop((buffer, sibling));
        book.check();
      }
    }
  }
}

#[test]
fn a_refused_constructor_leaves_nothing() {
  const CONSTRUCTORS: [fn(Ledger) -> bool; 3] = [
    |alloc| Bytes::try_with_capacity_in(100, alloc).is_ok(),
    |alloc| Bytes::try_copy_from_slice_in(&[1; 100], alloc).is_ok(),
    |alloc| Bytes::try_zeroed_in(100, alloc).is_ok(),
  ];
  for construct in CONSTRUCTORS {
    for n in 0..=2 {
      let book = Book::new();
      book.refuse(Some(n));
      assert_eq!(construct(book.ledger()), n == 2);
      book.check();
    }
  }
}

#[test]
fn a_conversion_says_why() {
  let book = Book::new();
  let vector = || {
    let mut values = Vec::with_capacity_in(100, book.ledger());
    values.extend([1u8, 2, 3]);
    values
  };

  let error = BytesMutN::<WORD, _>::try_from_vec(vector()).unwrap_err();
  assert_eq!(error.kind(), ConversionErrorKind::Unrepresentable);
  assert_eq!(error.into_value(), [1, 2, 3]);

  let values = vector();
  let (data, id) = (values.as_ptr(), values.allocator().id());
  book.refuse(Some(0));
  let error = BytesMut::try_from_vec(values).unwrap_err();
  assert_eq!(error.kind(), ConversionErrorKind::AllocError);
  let values = error.into_value();
  assert_eq!((values.as_ptr(), values.capacity()), (data, 100));
  assert_eq!(
    (values.as_slice(), values.allocator().id()),
    (&[1, 2, 3][..], id)
  );

  book.refuse(Some(0));
  let error = LocalThinVec::try_from_vec(values).unwrap_err();
  assert_eq!(error.kind(), ConversionErrorKind::AllocError);
  assert_eq!(error.into_value(), [1, 2, 3]);
  book.refuse(None);

  let mut units = Vec::<(), _>::new_in(book.ledger());
  // SAFETY: A unit needs no memory, and has one value.
  unsafe { units.set_len(isize::MAX as usize + 1) };
  let error = LocalThinVec::try_from_vec(units).unwrap_err();
  assert_eq!(error.kind(), ConversionErrorKind::Unrepresentable);
  assert_eq!(error.into_value().len(), isize::MAX as usize + 1);
  book.check();
}

// ---- who frees what ----

const ORDERS: [[usize; 3]; 6] = [
  [0, 1, 2],
  [0, 2, 1],
  [1, 0, 2],
  [1, 2, 0],
  [2, 0, 1],
  [2, 1, 0],
];

#[test]
fn a_block_goes_with_its_maker() {
  // Four ways to cut six elements into three pairs, front to back.
  const CUTS: [fn(Boxes<Ledger>) -> [Boxes<Ledger>; 3]; 4] = [
    |mut left| {
      let mut middle = left.split_off(2);
      let right = middle.split_off(2);
      [left, middle, right]
    },
    |mut rest| {
      let left = rest.split_to(2);
      let middle = rest.split_to(2);
      [left, middle, rest]
    },
    |mut middle| {
      let right = middle.split_off(4);
      let left = middle.split_to(2);
      [left, middle, right]
    },
    |mut left| {
      let mut right = left.split_off(2);
      let middle = right.split_to(2);
      [left, middle, right]
    },
  ];
  for cut in CUTS {
    for order in ORDERS {
      let book = Book::new();
      let mut whole = Boxes::with_capacity_in(8, book.ledger());
      whole.extend(boxes(0..6));
      let mut parts = cut(whole).map(Some);
      for (part, first) in parts.iter().flatten().zip([0, 2, 4]) {
        assert_eq!(part.as_slice(), boxes(first..first + 2));
      }
      let mut ids: Vec<_> = parts
        .iter()
        .flatten()
        .map(|part| part.allocator().id())
        .collect();
      ids.sort_unstable();
      ids.dedup();
      assert_eq!(ids.len(), 3, "each part has an allocator of its own");
      for index in order {
        parts[index] = None;
        book.no_faults();
      }
      book.check();
    }
  }
}

#[test]
fn a_panic_in_the_first_or_second_clone_of_a_split() {
  const SPLITS: [fn(&mut Boxes<Ledger>) -> Boxes<Ledger>; 2] =
    [|buffer| buffer.split_off(2), |buffer| buffer.split_to(2)];
  for split in SPLITS {
    // Without shared ownership a split clones the allocator once.
    for n in 0..if cfg!(packvec_atomic) { 2 } else { 1 } {
      let book = Book::new();
      let mut buffer = Boxes::with_capacity_in(8, book.ledger());
      buffer.extend(boxes(0..4));
      let id = buffer.allocator().id();
      let (data, blocks) = (buffer.as_slice().as_ptr(), book.live_blocks());
      book.panic_in_clone(Some(n));
      assert!(catch_unwind(AssertUnwindSafe(|| drop(split(&mut buffer)))).is_err());
      book.panic_in_clone(None);
      assert_eq!((buffer.as_slice().as_ptr(), buffer.capacity()), (data, 8));
      assert_eq!(buffer.as_slice(), boxes(0..4));
      assert_eq!((buffer.allocator().id(), book.live_blocks()), (id, blocks));
      let other = split(&mut buffer);
      assert_eq!(buffer.len() + other.len(), 4);
      drop((buffer, other));
      book.check();
    }
  }
}

#[test]
fn a_destructor_that_panics_where_a_window_is_taken_apart() {
  type Bombs<'a> = VecMut<Bomb<'a>, U0, Ledger>;
  // Each gets six elements in room for eight, and drops everything.
  const TAKES: [fn(Bombs<'_>); 9] = [
    |mut buffer| {
      buffer.advance(2);
      drop(buffer.into_vec());
    },
    |mut buffer| {
      let mut right = buffer.split_off(3);
      right.advance(2);
      drop(right.into_vec());
    },
    |mut buffer| {
      drop(buffer.split_off(8));
      buffer.advance(2);
      drop(buffer.into_vec());
    },
    |mut buffer| {
      buffer.advance(4);
      assert!(buffer.try_reclaim(5));
    },
    |mut buffer| {
      buffer.advance(4);
      buffer.reserve(5);
    },
    |mut buffer| {
      let _right = buffer.split_off(4);
      buffer.advance(2);
      buffer.reserve(64);
      assert_eq!(buffer.len(), 2);
    },
    |mut buffer| buffer.truncate(1),
    |buffer| {
      let mut empty = Bombs::new_in(buffer.allocator().clone());
      empty.unsplit(buffer);
    },
    |mut buffer| {
      let right = buffer.split_off(3);
      drop(buffer);
      drop(right);
    },
  ];
  for take in TAKES {
    for k in 1..=6 {
      let book = Book::new();
      let fuse = Fuse::new(k);
      let mut buffer = Bombs::with_capacity_in(8, book.ledger());
      buffer.extend((0..6).map(|_| Bomb(&fuse)));
      assert!(catch_unwind(AssertUnwindSafe(|| take(buffer))).is_err());
      assert_eq!(fuse.drops(), 6);
      book.check();
    }
  }
}

#[cfg(packvec_atomic)]
#[test]
fn a_lone_half_grows_through_the_original() {
  let book = Book::new();
  let mut left = Boxes::with_capacity_in(8, book.ledger());
  left.extend(boxes(0..4));
  let original = left.allocator().id();
  let right = left.split_off(2);
  assert_ne!(left.allocator().id(), original);
  assert_ne!(right.allocator().id(), original);
  drop(right);
  left.reserve(64);
  assert_eq!(book.maker(left.as_slice().as_ptr()), Some(original));
  assert_ne!(left.allocator().id(), original);
  assert_eq!(left.as_slice(), boxes(0..2));
  drop(left);
  book.check();
}

#[cfg(packvec_atomic)]
#[test]
fn into_vec_returns_the_allocator_that_made_the_buffer() {
  let book = Book::new();
  for sibling_lives in [false, true] {
    let mut left = Boxes::with_capacity_in(8, book.ledger());
    left.extend(boxes(0..4));
    let original = left.allocator().id();
    let right = sibling_lives.then_some(left.split_off(2));
    let clone = left.allocator().id();
    let values = left.into_vec();
    let id = if sibling_lives { clone } else { original };
    assert_eq!(values.allocator().id(), id);
    assert_eq!(book.maker(values.as_ptr()), Some(id));
    assert_eq!(values, boxes(0..2));
    drop((values, right));
    book.check();
  }
}

#[test]
fn unsplit_into_an_empty_buffer_takes_the_others_allocator() {
  let (one, two) = (Book::new(), Book::new());
  let mut empty = heap(&one, 0, 64);
  let other = heap(&two, 40, 64);
  let id = other.allocator().id();
  empty.unsplit(other);
  one.check();
  assert_eq!(empty.allocator().id(), id);
  assert_eq!(empty.len(), 40);
  drop(empty);
  two.check();
}

#[cfg(packvec_atomic)]
#[test]
fn a_forgotten_half_is_a_leak_and_no_fault() {
  let book = Book::new();
  let mut left = Boxes::with_capacity_in(8, book.ledger());
  left.extend(boxes(0..4));
  let mut right = std::mem::ManuallyDrop::new(left.split_off(2));
  // The count still has the half that nobody will drop, so this one never takes the buffer.
  assert!(!left.try_reclaim(6));
  drop(left);
  book.no_faults();
  // The buffer, its record, and the block of the forgotten half.
  assert_eq!(book.live_blocks(), 3);
  // SAFETY: It is dropped once, here, so that the test itself leaks nothing.
  unsafe { std::mem::ManuallyDrop::drop(&mut right) };
  book.check();
}

#[cfg(all(packvec_atomic, not(target_arch = "wasm32")))]
#[test]
fn the_halves_of_a_split_on_two_threads() {
  let halves = |book: &Arc<Book>| {
    let mut left = Boxes::with_capacity_in(8, book.ledger());
    left.extend(boxes(0..4));
    let right = left.split_off(2);
    (left, right)
  };
  let rounds = if cfg!(miri) { 2 } else { 200 };
  for round in 0..rounds {
    let book = Book::new();
    let (left, right) = halves(&book);
    let (first, second) = if round % 2 == 0 {
      (left, right)
    } else {
      (right, left)
    };
    std::thread::scope(|scope| {
      for mut half in [first, second] {
        scope.spawn(move || {
          *half[0] += 1;
          drop(half);
        });
      }
    });
    book.check();

    // Nothing but the count orders the other thread's writes before this one grows over them.
    let (mut left, mut right) = halves(&book);
    std::thread::scope(|scope| {
      scope.spawn(move || {
        right.extend(boxes(4..6));
        drop(right);
      });
      while !left.try_reclaim(6) {
        std::thread::yield_now();
      }
      left.extend(boxes(6..12));
    });
    assert_eq!(left.as_slice(), boxes([0, 1, 6, 7, 8, 9, 10, 11]));
    drop(left);
    book.check();
  }
}

/// Forwards to `System`, and counts its calls without a lock: a second thread that reached the same
/// allocator would be a data race. A clone counts on its own.
#[cfg(all(packvec_atomic, not(target_arch = "wasm32")))]
#[derive(Default)]
struct SendOnlyCounter(Cell<usize>);

#[cfg(all(packvec_atomic, not(target_arch = "wasm32")))]
impl Clone for SendOnlyCounter {
  fn clone(&self) -> Self {
    self.0.set(self.0.get() + 1);
    Self::default()
  }
}

#[cfg(all(packvec_atomic, not(target_arch = "wasm32")))]
// SAFETY: `System` serves every call, for this allocator and its clones alike.
unsafe impl Allocator for SendOnlyCounter {
  fn allocate(
    &self,
    layout: std::alloc::Layout,
  ) -> Result<std::ptr::NonNull<[u8]>, packvec::AllocError> {
    self.0.set(self.0.get() + 1);
    std::alloc::System.allocate(layout)
  }
  unsafe fn deallocate(&self, ptr: std::ptr::NonNull<u8>, layout: std::alloc::Layout) {
    self.0.set(self.0.get() + 1);
    // SAFETY: The caller's: `System` made the block.
    unsafe { std::alloc::System.deallocate(ptr, layout) }
  }
}

#[cfg(all(packvec_atomic, not(target_arch = "wasm32")))]
#[test]
fn the_halves_of_a_split_on_two_threads_over_an_allocator_that_is_not_sync() {
  for _ in 0..if cfg!(miri) { 2 } else { 200 } {
    let mut left = Boxes::with_capacity_in(8, SendOnlyCounter::default());
    left.extend(boxes(0..4));
    let right = left.split_off(2);
    std::thread::scope(|scope| {
      for mut half in [left, right] {
        scope.spawn(move || {
          half.extend(boxes(4..5));
          half.reserve(20);
          drop(half.split_to(1));
        });
      }
    });
  }
}

// ---- sizes and requests ----

#[cfg(all(feature = "std", packvec_atomic, not(miri)))]
#[test]
fn a_split_allocates_twice_and_then_once() {
  let mut left = BytesMut::with_capacity(100);
  left.extend_from_slice(&[7; 100]);
  let mut parts = Vec::with_capacity(2);
  let first = allocation_counter::measure(|| parts.push(left.split_off(50)));
  assert_eq!(first.count_total, 2);
  let later = allocation_counter::measure(|| parts.push(left.split_off(20)));
  assert_eq!(later.count_total, 1);
  assert_eq!((left.len(), parts[0].len(), parts[1].len()), (20, 50, 30));
}

#[cfg(all(feature = "std", not(miri)))]
#[test]
fn a_buffer_never_touches_the_default_allocator() {
  let book = Book::new();
  let requests = allocation_counter::measure(|| {
    let mut buffer = heap(&book, 40, 64);
    let mut rest = buffer.split_off(20);
    let front = rest.split_to(5);
    let clone = rest.clone();
    buffer.unsplit(front);
    buffer.unsplit(rest);
    buffer.reserve(500);
    buffer.advance(3);
    let values = buffer.into_vec();
    drop(BytesMut::try_from_vec(values).unwrap());
    drop(clone);
  });
  assert_eq!(requests.count_total, 0);
  book.check();
}

#[test]
fn a_one_word_buffer_drops_its_allocator_once() {
  type OneWord = BytesMutN<WORD, Ledger>;
  let make = |book: &Arc<Book>| OneWord::try_copy_from_slice_in(&[1, 2], book.ledger()).unwrap();

  let book = Book::new();
  drop(make(&book));
  book.check();

  let values = make(&book).into_vec();
  assert_eq!(values, [1, 2]);
  drop(values);
  book.check();

  let mut empty = OneWord::new_in(book.ledger());
  empty.unsplit(make(&book));
  assert_eq!(empty, [1, 2]);
  drop(empty);
  book.check();
}

#[cfg(target_pointer_width = "64")]
#[test]
fn a_buffer_is_its_budget_and_its_allocator() {
  use packvec::typenum::U32;
  assert_eq!(size_of::<VecMut<u8, U32, &Ledger>>(), 5 * WORD);
  assert_eq!(size_of::<Option<VecMut<u8, U32, &Ledger>>>(), 5 * WORD);
  assert_eq!(size_of::<VecMut<u8, U32, TlsBump>>(), 4 * WORD);
}

#[test]
fn a_buffer_moves_to_another_thread_with_an_allocator_that_can() {
  fn is_send<T: Send>() {}
  struct SendOnly(PhantomData<Cell<u8>>);
  // SAFETY: It makes no block.
  unsafe impl Allocator for SendOnly {
    fn allocate(
      &self,
      _: std::alloc::Layout,
    ) -> Result<std::ptr::NonNull<[u8]>, packvec::AllocError> {
      Err(packvec::AllocError)
    }
    unsafe fn deallocate(&self, _: std::ptr::NonNull<u8>, _: std::alloc::Layout) {}
  }
  is_send::<VecMut<u8, DefaultSize, SendOnly>>();
  drop(BytesMut::new_in(SendOnly(PhantomData)));
}

// ---- the immutable handle over vectors ----

#[cfg(packvec_atomic)]
mod vectors {
  use super::*;
  use packvec::{Bytes, Global, VecN};
  use support::Token;
  #[cfg(not(target_arch = "wasm32"))]
  use support::{OwnedToken, StaticBump};

  /// As `Source`, for an allocator that need not be `Clone`.
  trait Maker {
    type Alloc<'a>: Allocator
    where
      Self: 'a;
    fn new() -> Self;
    fn alloc(&self) -> Self::Alloc<'_>;
    /// As `Source::check`, by a name of its own: an `Arc<Book>` has both.
    fn settle(&self);
  }

  impl<E: Source> Maker for E {
    type Alloc<'a>
      = E::Alloc<'a>
    where
      Self: 'a;
    fn new() -> Self {
      E::new()
    }
    fn alloc(&self) -> E::Alloc<'_> {
      Source::alloc(self)
    }
    fn settle(&self) {
      Source::check(self);
    }
  }

  struct Tokens;

  impl Maker for Tokens {
    type Alloc<'a> = Token;
    fn new() -> Self {
      Tokens
    }
    fn alloc(&self) -> Token {
      Token::new()
    }
    fn settle(&self) {}
  }

  type Handle<T, S, A> = packvec::Vec<T, S, A>;

  /// How the driver copies a slice into an allocator, or declines to copy.
  trait CopyIn<T> {
    fn copy<S: InlineSize, A: Allocator>(values: &[T], alloc: A) -> Option<Handle<T, S, A>>;
  }

  struct Copies;

  impl<T: Copy + Send + Sync> CopyIn<T> for Copies {
    fn copy<S: InlineSize, A: Allocator>(values: &[T], alloc: A) -> Option<Handle<T, S, A>> {
      Handle::try_copy_from_slice_in(values, alloc).ok()
    }
  }

  /// For elements that are not `Copy`.
  struct NoCopies;

  impl<T> CopyIn<T> for NoCopies {
    fn copy<S: InlineSize, A: Allocator>(_: &[T], alloc: A) -> Option<Handle<T, S, A>> {
      drop(alloc);
      None
    }
  }

  struct View<T, S: InlineSize, A: Allocator> {
    handle: Handle<T, S, A>,
    model: Vec<T>,
  }

  /// Hands `values` over in room for `spare` more. A handle that cannot hold them stays empty.
  fn adopt<T: Element + Send + Sync, S: InlineSize, A: Allocator>(
    values: Vec<T>,
    spare: usize,
    alloc: A,
  ) -> View<T, S, A> {
    let mut vector = Vec::with_capacity_in(values.len() + spare, alloc);
    vector.extend(values.iter().cloned());
    match Handle::try_from_shared_vec(vector) {
      Ok(handle) => View {
        handle,
        model: values,
      },
      Err(error) => {
        assert_eq!(error.kind(), ConversionErrorKind::Unrepresentable);
        let vector = error.into_value();
        assert_eq!(vector, values);
        View {
          handle: Handle::new_in(allocator_of(vector)),
          model: Vec::new(),
        }
      }
    }
  }

  fn allocator_of<T, A: Allocator>(mut values: Vec<T, A>) -> A {
    values.clear();
    values.shrink_to_fit();
    let (.., alloc) = values.into_raw_parts_with_allocator();
    alloc
  }

  // `owned` counts the allocators that went into a block, less those that came out of one.
  fn step<C: CopyIn<T>, T: Element + Send + Sync, S: InlineSize, A: Allocator>(
    views: &mut Vec<View<T, S, A>>,
    choice: usize,
    fresh: impl FnOnce() -> A,
    owned: &mut usize,
  ) {
    let (operation, index) = (choice % OPERATIONS, choice / OPERATIONS);
    let room = views.len() < HANDLES;
    let made = match operation {
      0 if room => Some(adopt(elements(3), 0, fresh())),
      1 if room => Some(adopt(elements(3), 40, fresh())),
      2 if room => {
        let model = elements(40);
        let copy = C::copy(&model, fresh());
        copy.map(|handle| View { handle, model })
      }
      0..=2 => None,
      _ => {
        let Some(View { handle, model }) = views.get_mut(index) else {
          return;
        };
        match operation {
          3 if room => {
            let clone = View {
              handle: handle.clone(),
              model: model.clone(),
            };
            views.push(clone);
          }
          4 if room && !model.is_empty() => {
            let slice = View {
              handle: handle.slice(1..),
              model: model[1..].to_vec(),
            };
            views.push(slice);
          }
          5 if room && !model.is_empty() => {
            let rest = View {
              handle: handle.split_off(1),
              model: model.split_off(1),
            };
            views.push(rest);
          }
          6 if room && !model.is_empty() => {
            let rest = model.split_off(1);
            let front = View {
              handle: handle.split_to(1),
              model: std::mem::replace(model, rest),
            };
            views.push(front);
          }
          7 if !model.is_empty() => {
            handle.advance(1);
            model.remove(0);
          }
          8 => {
            handle.truncate(1);
            model.truncate(1);
          }
          9 => {
            handle.clear();
            model.clear();
          }
          10 | 11 => {
            let View { handle, model } = views.remove(index);
            // The block's own allocator comes out, and the one that is passed is dropped. A handle
            // without a block gives the passed one back.
            let had = handle.allocator().is_some();
            let alone = handle.is_unique();
            let taken = if operation == 10 {
              handle.try_into_mut_in(fresh()).map(|buffer| {
                assert_eq!(buffer.as_slice(), model);
              })
            } else {
              handle.try_into_vec_in(fresh()).map(|values| {
                assert_eq!(values.as_slice(), model);
              })
            };
            match taken {
              Ok(()) => {
                assert!(alone);
                if had {
                  *owned = owned.checked_sub(1).expect("an allocator came out twice");
                }
              }
              Err(error) => {
                assert_eq!(error.kind(), ConversionErrorKind::Shared);
                assert!(!alone);
                let handle = error.into_value();
                views.insert(index, View { handle, model });
              }
            }
          }
          12 => drop(views.remove(index)),
          _ => {}
        }
        None
      }
    };
    if let Some(view) = made {
      *owned += usize::from(view.handle.allocator().is_some());
      views.push(view);
    }
  }

  fn elements<T: Element>(len: u8) -> Vec<T> {
    (0..len).map(T::make).collect()
  }

  fn drive<M: Maker, C: CopyIn<T>, T: Element + Send + Sync, S: InlineSize>(depth: usize) {
    let mut path = Path::default();
    loop {
      let source = M::new();
      {
        let spare = [0, 40][path.choose(2)];
        let first = adopt::<T, S, _>(elements(5), spare, source.alloc());
        let mut owned = usize::from(first.handle.allocator().is_some());
        let mut views = vec![first];
        for _ in 0..depth {
          let choice = path.choose(OPERATIONS * views.len().max(1));
          step::<C, _, _, _>(&mut views, choice, || source.alloc(), &mut owned);
          for View { handle, model } in &views {
            assert_eq!(handle.as_slice(), model, "{:?}", path.steps);
          }
        }
      }
      source.settle();
      if !path.next() {
        return;
      }
    }
  }

  fn drive_sources<T: Element + Copy + Send + Sync, S: InlineSize>(depth: usize) {
    drive::<Arc<Book>, Copies, T, S>(depth);
    let depth = if cfg!(miri) { depth.min(2) } else { depth };
    drive::<Bump, Copies, T, S>(depth);
    drive::<Tls, Copies, T, S>(depth);
    drive::<Tokens, Copies, T, S>(depth);
  }

  fn drive_budgets<T: Element + Copy + Send + Sync>(depth: usize) {
    drive_sources::<T, Words<{ 2 * WORD }>>(depth);
    drive_sources::<T, Words<{ 3 * WORD }>>(depth);
    drive_sources::<T, Words<{ 4 * WORD }>>(depth);
    drive_sources::<T, U136>(depth);
    drive_sources::<T, U0>(depth);
  }

  const OTHERS: usize = if cfg!(miri) { 1 } else { SHALLOW };

  #[test]
  fn every_sequence_of_handles_over_bytes() {
    drive_sources::<u8, DefaultSize>(DEEP);
    drive_budgets::<u8>(SHALLOW);
  }

  #[test]
  fn every_sequence_of_handles_over_other_elements() {
    drive_budgets::<usize>(OTHERS);
    drive_budgets::<()>(OTHERS);
    drive_budgets::<Wide>(OTHERS);
  }

  #[test]
  fn every_sequence_of_handles_over_boxes() {
    drive::<Arc<Book>, NoCopies, Box<u8>, U0>(SHALLOW);
    drive::<Tokens, NoCopies, Box<u8>, U0>(SHALLOW);
  }

  #[test]
  fn a_handle_is_its_budget_for_every_allocator() {
    #[repr(align(64))]
    #[derive(Clone)]
    struct Unit;
    struct Large([u64; 8]);
    // SAFETY: Neither makes a block.
    unsafe impl Allocator for Unit {
      fn allocate(
        &self,
        _: std::alloc::Layout,
      ) -> Result<std::ptr::NonNull<[u8]>, packvec::AllocError> {
        Err(packvec::AllocError)
      }
      unsafe fn deallocate(&self, _: std::ptr::NonNull<u8>, _: std::alloc::Layout) {}
    }
    // SAFETY: As above.
    unsafe impl Allocator for Large {
      fn allocate(
        &self,
        _: std::alloc::Layout,
      ) -> Result<std::ptr::NonNull<[u8]>, packvec::AllocError> {
        assert_eq!(self.0, [0; 8]);
        Err(packvec::AllocError)
      }
      unsafe fn deallocate(&self, _: std::ptr::NonNull<u8>, _: std::alloc::Layout) {}
    }
    fn check<S: InlineSize>() {
      fn one<S: InlineSize, A: Allocator>() {
        assert_eq!(size_of::<Handle<u8, S, A>>(), S::HANDLE_BYTES);
        assert_eq!(size_of::<Option<Handle<u8, S, A>>>(), S::HANDLE_BYTES);
        assert_eq!(align_of::<Handle<u8, S, A>>(), align_of::<usize>());
      }
      one::<S, &Ledger>();
      one::<S, Large>();
      one::<S, Unit>();
    }
    check::<Words<WORD>>();
    check::<Words<{ 2 * WORD }>>();
    check::<Words<{ 3 * WORD }>>();
    check::<Words<{ 4 * WORD }>>();
    check::<U136>();
    assert!(Bytes::new_in(Large([0; 8])).allocator().is_none());
    assert!(
      Bytes::copy_from_slice_in(b"inline", Unit)
        .allocator()
        .is_none()
    );
  }

  #[test]
  fn a_two_word_vector_at_an_odd_address() {
    let mut values = Vec::with_capacity_in(3, TlsBump::new());
    values.extend([1u8, 2, 3]);
    let base = values.as_ptr();
    assert_eq!(base.addr() % 2, 1);
    let mut handle = VecN::<u8, { 2 * WORD }, _>::try_from_vec(values).unwrap();
    assert_eq!(TlsBump::live_blocks(), 1);
    let clone = handle.clone();
    let slice = handle.slice(1..);
    handle.advance(1);
    assert_eq!(
      (clone.as_slice(), slice.as_slice()),
      (&[1, 2, 3][..], &[2, 3][..])
    );
    assert_eq!(handle.as_slice(), [2, 3]);
    drop((slice, handle));
    let values = clone.try_into_vec_in(TlsBump::new()).unwrap();
    assert_eq!((values.as_ptr(), values.as_slice()), (base, &[1, 2, 3][..]));
    drop(values);
    assert_eq!(TlsBump::live_blocks(), 0);
  }

  #[cfg(not(target_arch = "wasm32"))]
  fn share_on_eight_threads<A: Allocator + Send + Sync>(handle: Bytes<A>) {
    let start = std::sync::Barrier::new(8);
    std::thread::scope(|scope| {
      for _ in 0..8 {
        scope.spawn(|| {
          start.wait();
          let clone = handle.clone();
          let slice = clone.slice(1..);
          drop(clone);
          assert_eq!(slice.as_slice(), &handle[1..]);
          assert_eq!(slice.allocator().is_some(), handle.allocator().is_some());
        });
      }
    });
  }

  #[cfg(not(target_arch = "wasm32"))]
  #[test]
  fn an_owned_token_is_dropped_once() {
    for spare in [0, 100] {
      let mut values = Vec::with_capacity_in(40 + spare, OwnedToken::new());
      values.extend([7u8; 40]);
      let handle = Bytes::try_from_vec(values).unwrap();
      assert!(handle.allocator().is_some());
      assert_eq!(OwnedToken::live(), 1);
      share_on_eight_threads(handle);
      assert_eq!(OwnedToken::live(), 0);
    }
    let empty = Bytes::try_from_vec(Vec::new_in(OwnedToken::new())).unwrap();
    assert!(empty.allocator().is_none());
    assert_eq!(OwnedToken::live(), 0);
  }

  #[cfg(not(target_arch = "wasm32"))]
  #[test]
  fn eight_threads_share_a_raw_vector_at_once() {
    for _ in 0..if cfg!(miri) { 2 } else { 200 } {
      let mut values = Vec::with_capacity_in(40, StaticBump);
      values.extend([7u8; 40]);
      share_on_eight_threads(Bytes::try_from_vec(values).unwrap());
      assert_eq!(StaticBump::live_blocks(), 0);
    }
  }

  #[test]
  fn allocator_in_each_state() {
    let book = Book::new();
    let inline = Bytes::copy_from_slice_in(b"inline", book.ledger());
    let fixed = Bytes::from_static_in(b"static", book.ledger());
    let empty = Bytes::new_in(book.ledger());
    for handle in [&inline, &fixed, &empty] {
      assert!(handle.allocator().is_none());
    }
    book.check();

    let raw = Bytes::from(vec![1u8; 100]);
    assert!(raw.allocator().is_some());
    let arc: Arc<[u8]> = Arc::from([1u8; 100]);
    #[cfg(target_has_atomic = "ptr")]
    assert!(Bytes::try_from_arc(arc).unwrap().allocator().is_none());
    #[cfg(not(target_has_atomic = "ptr"))]
    drop(arc);
    let owned = Bytes::from_owner([1u8; 100]);
    assert!(owned.allocator().is_some());
    let frozen = BytesMut::zeroed(100).freeze();
    assert!(frozen.allocator().is_some());

    let ledger = book.ledger();
    let id = ledger.id();
    let copy = Bytes::copy_from_slice_in(&[1; 100], ledger);
    let found = copy.allocator().unwrap();
    assert_eq!(found.id(), id);
    let block = copy.as_slice().as_ptr().addr();
    let place = std::ptr::from_ref(found).addr();
    assert!((block..block + 100 + 100).contains(&place));
    drop(copy);

    // An exact vector has no room for the block, which then lies outside of its buffer.
    let mut values = Vec::with_capacity_in(100, book.ledger());
    values.extend([1u8; 100]);
    let id = values.allocator().id();
    let handles = [
      Bytes::try_from_vec(values.clone()).unwrap(),
      Bytes::try_from_vec(values).unwrap(),
    ];
    for handle in &handles {
      let found = handle.allocator().unwrap();
      assert_eq!(book.maker(handle.as_slice().as_ptr()), Some(found.id()));
      let block = handle.as_slice().as_ptr().addr();
      let place = std::ptr::from_ref(found).addr();
      assert!(!(block..block + 100).contains(&place));
    }
    assert_eq!(handles[1].allocator().unwrap().id(), id);
    drop(handles);
    book.check();
  }

  #[test]
  fn a_clear_leaves_the_peer_alone() {
    let book = Book::new();
    let mut a = Bytes::copy_from_slice_in(&[1; 100], book.ledger());
    let b = a.clone();
    a.clear();
    assert!(b.is_unique());
    assert!(a.allocator().is_none());
    assert_eq!(b.as_slice(), [1; 100]);
    drop((a, b));
    book.check();
  }

  #[test]
  fn refused_memory_gives_the_value_back() {
    let book = Book::new();
    let vector = |len: usize| {
      let mut values = Vec::with_capacity_in(len, book.ledger());
      values.extend(std::iter::repeat_n(7u8, len));
      values
    };
    let refuse = |n| book.refuse(Some(n));

    let values = vector(100);
    let (base, id) = (values.as_ptr(), values.allocator().id());
    refuse(0);
    let error = Bytes::try_from_vec(values).unwrap_err();
    assert_eq!(error.kind(), ConversionErrorKind::AllocError);
    refuse(0);
    let error = Bytes::try_from_shared_vec(error.into_value()).unwrap_err();
    assert_eq!(error.kind(), ConversionErrorKind::AllocError);
    refuse(0);
    let error = Bytes::try_from_boxed_slice(error.into_value().into_boxed_slice()).unwrap_err();
    assert_eq!(error.kind(), ConversionErrorKind::AllocError);
    refuse(0);
    let values = error.into_value().into_vec();
    let error = VecN::<u8, { 2 * WORD }, _>::try_from_vec(values).unwrap_err();
    assert_eq!(error.kind(), ConversionErrorKind::AllocError);
    let values = error.into_value();
    assert_eq!((values.as_ptr(), values.capacity()), (base, 100));
    assert_eq!(
      (values.as_slice(), values.allocator().id()),
      (&[7; 100][..], id)
    );
    book.refuse(None);
    drop(values);

    fn thaws<S: InlineSize>(book: &Arc<Book>, handle: Handle<u8, S, Ledger>) {
      let base = handle.as_slice().as_ptr();
      let peer = handle.clone();
      let error = handle.try_into_mut_in(book.ledger()).unwrap_err();
      assert_eq!(error.kind(), ConversionErrorKind::Shared);
      let error = error
        .into_value()
        .try_into_vec_in(book.ledger())
        .unwrap_err();
      assert_eq!(error.kind(), ConversionErrorKind::Shared);
      drop(peer);
      book.refuse(Some(0));
      let error = error
        .into_value()
        .try_into_mut_in(book.ledger())
        .unwrap_err();
      assert_eq!(error.kind(), ConversionErrorKind::AllocError);
      book.refuse(None);
      let handle = error.into_value();
      assert_eq!((handle.as_slice().as_ptr(), handle.len()), (base, 100));
      let buffer = handle.try_into_mut_in(book.ledger()).unwrap();
      assert_eq!((buffer.as_slice().as_ptr(), buffer.len()), (base, 100));
    }
    thaws(&book, Bytes::try_from_vec(vector(100)).unwrap());
    thaws(
      &book,
      VecN::<u8, { 2 * WORD }, _>::try_from_vec(vector(100)).unwrap(),
    );

    let inline = Bytes::copy_from_slice_in(b"inline", book.ledger());
    refuse(0);
    let error = inline.try_into_vec_in(book.ledger()).unwrap_err();
    assert_eq!(error.kind(), ConversionErrorKind::AllocError);
    assert_eq!(error.into_value(), *b"inline");

    refuse(0);
    let refused = Bytes::try_copy_from_slice_in(&[7; 100], book.ledger());
    assert_eq!(refused.unwrap_err(), packvec::TryReserveError::AllocError);
    book.refuse(None);
    book.check();
  }

  #[test]
  fn a_copy_in_an_allocator_asks_once() {
    fn use_it<T: Element + Send + Sync, A: Allocator>(mut handle: Handle<T, DefaultSize, A>) {
      let clone = handle.clone();
      let slice = handle.slice(1..);
      handle.advance(1);
      handle.truncate(20);
      assert_eq!(clone.len() - 1, slice.len());
    }
    fn check<T: Element + Copy + Send + Sync>() {
      let values = elements::<T>(100);
      let book = Book::new();
      use_it(Handle::copy_from_slice_in(&values, book.ledger()));
      assert_eq!(book.requests(), 1);
      book.check();
      let arena = Bump::new();
      let handle = Handle::<T, DefaultSize, _>::copy_from_slice_in(&values, &arena);
      assert_eq!(arena.live_blocks(), 1);
      let clone = handle.clone();
      assert_eq!(arena.live_blocks(), 1);
      drop(clone);
      use_it(handle);
      assert_eq!(arena.live_blocks(), 0);
      let handle = Handle::<T, DefaultSize, _>::copy_from_slice_in(&values, TlsBump::new());
      let clone = handle.clone();
      assert_eq!(TlsBump::live_blocks(), 1);
      drop(clone);
      use_it(handle);
      assert_eq!(TlsBump::live_blocks(), 0);
    }
    check::<u8>();
    check::<u16>();
    check::<()>();
  }

  #[test]
  fn a_destructor_that_panics_in_a_hidden_end() {
    type Bombs<'a> = Handle<Bomb<'a>, U0, Ledger>;
    const TAKES: [fn(Bombs<'_>, Ledger); 2] = [
      |handle, alloc| drop(handle.try_into_mut_in(alloc)),
      |handle, alloc| drop(handle.try_into_vec_in(alloc)),
    ];
    for take in TAKES {
      for spare in [0, 20] {
        for k in 1..=6 {
          let book = Book::new();
          let fuse = Fuse::new(k);
          let mut values = Vec::with_capacity_in(6 + spare, book.ledger());
          values.extend((0..6).map(|_| Bomb(&fuse)));
          let mut handle = Bombs::from(values);
          handle.advance(2);
          handle.truncate(2);
          let alloc = book.ledger();
          assert!(catch_unwind(AssertUnwindSafe(|| take(handle, alloc))).is_err());
          assert_eq!(fuse.drops(), 6);
          book.check();
        }
      }
    }
  }

  #[test]
  fn a_threads_own_arena_stays_there() {
    let arena = Bump::new();
    let mut values = Vec::with_capacity_in(40, &arena);
    values.extend(0..40u8);
    let handle = Bytes::from(values);
    let clone = handle.clone();
    assert_eq!(
      clone.slice(10..20).as_slice(),
      &(10..20).collect::<Vec<u8>>()
    );
    drop(clone);
    let mut buffer = handle.into_mut_in(&arena);
    buffer.extend(40..80u8);
    let copy = Bytes::copy_from_slice_in(&buffer, &arena);
    let peer = copy.clone();
    let values = copy.into_vec_in(&arena);
    assert_eq!(values, peer.as_slice());
    let global = Handle::<u8, DefaultSize, _>::copy_from_slice_in(&values, Global);
    assert_eq!(global, peer);
    drop((buffer, peer, values));
    assert_eq!(arena.live_blocks(), 0);
  }
}

#[test]
fn an_inline_freeze_drops_the_allocator_once() {
  fn check<S: WritableSize<u8>>() {
    let book = Book::new();
    let mut buffer = VecMut::<u8, S, _>::new_in(book.ledger());
    buffer.extend([1, 2]);
    let frozen = buffer.freeze();
    assert!(frozen.allocator().is_none());
    // The handle still lives, and the allocator is gone.
    book.check();
    assert_eq!(frozen.as_slice(), [1, 2]);
  }
  check::<Words<WORD>>();
  check::<Words<{ 2 * WORD }>>();
  check::<Words<{ 4 * WORD }>>();
}

// ---- owners and frozen buffers ----

#[cfg(packvec_atomic)]
mod owners {
  use super::*;
  use packvec::{Bytes, ConversionError, VecN};
  use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

  type Handle<T, S, A> = packvec::Vec<T, S, A>;
  type TwoWords = Words<{ 2 * WORD }>;

  /// An owner of a vector.
  struct Keeps<T>(Vec<T>);

  impl<T> AsRef<[T]> for Keeps<T> {
    fn as_ref(&self) -> &[T] {
      &self.0
    }
  }

  // ---- every sequence of operations on buffers and handles ----

  enum Form<T, S: InlineSize, A: Allocator> {
    Buffer(VecMut<T, S, A>),
    Handle(Handle<T, S, A>),
  }

  struct Part<T, S: InlineSize, A: Allocator> {
    form: Form<T, S, A>,
    model: Vec<T>,
    /// Whether the elements lie with a [`Keeps`], which lends them for reading.
    lent: bool,
  }

  /// What a buffer became, or that buffer. `others` says whether another buffer lives.
  fn frozen<T, S: InlineSize, A: Allocator>(
    result: Result<Handle<T, S, A>, ConversionError<VecMut<T, S, A>>>,
    others: bool,
  ) -> Form<T, S, A> {
    match result {
      Ok(handle) => Form::Handle(handle),
      Err(error) => {
        assert_eq!(S::HANDLE_BYTES, 2 * WORD);
        if error.kind() != ConversionErrorKind::Shared || !others {
          assert_eq!(error.kind(), ConversionErrorKind::Unrepresentable);
        }
        Form::Buffer(error.into_value())
      }
    }
  }

  /// As above, for a handle that was `alone` or not, and whose elements are `lent` or its own.
  fn thawed<T, S: InlineSize, A: Allocator>(
    result: Result<VecMut<T, S, A>, ConversionError<Handle<T, S, A>>>,
    alone: bool,
    lent: bool,
  ) -> Form<T, S, A> {
    assert_eq!(result.is_ok(), alone);
    match result {
      Ok(buffer) => Form::Buffer(buffer),
      Err(error) => {
        let kinds = [ConversionErrorKind::Shared, ConversionErrorKind::ReadOnly];
        assert_eq!(error.kind(), kinds[usize::from(lent)]);
        Form::Handle(error.into_value())
      }
    }
  }

  fn elements<T: Element>(from: u8, len: u8) -> Vec<T> {
    (from..from + len).map(T::make).collect()
  }

  fn step<T: Element + Send + Sync + 'static, S: WritableSize<T>, A: Allocator + Clone>(
    parts: &mut Vec<Part<T, S, A>>,
    choice: usize,
    fresh: impl FnOnce() -> A,
  ) {
    let (operation, index) = (choice % OPERATIONS, choice / OPERATIONS);
    let room = parts.len() < HANDLES;
    if operation < 2 {
      if !room {
        return;
      }
      let model = elements::<T>(1, 3);
      let form = if operation == 0 {
        let mut buffer = VecMut::with_capacity_in(40, fresh());
        buffer.extend(model.iter().cloned());
        Form::Buffer(buffer)
      } else {
        match Handle::try_from_owner_in(Keeps(model.clone()), fresh()) {
          Ok(handle) => Form::Handle(handle),
          Err(error) => {
            assert_eq!(error.kind(), ConversionErrorKind::Unrepresentable);
            assert_eq!(error.into_value().0, model);
            return;
          }
        }
      };
      let lent = operation == 1;
      parts.push(Part { form, model, lent });
      return;
    }
    if index >= parts.len() || operation == 12 {
      if index < parts.len() {
        parts.remove(index);
      }
      return;
    }
    let Part {
      form,
      mut model,
      lent,
    } = parts.remove(index);
    let others = parts
      .iter()
      .any(|part| matches!(part.form, Form::Buffer(_)));
    let mut other = None;
    let form = match form {
      Form::Buffer(mut buffer) => match operation {
        2 => frozen(buffer.try_freeze(), others),
        3 => frozen(buffer.try_freeze_shared(), others),
        4 if room && buffer.capacity() >= 1 => {
          let rest = buffer.split_off(1);
          let model = model.split_off(model.len().min(1));
          other = Some((Form::Buffer(rest), model));
          Form::Buffer(buffer)
        }
        5 if !model.is_empty() => {
          buffer.advance(1);
          model.remove(0);
          Form::Buffer(buffer)
        }
        6 => {
          buffer.truncate(1);
          model.truncate(1);
          Form::Buffer(buffer)
        }
        7 if room => {
          other = Some((Form::Buffer(buffer.clone()), model.clone()));
          Form::Buffer(buffer)
        }
        8 => {
          let values = elements::<T>(10, 2);
          model.extend(values.iter().cloned());
          buffer.extend(values);
          Form::Buffer(buffer)
        }
        10 => {
          let values = buffer.into_vec();
          assert_eq!(values.as_slice(), model);
          Form::Buffer(VecMut::try_from_vec(values).unwrap())
        }
        11 if room && !model.is_empty() => {
          let front = buffer.split_to(1);
          let rest = model.split_off(1);
          other = Some((Form::Buffer(front), std::mem::replace(&mut model, rest)));
          Form::Buffer(buffer)
        }
        _ => Form::Buffer(buffer),
      },
      Form::Handle(mut handle) => match operation {
        2 if room => {
          other = Some((Form::Handle(handle.clone()), model.clone()));
          Form::Handle(handle)
        }
        3 if room && !model.is_empty() => {
          other = Some((Form::Handle(handle.slice(1..)), model[1..].to_vec()));
          Form::Handle(handle)
        }
        4 if room && !model.is_empty() => {
          let rest = handle.split_off(1);
          other = Some((Form::Handle(rest), model.split_off(1)));
          Form::Handle(handle)
        }
        5 if !model.is_empty() => {
          handle.advance(1);
          model.remove(0);
          Form::Handle(handle)
        }
        6 => {
          handle.truncate(1);
          model.truncate(1);
          Form::Handle(handle)
        }
        7 => {
          handle.clear();
          model.clear();
          Form::Handle(handle)
        }
        9 => {
          let alone = handle.is_unique();
          thawed(handle.try_into_mut_in(fresh()), alone, lent)
        }
        10 => {
          let alone = handle.is_unique();
          let taken = handle.try_into_vec_in(fresh());
          thawed(
            taken.map(|values| {
              assert_eq!(values.as_slice(), model);
              VecMut::try_from_vec(values).unwrap()
            }),
            alone,
            lent,
          )
        }
        _ => Form::Handle(handle),
      },
    };
    parts.insert(index, Part { form, model, lent });
    if let Some((form, model)) = other {
      parts.push(Part { form, model, lent });
    }
  }

  fn drive<E: Source, T: Element + Send + Sync + 'static, S: WritableSize<T>>(depth: usize) {
    let mut path = Path::default();
    loop {
      let source = E::new();
      {
        let capacity = [4, 40][path.choose(2)];
        let model = elements::<T>(1, 4);
        let mut buffer = VecMut::<T, S, _>::with_capacity_in(capacity, source.alloc());
        buffer.extend(model.iter().cloned());
        let form = Form::Buffer(buffer);
        let mut parts = vec![Part {
          form,
          model,
          lent: false,
        }];
        for _ in 0..depth {
          let choice = path.choose(OPERATIONS * parts.len().max(1));
          step(&mut parts, choice, || source.alloc());
          for part @ Part { form, model, .. } in &parts {
            let elements = match form {
              Form::Buffer(buffer) => buffer.as_slice(),
              Form::Handle(handle) => handle.as_slice(),
            };
            assert_eq!(elements, model, "{:?}", path.steps);
            // A handle of the budget `U0` holds no element in itself.
            let own = std::ptr::from_ref(part).addr();
            let within = (own..own + size_of_val(part)).contains(&elements.as_ptr().addr());
            assert!(
              S::USIZE != 0 || elements.is_empty() || !within,
              "{:?}",
              path.steps
            );
          }
        }
      }
      source.check();
      if !path.next() {
        return;
      }
    }
  }

  fn drive_sources<T: Element + Send + Sync + 'static, S: WritableSize<T>>(depth: usize) {
    drive::<Arc<Book>, T, S>(depth);
    let depth = if cfg!(miri) { depth.min(1) } else { depth };
    drive::<Bump, T, S>(depth);
    drive::<Tls, T, S>(depth);
  }

  fn drive_budgets<T: Element + Copy + Send + Sync + 'static>(depth: usize) {
    drive_sources::<T, TwoWords>(depth);
    drive_sources::<T, Words<{ 3 * WORD }>>(depth);
    drive_sources::<T, Words<{ 4 * WORD }>>(depth);
    drive_sources::<T, U136>(depth);
    drive_sources::<T, U0>(depth);
  }

  const OTHERS: usize = if cfg!(miri) { 1 } else { SHALLOW };

  #[test]
  fn every_sequence_of_both_over_bytes() {
    drive_sources::<u8, DefaultSize>(if cfg!(miri) { SHALLOW } else { DEEP });
    drive_budgets::<u8>(OTHERS);
  }

  #[test]
  fn every_sequence_of_both_over_other_elements() {
    drive_budgets::<usize>(OTHERS);
    drive_budgets::<()>(OTHERS);
    drive_budgets::<Wide>(OTHERS);
  }

  #[test]
  fn every_sequence_of_both_over_boxes() {
    drive_sources::<Box<u8>, U0>(SHALLOW);
  }

  // ---- what a program does that may not lose to refused memory while it splits ----

  const BYTES: [u8; 100] = [7; 100];

  /// The requests for memory while a handle is taken to pieces.
  fn requests_of_the_pieces<S: InlineSize, A: Allocator>(
    mut handle: Handle<u8, S, A>,
    requests: impl Fn() -> usize,
  ) -> usize {
    assert_eq!(handle.as_slice(), BYTES);
    let before = requests();
    let whole = (handle.clone(), handle.slice(1..90));
    let mut front = handle.split_to(40);
    let mut back = handle.split_off(30);
    let ends = (front.try_split_to(10), back.try_split_off(10));
    handle.advance(1);
    handle.truncate(20);
    let made = requests() - before;
    assert!(whole.0.as_slice() == BYTES && ends.0.is_ok() && ends.1.is_ok());
    made
  }

  #[test]
  fn a_frozen_buffer_has_all_the_memory_that_its_pieces_need() {
    /// A buffer that is full, one with room to spare, and the end of one that was split.
    fn buffers<S: InlineSize, A: Allocator + Clone>(
      fresh: impl Fn() -> A,
      take: impl Fn(VecMut<u8, S, A>),
    ) {
      for spare in [0, 60] {
        let mut values = Vec::with_capacity_in(BYTES.len() + spare, fresh());
        values.extend_from_slice(&BYTES);
        take(VecMut::try_from_vec(values).unwrap());
      }
      if S::HANDLE_BYTES > 2 * WORD {
        let mut values = Vec::with_capacity_in(150, fresh());
        values.resize(150, 7);
        let mut front = VecMut::try_from_vec(values).unwrap();
        take(front.split_off(50));
        drop(front);
      }
    }
    fn check<S: InlineSize>() {
      let book = Book::new();
      let count = |handle: Handle<u8, S, Ledger>| {
        assert_eq!(requests_of_the_pieces(handle, || book.requests()), 0);
      };
      count(Handle::try_copy_from_slice_in(&BYTES, book.ledger()).unwrap());
      if S::HANDLE_BYTES > 2 * WORD {
        count(Handle::try_from_owner_in(BYTES, book.ledger()).unwrap());
      }
      buffers(
        || book.ledger(),
        |buffer| count(buffer.try_freeze_shared().unwrap()),
      );
      book.check();

      let count = |handle: Handle<u8, S, TlsBump>, asks: usize| {
        assert_eq!(requests_of_the_pieces(handle, TlsBump::requests), asks);
      };
      count(
        Handle::try_copy_from_slice_in(&BYTES, TlsBump::new()).unwrap(),
        0,
      );
      if S::HANDLE_BYTES > 2 * WORD {
        count(Handle::try_from_owner_in(BYTES, TlsBump::new()).unwrap(), 0);
      }
      buffers(TlsBump::new, |buffer| {
        // Two words hold a full buffer without a block, where the allocator needs no place either.
        let bare = S::HANDLE_BYTES == 2 * WORD && buffer.capacity() == buffer.len();
        count(buffer.try_freeze_shared().unwrap(), usize::from(bare));
      });
      assert_eq!(TlsBump::live_blocks(), 0);
    }
    check::<TwoWords>();
    check::<Words<{ 3 * WORD }>>();
    check::<Words<{ 4 * WORD }>>();
    check::<U136>();
    check::<U0>();
  }

  #[test]
  fn shared_header_spare_holds_the_promise_tightly() {
    #[repr(align(32))]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Align32([u8; 32]);

    assert_eq!(size_of::<TlsBump>(), 0);
    #[cfg(target_pointer_width = "64")]
    assert_eq!(size_of::<Ledger>(), 16);

    // Zero where a budget takes no vector over, and for zero-sized element types.
    type OneWord = Words<WORD>;
    assert_eq!(Handle::<u8, OneWord, TlsBump>::SHARED_HEADER_SPARE, 0);
    assert_eq!(Handle::<u8, OneWord, Ledger>::SHARED_HEADER_SPARE, 0);
    assert_eq!(Handle::<u16, OneWord, Ledger>::SHARED_HEADER_SPARE, 0);
    assert_eq!(Handle::<u64, OneWord, Ledger>::SHARED_HEADER_SPARE, 0);
    assert_eq!(Handle::<[u8; 3], OneWord, Ledger>::SHARED_HEADER_SPARE, 0);
    assert_eq!(Handle::<Align32, OneWord, Ledger>::SHARED_HEADER_SPARE, 0);
    assert_eq!(Handle::<(), DefaultSize, TlsBump>::SHARED_HEADER_SPARE, 0);
    assert_eq!(Handle::<(), DefaultSize, Ledger>::SHARED_HEADER_SPARE, 0);
    assert_eq!(Handle::<(), U0, Ledger>::SHARED_HEADER_SPARE, 0);
    assert_eq!(Handle::<(), TwoWords, Ledger>::SHARED_HEADER_SPARE, 0);

    fn exact_vec<T: Clone, A: Allocator>(
      len: usize,
      spare: usize,
      value: T,
      mut fresh: impl FnMut() -> A,
    ) -> Vec<T, A> {
      let cap = len + spare;
      loop {
        let mut values = Vec::with_capacity_in(cap, fresh());
        if values.capacity() == cap {
          values.resize(len, value);
          return values;
        }
      }
    }

    fn exercise<T: Clone + Send + Sync, S: InlineSize, A: Allocator>(
      len: usize,
      spare: usize,
      value: T,
      fresh: impl FnMut() -> A,
      requests: impl Fn() -> usize,
    ) -> usize {
      let values = exact_vec(len, spare, value, fresh);
      let before = requests();
      let mut handle = Handle::<T, S, A>::try_from_shared_vec(values).unwrap();
      let clone = handle.clone();
      let slice = handle.slice(1..len);
      let front = handle.split_to(1);
      let back = handle.split_off(1);
      let asked = requests() - before;
      assert_eq!(clone.len(), len);
      assert_eq!(slice.len(), len - 1);
      assert_eq!(front.len(), 1);
      assert_eq!(handle.len(), 1);
      assert_eq!(back.len(), len - 2);
      drop((clone, slice, front, back, handle));
      asked
    }

    fn check_one<T: Clone + Send + Sync, S: InlineSize>(value: T) {
      let spare_zero = Handle::<T, S, TlsBump>::SHARED_HEADER_SPARE;
      assert!(spare_zero > 0);
      let mut asked_when_short = false;
      for len in 3..=10 {
        assert_eq!(
          exercise::<T, S, TlsBump>(
            len,
            spare_zero,
            value.clone(),
            TlsBump::new,
            TlsBump::requests
          ),
          0,
          "TlsBump asked with exact SHARED_HEADER_SPARE={spare_zero} at len={len}"
        );
        if exercise::<T, S, TlsBump>(
          len,
          spare_zero - 1,
          value.clone(),
          TlsBump::new,
          TlsBump::requests,
        ) > 0
        {
          asked_when_short = true;
        }
      }
      assert!(
        asked_when_short,
        "TlsBump never asked with SHARED_HEADER_SPARE - 1 ({})",
        spare_zero - 1
      );
      assert_eq!(TlsBump::live_blocks(), 0);

      let book = Book::new();
      let spare_sized = Handle::<T, S, Ledger>::SHARED_HEADER_SPARE;
      assert!(spare_sized > 0);
      let mut asked_when_short = false;
      for len in 3..=10 {
        assert_eq!(
          exercise::<T, S, Ledger>(
            len,
            spare_sized,
            value.clone(),
            || book.ledger(),
            || book.requests(),
          ),
          0,
          "Ledger asked with exact SHARED_HEADER_SPARE={spare_sized} at len={len}"
        );
        if exercise::<T, S, Ledger>(
          len,
          spare_sized - 1,
          value.clone(),
          || book.ledger(),
          || book.requests(),
        ) > 0
        {
          asked_when_short = true;
        }
      }
      assert!(
        asked_when_short,
        "Ledger never asked with SHARED_HEADER_SPARE - 1 ({})",
        spare_sized - 1
      );
      book.check();
    }

    fn check_budget<S: InlineSize>() {
      check_one::<u8, S>(7);
      check_one::<u16, S>(0x1234);
      check_one::<u64, S>(0x0123_4567_89ab_cdef);
      check_one::<[u8; 3], S>([1, 2, 3]);
      check_one::<Align32, S>(Align32([9; 32]));
    }

    check_budget::<DefaultSize>();
    check_budget::<U0>();
    check_budget::<TwoWords>();
  }

  // ---- an arena of one thread ----

  #[test]
  fn a_threads_own_arena_goes_the_whole_way() {
    const BYTES: [u8; 100] = [7; 100];
    fn whole_way() {
      let mut left = BytesMut::new_in(TlsBump::new());
      left.extend_from_slice(&BYTES);
      let right = left.split_off(60);
      let left = left.freeze();
      let right: Bytes<TlsBump> = right.into();
      assert_eq!((left.as_slice(), right.as_slice()), BYTES.split_at(60));
      let slice = left.slice(10..40);
      let clone = right.clone();
      assert_eq!((slice.as_slice(), clone.len()), (&BYTES[10..40], 40));
      drop(clone);
      let mut buffer = right.try_into_mut_in(TlsBump::new()).unwrap();
      buffer.extend_from_slice(&BYTES);
      assert_eq!(buffer.len(), 140);
      let values = buffer.into_vec();
      assert_eq!((&values[..100], &values[40..]), (&BYTES[..], &BYTES[..]));
      drop((left, slice));
      let owner = Bytes::from_owner_in(BYTES, TlsBump::new());
      assert_eq!(owner.slice(90..).as_slice(), &BYTES[90..]);
    }
    assert_eq!(TlsBump::live_blocks(), 0);
    #[cfg(all(feature = "std", not(miri)))]
    assert_eq!(allocation_counter::measure(whole_way).count_total, 0);
    #[cfg(not(all(feature = "std", not(miri))))]
    whole_way();
    assert_eq!(TlsBump::live_blocks(), 0);
  }

  // ---- owners ----

  /// An owner of its own elements, which notes where it showed them.
  struct Placed {
    bytes: [u8; 8],
    shown: Cell<usize>,
    drops: Arc<AtomicUsize>,
  }

  impl AsRef<[u8]> for Placed {
    fn as_ref(&self) -> &[u8] {
      assert_eq!(self.shown.replace(std::ptr::from_ref(self).addr()), 0);
      &self.bytes
    }
  }

  impl Drop for Placed {
    fn drop(&mut self) {
      self.drops.fetch_add(1, SeqCst);
      assert_eq!(self.shown.get(), std::ptr::from_ref(self).addr());
      assert_eq!(self.bytes, *b"unmoved!");
    }
  }

  #[test]
  fn an_owner_stays_where_it_was_shown() {
    let book = Book::new();
    let drops = Arc::new(AtomicUsize::new(0));
    let placed = || Placed {
      bytes: *b"unmoved!",
      shown: Cell::new(0),
      drops: drops.clone(),
    };
    let mut handle = Bytes::from_owner_in(placed(), book.ledger());
    let clone = handle.clone();
    let slice = clone.slice(2..5);
    handle.advance(4);
    drop(clone);
    assert_eq!(
      (handle.as_slice(), slice.as_slice()),
      (&b"ved!"[..], &b"mov"[..])
    );
    assert!(!handle.is_unique());
    drop(handle);
    assert_eq!(drops.load(SeqCst), 0);
    drop(slice);
    assert_eq!(drops.load(SeqCst), 1);
    book.check();

    drop(Bytes::from_owner(placed()));
    assert_eq!(drops.load(SeqCst), 2);
  }

  #[test]
  fn an_owner_whose_as_ref_panics() {
    struct Shy(Arc<AtomicUsize>);
    impl AsRef<[u8]> for Shy {
      fn as_ref(&self) -> &[u8] {
        panic!("as_ref panic")
      }
    }
    impl Drop for Shy {
      fn drop(&mut self) {
        self.0.fetch_add(1, SeqCst);
      }
    }
    const MAKES: &[fn(Shy, Ledger)] = &[
      |owner, alloc| drop(Bytes::try_from_owner_in(owner, alloc)),
      #[cfg(feature = "bytemuck")]
      |owner, alloc| drop(Bytes::try_from_bytemuck_owner_in(owner, alloc)),
      #[cfg(feature = "zerocopy")]
      |owner, alloc| drop(Bytes::try_from_zerocopy_owner_in(owner, alloc)),
    ];
    for make in MAKES {
      let book = Book::new();
      let drops = Arc::new(AtomicUsize::new(0));
      let (owner, alloc) = (Shy(drops.clone()), book.ledger());
      assert!(catch_unwind(AssertUnwindSafe(|| make(owner, alloc))).is_err());
      assert_eq!(drops.load(SeqCst), 1);
      book.check();
    }
  }

  #[test]
  fn an_owner_whose_destructor_panics() {
    struct Loud;
    impl AsRef<[u8]> for Loud {
      fn as_ref(&self) -> &[u8] {
        b"loud"
      }
    }
    impl Drop for Loud {
      fn drop(&mut self) {
        panic!("owner drop panic")
      }
    }
    let book = Book::new();
    let handle = Bytes::from_owner_in(Loud, book.ledger());
    assert!(catch_unwind(AssertUnwindSafe(|| drop(handle))).is_err());
    book.check();
  }

  #[test]
  fn an_owner_too_long_comes_back() {
    #[derive(Debug, PartialEq)]
    struct Long(u8);
    impl AsRef<[()]> for Long {
      fn as_ref(&self) -> &[()] {
        // SAFETY: Units have no bytes, so any length is valid at any aligned address.
        unsafe {
          std::slice::from_raw_parts(
            std::ptr::NonNull::dangling().as_ptr(),
            isize::MAX as usize + 1,
          )
        }
      }
    }
    let book = Book::new();
    let error =
      Handle::<(), DefaultSize, _>::try_from_owner_in(Long(9), book.ledger()).unwrap_err();
    assert_eq!(error.kind(), ConversionErrorKind::Unrepresentable);
    assert_eq!(error.into_value(), Long(9));
    book.check();

    // A handle of two words asks for nothing.
    let owner = Keeps(vec![1u8]);
    let error = Handle::<u8, TwoWords, _>::try_from_owner_in(owner, book.ledger()).unwrap_err();
    assert_eq!(error.kind(), ConversionErrorKind::Unrepresentable);
    assert_eq!(error.into_value().0, [1]);
    assert_eq!(book.requests(), 1);
    book.check();
  }

  // ---- refused memory ----

  #[test]
  fn refused_memory_gives_the_owner_back() {
    let book = Book::new();
    book.refuse(Some(0));
    let error = Bytes::try_from_owner_in(Keeps(vec![1u8, 2]), book.ledger()).unwrap_err();
    assert_eq!(error.kind(), ConversionErrorKind::AllocError);
    let owner = error.into_value();
    book.check();

    #[cfg(feature = "bytemuck")]
    let owner = {
      book.refuse(Some(0));
      let error = Bytes::try_from_bytemuck_owner_in(owner, book.ledger()).unwrap_err();
      assert_eq!(error.kind(), packvec::ByteOwnerErrorKind::AllocError);
      error.into_owner()
    };
    #[cfg(feature = "zerocopy")]
    let owner = {
      book.refuse(Some(0));
      let error = Bytes::try_from_zerocopy_owner_in(owner, book.ledger()).unwrap_err();
      assert_eq!(error.kind(), packvec::ByteOwnerErrorKind::AllocError);
      error.into_owner()
    };
    book.check();

    // One request is all there is.
    book.refuse(Some(1));
    let handle = Bytes::from_owner_in(owner, book.ledger());
    assert_eq!(handle.as_slice(), [1, 2]);
    drop(handle);
    book.check();
  }

  #[test]
  fn empty_boxed_slice_returns_blank_handle_without_allocating() {
    fn check<T: Send + Sync + Debug, S: InlineSize>() {
      for refuse in [Some(0), None] {
        let book = Book::new();
        book.refuse(refuse);
        let empty = Vec::<T, Ledger>::new_in(book.ledger()).into_boxed_slice();
        let handle = Handle::<T, S, Ledger>::try_from_boxed_slice(empty)
          .ok()
          .unwrap();
        assert!(handle.is_empty());
        assert!(handle.allocator().is_none());
        assert!(handle.is_unique());
        assert_eq!(book.requests(), 0);
        assert_eq!(book.live_blocks(), 0);
        // The allocator was dropped on conversion while the empty handle stays alive.
        book.check();
        drop(handle);
      }
    }

    fn check_unrepresentable<T: Send + Sync + Debug, S: InlineSize>() {
      let book = Book::new();
      book.refuse(Some(0));
      let empty = Vec::<T, Ledger>::new_in(book.ledger()).into_boxed_slice();
      let error = Handle::<T, S, Ledger>::try_from_boxed_slice(empty)
        .err()
        .unwrap();
      assert_eq!(error.kind(), ConversionErrorKind::Unrepresentable);
      assert!(error.into_value().is_empty());
      assert_eq!(book.requests(), 0);
      book.check();
    }

    check::<(), U0>();
    check::<(), Words<{ 3 * WORD }>>();
    check::<(), DefaultSize>();
    check::<(), U136>();

    check::<u8, U0>();
    check::<u8, TwoWords>();
    check::<u8, Words<{ 3 * WORD }>>();
    check::<u8, DefaultSize>();
    check::<u8, U136>();

    check_unrepresentable::<(), Words<WORD>>();
    check_unrepresentable::<(), TwoWords>();
    check_unrepresentable::<u8, Words<WORD>>();
  }

  #[test]
  fn refused_memory_gives_the_buffer_back() {
    type Buffer<S> = VecMut<u8, S, Ledger>;
    type Freezes<S> =
      [fn(Buffer<S>) -> Result<Handle<u8, S, Ledger>, ConversionError<Buffer<S>>>; 2];

    // An exact buffer, which leaves no room for a header.
    fn exact<S: WritableSize<u8>>(book: &Arc<Book>) -> Buffer<S> {
      let mut values = Vec::with_capacity_in(80, book.ledger());
      values.extend(0..80);
      VecMut::try_from_vec(values).unwrap()
    }

    fn check<S: WritableSize<u8>>() {
      let freezes: Freezes<S> = [
        |buffer| buffer.try_freeze(),
        |buffer| buffer.try_freeze_shared(),
      ];
      let shares = S::HANDLE_BYTES > 2 * WORD;
      for freeze in freezes {
        // Alone, after a sibling is gone, and beside one.
        for state in 0..if shares { 3 } else { 2 } {
          let book = Book::new();
          let mut buffer = exact::<S>(&book);
          let sibling = (state != 0).then(|| buffer.split_off(70));
          let sibling = sibling.filter(|_| state == 2);
          let (base, len) = (buffer.as_slice().as_ptr(), buffer.len());
          let (id, blocks) = (buffer.allocator().id(), book.live_blocks());
          book.refuse(Some(0));
          let error = freeze(buffer).unwrap_err();
          assert_eq!(error.kind(), ConversionErrorKind::AllocError);
          let buffer = error.into_value();
          assert_eq!((buffer.as_slice().as_ptr(), buffer.len()), (base, len));
          assert_eq!((buffer.allocator().id(), book.live_blocks()), (id, blocks));
          book.no_faults();

          let handle = freeze(buffer).unwrap();
          book.refuse(Some(0));
          let error = handle.try_into_mut_in(book.ledger()).unwrap_err();
          assert_eq!(error.kind(), ConversionErrorKind::AllocError);
          let mut handle = error.into_value();
          assert_eq!((handle.as_slice().as_ptr(), handle.len()), (base, len));
          handle.advance(1);

          // The buffer is handed over where it is alone, and copied beside a sibling.
          book.refuse(Some(0));
          let taken = handle.try_into_vec_in(book.ledger());
          book.refuse(None);
          let values = if sibling.is_some() {
            let error = taken.unwrap_err();
            assert_eq!(error.kind(), ConversionErrorKind::AllocError);
            let handle = error.into_value();
            assert_eq!(handle.as_slice().as_ptr(), base.wrapping_add(1));
            handle.try_into_vec_in(book.ledger()).unwrap()
          } else {
            taken.unwrap()
          };
          assert_eq!(values, (1..len as u8).collect::<Vec<_>>());
          assert_eq!(values.as_ptr() == base, sibling.is_none());
          drop((values, sibling));
          book.check();
        }
      }
    }
    check::<TwoWords>();
    check::<Words<{ 3 * WORD }>>();
    check::<DefaultSize>();
    check::<U136>();
    check::<U0>();
  }

  // ---- how often a freeze asks ----

  #[test]
  fn a_two_word_freeze_asks_only_where_it_must() {
    // The spare capacity, the skipped prefix, and the requests over a ledger and by default.
    const CASES: [(usize, usize, usize, u64); 5] = [
      (0, 0, 1, 0),
      (100, 0, 0, 0),
      (1, 0, 1, 1),
      (0, 3, 1, 1),
      (100, 3, 0, 0),
    ];
    fn buffer<A: Allocator>(spare: usize, skipped: usize, alloc: A) -> VecMut<u8, TwoWords, A> {
      let mut values = Vec::with_capacity_in(40 + spare, alloc);
      values.extend(0..40);
      let mut buffer = VecMut::try_from_vec(values).unwrap();
      buffer.advance(skipped);
      buffer
    }
    for (spare, skipped, by_ledger, by_default) in CASES {
      let book = Book::new();
      let source = buffer(spare, skipped, book.ledger());
      let (base, before) = (source.as_slice().as_ptr(), book.requests());
      let frozen = source.freeze();
      assert_eq!(book.requests() - before, by_ledger, "{spare} {skipped}");
      assert_eq!(frozen.as_slice().as_ptr(), base);
      assert_eq!((frozen.len(), frozen[0]), (40 - skipped, skipped as u8));
      drop(frozen);
      book.check();

      #[cfg(all(feature = "std", not(miri)))]
      {
        let source = buffer(spare, skipped, packvec::Global);
        let mut frozen = None;
        let requests = allocation_counter::measure(|| frozen = Some(source.freeze()));
        assert_eq!(requests.count_total, by_default, "{spare} {skipped}");
        assert_eq!(frozen.unwrap().len(), 40 - skipped);
      }
      #[cfg(not(all(feature = "std", not(miri))))]
      let _ = by_default;
    }
  }

  #[test]
  fn an_inline_freeze_into_shared_storage_asks_once() {
    fn check<T: Element + Copy + Send + Sync>() {
      let book = Book::new();
      let model = elements::<T>(1, 3);
      let mut buffer = VecMut::<T, DefaultSize, _>::new_in(book.ledger());
      buffer.extend(model.iter().copied());
      let id = buffer.allocator().id();
      assert_eq!(book.requests(), 0);
      book.refuse(Some(0));
      let error = buffer.try_freeze_shared().unwrap_err();
      assert_eq!(error.kind(), ConversionErrorKind::AllocError);
      let buffer = error.into_value();
      assert_eq!(
        (buffer.as_slice(), buffer.allocator().id()),
        (&model[..], id)
      );
      book.no_faults();

      let before = book.requests();
      let frozen = buffer.try_freeze_shared().unwrap();
      let clone = frozen.clone();
      assert_eq!(book.requests() - before, 1);
      assert_eq!(
        (frozen.as_slice(), clone.as_slice()),
        (&model[..], &model[..])
      );
      assert_eq!(clone.allocator().map(Ledger::id), Some(id));
      drop((frozen, clone));
      book.check();

      #[cfg(all(feature = "std", not(miri)))]
      {
        let buffer = model.iter().copied().collect::<VecMut<T, DefaultSize>>();
        let mut frozen = None;
        let requests = allocation_counter::measure(|| {
          frozen = buffer.try_freeze_shared().ok();
        });
        assert_eq!(requests.count_total, 1);
        assert_eq!(frozen.unwrap().as_slice(), model);
      }
    }
    check::<u8>();
    check::<u16>();
    check::<()>();

    // Without elements there is nothing to keep a block for.
    let book = Book::new();
    let empty = Bytes::new_in(book.ledger()).try_into_mut_in(book.ledger());
    let frozen = empty.unwrap().try_freeze_shared().unwrap();
    assert!(frozen.is_empty() && frozen.allocator().is_none());
    assert_eq!(book.requests(), 0);
    book.check();
  }

  // ---- who frees what ----

  #[test]
  fn a_two_word_freeze_after_a_split_uses_the_original() {
    let book = Book::new();
    let mut buffer = BytesMutN::<{ 2 * WORD }, _>::with_capacity_in(40, book.ledger());
    buffer.extend(0..40u8);
    let original = buffer.allocator().id();
    drop(buffer.split_off(30));
    assert_ne!(buffer.allocator().id(), original);
    let frozen: VecN<u8, { 2 * WORD }, _> = buffer.freeze();
    assert_eq!(frozen.allocator().map(Ledger::id), Some(original));
    // The buffer, and the header that ten spare bytes do not hold.
    assert_eq!(book.live_blocks(), 2);
    let values = frozen.try_into_vec_in(book.ledger()).unwrap();
    assert_eq!(values.allocator().id(), original);
    drop(values);
    book.check();
  }

  #[test]
  fn a_frozen_buffer_takes_the_allocator_beside_the_window() {
    let book = Book::new();
    let mut left = Boxes::with_capacity_in(8, book.ledger());
    left.extend(boxes(0..4));
    let right = left.split_off(2);
    let (one, two) = (left.allocator().id(), right.allocator().id());
    let (left, right) = (left.freeze(), right.freeze());
    assert_eq!(left.allocator().map(Ledger::id), Some(one));
    assert_eq!(right.allocator().map(Ledger::id), Some(two));
    assert!(left.is_unique() && right.is_unique());
    let thawed = left.try_into_mut_in(book.ledger()).unwrap();
    assert_eq!(thawed.allocator().id(), one);
    assert_eq!(
      (thawed.as_slice(), right.as_slice()),
      (&*boxes(0..2), &*boxes(2..4))
    );
    drop((right, thawed));
    book.check();
  }

  #[cfg(not(target_arch = "wasm32"))]
  #[test]
  fn a_frozen_half_and_its_sibling_on_two_threads() {
    for round in 0..if cfg!(miri) { 4 } else { 200 } {
      let book = Book::new();
      let mut left = Boxes::with_capacity_in(8, book.ledger());
      left.extend(boxes(0..4));
      let right = left.split_off(2);
      let (mut half, frozen) = if round % 2 == 0 {
        (left, right.freeze())
      } else {
        (right, left.freeze())
      };
      let clone = frozen.clone();
      std::thread::scope(|scope| {
        scope.spawn(move || {
          *half[0] += 1;
          drop(half);
        });
        scope.spawn(move || {
          let sum: u64 = clone.iter().map(|number| **number).sum();
          assert!(sum == 1 || sum == 5);
          drop(clone);
        });
        if round % 4 < 2 {
          drop(frozen);
        } else {
          let mut frozen = frozen;
          // Alone once the clone is gone, which the count alone orders before this.
          let mut buffer = loop {
            match frozen.try_into_mut_in(book.ledger()) {
              Ok(buffer) => break buffer,
              Err(error) => frozen = error.into_value(),
            }
            std::thread::yield_now();
          };
          *buffer[0] += 1;
          buffer.extend(boxes(6..12));
        }
      });
      book.check();
    }
  }

  #[test]
  fn a_destructor_that_panics_as_a_frozen_buffer_goes() {
    type Bombs<'a> = VecMut<Bomb<'a>, U0, Ledger>;
    // Each gets six elements in room for eight, and drops everything.
    const TAKES: [fn(Bombs<'_>, Ledger); 7] = [
      |buffer, _| drop(buffer.freeze()),
      |mut buffer, _| {
        let _right = buffer.split_off(3);
        drop(buffer.freeze());
      },
      |mut buffer, _| {
        let right = buffer.split_off(3);
        drop(buffer);
        drop(right.freeze());
      },
      |buffer, alloc| {
        let mut frozen = buffer.freeze();
        frozen.advance(2);
        frozen.truncate(2);
        drop(frozen.try_into_mut_in(alloc));
      },
      |buffer, alloc| {
        let mut frozen = buffer.freeze();
        frozen.advance(2);
        frozen.truncate(2);
        drop(frozen.try_into_vec_in(alloc));
      },
      |mut buffer, alloc| {
        let _right = buffer.split_off(5);
        let mut frozen = buffer.freeze();
        frozen.advance(2);
        frozen.truncate(1);
        drop(frozen.try_into_mut_in(alloc));
      },
      |mut buffer, alloc| {
        let _right = buffer.split_off(5);
        let mut frozen = buffer.freeze();
        frozen.advance(2);
        frozen.truncate(1);
        drop(frozen.try_into_vec_in(alloc));
      },
    ];
    for take in TAKES {
      for k in 1..=6 {
        let book = Book::new();
        let fuse = Fuse::new(k);
        let mut buffer = Bombs::with_capacity_in(8, book.ledger());
        buffer.extend((0..6).map(|_| Bomb(&fuse)));
        let alloc = book.ledger();
        assert!(catch_unwind(AssertUnwindSafe(|| take(buffer, alloc))).is_err());
        assert_eq!(fuse.drops(), 6);
        book.check();
      }
    }
  }
}

// ---- the handle of one thread ----

mod locals {
  use super::*;
  use packvec::{LocalVec, LocalVecN};
  use std::rc::Rc;

  type TwoWords = Words<{ 2 * WORD }>;

  /// An owner of a vector.
  #[derive(Debug, PartialEq)]
  struct Keeps<T>(Vec<T>);

  impl<T> AsRef<[T]> for Keeps<T> {
    fn as_ref(&self) -> &[T] {
      &self.0
    }
  }

  fn vector<T, A: Allocator>(
    elements: impl IntoIterator<Item = T>,
    capacity: usize,
    alloc: A,
  ) -> Vec<T, A> {
    let mut values = Vec::with_capacity_in(capacity, alloc);
    values.extend(elements);
    values
  }

  // ---- every sequence of operations ----

  struct View<T, S: InlineSize, A: Allocator> {
    handle: LocalVec<T, S, A>,
    model: Vec<T>,
  }

  const OPERATIONS: usize = 8;

  fn step<T: Element + 'static, S: InlineSize, A: Allocator>(
    views: &mut Vec<View<T, S, A>>,
    choice: usize,
    fresh: impl FnOnce() -> A,
  ) {
    let (operation, index) = (choice % OPERATIONS, choice / OPERATIONS);
    let room = views.len() < HANDLES;
    let elements = || (1..=3).map(T::make).collect::<Vec<T>>();
    let made = match operation {
      0 if room => {
        let handle = LocalVec::try_from_owner_in(Keeps(elements()), fresh()).unwrap();
        Some((handle, elements()))
      }
      1 | 2 if room => {
        let values = vector(elements(), [3, 40][operation - 1], fresh());
        Some((LocalVec::try_from_vec(values).unwrap(), elements()))
      }
      0..=2 => None,
      _ => {
        let Some(View { handle, model }) = views.get_mut(index) else {
          return;
        };
        match operation {
          3 if room => Some((handle.clone(), model.clone())),
          4 if room && !model.is_empty() => Some((handle.slice(1..), model[1..].to_vec())),
          5 if !model.is_empty() => {
            handle.advance(1);
            model.remove(0);
            None
          }
          6 => {
            handle.truncate(1);
            model.truncate(1);
            None
          }
          7 => {
            views.remove(index);
            None
          }
          _ => None,
        }
      }
    };
    if let Some((handle, model)) = made {
      views.push(View { handle, model });
    }
  }

  fn drive<E: Source, T: Element + 'static, S: InlineSize>(depth: usize) {
    let mut path = Path::default();
    loop {
      let source = E::new();
      {
        let model: Vec<T> = (1..=4).map(T::make).collect();
        let values = vector(
          model.iter().cloned(),
          [4, 40][path.choose(2)],
          source.alloc(),
        );
        let handle = LocalVec::<T, S, _>::try_from_vec(values).unwrap();
        let mut views = vec![View { handle, model }];
        for _ in 0..depth {
          let choice = path.choose(OPERATIONS * views.len().max(1));
          step(&mut views, choice, || source.alloc());
          for View { handle, model } in &views {
            assert_eq!(handle.as_slice(), model, "{:?}", path.steps);
            assert!(handle.allocator().is_some());
          }
        }
      }
      source.check();
      if !path.next() {
        return;
      }
    }
  }

  fn drive_sources<T: Element + 'static, S: InlineSize>(depth: usize) {
    drive::<Arc<Book>, T, S>(depth);
    let depth = if cfg!(miri) { depth.min(1) } else { depth };
    drive::<Bump, T, S>(depth);
    drive::<Tls, T, S>(depth);
  }

  fn drive_budgets<T: Element + 'static>(depth: usize) {
    drive_sources::<T, Words<{ 3 * WORD }>>(depth);
    drive_sources::<T, Words<{ 4 * WORD }>>(depth);
    drive_sources::<T, U136>(depth);
    drive_sources::<T, U0>(depth);
  }

  const OTHERS: usize = if cfg!(miri) { 1 } else { SHALLOW };

  #[test]
  fn every_sequence_of_local_handles() {
    drive_sources::<u8, DefaultSize>(DEEP);
    drive_budgets::<u8>(SHALLOW);
    drive_budgets::<()>(OTHERS);
    drive_budgets::<Wide>(OTHERS);
    drive_budgets::<Box<u8>>(OTHERS);
  }

  // ---- what is kept, and how often it asks ----

  #[test]
  fn a_local_vector_keeps_a_borrowed_arenas_buffer() {
    for capacity in [40, 100] {
      let arena = Bump::new();
      let values = vector(0..40u8, capacity, &arena);
      let base = values.as_ptr();
      assert_eq!(arena.live_blocks(), 1);
      let mut handle = LocalVec::<u8, DefaultSize, _>::try_from_vec(values).unwrap();
      assert_eq!(arena.live_blocks(), 2);
      assert_eq!((handle.as_slice().as_ptr(), handle.len()), (base, 40));
      let clone = handle.clone();
      let slice = handle.slice(10..20);
      handle.advance(30);
      assert_eq!(arena.live_blocks(), 2);
      assert_eq!(slice.as_slice().as_ptr(), base.wrapping_add(10));
      drop((handle, clone));
      assert_eq!(slice.as_slice(), &*(10..20).collect::<Vec<u8>>());
      drop(slice);
      assert_eq!(arena.live_blocks(), 0);
    }
  }

  #[test]
  fn a_buffer_becomes_a_local_vector() {
    let arena = Bump::new();
    let mut buffer = VecMut::<u8, DefaultSize, _>::new_in(&arena);
    buffer.extend(0..100);
    let base = buffer.as_slice().as_ptr();
    let handle = LocalVec::<u8, DefaultSize, _>::try_from_vec(buffer.into_vec()).unwrap();
    assert_eq!((handle.as_slice().as_ptr(), handle.len()), (base, 100));
    drop(handle);
    assert_eq!(arena.live_blocks(), 0);
  }

  #[test]
  fn an_empty_vector_and_one_that_is_too_long() {
    let book = Book::new();
    let empty = Vec::<u8, _>::new_in(book.ledger());
    let handle = LocalVec::<u8, DefaultSize, _>::try_from_vec(empty).unwrap();
    assert!(handle.is_empty() && handle.allocator().is_some());
    assert_eq!(book.live_blocks(), 1);
    drop(handle);
    book.check();

    let mut units = Vec::<(), _>::new_in(book.ledger());
    // SAFETY: A unit needs no memory, and has one value.
    unsafe { units.set_len(isize::MAX as usize + 1) };
    let error = LocalVec::<(), DefaultSize, _>::try_from_vec(units).unwrap_err();
    assert_eq!(error.kind(), ConversionErrorKind::Unrepresentable);
    assert_eq!(error.into_value().len(), isize::MAX as usize + 1);
    book.check();
  }

  // ---- refused memory ----

  #[test]
  fn refused_memory_gives_the_owner_or_the_vector_back() {
    let book = Book::new();
    let owner = Keeps(vec![1u8, 2]);

    // Two words hold nothing, whether there is memory or not.
    book.refuse(Some(0));
    let error = LocalVec::<u8, TwoWords, _>::try_from_owner_in(owner, book.ledger()).unwrap_err();
    assert_eq!(error.kind(), ConversionErrorKind::Unrepresentable);
    let owner = error.into_value();
    assert_eq!(book.requests(), 0);

    let error =
      LocalVec::<u8, DefaultSize, _>::try_from_owner_in(owner, book.ledger()).unwrap_err();
    assert_eq!(error.kind(), ConversionErrorKind::AllocError);
    let owner = error.into_value();
    assert_eq!(owner, Keeps(vec![1, 2]));

    #[cfg(feature = "bytemuck")]
    let owner = {
      book.refuse(Some(0));
      let error = LocalVec::<u8, DefaultSize, _>::try_from_bytemuck_owner_in(owner, book.ledger());
      let error = error.unwrap_err();
      assert_eq!(error.kind(), packvec::ByteOwnerErrorKind::AllocError);
      error.into_owner()
    };
    #[cfg(feature = "zerocopy")]
    let owner = {
      book.refuse(Some(0));
      let error = LocalVec::<u8, DefaultSize, _>::try_from_zerocopy_owner_in(owner, book.ledger());
      let error = error.unwrap_err();
      assert_eq!(error.kind(), packvec::ByteOwnerErrorKind::AllocError);
      error.into_owner()
    };
    assert_eq!(owner, Keeps(vec![1, 2]));
    book.check();

    book.refuse(None);
    let values = vector(0..40u8, 60, book.ledger());
    let (base, id) = (values.as_ptr(), values.allocator().id());
    let error = LocalVecN::<u8, { 2 * WORD }, _>::try_from_vec(values).unwrap_err();
    assert_eq!(error.kind(), ConversionErrorKind::Unrepresentable);
    book.refuse(Some(0));
    let error = LocalVec::<u8, DefaultSize, _>::try_from_vec(error.into_value()).unwrap_err();
    assert_eq!(error.kind(), ConversionErrorKind::AllocError);
    let values = error.into_value();
    assert_eq!((values.as_ptr(), values.capacity()), (base, 60));
    assert_eq!((values.len(), values.allocator().id()), (40, id));
    book.no_faults();
    let handle = LocalVec::<u8, DefaultSize, _>::try_from_vec(values).unwrap();
    assert_eq!(handle.as_slice().as_ptr(), base);
    drop(handle);
    book.check();
  }

  // ---- panics ----

  #[test]
  fn a_local_owner_whose_as_ref_panics() {
    struct Shy(Rc<Cell<usize>>);
    impl AsRef<[u8]> for Shy {
      fn as_ref(&self) -> &[u8] {
        panic!("as_ref panic")
      }
    }
    impl Drop for Shy {
      fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
      }
    }
    const MAKES: &[fn(Shy, Ledger)] = &[
      |owner, alloc| drop(LocalVec::<u8, DefaultSize, _>::from_owner_in(owner, alloc)),
      #[cfg(feature = "bytemuck")]
      |owner, alloc| {
        drop(LocalVec::<u8, DefaultSize, _>::try_from_bytemuck_owner_in(
          owner, alloc,
        ))
      },
      #[cfg(feature = "zerocopy")]
      |owner, alloc| {
        drop(LocalVec::<u8, DefaultSize, _>::try_from_zerocopy_owner_in(
          owner, alloc,
        ))
      },
    ];
    for make in MAKES {
      let book = Book::new();
      let drops = Rc::new(Cell::new(0));
      let (owner, alloc) = (Shy(drops.clone()), book.ledger());
      assert!(catch_unwind(AssertUnwindSafe(|| make(owner, alloc))).is_err());
      assert_eq!(drops.get(), 1);
      book.check();
    }
  }

  #[test]
  fn a_destructor_that_panics_as_the_last_window_goes() {
    for capacity in [6, 20] {
      for k in 1..=6 {
        let book = Book::new();
        let fuse = Fuse::new(k);
        let values = vector((0..6).map(|_| Bomb(&fuse)), capacity, book.ledger());
        let handle = LocalVec::<Bomb<'_>, DefaultSize, _>::try_from_vec(values).unwrap();
        let slice = handle.slice(2..3);
        drop(handle);
        assert_eq!(fuse.drops(), 0);
        assert!(catch_unwind(AssertUnwindSafe(|| drop(slice))).is_err());
        assert_eq!(fuse.drops(), 6);
        book.check();
      }
    }
  }

  // ---- the allocator ----

  #[test]
  fn allocator_in_each_backing() {
    // The hidden end is too long for the handle's own counts. Units take no memory.
    let long = 1usize << (usize::BITS / 2);
    let direct = LocalVec::from_rc(Rc::<[()]>::from(vec![(); long]));
    assert!(direct.allocator().is_none());
    let indirect = direct.slice(long - 1..);
    assert_eq!(indirect.len(), 1);
    assert!(indirect.allocator().is_none());
    assert!(indirect.try_into_original_rc().is_ok());

    let book = Book::new();
    let (one, two) = (book.ledger(), book.ledger());
    let ids = (one.id(), two.id());
    let owner = LocalVec::<u8, DefaultSize, _>::from_owner_in(Keeps(vec![1u8, 2]), one);
    let kept = LocalVec::<u8, DefaultSize, _>::try_from_vec(vector([3u8], 1, two)).unwrap();
    assert_eq!(owner.slice(1..).allocator().map(Ledger::id), Some(ids.0));
    assert_eq!(kept.clone().allocator().map(Ledger::id), Some(ids.1));
    drop((owner, kept));
    book.check();
    assert!(LocalVec::<u8>::from_owner([1, 2]).allocator().is_some());
  }

  #[test]
  fn a_local_handle_is_its_budget_for_every_allocator() {
    fn check<S: InlineSize>() {
      assert_eq!(size_of::<LocalVec<u8, S, Ledger>>(), S::HANDLE_BYTES);
      assert_eq!(
        size_of::<Option<LocalVec<u8, S, Ledger>>>(),
        S::HANDLE_BYTES
      );
    }
    check::<Words<{ 3 * WORD }>>();
    check::<DefaultSize>();
    check::<U136>();
  }
}
