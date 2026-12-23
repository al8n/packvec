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
const DEEP: usize = if cfg!(any(miri, debug_assertions)) {
  3
} else {
  4
};
const SHALLOW: usize = DEEP - 1;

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
  use support::{OwnedToken, StaticBump, Token};

  /// As `Source`, for an allocator that need not be `Clone`.
  trait Maker {
    type Alloc<'a>: Allocator
    where
      Self: 'a;
    fn new() -> Self;
    fn alloc(&self) -> Self::Alloc<'_>;
    fn check(&self);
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
    fn check(&self) {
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
    fn check(&self) {}
  }

  type Handle<T, S, A> = packvec::Vec<T, S, A>;

  /// How the driver copies a slice into an allocator, or gives the allocator back.
  trait CopyIn<T> {
    fn copy<S: InlineSize, A: Allocator>(values: &[T], alloc: A) -> Result<Handle<T, S, A>, A>;
  }

  struct Copies;

  impl<T: Copy + Send + Sync> CopyIn<T> for Copies {
    fn copy<S: InlineSize, A: Allocator>(values: &[T], alloc: A) -> Result<Handle<T, S, A>, A> {
      // Two words hold no zero-sized elements past the inline capacity.
      if size_of::<T>() == 0 && S::HANDLE_BYTES <= 2 * WORD {
        return Err(alloc);
      }
      Ok(Handle::copy_from_slice_in(values, alloc))
    }
  }

  /// For elements that are not `Copy`.
  struct NoCopies;

  impl<T> CopyIn<T> for NoCopies {
    fn copy<S: InlineSize, A: Allocator>(_: &[T], alloc: A) -> Result<Handle<T, S, A>, A> {
      Err(alloc)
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
        let copy = C::copy(&model, fresh()).ok();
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
                assert_eq!(error.kind(), ConversionErrorKind::Unrepresentable);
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
      source.check();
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
      assert_eq!(error.kind(), ConversionErrorKind::Unrepresentable);
      let error = error
        .into_value()
        .try_into_vec_in(book.ledger())
        .unwrap_err();
      assert_eq!(error.kind(), ConversionErrorKind::Unrepresentable);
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
