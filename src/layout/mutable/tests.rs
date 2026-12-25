use super::*;
use std::vec::Vec as StdVec;

// The budget of a handle of `N` bytes.
type Budget<const N: usize> = <[u8; N] as crate::AssocInlineSize>::Size;

// A heap buffer holding `bytes`, with room for as many again.
fn heap<S: InlineSize>(bytes: &[u8]) -> VecMut<u8, S> {
  let mut values = StdVec::with_capacity(2 * bytes.len());
  values.extend_from_slice(bytes);
  VecMut::<u8, S>::try_from_vec(values).ok().unwrap()
}

// A heap window moves to another budget as the same block, with its elements, room and place, and
// back. A one-word buffer cannot hold it, and an inline buffer has none to move.
#[test]
fn a_heap_window_moves_between_budgets_as_the_same_block() {
  fn moves<S: InlineSize, R: InlineSize>() {
    let source = heap::<S>(b"a heap window that moves between budgets");
    let window = source.storage.layout().block_ptr::<DefaultAlloc>().unwrap();
    let parts = (source.as_slice().as_ptr(), source.len(), source.capacity());
    let moved = source.try_into_budget::<R>().ok().unwrap();
    assert_eq!(
      moved.storage.layout().block_ptr::<DefaultAlloc>(),
      Some(window)
    );
    assert_eq!(
      (moved.as_slice().as_ptr(), moved.len(), moved.capacity()),
      parts
    );
    let back = moved.try_into_budget::<S>().ok().unwrap();
    assert_eq!(
      back.storage.layout().block_ptr::<DefaultAlloc>(),
      Some(window)
    );
    assert_eq!(back.as_slice(), b"a heap window that moves between budgets");
  }
  moves::<Budget<{ 2 * size_of::<usize>() }>, crate::DefaultSize>();
  moves::<Budget<{ 3 * size_of::<usize>() }>, typenum::U0>();
  moves::<crate::DefaultSize, Budget<40>>();
  moves::<typenum::U0, Budget<136>>();
  moves::<Budget<136>, Budget<{ 2 * size_of::<usize>() }>>();

  let source = heap::<crate::DefaultSize>(b"bytes");
  let source = source
    .try_into_budget::<Budget<{ size_of::<usize>() }>>()
    .err()
    .unwrap();
  assert!(!source.is_inline());
  assert_eq!(source.as_slice(), b"bytes");
  let inline =
    VecMut::<u8, Budget<{ 3 * size_of::<usize>() }>>::try_inline_from_slice(b"inline").unwrap();
  let inline = inline
    .try_into_budget::<crate::DefaultSize>()
    .err()
    .unwrap();
  assert_eq!(inline.as_slice(), b"inline");
}

// A moved window drops each of its elements once, at its last budget.
#[test]
fn a_moved_window_drops_its_elements_once() {
  use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};

  struct Counted<'a>(&'a AtomicUsize);

  impl Drop for Counted<'_> {
    fn drop(&mut self) {
      self.0.fetch_add(1, Relaxed);
    }
  }

  let drops = AtomicUsize::new(0);
  let values: StdVec<_> = (0..5).map(|_| Counted(&drops)).collect();
  let source = VecMut::<_, typenum::U0>::try_from_vec(values).ok().unwrap();
  let moved = source.try_into_budget::<Budget<40>>().ok().unwrap();
  assert_eq!(moved.len(), 5);
  let back = moved.try_into_budget::<typenum::U0>().ok().unwrap();
  assert_eq!(drops.load(Relaxed), 0);
  drop(back);
  assert_eq!(drops.load(Relaxed), 5);
}
