//! Public API tests for `ThinVec`.

use core::borrow::Borrow;
use core::mem::{align_of, size_of};
use packvec::{ThinVec, Vec, VecMut};

#[repr(align(64))]
#[derive(Debug, Clone, PartialEq, Eq)]
struct Aligned64(u8);

#[test]
fn layout_niche_and_empty_handles_work_in_every_tier() {
  assert_eq!(size_of::<ThinVec<u8>>(), size_of::<usize>());
  assert_eq!(size_of::<Option<ThinVec<u8>>>(), size_of::<usize>());
  assert_eq!(size_of::<ThinVec<()>>(), size_of::<usize>());
  assert_eq!(size_of::<Option<ThinVec<()>>>(), size_of::<usize>());
  assert_eq!(size_of::<ThinVec<Aligned64>>(), size_of::<usize>());
  assert_eq!(size_of::<Option<ThinVec<Aligned64>>>(), size_of::<usize>());
  assert_eq!(align_of::<ThinVec<u8>>(), align_of::<usize>());

  const EMPTY: ThinVec<u16> = ThinVec::empty();
  const NEW: ThinVec<u16> = ThinVec::new();
  assert!(EMPTY.is_empty());
  assert_eq!(EMPTY.len(), 0);
  assert_eq!(EMPTY.strong_count(), 0);
  assert!(ThinVec::ptr_eq(&EMPTY, &NEW));
  assert_eq!(&*EMPTY, &[] as &[u16]);
  assert_eq!(AsRef::<[u16]>::as_ref(&EMPTY), &[] as &[u16]);
  assert_eq!(Borrow::<[u16]>::borrow(&EMPTY), &[] as &[u16]);
  assert_eq!(&EMPTY[..0], &[] as &[u16]);
  assert_eq!(format!("{EMPTY:?}"), "[]");

  let mut taken = EMPTY.clone();
  let prev = taken.take();
  assert!(taken.is_empty());
  assert!(prev.is_empty());
  assert_eq!(prev, Vec::<u16>::new());
  assert_eq!(prev, VecMut::<u16>::new());
}

#[cfg(all(
  any(feature = "std", feature = "alloc"),
  any(target_has_atomic = "ptr", feature = "extra-platforms")
))]
mod atomic {
  use super::*;
  use core::cmp::Ordering::{Equal, Greater, Less};
  use core::sync::atomic::{AtomicUsize, Ordering::SeqCst};
  use packvec::TryReserveError;
  use std::collections::{BTreeSet, HashSet};
  use std::sync::Arc;
  use std::vec::Vec as StdVec;

  #[derive(Debug)]
  struct DropCounter(Arc<AtomicUsize>);

  impl Drop for DropCounter {
    fn drop(&mut self) {
      self.0.fetch_add(1, SeqCst);
    }
  }

  #[test]
  fn collections_traits_and_comparisons_follow_slice_semantics() {
    let thin: ThinVec<u32> = [10, 20, 30].into_iter().collect();
    let from_slice = ThinVec::from(&[10u32, 20, 30][..]);
    let from_vec = ThinVec::from(std::vec![10u32, 20, 30]);
    let from_box = ThinVec::from(std::vec![10u32, 20, 30].into_boxed_slice());

    assert_eq!(thin, from_slice);
    assert_eq!(from_slice, from_vec);
    assert_eq!(from_vec, from_box);
    assert!(!ThinVec::ptr_eq(&thin, &from_slice));
    assert!(ThinVec::ptr_eq(&thin, &thin.clone()));

    let higher = ThinVec::from([10u32, 20, 31]);
    assert_eq!(thin.cmp(&higher), Less);
    assert_eq!(higher.partial_cmp(&[10u32, 20, 30][..]), Some(Greater));
    assert_eq!([10u32, 20, 30].partial_cmp(&thin), Some(Equal));

    let set: HashSet<ThinVec<u32>> = [thin.clone(), higher.clone()].into_iter().collect();
    assert!(set.contains(&[10u32, 20, 30][..]));
    assert!(set.contains(&[10u32, 20, 31][..]));

    let ordered: BTreeSet<ThinVec<u32>> = [higher, thin].into_iter().collect();
    assert_eq!(
      ordered.first().map(ThinVec::as_slice),
      Some(&[10, 20, 30][..])
    );
  }

  #[test]
  fn drop_counts_refcounts_zst_and_aligned_types_behave_properly() {
    let drops = Arc::new(AtomicUsize::new(0));
    let mut first = ThinVec::from_exact_iter((0..3).map(|_| DropCounter(Arc::clone(&drops))));
    let second = first.clone();
    assert_eq!(first.strong_count(), 2);

    let moved = first.take();
    assert!(first.is_empty());
    assert_eq!(first.strong_count(), 0);
    assert_eq!(moved.strong_count(), 2);
    assert_eq!(drops.load(SeqCst), 0);

    drop(second);
    assert_eq!(moved.strong_count(), 1);
    assert_eq!(drops.load(SeqCst), 0);
    drop(moved);
    assert_eq!(drops.load(SeqCst), 3);

    let aligned = ThinVec::from([Aligned64(7), Aligned64(9)]);
    assert_eq!(aligned.as_slice().as_ptr().addr() % 64, 0);
    assert_eq!(aligned, [Aligned64(7), Aligned64(9)]);

    let zst = ThinVec::from([(); 5]);
    assert_eq!(zst.len(), 5);
    assert_eq!(
      ThinVec::<()>::try_from_exact_iter(core::iter::repeat_n((), isize::MAX as usize + 1)),
      Err(TryReserveError::CapacityOverflow)
    );
  }

  #[test]
  fn try_from_constructors_cover_empty_and_non_empty_inputs() {
    let empty_vec: StdVec<u8> = StdVec::new();
    let empty = ThinVec::try_from_vec(empty_vec).unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.strong_count(), 0);

    let from_slice = ThinVec::try_from_slice(b"packvec").unwrap();
    assert_eq!(from_slice, *b"packvec");

    let from_iter = ThinVec::try_from_iter((0..10u8).filter(|v| v % 2 == 0)).unwrap();
    assert_eq!(from_iter, [0, 2, 4, 6, 8]);

    let from_boxed =
      ThinVec::try_from_boxed_slice(std::vec![1u8, 2, 3].into_boxed_slice()).unwrap();
    assert_eq!(from_boxed, [1, 2, 3]);
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
mod local {
  use super::*;
  use core::cell::Cell;
  use core::cmp::Ordering::{Equal, Greater, Less};
  use packvec::{LocalThinVec, LocalVec, TryReserveError};
  use std::collections::{BTreeSet, HashSet};
  use std::rc::Rc;
  use std::vec::Vec as StdVec;

  #[derive(Debug)]
  struct LocalDrop<'a>(&'a Cell<usize>);

  impl Drop for LocalDrop<'_> {
    fn drop(&mut self) {
      self.0.set(self.0.get() + 1);
    }
  }

  #[test]
  fn local_thin_vec_layout_collections_and_comparisons() {
    assert_eq!(size_of::<LocalThinVec<u8>>(), size_of::<usize>());
    assert_eq!(size_of::<Option<LocalThinVec<u8>>>(), size_of::<usize>());
    assert_eq!(size_of::<LocalThinVec<Aligned64>>(), size_of::<usize>());
    assert_eq!(
      size_of::<Option<LocalThinVec<Aligned64>>>(),
      size_of::<usize>()
    );
    assert_eq!(align_of::<LocalThinVec<u8>>(), align_of::<usize>());

    const EMPTY: LocalThinVec<u16> = LocalThinVec::empty();
    const NEW: LocalThinVec<u16> = LocalThinVec::new();
    assert!(EMPTY.is_empty());
    assert_eq!(EMPTY.strong_count(), 0);
    assert!(LocalThinVec::ptr_eq(&EMPTY, &NEW));
    assert_eq!(&*EMPTY, &[] as &[u16]);
    assert_eq!(AsRef::<[u16]>::as_ref(&EMPTY), &[] as &[u16]);
    assert_eq!(Borrow::<[u16]>::borrow(&EMPTY), &[] as &[u16]);
    assert_eq!(format!("{EMPTY:?}"), "[]");

    let thin: LocalThinVec<u32> = [10, 20, 30].into_iter().collect();
    let from_slice = LocalThinVec::from(&[10u32, 20, 30][..]);
    let from_vec = LocalThinVec::try_from_vec(std::vec![10u32, 20, 30]).unwrap();
    let from_box =
      LocalThinVec::try_from_boxed_slice(std::vec![10u32, 20, 30].into_boxed_slice()).unwrap();
    assert_eq!(thin, from_slice);
    assert_eq!(from_slice, from_vec);
    assert_eq!(from_vec, from_box);

    let higher = LocalThinVec::from([10u32, 20, 31]);
    assert_eq!(thin.cmp(&higher), Less);
    assert_eq!(higher.partial_cmp(&[10u32, 20, 30][..]), Some(Greater));
    assert_eq!([10u32, 20, 30].partial_cmp(&thin), Some(Equal));

    let local_vec = LocalVec::from_rc(Rc::from([10u32, 20, 30]));
    assert!(thin == local_vec);
    assert!(local_vec == thin);
    assert_eq!(thin.partial_cmp(&local_vec), Some(Equal));
    assert_eq!(local_vec.partial_cmp(&thin), Some(Equal));

    let set: HashSet<LocalThinVec<u32>> = [thin.clone(), higher.clone()].into_iter().collect();
    assert!(set.contains(&[10u32, 20, 30][..]));
    let ordered: BTreeSet<LocalThinVec<u32>> = [higher, thin].into_iter().collect();
    assert_eq!(
      ordered.first().map(LocalThinVec::as_slice),
      Some(&[10, 20, 30][..])
    );

    let empty_vec: StdVec<u8> = StdVec::new();
    let empty = LocalThinVec::try_from_vec(empty_vec).unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.strong_count(), 0);
  }

  #[test]
  fn local_thin_vec_handles_borrowed_drops_zst_and_aligned_types() {
    let drops = Cell::new(0);
    let mut first = LocalThinVec::from_exact_iter((0..3).map(|_| LocalDrop(&drops)));
    let second = first.clone();
    assert_eq!(first.strong_count(), 2);
    let moved = first.take();
    assert!(first.is_empty());
    assert_eq!(moved.strong_count(), 2);
    assert_eq!(drops.get(), 0);
    drop(second);
    assert_eq!(moved.strong_count(), 1);
    drop(moved);
    assert_eq!(drops.get(), 3);

    let aligned = LocalThinVec::from([Aligned64(3), Aligned64(8)]);
    assert_eq!(aligned.as_slice().as_ptr().addr() % 64, 0);
    assert_eq!(aligned, [Aligned64(3), Aligned64(8)]);

    assert_eq!(
      LocalThinVec::<()>::try_from_exact_iter(core::iter::repeat_n((), isize::MAX as usize + 1)),
      Err(TryReserveError::CapacityOverflow)
    );
  }
}
