use super::*;
use core::cell::Cell;
use std::vec;

#[test]
fn shared_rc_and_local_elements_outlive_the_original_window() {
  struct Item<'a>(&'a Cell<usize>, &'a Cell<usize>);
  impl Drop for Item<'_> {
    fn drop(&mut self) {
      self.1.set(self.1.get() + 1);
    }
  }
  let value = Cell::new(3);
  let dropped = Cell::new(0);
  let owner: Rc<[_]> = (0..5).map(|_| Item(&value, &dropped)).collect();
  let base = owner.as_ptr();
  let weak = Rc::downgrade(&owner);
  let whole = LocalVec::from_rc(owner.clone());
  let mut middle = whole.slice(1..4);
  let mut peer = middle.clone();
  assert_eq!(Rc::strong_count(&owner), 4);
  middle.advance(1);
  middle.truncate(1);
  peer.truncate(2);
  assert_eq!(middle.as_slice().as_ptr(), base.wrapping_add(2));
  assert_eq!(peer.as_slice().as_ptr(), base.wrapping_add(1));
  assert_eq!(Rc::strong_count(&owner), 4);
  middle.as_slice()[0].0.set(9);
  assert_eq!(owner[2].0.get(), 9);
  drop((owner, whole, middle));
  assert_eq!(dropped.get(), 0);
  assert_eq!(weak.strong_count(), 1);
  let empty = peer.slice(peer.len()..);
  assert!(empty.is_empty());
  assert_eq!(empty.as_slice().as_ptr(), base.wrapping_add(3));
  drop(peer);
  let original = empty.try_into_original_rc().ok().unwrap();
  assert_eq!((original.as_ptr(), original.len()), (base, 5));
  drop(original);
  assert_eq!(dropped.get(), 5);
  assert!(weak.upgrade().is_none());
}

#[test]
fn byte_budgets_preserve_sizes_niches_and_rejected_inputs() {
  const WORD: usize = size_of::<usize>();
  assert_eq!(size_of::<Option<LocalVecN<u8, 32>>>(), 32);
  let values: Rc<[u8]> = Rc::from([1, 2, 3]);
  let default: LocalVec<u8> = LocalVecN::<_, { 4 * WORD }>::try_from(values.clone()).unwrap();
  let _: LocalVecN<u8, { 4 * WORD }> = default;
  let rejected = LocalVecN::<u8, { 2 * WORD }>::try_from(values.clone())
    .err()
    .unwrap();
  assert!(Rc::ptr_eq(&values, &rejected));
  let wide = LocalVecN::<u8, 8192>::try_from(rejected).unwrap();
  let sub = wide.slice(1..);
  assert_eq!(sub.as_slice(), &[2, 3]);
  assert!(Rc::ptr_eq(
    &values,
    &sub.try_into_original_rc().ok().unwrap()
  ));
}

// An empty range keeps the owner, unlike `Vec::slice` (D1 Q7 against Q5): every `LocalVec` holds
// its owner, so `try_into_original_rc` finds the `Rc` at every length, through a direct owner and
// through a metadata owner alike.
#[test]
fn empty_ranges_keep_the_owner_so_the_original_rc_is_found_at_every_length() {
  let values: Rc<[u8]> = Rc::from(&[1, 2, 3, 4, 5][..]);
  let whole = LocalVec::from_rc(values.clone());
  for range in [0..0, 2..2, 5..5] {
    let empty = whole.slice(range);
    assert!(empty.is_empty());
    let found = empty
      .try_into_original_rc()
      .expect("an empty range keeps the Rc");
    assert!(Rc::ptr_eq(&values, &found));
  }
  let empty = whole.try_slice(3..3).unwrap();
  assert!(Rc::ptr_eq(
    &values,
    &empty.try_into_original_rc().ok().unwrap()
  ));
  drop(whole);
  assert_eq!(Rc::strong_count(&values), 1);

  let len = COUNT_MASK + 6;
  let zsts: Rc<[()]> = Rc::from(vec![(); len]);
  let far = LocalVec::from_rc(zsts.clone()).slice(COUNT_MASK + 1..);
  assert!(matches!(far.backing(), Backing::Indirect(_)));
  let empty = far.slice(2..2);
  assert!(matches!(empty.backing(), Backing::Indirect(_)));
  drop(far);
  assert!(Rc::ptr_eq(
    &zsts,
    &empty.try_into_original_rc().ok().unwrap()
  ));
  assert_eq!(Rc::strong_count(&zsts), 1);
}

#[test]
fn large_zst_ranges_recover_the_full_owner_and_survive_shared_metadata() {
  let len = COUNT_MASK + 6;
  let values: Rc<[()]> = Rc::from(vec![(); len]);
  let original = LocalVec::from_rc(values.clone());
  let far = original.slice(COUNT_MASK + 1..);
  let mut near = original.clone();
  near.truncate(1);
  assert!(matches!(near.backing(), Backing::Indirect(_)));
  assert!(matches!(far.backing(), Backing::Indirect(_)));
  let mut nested = far.slice(1..4);
  nested.advance(1);
  assert_eq!(nested.len(), 2);
  assert_eq!(nested.as_slice().as_ptr(), values.as_ptr());
  assert!(Rc::ptr_eq(
    &values,
    &nested.try_into_original_rc().ok().unwrap()
  ));
  drop((original, near));
  assert!(Rc::ptr_eq(
    &values,
    &far.try_into_original_rc().ok().unwrap()
  ));
  assert_eq!(Rc::strong_count(&values), 1);

  let oversized: Rc<[()]> = Rc::from(vec![(); isize::MAX as usize + 1]);
  let rejected = LocalVec::<()>::try_from_rc(oversized.clone())
    .err()
    .unwrap();
  assert!(Rc::ptr_eq(&oversized, &rejected));
}

#[test]
fn over_aligned_rc_ranges_keep_the_element_pointer_including_empty_ranges() {
  #[repr(align(64))]
  struct Aligned(u8);
  let original: Rc<[Aligned]> = Rc::from([Aligned(1), Aligned(2), Aligned(3)]);
  let base = original.as_ptr();
  let whole = LocalVec::from_rc(original);
  let mut tail = whole.slice(1..);
  assert_eq!(tail.as_slice().as_ptr(), base.wrapping_add(1));
  assert_eq!(tail.as_slice()[0].0, 2);
  tail.advance(tail.len());
  assert_eq!(tail.as_slice().as_ptr(), base.wrapping_add(3));
  drop(whole);
  let original = tail.try_into_original_rc().ok().unwrap();
  assert_eq!(original.as_ptr(), base);
}

#[cfg(target_pointer_width = "32")]
#[test]
fn a_real_overflowing_rc_range_keeps_its_original_byte_allocation() {
  let values: Rc<[u8]> = Rc::from(vec![7; COUNT_MASK + 5]);
  let whole = LocalVec::from_rc(values.clone());
  let far = whole.slice(COUNT_MASK + 1..);
  assert!(matches!(far.backing(), Backing::Indirect(_)));
  assert_eq!(
    far.as_slice().as_ptr(),
    values.as_ptr().wrapping_add(COUNT_MASK + 1)
  );
  assert_eq!(far.as_slice(), &[7; 4]);
  drop(whole);
  assert!(Rc::ptr_eq(
    &values,
    &far.try_into_original_rc().ok().unwrap()
  ));
}

struct LocalArrayOwner {
  data: [u8; 12],
  projected: Cell<bool>,
  projected_addr: Rc<Cell<Option<usize>>>,
  dropped_addr: Rc<Cell<Option<usize>>>,
  drops: Rc<Cell<usize>>,
}

impl LocalArrayOwner {
  fn new(
    projected_addr: &Rc<Cell<Option<usize>>>,
    dropped_addr: &Rc<Cell<Option<usize>>>,
    drops: &Rc<Cell<usize>>,
  ) -> Self {
    Self {
      data: *b"local owners",
      projected: Cell::new(false),
      projected_addr: Rc::clone(projected_addr),
      dropped_addr: Rc::clone(dropped_addr),
      drops: Rc::clone(drops),
    }
  }
}

impl AsRef<[u8]> for LocalArrayOwner {
  fn as_ref(&self) -> &[u8] {
    assert!(!self.projected.replace(true), "projected owner twice");
    self.projected_addr.set(Some(ptr::from_ref(self).addr()));
    &self.data
  }
}

impl Drop for LocalArrayOwner {
  fn drop(&mut self) {
    self.dropped_addr.set(Some(ptr::from_ref(self).addr()));
    self.drops.set(self.drops.get() + 1);
  }
}

#[test]
fn local_owner_lives_at_final_address_until_the_last_clone_or_subrange_drops() {
  fn check<const BYTES: usize>()
  where
    [u8; BYTES]: AssocInlineSize,
  {
    let projected_addr = Rc::new(Cell::new(None));
    let dropped_addr = Rc::new(Cell::new(None));
    let drops = Rc::new(Cell::new(0));
    let whole = LocalVecN::<u8, BYTES>::try_from_owner(LocalArrayOwner::new(
      &projected_addr,
      &dropped_addr,
      &drops,
    ))
    .ok()
    .unwrap();
    assert!(matches!(whole.backing(), Backing::Managed(_)));
    assert_eq!(whole.owner_word().addr() & 3, MANAGED_TAG);
    assert!(projected_addr.get().is_some());
    let base = whole.as_slice().as_ptr();

    let mut peer = whole.clone();
    peer.advance(6);
    drop(whole);
    let sub = peer.slice(1..5);
    let empty = sub.slice(sub.len()..);
    let mut moved = sub.clone();
    moved.truncate(2);
    drop(peer);

    assert_eq!(sub.as_slice(), b"wner");
    assert_eq!(moved.as_slice(), b"wn");
    assert_eq!(empty.as_slice().as_ptr(), base.wrapping_add(11));
    assert_eq!(drops.get(), 0);

    // try_into_original_rc refuses a custom-owner handle without dropping it.
    let sub = sub.try_into_original_rc().err().unwrap();
    assert_eq!(drops.get(), 0);
    drop((sub, moved));
    assert_eq!(drops.get(), 0);
    drop(empty);
    assert_eq!(drops.get(), 1);
    assert_eq!(projected_addr.get(), dropped_addr.get());
  }

  check::<{ 3 * size_of::<usize>() }>();
  check::<0>();
  check::<32>();
  check::<40>();
  check::<8192>();
}

#[test]
fn local_owner_rejects_small_handles_oversized_zsts_and_accepts_empty_and_covariant() {
  let projected_addr = Rc::new(Cell::new(None));
  let dropped_addr = Rc::new(Cell::new(None));
  let drops = Rc::new(Cell::new(0));
  let rejected = LocalVecN::<u8, 8>::try_from_owner(LocalArrayOwner::new(
    &projected_addr,
    &dropped_addr,
    &drops,
  ))
  .err()
  .unwrap();
  assert!(!rejected.projected.get());
  assert!(projected_addr.get().is_none());
  drop(rejected);
  assert_eq!(drops.get(), 1);

  #[cfg(target_pointer_width = "64")]
  {
    let projected_addr = Rc::new(Cell::new(None));
    let dropped_addr = Rc::new(Cell::new(None));
    let drops = Rc::new(Cell::new(0));
    let rejected = LocalVecN::<u8, 16>::try_from_owner(LocalArrayOwner::new(
      &projected_addr,
      &dropped_addr,
      &drops,
    ))
    .err()
    .unwrap();
    assert!(!rejected.projected.get());
    drop(rejected);
    assert_eq!(drops.get(), 1);
  }

  // Empty slice owner stays live until dropped.
  struct EmptyOwner(Rc<Cell<usize>>);
  impl AsRef<[u8]> for EmptyOwner {
    fn as_ref(&self) -> &[u8] {
      &[]
    }
  }
  impl Drop for EmptyOwner {
    fn drop(&mut self) {
      self.0.set(self.0.get() + 1);
    }
  }
  let empty_drops = Rc::new(Cell::new(0));
  let empty = LocalVec::from_owner(EmptyOwner(Rc::clone(&empty_drops)));
  assert!(empty.is_empty());
  let empty_clone = empty.clone();
  drop(empty);
  assert_eq!(empty_drops.get(), 0);
  drop(empty_clone);
  assert_eq!(empty_drops.get(), 1);

  // Oversized ZST owner is returned without leaking; max ZST owner works.
  let huge_zst = LocalVec::<()>::try_from_owner(vec![(); isize::MAX as usize + 1]);
  assert!(huge_zst.is_err());
  let max_zst = LocalVec::<()>::from_owner(vec![(); isize::MAX as usize]);
  let tail = max_zst.slice(max_zst.len() - 2..);
  drop(max_zst);
  assert_eq!(tail.len(), 2);

  // try_into_original_rc recovers both direct and indirect Rc backings.
  let rc_values: Rc<[u8]> = Rc::from(vec![5u8; COUNT_MASK + 6]);
  let direct = LocalVec::from_rc(rc_values.clone());
  assert!(Rc::ptr_eq(
    &direct.try_into_original_rc().ok().unwrap(),
    &rc_values
  ));
  let indirect = LocalVec::from_rc(rc_values.clone()).slice(COUNT_MASK + 1..);
  assert!(matches!(indirect.backing(), Backing::Indirect(_)));
  assert!(Rc::ptr_eq(
    &indirect.try_into_original_rc().ok().unwrap(),
    &rc_values
  ));

  // Runtime covariance check on custom-owner LocalVec.
  type AnyArg = for<'a> fn(&'a str) -> &'a str;
  type StaticArg = fn(&'static str) -> &'static str;
  fn identity(s: &str) -> &str {
    s
  }
  let covariant: LocalVec<AnyArg> = LocalVec::from_owner(vec![identity as AnyArg]);
  let narrowed: LocalVec<StaticArg> = covariant;
  assert_eq!(narrowed.as_slice()[0]("local"), "local");
}

#[cfg(feature = "std")]
#[test]
fn local_owner_unwinds_cleanly_on_panicking_projection_and_drop() {
  use std::panic::{AssertUnwindSafe, catch_unwind};

  struct PanickingProjection(LocalArrayOwner);
  impl AsRef<[u8]> for PanickingProjection {
    fn as_ref(&self) -> &[u8] {
      let _ = self.0.as_ref();
      panic!("intentional local projection panic");
    }
  }

  let projected_addr = Rc::new(Cell::new(None));
  let dropped_addr = Rc::new(Cell::new(None));
  let drops = Rc::new(Cell::new(0));
  let owner = PanickingProjection(LocalArrayOwner::new(&projected_addr, &dropped_addr, &drops));
  assert!(catch_unwind(AssertUnwindSafe(|| LocalVec::from_owner(owner))).is_err());
  assert_eq!(drops.get(), 1);
  assert_eq!(projected_addr.get(), dropped_addr.get());

  struct PanicsOnDrop {
    data: [u8; 4],
    projected_addr: Rc<Cell<Option<usize>>>,
    dropped_addr: Rc<Cell<Option<usize>>>,
    drops: Rc<Cell<usize>>,
  }
  impl AsRef<[u8]> for PanicsOnDrop {
    fn as_ref(&self) -> &[u8] {
      self.projected_addr.set(Some(ptr::from_ref(self).addr()));
      &self.data
    }
  }
  impl Drop for PanicsOnDrop {
    fn drop(&mut self) {
      self.dropped_addr.set(Some(ptr::from_ref(self).addr()));
      self.drops.set(self.drops.get() + 1);
      panic!("intentional local owner drop panic");
    }
  }

  let projected_addr = Rc::new(Cell::new(None));
  let dropped_addr = Rc::new(Cell::new(None));
  let drops = Rc::new(Cell::new(0));
  let handle = LocalVec::from_owner(PanicsOnDrop {
    data: *b"boom",
    projected_addr: Rc::clone(&projected_addr),
    dropped_addr: Rc::clone(&dropped_addr),
    drops: Rc::clone(&drops),
  });
  let sub = handle.slice(1..);
  drop(handle);
  assert_eq!(drops.get(), 0);
  assert!(catch_unwind(AssertUnwindSafe(move || drop(sub))).is_err());
  assert_eq!(drops.get(), 1);
  assert_eq!(projected_addr.get(), dropped_addr.get());
}

// An array owner keeps its elements in the owner's block, beside the counts and the table pointer.
// A write through one handle is read through the other, and either handle may drop first.
#[test]
fn local_owner_cells_in_the_owner_block_are_shared_across_clones() {
  for clone_drops_first in [false, true] {
    let first = LocalVec::<Cell<u8>>::from_owner([Cell::new(1), Cell::new(2)]);
    let second = first.clone();
    first.as_slice()[1].set(7);
    assert_eq!(second.as_slice()[1].get(), 7);
    second.as_slice()[0].set(9);
    assert_eq!(first.as_slice()[0].get(), 9);
    if clone_drops_first {
      drop(second);
      first.as_slice()[1].set(3);
      assert_eq!(first.as_slice()[1].get(), 3);
      drop(first);
    } else {
      drop(first);
      second.as_slice()[0].set(4);
      assert_eq!(second.as_slice()[0].get(), 4);
      drop(second);
    }
  }
}
