use super::*;
use core::cmp::Ordering::Equal;
#[cfg(any(feature = "std", feature = "alloc"))]
use core::cmp::Ordering::{Greater, Less};
#[cfg(packvec_atomic)]
use core::sync::atomic::Ordering as AtomicOrdering;

#[repr(align(64))]
#[derive(Debug, Clone, PartialEq, Eq)]
struct OverAligned(u8);

#[repr(align(256))]
#[derive(Debug, Clone, PartialEq, Eq)]
struct VeryAligned(u16);

#[repr(align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AlignedZst;

#[cfg(packvec_atomic)]
#[derive(Debug)]
struct DropCounter<'a>(&'a AtomicUsize);

#[cfg(packvec_atomic)]
impl Drop for DropCounter<'_> {
  fn drop(&mut self) {
    self.0.fetch_add(1, AtomicOrdering::SeqCst);
  }
}

#[test]
fn layout_is_one_word_and_preserves_option_niche() {
  fn check<T>() {
    assert_eq!(size_of::<ThinVec<T>>(), size_of::<usize>());
    assert_eq!(align_of::<ThinVec<T>>(), align_of::<usize>());
    assert_eq!(size_of::<Option<ThinVec<T>>>(), size_of::<usize>());
    assert_eq!(align_of::<Option<ThinVec<T>>>(), align_of::<usize>());
    #[cfg(any(feature = "std", feature = "alloc"))]
    {
      assert_eq!(size_of::<LocalThinVec<T>>(), size_of::<usize>());
      assert_eq!(align_of::<LocalThinVec<T>>(), align_of::<usize>());
      assert_eq!(size_of::<Option<LocalThinVec<T>>>(), size_of::<usize>());
      assert_eq!(align_of::<Option<LocalThinVec<T>>>(), align_of::<usize>());
    }
  }

  check::<u8>();
  check::<()>();
  check::<OverAligned>();
  check::<VeryAligned>();
  check::<AlignedZst>();
  #[cfg(packvec_atomic)]
  check::<DropCounter<'_>>();
  #[cfg(any(feature = "std", feature = "alloc"))]
  check::<std::string::String>();

  // Verify the null niche for `None` and the sentinel address `1` for `Some(empty)`.
  // SAFETY: `Option<ThinVec<u8>>` and `Option<LocalThinVec<u8>>` are `#[repr(transparent)]`
  // wrappers over `NonNull<()>`.
  unsafe {
    let none: Option<ThinVec<u8>> = None;
    let some_empty: Option<ThinVec<u8>> = Some(ThinVec::empty());
    assert_eq!(core::mem::transmute::<Option<ThinVec<u8>>, usize>(none), 0);
    assert_eq!(
      core::mem::transmute::<Option<ThinVec<u8>>, usize>(some_empty),
      1
    );

    #[cfg(any(feature = "std", feature = "alloc"))]
    {
      let local_none: Option<LocalThinVec<u8>> = None;
      let local_some_empty: Option<LocalThinVec<u8>> = Some(LocalThinVec::empty());
      assert_eq!(
        core::mem::transmute::<Option<LocalThinVec<u8>>, usize>(local_none),
        0
      );
      assert_eq!(
        core::mem::transmute::<Option<LocalThinVec<u8>>, usize>(local_some_empty),
        1
      );
    }
  }
}

#[test]
fn empty_handles_work_across_all_tiers_and_match_slice_traits() {
  const EMPTY: ThinVec<u32> = ThinVec::empty();
  const NEW: ThinVec<u32> = ThinVec::new();

  assert!(EMPTY.is_empty());
  assert_eq!(EMPTY.len(), 0);
  assert_eq!(EMPTY.strong_count(), 0);
  assert_eq!(EMPTY.as_slice(), &[] as &[u32]);
  assert!(EMPTY.iter().next().is_none());
  assert!(ThinVec::ptr_eq(&EMPTY, &NEW));
  assert_eq!(&*EMPTY, &[] as &[u32]);
  assert_eq!(AsRef::<[u32]>::as_ref(&EMPTY), &[] as &[u32]);
  assert_eq!(Borrow::<[u32]>::borrow(&EMPTY), &[] as &[u32]);
  assert_eq!(&EMPTY[..0], &[] as &[u32]);
  assert_eq!((&EMPTY).into_iter().count(), 0);

  let mut default_empty: ThinVec<u32> = Default::default();
  assert!(default_empty.is_empty());
  assert_eq!(default_empty.strong_count(), 0);
  assert!(ThinVec::ptr_eq(&default_empty, &EMPTY));
  assert_eq!(default_empty, EMPTY);
  assert_eq!(default_empty.cmp(&EMPTY), Equal);
  assert_eq!(default_empty.partial_cmp(&EMPTY), Some(Equal));

  let cloned = default_empty.clone();
  assert!(cloned.is_empty());
  assert_eq!(cloned.strong_count(), 0);
  assert!(ThinVec::ptr_eq(&cloned, &EMPTY));

  let taken = default_empty.take();
  assert!(default_empty.is_empty());
  assert!(taken.is_empty());
  assert!(ThinVec::ptr_eq(&taken, &EMPTY));

  #[derive(Default)]
  struct CountingHasher(u64);
  impl Hasher for CountingHasher {
    fn finish(&self) -> u64 {
      self.0
    }
    fn write(&mut self, bytes: &[u8]) {
      for &byte in bytes {
        self.0 = self.0.wrapping_mul(131).wrapping_add(byte as u64);
      }
    }
  }
  let mut h1 = CountingHasher::default();
  let mut h2 = CountingHasher::default();
  EMPTY.hash(&mut h1);
  (&[] as &[u32]).hash(&mut h2);
  assert_eq!(h1.finish(), h2.finish());

  assert_eq!(core::mem::needs_drop::<ThinVec<u8>>(), cfg!(packvec_atomic));

  // Cross-type comparisons on empty handles work even in core-only builds.
  assert_eq!(EMPTY, [] as [u32; 0]);
  assert_eq!([] as [u32; 0], EMPTY);
  assert_eq!(EMPTY, &[][..]);
  assert_eq!(&[][..], EMPTY);
  assert_eq!(EMPTY, crate::Vec::<u32>::new());
  assert_eq!(crate::Vec::<u32>::new(), EMPTY);
  assert_eq!(EMPTY, crate::VecMut::<u32>::new());
  assert_eq!(crate::VecMut::<u32>::new(), EMPTY);
}

#[cfg(all(feature = "std", packvec_atomic))]
#[test]
fn empty_constructors_and_operations_do_not_allocate() {
  let allocations = allocation_counter::measure(|| {
    let empty = ThinVec::<u32>::empty();
    let new = ThinVec::<u32>::new();
    let default = ThinVec::<u32>::default();
    let from_vec = ThinVec::<u32>::from(StdVec::new());
    let from_box = ThinVec::<u32>::from(Box::<[u32]>::from([]));
    let from_array = ThinVec::<u32>::from([]);
    let from_slice = ThinVec::<u32>::from_slice(&[]);
    let try_from_slice = ThinVec::<u32>::try_from_slice(&[]).unwrap();
    let from_exact = ThinVec::<u32>::from_exact_iter(core::iter::empty());
    let try_from_exact = ThinVec::<u32>::try_from_exact_iter(core::iter::empty()).unwrap();
    let try_from_iter = ThinVec::<u32>::try_from_iter(core::iter::empty()).unwrap();
    let try_from_filtered = ThinVec::<u32>::try_from_iter((0..5).filter(|_| false)).unwrap();
    let from_iter: ThinVec<u32> = core::iter::empty().collect();
    let mut clone = from_iter.clone();
    let taken = clone.take();
    let into_vec = crate::Vec::<u32>::from(taken);
    assert!(into_vec.is_empty());

    for handle in [
      &empty,
      &new,
      &default,
      &from_vec,
      &from_box,
      &from_array,
      &from_slice,
      &try_from_slice,
      &from_exact,
      &try_from_exact,
      &try_from_iter,
      &try_from_filtered,
      &from_iter,
      &clone,
    ] {
      assert!(handle.is_empty());
      assert_eq!(handle.strong_count(), 0);
      assert!(ThinVec::ptr_eq(handle, &empty));
    }
  });
  assert_eq!(allocations.count_total, 0);

  // An empty Vec with spare capacity releases that buffer and returns the sentinel.
  let spare_vec = StdVec::<u32>::with_capacity(16);
  let from_spare = ThinVec::from(spare_vec);
  assert!(from_spare.is_empty());
  assert_eq!(from_spare.strong_count(), 0);
}

#[cfg(packvec_atomic)]
#[test]
fn drop_counts_and_refcounts_are_exact_across_clones_and_take() {
  let drops = AtomicUsize::new(0);
  let mut slice = ThinVec::from([
    DropCounter(&drops),
    DropCounter(&drops),
    DropCounter(&drops),
  ]);
  assert_eq!(slice.len(), 3);
  assert!(!slice.is_empty());
  assert_eq!(slice.strong_count(), 1);

  let clone_a = slice.clone();
  let clone_b = clone_a.clone();
  assert!(ThinVec::ptr_eq(&slice, &clone_a));
  assert!(ThinVec::ptr_eq(&slice, &clone_b));
  assert_eq!(slice.strong_count(), 3);
  assert_eq!(drops.load(AtomicOrdering::SeqCst), 0);

  let taken = slice.take();
  assert!(slice.is_empty());
  assert_eq!(slice.strong_count(), 0);
  assert_eq!(taken.strong_count(), 3);
  assert!(ThinVec::ptr_eq(&taken, &clone_a));

  drop(taken);
  assert_eq!(clone_a.strong_count(), 2);
  assert_eq!(drops.load(AtomicOrdering::SeqCst), 0);

  drop(clone_a);
  assert_eq!(clone_b.strong_count(), 1);
  assert_eq!(drops.load(AtomicOrdering::SeqCst), 0);

  drop(clone_b);
  assert_eq!(drops.load(AtomicOrdering::SeqCst), 3);

  // Verify From<StdVec> and From<Box<[T]>> transfer ownership cleanly without double drops.
  let drops_vec = AtomicUsize::new(0);
  let mut vec = StdVec::with_capacity(8);
  vec.push(DropCounter(&drops_vec));
  vec.push(DropCounter(&drops_vec));
  let from_vec = ThinVec::from(vec);
  assert_eq!(from_vec.len(), 2);
  assert_eq!(drops_vec.load(AtomicOrdering::SeqCst), 0);
  drop(from_vec);
  assert_eq!(drops_vec.load(AtomicOrdering::SeqCst), 2);

  let drops_box = AtomicUsize::new(0);
  let mut vec = StdVec::with_capacity(4);
  vec.push(DropCounter(&drops_box));
  vec.push(DropCounter(&drops_box));
  vec.push(DropCounter(&drops_box));
  let from_box = ThinVec::from(vec.into_boxed_slice());
  assert_eq!(from_box.len(), 3);
  assert_eq!(drops_box.load(AtomicOrdering::SeqCst), 0);
  drop(from_box);
  assert_eq!(drops_box.load(AtomicOrdering::SeqCst), 3);
}

#[cfg(packvec_atomic)]
#[test]
fn supports_zst_over_aligned_and_aligned_zst_elements() {
  // Plain ZST `()`
  let zst_empty = ThinVec::<()>::from([]);
  assert!(zst_empty.is_empty());
  assert_eq!(zst_empty.strong_count(), 0);

  let zst = ThinVec::from([(), (), (), ()]);
  assert!(!zst.is_empty());
  assert_eq!(zst.len(), 4);
  assert_eq!(zst.strong_count(), 1);
  assert_eq!(zst.clone().len(), 4);
  assert_eq!(zst.as_slice(), &[(), (), (), ()]);

  let zst_from_vec = ThinVec::from(std::vec![(); 7]);
  assert_eq!(zst_from_vec.len(), 7);
  let zst_from_box = ThinVec::from(std::vec![(); 5].into_boxed_slice());
  assert_eq!(zst_from_box.len(), 5);

  // ZST with Drop impl (using a static counter so the type itself is 0 bytes).
  static ZST_DROPS: AtomicUsize = AtomicUsize::new(0);
  #[derive(Clone)]
  struct ZstDrop;
  impl Drop for ZstDrop {
    fn drop(&mut self) {
      ZST_DROPS.fetch_add(1, AtomicOrdering::SeqCst);
    }
  }
  const { assert!(size_of::<ZstDrop>() == 0) };
  let before = ZST_DROPS.load(AtomicOrdering::SeqCst);
  let zst_drop = ThinVec::from_exact_iter((0..5).map(|_| ZstDrop));
  let peer = zst_drop.clone();
  assert_eq!(zst_drop.len(), 5);
  assert_eq!(zst_drop.strong_count(), 2);
  drop(zst_drop);
  assert_eq!(ZST_DROPS.load(AtomicOrdering::SeqCst), before);
  drop(peer);
  assert_eq!(ZST_DROPS.load(AtomicOrdering::SeqCst), before + 5);

  // Over-aligned non-ZST types.
  let aligned = ThinVec::from([OverAligned(1), OverAligned(2), OverAligned(3)]);
  assert_eq!(aligned.len(), 3);
  assert_eq!(aligned[0], OverAligned(1));
  assert_eq!(aligned[1], OverAligned(2));
  assert_eq!(aligned[2], OverAligned(3));
  assert!(aligned.as_slice().as_ptr().is_aligned());
  assert_eq!(
    aligned.as_slice().as_ptr().addr() % align_of::<OverAligned>(),
    0
  );

  let very_aligned = ThinVec::from_slice(&[VeryAligned(11), VeryAligned(22)]);
  assert_eq!(very_aligned.as_slice(), &[VeryAligned(11), VeryAligned(22)]);
  assert_eq!(
    very_aligned.as_slice().as_ptr().addr() % align_of::<VeryAligned>(),
    0
  );

  // Over-aligned ZST.
  let aligned_zst = ThinVec::from([AlignedZst; 6]);
  assert_eq!(aligned_zst.len(), 6);
  assert_eq!(aligned_zst.strong_count(), 1);
  assert_eq!(
    aligned_zst.as_slice().as_ptr().addr() % align_of::<AlignedZst>(),
    0
  );
  assert_eq!(aligned_zst.clone().as_slice(), &[AlignedZst; 6]);
}

#[cfg(packvec_atomic)]
#[test]
fn rejects_oversized_layouts_with_capacity_overflow() {
  assert_eq!(
    block_layout::<(), AtomicUsize, std::alloc::Global>(0),
    Err(TryReserveError::CapacityOverflow)
  );
  assert!(block_layout::<(), AtomicUsize, std::alloc::Global>(isize::MAX as usize).is_ok());
  assert_eq!(
    block_layout::<(), AtomicUsize, std::alloc::Global>(isize::MAX as usize + 1),
    Err(TryReserveError::CapacityOverflow)
  );
  assert_eq!(
    block_layout::<u8, AtomicUsize, std::alloc::Global>(isize::MAX as usize),
    Err(TryReserveError::CapacityOverflow)
  );

  assert_eq!(
    ThinVec::<()>::try_from_exact_iter(core::iter::repeat_n((), isize::MAX as usize + 1)),
    Err(TryReserveError::CapacityOverflow)
  );
  assert_eq!(
    ThinVec::<()>::try_from_iter(core::iter::repeat_n((), isize::MAX as usize + 1)),
    Err(TryReserveError::CapacityOverflow)
  );
  assert_eq!(
    ThinVec::<u8>::try_from_iter(core::iter::repeat_n(7u8, usize::MAX)),
    Err(TryReserveError::CapacityOverflow)
  );

  // The two constructors that take their input hand it back on failure, as `Vec::try_from_vec`
  // and `Vec::try_from_boxed_slice` do.
  let refused = ThinVec::<()>::try_from_vec(std::vec![(); isize::MAX as usize + 1]).unwrap_err();
  assert_eq!(refused.kind(), crate::ConversionErrorKind::Unrepresentable);
  assert_eq!(refused.into_value().len(), isize::MAX as usize + 1);
  let boxed = std::vec![(); isize::MAX as usize + 1].into_boxed_slice();
  let refused = ThinVec::<()>::try_from_boxed_slice(boxed).unwrap_err();
  assert_eq!(refused.kind(), crate::ConversionErrorKind::Unrepresentable);
  assert_eq!(refused.into_value().len(), isize::MAX as usize + 1);
}

#[cfg(all(feature = "std", packvec_atomic))]
#[test]
fn unwind_safety_during_construction_and_drop() {
  use std::panic::{AssertUnwindSafe, catch_unwind};

  struct BombOnClone<'a> {
    drops: &'a AtomicUsize,
    panic_on_clone: bool,
  }

  impl Clone for BombOnClone<'_> {
    fn clone(&self) -> Self {
      if self.panic_on_clone {
        panic!("clone panic");
      }
      Self {
        drops: self.drops,
        panic_on_clone: false,
      }
    }
  }

  impl Drop for BombOnClone<'_> {
    fn drop(&mut self) {
      self.drops.fetch_add(1, AtomicOrdering::SeqCst);
    }
  }

  // 1. Panic inside T::clone during try_from_slice / from_slice.
  let drops = AtomicUsize::new(0);
  let source = [
    BombOnClone {
      drops: &drops,
      panic_on_clone: false,
    },
    BombOnClone {
      drops: &drops,
      panic_on_clone: false,
    },
    BombOnClone {
      drops: &drops,
      panic_on_clone: true,
    },
    BombOnClone {
      drops: &drops,
      panic_on_clone: false,
    },
  ];
  let result = catch_unwind(AssertUnwindSafe(|| ThinVec::try_from_slice(&source)));
  assert!(result.is_err());
  assert_eq!(drops.load(AtomicOrdering::SeqCst), 2);
  let result = catch_unwind(AssertUnwindSafe(|| ThinVec::from_slice(&source)));
  assert!(result.is_err());
  assert_eq!(drops.load(AtomicOrdering::SeqCst), 4);
  drop(source);
  assert_eq!(drops.load(AtomicOrdering::SeqCst), 8);

  // 2. Panic inside Iterator::next during try_from_exact_iter / from_exact_iter / try_from_iter.
  struct PanickingIter<'a> {
    drops: &'a AtomicUsize,
    remaining: usize,
    panic_at: usize,
  }

  impl<'a> Iterator for PanickingIter<'a> {
    type Item = DropCounter<'a>;

    fn next(&mut self) -> Option<Self::Item> {
      if self.remaining == self.panic_at {
        panic!("iter panic");
      }
      self.remaining -= 1;
      Some(DropCounter(self.drops))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
      (self.remaining, Some(self.remaining))
    }
  }

  impl ExactSizeIterator for PanickingIter<'_> {}

  let drops = AtomicUsize::new(0);
  let result = catch_unwind(AssertUnwindSafe(|| {
    ThinVec::try_from_exact_iter(PanickingIter {
      drops: &drops,
      remaining: 5,
      panic_at: 3,
    })
  }));
  assert!(result.is_err());
  assert_eq!(drops.load(AtomicOrdering::SeqCst), 2);

  let result = catch_unwind(AssertUnwindSafe(|| {
    ThinVec::try_from_iter(PanickingIter {
      drops: &drops,
      remaining: 5,
      panic_at: 2,
    })
  }));
  assert!(result.is_err());
  assert_eq!(drops.load(AtomicOrdering::SeqCst), 5);

  // 3. Misbehaving ExactSizeIterator reporting more elements than it yields.
  struct ShortIter<'a> {
    drops: &'a AtomicUsize,
    yielded: usize,
    actual: usize,
    reported: usize,
  }

  impl<'a> Iterator for ShortIter<'a> {
    type Item = DropCounter<'a>;

    fn next(&mut self) -> Option<Self::Item> {
      if self.yielded < self.actual {
        self.yielded += 1;
        Some(DropCounter(self.drops))
      } else {
        None
      }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
      let rem = self.reported - self.yielded;
      (rem, Some(rem))
    }
  }

  impl ExactSizeIterator for ShortIter<'_> {}

  let drops = AtomicUsize::new(0);
  let result = catch_unwind(AssertUnwindSafe(|| {
    ThinVec::try_from_exact_iter(ShortIter {
      drops: &drops,
      yielded: 0,
      actual: 2,
      reported: 5,
    })
  }));
  assert!(result.is_err());
  assert_eq!(drops.load(AtomicOrdering::SeqCst), 2);

  // 4. Misbehaving ExactSizeIterator reporting fewer elements than it actually has: a panic, as
  //    triomphe's `from_header_and_iter` panics.
  struct LongIter<'a> {
    items: StdVec<DropCounter<'a>>,
    reported: usize,
  }

  impl<'a> Iterator for LongIter<'a> {
    type Item = DropCounter<'a>;

    fn next(&mut self) -> Option<Self::Item> {
      self.items.pop()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
      (self.reported, Some(self.reported))
    }
  }

  impl ExactSizeIterator for LongIter<'_> {}

  let drops = AtomicUsize::new(0);
  let items = (0..5).map(|_| DropCounter(&drops)).collect();
  let result = catch_unwind(AssertUnwindSafe(|| {
    ThinVec::try_from_exact_iter(LongIter { items, reported: 2 })
  }));
  assert!(result.is_err());
  // The 2 elements written, the surplus one and the 2 never taken are each dropped once.
  assert_eq!(drops.load(AtomicOrdering::SeqCst), 5);

  // An iterator that reports no elements and yields some panics too, before anything allocates.
  let drops = AtomicUsize::new(0);
  let items = (0..2).map(|_| DropCounter(&drops)).collect();
  let result = catch_unwind(AssertUnwindSafe(|| {
    ThinVec::try_from_exact_iter(LongIter { items, reported: 0 })
  }));
  assert!(result.is_err());
  assert_eq!(drops.load(AtomicOrdering::SeqCst), 2);

  // 5. Panicking T::drop when dropping the final strong reference must still free memory.
  struct BombOnDrop<'a> {
    drops: &'a AtomicUsize,
    panic: bool,
  }

  impl Drop for BombOnDrop<'_> {
    fn drop(&mut self) {
      self.drops.fetch_add(1, AtomicOrdering::SeqCst);
      if self.panic {
        panic!("drop panic");
      }
    }
  }

  let drops = AtomicUsize::new(0);
  let thin = ThinVec::from([
    BombOnDrop {
      drops: &drops,
      panic: false,
    },
    BombOnDrop {
      drops: &drops,
      panic: true,
    },
    BombOnDrop {
      drops: &drops,
      panic: false,
    },
  ]);
  let result = catch_unwind(AssertUnwindSafe(move || drop(thin)));
  assert!(result.is_err());
  assert_eq!(drops.load(AtomicOrdering::SeqCst), 3);

  // 6. Panicking ZST Clone during try_from_slice drops already cloned ZSTs without leaking.
  static ZST_CLONE_COUNT: AtomicUsize = AtomicUsize::new(0);
  static ZST_DROP_COUNT: AtomicUsize = AtomicUsize::new(0);
  struct ZstBombClone;
  impl Clone for ZstBombClone {
    fn clone(&self) -> Self {
      let n = ZST_CLONE_COUNT.fetch_add(1, AtomicOrdering::SeqCst);
      if n == 2 {
        panic!("zst clone panic");
      }
      Self
    }
  }
  impl Drop for ZstBombClone {
    fn drop(&mut self) {
      ZST_DROP_COUNT.fetch_add(1, AtomicOrdering::SeqCst);
    }
  }
  const { assert!(size_of::<ZstBombClone>() == 0) };
  ZST_CLONE_COUNT.store(0, AtomicOrdering::SeqCst);
  ZST_DROP_COUNT.store(0, AtomicOrdering::SeqCst);
  let source = [ZstBombClone, ZstBombClone, ZstBombClone, ZstBombClone];
  let result = catch_unwind(AssertUnwindSafe(|| ThinVec::try_from_slice(&source)));
  assert!(result.is_err());
  assert_eq!(ZST_DROP_COUNT.load(AtomicOrdering::SeqCst), 2);
  drop(source);
  assert_eq!(ZST_DROP_COUNT.load(AtomicOrdering::SeqCst), 6);
}

#[cfg(packvec_atomic)]
#[test]
fn traits_nan_covariance_and_marker_bounds() {
  // Element-wise PartialEq must not short-circuit on ptr_eq (NaN != NaN).
  let nan = ThinVec::from([f64::NAN]);
  let cloned = nan.clone();
  assert!(ThinVec::ptr_eq(&nan, &cloned));
  assert_ne!(nan, cloned);
  assert_eq!(nan.partial_cmp(&cloned), None);

  // Standard collection traits & cross-type comparisons.
  let a = ThinVec::from([1u16, 2, 3]);
  let b = ThinVec::from_slice(&[1u16, 2, 4]);
  assert_eq!(a, [1u16, 2, 3]);
  assert_eq!([1u16, 2, 3], a);
  assert_eq!(a, &[1u16, 2, 3][..]);
  assert_eq!(&[1u16, 2, 3][..], a);
  assert_eq!(a, std::vec![1u16, 2, 3]);
  assert_eq!(std::vec![1u16, 2, 3], a);
  assert_eq!(a, crate::Vec::<u16>::from(std::vec![1u16, 2, 3]));
  assert_eq!(crate::Vec::<u16>::from(std::vec![1u16, 2, 3]), a);
  assert_eq!(
    a,
    crate::VecMut::<u16>::try_inline_from_slice(&[1, 2, 3]).unwrap()
  );
  assert_eq!(
    crate::VecMut::<u16>::try_inline_from_slice(&[1, 2, 3]).unwrap(),
    a
  );
  assert_eq!(a.partial_cmp(&b), Some(Less));
  assert_eq!(b.cmp(&a), Greater);
  assert_eq!(a.partial_cmp(&[1u16, 2, 3][..]), Some(Equal));
  assert_eq!([1u16, 2, 4][..].partial_cmp(&a), Some(Greater));
  assert_eq!(a[1], 2);
  assert_eq!((&a).into_iter().copied().sum::<u16>(), 6);

  // Covariance in T.
  type Any = for<'a> fn(&'a str) -> &'a str;
  type Static = fn(&'static str) -> &'static str;
  fn id(s: &str) -> &str {
    s
  }
  let covariant: ThinVec<Any> = ThinVec::from([id as Any]);
  let narrowed: ThinVec<Static> = covariant;
  assert_eq!(narrowed[0]("ok"), "ok");

  // Non-Clone, !Send, !Sync, and !Unpin elements.
  #[derive(Debug, PartialEq, Eq)]
  struct NoClone(u8);
  let no_clone = ThinVec::from([NoClone(1), NoClone(2)]);
  assert_eq!(no_clone[1], NoClone(2));

  let rc_slice = ThinVec::from([std::rc::Rc::new(42u32)]);
  assert_eq!(*rc_slice[0], 42);

  let cell_slice = ThinVec::from([core::cell::Cell::new(7u8)]);
  cell_slice[0].set(9);
  assert_eq!(cell_slice[0].get(), 9);

  fn assert_send_sync<T: Send + Sync>() {}
  fn assert_unpin<T: Unpin>() {}
  fn assert_unwind_safe<T: UnwindSafe + RefUnwindSafe>() {}
  assert_send_sync::<ThinVec<std::string::String>>();
  assert_send_sync::<Option<ThinVec<std::string::String>>>();
  assert_unpin::<ThinVec<core::marker::PhantomPinned>>();
  assert_unwind_safe::<ThinVec<u32>>();
}

#[cfg(all(feature = "std", packvec_atomic))]
#[test]
fn concurrent_clones_reads_and_drops_are_race_free() {
  let drops = AtomicUsize::new(0);
  let shared = ThinVec::from([
    DropCounter(&drops),
    DropCounter(&drops),
    DropCounter(&drops),
    DropCounter(&drops),
  ]);
  std::thread::scope(|scope| {
    for _ in 0..4 {
      let handle = shared.clone();
      scope.spawn(move || {
        assert_eq!(handle.len(), 4);
        let extra = handle.clone();
        assert!(ThinVec::ptr_eq(&handle, &extra));
        assert!(extra.strong_count() >= 2);
        drop(extra);
        drop(handle);
      });
    }
  });
  assert_eq!(shared.strong_count(), 1);
  assert_eq!(drops.load(AtomicOrdering::SeqCst), 0);
  drop(shared);
  assert_eq!(drops.load(AtomicOrdering::SeqCst), 4);
}

// Main gives its own handle up before any worker starts, so whichever worker drops last frees the
// block, and nothing but the count orders the other workers' reads of the elements before that
// free: no join comes between them. Under Miri a `Relaxed` decrement, or a missing `Acquire` load
// on the last one, makes the free race with those reads.
#[cfg(all(feature = "std", packvec_atomic))]
#[test]
fn the_final_drop_on_a_worker_is_ordered_by_the_count() {
  let drops = AtomicUsize::new(0);
  let counter = &drops;
  let shared = ThinVec::from([
    DropCounter(counter),
    DropCounter(counter),
    DropCounter(counter),
    DropCounter(counter),
  ]);
  let handles: StdVec<_> = (0..4).map(|_| shared.clone()).collect();
  drop(shared);
  std::thread::scope(|scope| {
    for handle in handles {
      scope.spawn(move || {
        let extra = handle.clone();
        assert_eq!(handle.len(), 4);
        assert!(handle.iter().all(|element| ptr::eq(element.0, counter)));
        drop(handle);
        assert!(extra.iter().all(|element| ptr::eq(element.0, counter)));
        drop(extra);
      });
    }
  });
  assert_eq!(drops.load(AtomicOrdering::SeqCst), 4);
}

// `Filter` reports a lower bound of zero, so `try_from_iter` first reserves std's smallest
// capacity, 8 `u8`s or 4 boxes, and every element past it runs the capped doubling.
#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn try_from_iter_grows_past_its_first_reservation() {
  let bytes = || (0..100u8).filter(|_| true);
  let boxes = || (0..20u32).map(Box::new).filter(|_| true);

  let local = LocalThinVec::try_from_iter(bytes()).unwrap();
  assert!(local.iter().copied().eq(0..100u8));
  let local = LocalThinVec::try_from_iter(boxes()).unwrap();
  assert!(local.iter().map(|value| **value).eq(0..20u32));

  #[cfg(packvec_atomic)]
  {
    let shared = ThinVec::try_from_iter(bytes()).unwrap();
    assert!(shared.iter().copied().eq(0..100u8));
    let shared = ThinVec::try_from_iter(boxes()).unwrap();
    assert!(shared.iter().map(|value| **value).eq(0..20u32));
  }
}

#[cfg(packvec_atomic)]
#[test]
fn converts_zero_copy_into_default_vec() {
  static DROPS: AtomicUsize = AtomicUsize::new(0);
  let empty = crate::Vec::<u32>::from(ThinVec::<u32>::empty());
  assert!(empty.is_empty());

  let before = DROPS.load(AtomicOrdering::SeqCst);
  let thin = ThinVec::from([DropCounter(&DROPS), DropCounter(&DROPS)]);
  let original_ptr = thin.as_slice().as_ptr();
  let vec = crate::Vec::<DropCounter<'_>>::from(thin);
  assert_eq!(vec.len(), 2);
  assert_eq!(vec.as_slice().as_ptr(), original_ptr);
  let sub = vec.slice(1..);
  drop(vec);
  assert_eq!(DROPS.load(AtomicOrdering::SeqCst), before);
  drop(sub);
  assert_eq!(DROPS.load(AtomicOrdering::SeqCst), before + 2);
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[derive(Debug)]
struct LocalDropCounter<'a>(&'a Cell<usize>);

#[cfg(any(feature = "std", feature = "alloc"))]
impl Drop for LocalDropCounter<'_> {
  fn drop(&mut self) {
    self.0.set(self.0.get() + 1);
  }
}

#[cfg(feature = "std")]
#[test]
fn local_empty_constructors_and_operations_do_not_allocate() {
  let allocations = allocation_counter::measure(|| {
    let empty = LocalThinVec::<u32>::empty();
    let new = LocalThinVec::<u32>::new();
    let default = LocalThinVec::<u32>::default();
    let from_vec = LocalThinVec::<u32>::from(StdVec::new());
    let from_box = LocalThinVec::<u32>::from(Box::<[u32]>::from([]));
    let from_array = LocalThinVec::<u32>::from([]);
    let from_slice = LocalThinVec::<u32>::from_slice(&[]);
    let try_from_slice = LocalThinVec::<u32>::try_from_slice(&[]).unwrap();
    let from_exact = LocalThinVec::<u32>::from_exact_iter(core::iter::empty());
    let try_from_exact = LocalThinVec::<u32>::try_from_exact_iter(core::iter::empty()).unwrap();
    let try_from_iter = LocalThinVec::<u32>::try_from_iter(core::iter::empty()).unwrap();
    let try_from_filtered = LocalThinVec::<u32>::try_from_iter((0..5).filter(|_| false)).unwrap();
    let from_iter: LocalThinVec<u32> = core::iter::empty().collect();
    let mut clone = from_iter.clone();
    let taken = clone.take();
    assert!(taken.is_empty());

    for handle in [
      &empty,
      &new,
      &default,
      &from_vec,
      &from_box,
      &from_array,
      &from_slice,
      &try_from_slice,
      &from_exact,
      &try_from_exact,
      &try_from_iter,
      &try_from_filtered,
      &from_iter,
      &clone,
    ] {
      assert!(handle.is_empty());
      assert_eq!(handle.strong_count(), 0);
      assert!(LocalThinVec::ptr_eq(handle, &empty));
    }
  });
  assert_eq!(allocations.count_total, 0);

  let spare_vec = StdVec::<u32>::with_capacity(16);
  let from_spare = LocalThinVec::from(spare_vec);
  assert!(from_spare.is_empty());
  assert_eq!(from_spare.strong_count(), 0);
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn local_thin_vec_supports_cell_refcounts_zst_over_aligned_and_traits() {
  const EMPTY: LocalThinVec<u32> = LocalThinVec::empty();
  const NEW: LocalThinVec<u32> = LocalThinVec::new();
  assert!(EMPTY.is_empty());
  assert!(LocalThinVec::ptr_eq(&EMPTY, &NEW));
  assert!(core::mem::needs_drop::<LocalThinVec<u8>>());

  let drops = Cell::new(0);
  let mut local = LocalThinVec::from([
    LocalDropCounter(&drops),
    LocalDropCounter(&drops),
    LocalDropCounter(&drops),
  ]);
  assert_eq!(local.len(), 3);
  assert_eq!(local.strong_count(), 1);
  let clone_a = local.clone();
  let clone_b = clone_a.clone();
  assert!(LocalThinVec::ptr_eq(&local, &clone_a));
  assert_eq!(local.strong_count(), 3);
  assert_eq!(drops.get(), 0);

  let taken = local.take();
  assert!(local.is_empty());
  assert_eq!(local.strong_count(), 0);
  assert_eq!(taken.strong_count(), 3);
  drop(taken);
  assert_eq!(clone_a.strong_count(), 2);
  assert_eq!(drops.get(), 0);
  drop(clone_a);
  assert_eq!(clone_b.strong_count(), 1);
  drop(clone_b);
  assert_eq!(drops.get(), 3);

  // Supports Rc, Cell, borrowed local data, ZSTs, and over-aligned elements.
  let shared_cell = Rc::new(Cell::new(10usize));
  let cells = LocalThinVec::from([Rc::clone(&shared_cell), Rc::clone(&shared_cell)]);
  cells[0].set(25);
  assert_eq!(shared_cell.get(), 25);
  assert_eq!(Rc::strong_count(&shared_cell), 3);
  drop(cells);
  assert_eq!(Rc::strong_count(&shared_cell), 1);

  let aligned = LocalThinVec::from([OverAligned(5), OverAligned(9)]);
  assert_eq!(
    aligned.as_slice().as_ptr().addr() % align_of::<OverAligned>(),
    0
  );
  assert_eq!(aligned, [OverAligned(5), OverAligned(9)]);

  let aligned_zst = LocalThinVec::from([AlignedZst; 4]);
  assert_eq!(aligned_zst.len(), 4);
  assert_eq!(
    aligned_zst.as_slice().as_ptr().addr() % align_of::<AlignedZst>(),
    0
  );
  assert_eq!(
    LocalThinVec::<()>::try_from_exact_iter(core::iter::repeat_n((), isize::MAX as usize + 1)),
    Err(TryReserveError::CapacityOverflow)
  );
  assert_eq!(
    LocalThinVec::<()>::try_from_iter(core::iter::repeat_n((), isize::MAX as usize + 1)),
    Err(TryReserveError::CapacityOverflow)
  );
  assert_eq!(
    LocalThinVec::<u8>::try_from_iter(core::iter::repeat_n(7u8, usize::MAX)),
    Err(TryReserveError::CapacityOverflow)
  );
  let refused =
    LocalThinVec::<()>::try_from_vec(std::vec![(); isize::MAX as usize + 1]).unwrap_err();
  assert_eq!(refused.kind(), crate::ConversionErrorKind::Unrepresentable);
  assert_eq!(refused.into_value().len(), isize::MAX as usize + 1);
  let boxed = std::vec![(); isize::MAX as usize + 1].into_boxed_slice();
  let refused = LocalThinVec::<()>::try_from_boxed_slice(boxed).unwrap_err();
  assert_eq!(refused.kind(), crate::ConversionErrorKind::Unrepresentable);
  assert_eq!(refused.into_value().len(), isize::MAX as usize + 1);

  // NaN, cross-type comparisons (including LocalVec), covariance, and Unpin.
  let nan = LocalThinVec::from([f64::NAN]);
  let nan_clone = nan.clone();
  assert!(LocalThinVec::ptr_eq(&nan, &nan_clone));
  assert_ne!(nan, nan_clone);
  assert_eq!(nan.partial_cmp(&nan_clone), None);

  let a = LocalThinVec::from([1u16, 2, 3]);
  let b = LocalThinVec::from_slice(&[1u16, 2, 4]);
  assert_eq!(a.partial_cmp(&b), Some(Less));
  assert_eq!(b.cmp(&a), Greater);
  assert_eq!(a.partial_cmp(&[1u16, 2, 3][..]), Some(Equal));
  let rc_slice: Rc<[u16]> = Rc::from([1u16, 2, 3]);
  let local_vec = crate::LocalVec::from_rc(rc_slice);
  assert!(a == local_vec);
  assert!(local_vec == a);
  assert_eq!(a.partial_cmp(&local_vec), Some(Equal));
  assert_eq!(local_vec.partial_cmp(&a), Some(Equal));
  assert_eq!(
    block_layout::<(), Cell<usize>, std::alloc::Global>(0),
    Err(TryReserveError::CapacityOverflow)
  );
  assert!(block_layout::<(), Cell<usize>, std::alloc::Global>(isize::MAX as usize).is_ok());
  #[cfg(packvec_atomic)]
  {
    let thin = ThinVec::from([1u16, 2, 3]);
    assert_eq!(a, thin);
    assert_eq!(thin, a);
    assert!(local_vec == thin);
    assert!(thin == local_vec);
    assert_eq!(local_vec.partial_cmp(&thin), Some(Equal));
    assert_eq!(thin.partial_cmp(&local_vec), Some(Equal));
  }

  type Any = for<'a> fn(&'a str) -> &'a str;
  type Static = fn(&'static str) -> &'static str;
  fn id(s: &str) -> &str {
    s
  }
  let covariant: LocalThinVec<Any> = LocalThinVec::from([id as Any]);
  let narrowed: LocalThinVec<Static> = covariant;
  assert_eq!(narrowed[0]("local"), "local");

  fn assert_unpin<T: Unpin>() {}
  assert_unpin::<LocalThinVec<core::marker::PhantomPinned>>();
}

#[cfg(feature = "std")]
#[test]
fn local_thin_vec_unwind_safety_during_construction_and_drop() {
  use std::panic::{AssertUnwindSafe, catch_unwind};

  struct BombOnClone<'a> {
    drops: &'a Cell<usize>,
    panic_on_clone: bool,
  }

  impl Clone for BombOnClone<'_> {
    fn clone(&self) -> Self {
      if self.panic_on_clone {
        panic!("local clone panic");
      }
      Self {
        drops: self.drops,
        panic_on_clone: false,
      }
    }
  }

  impl Drop for BombOnClone<'_> {
    fn drop(&mut self) {
      self.drops.set(self.drops.get() + 1);
    }
  }

  let drops = Cell::new(0);
  let source = [
    BombOnClone {
      drops: &drops,
      panic_on_clone: false,
    },
    BombOnClone {
      drops: &drops,
      panic_on_clone: true,
    },
    BombOnClone {
      drops: &drops,
      panic_on_clone: false,
    },
  ];
  assert!(catch_unwind(AssertUnwindSafe(|| LocalThinVec::try_from_slice(&source))).is_err());
  assert_eq!(drops.get(), 1);
  drop(source);
  assert_eq!(drops.get(), 4);

  struct ShortLocalIter<'a> {
    drops: &'a Cell<usize>,
    yielded: usize,
  }

  impl<'a> Iterator for ShortLocalIter<'a> {
    type Item = LocalDropCounter<'a>;

    fn next(&mut self) -> Option<Self::Item> {
      if self.yielded < 2 {
        self.yielded += 1;
        Some(LocalDropCounter(self.drops))
      } else {
        None
      }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
      let rem = 4 - self.yielded;
      (rem, Some(rem))
    }
  }

  impl ExactSizeIterator for ShortLocalIter<'_> {}

  let drops = Cell::new(0);
  assert!(
    catch_unwind(AssertUnwindSafe(|| {
      LocalThinVec::try_from_exact_iter(ShortLocalIter {
        drops: &drops,
        yielded: 0,
      })
    }))
    .is_err()
  );
  assert_eq!(drops.get(), 2);

  struct LongLocalIter<'a> {
    items: StdVec<LocalDropCounter<'a>>,
  }

  impl<'a> Iterator for LongLocalIter<'a> {
    type Item = LocalDropCounter<'a>;

    fn next(&mut self) -> Option<Self::Item> {
      self.items.pop()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
      (1, Some(1))
    }
  }

  impl ExactSizeIterator for LongLocalIter<'_> {}

  let drops = Cell::new(0);
  let items = (0..3).map(|_| LocalDropCounter(&drops)).collect();
  assert!(
    catch_unwind(AssertUnwindSafe(|| {
      LocalThinVec::try_from_exact_iter(LongLocalIter { items })
    }))
    .is_err()
  );
  assert_eq!(drops.get(), 3);

  struct BombOnDrop<'a> {
    drops: &'a Cell<usize>,
    panic: bool,
  }

  impl Drop for BombOnDrop<'_> {
    fn drop(&mut self) {
      self.drops.set(self.drops.get() + 1);
      if self.panic {
        panic!("local drop panic");
      }
    }
  }

  let drops = Cell::new(0);
  let local = LocalThinVec::from([
    BombOnDrop {
      drops: &drops,
      panic: false,
    },
    BombOnDrop {
      drops: &drops,
      panic: true,
    },
    BombOnDrop {
      drops: &drops,
      panic: false,
    },
  ]);
  assert!(catch_unwind(AssertUnwindSafe(move || drop(local))).is_err());
  assert_eq!(drops.get(), 3);
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn local_thin_vec_converts_zero_copy_into_local_vec() {
  struct NonCloneDrop(Rc<Cell<usize>>);
  impl Drop for NonCloneDrop {
    fn drop(&mut self) {
      self.0.set(self.0.get() + 1);
    }
  }

  // An empty thin vector becomes a custom owner too, so the result never depends on the length.
  let empty = crate::LocalVec::<NonCloneDrop>::from(LocalThinVec::empty());
  assert!(empty.is_empty());
  assert!(empty.try_into_original_rc().is_err());

  let drops = Rc::new(Cell::new(0));
  let non_clone = LocalThinVec::from([
    NonCloneDrop(Rc::clone(&drops)),
    NonCloneDrop(Rc::clone(&drops)),
  ]);
  let non_clone_ptr = non_clone.as_slice().as_ptr();
  let local_non_clone = crate::LocalVec::<NonCloneDrop>::from(non_clone);
  assert_eq!(local_non_clone.len(), 2);
  assert_eq!(local_non_clone.as_slice().as_ptr(), non_clone_ptr);
  let sub = local_non_clone.slice(1..);
  let local_non_clone = local_non_clone.try_into_original_rc().err().unwrap();
  drop(local_non_clone);
  assert_eq!(drops.get(), 0);
  drop(sub);
  assert_eq!(drops.get(), 2);
}

// The header's length decides the layout that the final drop frees a block with, so a guard
// refuses to publish a block it has not filled. Its drop then frees the block with the layout it
// was allocated with, which Miri checks against the allocation.
#[cfg(feature = "std")]
#[test]
fn a_block_is_published_only_when_full() {
  use std::panic::{AssertUnwindSafe, catch_unwind};

  let drops = Cell::new(0);
  let result = catch_unwind(AssertUnwindSafe(|| {
    let mut guard = InitGuard::<LocalDropCounter<'_>, Cell<usize>, std::alloc::Global>::new(
      5,
      std::alloc::Global,
    )
    .unwrap();
    // SAFETY: Two elements go into room for five.
    unsafe {
      guard.push(LocalDropCounter(&drops));
      guard.push(LocalDropCounter(&drops));
    }
    guard.finish()
  }));
  assert!(result.is_err());
  assert_eq!(drops.get(), 2);
}

#[cfg(feature = "std")]
#[test]
fn panicking_iterator_destructor_drops_elements_and_frees_block() {
  use std::panic::{AssertUnwindSafe, catch_unwind};

  struct DropPanicLocalIter<'a> {
    drops: &'a Cell<usize>,
    remaining: usize,
  }

  impl<'a> Iterator for DropPanicLocalIter<'a> {
    type Item = LocalDropCounter<'a>;

    fn next(&mut self) -> Option<Self::Item> {
      if self.remaining == 0 {
        return None;
      }
      self.remaining -= 1;
      Some(LocalDropCounter(self.drops))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
      (self.remaining, Some(self.remaining))
    }
  }

  impl ExactSizeIterator for DropPanicLocalIter<'_> {}

  impl Drop for DropPanicLocalIter<'_> {
    fn drop(&mut self) {
      panic!("iterator destructor panic");
    }
  }

  let local_drops = Cell::new(0);
  let err = catch_unwind(AssertUnwindSafe(|| {
    LocalThinVec::try_from_exact_iter(DropPanicLocalIter {
      drops: &local_drops,
      remaining: 4,
    })
  }));
  assert!(err.is_err());
  assert_eq!(local_drops.get(), 4);

  let local_from_drops = Cell::new(0);
  let err = catch_unwind(AssertUnwindSafe(|| {
    LocalThinVec::from_exact_iter(DropPanicLocalIter {
      drops: &local_from_drops,
      remaining: 3,
    })
  }));
  assert!(err.is_err());
  assert_eq!(local_from_drops.get(), 3);

  #[cfg(packvec_atomic)]
  {
    struct DropPanicSharedIter<'a> {
      drops: &'a AtomicUsize,
      remaining: usize,
    }

    impl<'a> Iterator for DropPanicSharedIter<'a> {
      type Item = DropCounter<'a>;

      fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
          return None;
        }
        self.remaining -= 1;
        Some(DropCounter(self.drops))
      }

      fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
      }
    }

    impl ExactSizeIterator for DropPanicSharedIter<'_> {}

    impl Drop for DropPanicSharedIter<'_> {
      fn drop(&mut self) {
        panic!("shared iterator destructor panic");
      }
    }

    let shared_drops = AtomicUsize::new(0);
    let err = catch_unwind(AssertUnwindSafe(|| {
      ThinVec::try_from_exact_iter(DropPanicSharedIter {
        drops: &shared_drops,
        remaining: 5,
      })
    }));
    assert!(err.is_err());
    assert_eq!(shared_drops.load(AtomicOrdering::SeqCst), 5);

    let shared_from_drops = AtomicUsize::new(0);
    let err = catch_unwind(AssertUnwindSafe(|| {
      ThinVec::from_exact_iter(DropPanicSharedIter {
        drops: &shared_from_drops,
        remaining: 2,
      })
    }));
    assert!(err.is_err());
    assert_eq!(shared_from_drops.load(AtomicOrdering::SeqCst), 2);
  }
}
