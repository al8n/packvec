use super::*;
use crate::VecN;
#[cfg(feature = "extra-platforms")]
use portable_atomic_util::Arc;
#[cfg(not(feature = "extra-platforms"))]
use std::sync::Arc;
use std::vec;
use std::vec::Vec as StdVec;

// The inline array moves with this !Sync owner. Its projection is valid
// only after the owner has reached its final allocation.
struct ArrayOwner {
  data: [u8; 12],
  projected: core::cell::Cell<bool>,
  projected_addr: Arc<core::sync::atomic::AtomicUsize>,
  dropped_addr: Arc<core::sync::atomic::AtomicUsize>,
  drops: Arc<core::sync::atomic::AtomicUsize>,
}

impl ArrayOwner {
  fn new(drops: &Arc<core::sync::atomic::AtomicUsize>) -> Self {
    Self::with_addrs(
      &Arc::new(core::sync::atomic::AtomicUsize::new(0)),
      &Arc::new(core::sync::atomic::AtomicUsize::new(0)),
      drops,
    )
  }

  fn with_addrs(
    projected_addr: &Arc<core::sync::atomic::AtomicUsize>,
    dropped_addr: &Arc<core::sync::atomic::AtomicUsize>,
    drops: &Arc<core::sync::atomic::AtomicUsize>,
  ) -> Self {
    Self {
      data: *b"custom owner",
      projected: core::cell::Cell::new(false),
      projected_addr: Arc::clone(projected_addr),
      dropped_addr: Arc::clone(dropped_addr),
      drops: Arc::clone(drops),
    }
  }
}

impl AsRef<[u8]> for ArrayOwner {
  fn as_ref(&self) -> &[u8] {
    assert!(!self.projected.replace(true), "projected owner twice");
    self.projected_addr.store(
      ptr::from_ref(self).addr(),
      core::sync::atomic::Ordering::SeqCst,
    );
    &self.data
  }
}

impl Drop for ArrayOwner {
  fn drop(&mut self) {
    self.dropped_addr.store(
      ptr::from_ref(self).addr(),
      core::sync::atomic::Ordering::SeqCst,
    );
    self
      .drops
      .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
  }
}

#[test]
fn opaque_owner_lives_until_the_final_window_and_clones_only_on_materialization() {
  use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};

  fn check<const BYTES: usize>()
  where
    [u8; BYTES]: crate::AssocInlineSize,
  {
    let drops = Arc::new(AtomicUsize::new(0));
    let original = VecN::<u8, BYTES>::try_from_owner(ArrayOwner::new(&drops))
      .ok()
      .unwrap();
    let base = original.as_slice().as_ptr();
    let mut peer = original.clone();
    peer.advance(7);
    drop(original);
    let last = peer.clone();
    let range = peer.slice(..2);
    // An empty slice holds no storage, so an advanced window is the empty window that keeps it.
    let mut empty = range.clone();
    empty.advance(2);
    assert!(range.slice(2..).layout.is_inline());
    drop(peer);
    assert_eq!(last.as_slice(), b"owner");
    assert_eq!(range.as_slice(), b"ow");
    assert_eq!(empty.as_slice().as_ptr(), base.wrapping_add(9));
    assert_eq!(range.into_mut().as_slice(), b"ow");
    drop(empty);
    assert_eq!(drops.load(Relaxed), 0);
    assert!(!last.is_unique());
    let last = last.try_into_mut().err().unwrap();
    let last = last.try_into_vec().err().unwrap();
    assert_eq!(last.as_slice().as_ptr(), base.wrapping_add(7));
    let copied = last.into_vec();
    assert_eq!(copied, b"owner");
    assert_eq!(drops.load(Relaxed), 1);
  }
  check::<{ 3 * size_of::<usize>() }>();
  check::<32>();
  check::<4104>();

  let mut huge = Vec::<()>::from_owner(vec![(); isize::MAX as usize]);
  let short = huge.slice(huge.len() - 1..);
  huge.advance(huge.len());
  assert!(!huge.is_unique());
  assert_eq!(short.clone().as_slice(), &[()]);
  assert!(short.try_into_mut().is_err());

  let drops = Arc::new(AtomicUsize::new(0));
  let returned = VecN::<u8, 8>::try_from_owner(ArrayOwner::new(&drops))
    .err()
    .unwrap();
  assert!(!returned.projected.get());
  drop(returned);
  assert_eq!(drops.load(Relaxed), 1);
}

#[test]
fn one_word_recovery_moves_the_visible_inline_elements() {
  use core::mem::MaybeUninit;

  type Word<T> = VecN<T, { size_of::<usize>() }>;
  const BYTES: usize = size_of::<usize>() - 1;
  fn take<T: Copy>(input: &[T]) -> StdVec<T> {
    Word::try_inline_from_slice(input)
      .unwrap()
      .try_into_vec()
      .ok()
      .unwrap()
  }
  let input: [u8; BYTES] = core::array::from_fn(|i| i as u8);
  let full = Word::try_from_vec(input.to_vec()).unwrap();
  for start in 0..=BYTES {
    for end in start..=BYTES {
      let mut slot = Some(full.slice(start..end));
      let output = slot.take().unwrap().try_into_vec().ok().unwrap();
      assert!(slot.is_none());
      assert_eq!(output, input[start..end]);
    }
  }

  // Opaque fragments of a pointer can be stored inline. Reassemble the
  // original pointer after moving the fragments through the vector.
  let pointer = input.as_ptr();
  // SAFETY: A padding-free array of MaybeUninit bytes preserves pointer bytes.
  let mut bytes: [MaybeUninit<u8>; size_of::<*const u8>()] =
    unsafe { core::mem::transmute(pointer) };
  let part = take(&bytes[..BYTES]);
  bytes[..BYTES].copy_from_slice(&part);
  // SAFETY: All bytes came from the same live pointer and kept their offsets.
  let recovered: *const u8 = unsafe { core::mem::transmute(bytes) };
  // SAFETY: input is nonempty and still alive.
  assert_eq!(unsafe { *recovered }, input[0]);

  #[repr(align(2))]
  #[derive(Clone, Copy)]
  struct Padded(MaybeUninit<u8>);

  let mut input = [Padded(MaybeUninit::uninit()); Word::<Padded>::INLINE_CAPACITY];
  input[0].0.write(97);
  let output = take(&input);
  assert_eq!(output.len(), input.len());
  // SAFETY: The first field was initialized before the conversion.
  assert_eq!(unsafe { output[0].0.assume_init() }, 97);

  #[repr(align(256))]
  #[derive(Clone, Copy)]
  struct AlignedZst;

  let input = [AlignedZst; Word::<AlignedZst>::INLINE_CAPACITY];
  let output = take(&input);
  assert_eq!(output.len(), input.len());
  assert!(output.as_ptr().is_aligned());
}

#[test]
fn four_word_recovery_preserves_packed_references_and_inline_padding() {
  use core::mem::MaybeUninit;

  #[derive(Clone, Copy)]
  #[repr(C, packed)]
  struct Packed<'a> {
    byte: u8,
    first: &'a usize,
    second: &'a usize,
    unused: MaybeUninit<usize>,
  }

  #[derive(Clone, Copy)]
  #[repr(C)]
  struct Padded<'a> {
    byte: u8,
    value: &'a usize,
  }

  type FourWords<T> = VecN<T, { 4 * size_of::<usize>() }>;
  let first = 17;
  let second = 29;
  let packed = Packed {
    byte: 37,
    first: &first,
    second: &second,
    unused: MaybeUninit::uninit(),
  };
  let mut slot = Some(FourWords::try_inline_from_slice(&[packed]).unwrap());
  let taken = slot.take().unwrap();
  assert!(slot.is_none());
  let values = taken.try_into_vec().ok().unwrap();
  let left = values[0].first;
  let right = values[0].second;
  assert_eq!((values[0].byte, *left, *right), (37, 17, 29));
  assert!(core::ptr::eq(left, &first) && core::ptr::eq(right, &second));

  let padded = Padded {
    byte: 19,
    value: &second,
  };
  let values = FourWords::try_inline_from_slice(&[padded])
    .unwrap()
    .try_into_vec()
    .ok()
    .unwrap();
  assert_eq!((values[0].byte, *values[0].value), (19, 29));
}

#[test]
fn a_failed_four_word_take_retains_the_original_window_and_allocation() {
  let values = vec![7u8, 8, 9, 10];
  let (base, capacity) = (values.as_ptr(), values.capacity());
  let source = VecN::<_, { 4 * size_of::<usize>() }>::try_from_vec(values).unwrap();
  let peer = source.clone();
  let mut slot = Some(source);
  slot.as_mut().unwrap().advance(1);
  let original = slot.take().unwrap().try_into_vec().err().unwrap();
  assert!(slot.is_none());
  assert_eq!(original.as_slice(), &[8, 9, 10]);
  assert_eq!(original.as_slice().as_ptr(), base.wrapping_add(1));
  drop(peer);
  let values = original.try_into_vec().ok().unwrap();
  assert_eq!(values, [8, 9, 10]);
  assert_eq!((values.as_ptr(), values.capacity()), (base, capacity));
}

#[test]
fn unique_vector_owners_return_their_allocation_from_either_conversion() {
  static INPUT: [usize; 6] = [3, 5, 7, 11, 13, 17];

  fn check<S: InlineSize>() {
    // Word-sized elements keep the spare tail aligned for an embedded header.
    // An exact vector is a raw marker, one spare element boxes the header
    // and eight hold it in the allocation.
    for (spare, wide) in [
      (0, false),
      (0, true),
      (1, false),
      (1, true),
      (8, false),
      (8, true),
    ] {
      for (trim, fallible) in [(false, false), (false, true), (true, false), (true, true)] {
        let mut values = StdVec::with_capacity(INPUT.len() + spare);
        values.extend_from_slice(&INPUT);
        let (base, capacity) = (values.as_ptr(), values.capacity());
        // The spare count selects the owner encoding only at this exact capacity.
        assert_eq!(capacity, INPUT.len() + spare);
        let mut source = if wide {
          Vec::<usize, S>::try_from_vec(values)
        } else {
          Vec::<usize, S>::try_from_shared_vec(values)
        }
        .unwrap();
        let owner = source.layout.owner();
        let header = owner.addr().wrapping_sub(base.addr());
        match spare {
          0 => assert_eq!(
            vector::full_len(owner),
            vector::AVAILABLE.then_some(INPUT.len())
          ),
          1 => assert!(!vector::raw(owner) && header >= capacity * size_of::<usize>()),
          _ => assert!(!vector::raw(owner) && header < capacity * size_of::<usize>()),
        }
        let visible = if trim {
          source.advance(1);
          source.truncate(3);
          assert_eq!(vector::full_len(source.layout.owner()), None);
          &INPUT[1..4]
        } else {
          &INPUT[..]
        };
        let mut slot = Some(source);
        let taken = slot.take().unwrap();
        assert!(slot.is_none());
        let recovered = if fallible {
          taken.try_into_vec().ok().unwrap()
        } else {
          taken.into_vec()
        };
        assert_eq!((recovered.as_ptr(), recovered.capacity()), (base, capacity));
        assert_eq!(recovered, visible);
      }
    }
  }
  check::<typenum::U0>();
  check::<crate::DefaultSize>();
  check::<typenum::U24>();
  check::<typenum::U32>();
  check::<typenum::U40>();
}

#[test]
fn shared_vector_owners_keep_the_handle_and_copy_until_the_last_peer() {
  static INPUT: [usize; 6] = [3, 5, 7, 11, 13, 17];

  fn check<S: InlineSize>() {
    for (spare, trim) in [
      (0, false),
      (0, true),
      (1, false),
      (1, true),
      (8, false),
      (8, true),
    ] {
      let mut values = StdVec::with_capacity(INPUT.len() + spare);
      values.extend_from_slice(&INPUT);
      let (base, capacity) = (values.as_ptr(), values.capacity());
      // The spare count selects the owner encoding only at this exact capacity.
      assert_eq!(capacity, INPUT.len() + spare);
      let mut source = Vec::<usize, S>::try_from_shared_vec(values).unwrap();
      let (start, visible) = if trim {
        source.advance(1);
        source.truncate(3);
        (1, &INPUT[1..4])
      } else {
        (0, &INPUT[..])
      };
      let peer = source.clone();
      assert!(!vector::raw(source.layout.owner()));
      let mut slot = Some(source);
      let source = slot.take().unwrap().try_into_vec().err().unwrap();
      assert!(slot.is_none());
      assert_eq!(source.as_slice().as_ptr(), base.wrapping_add(start));
      let copied = source.into_vec();
      assert_eq!(copied, visible);
      // Both buffers are live, so the copy lies outside the original allocation.
      let offset = copied.as_ptr().addr().wrapping_sub(base.addr());
      assert!(offset >= capacity * size_of::<usize>());
      assert_eq!(peer.as_slice().as_ptr(), base.wrapping_add(start));
      let recovered = peer.into_vec();
      assert_eq!((recovered.as_ptr(), recovered.capacity()), (base, capacity));
      assert_eq!(recovered, visible);
    }
  }
  check::<typenum::U0>();
  check::<crate::DefaultSize>();
  check::<typenum::U24>();
  check::<typenum::U32>();
  check::<typenum::U40>();
}

#[test]
fn zero_sized_vector_windows_recover_their_slots_and_drop_the_hidden_ones() {
  use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
  static DROPS: AtomicUsize = AtomicUsize::new(0);
  #[repr(align(64))]
  struct Count;
  impl Drop for Count {
    fn drop(&mut self) {
      DROPS.fetch_add(1, Relaxed);
    }
  }

  // The data word of a zero-sized window is a slot index, which recovery
  // turns into the hidden prefix. The owner keeps the vector's aligned pointer.
  fn window<S: InlineSize>() -> (Vec<Count, S>, *const Count) {
    let values: StdVec<Count> = (0..6).map(|_| Count).collect();
    let base = values.as_ptr();
    let mut source = Vec::<Count, S>::try_from_shared_vec(values).ok().unwrap();
    source.advance(1);
    source.truncate(3);
    assert_eq!((source.as_slice().as_ptr(), source.len()), (base, 3));
    (source, base)
  }
  fn check<S: InlineSize>() {
    let (unique, base) = window::<S>();
    let recovered = unique.try_into_vec().ok().unwrap();
    assert_eq!((recovered.as_ptr(), recovered.len()), (base, 3));
    assert_eq!(DROPS.swap(0, Relaxed), 3);
    drop(recovered);
    assert_eq!(DROPS.swap(0, Relaxed), 3);

    let (shared, base) = window::<S>();
    let peer = shared.clone();
    let shared = shared.try_into_vec().err().unwrap();
    assert_eq!((shared.as_slice().as_ptr(), shared.len()), (base, 3));
    drop(shared);
    assert_eq!(DROPS.load(Relaxed), 0);
    let recovered = peer.try_into_vec().ok().unwrap();
    assert_eq!((recovered.as_ptr(), recovered.len()), (base, 3));
    assert_eq!(DROPS.swap(0, Relaxed), 3);
    drop(recovered);
    assert_eq!(DROPS.swap(0, Relaxed), 3);
  }
  check::<typenum::U0>();
  check::<crate::DefaultSize>();
  check::<typenum::U24>();
  check::<typenum::U32>();
  check::<typenum::U40>();
}

#[test]
fn frozen_windows_copy_while_shared_and_return_their_allocation_once_unique() {
  fn check<S: InlineSize>() {
    let mut values = StdVec::with_capacity(8);
    values.extend_from_slice(b"abcdef");
    let (base, capacity) = (values.as_ptr(), values.capacity());
    let mutable = VecMut::<u8, S>::try_from_vec(values).ok().unwrap();
    let mut frozen = mutable.try_freeze_shared().ok().unwrap();
    assert_eq!(frozen.as_slice().as_ptr(), base);
    frozen.advance(1);
    frozen.truncate(3);
    let peer = frozen.clone();
    let frozen = frozen.try_into_vec().err().unwrap();
    assert_eq!(frozen.as_slice().as_ptr(), base.wrapping_add(1));
    let copied = frozen.into_vec();
    assert_eq!(copied, b"bcd");
    assert!(copied.as_ptr().addr().wrapping_sub(base.addr()) >= capacity);
    let recovered = peer.try_into_vec().ok().unwrap();
    assert_eq!((recovered.as_ptr(), recovered.capacity()), (base, capacity));
    assert_eq!(recovered, b"bcd");
  }
  check::<typenum::U0>();
  check::<crate::DefaultSize>();
  check::<typenum::U24>();
  check::<typenum::U32>();
  check::<typenum::U40>();
}

#[test]
fn static_and_opaque_owners_keep_the_handle_and_copy_on_demand() {
  use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
  static DATA: &[u8] = b"static window";

  fn check<S: InlineSize>() {
    let mut borrowed = Vec::<u8, S>::try_from_static(DATA).unwrap();
    borrowed.advance(7);
    let borrowed = borrowed.try_into_vec().err().unwrap();
    assert_eq!(borrowed.as_slice().as_ptr(), DATA[7..].as_ptr());
    let copied = borrowed.into_vec();
    assert_eq!(copied, b"window");
    assert_ne!(copied.as_ptr(), DATA[7..].as_ptr());

    let drops = Arc::new(AtomicUsize::new(0));
    let mut opaque = Vec::<u8, S>::try_from_owner(ArrayOwner::new(&drops))
      .ok()
      .unwrap();
    let base = opaque.as_slice().as_ptr();
    opaque.advance(7);
    let opaque = opaque.try_into_vec().err().unwrap();
    assert_eq!(opaque.as_slice().as_ptr(), base.wrapping_add(7));
    assert_eq!(drops.load(Relaxed), 0);
    let copied = opaque.into_vec();
    assert_eq!(copied, b"owner");
    assert_eq!(drops.load(Relaxed), 1);
  }
  check::<typenum::U0>();
  check::<crate::DefaultSize>();
  check::<typenum::U24>();
  check::<typenum::U32>();
  check::<typenum::U40>();
}

#[test]
fn inline_and_empty_windows_convert_into_a_fresh_vector() {
  fn inline<S: InlineSize>() {
    for fallible in [false, true] {
      let mut source = Vec::<u8, S>::try_inline_from_slice(b"inline").unwrap();
      assert!(source.layout.is_inline());
      source.advance(1);
      let mut slot = Some(source);
      let taken = slot.take().unwrap();
      assert!(slot.is_none());
      let values = if fallible {
        taken.try_into_vec().ok().unwrap()
      } else {
        taken.into_vec()
      };
      assert_eq!(values, b"nline");
    }
  }
  fn empty<S: InlineSize>() {
    for source in [
      Vec::<u8, S>::new(),
      Vec::<u8, S>::try_from_vec(StdVec::new()).unwrap(),
    ] {
      assert!(source.layout.is_inline());
      assert!(source.clone().into_vec().is_empty());
      assert!(source.try_into_vec().ok().unwrap().is_empty());
    }
    // An empty vector without an allocation yields an empty inline handle.
    let unallocated = Vec::<u8, S>::try_from_shared_vec(StdVec::new()).unwrap();
    assert!(unallocated.layout.is_inline() && unallocated.allocator().is_none());
    let values = unallocated.try_into_vec().ok().unwrap();
    assert_eq!((values.len(), values.capacity()), (0, 0));
  }
  inline::<crate::DefaultSize>();
  inline::<typenum::U24>();
  inline::<typenum::U32>();
  inline::<typenum::U40>();
  empty::<typenum::U0>();
  empty::<crate::DefaultSize>();
  empty::<typenum::U24>();
  empty::<typenum::U32>();
  empty::<typenum::U40>();

  // The zero-budget constant is the same blank handle as `new()`, while an explicit empty
  // static slice stays read-only and converts by copying.
  let blank = Vec::<u8, typenum::U0>::empty();
  assert!(blank.layout.is_inline());
  assert!(blank.is_unique());
  assert!(blank.try_into_vec().ok().unwrap().is_empty());
  assert!(Vec::<u8, typenum::U0>::empty().try_into_mut().is_ok());

  let unowned = Vec::<u8, typenum::U0>::try_from_static(&[]).unwrap();
  assert!(!unowned.is_unique());
  let unowned = unowned.try_into_vec().err().unwrap();
  assert!(unowned.into_vec().is_empty());
}

#[test]
fn vector_construction_uses_inline_capacity_and_returns_unusable_input() {
  type OneWord = VecN<u8, { size_of::<usize>() }>;
  let short = vec![3u8; OneWord::INLINE_CAPACITY];
  let inline = OneWord::try_from_vec(short).unwrap();
  assert!(inline.layout.is_inline());
  assert_eq!(inline.as_slice(), &[3; OneWord::INLINE_CAPACITY]);
  let input = vec![7u8; OneWord::INLINE_CAPACITY + 1];
  let (ptr, cap) = (input.as_ptr(), input.capacity());
  let returned = OneWord::try_from_vec(input).err().unwrap().into_value();
  assert_eq!(returned, [7; OneWord::INLINE_CAPACITY + 1]);
  assert_eq!((returned.as_ptr(), returned.capacity()), (ptr, cap));
}

#[test]
fn zero_budget_vectors_keep_allocations_and_use_inline_unallocated_empties() {
  fn copy<T: Copy + Send + Sync, S: InlineSize>(values: StdVec<T>) -> Result<Vec<T, S>, StdVec<T>> {
    Vec::try_from_vec(values).map_err(crate::ConversionError::into_value)
  }
  let short = vec![7u8];
  let ptr = short.as_ptr();
  let shared = copy::<_, typenum::U0>(short).unwrap();
  assert_eq!(shared.as_slice().as_ptr(), ptr);
  // As with try_from_vec, an unallocated vector becomes the inline empty handle.
  let empty = VecN::<std::string::String, 0>::from(StdVec::new());
  assert!(empty.layout.is_inline());
  assert!(empty.is_unique());
  assert!(empty.try_into_vec().ok().unwrap().is_empty());
  let allocated = StdVec::<std::string::String>::with_capacity(1);
  let (base, capacity) = (allocated.as_ptr(), allocated.capacity());
  let empty = VecN::<_, 0>::from(allocated);
  assert!(empty.is_empty());
  assert_eq!(empty.as_slice().as_ptr(), base);
  let recovered = empty.try_into_vec().ok().unwrap();
  assert_eq!((recovered.as_ptr(), recovered.capacity()), (base, capacity));
}

#[test]
fn allocated_copy_vectors_keep_their_buffers_at_short_and_empty_lengths() {
  fn check<S: InlineSize>() {
    for (len, capacity) in [(0, 1), (1, 1), (1, 2), (3, 64)] {
      let mut input = StdVec::with_capacity(capacity);
      input.extend_from_slice(&b"abc"[..len]);
      let (base, capacity) = (input.as_ptr(), input.capacity());
      let source = Vec::<u8, S>::try_from_vec(input).unwrap();
      assert_eq!(source.as_slice(), &b"abc"[..len]);
      assert_eq!(source.as_slice().as_ptr(), base);
      let peer = source.clone();
      assert_eq!(peer.as_slice().as_ptr(), base);
      drop(peer);
      let recovered = source.try_into_vec().ok().unwrap();
      assert_eq!((recovered.as_ptr(), recovered.capacity()), (base, capacity));
    }
    let empty = Vec::<u8, S>::try_from_vec(StdVec::new()).unwrap();
    assert!(empty.layout.is_inline());
    assert!(empty.is_empty() && empty.is_unique());
    let cloned = empty.clone();
    assert!(!cloned.layout.uses_external_owner());
    assert_eq!(cloned.try_into_mut().ok().unwrap().capacity(), 0);
    assert!(empty.try_into_vec().ok().unwrap().is_empty());
  }
  check::<typenum::U0>();
  check::<crate::DefaultSize>();
  #[cfg(target_pointer_width = "32")]
  check::<typenum::U16>();
  check::<typenum::U32>();
  check::<typenum::U128>();
  check::<typenum::U136>();
  assert!(
    Vec::<()>::try_from_vec(vec![(); 2])
      .unwrap()
      .layout
      .is_inline()
  );
}

#[test]
fn unshared_vec_preserves_all_raw_parts_across_window_edits() {
  use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
  struct Count<'a>(&'a AtomicUsize);
  impl Drop for Count<'_> {
    fn drop(&mut self) {
      self.0.fetch_add(1, Relaxed);
    }
  }
  for thaw in [false, true] {
    let dropped = [const { AtomicUsize::new(0) }; 5];
    let mut values = StdVec::with_capacity(dropped.len());
    values.extend(dropped.iter().map(Count));
    let (base, cap) = (values.as_ptr(), values.capacity());
    let mut source = VecN::<_, 0>::try_from_shared_vec(values).ok().unwrap();
    source.advance(1);
    source.truncate(3);
    source.advance(1);
    assert_eq!(vector::raw(source.layout.owner()), vector::AVAILABLE);
    assert!(source.is_unique());
    assert_eq!(source.as_slice().as_ptr(), base.wrapping_add(2));
    assert_eq!(dropped.each_ref().map(|d| d.load(Relaxed)), [0; 5]);
    let visible = if thaw {
      let mutable = source.try_into_mut().ok().unwrap();
      assert_eq!(mutable.as_slice().as_ptr(), base.wrapping_add(2));
      mutable.into_vec()
    } else {
      source.try_into_vec().ok().unwrap()
    };
    assert_eq!(
      (visible.as_ptr(), visible.len(), visible.capacity()),
      (base, 2, cap)
    );
    assert_eq!(dropped.each_ref().map(|d| d.load(Relaxed)), [1, 1, 0, 0, 1]);
    drop(visible);
    assert_eq!(dropped.each_ref().map(|d| d.load(Relaxed)), [1; 5]);
  }
}

#[test]
fn exact_vectors_recover_their_allocation_before_and_after_trimming_or_promotion() {
  fn check<S: InlineSize>() {
    for (trim, share) in [(false, false), (false, true), (true, false), (true, true)] {
      let values = StdVec::from(*b"abcdef");
      let (base, capacity) = (values.as_ptr(), values.capacity());
      assert_eq!(capacity, values.len());
      let mut source = Vec::<_, S>::try_from_shared_vec(values).unwrap();
      let owner = source.layout.owner();
      assert_eq!(
        vector::full_len(owner),
        vector::AVAILABLE.then_some(capacity)
      );
      source.advance(0);
      source.truncate(source.len());
      assert_eq!(source.layout.owner(), owner);
      if trim {
        source.advance(1);
        source.truncate(3);
        assert_eq!(vector::full_len(source.layout.owner()), None);
      }
      if share {
        let peer = source.clone();
        assert!(!vector::raw(source.layout.owner()));
        source = source.try_into_vec().unwrap_err();
        assert_eq!(source.as_slice(), peer.as_slice());
        drop(peer);
      }
      let values = source.try_into_vec().ok().unwrap();
      assert_eq!((values.as_ptr(), values.capacity()), (base, capacity));
      assert_eq!(
        values.as_slice(),
        if trim { &b"bcd"[..] } else { &b"abcdef"[..] }
      );
    }
  }
  check::<typenum::U0>();
  check::<crate::DefaultSize>();
  check::<typenum::U32>();
}

#[test]
fn whole_vec_round_trip_preserves_even_an_empty_allocation() {
  for (len, capacity) in [(0, 0), (0, 1), (0, 32), (4, 4), (4, 5), (4, 32)] {
    let mut original = StdVec::with_capacity(capacity);
    original.extend(0u32..len);
    let (base, capacity) = (original.as_ptr(), original.capacity());
    let source = Vec::<u32>::try_from_shared_vec(original).unwrap();
    if capacity == 0 {
      assert!(source.layout.is_inline() && source.allocator().is_none());
    } else {
      assert_eq!(
        vector::raw(source.layout.owner()),
        vector::AVAILABLE && capacity == len as usize
      );
    }
    let result = source.try_into_vec().ok().unwrap();
    assert_eq!(
      (result.as_ptr(), result.len(), result.capacity()),
      (base, len as usize, capacity)
    );
  }
}

#[test]
fn adopted_vectors_hold_a_marker_or_one_header_placed_by_their_spare_capacity() {
  // Where an adopted vector keeps its owner: a raw marker in the handle, a
  // header in its own spare capacity, or a header in a box.
  #[derive(Clone, Copy, Debug, PartialEq)]
  enum Owner {
    Marker,
    Tail,
    Boxed,
  }
  // An exact vector needs no header. Word-aligned spare capacity holds one
  // exactly when its bytes span it, and anything smaller leaves it to a box.
  fn expected<T>(spare: usize) -> Owner {
    if spare == 0 && vector::AVAILABLE && size_of::<T>() != 0 {
      Owner::Marker
    } else if spare.saturating_mul(size_of::<T>()) >= size_of::<vector::VecHeader<T>>() {
      assert!(align_of::<T>() >= align_of::<vector::VecHeader<T>>());
      Owner::Tail
    } else {
      Owner::Boxed
    }
  }
  fn placed<T, S: InlineSize>(source: &Vec<T, S>, base: *const T, capacity: usize) -> Owner {
    let owner = source.layout.owner();
    if vector::raw(owner) {
      return Owner::Marker;
    }
    assert_eq!(header_refs(source), 1);
    // A box lies outside every byte of the vector's allocation.
    if owner.addr().wrapping_sub(base.addr()) < capacity.saturating_mul(size_of::<T>()) {
      Owner::Tail
    } else {
      Owner::Boxed
    }
  }
  fn check<T, S: InlineSize>(element: T, shared: bool)
  where
    T: Copy + core::fmt::Debug + PartialEq + Send + Sync,
  {
    for len in [0, 1, 5] {
      for spare in [0, 1, 3, 4, 9] {
        for recover in [false, true] {
          let mut values = StdVec::with_capacity(len + spare);
          values.resize(len, element);
          let (base, capacity) = (values.as_ptr(), values.capacity());
          // The spare count selects the owner only at this exact capacity.
          assert_eq!(capacity, len + spare);
          let source = if shared {
            Vec::<T, S>::try_from_shared_vec(values)
          } else {
            Vec::<T, S>::try_from_vec(values)
          }
          .unwrap();
          if capacity == 0 {
            // An empty vector with no allocation yields an empty handle.
            assert!(source.layout.is_inline() && source.is_empty());
            assert!(source.allocator().is_none());
            assert!(source.try_into_vec().ok().unwrap().is_empty());
            continue;
          }
          assert!(source.is_unique());
          assert_eq!((source.as_slice().as_ptr(), source.len()), (base, len));
          assert!(source.as_slice().iter().all(|value| *value == element));
          let found = placed(&source, base, capacity);
          assert_eq!(found, expected::<T>(spare));
          let owner = source.layout.owner();
          match found {
            Owner::Marker => assert_eq!(vector::full_len(owner), Some(len)),
            // Nothing pads a word-aligned tail.
            Owner::Tail => assert_eq!(owner, base.wrapping_add(len).cast()),
            Owner::Boxed => {}
          }
          if !recover {
            continue;
          }
          let mut recovered = source.try_into_vec().ok().unwrap();
          assert_eq!(
            (recovered.as_ptr(), recovered.len(), recovered.capacity()),
            (base, len, capacity)
          );
          // The capacity that held a header is the vector's to fill again.
          recovered.resize(capacity, element);
          assert_eq!(recovered.as_ptr(), base);
          assert!(recovered.iter().all(|value| *value == element));
        }
      }
    }
  }
  fn zero_sized<S: InlineSize>() {
    // Past the inline capacity both constructors box a header: a zero-sized
    // vector has no bytes to spare, whatever its capacity.
    let count = Vec::<(), S>::INLINE_CAPACITY + 3;
    for shared in [false, true] {
      let values = vec![(); count];
      let (base, capacity) = (values.as_ptr(), values.capacity());
      let source = if shared {
        Vec::<(), S>::try_from_shared_vec(values)
      } else {
        Vec::<(), S>::try_from_vec(values)
      }
      .unwrap();
      assert_eq!(placed(&source, base, capacity), Owner::Boxed);
      assert_eq!(expected::<()>(capacity - count), Owner::Boxed);
      assert_eq!((source.as_slice().as_ptr(), source.len()), (base, count));
      let recovered = source.try_into_vec().ok().unwrap();
      assert_eq!(
        (recovered.as_ptr(), recovered.len(), recovered.capacity()),
        (base, count, capacity)
      );
    }
  }
  type ThreeWords = <[u8; 3 * size_of::<usize>()] as crate::AssocInlineSize>::Size;
  type FiveWords = <[u8; 5 * size_of::<usize>()] as crate::AssocInlineSize>::Size;
  // Four and five words adopt through the wide constructor. Three words and
  // the sizes past 128 bytes share the path of the shared constructor.
  fn at_each_size<T>(element: T)
  where
    T: Copy + core::fmt::Debug + PartialEq + Send + Sync,
  {
    for shared in [false, true] {
      check::<T, ThreeWords>(element, shared);
      check::<T, typenum::U0>(element, shared);
      check::<T, crate::DefaultSize>(element, shared);
      check::<T, FiveWords>(element, shared);
      check::<T, typenum::U136>(element, shared);
    }
  }
  const { assert!(size_of::<[usize; 4]>() == size_of::<vector::VecHeader<[usize; 4]>>()) };
  at_each_size(usize::MAX / 3);
  // One spare element of this size holds the header itself.
  at_each_size([usize::MAX / 3; 4]);
  zero_sized::<ThreeWords>();
  zero_sized::<typenum::U0>();
  zero_sized::<crate::DefaultSize>();
  zero_sized::<FiveWords>();
  zero_sized::<typenum::U136>();

  // The zero-budget conversion adopts every allocated vector the same way.
  for (len, spare) in [(0, 1), (0, 4), (2, 0), (2, 1), (2, 4)] {
    let mut values = StdVec::with_capacity(len + spare);
    values.resize(len, 7usize);
    let (base, capacity) = (values.as_ptr(), values.capacity());
    assert_eq!(capacity, len + spare);
    let source = VecN::<usize, 0>::from(values);
    assert_eq!(placed(&source, base, capacity), expected::<usize>(spare));
    assert_eq!((source.as_slice().as_ptr(), source.len()), (base, len));
    let recovered = source.try_into_vec().ok().unwrap();
    assert_eq!(
      (recovered.as_ptr(), recovered.len(), recovered.capacity()),
      (base, len, capacity)
    );
  }
}

#[cfg(feature = "std")]
#[test]
fn concurrent_first_vec_shares_keep_one_owner_and_the_borrowed_window() {
  use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
  use std::sync::Barrier;

  struct Count<'a> {
    drops: &'a AtomicUsize,
    value: u8,
  }
  impl Drop for Count<'_> {
    fn drop(&mut self) {
      self.drops.fetch_add(1, Relaxed);
    }
  }

  fn exercise<S: InlineSize>(spare: usize, trim: bool)
  where
    for<'a> Vec<Count<'a>, S>: Send + Sync,
  {
    let drops = [const { AtomicUsize::new(0) }; 10];
    let mut input = StdVec::with_capacity(10 + spare);
    input.extend(drops.iter().enumerate().map(|(value, drops)| Count {
      drops,
      value: value as u8,
    }));
    let (base, capacity) = (input.as_ptr(), input.capacity());
    let mut source = Vec::<_, S>::try_from_shared_vec(input).ok().unwrap();
    if trim {
      source.advance(1);
      source.truncate(8);
    }
    let (start, len) = if trim { (1, 8) } else { (0, 10) };
    assert_eq!(
      vector::full_len(source.layout.owner()),
      (vector::AVAILABLE && spare == 0 && !trim).then_some(10)
    );
    assert_eq!(
      vector::raw(source.layout.owner()),
      vector::AVAILABLE && spare == 0
    );
    let borrowed = source.as_slice();
    let barrier = Barrier::new(4);
    let peers = std::thread::scope(|threads| {
      let handles: StdVec<_> = (0..4)
        .map(|i| {
          let (source, barrier) = (&source, &barrier);
          threads.spawn(move || {
            barrier.wait();
            match i {
              0 => source.clone(),
              1 => source.slice(2..5),
              2 => {
                let mut dest = Vec::new();
                dest.clone_from(source);
                dest
              }
              _ => source.slice(7..),
            }
          })
        })
        .collect();
      handles
        .into_iter()
        .map(|handle| handle.join().unwrap())
        .collect::<StdVec<_>>()
    });
    let winner = source.layout.owner();
    assert!(!vector::raw(winner));
    assert!(peers.iter().all(|p| p.layout.owner() == winner));
    assert_eq!(borrowed[7].value, (start + 7) as u8);
    assert_eq!(peers[1].as_slice().as_ptr(), base.wrapping_add(start + 2));
    assert_eq!(peers[1].as_slice()[0].value, (start + 2) as u8);
    assert_eq!(peers[3].as_slice().as_ptr(), base.wrapping_add(start + 7));
    assert_eq!(peers[3].len(), len - 7);
    assert_eq!(drops.each_ref().map(|d| d.load(Relaxed)), [0; 10]);
    let source = source.try_into_vec().err().unwrap();
    assert_eq!(source.as_slice().as_ptr(), base.wrapping_add(start));
    assert_eq!(source.len(), len);
    assert_eq!(source.as_slice()[0].value, start as u8);
    drop(peers);
    let result = source.try_into_vec().ok().unwrap();
    assert_eq!(
      (result.as_ptr(), result.len(), result.capacity()),
      (base, len, capacity)
    );
    assert_eq!(result[0].value, start as u8);
    assert_eq!(
      drops.each_ref().map(|d| d.load(Relaxed)),
      core::array::from_fn(|i| usize::from(trim && (i == 0 || i == 9)))
    );
    drop(result);
    assert_eq!(drops.each_ref().map(|d| d.load(Relaxed)), [1; 10]);
  }

  type ThreeWords = <[u8; 3 * size_of::<usize>()] as crate::AssocInlineSize>::Size;
  for spare in [0, 1, 8] {
    exercise::<ThreeWords>(spare, true);
    exercise::<crate::DefaultSize>(spare, true);
    exercise::<typenum::U8192>(spare, true);
  }
  exercise::<ThreeWords>(0, false);
  exercise::<crate::DefaultSize>(0, false);
  exercise::<typenum::U0>(0, false);
}

#[test]
fn shared_clones_retain_one_owner_each_and_release_the_last_reference() {
  use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
  struct Item<'a>(usize, &'a AtomicUsize);
  impl Drop for Item<'_> {
    fn drop(&mut self) {
      self.1.fetch_add(1, Relaxed);
    }
  }
  fn refs<S: InlineSize>(source: &Vec<Item<'_>, S>) -> usize {
    let owner = source.layout.owner();
    assert!(!vector::raw(owner));
    // SAFETY: This test only passes a live, directly owned std::vec::Vec handle.
    unsafe { vector::VecHeader::<Item<'_>>::strong_count(owner) }
  }
  fn check<const BYTES: usize>()
  where
    [u8; BYTES]: crate::AssocInlineSize,
  {
    let drops = AtomicUsize::new(0);
    let len = 32;
    let input: StdVec<_> = (0..len).map(|n| Item(n, &drops)).collect();
    let base = input.as_ptr();
    let mut original = VecN::<_, BYTES>::try_from_shared_vec(input).ok().unwrap();
    assert_eq!(original.as_slice().as_ptr(), base);
    assert_eq!(vector::raw(original.layout.owner()), vector::AVAILABLE);
    assert!(original.is_unique());
    original.advance(10);
    let mut peer = original.clone();
    assert_eq!(refs(&peer), 2);
    assert_eq!(peer.as_slice().as_ptr(), base.wrapping_add(10));
    peer.advance(3);
    assert_eq!(original.as_slice()[0].0, 10);
    let mut last = peer.clone();
    assert_eq!(refs(&last), 3);
    peer.advance(peer.len());
    assert!(peer.as_slice().is_empty());
    drop(original);
    drop(peer);
    assert_eq!(refs(&last), 1);
    assert_eq!(last.as_slice()[0].0, 13);
    let short = last.slice(1..3);
    let nested = short.slice(1..);
    // An empty slice holds no storage, so an advanced window is the empty window that keeps it.
    let mut empty_range = nested.clone();
    empty_range.advance(1);
    assert!(nested.slice(1..).layout.is_inline());
    assert_eq!(short.as_slice().as_ptr(), base.wrapping_add(14));
    assert_eq!(refs(&short), 4);
    drop(short);
    last.advance(last.len());
    let empty = last.clone();
    drop(last);
    assert!(empty.is_empty());
    assert_eq!(refs(&empty), 3);
    drop(empty);
    assert_eq!(nested.as_slice().len(), 1);
    assert_eq!(nested.as_slice()[0].0, 15);
    drop(nested);
    assert_eq!(refs(&empty_range), 1);
    assert!(empty_range.is_empty());
    assert_eq!(empty_range.as_slice().as_ptr(), base.wrapping_add(16));
    assert_eq!(drops.load(Relaxed), 0);
    drop(empty_range);
    assert_eq!(drops.load(Relaxed), len);
  }
  check::<24>();
  check::<32>();
  check::<4104>();
}

// An external handle of four words, or of a wider size up to 32 bytes, keeps
// its tag in the last byte of its last word and nothing else in that word.
fn final_word<T, S: InlineSize>(handle: &Vec<T, S>) -> [u8; size_of::<usize>()] {
  assert!(!handle.layout.is_inline());
  assert!(Layout::<T, S>::COMPACT_EXTERNAL && !Layout::<T, S>::PACKED_LEN);
  let last = S::HANDLE_BYTES / size_of::<usize>() - 1;
  // SAFETY: The word-aligned handle spans this word. Each external constructor
  // of these sizes initializes all of it, and it never holds a pointer.
  unsafe {
    ptr::from_ref(handle)
      .cast::<[u8; size_of::<usize>()]>()
      .add(last)
      .read()
  }
}

fn tag_word(tag: u8) -> [u8; size_of::<usize>()] {
  let mut word = [0; size_of::<usize>()];
  word[size_of::<usize>() - 1] = tag;
  word
}

// Counts the references of the vector header that this handle keeps alive.
fn header_refs<T, S: InlineSize>(handle: &Vec<T, S>) -> usize {
  let owner = handle.layout.owner();
  assert!(owner.addr() & 1 == 0 && !vector::raw(owner));
  // SAFETY: An even owner without a raw marker is this handle's live header.
  unsafe { vector::VecHeader::<T>::strong_count(owner) }
}

#[test]
fn four_word_clones_reproduce_each_word_and_share_one_vector_header() {
  static INPUT: [usize; 6] = [3, 5, 7, 11, 13, 17];

  fn check<S: InlineSize>() {
    // Word-sized elements keep the spare tail aligned for an embedded header.
    // An exact vector holds a raw marker until its first clone, one spare
    // element boxes the header and eight hold it in the allocation.
    for (spare, wide) in [
      (0, false),
      (0, true),
      (1, false),
      (1, true),
      (8, false),
      (8, true),
    ] {
      for trim in [false, true] {
        let mut values = StdVec::with_capacity(INPUT.len() + spare);
        values.extend_from_slice(&INPUT);
        let (base, capacity) = (values.as_ptr(), values.capacity());
        // The spare count selects the owner encoding only at this exact capacity.
        assert_eq!(capacity, INPUT.len() + spare);
        let mut source = if wide {
          Vec::<usize, S>::try_from_vec(values)
        } else {
          Vec::<usize, S>::try_from_shared_vec(values)
        }
        .unwrap();
        let (start, visible) = if trim {
          source.advance(1);
          source.truncate(3);
          (1, &INPUT[1..4])
        } else {
          (0, &INPUT[..])
        };
        assert_eq!(
          vector::raw(source.layout.owner()),
          vector::AVAILABLE && spare == 0
        );
        assert_eq!(final_word(&source), tag_word(EXTERNAL));
        let first = source.clone();
        assert_eq!(header_refs(&source), 2);
        let second = first.clone();
        assert_eq!(header_refs(&source), 3);
        let owner = source.layout.owner();
        for peer in [&source, &first, &second] {
          assert_eq!(peer.layout.owner(), owner);
          assert_eq!(peer.layout.tag.get(), EXTERNAL);
          assert_eq!(final_word(peer), tag_word(EXTERNAL));
          assert_eq!(peer.layout.data(), base.wrapping_add(start).cast());
          assert_eq!(peer.as_slice(), visible);
        }
        drop(source);
        drop(first);
        assert_eq!(header_refs(&second), 1);
        assert!(second.is_unique());
        assert_eq!(final_word(&second), tag_word(EXTERNAL));
        assert_eq!(second.as_slice(), visible);
        let mut recovered = second.try_into_vec().ok().unwrap();
        assert_eq!((recovered.as_ptr(), recovered.capacity()), (base, capacity));
        assert_eq!(recovered, visible);
        // The pointer the clones carried still spans the original allocation.
        recovered.resize(capacity, 19);
        assert_eq!(recovered.as_ptr(), base);
      }
    }
  }
  check::<typenum::U0>();
  check::<crate::DefaultSize>();
  check::<typenum::U32>();
}

#[test]
fn the_rebuilt_and_the_copied_four_word_clone_are_the_same_four_words() {
  static INPUT: [usize; 6] = [3, 5, 7, 11, 13, 17];

  // The data word, the owner word, the length and the bytes of the final word.
  fn words<T, S: InlineSize>(
    handle: &Vec<T, S>,
  ) -> (*const (), *const (), usize, [u8; size_of::<usize>()]) {
    assert_eq!(S::HANDLE_BYTES, 4 * size_of::<usize>());
    assert!(!handle.layout.is_inline());
    let word = ptr::from_ref(handle);
    // SAFETY: An external handle initializes its data and length words, and
    // neither changes through a shared reference.
    let (data, len) = unsafe {
      (
        word.cast::<*const ()>().read(),
        word.cast::<usize>().add(2).read(),
      )
    };
    (data, handle.layout.owner(), len, final_word(handle))
  }
  // Each target's clone uses one of the two constructions. Both run here, on
  // a source that holds the vector header they serve.
  fn compare<T, S: InlineSize>(source: &Vec<T, S>) {
    let held = header_refs(source);
    let owner = source.layout.owner();
    // SAFETY: A clone retains the header once for the handle it builds. Each
    // construction gets its own reference here and releases it when dropped.
    let (rebuilt, copied) = unsafe {
      vector::VecHeader::<T>::retain(owner);
      vector::VecHeader::<T>::retain(owner);
      (
        source.rebuild_retained_descriptor(owner),
        source.copy_retained_words(owner),
      )
    };
    assert_eq!(words(&rebuilt), words(&copied));
    assert_eq!(words(&rebuilt), words(source));
    assert_eq!(header_refs(source), held + 2);
    drop(rebuilt);
    drop(copied);
    assert_eq!(header_refs(source), held);
  }
  fn check<S: InlineSize>() {
    for (spare, wide) in [
      (0, false),
      (0, true),
      (1, false),
      (1, true),
      (8, false),
      (8, true),
    ] {
      for trim in [false, true] {
        let mut values = StdVec::with_capacity(INPUT.len() + spare);
        values.extend_from_slice(&INPUT);
        // The spare count selects the owner encoding only at this exact capacity.
        assert_eq!(values.capacity(), INPUT.len() + spare);
        let mut source = if wide {
          Vec::<usize, S>::try_from_vec(values)
        } else {
          Vec::<usize, S>::try_from_shared_vec(values)
        }
        .unwrap();
        if trim {
          source.advance(1);
          source.truncate(3);
        }
        // The first clone turns a raw marker or raw geometry into a header.
        let peer = source.clone();
        compare(&source);
        compare(&peer);
        // A window that ran out of elements keeps its descriptor.
        let mut end = peer.clone();
        end.advance(end.len());
        compare(&end);
      }
    }
    // The data word of a zero-sized vector window is null, then a slot index.
    let mut slots = Vec::<(), S>::try_from_shared_vec(vec![(); 6]).unwrap();
    compare(&slots);
    slots.advance(1);
    slots.truncate(3);
    compare(&slots);
  }
  check::<typenum::U0>();
  check::<crate::DefaultSize>();
}

#[test]
fn the_last_four_word_clone_of_a_vector_releases_each_element_once() {
  use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
  struct Count<'a>(&'a AtomicUsize);
  impl Drop for Count<'_> {
    fn drop(&mut self) {
      self.0.fetch_add(1, Relaxed);
    }
  }
  fn check<S: InlineSize>() {
    for (spare, trim) in [
      (0, false),
      (0, true),
      (1, false),
      (1, true),
      (8, false),
      (8, true),
    ] {
      let drops = [const { AtomicUsize::new(0) }; 6];
      let mut values = StdVec::with_capacity(drops.len() + spare);
      values.extend(drops.iter().map(Count));
      let base = values.as_ptr();
      // The spare count selects the owner encoding only at this exact capacity.
      assert_eq!(values.capacity(), drops.len() + spare);
      let mut source = Vec::<_, S>::try_from_shared_vec(values).ok().unwrap();
      if trim {
        source.advance(1);
        source.truncate(3);
      }
      let first = source.clone();
      let second = first.clone();
      // A window that ran out of elements still owns a reference.
      let mut end = second.clone();
      end.advance(end.len());
      let empty = end.clone();
      assert_eq!(header_refs(&empty), 5);
      drop(source);
      drop(first);
      drop(end);
      assert_eq!(header_refs(&second), 2);
      assert_eq!(second.layout.tag.get(), EXTERNAL);
      assert_eq!(
        second.as_slice().as_ptr(),
        base.wrapping_add(usize::from(trim))
      );
      drop(second);
      assert!(empty.is_empty() && empty.is_unique());
      assert_eq!(empty.layout.tag.get(), EXTERNAL);
      assert_eq!(drops.each_ref().map(|d| d.load(Relaxed)), [0; 6]);
      drop(empty);
      assert_eq!(drops.each_ref().map(|d| d.load(Relaxed)), [1; 6]);
    }
  }
  check::<typenum::U0>();
  check::<crate::DefaultSize>();
  check::<typenum::U32>();
}

#[test]
fn a_four_word_clone_that_loses_the_first_promotion_retains_the_published_header() {
  fn check<S: InlineSize>() {
    for trim in [false, true] {
      let values = StdVec::from(*b"abcdef");
      let (base, capacity) = (values.as_ptr(), values.capacity());
      let mut source = Vec::<u8, S>::try_from_shared_vec(values).unwrap();
      let (start, visible) = if trim {
        source.advance(1);
        source.truncate(3);
        (1, &b"bcd"[..])
      } else {
        (0, &b"abcdef"[..])
      };
      let unshared = source.layout.owner();
      assert_eq!(vector::raw(unshared), vector::AVAILABLE);
      if !vector::AVAILABLE {
        // Without raw owners there is no first promotion to lose.
        return;
      }
      let winner = source.clone();
      let published = source.layout.owner();
      assert!(!vector::raw(published));
      // SAFETY: This resumes a clone that loaded the raw owner before the
      // winner published its header, as a concurrent clone can.
      let loser = unsafe { source.clone_tagged_owner(unshared) };
      assert_eq!(source.layout.owner(), published);
      assert_eq!(header_refs(&source), 3);
      for peer in [&winner, &loser] {
        assert_eq!(peer.layout.owner(), published);
        assert_eq!(peer.layout.tag.get(), EXTERNAL);
        assert_eq!(final_word(peer), tag_word(EXTERNAL));
        assert_eq!(peer.as_slice().as_ptr(), base.wrapping_add(start));
        assert_eq!(peer.as_slice(), visible);
      }
      drop(source);
      drop(winner);
      assert_eq!(header_refs(&loser), 1);
      let recovered = loser.try_into_vec().ok().unwrap();
      assert_eq!((recovered.as_ptr(), recovered.capacity()), (base, capacity));
      assert_eq!(recovered, visible);
    }
  }
  check::<typenum::U0>();
  check::<crate::DefaultSize>();
  check::<typenum::U32>();
}

#[cfg(feature = "std")]
#[test]
fn concurrent_first_clones_of_a_four_word_vector_share_one_published_header() {
  use std::sync::Barrier;
  static INPUT: [usize; 6] = [3, 5, 7, 11, 13, 17];

  fn exercise<S: InlineSize>(trim: bool)
  where
    Vec<usize, S>: Send + Sync,
  {
    let values = StdVec::from(INPUT);
    let (base, capacity) = (values.as_ptr(), values.capacity());
    let mut source = Vec::<usize, S>::try_from_shared_vec(values).unwrap();
    let (start, visible) = if trim {
      source.advance(1);
      source.truncate(3);
      (1, &INPUT[1..4])
    } else {
      (0, &INPUT[..])
    };
    assert_eq!(vector::raw(source.layout.owner()), vector::AVAILABLE);
    let barrier = Barrier::new(4);
    let mut peers = std::thread::scope(|threads| {
      let handles: StdVec<_> = (0..4)
        .map(|_| {
          let (source, barrier) = (&source, &barrier);
          threads.spawn(move || {
            barrier.wait();
            source.clone()
          })
        })
        .collect();
      handles
        .into_iter()
        .map(|handle| handle.join().unwrap())
        .collect::<StdVec<_>>()
    });
    let winner = source.layout.owner();
    assert_eq!(header_refs(&source), 5);
    for peer in &peers {
      assert_eq!(peer.layout.owner(), winner);
      assert_eq!(peer.layout.tag.get(), EXTERNAL);
      assert_eq!(final_word(peer), tag_word(EXTERNAL));
      assert_eq!(peer.as_slice().as_ptr(), base.wrapping_add(start));
      assert_eq!(peer.as_slice(), visible);
    }
    drop(source);
    let last = peers.pop().unwrap();
    drop(peers);
    assert_eq!(header_refs(&last), 1);
    let recovered = last.try_into_vec().ok().unwrap();
    assert_eq!((recovered.as_ptr(), recovered.capacity()), (base, capacity));
    assert_eq!(recovered, visible);
  }
  for trim in [false, true] {
    exercise::<typenum::U0>(trim);
    exercise::<crate::DefaultSize>(trim);
    exercise::<typenum::U32>(trim);
  }
}

#[test]
fn four_word_clones_of_other_owners_copy_the_descriptor_and_hold_one_reference() {
  use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
  static DATA: &[u8] = b"static window";

  fn check<S: InlineSize>() {
    // A frozen window is unique again once its clone is gone.
    let mut values = StdVec::with_capacity(8);
    values.extend_from_slice(b"abcdef");
    let (base, capacity) = (values.as_ptr(), values.capacity());
    let mutable = VecMut::<u8, S>::try_from_vec(values).ok().unwrap();
    let mut frozen = mutable.try_freeze_shared().ok().unwrap();
    frozen.advance(1);
    assert!(frozen.is_unique());
    let peer = frozen.clone();
    assert!(!frozen.is_unique() && !peer.is_unique());
    assert_eq!(peer.layout.owner(), frozen.layout.owner());
    assert_eq!(final_word(&peer), tag_word(EXTERNAL));
    assert_eq!(peer.as_slice().as_ptr(), base.wrapping_add(1));
    drop(frozen);
    assert!(peer.is_unique());
    assert_eq!(peer.as_slice(), b"bcdef");
    let recovered = peer.try_into_vec().ok().unwrap();
    assert_eq!((recovered.as_ptr(), recovered.capacity()), (base, capacity));

    // An opaque owner is dropped with its last clone.
    let drops = Arc::new(AtomicUsize::new(0));
    let mut opaque = Vec::<u8, S>::try_from_owner(ArrayOwner::new(&drops))
      .ok()
      .unwrap();
    let base = opaque.as_slice().as_ptr();
    opaque.advance(7);
    let peer = opaque.clone();
    assert_eq!(peer.layout.owner(), opaque.layout.owner());
    assert_eq!(final_word(&peer), tag_word(EXTERNAL));
    drop(opaque);
    assert_eq!(drops.load(Relaxed), 0);
    assert_eq!(peer.as_slice().as_ptr(), base.wrapping_add(7));
    assert_eq!(peer.as_slice(), b"owner");
    drop(peer);
    assert_eq!(drops.load(Relaxed), 1);

    // A static window has no owner to retain.
    let mut borrowed = Vec::<u8, S>::try_from_static(DATA).unwrap();
    borrowed.advance(7);
    let peer = borrowed.clone();
    assert_eq!(peer.layout.owner(), STATIC_OWNER);
    assert_eq!(final_word(&peer), tag_word(COMPACT_STATIC.get()));
    assert_eq!(peer.as_slice().as_ptr(), DATA[7..].as_ptr());
    assert_eq!(peer.as_slice(), b"window");

    // The data word of a zero-sized vector window is a slot index.
    let mut slots = Vec::<(), S>::try_from_shared_vec(vec![(); 6]).unwrap();
    slots.advance(1);
    slots.truncate(3);
    let peer = slots.clone();
    assert_eq!(header_refs(&slots), 2);
    assert_eq!(peer.layout.data().addr(), 1);
    assert_eq!(final_word(&peer), tag_word(EXTERNAL));
    assert_eq!(peer.as_slice().as_ptr(), slots.as_slice().as_ptr());
    drop(slots);
    assert_eq!(peer.try_into_vec().ok().unwrap().len(), 3);
  }
  check::<typenum::U0>();
  check::<crate::DefaultSize>();
  check::<typenum::U32>();
}

#[test]
fn a_packed_clone_of_a_long_owned_window_retains_its_header() {
  // A three-word handle shares its tag byte with the top of its length. An
  // owned window this long has a tag above EXTERNAL, and its clone must still
  // retain the header: a zero-sized window reads its pointer from it.
  type Packed = VecN<(), { 3 * size_of::<usize>() }>;
  let len = 1usize << super::super::TAG_SHIFT;
  for keep_clone in [false, true] {
    let source = Packed::try_from_shared_vec(vec![(); len]).unwrap();
    assert_eq!(source.layout.tag.get(), EXTERNAL | 1);
    assert_eq!(header_refs(&source), 1);
    let base = source.as_slice().as_ptr();
    let peer = source.clone();
    assert_eq!(peer.layout.tag.get(), EXTERNAL | 1);
    assert_eq!(peer.layout.owner(), source.layout.owner());
    assert_eq!(header_refs(&source), 2);
    let kept = if keep_clone {
      drop(source);
      peer
    } else {
      drop(peer);
      source
    };
    assert_eq!(header_refs(&kept), 1);
    assert!(kept.is_unique());
    assert_eq!((kept.as_slice().as_ptr(), kept.len()), (base, len));
    assert_eq!(kept.try_into_vec().ok().unwrap().len(), len);
  }
}

#[test]
fn clone_from_preserves_windows_across_storage_kinds() {
  static DATA: &[u8] = b"static window";

  fn check<const BYTES: usize>()
  where
    [u8; BYTES]: crate::AssocInlineSize,
  {
    let mut inline = VecN::<u8, BYTES>::try_inline_from_slice(b"inline").unwrap();
    inline.advance(1);
    let mut borrowed = VecN::<u8, BYTES>::try_from_static(DATA).unwrap();
    borrowed.advance(2);

    let mut destination = inline.clone();
    destination.clone_from(&borrowed);
    assert_eq!(destination.as_slice(), &DATA[2..]);
    assert_eq!(destination.as_slice().as_ptr(), DATA[2..].as_ptr());
    destination.advance(1);
    assert_eq!(borrowed.as_slice(), &DATA[2..]);
    destination.clone_from(&inline);
    assert_eq!(destination.as_slice(), b"nline");
    destination.advance(1);
    assert_eq!(inline.as_slice(), b"nline");

    let len = VecN::<u8, BYTES>::INLINE_CAPACITY + 4;
    let values = vec![7; len];
    let base = values.as_ptr();
    let mut shared = VecN::<u8, BYTES>::try_from_vec(values).unwrap();
    shared.advance(2);
    let old_values = vec![9; len];
    let mut destination = VecN::<u8, BYTES>::try_from_vec(old_values).unwrap();
    destination.clone_from(&shared);
    assert_eq!(destination.len(), len - 2);
    assert!(destination.as_slice().iter().all(|&value| value == 7));
    assert_eq!(destination.as_slice().as_ptr(), base.wrapping_add(2));

    let mut peer = shared.clone();
    peer.advance(1);
    destination.clone_from(&peer);
    drop(shared);
    drop(peer);
    assert_eq!(destination.len(), len - 3);
    assert!(destination.as_slice().iter().all(|&value| value == 7));
    assert_eq!(destination.as_slice().as_ptr(), base.wrapping_add(3));

    destination.clone_from(&borrowed);
    assert_eq!(destination.as_slice(), &DATA[2..]);
    assert_eq!(destination.as_slice().as_ptr(), DATA[2..].as_ptr());
  }

  let mut tiny = VecN::<u8, 8>::try_inline_from_slice(b"old").unwrap();
  let tiny_source = VecN::<u8, 8>::try_inline_from_slice(b"new").unwrap();
  tiny.clone_from(&tiny_source);
  assert_eq!(tiny.as_slice(), b"new");

  check::<24>();
  check::<32>();
  check::<64>();
  check::<128>();
  check::<4096>();
}

#[test]
fn clone_from_releases_the_old_owner_and_keeps_the_new_owner_live() {
  use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
  fn check<const BYTES: usize>()
  where
    [u8; BYTES]: crate::AssocInlineSize,
  {
    let old = Arc::new(AtomicUsize::new(0));
    let new = Arc::new(AtomicUsize::new(0));
    let mut destination = VecN::<u8, BYTES>::try_from_owner(ArrayOwner::new(&old))
      .ok()
      .unwrap();
    let mut source = VecN::<u8, BYTES>::try_from_owner(ArrayOwner::new(&new))
      .ok()
      .unwrap();
    source.advance(2);
    destination.clone_from(&source);
    assert_eq!(old.load(Relaxed), 1);
    assert_eq!(new.load(Relaxed), 0);
    assert_eq!(destination.as_slice().as_ptr(), source.as_slice().as_ptr());
    let mut peer = source.clone();
    peer.advance(1);
    destination.clone_from(&peer);
    drop(source);
    drop(peer);
    assert_eq!(new.load(Relaxed), 0);
    assert_eq!(destination.as_slice(), b"tom owner");
    drop(destination);
    assert_eq!(new.load(Relaxed), 1);
  }

  check::<24>();
  check::<32>();
  check::<64>();
  check::<128>();
  check::<4096>();
}

#[cfg(feature = "std")]
#[test]
fn wide_clone_from_keeps_the_new_owner_when_the_old_owner_panics() {
  struct PanicsOnDrop;
  impl AsRef<[u8]> for PanicsOnDrop {
    fn as_ref(&self) -> &[u8] {
      b"old"
    }
  }
  impl Drop for PanicsOnDrop {
    fn drop(&mut self) {
      panic!("intentional owner destructor panic");
    }
  }

  let mut destination = VecN::<u8, 128>::try_from_owner(PanicsOnDrop).ok().unwrap();
  let values = vec![1, 2, 3];
  let base = values.as_ptr();
  let source = VecN::<u8, 128>::try_from_vec(values).unwrap();
  assert!(
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      destination.clone_from(&source);
    }))
    .is_err()
  );
  drop(source);
  let recovered = destination.try_into_vec().ok().unwrap();
  assert_eq!(recovered.as_ptr(), base);
  assert_eq!(recovered, [1, 2, 3]);
}

#[test]
fn shared_storage_supports_overaligned_elements_and_zero_sized_windows() {
  #[repr(align(64))]
  #[derive(Clone, Copy, Debug)]
  struct Aligned(u8);
  let aligned = Vec::<Aligned>::try_from_vec(vec![Aligned(17)]).unwrap();
  assert!(aligned.as_slice().as_ptr().is_aligned());
  assert_eq!(aligned.clone().as_slice()[0].0, 17);

  let max = isize::MAX as usize;
  let mut zsts = Vec::<()>::try_from_vec(vec![(); max]).ok().unwrap();
  assert_eq!(zsts.as_slice().len(), max);
  let short = zsts.slice(max - 2..);
  assert_ne!(short.layout.tag, COMPACT_STATIC);
  zsts.advance(max - 1);
  assert_ne!(zsts.layout.tag, COMPACT_STATIC);
  let last = zsts.clone();
  zsts.advance(1);
  assert_eq!(last.as_slice(), &[()]);
  assert!(zsts.as_slice().is_empty());
  drop(zsts);
  assert_eq!(short.as_slice(), &[(), ()]);
  let too_long = Vec::<()>::try_from_vec(vec![(); max + 1])
    .err()
    .unwrap()
    .into_value();
  assert_eq!(too_long.len(), max + 1);
}

#[test]
fn zero_sized_frozen_windows_recover_logical_slots_and_rejoin() {
  let mut head = crate::VecMutN::<_, 0>::from(vec![(); 6]);
  let tail = head.split_off(4);
  let mut frozen = head.freeze();
  frozen.advance(2);
  let mut head = frozen.try_into_mut().ok().unwrap();
  assert_eq!((head.len(), head.capacity()), (2, 2));
  head.try_unsplit(tail).ok().unwrap();
  assert_eq!(head.len(), 4);

  use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
  static DROPS: AtomicUsize = AtomicUsize::new(0);
  #[repr(align(64))]
  struct Count;
  impl Drop for Count {
    fn drop(&mut self) {
      DROPS.fetch_add(1, Relaxed);
    }
  }
  let values: StdVec<Count> = (0..6).map(|_| Count).collect();
  let base = values.as_ptr();
  let mut head = crate::VecMutN::<_, 0>::from(values);
  let tail = head.split_off(4);
  let whole = head.freeze();
  let mut nested = whole.slice(1..).slice(..3);
  nested.advance(1);
  assert_eq!(nested.clone().as_slice().as_ptr(), base);
  drop(whole);
  let mut head = nested.try_into_mut().ok().unwrap();
  assert_eq!((head.len(), head.capacity()), (2, 2));
  head.try_unsplit(tail).ok().unwrap();
  assert_eq!(DROPS.load(Relaxed), 0);
  let visible = head.into_vec();
  assert_eq!(visible.len(), 4);
  assert_eq!(DROPS.load(Relaxed), 2);
  drop(visible);
  assert_eq!(DROPS.load(Relaxed), 6);
}

#[test]
fn zero_sized_vector_recovers_large_offsets_and_read_only_owners_keep_their_pointer() {
  let max = isize::MAX as usize;
  let original = VecN::<(), 0>::try_from_shared_vec(vec![(); max]).unwrap();
  let base = original.as_slice().as_ptr();
  let mut last = original.slice(max - 4..).slice(1..);
  last.advance(1);
  assert_eq!(last.as_slice().as_ptr(), base);
  drop(original);
  let last = last.try_into_mut().ok().unwrap();
  assert_eq!((last.len(), last.capacity()), (2, usize::MAX - (max - 2)));

  #[repr(align(64))]
  struct Aligned;
  #[repr(C)]
  struct Holder {
    slots: [Aligned; 5],
    byte: u8,
  }
  impl AsRef<[Aligned]> for Holder {
    fn as_ref(&self) -> &[Aligned] {
      &self.slots
    }
  }
  static STATIC: Holder = Holder {
    slots: [const { Aligned }; 5],
    byte: 7,
  };
  let borrowed = Vec::from_static(&STATIC.slots);
  assert_eq!(borrowed.as_slice().as_ptr(), STATIC.slots.as_ptr());
  let opaque = Vec::from_owner(Holder {
    slots: [const { Aligned }; 5],
    byte: 3,
  });
  for original in [borrowed, opaque] {
    let base = original.as_slice().as_ptr();
    assert!(base.is_aligned());
    let mut tail = original.slice(1..4);
    tail.advance(2);
    assert_eq!(tail.as_slice().as_ptr(), base);
    assert_eq!(tail.len(), 1);
    assert!(tail.try_into_mut().is_err());
  }
}

#[test]
fn unique_vector_extraction_preserves_allocation_and_drops_only_hidden_elements() {
  use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
  struct Count<'a>(&'a AtomicUsize);
  impl Drop for Count<'_> {
    fn drop(&mut self) {
      self.0.fetch_add(1, Relaxed);
    }
  }
  fn check<const BYTES: usize>()
  where
    [u8; BYTES]: crate::AssocInlineSize,
  {
    let drops = [const { AtomicUsize::new(0) }; 5];
    let mut values = StdVec::with_capacity(12);
    values.extend(drops.iter().map(Count));
    let (base, capacity) = (values.as_ptr(), values.capacity());
    let original = VecN::<_, BYTES>::try_from_shared_vec(values).ok().unwrap();
    let middle = original.slice(1..4);
    assert_eq!(middle.as_slice().as_ptr(), base.wrapping_add(1));
    assert!(!middle.is_unique());
    let middle = middle.try_into_mut().err().unwrap();
    let middle = middle.try_into_vec().err().unwrap();
    drop(original);
    assert!(middle.is_unique());
    let values = middle.try_into_vec().ok().unwrap();
    assert_eq!(
      (values.as_ptr(), values.len(), values.capacity()),
      (base, 3, capacity)
    );
    assert_eq!(drops.each_ref().map(|n| n.load(Relaxed)), [1, 0, 0, 0, 1]);
    drop(values);
    assert_eq!(drops.each_ref().map(|n| n.load(Relaxed)), [1; 5]);
  }
  check::<0>();
  check::<{ 3 * size_of::<usize>() }>();
}

#[test]
fn static_and_shared_copy_fallbacks_and_unique_mutable_window() {
  let borrowed = Vec::<u8>::from_static(b"static");
  assert!(!borrowed.is_unique());
  assert!(borrowed.clone().try_into_mut().is_err());
  assert!(borrowed.clone().try_into_vec().is_err());
  assert_eq!(borrowed.slice(1..4).into_mut().as_slice(), b"tat");
  assert_eq!(borrowed.slice(2..5).into_vec(), b"ati");

  let input: StdVec<u8> = (0..64).collect();
  let base = input.as_ptr();
  let mut original = VecN::<_, 0>::from(input);
  original.advance(4);
  let mut window = original.slice(2..6);
  assert_eq!(window.clone().into_vec(), [6, 7, 8, 9]);
  let mut copy = original.clone().into_mut();
  copy.as_mut_slice()[2] = 70;
  assert_eq!(window.as_slice()[0], 6);
  drop(original);
  window.advance(1);
  let mut unique = window.try_into_mut().ok().unwrap();
  assert_eq!(unique.as_slice().as_ptr(), base.wrapping_add(7));
  unique.as_mut_slice()[0] = 17;
  assert_eq!(unique.into_vec(), [17, 8, 9]);
}

#[test]
fn a_frozen_window_thaws_without_copying_while_its_mutable_sibling_is_live() {
  struct Item<'a>(&'a str);
  let local = std::string::String::from("scoped");
  let mut input = StdVec::with_capacity(8);
  input.extend([Item("prefix"), Item(&local), Item("right")]);
  let base = input.as_ptr();
  let mut left = crate::VecMutN::<_, 0>::from(input);
  let mut right = left.split_off(2);
  let frozen = left.freeze();
  let mut tail = frozen.slice(1..);
  assert!(!tail.is_unique());
  tail = tail.try_into_mut().err().unwrap();
  drop(frozen);
  let mut thawed = tail.try_into_mut().ok().unwrap();
  assert_eq!(thawed.as_slice().as_ptr(), base.wrapping_add(1));
  assert_eq!(thawed.as_slice()[0].0, "scoped");
  right.as_mut_slice()[0] = Item("separate");
  thawed.as_mut_slice()[0] = Item("mine");
  let moved = thawed.freeze().try_into_vec().ok().unwrap();
  assert_eq!(moved.len(), 1);
  assert_eq!(moved[0].0, "mine");
  assert_eq!(right.as_slice()[0].0, "separate");
}

#[test]
fn frozen_windows_can_shorten_element_lifetimes_before_recovering_ownership() {
  use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
  struct Count<'a>(&'a AtomicUsize);
  impl Drop for Count<'_> {
    fn drop(&mut self) {
      self.0.fetch_add(1, Relaxed);
    }
  }
  static ORIGINAL_DROPS: AtomicUsize = AtomicUsize::new(0);

  fn freeze_static() -> VecN<Count<'static>, 0> {
    crate::VecMutN::<_, 0>::from(vec![Count(&ORIGINAL_DROPS)]).freeze()
  }
  fn shorten<'a>(frozen: VecN<Count<'static>, 0>, _: &'a AtomicUsize) -> VecN<Count<'a>, 0> {
    frozen
  }

  let frozen_for_mut = freeze_static();
  let frozen_for_vec = freeze_static();
  let local_drops = AtomicUsize::new(0);
  let mut window = shorten(frozen_for_mut, &local_drops)
    .try_into_mut()
    .ok()
    .unwrap();
  window.as_mut_slice()[0] = Count(&local_drops);
  let mut vec = shorten(frozen_for_vec, &local_drops)
    .try_into_vec()
    .ok()
    .unwrap();
  vec[0] = Count(&local_drops);
  assert_eq!(ORIGINAL_DROPS.load(Relaxed), 2);
  assert_eq!(local_drops.load(Relaxed), 0);
  drop(window);
  drop(vec);
  assert_eq!(local_drops.load(Relaxed), 2);
}

#[cfg(feature = "std")]
#[test]
fn opaque_owner_cleans_up_a_panicking_projection_and_cross_thread_final_drop() {
  use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
  struct Panics(ArrayOwner);
  impl AsRef<[u8]> for Panics {
    fn as_ref(&self) -> &[u8] {
      let _ = self.0.as_ref();
      panic!("intentional projection panic");
    }
  }
  let drops = Arc::new(AtomicUsize::new(0));
  let owner = Panics(ArrayOwner::new(&drops));
  assert!(
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Vec::from_owner(owner))).is_err()
  );
  assert_eq!(drops.load(Relaxed), 1);
  let vector = Vec::from_owner(ArrayOwner::new(&drops));
  let tail = vector.slice(7..);
  drop(vector);
  std::thread::spawn(move || {
    assert_eq!(tail.clone().as_slice(), b"owner");
    assert!(tail.try_into_mut().is_err());
  })
  .join()
  .unwrap();
  assert_eq!(drops.load(Relaxed), 2);
}

#[cfg(feature = "std")]
#[test]
fn panic_during_extraction_releases_each_element_once() {
  use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
  struct Count<'a> {
    drops: &'a AtomicUsize,
    panic: bool,
  }
  impl Drop for Count<'_> {
    fn drop(&mut self) {
      self.drops.fetch_add(1, Relaxed);
      assert!(!self.panic, "intentional element destructor panic");
    }
  }
  for (panic_at, share, spare) in [
    (0, false, 0),
    (3, false, 0),
    (0, true, 0),
    (3, true, 0),
    (0, true, 1),
    (3, true, 1),
    (0, true, 8),
    (3, true, 8),
  ] {
    let drops = [const { AtomicUsize::new(0) }; 4];
    let mut values = StdVec::with_capacity(drops.len() + spare);
    values.extend(drops.iter().enumerate().map(|(i, drops)| Count {
      drops,
      panic: i == panic_at,
    }));
    let mut original = VecN::<_, 0>::from(values);
    let middle = if share {
      let middle = original.slice(1..3);
      drop(original);
      middle
    } else {
      original.advance(1);
      original.truncate(2);
      original
    };
    let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| middle.try_into_vec()));
    assert!(failure.is_err());
    assert_eq!(drops.each_ref().map(|n| n.load(Relaxed)), [1; 4]);
  }
}

#[cfg(feature = "std")]
#[test]
fn shared_windows_can_cross_threads_and_reject_invalid_advances() {
  let number = 42;
  let original = Vec::<&i32>::try_from_vec(vec![&number; 64]).unwrap();
  let mut peer = original.clone();
  std::thread::scope(|scope| {
    let borrowed = &original;
    let worker = scope.spawn(move || {
      peer.advance(3);
      assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| peer.advance(62))).is_err());
      assert_eq!(peer.len(), 61);
      assert!(ptr::eq(peer.as_slice()[0], borrowed.as_slice()[0]));
      assert_eq!(borrowed.len(), 64);
      peer
    });
    let returned = worker.join().unwrap();
    assert_eq!(*returned.as_slice()[0], 42);
    assert!(ptr::eq(returned.as_slice()[0], &number));
  });
}

// The bytes 0 to 63, for the windows that move into the default budget.
static BYTES: [u8; 64] = {
  let mut values = [0; 64];
  let mut i = 0;
  while i < values.len() {
    values[i] = i as u8;
    i += 1;
  }
  values
};

// The budget of a handle of `N` bytes.
type Budget<const N: usize> = <[u8; N] as crate::AssocInlineSize>::Size;

// Runs `$check` at the budgets of three words or more other than the default: the packed three
// words, the zero budget, a sparse budget and a wide one, and on 32-bit targets the compact
// budgets of five to eight words, which 64-bit targets do not have.
macro_rules! wide_budgets {
  ($check:ident) => {{
    $check::<Budget<{ 3 * size_of::<usize>() }>>();
    $check::<typenum::U0>();
    $check::<Budget<40>>();
    $check::<Budget<136>>();
    #[cfg(target_pointer_width = "32")]
    {
      $check::<Budget<20>>();
      $check::<Budget<32>>();
    }
  }};
}

// A frame split from a window of another budget is a default-budget handle with the same data
// word, owner word and length, and the reference that this budget's own split took for it. The
// last handle of each storage releases it once, and recovers a vector's original allocation.
#[test]
fn split_windows_move_into_the_default_budget_with_their_owner() {
  fn statics<S: InlineSize>() {
    let mut source = Vec::<u8, S>::try_from_static(&BYTES).unwrap();
    let frame = source.split_to_default(40).unwrap();
    assert_eq!(
      (frame.as_slice().as_ptr(), frame.len()),
      (BYTES.as_ptr(), 40)
    );
    assert_eq!(frame.layout.owner(), STATIC_OWNER);
    assert_eq!(final_word(&frame), tag_word(COMPACT_STATIC.get()));
    assert_eq!(source.as_slice(), &BYTES[40..]);
    assert_eq!(source.as_slice().as_ptr(), BYTES.as_ptr().wrapping_add(40));
    let rest = source.split_to_default(source.len()).unwrap();
    assert!(source.layout.is_inline());
    assert!(!rest.is_unique());
    let rest = rest.try_into_mut().err().unwrap();
    let rest = rest.try_into_vec().err().unwrap();
    assert_eq!(rest.as_slice(), &BYTES[40..]);
  }

  fn headers<S: InlineSize>() {
    // Room for the header in the tail, and one spare byte, which boxes it.
    for spare in [64, 1] {
      for frame_first in [false, true] {
        let mut values = StdVec::with_capacity(64 + spare);
        values.extend_from_slice(&BYTES);
        let (base, capacity) = (values.as_ptr(), values.capacity());
        let mut source = Vec::<u8, S>::try_from_shared_vec(values).unwrap();
        assert_eq!(header_refs(&source), 1);
        let frame = source.split_to_default(40).unwrap();
        assert_eq!(frame.layout.owner(), source.layout.owner());
        assert_eq!((header_refs(&frame), header_refs(&source)), (2, 2));
        assert_eq!(frame.as_slice().as_ptr(), base);
        assert_eq!(frame.as_slice(), &BYTES[..40]);
        assert_eq!(final_word(&frame), tag_word(EXTERNAL));
        if frame_first {
          drop(frame);
          assert_eq!(header_refs(&source), 1);
          let rest = source.try_into_vec().ok().unwrap();
          assert_eq!((rest.as_ptr(), rest.capacity()), (base, capacity));
          assert_eq!(rest, &BYTES[40..]);
        } else {
          drop(source);
          assert_eq!(header_refs(&frame), 1);
          assert!(frame.is_unique());
          let head = frame.try_into_vec().ok().unwrap();
          assert_eq!((head.as_ptr(), head.capacity()), (base, capacity));
          assert_eq!(head, &BYTES[..40]);
        }
      }
    }
  }

  fn raws<S: InlineSize>() {
    for trim in [false, true] {
      let values = BYTES.to_vec();
      assert_eq!(values.capacity(), values.len());
      let base = values.as_ptr();
      let mut source = Vec::<u8, S>::try_from_shared_vec(values).unwrap();
      let start = if trim {
        source.advance(3);
        source.truncate(57);
        3
      } else {
        0
      };
      assert!(vector::raw(source.layout.owner()));
      let frame = source.split_to_default(20).unwrap();
      // The split promotes the raw vector to a header, as this budget's clone does.
      assert!(!vector::raw(source.layout.owner()));
      assert_eq!(frame.layout.owner(), source.layout.owner());
      assert_eq!(header_refs(&frame), 2);
      assert_eq!(frame.as_slice().as_ptr(), base.wrapping_add(start));
      assert_eq!(frame.as_slice(), &BYTES[start..start + 20]);
      drop(source);
      let head = frame.try_into_vec().ok().unwrap();
      assert_eq!((head.as_ptr(), head.capacity()), (base, 64));
      assert_eq!(head, &BYTES[start..start + 20]);
    }
  }

  fn opaques<S: InlineSize>() {
    use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let drops = Arc::new(AtomicUsize::new(0));
    let mut source = Vec::<u8, S>::try_from_owner(ArrayOwner::new(&drops))
      .ok()
      .unwrap();
    let frame = source.split_to_default(6).unwrap();
    assert_eq!(frame.as_slice(), b"custom");
    assert_eq!(source.as_slice(), b" owner");
    assert_eq!(
      frame.as_slice().as_ptr().wrapping_add(6),
      source.as_slice().as_ptr()
    );
    let rest = source.split_to_default(source.len()).unwrap();
    assert!(source.layout.is_inline());
    assert!(!rest.is_unique());
    let rest = rest.try_into_mut().err().unwrap();
    let rest = rest.try_into_vec().err().unwrap();
    drop(frame);
    assert_eq!(drops.load(Relaxed), 0);
    drop(rest);
    assert_eq!(drops.load(Relaxed), 1);
  }

  fn frozens<S: InlineSize>() {
    let mut values = StdVec::with_capacity(80);
    values.extend_from_slice(&BYTES);
    let base = values.as_ptr();
    let buffer = VecMut::<u8, S>::try_from_vec(values).ok().unwrap();
    let mut source = buffer.try_freeze_shared().ok().unwrap();
    let frame = source.split_to_default(40).unwrap();
    assert_eq!(frame.as_slice().as_ptr(), base);
    assert!(!frame.is_unique());
    drop(source);
    // The frame now holds the frozen window alone, and thaws in place.
    assert!(frame.is_unique());
    let thawed = frame.try_into_mut().ok().unwrap();
    assert_eq!(thawed.as_slice().as_ptr(), base);
    assert_eq!(thawed.as_slice(), &BYTES[..40]);
  }

  wide_budgets!(statics);
  wide_budgets!(headers);
  wide_budgets!(raws);
  wide_budgets!(opaques);
  wide_budgets!(frozens);
}

// A whole window moves with its raw owner, which nothing shares yet. The default budget then
// promotes it on its first share from the window it was given, and recovers or thaws the original
// vector from it.
#[test]
fn moved_raw_owners_promote_at_the_default_budget() {
  fn check<S: InlineSize>() {
    for trim in [false, true] {
      for frame_first in [false, true] {
        let values = BYTES.to_vec();
        assert_eq!(values.capacity(), values.len());
        let base = values.as_ptr();
        let mut source = Vec::<u8, S>::try_from_shared_vec(values).unwrap();
        let window = if trim {
          source.advance(3);
          source.truncate(57);
          3..60
        } else {
          0..64
        };
        let owner = source.layout.owner();
        assert!(vector::raw(owner));
        assert_eq!(vector::full_len(owner).is_some(), !trim);
        let mut moved = source.split_to_default(source.len()).unwrap();
        assert!(source.layout.is_inline() && source.is_empty());
        assert_eq!(moved.layout.owner(), owner);
        assert!(moved.is_unique());
        assert_eq!(moved.as_slice(), &BYTES[window.clone()]);
        let peer = moved.clone();
        assert!(!vector::raw(moved.layout.owner()));
        let middle = moved.slice(10..20);
        assert_eq!(header_refs(&moved), 3);
        moved.advance(5);
        assert_eq!(peer.as_slice(), &BYTES[window.clone()]);
        assert_eq!(
          middle.as_slice(),
          &BYTES[window.start + 10..window.start + 20]
        );
        if frame_first {
          drop(peer);
          drop(middle);
        } else {
          drop(middle);
          drop(peer);
        }
        assert_eq!(header_refs(&moved), 1);
        let rest = moved.try_into_vec().ok().unwrap();
        assert_eq!((rest.as_ptr(), rest.capacity()), (base, 64));
        assert_eq!(rest, &BYTES[window.start + 5..window.end]);
      }
      let values = BYTES.to_vec();
      let base = values.as_ptr();
      let mut source = Vec::<u8, S>::try_from_shared_vec(values).unwrap();
      let start = if trim {
        source.advance(3);
        3
      } else {
        0
      };
      let moved = source.split_to_default(source.len()).unwrap();
      let thawed = moved.try_into_mut().ok().unwrap();
      assert_eq!(thawed.as_slice().as_ptr(), base.wrapping_add(start));
      assert_eq!(thawed.as_slice(), &BYTES[start..]);
    }
  }
  wide_budgets!(check);
}

// An empty external window moves whole: the frame takes its reference, and the source is left an
// empty inline handle.
#[test]
fn empty_external_windows_move_whole() {
  fn check<S: InlineSize>() {
    let mut values = StdVec::with_capacity(96);
    values.extend_from_slice(&BYTES);
    let base = values.as_ptr();
    let source = Vec::<u8, S>::try_from_shared_vec(values).unwrap();
    // An empty slice holds no storage, so an advanced window is the empty external window here.
    let mut empty = source.slice(..10);
    empty.advance(10);
    assert_eq!(header_refs(&source), 2);
    let moved = empty.split_to_default(0).unwrap();
    assert!(empty.layout.is_inline());
    assert!(moved.is_empty() && !moved.layout.is_inline());
    assert_eq!(moved.layout.owner(), source.layout.owner());
    assert_eq!(moved.as_slice().as_ptr(), base.wrapping_add(10));
    assert_eq!(header_refs(&source), 2);
    drop(moved);
    assert_eq!(header_refs(&source), 1);

    let mut empty = Vec::<u8, S>::try_from_static(&[]).unwrap();
    let moved = empty.split_to_default(0).unwrap();
    assert!(empty.layout.is_inline());
    assert!(moved.is_empty());
    assert_eq!(moved.layout.owner(), STATIC_OWNER);

    // An unallocated empty vector yields an empty inline handle.
    let mut empty = Vec::<u8, S>::try_from_shared_vec(StdVec::new()).unwrap();
    assert!(empty.layout.is_inline() && empty.allocator().is_none());
    assert!(empty.split_to_default(0).is_none());
    assert!(empty.is_unique());
    assert_eq!(empty.try_into_vec().ok().unwrap().capacity(), 0);
  }
  wide_budgets!(check);
}

// A static window moves at every length, the packed three-word form whose length takes the tag's
// byte included. Its data is null: no step reads an element.
#[test]
fn static_windows_move_into_the_default_budget_at_every_length() {
  fn check<S: InlineSize>() {
    let mut lengths = StdVec::new();
    for bit in 0..usize::BITS - 1 {
      let boundary = 1usize << bit;
      lengths.extend([boundary - 1, boundary, boundary + 1]);
    }
    lengths.push(isize::MAX as usize);
    for len in lengths {
      if len == 0 {
        continue;
      }
      let mut source = Vec::<u8, S>::from_layout(Layout::try_static(ptr::null(), len).unwrap());
      let head = source.split_to_default(len / 2).unwrap();
      assert_eq!((head.len(), source.len()), (len / 2, len - len / 2));
      let tail = source.split_to_default(source.len()).unwrap();
      assert!(source.layout.is_inline());
      assert_eq!(tail.len(), len - len / 2);
      for frame in [&head, &tail] {
        if !frame.layout.is_inline() {
          assert_eq!(frame.layout.owner(), STATIC_OWNER);
          assert_eq!(final_word(frame), tag_word(COMPACT_STATIC.get()));
        }
      }
    }
  }
  wide_budgets!(check);
  check::<Budget<8192>>();
}

// The whole-window thaw refuses a window that another handle shares, a static one and an opaque
// one, and leaves the source as it was. A window it owns alone thaws in place.
#[test]
fn the_whole_window_thaw_refuses_shared_and_read_only_windows() {
  fn check<S: InlineSize>() {
    use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let mut values = StdVec::with_capacity(96);
    values.extend_from_slice(&BYTES);
    let mut source = Vec::<u8, S>::try_from_shared_vec(values).unwrap();
    let ptr = source.as_slice().as_ptr();
    let peer = source.clone();
    assert!(source.take_mut_default().is_none());
    assert_eq!((source.as_slice().as_ptr(), source.len()), (ptr, 64));
    assert_eq!(header_refs(&source), 2);
    drop(peer);
    let thawed = source.take_mut_default().unwrap();
    assert!(source.layout.is_inline() && source.is_empty());
    assert_eq!(thawed.as_slice().as_ptr(), ptr);
    assert_eq!(thawed.as_slice(), &BYTES[..]);

    let mut fixed = Vec::<u8, S>::try_from_static(&BYTES).unwrap();
    assert!(fixed.take_mut_default().is_none());
    assert_eq!(fixed.as_slice().as_ptr(), BYTES.as_ptr());

    let drops = Arc::new(AtomicUsize::new(0));
    let mut opaque = Vec::<u8, S>::try_from_owner(ArrayOwner::new(&drops))
      .ok()
      .unwrap();
    assert!(opaque.take_mut_default().is_none());
    assert_eq!(opaque.as_slice(), b"custom owner");
    drop(opaque);
    assert_eq!(drops.load(Relaxed), 1);
  }
  wide_budgets!(check);
}

#[test]
fn from_owner_preserves_stable_address_empty_owner_and_shared_copy_parity() {
  use core::sync::atomic::{AtomicUsize, Ordering::SeqCst};

  let projected_addr = Arc::new(AtomicUsize::new(0));
  let dropped_addr = Arc::new(AtomicUsize::new(0));
  let drops = Arc::new(AtomicUsize::new(0));
  let owner = Vec::from_owner(ArrayOwner::with_addrs(
    &projected_addr,
    &dropped_addr,
    &drops,
  ));
  assert!(!owner.is_unique());
  let clone = owner.clone();
  assert!(!owner.is_unique());
  assert!(!clone.is_unique());
  let sub = owner.slice(7..);
  assert!(!sub.is_unique());

  // Consuming clones copies the visible window while preserving sharing for surviving handles.
  let mut copied_mut = sub.clone().into_mut();
  copied_mut.as_mut_slice().make_ascii_uppercase();
  assert_eq!(copied_mut.as_slice(), b"OWNER");
  assert_eq!(clone.slice(7..).as_slice(), b"owner");
  assert_eq!(sub.clone().into_vec(), b"owner");
  assert_eq!(drops.load(SeqCst), 0);

  let sub = sub.try_into_mut().err().unwrap();
  let clone = clone.try_into_vec().err().unwrap();
  drop((owner, clone));
  assert_eq!(drops.load(SeqCst), 0);
  drop(sub);
  assert_eq!(drops.load(SeqCst), 1);
  let proj = projected_addr.load(SeqCst);
  assert_ne!(proj, 0);
  assert_eq!(proj, dropped_addr.load(SeqCst));

  // Empty slice custom owner keeps its owner alive at its stable address until final drop.
  struct EmptyOwner {
    projected_addr: Arc<AtomicUsize>,
    dropped_addr: Arc<AtomicUsize>,
    drops: Arc<AtomicUsize>,
  }
  impl AsRef<[u8]> for EmptyOwner {
    fn as_ref(&self) -> &[u8] {
      self
        .projected_addr
        .store(ptr::from_ref(self).addr(), SeqCst);
      &[]
    }
  }
  impl Drop for EmptyOwner {
    fn drop(&mut self) {
      self.dropped_addr.store(ptr::from_ref(self).addr(), SeqCst);
      self.drops.fetch_add(1, SeqCst);
    }
  }

  let empty_projected = Arc::new(AtomicUsize::new(0));
  let empty_dropped = Arc::new(AtomicUsize::new(0));
  let empty_drops = Arc::new(AtomicUsize::new(0));
  let empty = Vec::from_owner(EmptyOwner {
    projected_addr: Arc::clone(&empty_projected),
    dropped_addr: Arc::clone(&empty_dropped),
    drops: Arc::clone(&empty_drops),
  });
  assert!(empty.is_empty());
  assert!(!empty.is_unique());
  let empty_peer = empty.clone();
  // An empty slice holds no storage, as `bytes::Bytes::slice` returns.
  assert!(empty.slice(0..0).layout.is_inline());
  drop(empty);
  assert_eq!(empty_drops.load(SeqCst), 0);
  assert_eq!(empty_peer.clone().into_vec(), b"");
  drop(empty_peer);
  assert_eq!(empty_drops.load(SeqCst), 1);
  assert_ne!(empty_projected.load(SeqCst), 0);
  assert_eq!(empty_projected.load(SeqCst), empty_dropped.load(SeqCst));
}

// An empty range holds no storage, as `bytes::Bytes::slice` returns, so it does not keep an owner,
// such as a file mapping, alive. An advanced window keeps it, as `bytes::Bytes::advance` does.
#[test]
fn an_empty_slice_releases_the_owner_and_an_advanced_window_keeps_it() {
  use core::sync::atomic::Ordering::Relaxed;

  let drops = Arc::new(core::sync::atomic::AtomicUsize::new(0));
  let owner = Vec::from_owner(ArrayOwner::new(&drops));
  for range in [0..0, 5..5, 12..12] {
    let empty = owner.slice(range.clone());
    assert!(empty.is_empty() && empty.layout.is_inline());
    let empty = owner.try_slice(range).unwrap();
    assert!(empty.is_empty() && empty.layout.is_inline());
  }
  let empty = owner.slice(4..4);
  let mut advanced = owner.slice(..4);
  advanced.advance(4);
  drop(owner);
  assert_eq!(drops.load(Relaxed), 0);
  drop(advanced);
  assert_eq!(drops.load(Relaxed), 1);
  drop(empty);
}

#[cfg(feature = "std")]
#[test]
fn opaque_owner_drop_panic_unwinds_once_at_final_address() {
  use core::sync::atomic::{AtomicUsize, Ordering::SeqCst};
  use std::panic::{AssertUnwindSafe, catch_unwind};

  struct PanicsOnLastDrop {
    data: [u8; 4],
    projected_addr: Arc<AtomicUsize>,
    dropped_addr: Arc<AtomicUsize>,
    drops: Arc<AtomicUsize>,
  }
  impl AsRef<[u8]> for PanicsOnLastDrop {
    fn as_ref(&self) -> &[u8] {
      self
        .projected_addr
        .store(ptr::from_ref(self).addr(), SeqCst);
      &self.data
    }
  }
  impl Drop for PanicsOnLastDrop {
    fn drop(&mut self) {
      self.dropped_addr.store(ptr::from_ref(self).addr(), SeqCst);
      self.drops.fetch_add(1, SeqCst);
      panic!("intentional owner drop panic");
    }
  }

  let projected_addr = Arc::new(AtomicUsize::new(0));
  let dropped_addr = Arc::new(AtomicUsize::new(0));
  let drops = Arc::new(AtomicUsize::new(0));
  let handle = Vec::from_owner(PanicsOnLastDrop {
    data: *b"boom",
    projected_addr: Arc::clone(&projected_addr),
    dropped_addr: Arc::clone(&dropped_addr),
    drops: Arc::clone(&drops),
  });
  let sub = handle.slice(1..);
  drop(handle);
  assert_eq!(drops.load(SeqCst), 0);
  assert!(catch_unwind(AssertUnwindSafe(move || drop(sub))).is_err());
  assert_eq!(drops.load(SeqCst), 1);
  assert_ne!(projected_addr.load(SeqCst), 0);
  assert_eq!(projected_addr.load(SeqCst), dropped_addr.load(SeqCst));
}

// The marker that lets a conversion into `bytes` take an adopted `bytes::Bytes` out again is set
// by one table alone. Every other owner, an opaque owner holding a `bytes::Bytes` included, reads
// as no foreign handle, and every window and clone of an adopted one reads as its range of it.
#[cfg(feature = "bytes")]
#[test]
fn only_an_adopted_bytes_value_is_found_again() {
  let payload: StdVec<u8> = (0..=255).collect();
  let opaque = Vec::<u8>::from_owner(::bytes::Bytes::from(payload.clone()));
  assert!(opaque.foreign_bytes().is_none());
  assert!(Vec::<u8>::from(payload.clone()).foreign_bytes().is_none());
  assert!(Vec::<u8>::from_static(&[7; 64]).foreign_bytes().is_none());
  let mut mutable = VecMut::<u8>::with_capacity(256);
  mutable.extend_from_slice(&payload);
  assert!(mutable.freeze().foreign_bytes().is_none());
  assert!(
    Vec::<u8>::copy_from_slice(b"inline")
      .foreign_bytes()
      .is_none()
  );

  let source = ::bytes::Bytes::from(payload);
  let adopted = Vec::<u8>::from_bytes_owner(source.clone());
  let (stored, range) = adopted.foreign_bytes().unwrap();
  assert_eq!((stored.as_ptr(), range), (source.as_ptr(), 0..256));
  let mut window = adopted.slice(16..200);
  window.advance(4);
  window.truncate(100);
  let clone = window.clone();
  drop(adopted);
  for handle in [&window, &clone] {
    let (stored, range) = handle.foreign_bytes().unwrap();
    assert_eq!((stored.as_ptr(), range.clone()), (source.as_ptr(), 20..120));
    assert_eq!(&stored[range], handle.as_slice());
  }
  let wide = VecN::<u8, 64>::try_from_bytes_owner(source.slice(1..))
    .ok()
    .unwrap();
  let (stored, range) = wide.foreign_bytes().unwrap();
  assert_eq!(
    (stored.as_ptr(), range),
    (source.as_ptr().wrapping_add(1), 0..255)
  );
}
