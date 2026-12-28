use super::{AssocInlineSize, MAX_HANDLE_BYTES, Vec, VecMutN, VecN};
use core::{hint::black_box, ptr};

#[test]
fn only_heap_capable_mutable_handles_need_drop_glue() {
  assert!(!core::mem::needs_drop::<VecMutN<u8, { size_of::<usize>() }>>());
  assert_eq!(
    core::mem::needs_drop::<VecMutN<u8, 24>>(),
    cfg!(any(feature = "std", feature = "alloc"))
  );
}

#[test]
fn static_windows_keep_the_original_pointer_for_every_handle_width() {
  static DATA: [u8; 513] = [17; 513];
  static DEFAULT: Vec<u8> = Vec::from_static(&DATA);
  const TINY: Option<VecN<u8, 8>> = VecN::<u8, 8>::try_from_static(b"x");
  assert!(TINY.is_none());

  fn check<const BYTES: usize>()
  where
    [u8; BYTES]: AssocInlineSize,
  {
    for data in [&DATA[..0], &DATA[1..2], &DATA[1..]] {
      let mut first = VecN::<u8, BYTES>::try_from_static(data).unwrap();
      assert_eq!(first.as_slice().as_ptr(), data.as_ptr());
      first.advance(data.len() / 2);
      let mut other = black_box(Some(first.clone())).unwrap();
      let tail = &data[data.len() / 2..];
      assert_eq!(first.as_slice(), tail);
      assert_eq!(other.as_slice().as_ptr(), tail.as_ptr());
      other.advance(other.len());
      assert!(other.is_empty());
      assert_eq!(
        other.clone().as_slice().as_ptr(),
        data[data.len()..].as_ptr()
      );
      assert_eq!(first.len(), tail.len());
    }
  }
  check::<0>();
  check::<{ 3 * size_of::<usize>() }>();
  check::<4104>();
  assert_eq!(DEFAULT.clone().as_slice().as_ptr(), DATA.as_ptr());
}

#[test]
fn short_and_empty_static_ranges_keep_their_pointers_after_slicing() {
  struct Field(u8);
  static FIELDS: [Field; 5] = [Field(0), Field(1), Field(2), Field(3), Field(4)];

  fn check<const BYTES: usize>()
  where
    [u8; BYTES]: AssocInlineSize,
  {
    let mut header = VecN::<Field, BYTES>::try_from_static(&FIELDS).unwrap();
    header.advance(1);
    let pair = header.slice(1..=2);
    assert_eq!(pair.as_slice().as_ptr(), FIELDS[2..].as_ptr());
    assert_eq!(pair.len(), 2);
    let field = pair.slice(..1);
    // An empty range holds no storage, and an advanced window keeps its pointer.
    let mut empty = pair.clone();
    empty.advance(2);
    assert!(pair.slice(2..).layout.is_inline());
    header.advance(header.len());
    assert_eq!(field.as_slice()[0].0, 2);
    assert_eq!(field.as_slice().as_ptr(), FIELDS[2..].as_ptr());
    assert!(empty.is_empty());
    assert_eq!(empty.as_slice().as_ptr(), FIELDS[4..].as_ptr());
    assert_eq!(header.as_slice().as_ptr(), FIELDS[5..].as_ptr());
    assert!(header.slice(..).layout.is_inline());
  }
  check::<{ 3 * size_of::<usize>() }>();
  check::<32>();
  check::<4104>();
}

#[test]
fn static_storage_supports_noncopy_and_overaligned_elements() {
  #[repr(align(64))]
  struct Aligned(u8);
  impl Drop for Aligned {
    fn drop(&mut self) {
      panic!("static elements must stay in place");
    }
  }
  static DATA: [Aligned; 2] = [Aligned(3), Aligned(5)];
  static HANDLE: Vec<Aligned> = Vec::from_static(&DATA);
  let mut peer = HANDLE.clone();
  peer.advance(1);
  let last = peer.clone();
  assert_eq!(last.as_slice()[0].0, 5);
  assert!(ptr::eq(&last.as_slice()[0], &DATA[1]));
  assert_eq!(HANDLE.len(), 2);

  let source = VecN::<Aligned, 64>::try_from_static(&DATA).unwrap();
  let mut replacement = source.slice(1..);
  replacement.clone_from(&source);
  assert_eq!(replacement.len(), 2);
  assert!(ptr::eq(&replacement.as_slice()[0], &DATA[0]));
  replacement.advance(1);
  assert_eq!(source.len(), 2);
}

#[test]
fn static_zero_sized_windows_cover_the_external_length_limit() {
  #[repr(align(64))]
  #[derive(Clone, Copy)]
  struct Aligned;
  const MAX: usize = isize::MAX as usize;
  static VALUES: [Aligned; MAX + 1] = [Aligned; MAX + 1];
  assert!(Vec::<Aligned>::try_from_static(&VALUES).is_none());
  let mut values = Vec::from_static(&VALUES[..MAX]);
  assert_eq!(values.len(), MAX);
  let tail = values.slice(MAX - 2..=MAX - 1);
  assert_eq!(tail.len(), 2);
  assert_eq!(tail.slice(1..).as_slice().as_ptr(), VALUES.as_ptr());
  assert!(tail.slice(2..).is_empty());
  values.advance(MAX - 1);
  let last = values.clone();
  values.advance(1);
  assert_eq!(last.as_slice().len(), 1);
  assert!(values.as_slice().is_empty());
  assert_eq!(last.as_slice().as_ptr(), VALUES.as_ptr());
}

#[test]
#[should_panic(expected = "static slice length exceeds isize::MAX")]
fn default_static_rejects_oversized_zero_sized_slices() {
  let _ = Vec::from_static(&[(); usize::MAX]);
}

#[cfg(feature = "std")]
#[test]
fn static_noncopy_elements_can_be_shared_across_threads() {
  use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};

  static VALUES: [AtomicUsize; 1] = [AtomicUsize::new(0)];
  let handle = Vec::from_static(&VALUES);
  let worker = handle.clone();
  std::thread::spawn(move || worker.as_slice()[0].store(7, Relaxed))
    .join()
    .unwrap();
  assert_eq!(handle.as_slice()[0].load(Relaxed), 7);

  // MutexGuard is Sync but cannot be sent to its non-owning thread for release.
  let borrowed = Vec::<std::sync::MutexGuard<'static, ()>>::from_static(&[]);
  assert!(borrowed.clone().is_empty());
}

#[test]
fn full_byte_windows_move_and_advance() {
  fn check<const BYTES: usize>(capacity: usize)
  where
    [u8; BYTES]: AssocInlineSize,
  {
    let source = core::array::from_fn::<_, BYTES, _>(|i| i as u8);
    assert_eq!(VecN::<u8, BYTES>::INLINE_CAPACITY, capacity);
    assert!(VecN::<u8, BYTES>::try_inline_from_slice(&source[..=capacity]).is_none());
    let mut bytes = VecN::<u8, BYTES>::try_inline_from_slice(&source[..capacity]).unwrap();
    let base = bytes.as_slice().as_ptr();
    let start = capacity / 2;
    bytes.advance(start);
    assert_eq!(bytes.as_slice().as_ptr(), base.wrapping_add(start));
    let mut moved = black_box(Some(bytes)).unwrap();
    assert_eq!(moved.len(), capacity - start);
    assert_eq!(moved.as_slice(), &source[start..capacity]);
    moved.advance(capacity - start);
    moved.advance(0);
    assert!(moved.is_empty());
    assert!(moved.as_slice().is_empty());
  }
  #[cfg(target_pointer_width = "32")]
  {
    check::<4>(3);
    check::<12>(10);
    check::<20>(18);
    check::<132>(128);
    check::<2044>(2040);
    check::<4100>(4096);
  }
  check::<8>(7);
  check::<16>(14);
  check::<24>(22);
  check::<32>(30);
  check::<40>(38);
  check::<48>(46);
  check::<56>(54);
  check::<64>(62);
  check::<80>(78);
  check::<128>(126);
  check::<136>(132);
  check::<256>(252);
  check::<264>(260);
  check::<2048>(2044);
  check::<2056>(2052);
  check::<4096>(4092);
  check::<4104>(4100);
  check::<MAX_HANDLE_BYTES>(8188);
}

#[test]
fn inline_clones_preserve_the_window_and_advance_independently() {
  fn check<const BYTES: usize>()
  where
    [u8; BYTES]: AssocInlineSize,
  {
    let input = core::array::from_fn::<_, BYTES, _>(|i| i as u8);
    let end = VecN::<u8, BYTES>::INLINE_CAPACITY;
    let mut original = VecN::<u8, BYTES>::try_inline_from_slice(&input[..end]).unwrap();
    let start = end / 2;
    original.advance(start);
    let mut cloned = black_box(original.clone());
    assert_eq!(cloned.as_slice(), &input[start..end]);
    assert_eq!(
      cloned.as_slice().as_ptr(),
      ptr::from_ref(&cloned).cast::<u8>().wrapping_add(start)
    );
    cloned.advance(1);
    assert_eq!(original.as_slice(), &input[start..end]);
    original.advance(end - start);
    assert!(original.clone().is_empty());
    assert_eq!(cloned.as_slice(), &input[start + 1..end]);
  }
  check::<8>();
  check::<24>();
  check::<4104>();
}

#[test]
fn inline_ranges_preserve_absolute_cursors_and_own_their_elements() {
  use core::ops::Bound::{Excluded, Included};

  fn check<const BYTES: usize>(start: usize, end: usize)
  where
    [u8; BYTES]: AssocInlineSize,
  {
    let data = core::array::from_fn::<_, BYTES, _>(|i| i as u8);
    let capacity = VecN::<u8, BYTES>::INLINE_CAPACITY;
    let mut source = VecN::<u8, BYTES>::try_inline_from_slice(&data[..capacity]).unwrap();
    source.advance(start);
    let mut window = black_box(source.slice((Excluded(0), Included(end - start - 1))));
    assert_eq!(window.as_slice(), &data[start + 1..end]);
    assert_eq!(
      window.as_slice().as_ptr(),
      ptr::from_ref(&window).cast::<u8>().wrapping_add(start + 1)
    );
    let nested = window.slice(1..window.len() - 1);
    window.advance(window.len());
    assert_eq!(source.as_slice(), &data[start..capacity]);
    assert_eq!(nested.as_slice(), &data[start + 2..end - 1]);
    assert!(window.slice(..).is_empty());
    assert!(source.slice(source.len()..).is_empty());
  }
  check::<8>(2, 7);
  check::<32>(7, 26);
  check::<536>(254, 513);
}

#[test]
fn large_payloads_are_inline_within_the_handle_budget() {
  let source = core::array::from_fn::<_, 8189, _>(|i| i as u8);
  let mut four_kib = VecMutN::<u8, 4104>::try_inline_from_slice(&source[..4096]).unwrap();
  assert_eq!(
    four_kib.as_slice().as_ptr(),
    ptr::from_ref(&four_kib).cast::<u8>()
  );
  four_kib.advance(4095);
  assert_eq!(four_kib.as_mut_slice(), &source[4095..4096]);

  let mut eight_kib =
    VecMutN::<u8, MAX_HANDLE_BYTES>::try_inline_from_slice(&source[..8188]).unwrap();
  assert_eq!(
    eight_kib.as_slice().as_ptr(),
    ptr::from_ref(&eight_kib).cast::<u8>()
  );
  eight_kib.advance(4096);
  let mut moved = black_box(Some(eight_kib)).unwrap();
  assert_eq!(
    moved.as_slice().as_ptr(),
    ptr::from_ref(&moved).cast::<u8>().wrapping_add(4096)
  );
  assert_eq!(moved.as_slice(), &source[4096..8188]);
  moved.as_mut_slice()[4091] = 17;
  assert_eq!(moved.as_slice()[4091], 17);
  moved.advance(4092);
  assert!(moved.is_empty());

  assert!(VecN::<u8, MAX_HANDLE_BYTES>::try_inline_from_slice(&source).is_none());
  assert!(VecMutN::<u8, MAX_HANDLE_BYTES>::try_inline_from_slice(&source).is_none());
  assert_eq!(VecN::<u32, MAX_HANDLE_BYTES>::INLINE_CAPACITY, 2047);
  assert_eq!(VecN::<(), MAX_HANDLE_BYTES>::INLINE_CAPACITY, 8188);
  assert!(VecN::<(), MAX_HANDLE_BYTES>::try_inline_from_slice(&[(); 8189]).is_none());
  let mut zsts = VecMutN::<(), MAX_HANDLE_BYTES>::try_inline_from_slice(&[(); 8188]).unwrap();
  zsts.advance(8188);
  assert!(zsts.is_empty());
}

#[test]
fn tiny_cursors_represent_every_window() {
  fn check<const BYTES: usize>()
  where
    [u8; BYTES]: AssocInlineSize,
  {
    let source = *b"abcdefg";
    for end in 0..=VecMutN::<u8, BYTES>::INLINE_CAPACITY {
      for start in 0..=end {
        let mut values = VecMutN::<u8, BYTES>::try_inline_from_slice(&source[..end]).unwrap();
        values.advance(start);
        assert_eq!(values.as_mut_slice(), &source[start..end]);
        assert_eq!(values.len(), end - start);
      }
    }
  }
  #[cfg(target_pointer_width = "32")]
  check::<4>();
  check::<8>();
}

#[test]
fn u32_capacity_and_alignment_follow_the_byte_budget() {
  #[cfg(target_pointer_width = "32")]
  assert_eq!(VecN::<u32, 4>::INLINE_CAPACITY, 0);
  assert_eq!(VecN::<u32, 8>::INLINE_CAPACITY, 1);
  assert_eq!(VecN::<u32, 24>::INLINE_CAPACITY, 5);
  assert_eq!(VecMutN::<u32, 32>::INLINE_CAPACITY, 7);
  assert_eq!(VecMutN::<u32, 64>::INLINE_CAPACITY, 15);
  assert!(VecN::<u32, 24>::try_inline_from_slice(&[0; 6]).is_none());
  let mut values = VecMutN::<u32, 24>::try_inline_from_slice(&[2, 3, 5, 7, 11]).unwrap();
  values.advance(2);
  values.as_mut_slice()[1] = 13;
  let moved = black_box(values);
  assert!(moved.as_slice().as_ptr().is_aligned());
  assert_eq!(moved.as_slice(), &[5, 13, 11]);
}

#[test]
fn over_aligned_elements_support_aligned_empty_windows() {
  #[repr(align(64))]
  #[derive(Copy, Clone)]
  struct Aligned {
    _byte: u8,
  }

  assert_eq!(size_of::<Option<VecMutN<Aligned, 8>>>(), 8);
  assert_eq!(size_of::<Option<VecN<Aligned, 256>>>(), 256);
  assert_eq!(VecN::<Aligned, 256>::INLINE_CAPACITY, 0);
  let value = Aligned { _byte: 3 };
  assert!(VecN::<Aligned, 256>::try_inline_from_slice(&[value]).is_none());
  let mut empty = VecMutN::<Aligned, 8>::try_inline_from_slice(&[]).unwrap();
  empty.advance(0);
  assert!(empty.is_empty());
  assert!(empty.as_slice().as_ptr().is_aligned());
  assert!(empty.as_mut_slice().as_mut_ptr().is_aligned());
}

#[test]
fn aligned_zero_sized_elements_use_the_payload_byte_count() {
  #[repr(align(64))]
  #[derive(Clone, Copy)]
  struct AlignedZst;

  assert_eq!(VecN::<AlignedZst, 8>::INLINE_CAPACITY, 7);
  assert!(VecN::<AlignedZst, 8>::try_inline_from_slice(&[AlignedZst; 8]).is_none());
  let mut zsts = VecMutN::<AlignedZst, 8>::try_inline_from_slice(&[AlignedZst; 7]).unwrap();
  assert!(zsts.as_slice().as_ptr().is_aligned());
  zsts.advance(2);
  assert_eq!(zsts.as_mut_slice().len(), 5);
  assert!(zsts.as_mut_slice().as_mut_ptr().is_aligned());
  zsts.advance(5);
  assert!(zsts.as_mut_slice().is_empty());
}

#[test]
fn pointer_elements_survive_moves_advances_and_writes() {
  let numbers = [2, 3];
  let mut refs = VecMutN::<&i32, 24>::try_inline_from_slice(&[&numbers[0], &numbers[1]]).unwrap();
  refs.advance(1);
  assert_eq!(*refs.as_slice()[0], 3);
  refs.as_mut_slice()[0] = &numbers[0];
  let moved = black_box(Some(refs)).unwrap();
  assert!(ptr::eq(moved.as_slice()[0], &numbers[0]));
  assert_eq!(*moved.as_slice()[0], 2);
}

#[test]
fn copies_preserve_pointer_fields_and_uninitialized_padding() {
  #[repr(C)]
  #[derive(Clone, Copy)]
  struct Padded<'a> {
    byte: u8,
    number: &'a u32,
  }

  let numbers = [13, 17];
  let first = Padded {
    byte: 3,
    number: &numbers[0],
  };
  let second = Padded {
    byte: 5,
    number: &numbers[1],
  };
  let compact = VecN::<Padded<'_>, 32>::try_inline_from_slice(&[second]).unwrap();
  let copy = black_box(compact.clone());
  assert_eq!(copy.as_slice()[0].byte, 5);
  assert!(ptr::eq(copy.as_slice()[0].number, &numbers[1]));

  let mut values = VecMutN::<Padded<'_>, 48>::try_inline_from_slice(&[first, second]).unwrap();
  values.advance(1);
  let mut moved = black_box(Some(values)).unwrap();
  assert_eq!(moved.as_slice()[0].byte, 5);
  assert_eq!(*moved.as_slice()[0].number, 17);
  moved.as_mut_slice()[0] = first;
  let again = black_box(moved);
  assert!(ptr::eq(again.as_slice()[0].number, &numbers[0]));
  assert_eq!(*again.as_slice()[0].number, 13);

  let mut original = VecN::<Padded<'_>, 48>::try_inline_from_slice(&[first, second]).unwrap();
  original.advance(1);
  let cloned = black_box(original.clone());
  let ranged = black_box(cloned.slice(..=0));
  original.advance(1);
  assert_eq!(cloned.as_slice()[0].byte, 5);
  assert!(ptr::eq(cloned.as_slice()[0].number, &numbers[1]));
  assert_eq!(*cloned.as_slice()[0].number, 17);
  assert_eq!(ranged.as_slice()[0].byte, 5);
  assert!(ptr::eq(ranged.as_slice()[0].number, &numbers[1]));
}

#[test]
#[allow(
  clippy::declare_interior_mutable_const,
  clippy::borrow_interior_mutable_const,
  reason = "an empty handle as a constant is what this test is about, and each use may be a copy"
)]
fn zero_budget_empty_matches_new_and_is_const_for_every_type() {
  #[repr(align(128))]
  struct OverAligned {
    _byte: u8,
  }
  struct Large {
    _words: [u64; 16],
  }

  const EMPTY_BYTES: VecN<u8, 0> = VecN::<u8, 0>::empty();
  const EMPTY_ZST: VecN<(), 0> = VecN::<(), 0>::empty();
  const EMPTY_LARGE: VecN<Large, 0> = VecN::<Large, 0>::empty();
  const EMPTY_ALIGNED: VecN<OverAligned, 0> = VecN::<OverAligned, 0>::empty();
  const EMPTY_LOCAL: VecN<core::cell::Cell<u8>, 0> = VecN::<core::cell::Cell<u8>, 0>::empty();

  assert!(EMPTY_BYTES.is_empty() && EMPTY_BYTES.as_slice().is_empty());
  assert!(EMPTY_BYTES.is_unique());
  assert!(EMPTY_BYTES.clone().is_empty());
  assert!(EMPTY_BYTES.try_into_mut().is_ok());

  assert!(EMPTY_ZST.is_empty() && EMPTY_ZST.is_unique());
  assert!(EMPTY_ZST.try_into_mut().is_ok());

  assert!(EMPTY_LARGE.is_empty() && EMPTY_LARGE.is_unique());
  assert!(EMPTY_LARGE.as_slice().as_ptr().is_aligned());
  assert!(EMPTY_LARGE.try_into_mut().is_ok());

  assert!(EMPTY_ALIGNED.is_empty() && EMPTY_ALIGNED.is_unique());
  assert!(EMPTY_ALIGNED.as_slice().as_ptr().is_aligned());
  assert!(EMPTY_ALIGNED.try_into_mut().is_ok());

  assert!(EMPTY_LOCAL.is_empty() && EMPTY_LOCAL.is_unique());
  assert!(EMPTY_LOCAL.as_slice().as_ptr().is_aligned());
  assert!(EMPTY_LOCAL.try_into_mut().is_ok());

  let static_empty = VecN::<u8, 0>::try_from_static(&[]).unwrap();
  assert!(!static_empty.is_unique());
  assert!(static_empty.try_into_mut().is_err());

  #[cfg(any(feature = "std", feature = "alloc"))]
  {
    assert_eq!(
      VecN::<u8, 0>::empty().is_unique(),
      VecN::<u8, 0>::new().is_unique()
    );
    assert!(
      VecN::<u8, 0>::empty()
        .try_into_mut_in(crate::Global)
        .is_ok()
    );
    assert!(
      VecN::<u8, 0>::empty()
        .try_into_vec_in(crate::Global)
        .is_ok()
    );
    assert!(VecN::<u8, 0>::new().try_into_mut_in(crate::Global).is_ok());
    assert!(VecN::<u8, 0>::new().try_into_vec_in(crate::Global).is_ok());

    let err_mut = VecN::<u8, 0>::try_from_static(&[])
      .unwrap()
      .try_into_mut_in(crate::Global)
      .unwrap_err();
    assert_eq!(err_mut.kind(), crate::ConversionErrorKind::ReadOnly);
    let err_vec = VecN::<u8, 0>::try_from_static(&[])
      .unwrap()
      .try_into_vec_in(crate::Global)
      .unwrap_err();
    assert_eq!(err_vec.kind(), crate::ConversionErrorKind::ReadOnly);
  }
}

#[test]
fn to_default_bytes_works_in_core_only_for_static_and_inline_handles() {
  static PAYLOAD: [u8; 64] = [0x5Au8; 64];

  let mut static_handle = VecN::<u8, 0>::try_from_static(&PAYLOAD).unwrap();
  static_handle.advance(8);
  static_handle.truncate(40);
  let shared = static_handle.to_default_bytes();
  assert_eq!(shared.as_slice(), &PAYLOAD[8..48]);
  assert!(ptr::eq(shared.as_ptr(), static_handle.as_ptr()));

  let inline_short = VecN::<u8, 64>::try_inline_from_slice(b"abc").unwrap();
  assert_eq!(inline_short.to_default_bytes().as_slice(), b"abc");
  assert_eq!(
    inline_short.try_to_default_bytes().unwrap().as_slice(),
    b"abc"
  );

  let over = crate::Bytes::INLINE_CAPACITY + 8;
  let inline_long = VecN::<u8, 64>::try_inline_from_slice(&PAYLOAD[..over]).unwrap();
  let res = inline_long.try_to_default_bytes();
  if cfg!(packvec_atomic) {
    assert_eq!(res.unwrap().as_slice(), &PAYLOAD[..over]);
  } else {
    assert!(matches!(res, Err(crate::TryReserveError::Bounded(_))));
  }
}
