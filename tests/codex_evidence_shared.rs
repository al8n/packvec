//! Evidence tests for Codex review `packvec/reviews/2026-12-26-codex-shared.md` (findings #1–#4).
//!
//! Each test prints a single-line `EVIDENCE packvec-shared#N: ...` summary and asserts the
//! expected contract so that a confirmed finding (`shown`) fails with a clear message and
//! `not shown` passes cleanly.

use core::{
  alloc::{AllocError, Allocator, Layout},
  ptr::NonNull,
  sync::atomic::{AtomicUsize, Ordering},
};
use packvec::{ConversionErrorKind, DefaultSize, Global, Vec as PackVec, VecN};
use std::{
  alloc::System,
  panic::AssertUnwindSafe,
  sync::{Arc, Mutex},
};

struct DropCounter {
  drops: Arc<AtomicUsize>,
}

impl Drop for DropCounter {
  fn drop(&mut self) {
    self.drops.fetch_add(1, Ordering::SeqCst);
  }
}

/// Allocator backed by `System` that tracks live blocks, optionally panics on the next
/// `allocate`, optionally panics once after freeing in `deallocate`, and optionally refuses all
/// requests.
#[derive(Default)]
struct ProbeState {
  live_blocks: Vec<(usize, Layout)>,
  requests: usize,
  refuse_all: bool,
  panic_next_alloc: bool,
  panic_next_dealloc_after_free: bool,
}

#[derive(Default)]
struct ProbeAlloc {
  state: Mutex<ProbeState>,
}

impl ProbeAlloc {
  fn new() -> Self {
    Self::default()
  }

  fn set_refuse_all(&self, refuse: bool) {
    self.state.lock().unwrap().refuse_all = refuse;
  }

  fn set_panic_next_alloc(&self, v: bool) {
    self.state.lock().unwrap().panic_next_alloc = v;
  }

  fn set_panic_next_dealloc_after_free(&self, v: bool) {
    self.state.lock().unwrap().panic_next_dealloc_after_free = v;
  }

  fn requests(&self) -> usize {
    self.state.lock().unwrap().requests
  }

  fn live_blocks(&self) -> usize {
    self.state.lock().unwrap().live_blocks.len()
  }
}

// SAFETY: Delegates directly to `std::alloc::System` for valid layouts, records non-zero blocks,
// and frees them with their matching layouts before any injected test panic.
unsafe impl Allocator for ProbeAlloc {
  fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
    let mut st = self.state.lock().unwrap();
    st.requests += 1;
    if st.panic_next_alloc {
      st.panic_next_alloc = false;
      drop(st);
      panic!("injected allocate panic");
    }
    if st.refuse_all {
      return Err(AllocError);
    }
    let block = System.allocate(layout)?;
    if layout.size() > 0 {
      st.live_blocks
        .push((block.cast::<u8>().addr().get(), layout));
    }
    Ok(block)
  }

  unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
    let mut should_panic = false;
    {
      let mut st = self.state.lock().unwrap();
      if layout.size() > 0 {
        if let Some(pos) = st
          .live_blocks
          .iter()
          .position(|&(addr, l)| addr == ptr.addr().get() && l == layout)
        {
          st.live_blocks.swap_remove(pos);
        }
      }
      if st.panic_next_dealloc_after_free {
        st.panic_next_dealloc_after_free = false;
        should_panic = true;
      }
    }
    // SAFETY: Caller passes the exact pointer and layout obtained from `allocate`.
    unsafe { System.deallocate(ptr, layout) };
    if should_panic {
      panic!("injected deallocate panic after freeing header");
    }
  }
}

/// Finding #1 [medium]: A panic inside `allocate` while reserving mutable storage in
/// `try_into_mut_in` leaks the original vector and never drops its elements (both two-word and
/// four-word handles).
#[test]
fn evidence_packvec_shared_1_panic_in_try_into_mut_in_leaks_vector() {
  const TWO_WORDS: usize = 2 * core::mem::size_of::<usize>();
  const FOUR_WORDS: usize = 4 * core::mem::size_of::<usize>();

  // Four-word handle
  let alloc_a4 = ProbeAlloc::new();
  let alloc_b4 = ProbeAlloc::new();
  let drops4 = Arc::new(AtomicUsize::new(0));
  let mut v4 = std::vec::Vec::new_in(&alloc_a4);
  v4.try_reserve_exact(1).unwrap();
  v4.push(DropCounter {
    drops: drops4.clone(),
  });
  let handle4 = PackVec::<DropCounter, DefaultSize, &ProbeAlloc>::try_from_shared_vec(v4)
    .expect("adopt 4-word shared vec");
  assert_eq!(core::mem::size_of_val(&handle4), FOUR_WORDS);
  alloc_a4.set_panic_next_alloc(true);
  let caught4 = std::panic::catch_unwind(AssertUnwindSafe(|| {
    let _ = handle4.try_into_mut_in(&alloc_b4);
  }));
  assert!(caught4.is_err(), "expected allocate panic on 4-word handle");
  let drops_4w = drops4.load(Ordering::SeqCst);
  let live_4w = alloc_a4.live_blocks();

  // Two-word handle
  let alloc_a2 = ProbeAlloc::new();
  let alloc_b2 = ProbeAlloc::new();
  let drops2 = Arc::new(AtomicUsize::new(0));
  let mut v2 = std::vec::Vec::new_in(&alloc_a2);
  v2.try_reserve_exact(1).unwrap();
  v2.push(DropCounter {
    drops: drops2.clone(),
  });
  let handle2 = VecN::<DropCounter, TWO_WORDS, &ProbeAlloc>::try_from_shared_vec(v2)
    .expect("adopt 2-word shared vec");
  assert_eq!(core::mem::size_of_val(&handle2), TWO_WORDS);
  alloc_a2.set_panic_next_alloc(true);
  let caught2 = std::panic::catch_unwind(AssertUnwindSafe(|| {
    let _ = handle2.try_into_mut_in(&alloc_b2);
  }));
  assert!(caught2.is_err(), "expected allocate panic on 2-word handle");
  let drops_2w = drops2.load(Ordering::SeqCst);
  let live_2w = alloc_a2.live_blocks();

  eprintln!(
    "EVIDENCE packvec-shared#1: after allocate panic in try_into_mut_in: 4-word drops={drops_4w} live_blocks={live_4w}, 2-word drops={drops_2w} live_blocks={live_2w} (expected drops=1, live_blocks=0 for both)"
  );
  assert_eq!(
    (drops_4w, live_4w, drops_2w, live_2w),
    (1, 0, 1, 0),
    "expected original elements dropped once and 0 live blocks leaked after try_into_mut_in unwind"
  );
}

/// Finding #2 [medium]: A panic in `deallocate` while freeing a separate `VecHeader` in
/// `VecHeader::finish` skips reconstructing the `Vec`, leaking its buffer and never dropping
/// its elements.
#[test]
fn evidence_packvec_shared_2_panic_freeing_separate_header_leaks_vector() {
  struct StatefulAlloc {
    inner: Arc<ProbeAlloc>,
    _id: usize,
  }

  // SAFETY: Delegates directly to `ProbeAlloc`.
  unsafe impl Allocator for StatefulAlloc {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
      self.inner.allocate(layout)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
      // SAFETY: Caller passes the exact pointer and layout obtained from `allocate`.
      unsafe { self.inner.deallocate(ptr, layout) };
    }
  }

  let inner = Arc::new(ProbeAlloc::new());
  let drops = Arc::new(AtomicUsize::new(0));
  let mut v = std::vec::Vec::new_in(StatefulAlloc {
    inner: inner.clone(),
    _id: 1,
  });
  v.try_reserve_exact(1).unwrap();
  v.push(DropCounter {
    drops: drops.clone(),
  });
  assert_eq!(
    v.len(),
    v.capacity(),
    "exact capacity forces separate header"
  );

  let handle = PackVec::<DropCounter, DefaultSize, StatefulAlloc>::try_from_shared_vec(v)
    .expect("adopt exact-capacity vec with stateful alloc");
  assert_eq!(
    inner.live_blocks(),
    2,
    "expected 1 element buffer + 1 separate header block"
  );

  inner.set_panic_next_dealloc_after_free(true);
  let caught = std::panic::catch_unwind(AssertUnwindSafe(|| {
    drop(handle);
  }));
  assert!(
    caught.is_err(),
    "expected panic when freeing separate header"
  );

  let drop_count = drops.load(Ordering::SeqCst);
  let remaining_live = inner.live_blocks();

  eprintln!(
    "EVIDENCE packvec-shared#2: after deallocate panic freeing separate header on drop(handle), element drops={drop_count}, remaining live_blocks={remaining_live} (expected drops=1, live_blocks=0)"
  );
  assert_eq!(
    (drop_count, remaining_live),
    (1, 0),
    "expected element dropped once and element buffer freed even when freeing separate header panics"
  );
}

/// Finding #3 [medium]: `try_from_boxed_slice` on an empty `Box<[()], &A>` misses the
/// empty-vector shortcut (since ZST `Vec` reports `capacity() == usize::MAX`) and asks `A` for
/// a header, failing with `AllocError` on a refusing allocator and retaining a block on an
/// accepting allocator.
#[test]
fn evidence_packvec_shared_3_empty_zst_boxed_slice_requests_header() {
  // Refusing allocator
  let refusing = ProbeAlloc::new();
  refusing.set_refuse_all(true);
  let empty_box = std::vec::Vec::<(), &ProbeAlloc>::new_in(&refusing).into_boxed_slice();
  let reqs_before = refusing.requests();
  let res = PackVec::<(), DefaultSize, &ProbeAlloc>::try_from_boxed_slice(empty_box);
  let reqs_refusing = refusing.requests() - reqs_before;
  let err_kind = res.as_ref().err().map(|e| e.kind());

  // Accepting allocator: check whether a heap block is unnecessarily allocated/retained
  let accepting = ProbeAlloc::new();
  let empty_box2 = std::vec::Vec::<(), &ProbeAlloc>::new_in(&accepting).into_boxed_slice();
  let ok_handle = PackVec::<(), DefaultSize, &ProbeAlloc>::try_from_boxed_slice(empty_box2)
    .expect("accepting allocator succeeds");
  let live_with_accepting = accepting.live_blocks();
  drop(ok_handle);

  eprintln!(
    "EVIDENCE packvec-shared#3: try_from_boxed_slice(empty Box<[()]>) with refusing alloc made {reqs_refusing} request(s) and returned err={err_kind:?}; with accepting alloc retained live_blocks={live_with_accepting} (expected Ok, 0 requests, 0 live_blocks)"
  );
  assert!(
    res.is_ok() && reqs_refusing == 0 && live_with_accepting == 0,
    "expected empty ZST boxed slice to yield empty handle with 0 allocations, observed err={err_kind:?}, reqs_refusing={reqs_refusing}, live_with_accepting={live_with_accepting}"
  );
}

/// Finding #4 [medium]: `VecN::<u8, 0>::empty()` installs `STATIC_OWNER` instead of `Self::blank()`,
/// so `is_unique()` is `false` and `try_into_mut_in(Global)` / `try_into_vec_in(Global)` return
/// `ConversionErrorKind::ReadOnly` (unlike `VecN::<u8, 0>::new()`).
#[test]
fn evidence_packvec_shared_4_u0_empty_is_read_only_unlike_new() {
  let empty_unique = VecN::<u8, 0>::empty().is_unique();
  let new_unique = VecN::<u8, 0>::new().is_unique();

  let empty_mut_res = VecN::<u8, 0>::empty().try_into_mut_in(Global);
  let empty_vec_res = VecN::<u8, 0>::empty().try_into_vec_in(Global);
  let new_mut_res = VecN::<u8, 0>::new().try_into_mut_in(Global);
  let new_vec_res = VecN::<u8, 0>::new().try_into_vec_in(Global);

  let empty_mut_err = empty_mut_res.as_ref().err().map(|e| e.kind());
  let empty_vec_err = empty_vec_res.as_ref().err().map(|e| e.kind());
  assert!(new_mut_res.is_ok() && new_vec_res.is_ok());
  assert_ne!(empty_mut_err, Some(ConversionErrorKind::AllocError));

  eprintln!(
    "EVIDENCE packvec-shared#4: VecN::<u8, 0>::empty() is_unique={empty_unique} (new={new_unique}), try_into_mut_in={empty_mut_err:?}, try_into_vec_in={empty_vec_err:?} (expected is_unique=true and Ok matching new())"
  );
  assert!(
    empty_unique && empty_mut_res.is_ok() && empty_vec_res.is_ok(),
    "expected VecN::<u8, 0>::empty() to match new(): is_unique=true and Ok conversions, observed is_unique={empty_unique}, mut_err={empty_mut_err:?}, vec_err={empty_vec_err:?}"
  );
}
