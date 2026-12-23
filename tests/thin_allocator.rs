//! `ThinVec<T, A>` and `LocalThinVec<T, A>` over allocators of every shape.

use core::{
  alloc::{GlobalAlloc, Layout as AllocLayout},
  cell::Cell,
  marker::PhantomData,
  mem::{align_of, size_of},
  panic::{RefUnwindSafe, UnwindSafe},
  ptr::{self, NonNull},
  sync::atomic::{AtomicUsize, Ordering},
};
use packvec::{AllocError, Allocator, ThinVec};
use std::{
  alloc::System,
  sync::{Arc, Mutex},
};

// The global allocator, counting its calls, so that a test can show that a handle over another
// allocator makes none.

thread_local! {
  static GLOBAL_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
  static GLOBAL_DEALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

struct TrackingGlobal;

// SAFETY: Delegates all allocations directly to `std::alloc::System` and never unwinds.
unsafe impl GlobalAlloc for TrackingGlobal {
  unsafe fn alloc(&self, layout: AllocLayout) -> *mut u8 {
    let _ = GLOBAL_ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
    // SAFETY: Caller upholds `GlobalAlloc::alloc` preconditions.
    unsafe { System.alloc(layout) }
  }

  unsafe fn dealloc(&self, ptr: *mut u8, layout: AllocLayout) {
    let _ = GLOBAL_DEALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
    // SAFETY: Caller upholds `GlobalAlloc::dealloc` preconditions.
    unsafe { System.dealloc(ptr, layout) };
  }

  unsafe fn alloc_zeroed(&self, layout: AllocLayout) -> *mut u8 {
    let _ = GLOBAL_ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
    // SAFETY: Caller upholds `GlobalAlloc::alloc_zeroed` preconditions.
    unsafe { System.alloc_zeroed(layout) }
  }

  unsafe fn realloc(&self, ptr: *mut u8, layout: AllocLayout, new_size: usize) -> *mut u8 {
    let _ = GLOBAL_ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
    // SAFETY: Caller upholds `GlobalAlloc::realloc` preconditions.
    unsafe { System.realloc(ptr, layout, new_size) }
  }
}

#[global_allocator]
static TRACKING_GLOBAL: TrackingGlobal = TrackingGlobal;

fn assert_zero_global_allocs<R>(f: impl FnOnce() -> R) -> R {
  let allocs_before = GLOBAL_ALLOC_COUNT.with(Cell::get);
  let deallocs_before = GLOBAL_DEALLOC_COUNT.with(Cell::get);
  let out = f();
  let allocs_after = GLOBAL_ALLOC_COUNT.with(Cell::get);
  let deallocs_after = GLOBAL_DEALLOC_COUNT.with(Cell::get);
  assert_eq!(
    allocs_after,
    allocs_before,
    "unexpected Global allocations: {}",
    allocs_after.wrapping_sub(allocs_before)
  );
  assert_eq!(
    deallocs_after,
    deallocs_before,
    "unexpected Global deallocations: {}",
    deallocs_after.wrapping_sub(deallocs_before)
  );
  out
}

#[test]
fn tracking_global_catches_real_global_allocations() {
  let allocs_before = GLOBAL_ALLOC_COUNT.with(Cell::get);
  let deallocs_before = GLOBAL_DEALLOC_COUNT.with(Cell::get);
  let boxed = std::hint::black_box(Box::new(0x1234_u64));
  assert_eq!(*boxed, 0x1234);
  drop(boxed);
  assert!(GLOBAL_ALLOC_COUNT.with(Cell::get) > allocs_before);
  assert!(GLOBAL_DEALLOC_COUNT.with(Cell::get) > deallocs_before);
}

// Zero-sized, 1-aligned and without a destructor, as `Global` is.

static CUSTOM_ZST_LIVE_BLOCKS: AtomicUsize = AtomicUsize::new(0);
static CUSTOM_ZST_TOTAL_ALLOCS: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CustomZstArena;

const _: () = {
  assert!(size_of::<CustomZstArena>() == 0);
  assert!(align_of::<CustomZstArena>() == 1);
  assert!(!core::mem::needs_drop::<CustomZstArena>());
};

// SAFETY: Delegates directly to `System` without touching `Global`.
unsafe impl Allocator for CustomZstArena {
  fn allocate(&self, layout: AllocLayout) -> Result<NonNull<[u8]>, AllocError> {
    assert!(layout.size() > 0, "CustomZstArena saw 0-byte allocate");
    let ptr = System.allocate(layout)?;
    CUSTOM_ZST_LIVE_BLOCKS.fetch_add(1, Ordering::SeqCst);
    CUSTOM_ZST_TOTAL_ALLOCS.fetch_add(1, Ordering::SeqCst);
    Ok(ptr)
  }

  unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: AllocLayout) {
    assert!(layout.size() > 0, "CustomZstArena saw 0-byte deallocate");
    let prev = CUSTOM_ZST_LIVE_BLOCKS.fetch_sub(1, Ordering::SeqCst);
    assert!(prev >= 1, "CustomZstArena double-free or underflow");
    // SAFETY: Caller passes the exact pointer and layout obtained from `allocate`.
    unsafe { System.deallocate(ptr, layout) };
  }
}

// `CountingAlloc` has a size, a destructor and a counted `Clone`. Its table pairs each block with the
// layout it was made with.

const MAX_TRACKED_BLOCKS: usize = 256;

struct BlockTable {
  entries: [Option<(usize, AllocLayout)>; MAX_TRACKED_BLOCKS],
  live_blocks: usize,
  live_bytes: usize,
  total_allocs: usize,
  total_deallocs: usize,
}

impl BlockTable {
  const fn new() -> Self {
    Self {
      entries: [None; MAX_TRACKED_BLOCKS],
      live_blocks: 0,
      live_bytes: 0,
      total_allocs: 0,
      total_deallocs: 0,
    }
  }

  fn record_alloc(&mut self, addr: usize, layout: AllocLayout) {
    let slot = self
      .entries
      .iter_mut()
      .find(|entry| entry.is_none())
      .expect("CountingAlloc tracking table overflow");
    *slot = Some((addr, layout));
    self.live_blocks += 1;
    self.live_bytes += layout.size();
    self.total_allocs += 1;
  }

  fn record_dealloc(&mut self, addr: usize, layout: AllocLayout) {
    let slot = self
      .entries
      .iter_mut()
      .find(|entry| matches!(entry, Some((a, _)) if *a == addr))
      .unwrap_or_else(|| {
        panic!("CountingAlloc deallocate for unknown or already-freed pointer {addr:#x}")
      });
    let (_, expected) = slot.take().unwrap();
    assert_eq!(
      expected, layout,
      "CountingAlloc deallocate layout mismatch: expected {expected:?}, got {layout:?}"
    );
    self.live_blocks -= 1;
    self.live_bytes -= layout.size();
    self.total_deallocs += 1;
  }
}

struct CountingStats {
  table: Mutex<BlockTable>,
  live_handles: AtomicUsize,
  clones: AtomicUsize,
  drops: AtomicUsize,
}

impl CountingStats {
  fn new() -> Arc<Self> {
    let stats = Arc::new(Self {
      table: Mutex::new(BlockTable::new()),
      live_handles: AtomicUsize::new(0),
      clones: AtomicUsize::new(0),
      drops: AtomicUsize::new(0),
    });
    // On macOS std boxes a `pthread_mutex_t` on the first lock. Lock here, so that this request is
    // not counted by `assert_zero_global_allocs`.
    drop(stats.table.lock().unwrap());
    stats
  }

  fn assert_clean(&self) {
    let table = self.table.lock().unwrap();
    assert_eq!(table.live_blocks, 0, "CountingAlloc leaked live blocks");
    assert_eq!(table.live_bytes, 0, "CountingAlloc leaked live bytes");
    assert_eq!(table.total_allocs, table.total_deallocs);
    assert_eq!(
      self.live_handles.load(Ordering::SeqCst),
      0,
      "CountingAlloc leaked allocator handles"
    );
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  fn total_allocs(&self) -> usize {
    self.table.lock().unwrap().total_allocs
  }

  fn clones(&self) -> usize {
    self.clones.load(Ordering::SeqCst)
  }

  fn drops(&self) -> usize {
    self.drops.load(Ordering::SeqCst)
  }
}

struct CountingAlloc {
  payload: [u64; 4],
  stats: Arc<CountingStats>,
}

impl CountingAlloc {
  fn with_stats(stats: &Arc<CountingStats>, id: u64) -> Self {
    stats.live_handles.fetch_add(1, Ordering::SeqCst);
    Self {
      payload: [
        id,
        id.wrapping_add(1),
        id.wrapping_add(2),
        id.wrapping_add(3),
      ],
      stats: Arc::clone(stats),
    }
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  fn id(&self) -> u64 {
    self.payload[0]
  }
}

impl Clone for CountingAlloc {
  fn clone(&self) -> Self {
    self.stats.clones.fetch_add(1, Ordering::SeqCst);
    self.stats.live_handles.fetch_add(1, Ordering::SeqCst);
    Self {
      payload: self.payload,
      stats: Arc::clone(&self.stats),
    }
  }
}

impl Drop for CountingAlloc {
  fn drop(&mut self) {
    self.stats.drops.fetch_add(1, Ordering::SeqCst);
    let prev = self.stats.live_handles.fetch_sub(1, Ordering::SeqCst);
    assert!(prev >= 1, "CountingAlloc handle drop underflow");
    // Ensure payload was valid memory (exercises MSan on allocator reads).
    assert_eq!(self.payload[1], self.payload[0].wrapping_add(1));
  }
}

// SAFETY: Delegates directly to `System` and checks exact `(ptr, layout)` pairing.
unsafe impl Allocator for CountingAlloc {
  fn allocate(&self, layout: AllocLayout) -> Result<NonNull<[u8]>, AllocError> {
    assert!(layout.size() > 0, "CountingAlloc saw 0-byte allocate");
    let block = System.allocate(layout)?;
    self
      .stats
      .table
      .lock()
      .unwrap()
      .record_alloc(block.cast::<u8>().addr().get(), layout);
    Ok(block)
  }

  unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: AllocLayout) {
    assert!(layout.size() > 0, "CountingAlloc saw 0-byte deallocate");
    self
      .stats
      .table
      .lock()
      .unwrap()
      .record_dealloc(ptr.addr().get(), layout);
    // SAFETY: Exact `(ptr, layout)` was verified in `record_dealloc`.
    unsafe { System.deallocate(ptr, layout) };
  }
}

// Neither `Clone` nor `Default`.

struct NoCloneAlloc {
  words: [usize; 2],
  stats: Arc<CountingStats>,
}

impl NoCloneAlloc {
  fn with_stats(stats: &Arc<CountingStats>, tag: usize) -> Self {
    stats.live_handles.fetch_add(1, Ordering::SeqCst);
    Self {
      words: [tag, !tag],
      stats: Arc::clone(stats),
    }
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  fn tag(&self) -> usize {
    self.words[0]
  }
}

impl Drop for NoCloneAlloc {
  fn drop(&mut self) {
    assert_eq!(self.words[1], !self.words[0]);
    self.stats.drops.fetch_add(1, Ordering::SeqCst);
    let prev = self.stats.live_handles.fetch_sub(1, Ordering::SeqCst);
    assert!(prev >= 1);
  }
}

// SAFETY: Delegates directly to `System` and tracks exact `(ptr, layout)` pairing.
unsafe impl Allocator for NoCloneAlloc {
  fn allocate(&self, layout: AllocLayout) -> Result<NonNull<[u8]>, AllocError> {
    assert!(layout.size() > 0, "NoCloneAlloc saw 0-byte allocate");
    let block = System.allocate(layout)?;
    self
      .stats
      .table
      .lock()
      .unwrap()
      .record_alloc(block.cast::<u8>().addr().get(), layout);
    Ok(block)
  }

  unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: AllocLayout) {
    assert!(layout.size() > 0, "NoCloneAlloc saw 0-byte deallocate");
    self
      .stats
      .table
      .lock()
      .unwrap()
      .record_dealloc(ptr.addr().get(), layout);
    // SAFETY: Exact `(ptr, layout)` was verified in `record_dealloc`.
    unsafe { System.deallocate(ptr, layout) };
  }
}

// Allocators more aligned than the header, with a size and without one.

#[repr(C, align(64))]
struct Aligned64Alloc {
  tag: u64,
  stats: Arc<CountingStats>,
}

impl Aligned64Alloc {
  fn with_stats(stats: &Arc<CountingStats>, tag: u64) -> Self {
    stats.live_handles.fetch_add(1, Ordering::SeqCst);
    Self {
      tag,
      stats: Arc::clone(stats),
    }
  }
}

impl Drop for Aligned64Alloc {
  fn drop(&mut self) {
    assert_ne!(self.tag, u64::MAX);
    self.stats.drops.fetch_add(1, Ordering::SeqCst);
    let prev = self.stats.live_handles.fetch_sub(1, Ordering::SeqCst);
    assert!(prev >= 1);
  }
}

// SAFETY: Delegates directly to `System` and checks exact `(ptr, layout)` pairing.
unsafe impl Allocator for Aligned64Alloc {
  fn allocate(&self, layout: AllocLayout) -> Result<NonNull<[u8]>, AllocError> {
    assert!(ptr::from_ref(self).addr().is_multiple_of(64));
    assert!(layout.size() > 0, "Aligned64Alloc saw 0-byte allocate");
    let block = System.allocate(layout)?;
    self
      .stats
      .table
      .lock()
      .unwrap()
      .record_alloc(block.cast::<u8>().addr().get(), layout);
    Ok(block)
  }

  unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: AllocLayout) {
    assert!(ptr::from_ref(self).addr().is_multiple_of(64));
    assert!(layout.size() > 0, "Aligned64Alloc saw 0-byte deallocate");
    self
      .stats
      .table
      .lock()
      .unwrap()
      .record_dealloc(ptr.addr().get(), layout);
    // SAFETY: Exact `(ptr, layout)` was verified in `record_dealloc`.
    unsafe { System.deallocate(ptr, layout) };
  }
}

#[repr(align(64))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct AlignedZstAlloc;

const _: () = {
  assert!(size_of::<AlignedZstAlloc>() == 0);
  assert!(align_of::<AlignedZstAlloc>() == 64);
  assert!(!core::mem::needs_drop::<AlignedZstAlloc>());
};

// SAFETY: Delegates directly to `System` without touching `Global`.
unsafe impl Allocator for AlignedZstAlloc {
  fn allocate(&self, layout: AllocLayout) -> Result<NonNull<[u8]>, AllocError> {
    assert!(ptr::from_ref(self).addr().is_multiple_of(64));
    assert!(layout.size() > 0, "AlignedZstAlloc saw 0-byte allocate");
    System.allocate(layout)
  }

  unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: AllocLayout) {
    assert!(ptr::from_ref(self).addr().is_multiple_of(64));
    assert!(layout.size() > 0, "AlignedZstAlloc saw 0-byte deallocate");
    // SAFETY: Caller passes the exact pointer and layout obtained from `allocate`.
    unsafe { System.deallocate(ptr, layout) };
  }
}

#[repr(C)]
struct Wide64ByteAlloc([u64; 8]);

// SAFETY: Never allocates; used for 1-word handle layout assertions.
unsafe impl Allocator for Wide64ByteAlloc {
  fn allocate(&self, _layout: AllocLayout) -> Result<NonNull<[u8]>, AllocError> {
    let _ = self.0[0];
    Err(AllocError)
  }

  unsafe fn deallocate(&self, _ptr: NonNull<u8>, _layout: AllocLayout) {
    unreachable!("Wide64ByteAlloc never allocates")
  }
}

#[repr(align(128))]
#[derive(Debug, Clone, PartialEq, Eq)]
struct Aligned128(u64);

#[repr(align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AlignedZst;

#[cfg(any(feature = "std", feature = "alloc"))]
mod heap_allocators {
  use super::*;

  const SLAB_BYTES: usize = 16 * 1024;
  const SLAB_ALIGN: usize = 256;

  fn slab_layout() -> AllocLayout {
    AllocLayout::from_size_align(SLAB_BYTES, SLAB_ALIGN).unwrap()
  }

  struct SlabInner {
    base: NonNull<u8>,
    offset: usize,
    live: [Option<(usize, AllocLayout)>; 128],
    live_count: usize,
  }

  // SAFETY: `SlabInner` is accessed only behind `Mutex`, and `base` owns an independent heap slab.
  unsafe impl Send for SlabInner {}

  struct Slab {
    id: usize,
    inner: Mutex<SlabInner>,
  }

  static NEXT_SLAB_ID: AtomicUsize = AtomicUsize::new(1);

  impl Slab {
    fn new() -> Arc<Self> {
      let base = System
        .allocate(slab_layout())
        .expect("system slab allocation")
        .cast::<u8>();
      let slab = Arc::new(Self {
        id: NEXT_SLAB_ID.fetch_add(1, Ordering::Relaxed),
        inner: Mutex::new(SlabInner {
          base,
          offset: 0,
          live: [None; 128],
          live_count: 0,
        }),
      });
      drop(slab.inner.lock().unwrap());
      slab
    }
  }

  impl Drop for Slab {
    fn drop(&mut self) {
      let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
      let leaked = inner.live_count;
      // SAFETY: All live blocks must be freed before dropping the slab; poison and free unconditionally.
      unsafe {
        ptr::write_bytes(inner.base.as_ptr(), 0xDE, SLAB_BYTES);
        System.deallocate(inner.base, slab_layout());
      }
      if !std::thread::panicking() {
        assert_eq!(
          leaked, 0,
          "IndependentBumpArena slab {} leaked {leaked} block(s)",
          self.id
        );
      }
    }
  }

  /// An `Allocator + Clone` whose `Clone` creates a brand-new disjoint slab and whose `Drop`
  /// poisons and frees its own slab. Panics on any cross-instance deallocation.
  pub(super) struct IndependentBumpArena {
    slab: Arc<Slab>,
  }

  impl IndependentBumpArena {
    pub(super) fn new() -> Self {
      Self { slab: Slab::new() }
    }

    pub(super) fn slab_id(&self) -> usize {
      self.slab.id
    }

    pub(super) fn live_blocks(&self) -> usize {
      self.slab.inner.lock().unwrap().live_count
    }
  }

  impl Clone for IndependentBumpArena {
    fn clone(&self) -> Self {
      Self::new()
    }
  }

  // SAFETY: Allocations come from this instance's bump slab and carry strict provenance from `base`.
  unsafe impl Allocator for IndependentBumpArena {
    fn allocate(&self, layout: AllocLayout) -> Result<NonNull<[u8]>, AllocError> {
      assert!(
        layout.size() > 0,
        "IndependentBumpArena saw 0-byte allocate"
      );
      if layout.align() > SLAB_ALIGN {
        return Err(AllocError);
      }
      let mut inner = self.slab.inner.lock().unwrap();
      let align = layout.align();
      let delta = inner.offset.checked_add(align - 1).ok_or(AllocError)? & !(align - 1);
      let end = delta.checked_add(layout.size()).ok_or(AllocError)?;
      if end > SLAB_BYTES {
        return Err(AllocError);
      }
      // SAFETY: `delta + layout.size() <= SLAB_BYTES`, deriving strictly from `inner.base`.
      let raw = unsafe { inner.base.as_ptr().add(delta) };
      let slot = inner
        .live
        .iter_mut()
        .find(|entry| entry.is_none())
        .ok_or(AllocError)?;
      *slot = Some((raw.addr(), layout));
      inner.offset = end;
      inner.live_count += 1;
      let nn = NonNull::new(raw).expect("slab offset is non-null");
      Ok(NonNull::slice_from_raw_parts(nn, layout.size()))
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: AllocLayout) {
      let mut inner = self.slab.inner.lock().unwrap();
      let addr = ptr.addr().get();
      let slot = inner
        .live
        .iter_mut()
        .find(|entry| matches!(entry, Some((a, _)) if *a == addr))
        .unwrap_or_else(|| {
          panic!(
            "cross-arena or invalid deallocate on IndependentBumpArena slab {} for {addr:#x}",
            self.slab.id
          )
        });
      let (_, expected) = slot.take().unwrap();
      assert_eq!(expected, layout, "IndependentBumpArena layout mismatch");
      inner.live_count -= 1;
    }
  }

  pub(super) struct FailState {
    fail_at: usize,
    attempts: AtomicUsize,
    stats: Arc<CountingStats>,
  }

  impl FailState {
    pub(super) fn new(fail_at: usize) -> Arc<Self> {
      Arc::new(Self {
        fail_at,
        attempts: AtomicUsize::new(0),
        stats: CountingStats::new(),
      })
    }

    pub(super) fn assert_clean(&self) {
      self.stats.assert_clean();
    }
  }

  pub(super) struct FailAfterNAlloc {
    state: Arc<FailState>,
  }

  impl FailAfterNAlloc {
    pub(super) fn with_state(state: &Arc<FailState>) -> Self {
      state.stats.live_handles.fetch_add(1, Ordering::SeqCst);
      Self {
        state: Arc::clone(state),
      }
    }
  }

  impl Drop for FailAfterNAlloc {
    fn drop(&mut self) {
      self.state.stats.drops.fetch_add(1, Ordering::SeqCst);
      let prev = self.state.stats.live_handles.fetch_sub(1, Ordering::SeqCst);
      assert!(prev >= 1);
    }
  }

  // SAFETY: Delegates to `System` and fails deterministically on attempt `fail_at`.
  unsafe impl Allocator for FailAfterNAlloc {
    fn allocate(&self, layout: AllocLayout) -> Result<NonNull<[u8]>, AllocError> {
      assert!(layout.size() > 0, "FailAfterNAlloc saw 0-byte allocate");
      let attempt = self.state.attempts.fetch_add(1, Ordering::SeqCst);
      if attempt == self.state.fail_at {
        return Err(AllocError);
      }
      let block = System.allocate(layout)?;
      self
        .state
        .stats
        .table
        .lock()
        .unwrap()
        .record_alloc(block.cast::<u8>().addr().get(), layout);
      Ok(block)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: AllocLayout) {
      assert!(layout.size() > 0, "FailAfterNAlloc saw 0-byte deallocate");
      self
        .state
        .stats
        .table
        .lock()
        .unwrap()
        .record_dealloc(ptr.addr().get(), layout);
      // SAFETY: Exact `(ptr, layout)` was verified in `record_dealloc`.
      unsafe { System.deallocate(ptr, layout) };
    }
  }
}

const _: () = {
  assert!(size_of::<ThinVec<u8>>() == size_of::<usize>());
  assert!(size_of::<Option<ThinVec<u8>>>() == size_of::<usize>());
  assert!(size_of::<ThinVec<u8, CustomZstArena>>() == size_of::<usize>());
  assert!(size_of::<Option<ThinVec<u8, CustomZstArena>>>() == size_of::<usize>());
  assert!(size_of::<ThinVec<u8, CountingAlloc>>() == size_of::<usize>());
  assert!(size_of::<Option<ThinVec<u8, CountingAlloc>>>() == size_of::<usize>());
  assert!(size_of::<ThinVec<u8, NoCloneAlloc>>() == size_of::<usize>());
  assert!(size_of::<Option<ThinVec<u8, NoCloneAlloc>>>() == size_of::<usize>());
  assert!(size_of::<ThinVec<u8, Aligned64Alloc>>() == size_of::<usize>());
  assert!(size_of::<Option<ThinVec<u8, Aligned64Alloc>>>() == size_of::<usize>());
  assert!(size_of::<ThinVec<u8, AlignedZstAlloc>>() == size_of::<usize>());
  assert!(size_of::<Option<ThinVec<u8, AlignedZstAlloc>>>() == size_of::<usize>());
  assert!(size_of::<ThinVec<u8, Wide64ByteAlloc>>() == size_of::<usize>());
  assert!(size_of::<Option<ThinVec<u8, Wide64ByteAlloc>>>() == size_of::<usize>());
  assert!(size_of::<ThinVec<Aligned128, Aligned64Alloc>>() == size_of::<usize>());
  assert!(size_of::<Option<ThinVec<Aligned128, Aligned64Alloc>>>() == size_of::<usize>());
  assert!(size_of::<ThinVec<AlignedZst, Aligned64Alloc>>() == size_of::<usize>());
  assert!(size_of::<Option<ThinVec<AlignedZst, Aligned64Alloc>>>() == size_of::<usize>());
};

#[test]
fn core_tier_thin_vec_empty_new_in_covariance_and_auto_traits() {
  let stats = CountingStats::new();
  let alloc = CountingAlloc::with_stats(&stats, 1);
  let no_clone_stats = CountingStats::new();
  let no_clone = NoCloneAlloc::with_stats(&no_clone_stats, 2);
  let aligned_stats = CountingStats::new();
  let aligned = Aligned64Alloc::with_stats(&aligned_stats, 3);

  assert_zero_global_allocs(|| {
    let mut a = ThinVec::<u32, CountingAlloc>::new_in(alloc);
    assert!(a.is_empty());
    assert_eq!(a.len(), 0);
    assert_eq!(a.strong_count(), 0);
    assert!(a.allocator().is_none());
    assert!(a.as_slice().is_empty());
    let cloned = a.clone();
    assert!(ThinVec::ptr_eq(&a, &cloned));
    let taken = a.take();
    assert!(taken.is_empty());

    let b = ThinVec::<u32, NoCloneAlloc>::new_in(no_clone);
    assert!(b.is_empty());
    assert!(b.allocator().is_none());
    let b_clone = b.clone();
    assert_eq!(b, b_clone);

    let c = ThinVec::<u32, Aligned64Alloc>::new_in(aligned);
    assert!(c.is_empty());
    let wide = ThinVec::<Aligned128, Wide64ByteAlloc>::new_in(Wide64ByteAlloc([7; 8]));
    assert!(wide.is_empty());
    let az_empty = ThinVec::<AlignedZst, AlignedZstAlloc>::new_in(AlignedZstAlloc);
    assert!(az_empty.is_empty());
    assert_eq!(Aligned128(1).0, 1);
    assert_eq!(AlignedZst, AlignedZst);
    assert_eq!(a, c);
    assert_eq!(a, b);
    assert_eq!(a, ThinVec::<u32>::empty());
    assert_eq!(a, [] as [u32; 0]);
    assert_eq!(a, &[][..]);
    assert_eq!(a, packvec::Vec::<u32>::new());
    assert_eq!(a, packvec::VecMut::<u32>::new());
  });

  stats.assert_clean();
  assert_eq!(stats.clones(), 0);
  assert_eq!(stats.drops(), 1);
  no_clone_stats.assert_clean();
  assert_eq!(no_clone_stats.drops(), 1);
  aligned_stats.assert_clean();
  assert_eq!(aligned_stats.drops(), 1);

  // Covariance in both T and A.
  fn shrink_thin<'a>(
    v: ThinVec<&'static str, &'static CustomZstArena>,
  ) -> ThinVec<&'a str, &'a CustomZstArena> {
    v
  }
  static ARENA: CustomZstArena = CustomZstArena;
  let empty_ref = ThinVec::<&'static str, &'static CustomZstArena>::new_in(&ARENA);
  let narrowed = shrink_thin(empty_ref);
  assert!(narrowed.is_empty());

  // Positive auto-trait assertions.
  fn assert_send_sync<T: Send + Sync>() {}
  fn assert_unwind_safe<T: UnwindSafe + RefUnwindSafe>() {}
  fn assert_unpin<T: Unpin>() {}

  assert_send_sync::<ThinVec<String, CustomZstArena>>();
  assert_send_sync::<ThinVec<String, AlignedZstAlloc>>();
  assert_send_sync::<ThinVec<String, CountingAlloc>>();
  assert_send_sync::<ThinVec<String, NoCloneAlloc>>();
  assert_send_sync::<ThinVec<String, Aligned64Alloc>>();
  assert_unwind_safe::<ThinVec<u32, CustomZstArena>>();
  assert_unwind_safe::<ThinVec<u32, AlignedZstAlloc>>();
  assert_unpin::<ThinVec<core::marker::PhantomPinned, NoCloneAlloc>>();

  // Non-Send / non-Sync allocator compiles for single-threaded ThinVec (remains !Send + !Sync).
  struct LocalOnlyAlloc(PhantomData<*const u8>);
  // SAFETY: Never allocates.
  unsafe impl Allocator for LocalOnlyAlloc {
    fn allocate(&self, _layout: AllocLayout) -> Result<NonNull<[u8]>, AllocError> {
      Err(AllocError)
    }
    unsafe fn deallocate(&self, _ptr: NonNull<u8>, _layout: AllocLayout) {}
  }
  let local_only = ThinVec::<u8, LocalOnlyAlloc>::new_in(LocalOnlyAlloc(PhantomData));
  assert!(local_only.is_empty());

  #[cfg(feature = "serde")]
  {
    use serde_test::{Token, assert_ser_tokens};
    let empty_custom = ThinVec::<u32, CustomZstArena>::new_in(CustomZstArena);
    assert_ser_tokens(&empty_custom, &[Token::Seq { len: Some(0) }, Token::SeqEnd]);
  }

  #[cfg(feature = "vitrina")]
  {
    use vitrina::{ConstOptionViewableMut, ConstViewableMut, Viewable, ViewableMut};
    fn assert_const_mut<T: Viewable + ViewableMut + ConstViewableMut + ConstOptionViewableMut>() {}
    assert_const_mut::<ThinVec<u16, CustomZstArena>>();
    assert_const_mut::<ThinVec<u16, CountingAlloc>>();
    assert_const_mut::<ThinVec<u16, Aligned64Alloc>>();
    let mut empty_custom = ThinVec::<u16, CustomZstArena>::new_in(CustomZstArena);
    assert!(empty_custom.view().is_empty());
    assert!(empty_custom.view_mut().is_empty());
  }

  #[cfg(feature = "wasm")]
  {
    use js_sys::Uint8Array;
    use wasm_bindgen::JsValue;
    fn assert_from<Src, Dst>()
    where
      Dst: From<Src>,
    {
    }
    assert_from::<&ThinVec<u8, CustomZstArena>, Uint8Array>();
    assert_from::<ThinVec<u8, CustomZstArena>, Uint8Array>();
    assert_from::<ThinVec<u8, CustomZstArena>, JsValue>();
    assert_from::<&ThinVec<u8, CountingAlloc>, Uint8Array>();
    assert_from::<ThinVec<u8, CountingAlloc>, Uint8Array>();
    assert_from::<ThinVec<u8, CountingAlloc>, JsValue>();
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
mod local_tests {
  use super::heap_allocators::{FailAfterNAlloc, FailState, IndependentBumpArena};
  use super::*;
  use packvec::{ConversionErrorKind, Global, LocalThinVec, LocalVec, TryReserveError};
  use std::panic::{AssertUnwindSafe, catch_unwind};
  use std::rc::Rc;

  const _: () = {
    assert!(size_of::<LocalThinVec<u8>>() == size_of::<usize>());
    assert!(size_of::<Option<LocalThinVec<u8>>>() == size_of::<usize>());
    assert!(size_of::<LocalThinVec<u8, Global>>() == size_of::<usize>());
    assert!(size_of::<Option<LocalThinVec<u8, Global>>>() == size_of::<usize>());
    assert!(size_of::<LocalThinVec<u8, CustomZstArena>>() == size_of::<usize>());
    assert!(size_of::<Option<LocalThinVec<u8, CustomZstArena>>>() == size_of::<usize>());
    assert!(size_of::<LocalThinVec<u8, CountingAlloc>>() == size_of::<usize>());
    assert!(size_of::<Option<LocalThinVec<u8, CountingAlloc>>>() == size_of::<usize>());
    assert!(size_of::<LocalThinVec<u8, NoCloneAlloc>>() == size_of::<usize>());
    assert!(size_of::<Option<LocalThinVec<u8, NoCloneAlloc>>>() == size_of::<usize>());
    assert!(size_of::<LocalThinVec<u8, Aligned64Alloc>>() == size_of::<usize>());
    assert!(size_of::<Option<LocalThinVec<u8, Aligned64Alloc>>>() == size_of::<usize>());
    assert!(size_of::<LocalThinVec<u8, AlignedZstAlloc>>() == size_of::<usize>());
    assert!(size_of::<Option<LocalThinVec<u8, AlignedZstAlloc>>>() == size_of::<usize>());
    assert!(size_of::<LocalThinVec<u8, Wide64ByteAlloc>>() == size_of::<usize>());
    assert!(size_of::<Option<LocalThinVec<u8, Wide64ByteAlloc>>>() == size_of::<usize>());
    assert!(size_of::<LocalThinVec<Aligned128, Aligned64Alloc>>() == size_of::<usize>());
  };

  #[derive(Debug)]
  struct LocalDrop<'a>(&'a Cell<usize>, u32);

  impl Drop for LocalDrop<'_> {
    fn drop(&mut self) {
      self.0.set(self.0.get() + 1);
    }
  }

  #[test]
  fn local_zero_global_allocs_across_all_constructors_and_conversions() {
    let stats = CountingStats::new();
    let a1 = CountingAlloc::with_stats(&stats, 10);
    let a2 = CountingAlloc::with_stats(&stats, 20);
    let a3 = CountingAlloc::with_stats(&stats, 30);
    let a4 = CountingAlloc::with_stats(&stats, 40);
    let a5 = CountingAlloc::with_stats(&stats, 50);
    let a6 = CountingAlloc::with_stats(&stats, 60);
    let a7 = CountingAlloc::with_stats(&stats, 70);
    let a8 = CountingAlloc::with_stats(&stats, 80);
    let a9 = CountingAlloc::with_stats(&stats, 90);
    let a10 = CountingAlloc::with_stats(&stats, 100);
    let a11 = CountingAlloc::with_stats(&stats, 110);

    assert_zero_global_allocs(|| {
      // Empty inputs drop allocator with zero allocations.
      let e1 = LocalThinVec::<u32, CountingAlloc>::new_in(a1);
      let e2 = LocalThinVec::<u32, CountingAlloc>::try_from_slice_in(&[], a2).unwrap();
      let e3 = LocalThinVec::<u32, CountingAlloc>::try_from_exact_iter_in(core::iter::empty(), a3)
        .unwrap();
      let e4 =
        LocalThinVec::<u32, CountingAlloc>::try_from_iter_in((0..5).filter(|_| false), a4).unwrap();
      let e5 = LocalThinVec::<u32, CountingAlloc>::from_iter_in(core::iter::empty(), a5);
      let mut spare_empty = std::vec::Vec::<u32, CountingAlloc>::with_capacity_in(8, a6);
      spare_empty.clear();
      let e6 = LocalThinVec::try_from_vec(spare_empty).unwrap();
      for h in [&e1, &e2, &e3, &e4, &e5, &e6] {
        assert!(h.is_empty());
        assert!(h.allocator().is_none());
        assert_eq!(h.strong_count(), 0);
      }

      // Non-empty slice, exact iter, filtered iter, StdVec, Box<[T], A>.
      let s = LocalThinVec::from_slice_in(&[1u32, 2, 3, 4], a7);
      assert_eq!(s.as_slice(), &[1, 2, 3, 4]);
      assert_eq!(s.allocator().unwrap().id(), 70);
      let s_clone = s.clone();
      assert_eq!(s.strong_count(), 2);
      drop(s_clone);
      assert_eq!(s.strong_count(), 1);
      assert_eq!(s.as_slice(), &[1, 2, 3, 4]);

      let from_exact = LocalThinVec::from_exact_iter_in([10u32, 20, 30], a8);
      assert_eq!(from_exact.as_slice(), &[10, 20, 30]);
      assert_eq!(from_exact.allocator().unwrap().id(), 80);

      // The filter hides the length, so a scratch vector grows in `a9`.
      let from_iter =
        LocalThinVec::try_from_iter_in((0..64u32).filter(|v| v.is_multiple_of(2)), a9).unwrap();
      assert_eq!(from_iter.len(), 32);
      assert_eq!(from_iter.allocator().unwrap().id(), 90);
      assert!(from_iter.iter().copied().eq((0..64u32).step_by(2)));

      let from_iter_infallible =
        LocalThinVec::from_iter_in((0..20u32).filter(|v| v.is_multiple_of(3)), a10);
      assert!(
        from_iter_infallible
          .iter()
          .copied()
          .eq((0..20u32).step_by(3))
      );
      assert_eq!(from_iter_infallible.allocator().unwrap().id(), 100);

      let mut boxed_src = std::vec::Vec::with_capacity_in(3, a11);
      boxed_src.extend_from_slice(&[7u32, 8, 9]);
      let from_box = LocalThinVec::try_from_boxed_slice(boxed_src.into_boxed_slice()).unwrap();
      assert_eq!(from_box.as_slice(), &[7, 8, 9]);
      assert_eq!(from_box.allocator().unwrap().id(), 110);
    });

    stats.assert_clean();
    assert_eq!(stats.clones(), 0, "LocalThinVec must never clone A");
    assert_eq!(stats.drops(), 11);
    assert!(stats.total_allocs() > 0);
  }

  #[test]
  fn local_no_clone_and_box_and_mut_ref_allocators() {
    let stats = CountingStats::new();
    let a1 = NoCloneAlloc::with_stats(&stats, 0xAA);
    let a2 = NoCloneAlloc::with_stats(&stats, 0xBB);
    let boxed_alloc = Box::new(NoCloneAlloc::with_stats(&stats, 0xCC));

    assert_zero_global_allocs(|| {
      let drops = Cell::new(0);
      let thin = LocalThinVec::from_exact_iter_in(
        [
          LocalDrop(&drops, 1),
          LocalDrop(&drops, 2),
          LocalDrop(&drops, 3),
        ],
        a1,
      );
      assert_eq!(thin.allocator().unwrap().tag(), 0xAA);
      let clone = thin.clone();
      assert_eq!(thin.strong_count(), 2);
      drop(clone);
      assert_eq!(thin.len(), 3);
      assert_eq!(drops.get(), 0);
      drop(thin);
      assert_eq!(drops.get(), 3);

      let s = LocalThinVec::from_slice_in(&[1u8, 2, 3, 4], a2);
      assert_eq!(s.allocator().unwrap().tag(), 0xBB);
      drop(s);

      // `&mut NoCloneAlloc` as allocator (`&mut A: Allocator`).
      let mut local_arena = NoCloneAlloc::with_stats(&stats, 0xDD);
      {
        let mut_thin = LocalThinVec::from_slice_in(&[9u16, 8, 7], &mut local_arena);
        let peer = mut_thin.clone();
        assert_eq!(mut_thin.allocator().unwrap().tag(), 0xDD);
        drop(peer);
        assert_eq!(mut_thin.as_slice(), &[9, 8, 7]);
        drop(mut_thin);
      }
      drop(local_arena);
    });

    // `Box<NoCloneAlloc>` exercises `Unique`/`noalias` pointer handling under Miri SB & TB.
    let boxed_thin = LocalThinVec::from_slice_in(&[11u32, 22, 33], boxed_alloc);
    assert_eq!(boxed_thin.allocator().unwrap().tag(), 0xCC);
    let boxed_peer = boxed_thin.clone();
    drop(boxed_thin);
    assert_eq!(boxed_peer.as_slice(), &[11, 22, 33]);
    assert_eq!(boxed_peer.allocator().unwrap().tag(), 0xCC);
    drop(boxed_peer);

    stats.assert_clean();
    assert_eq!(stats.drops(), 4);
  }

  #[test]
  fn local_independent_bump_arena_never_cross_deallocates() {
    let arena_a = IndependentBumpArena::new();
    let id_a = arena_a.slab_id();
    let arena_b = arena_a.clone();
    assert_ne!(id_a, arena_b.slab_id());

    let h1 = LocalThinVec::from_slice_in(&[100u32, 200, 300], arena_a);
    let h2 = h1.clone();
    assert_eq!(h1.allocator().unwrap().slab_id(), id_a);
    drop(h1);
    assert_eq!(h2.as_slice(), &[100, 200, 300]);
    assert_eq!(h2.allocator().unwrap().slab_id(), id_a);
    assert_eq!(h2.allocator().unwrap().live_blocks(), 1);
    drop(h2);
  }

  #[test]
  fn local_over_aligned_and_zst_combinations() {
    let stats = CountingStats::new();
    let a1 = Aligned64Alloc::with_stats(&stats, 1);
    let a2 = Aligned64Alloc::with_stats(&stats, 2);
    let a3 = Aligned64Alloc::with_stats(&stats, 3);
    let a4 = Aligned64Alloc::with_stats(&stats, 4);
    let a5 = Aligned64Alloc::with_stats(&stats, 5);

    assert_zero_global_allocs(|| {
      let bytes = LocalThinVec::from_slice_in(&[1u8, 2, 3, 4, 5], a1);
      assert_eq!(bytes.as_slice(), &[1, 2, 3, 4, 5]);
      assert!(
        ptr::from_ref(bytes.allocator().unwrap())
          .addr()
          .is_multiple_of(64)
      );
      assert_eq!(bytes.allocator().unwrap().tag, 1);

      let aligned128 = LocalThinVec::from_slice_in(&[Aligned128(11), Aligned128(22)], a2);
      assert!(aligned128.as_slice().as_ptr().addr().is_multiple_of(128));
      assert!(
        ptr::from_ref(aligned128.allocator().unwrap())
          .addr()
          .is_multiple_of(64)
      );
      assert_eq!(aligned128.as_slice(), &[Aligned128(11), Aligned128(22)]);

      let zst = LocalThinVec::from_slice_in(&[(); 7], a3);
      assert_eq!(zst.len(), 7);
      assert!(
        ptr::from_ref(zst.allocator().unwrap())
          .addr()
          .is_multiple_of(64)
      );
      assert_eq!(zst.allocator().unwrap().tag, 3);

      let aligned_zst = LocalThinVec::from_slice_in(&[AlignedZst; 5], a4);
      assert_eq!(aligned_zst.len(), 5);
      assert!(aligned_zst.as_slice().as_ptr().addr().is_multiple_of(64));
      assert!(
        ptr::from_ref(aligned_zst.allocator().unwrap())
          .addr()
          .is_multiple_of(64)
      );

      // ZST with Drop + stateful Aligned64Alloc.
      static LOCAL_ZST_DROPS: AtomicUsize = AtomicUsize::new(0);
      #[derive(Clone, Debug)]
      struct LocalZstDrop;
      impl Drop for LocalZstDrop {
        fn drop(&mut self) {
          LOCAL_ZST_DROPS.fetch_add(1, Ordering::SeqCst);
        }
      }
      let before = LOCAL_ZST_DROPS.load(Ordering::SeqCst);
      let zd = LocalThinVec::from_exact_iter_in((0..4).map(|_| LocalZstDrop), a5);
      assert_eq!(zd.len(), 4);
      assert_eq!(LOCAL_ZST_DROPS.load(Ordering::SeqCst), before);
      drop(zd);
      assert_eq!(LOCAL_ZST_DROPS.load(Ordering::SeqCst), before + 4);

      // AlignedZstAlloc (align 64, size 0, !needs_drop).
      let az_u8 = LocalThinVec::from_slice_in(&[9u8, 8, 7], AlignedZstAlloc);
      assert!(
        ptr::from_ref(az_u8.allocator().unwrap())
          .addr()
          .is_multiple_of(64)
      );
      let az_128 = LocalThinVec::from_slice_in(&[Aligned128(33)], AlignedZstAlloc);
      assert!(az_128.as_slice().as_ptr().addr().is_multiple_of(128));
      assert!(
        ptr::from_ref(az_128.allocator().unwrap())
          .addr()
          .is_multiple_of(64)
      );
      let az_empty_zst = LocalThinVec::from_slice_in(&[(); 3], AlignedZstAlloc);
      assert_eq!(az_empty_zst.len(), 3);

      // CustomZstArena (align 1, size 0, !needs_drop).
      let cz = LocalThinVec::from_slice_in(&[42u64, 43], CustomZstArena);
      assert_eq!(cz.as_slice(), &[42, 43]);
    });

    stats.assert_clean();
    assert_eq!(stats.drops(), 5);
  }

  #[test]
  fn local_oom_sweep_is_lossless_with_zero_leaks() {
    for fail_at in 0..=8 {
      let state = FailState::new(fail_at);
      let alloc = FailAfterNAlloc::with_state(&state);
      let res = LocalThinVec::try_from_slice_in(&[1u32, 2, 3, 4], alloc);
      if fail_at == 0 {
        assert_eq!(res, Err(TryReserveError::AllocError));
      } else {
        assert_eq!(res.unwrap().as_slice(), &[1, 2, 3, 4]);
      }
      state.assert_clean();

      let state = FailState::new(fail_at);
      let alloc = FailAfterNAlloc::with_state(&state);
      let drops = Cell::new(0);
      let res = LocalThinVec::try_from_exact_iter_in((0..4).map(|i| LocalDrop(&drops, i)), alloc);
      if fail_at == 0 {
        assert_eq!(res.unwrap_err(), TryReserveError::AllocError);
      } else {
        assert_eq!(res.unwrap().len(), 4);
      }
      assert_eq!(drops.get(), if fail_at == 0 { 0 } else { 4 });
      state.assert_clean();

      // Filtered iterator exercises multiple growth allocations plus the final block allocation.
      let state = FailState::new(fail_at);
      let alloc = FailAfterNAlloc::with_state(&state);
      let drops = Cell::new(0);
      let produced = Cell::new(0);
      let res = LocalThinVec::try_from_iter_in(
        (0..40u32).filter(|_| true).map(|i| {
          produced.set(produced.get() + 1);
          LocalDrop(&drops, i)
        }),
        alloc,
      );
      match res {
        Ok(thin) => {
          assert_eq!(thin.len(), 40);
          drop(thin);
          assert_eq!(drops.get(), 40);
        }
        Err(TryReserveError::AllocError) => {
          assert_eq!(drops.get(), produced.get());
        }
        Err(other) => panic!("unexpected error: {other:?}"),
      }
      state.assert_clean();
    }

    // A refused `try_from_vec` or `try_from_boxed_slice` hands its input back whole.
    for fail_at in 1..=3 {
      // try_from_vec: attempt 0 allocates Vec, attempt 1 allocates ThinVec block.
      let state = FailState::new(fail_at);
      let alloc = FailAfterNAlloc::with_state(&state);
      let drops = Cell::new(0);
      let mut vec = std::vec::Vec::with_capacity_in(4, alloc);
      for i in 0..4 {
        vec.push(LocalDrop(&drops, i));
      }
      let res = LocalThinVec::try_from_vec(vec);
      if fail_at == 1 {
        let error = res.unwrap_err();
        assert_eq!(error.kind(), ConversionErrorKind::AllocError);
        let returned = error.into_value();
        assert_eq!(returned.len(), 4);
        assert_eq!(drops.get(), 0);
        assert_eq!(returned[2].1, 2);
        drop(returned);
        assert_eq!(drops.get(), 4);
      } else {
        let thin = res.unwrap();
        assert_eq!(thin.len(), 4);
        drop(thin);
        assert_eq!(drops.get(), 4);
      }
      state.assert_clean();

      // try_from_boxed_slice: attempt 0 allocates Vec -> exact-cap Box<[T], A> (0 realloc),
      // attempt 1 fails ThinVec block allocation and returns Box<[T], A> untouched.
      let state = FailState::new(fail_at);
      let alloc = FailAfterNAlloc::with_state(&state);
      let drops = Cell::new(0);
      let mut vec = std::vec::Vec::with_capacity_in(3, alloc);
      for i in 0..3 {
        vec.push(LocalDrop(&drops, i));
      }
      let boxed = vec.into_boxed_slice();
      let res = LocalThinVec::try_from_boxed_slice(boxed);
      if fail_at == 1 {
        let error = res.unwrap_err();
        assert_eq!(error.kind(), ConversionErrorKind::AllocError);
        let returned = error.into_value();
        assert_eq!(returned.len(), 3);
        assert_eq!(returned[1].1, 1);
        assert_eq!(drops.get(), 0);
        drop(returned);
        assert_eq!(drops.get(), 3);
      } else {
        let thin = res.unwrap();
        assert_eq!(thin.len(), 3);
        drop(thin);
        assert_eq!(drops.get(), 3);
      }
      state.assert_clean();
    }
  }

  #[test]
  fn local_panics_in_elements_never_leak() {
    struct BombDrop<'a> {
      drops: &'a Cell<usize>,
      panic: bool,
    }
    impl Drop for BombDrop<'_> {
      fn drop(&mut self) {
        self.drops.set(self.drops.get() + 1);
        if self.panic {
          panic!("element drop panic");
        }
      }
    }

    // A panic in an element's destructor: the others are dropped, and the block is freed.
    let stats = CountingStats::new();
    let elem_drops = Cell::new(0);
    let thin = LocalThinVec::from_exact_iter_in(
      [
        BombDrop {
          drops: &elem_drops,
          panic: false,
        },
        BombDrop {
          drops: &elem_drops,
          panic: true,
        },
        BombDrop {
          drops: &elem_drops,
          panic: false,
        },
      ],
      CountingAlloc::with_stats(&stats, 1),
    );
    assert!(catch_unwind(AssertUnwindSafe(move || drop(thin))).is_err());
    assert_eq!(elem_drops.get(), 3);
    stats.assert_clean();

    // A panic in `T::clone`: the clones made so far are dropped, and the block is freed.
    struct BombClone<'a> {
      drops: &'a Cell<usize>,
      panic: bool,
    }
    impl Clone for BombClone<'_> {
      fn clone(&self) -> Self {
        if self.panic {
          panic!("clone panic");
        }
        Self {
          drops: self.drops,
          panic: false,
        }
      }
    }
    impl Drop for BombClone<'_> {
      fn drop(&mut self) {
        self.drops.set(self.drops.get() + 1);
      }
    }

    let stats = CountingStats::new();
    let clone_drops = Cell::new(0);
    let src = [
      BombClone {
        drops: &clone_drops,
        panic: false,
      },
      BombClone {
        drops: &clone_drops,
        panic: true,
      },
    ];
    assert!(
      catch_unwind(AssertUnwindSafe(|| {
        LocalThinVec::try_from_slice_in(&src, CountingAlloc::with_stats(&stats, 11))
      }))
      .is_err()
    );
    assert_eq!(clone_drops.get(), 1);
    drop(src);
    assert_eq!(clone_drops.get(), 3);
    stats.assert_clean();

    // CapacityOverflow drops CountingAlloc cleanly with zero allocations.
    assert_eq!(
      LocalThinVec::<(), CountingAlloc>::try_from_exact_iter_in(
        core::iter::repeat_n((), isize::MAX as usize + 1),
        CountingAlloc::with_stats(&stats, 12),
      ),
      Err(TryReserveError::CapacityOverflow)
    );
    stats.assert_clean();
  }

  /// Reports `len` elements, whatever `inner` yields.
  struct Dishonest<I> {
    inner: I,
    len: usize,
  }

  impl<I: Iterator> Iterator for Dishonest<I> {
    type Item = I::Item;

    fn next(&mut self) -> Option<I::Item> {
      self.inner.next()
    }
  }

  impl<I: Iterator> ExactSizeIterator for Dishonest<I> {
    fn len(&self) -> usize {
      self.len
    }
  }

  #[test]
  fn a_dishonest_length_leaks_nothing() {
    for (len, yielded) in [(3, 2), (2, 3)] {
      let stats = CountingStats::new();
      let drops = Cell::new(0);
      let elements = Dishonest {
        inner: (0..yielded).map(|i| LocalDrop(&drops, i)),
        len,
      };
      let alloc = CountingAlloc::with_stats(&stats, 13);
      let result = catch_unwind(AssertUnwindSafe(|| {
        LocalThinVec::try_from_exact_iter_in(elements, alloc)
      }));
      assert!(result.is_err());
      assert_eq!(drops.get(), yielded as usize);
      assert_eq!(stats.total_allocs(), 1);
      stats.assert_clean();
    }
  }

  #[test]
  fn a_panicking_element_in_an_unfinished_block_leaks_nothing() {
    struct Bomb<'a> {
      drops: &'a Cell<usize>,
      panic: bool,
    }
    impl Drop for Bomb<'_> {
      fn drop(&mut self) {
        self.drops.set(self.drops.get() + 1);
        if self.panic {
          panic!("element drop panic");
        }
      }
    }

    // The third element is missing, so the block is given up with two elements in it.
    let stats = CountingStats::new();
    let drops = Cell::new(0);
    let elements = Dishonest {
      inner: (0..2).map(|i| Bomb {
        drops: &drops,
        panic: i == 1,
      }),
      len: 3,
    };
    let alloc = CountingAlloc::with_stats(&stats, 14);
    let panic = catch_unwind(AssertUnwindSafe(|| {
      LocalThinVec::try_from_exact_iter_in(elements, alloc)
    }))
    .err()
    .unwrap();
    assert_eq!(panic.downcast_ref::<&str>(), Some(&"element drop panic"));
    assert_eq!(drops.get(), 2);
    assert_eq!(stats.total_allocs(), 1);
    assert_eq!(stats.drops(), 1);
    stats.assert_clean();
  }

  #[test]
  fn a_vector_over_a_unique_reference_or_a_box_is_adopted() {
    let stats = CountingStats::new();

    let mut arena = NoCloneAlloc::with_stats(&stats, 0xEE);
    let mut values = std::vec::Vec::with_capacity_in(3, &mut arena);
    values.push(1u32);
    values.push(2);
    values.push(3);
    let thin = LocalThinVec::from(values);
    assert_eq!(thin.as_slice(), &[1, 2, 3]);
    assert_eq!(thin.allocator().unwrap().tag(), 0xEE);
    drop(thin);
    assert_eq!(stats.total_allocs(), 2);
    drop(arena);
    stats.assert_clean();

    let boxed = Box::new(NoCloneAlloc::with_stats(&stats, 0xFF));
    let mut values = std::vec::Vec::with_capacity_in(3, boxed);
    values.push(4u32);
    values.push(5);
    values.push(6);
    let thin = LocalThinVec::from(values);
    assert_eq!(thin.as_slice(), &[4, 5, 6]);
    assert_eq!(thin.allocator().unwrap().tag(), 0xFF);
    drop(thin);
    assert_eq!(stats.total_allocs(), 4);
    assert_eq!(stats.drops(), 2);
    stats.assert_clean();
  }

  #[test]
  fn local_cross_allocator_comparisons_covariance_and_integrations() {
    let stats = CountingStats::new();
    let a = LocalThinVec::from_slice_in(&[1u32, 2, 3], CountingAlloc::with_stats(&stats, 1));
    let b = LocalThinVec::from_slice_in(&[1u32, 2, 3], CustomZstArena);
    let c = LocalThinVec::from_slice(&[1u32, 2, 4]);
    let mut std_v = std::vec::Vec::with_capacity_in(3, CustomZstArena);
    std_v.extend_from_slice(&[1u32, 2, 3]);
    let local_vec = LocalVec::from_rc(Rc::from([1u32, 2, 3]));

    assert_eq!(a, b);
    assert_eq!(b, a);
    assert!(a < c);
    assert_eq!(a, std_v);
    assert_eq!(std_v, a);
    assert_eq!(a, local_vec);
    assert_eq!(local_vec, a);
    assert_eq!(a, [1u32, 2, 3]);
    assert_eq!(a, &[1u32, 2, 3][..]);

    // Covariance in both T and A.
    fn shrink_local<'a>(
      v: LocalThinVec<&'static str, &'static CustomZstArena>,
    ) -> LocalThinVec<&'a str, &'a CustomZstArena> {
      v
    }
    static ARENA: CustomZstArena = CustomZstArena;
    let orig = LocalThinVec::from_slice_in(&["alpha", "beta"], &ARENA);
    let narrowed = shrink_local(orig);
    assert_eq!(narrowed.as_slice(), &["alpha", "beta"]);

    fn assert_unwind_safe<T: UnwindSafe + RefUnwindSafe>() {}
    fn assert_unpin<T: Unpin>() {}
    assert_unwind_safe::<LocalThinVec<u32, CustomZstArena>>();
    assert_unpin::<LocalThinVec<core::marker::PhantomPinned, NoCloneAlloc>>();

    #[cfg(feature = "serde")]
    {
      use serde_test::{Token, assert_ser_tokens};
      assert_ser_tokens(
        &a,
        &[
          Token::Seq { len: Some(3) },
          Token::U32(1),
          Token::U32(2),
          Token::U32(3),
          Token::SeqEnd,
        ],
      );
    }

    #[cfg(feature = "vitrina")]
    {
      use vitrina::{ConstOptionViewableMut, ConstViewableMut, Viewable, ViewableMut};
      fn assert_const_mut<T: Viewable + ViewableMut + ConstViewableMut + ConstOptionViewableMut>() {
      }
      assert_const_mut::<LocalThinVec<u32, CountingAlloc>>();
      assert_eq!(a.view(), &[1, 2, 3]);
    }

    #[cfg(feature = "wasm")]
    {
      use js_sys::Uint8Array;
      use wasm_bindgen::JsValue;
      fn assert_from<Src, Dst>()
      where
        Dst: From<Src>,
      {
      }
      assert_from::<&LocalThinVec<u8, CountingAlloc>, Uint8Array>();
      assert_from::<LocalThinVec<u8, CountingAlloc>, Uint8Array>();
      assert_from::<LocalThinVec<u8, CountingAlloc>, JsValue>();
    }

    drop(a);
    stats.assert_clean();
  }
}

#[cfg(packvec_atomic)]
mod atomic_tests {
  use super::heap_allocators::{FailAfterNAlloc, FailState, IndependentBumpArena};
  use super::*;
  use packvec::{ConversionErrorKind, Global, LocalThinVec, TryReserveError};
  use std::panic::{AssertUnwindSafe, catch_unwind};

  const _: () = {
    assert!(size_of::<ThinVec<u8, Global>>() == size_of::<usize>());
    assert!(size_of::<Option<ThinVec<u8, Global>>>() == size_of::<usize>());
  };

  #[derive(Debug)]
  struct AtomicDrop<'a>(&'a AtomicUsize, u32);

  impl Drop for AtomicDrop<'_> {
    fn drop(&mut self) {
      self.0.fetch_add(1, Ordering::SeqCst);
    }
  }

  #[test]
  fn thin_zero_global_allocs_across_all_constructors_and_conversions() {
    let stats = CountingStats::new();
    let a1 = CountingAlloc::with_stats(&stats, 10);
    let a2 = CountingAlloc::with_stats(&stats, 20);
    let a3 = CountingAlloc::with_stats(&stats, 30);
    let a4 = CountingAlloc::with_stats(&stats, 40);
    let a5 = CountingAlloc::with_stats(&stats, 50);
    let a6 = CountingAlloc::with_stats(&stats, 60);
    let a7 = CountingAlloc::with_stats(&stats, 70);
    let a8 = CountingAlloc::with_stats(&stats, 80);
    let a9 = CountingAlloc::with_stats(&stats, 90);
    let a10 = CountingAlloc::with_stats(&stats, 100);
    let a11 = CountingAlloc::with_stats(&stats, 110);

    assert_zero_global_allocs(|| {
      let e1 = ThinVec::<u32, CountingAlloc>::new_in(a1);
      let e2 = ThinVec::<u32, CountingAlloc>::try_from_slice_in(&[], a2).unwrap();
      let e3 =
        ThinVec::<u32, CountingAlloc>::try_from_exact_iter_in(core::iter::empty(), a3).unwrap();
      let e4 =
        ThinVec::<u32, CountingAlloc>::try_from_iter_in((0..5).filter(|_| false), a4).unwrap();
      let e5 = ThinVec::<u32, CountingAlloc>::from_iter_in(core::iter::empty(), a5);
      let mut spare_empty = std::vec::Vec::<u32, CountingAlloc>::with_capacity_in(8, a6);
      spare_empty.clear();
      let e6 = ThinVec::try_from_vec(spare_empty).unwrap();
      for h in [&e1, &e2, &e3, &e4, &e5, &e6] {
        assert!(h.is_empty());
        assert!(h.allocator().is_none());
        assert_eq!(h.strong_count(), 0);
      }

      let s = ThinVec::from_slice_in(&[1u32, 2, 3, 4], a7);
      assert_eq!(s.as_slice(), &[1, 2, 3, 4]);
      assert_eq!(s.allocator().unwrap().id(), 70);
      let s_clone = s.clone();
      assert_eq!(s.strong_count(), 2);
      drop(s_clone);
      assert_eq!(s.strong_count(), 1);
      assert_eq!(s.as_slice(), &[1, 2, 3, 4]);

      let from_exact = ThinVec::from_exact_iter_in([10u32, 20, 30], a8);
      assert_eq!(from_exact.as_slice(), &[10, 20, 30]);
      assert_eq!(from_exact.allocator().unwrap().id(), 80);

      let from_iter =
        ThinVec::try_from_iter_in((0..64u32).filter(|v| v.is_multiple_of(2)), a9).unwrap();
      assert_eq!(from_iter.len(), 32);
      assert_eq!(from_iter.allocator().unwrap().id(), 90);
      assert!(from_iter.iter().copied().eq((0..64u32).step_by(2)));

      let from_iter_infallible =
        ThinVec::from_iter_in((0..20u32).filter(|v| v.is_multiple_of(3)), a10);
      assert!(
        from_iter_infallible
          .iter()
          .copied()
          .eq((0..20u32).step_by(3))
      );
      assert_eq!(from_iter_infallible.allocator().unwrap().id(), 100);

      let mut boxed_src = std::vec::Vec::with_capacity_in(3, a11);
      boxed_src.extend_from_slice(&[7u32, 8, 9]);
      let from_box = ThinVec::try_from_boxed_slice(boxed_src.into_boxed_slice()).unwrap();
      assert_eq!(from_box.as_slice(), &[7, 8, 9]);
      assert_eq!(from_box.allocator().unwrap().id(), 110);
    });

    stats.assert_clean();
    assert_eq!(stats.clones(), 0, "ThinVec must never clone A");
    assert_eq!(stats.drops(), 11);
    assert!(stats.total_allocs() > 0);
  }

  #[test]
  fn thin_no_clone_box_mut_ref_and_independent_bump_arena() {
    let stats = CountingStats::new();
    let a1 = NoCloneAlloc::with_stats(&stats, 0x11);
    let boxed_alloc = Box::new(NoCloneAlloc::with_stats(&stats, 0x22));

    assert_zero_global_allocs(|| {
      let drops = AtomicUsize::new(0);
      let thin = ThinVec::from_exact_iter_in([AtomicDrop(&drops, 1), AtomicDrop(&drops, 2)], a1);
      let peer = thin.clone();
      assert_eq!(thin.allocator().unwrap().tag(), 0x11);
      drop(peer);
      assert_eq!(drops.load(Ordering::SeqCst), 0);
      drop(thin);
      assert_eq!(drops.load(Ordering::SeqCst), 2);

      let mut local_arena = NoCloneAlloc::with_stats(&stats, 0x33);
      {
        let thin_mut = ThinVec::from_slice_in(&[4u32, 5, 6], &mut local_arena);
        assert_eq!(thin_mut.as_slice(), &[4, 5, 6]);
        drop(thin_mut);
      }
      drop(local_arena);
    });

    let boxed_thin = ThinVec::from_slice_in(&[7u32, 8, 9], boxed_alloc);
    assert_eq!(boxed_thin.allocator().unwrap().tag(), 0x22);
    assert_eq!(boxed_thin.as_slice(), &[7, 8, 9]);
    drop(boxed_thin);

    stats.assert_clean();
    assert_eq!(stats.drops(), 3);

    // IndependentBumpArena: clone drops source handle while peer remains valid and frees in own slab.
    let arena_a = IndependentBumpArena::new();
    let id_a = arena_a.slab_id();
    let arena_b = arena_a.clone();
    let id_b = arena_b.slab_id();
    assert_ne!(id_a, id_b);

    let h1 = ThinVec::from_slice_in(&[1u64, 2, 3], arena_a);
    let h2 = h1.clone();
    drop(h1);
    assert_eq!(h2.as_slice(), &[1, 2, 3]);
    assert_eq!(h2.allocator().unwrap().slab_id(), id_a);
    drop(h2);
  }

  #[test]
  fn thin_over_aligned_zst_and_custom_zst_arena() {
    let stats = CountingStats::new();
    let a1 = Aligned64Alloc::with_stats(&stats, 10);
    let a2 = Aligned64Alloc::with_stats(&stats, 20);
    let a3 = Aligned64Alloc::with_stats(&stats, 30);
    let a4 = Aligned64Alloc::with_stats(&stats, 40);

    let cz_before = CUSTOM_ZST_TOTAL_ALLOCS.load(Ordering::SeqCst);

    assert_zero_global_allocs(|| {
      let bytes = ThinVec::from_slice_in(&[1u8, 2, 3], a1);
      assert!(
        ptr::from_ref(bytes.allocator().unwrap())
          .addr()
          .is_multiple_of(64)
      );
      assert_eq!(bytes.as_slice(), &[1, 2, 3]);

      let a128 = ThinVec::from_slice_in(&[Aligned128(1), Aligned128(2)], a2);
      assert!(a128.as_slice().as_ptr().addr().is_multiple_of(128));
      assert!(
        ptr::from_ref(a128.allocator().unwrap())
          .addr()
          .is_multiple_of(64)
      );
      assert_eq!(a128.as_slice(), &[Aligned128(1), Aligned128(2)]);

      let zst = ThinVec::from_slice_in(&[(); 9], a3);
      assert!(
        ptr::from_ref(zst.allocator().unwrap())
          .addr()
          .is_multiple_of(64)
      );
      assert_eq!(zst.len(), 9);
      assert_eq!(zst.allocator().unwrap().tag, 30);

      let az = ThinVec::from_slice_in(&[AlignedZst; 4], a4);
      assert!(az.as_slice().as_ptr().addr().is_multiple_of(64));
      assert!(
        ptr::from_ref(az.allocator().unwrap())
          .addr()
          .is_multiple_of(64)
      );
      assert_eq!(az.len(), 4);

      let az_alloc = ThinVec::from_slice_in(&[Aligned128(99)], AlignedZstAlloc);
      assert!(az_alloc.as_slice().as_ptr().addr().is_multiple_of(128));
      assert!(
        ptr::from_ref(az_alloc.allocator().unwrap())
          .addr()
          .is_multiple_of(64)
      );
      drop(az_alloc);

      let cz = ThinVec::from_slice_in(&[10u32, 20, 30], CustomZstArena);
      let cz_peer = cz.clone();
      drop(cz);
      assert_eq!(cz_peer.as_slice(), &[10, 20, 30]);
      drop(cz_peer);
    });

    assert!(CUSTOM_ZST_TOTAL_ALLOCS.load(Ordering::SeqCst) > cz_before);
    stats.assert_clean();
    assert_eq!(stats.drops(), 4);
  }

  #[test]
  fn thin_oom_sweep_and_panicking_elements_are_lossless_and_leak_free() {
    for fail_at in 0..=8 {
      let state = FailState::new(fail_at);
      let alloc = FailAfterNAlloc::with_state(&state);
      let res = ThinVec::try_from_slice_in(&[1u32, 2, 3, 4], alloc);
      if fail_at == 0 {
        assert_eq!(res, Err(TryReserveError::AllocError));
      } else {
        assert_eq!(res.unwrap().as_slice(), &[1, 2, 3, 4]);
      }
      state.assert_clean();

      let state = FailState::new(fail_at);
      let alloc = FailAfterNAlloc::with_state(&state);
      let drops = AtomicUsize::new(0);
      let produced = AtomicUsize::new(0);
      let res = ThinVec::try_from_iter_in(
        (0..40u32).filter(|_| true).map(|i| {
          produced.fetch_add(1, Ordering::SeqCst);
          AtomicDrop(&drops, i)
        }),
        alloc,
      );
      match res {
        Ok(thin) => {
          assert_eq!(thin.len(), 40);
          drop(thin);
          assert_eq!(drops.load(Ordering::SeqCst), 40);
        }
        Err(TryReserveError::AllocError) => {
          assert_eq!(
            drops.load(Ordering::SeqCst),
            produced.load(Ordering::SeqCst)
          );
        }
        Err(other) => panic!("unexpected error: {other:?}"),
      }
      state.assert_clean();
    }

    // A refused `try_from_vec` or `try_from_boxed_slice` hands its input back whole.
    for fail_at in 1..=2 {
      let state = FailState::new(fail_at);
      let alloc = FailAfterNAlloc::with_state(&state);
      let drops = AtomicUsize::new(0);
      let mut vec = std::vec::Vec::with_capacity_in(3, alloc);
      for i in 0..3 {
        vec.push(AtomicDrop(&drops, i));
      }
      let res = ThinVec::try_from_vec(vec);
      if fail_at == 1 {
        let error = res.unwrap_err();
        assert_eq!(error.kind(), ConversionErrorKind::AllocError);
        let returned = error.into_value();
        assert_eq!(returned.len(), 3);
        assert_eq!(returned[1].1, 1);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        drop(returned);
        assert_eq!(drops.load(Ordering::SeqCst), 3);
      } else {
        drop(res.unwrap());
        assert_eq!(drops.load(Ordering::SeqCst), 3);
      }
      state.assert_clean();

      let state = FailState::new(fail_at);
      let alloc = FailAfterNAlloc::with_state(&state);
      let drops = AtomicUsize::new(0);
      let mut vec = std::vec::Vec::with_capacity_in(3, alloc);
      for i in 0..3 {
        vec.push(AtomicDrop(&drops, i));
      }
      let boxed = vec.into_boxed_slice();
      let res = ThinVec::try_from_boxed_slice(boxed);
      if fail_at == 1 {
        let error = res.unwrap_err();
        assert_eq!(error.kind(), ConversionErrorKind::AllocError);
        let returned = error.into_value();
        assert_eq!(returned.len(), 3);
        assert_eq!(returned[1].1, 1);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        drop(returned);
        assert_eq!(drops.load(Ordering::SeqCst), 3);
      } else {
        drop(res.unwrap());
        assert_eq!(drops.load(Ordering::SeqCst), 3);
      }
      state.assert_clean();
    }

    // A panic in an element's destructor: the others are dropped, and the block is freed.
    struct BombDrop<'a> {
      drops: &'a AtomicUsize,
      panic: bool,
    }
    impl Drop for BombDrop<'_> {
      fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
        if self.panic {
          panic!("atomic element drop panic");
        }
      }
    }

    let stats = CountingStats::new();
    let elem_drops = AtomicUsize::new(0);
    let thin = ThinVec::from_exact_iter_in(
      [
        BombDrop {
          drops: &elem_drops,
          panic: false,
        },
        BombDrop {
          drops: &elem_drops,
          panic: true,
        },
        BombDrop {
          drops: &elem_drops,
          panic: false,
        },
      ],
      CountingAlloc::with_stats(&stats, 5),
    );
    assert!(catch_unwind(AssertUnwindSafe(move || drop(thin))).is_err());
    assert_eq!(elem_drops.load(Ordering::SeqCst), 3);
    stats.assert_clean();

    // CapacityOverflow drops CountingAlloc cleanly with zero allocations.
    assert_eq!(
      ThinVec::<(), CountingAlloc>::try_from_exact_iter_in(
        core::iter::repeat_n((), isize::MAX as usize + 1),
        CountingAlloc::with_stats(&stats, 6),
      ),
      Err(TryReserveError::CapacityOverflow)
    );
    stats.assert_clean();
  }

  #[test]
  fn thin_cross_allocator_comparisons_and_serde() {
    let stats = CountingStats::new();
    let a = ThinVec::from_slice_in(&[1u32, 2, 3], CountingAlloc::with_stats(&stats, 1));
    let b = ThinVec::from_slice_in(&[1u32, 2, 3], CustomZstArena);
    let c = ThinVec::from_slice(&[1u32, 2, 4]);
    let local = LocalThinVec::from_slice_in(&[1u32, 2, 3], CustomZstArena);
    let mut std_v = std::vec::Vec::with_capacity_in(3, CustomZstArena);
    std_v.extend_from_slice(&[1u32, 2, 3]);

    assert_eq!(a, b);
    assert_eq!(b, a);
    assert!(a < c);
    assert_eq!(a, local);
    assert_eq!(local, a);
    assert_eq!(a, std_v);
    assert_eq!(std_v, a);

    #[cfg(feature = "serde")]
    {
      use serde_test::{Token, assert_ser_tokens};
      assert_ser_tokens(
        &a,
        &[
          Token::Seq { len: Some(3) },
          Token::U32(1),
          Token::U32(2),
          Token::U32(3),
          Token::SeqEnd,
        ],
      );
    }

    drop(a);
    stats.assert_clean();
  }

  #[cfg(not(target_arch = "wasm32"))]
  #[test]
  fn handles_on_many_threads_free_the_block_once() {
    let threads = if cfg!(miri) { 4 } else { 8 };
    let stats = CountingStats::new();
    let drops = AtomicUsize::new(0);
    let shared = ThinVec::from_exact_iter_in(
      (0..4).map(|i| AtomicDrop(&drops, i)),
      CountingAlloc::with_stats(&stats, 42),
    );

    // This thread gives its handle up first, so the last worker drops the elements and frees the
    // block. Nothing but the count orders that after the reads of the other workers.
    let handles: std::vec::Vec<_> = (0..threads).map(|_| shared.clone()).collect();
    drop(shared);
    std::thread::scope(|scope| {
      for handle in handles {
        scope.spawn(move || {
          let extra = handle.clone();
          assert_eq!(handle.len(), 4);
          assert_eq!(handle.allocator().unwrap().id(), 42);
          assert_eq!(handle[3].1, 3);
          drop(handle);
          assert_eq!(extra.allocator().unwrap().id(), 42);
          drop(extra);
        });
      }
    });
    assert_eq!(drops.load(Ordering::SeqCst), 4);
    stats.assert_clean();
  }
  // The handle is unwrapped while its peers run, so nothing but the count orders their reads before
  // the block is freed. With a weaker load in the check of the count, that free is a data race.
  #[cfg(not(target_arch = "wasm32"))]
  #[test]
  fn unwrapping_waits_for_the_handles_on_other_threads() {
    let threads = if cfg!(miri) { 3 } else { 8 };
    let stats = CountingStats::new();
    let drops = AtomicUsize::new(0);
    let mut handle = ThinVec::from_exact_iter_in(
      (0..3).map(|i| AtomicDrop(&drops, i)),
      CountingAlloc::with_stats(&stats, 99),
    );
    let peers: std::vec::Vec<_> = (0..threads).map(|_| handle.clone()).collect();
    let values = std::thread::scope(|scope| {
      for peer in peers {
        scope.spawn(move || {
          let extra = peer.clone();
          assert_eq!(peer.allocator().unwrap().id(), 99);
          drop(peer);
          assert_eq!(extra[1].1, 1);
          drop(extra);
        });
      }
      loop {
        match handle.try_unwrap_into_vec() {
          Ok(values) => break values,
          Err(shared) => {
            handle = shared.into_value();
            std::thread::yield_now();
          }
        }
      }
    });
    assert_eq!(values.allocator().id(), 99);
    assert!(values.iter().map(|value| value.1).eq(0..3));
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    drop(values);
    assert_eq!(drops.load(Ordering::SeqCst), 3);
    stats.assert_clean();
  }
}

// The way back into a vector, for both handles.
macro_rules! into_vectors {
  ($(#[$attr:meta])* $module:ident, $handle:ident) => {
    $(#[$attr])*
    mod $module {
      use super::heap_allocators::{FailAfterNAlloc, FailState, IndependentBumpArena};
      use super::*;
      use packvec::{$handle, ConversionErrorKind};
      use std::panic::{AssertUnwindSafe, catch_unwind};

      #[derive(Debug)]
      struct Counted<'a>(&'a AtomicUsize, u32);

      impl Drop for Counted<'_> {
        fn drop(&mut self) {
          self.0.fetch_add(1, Ordering::SeqCst);
        }
      }

      #[test]
      fn a_sole_handle_moves_its_elements_and_its_allocator_out() {
        let stats = CountingStats::new();
        let drops = AtomicUsize::new(0);
        let alloc = CountingAlloc::with_stats(&stats, 42);
        assert_zero_global_allocs(|| {
          let thin = $handle::from_exact_iter_in([Counted(&drops, 1), Counted(&drops, 2)], alloc);
          let peer = thin.clone();
          let error = thin.try_unwrap_into_vec().unwrap_err();
          assert_eq!(error.kind(), ConversionErrorKind::Unrepresentable);
          let thin = error.into_value();
          assert_eq!(thin.strong_count(), 2);
          assert_eq!(thin[0].1, 1);
          assert_eq!(peer[1].1, 2);
          drop(peer);
          assert_eq!(stats.total_allocs(), 1);

          let values = thin.try_unwrap_into_vec().unwrap();
          assert_eq!(stats.total_allocs(), 2);
          assert_eq!(values.allocator().id(), 42);
          assert!(values.iter().map(|value| value.1).eq([1, 2]));
          assert_eq!(drops.load(Ordering::SeqCst), 0);
          drop(values);
          assert_eq!(drops.load(Ordering::SeqCst), 2);
        });
        assert_eq!(stats.clones(), 0);
        assert_eq!(stats.drops(), 1);
        stats.assert_clean();

        let empty = $handle::<u32, _>::new_in(CountingAlloc::with_stats(&stats, 43));
        let error = empty.try_unwrap_into_vec().unwrap_err();
        assert_eq!(error.kind(), ConversionErrorKind::Unrepresentable);
        assert!(error.into_value().is_empty());
        stats.assert_clean();
      }

      #[test]
      fn a_refused_buffer_gives_the_handle_back() {
        // The block is request 0, and the vector's buffer request 1.
        let state = FailState::new(1);
        let drops = AtomicUsize::new(0);
        let thin = $handle::from_exact_iter_in(
          (0..3).map(|i| Counted(&drops, i)),
          FailAfterNAlloc::with_state(&state),
        );
        let data = thin.as_slice().as_ptr();
        let error = thin.try_unwrap_into_vec().unwrap_err();
        assert_eq!(error.kind(), ConversionErrorKind::AllocError);
        let thin = error.into_value();
        assert_eq!(thin.strong_count(), 1);
        assert_eq!(thin.as_slice().as_ptr(), data);
        assert!(thin.iter().map(|value| value.1).eq(0..3));
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        let values = thin.try_unwrap_into_vec().unwrap();
        assert!(values.iter().map(|value| value.1).eq(0..3));
        drop(values);
        assert_eq!(drops.load(Ordering::SeqCst), 3);
        state.assert_clean();
      }

      #[test]
      fn elements_without_a_size_or_over_aligned_move_out() {
        let stats = CountingStats::new();
        let alloc = |tag| Aligned64Alloc::with_stats(&stats, tag);

        static UNIT_DROPS: AtomicUsize = AtomicUsize::new(0);
        #[derive(Debug)]
        struct Unit;
        impl Drop for Unit {
          fn drop(&mut self) {
            UNIT_DROPS.fetch_add(1, Ordering::SeqCst);
          }
        }
        let units = $handle::from_exact_iter_in((0..4).map(|_| Unit), alloc(1));
        let units = units.try_unwrap_into_vec().unwrap();
        assert_eq!((units.len(), units.allocator().tag), (4, 1));
        assert_eq!(stats.total_allocs(), 1);
        assert_eq!(UNIT_DROPS.load(Ordering::SeqCst), 0);
        drop(units);
        assert_eq!(UNIT_DROPS.load(Ordering::SeqCst), 4);
        stats.assert_clean();

        let wide = $handle::from_slice_in(&[Aligned128(11), Aligned128(22)], alloc(2));
        let wide = wide.try_unwrap_into_vec().unwrap();
        assert!(wide.as_ptr().addr().is_multiple_of(128));
        assert_eq!(wide.as_slice(), &[Aligned128(11), Aligned128(22)]);
        drop(wide);

        let aligned_units = $handle::from_slice_in(&[AlignedZst; 5], alloc(3));
        assert_eq!(aligned_units.try_unwrap_into_vec().unwrap().len(), 5);

        let of_unit_allocator = $handle::from_slice_in(&[7u8, 8], AlignedZstAlloc);
        assert_eq!(of_unit_allocator.try_unwrap_into_vec().unwrap(), [7, 8]);
        stats.assert_clean();
      }

      // Moving a `&mut` or a `Box` out of the block asserts that it is unique.
      #[test]
      fn a_unique_reference_and_a_box_move_out_of_the_block() {
        let stats = CountingStats::new();
        let mut arena = NoCloneAlloc::with_stats(&stats, 0x5);
        let thin = $handle::from_slice_in(&[1u32, 2, 3], &mut arena);
        let values = thin.try_unwrap_into_vec().unwrap();
        assert_eq!(values, [1, 2, 3]);
        assert_eq!(values.allocator().tag(), 0x5);
        drop(values);
        drop(arena);

        let boxed = Box::new(NoCloneAlloc::with_stats(&stats, 0x6));
        let thin = $handle::from_slice_in(&[4u32, 5, 6], boxed);
        let values = thin.try_unwrap_into_vec().unwrap();
        assert_eq!(values, [4, 5, 6]);
        assert_eq!(values.allocator().tag(), 0x6);
        drop(values);
        assert_eq!(stats.drops(), 2);
        stats.assert_clean();
      }

      #[test]
      fn into_vec_in_clones_from_one_allocator_into_another() {
        let source = IndependentBumpArena::new();
        let target = IndependentBumpArena::new();
        let id = target.slab_id();
        assert_ne!(source.slab_id(), id);
        let thin = $handle::from_slice_in(&[5u16, 6, 7, 8], source);
        let peer = thin.clone();
        let values = thin.into_vec_in(target);
        assert_eq!(values, [5, 6, 7, 8]);
        assert_eq!(values.allocator().slab_id(), id);
        assert_eq!(values.allocator().live_blocks(), 1);
        assert_eq!(peer.strong_count(), 1);
        assert_eq!(peer.as_slice(), &[5, 6, 7, 8]);
        let global: std::vec::Vec<u16> = peer.into_vec_in(packvec::Global);
        assert_eq!(global, [5, 6, 7, 8]);

        let stats = CountingStats::new();
        let empty = $handle::<u32, _>::new_in(CountingAlloc::with_stats(&stats, 1));
        let values = empty.into_vec_in(CountingAlloc::with_stats(&stats, 2));
        assert!(values.is_empty());
        assert_eq!(values.allocator().id(), 2);
        assert_eq!(stats.total_allocs(), 0);
        drop(values);
        stats.assert_clean();
      }

      #[test]
      fn a_clone_that_panics_in_into_vec_in_leaks_nothing() {
        struct Bomb<'a> {
          drops: &'a AtomicUsize,
          panic: bool,
        }
        impl Clone for Bomb<'_> {
          fn clone(&self) -> Self {
            assert!(!self.panic, "clone panic");
            Self {
              drops: self.drops,
              panic: false,
            }
          }
        }
        impl Drop for Bomb<'_> {
          fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
          }
        }

        let stats = CountingStats::new();
        let drops = AtomicUsize::new(0);
        let elements = [false, true].map(|panic| Bomb {
          drops: &drops,
          panic,
        });
        let thin = $handle::from_exact_iter_in(elements, CountingAlloc::with_stats(&stats, 1));
        let alloc = CountingAlloc::with_stats(&stats, 2);
        assert!(catch_unwind(AssertUnwindSafe(move || thin.into_vec_in(alloc))).is_err());
        assert_eq!(drops.load(Ordering::SeqCst), 3);
        assert_eq!(stats.drops(), 2);
        stats.assert_clean();
      }
    }
  };
}

into_vectors!(
  #[cfg(any(feature = "std", feature = "alloc"))]
  local_into_vectors,
  LocalThinVec
);
into_vectors!(
  #[cfg(packvec_atomic)]
  atomic_into_vectors,
  ThinVec
);
