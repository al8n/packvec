//! Allocators and elements for the tests of the handles.
#![allow(dead_code, reason = "each test file uses a part of it")]

use packvec::{AllocError, Allocator};
use std::{
  alloc::{Layout, System},
  cell::Cell,
  marker::PhantomData,
  ptr::NonNull,
  sync::{
    Arc, LazyLock, Mutex, MutexGuard,
    atomic::{AtomicUsize, Ordering::SeqCst},
  },
};

struct Pages {
  // The address, the layout and the maker of each live block.
  blocks: Vec<(usize, Layout, usize)>,
  faults: Vec<String>,
  makers: usize,
  alive: usize,
  requests: usize,
  refused: Option<usize>,
  clones: usize,
  panics: Option<usize>,
}

/// What the [`Ledger`]s of one test did. It notes faults, and `check` reports them.
pub struct Book(Mutex<Pages>);

impl Book {
  pub fn new() -> Arc<Self> {
    let book = Arc::new(Self(Mutex::new(Pages {
      blocks: Vec::with_capacity(256),
      faults: Vec::new(),
      makers: 0,
      alive: 0,
      requests: 0,
      refused: None,
      clones: 0,
      panics: None,
    })));
    // On macOS the first lock allocates. After it a ledger asks the default allocator for nothing.
    drop(book.pages());
    book
  }

  fn pages(&self) -> MutexGuard<'_, Pages> {
    self.0.lock().unwrap_or_else(|error| error.into_inner())
  }

  /// An allocator with an id of its own.
  pub fn ledger(self: &Arc<Self>) -> Ledger {
    let mut pages = self.pages();
    pages.makers += 1;
    pages.alive += 1;
    Ledger {
      id: pages.makers,
      book: self.clone(),
    }
  }

  /// Refuses the request that comes after `n` more. `None` serves all.
  pub fn refuse(&self, n: Option<usize>) {
    let mut pages = self.pages();
    pages.refused = n.map(|n| pages.requests + n);
  }

  /// Panics in the clone that comes after `n` more. `None` lets all be.
  pub fn panic_in_clone(&self, n: Option<usize>) {
    let mut pages = self.pages();
    pages.panics = n.map(|n| pages.clones + n);
  }

  pub fn requests(&self) -> usize {
    self.pages().requests
  }

  pub fn live_blocks(&self) -> usize {
    self.pages().blocks.len()
  }

  /// The id of the ledger that made the block at `ptr`.
  pub fn maker<T>(&self, ptr: *const T) -> Option<usize> {
    let pages = self.pages();
    let block = pages.blocks.iter().find(|block| block.0 == ptr.addr());
    block.map(|block| block.2)
  }

  #[track_caller]
  pub fn no_faults(&self) {
    let pages = self.pages();
    assert!(pages.faults.is_empty(), "{:#?}", pages.faults);
  }

  /// No fault, no live block and no live allocator.
  #[track_caller]
  pub fn check(&self) {
    self.no_faults();
    let pages = self.pages();
    assert!(pages.blocks.is_empty(), "live blocks: {:?}", pages.blocks);
    assert_eq!(pages.alive, 0, "live allocators");
  }
}

/// Memory from `System`, recorded in a [`Book`]. A clone is another allocator, with an id of its own,
/// which may not free what this one made.
pub struct Ledger {
  id: usize,
  book: Arc<Book>,
}

impl Ledger {
  pub fn id(&self) -> usize {
    self.id
  }
}

impl Clone for Ledger {
  fn clone(&self) -> Self {
    let clone = {
      let mut pages = self.book.pages();
      pages.clones += 1;
      pages.clones - 1
    };
    let panics = self.book.pages().panics;
    assert_ne!(Some(clone), panics, "allocator clone panic");
    self.book.ledger()
  }
}

impl Drop for Ledger {
  fn drop(&mut self) {
    let mut pages = self.book.pages();
    pages.alive -= 1;
    let left = pages
      .blocks
      .iter()
      .filter(|block| block.2 == self.id)
      .count();
    if left != 0 {
      let fault = format!("ledger {} dropped with {left} live blocks", self.id);
      pages.faults.push(fault);
    }
  }
}

// SAFETY: `System` serves every request. The book only records them, and nothing here unwinds.
unsafe impl Allocator for Ledger {
  fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
    let mut pages = self.book.pages();
    pages.requests += 1;
    if pages.refused == Some(pages.requests - 1) {
      return Err(AllocError);
    }
    if layout.size() == 0 {
      let fault = format!("ledger {} asked for no memory", self.id);
      pages.faults.push(fault);
    }
    let block = System.allocate(layout)?;
    pages.blocks.push((block.addr().get(), layout, self.id));
    Ok(block)
  }

  unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
    let mut pages = self.book.pages();
    let found = pages
      .blocks
      .iter()
      .position(|block| block.0 == ptr.addr().get());
    let made = found.map(|index| pages.blocks.swap_remove(index));
    if made != Some((ptr.addr().get(), layout, self.id)) {
      let fault = format!("ledger {} frees {layout:?}, made as {made:?}", self.id);
      pages.faults.push(fault);
    }
    if let Some((_, made, _)) = made {
      // SAFETY: `System` made the block with this layout.
      unsafe { System.deallocate(ptr, made) };
    }
  }
}

const SLAB: Layout = match Layout::from_size_align(1 << 16, 256) {
  Ok(layout) => layout,
  Err(_) => panic!("a slab's layout"),
};

/// An arena that aligns a block as far as was asked and no further. Its first `u8` block has an odd
/// address, and every third block is longer than asked. It starts again when no block is left.
pub struct Bump {
  slab: NonNull<u8>,
  offset: Cell<usize>,
  served: Cell<usize>,
  live: Cell<usize>,
}

impl Bump {
  pub fn new() -> Self {
    Self {
      slab: System.allocate(SLAB).expect("a slab").cast(),
      offset: Cell::new(1),
      served: Cell::new(0),
      live: Cell::new(0),
    }
  }

  pub fn live_blocks(&self) -> usize {
    self.live.get()
  }

  pub fn requests(&self) -> usize {
    self.served.get()
  }
}

impl Drop for Bump {
  fn drop(&mut self) {
    // SAFETY: `new` made the slab with this layout. A block in it borrows the arena.
    unsafe { System.deallocate(self.slab, SLAB) };
  }
}

// SAFETY: Each block is a part of the slab that no other live block has, and the slab lives as long as
// the arena, wherever that moves.
unsafe impl Allocator for Bump {
  fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
    let start = self.offset.get().next_multiple_of(layout.align());
    let served = self.served.get();
    let more = if served % 3 == 2 { 5 } else { 0 };
    let size = layout.size().checked_add(more).ok_or(AllocError)?;
    let end = start.checked_add(size).ok_or(AllocError)?;
    if layout.align() > SLAB.align() || end > SLAB.size() {
      return Err(AllocError);
    }
    self.offset.set(end);
    self.served.set(served + 1);
    self.live.set(self.live.get() + 1);
    // SAFETY: `start..end` lies in the slab.
    let block = unsafe { self.slab.add(start) };
    Ok(NonNull::slice_from_raw_parts(block, size))
  }

  unsafe fn deallocate(&self, _ptr: NonNull<u8>, _layout: Layout) {
    self.live.set(self.live.get() - 1);
    if self.live.get() == 0 {
      self.offset.set(1);
    }
  }
}

thread_local! {
  static THREAD_ARENA: Bump = Bump::new();
}

/// A handle without a size to an arena of this thread.
#[derive(Clone, Copy)]
pub struct TlsBump(PhantomData<*const ()>);

impl TlsBump {
  pub fn new() -> Self {
    Self(PhantomData)
  }

  pub fn live_blocks() -> usize {
    THREAD_ARENA.with(Bump::live_blocks)
  }

  /// The requests that the arena has served.
  pub fn requests() -> usize {
    THREAD_ARENA.with(|arena| arena.served.get())
  }
}

// SAFETY: The arena lives as long as the thread, and this handle and its blocks do not leave it.
unsafe impl Allocator for TlsBump {
  fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
    THREAD_ARENA.with(|arena| arena.allocate(layout))
  }

  unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
    // SAFETY: The caller's: the arena of this thread made the block.
    THREAD_ARENA.with(|arena| unsafe { arena.deallocate(ptr, layout) });
  }
}

/// Counts the drops of its [`Bomb`]s, and lets one of them panic.
pub struct Fuse {
  drops: AtomicUsize,
  panics: usize,
}

impl Fuse {
  /// The drop number `panics` panics, counted from 1.
  pub fn new(panics: usize) -> Self {
    Self {
      drops: AtomicUsize::new(0),
      panics,
    }
  }

  pub fn drops(&self) -> usize {
    self.drops.load(SeqCst)
  }
}

pub struct Bomb<'a>(pub &'a Fuse);

impl Drop for Bomb<'_> {
  fn drop(&mut self) {
    let drops = self.0.drops.fetch_add(1, SeqCst) + 1;
    assert_ne!(drops, self.0.panics, "element drop panic");
  }
}

// SAFETY: The slab is this arena's alone, and a thread that has the arena has all of it.
unsafe impl Send for Bump {}

static SHARED_ARENA: LazyLock<Mutex<Bump>> = LazyLock::new(|| Mutex::new(Bump::new()));

/// A handle without a size to one arena of the process, for tests with threads.
#[derive(Clone, Copy)]
pub struct StaticBump;

impl StaticBump {
  pub fn live_blocks() -> usize {
    SHARED_ARENA.lock().unwrap().live_blocks()
  }

  pub fn requests() -> usize {
    SHARED_ARENA.lock().unwrap().requests()
  }
}

// SAFETY: The arena lives as long as the process, and the lock gives it to one thread at a time.
unsafe impl Allocator for StaticBump {
  fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
    SHARED_ARENA.lock().unwrap().allocate(layout)
  }

  unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
    // SAFETY: The caller's: the arena made the block.
    unsafe { SHARED_ARENA.lock().unwrap().deallocate(ptr, layout) };
  }
}

/// Without a size and a destructor, and not `Clone`: a value of which there are only so many.
pub struct Token(());

impl Token {
  pub fn new() -> Self {
    Self(())
  }
}

// SAFETY: `System` serves every call.
unsafe impl Allocator for Token {
  fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
    System.allocate(layout)
  }

  unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
    // SAFETY: The caller's.
    unsafe { System.deallocate(ptr, layout) };
  }
}

static OWNED_TOKENS: AtomicUsize = AtomicUsize::new(0);

/// Without a size, and with a destructor that counts. One test uses it, which reads the count.
pub struct OwnedToken(());

impl OwnedToken {
  pub fn new() -> Self {
    OWNED_TOKENS.fetch_add(1, SeqCst);
    Self(())
  }

  pub fn live() -> usize {
    OWNED_TOKENS.load(SeqCst)
  }
}

impl Drop for OwnedToken {
  fn drop(&mut self) {
    OWNED_TOKENS.fetch_sub(1, SeqCst);
  }
}

// SAFETY: `System` serves every call.
unsafe impl Allocator for OwnedToken {
  fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
    System.allocate(layout)
  }

  unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
    // SAFETY: The caller's.
    unsafe { System.deallocate(ptr, layout) };
  }
}
