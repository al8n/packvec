//! `try_to_default_bytes` of an adopted vector that has no shared block yet: a refused block is an
//! error and leaves the handle as it was, and several borrowers at once install one header.

#![cfg(packvec_atomic)]

use packvec::{AssocInlineSize, InlineSize, TryReserveError, Vec as PVec};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicIsize, Ordering::SeqCst};
use std::sync::{Barrier, Mutex, MutexGuard, PoisonError};

type B<const N: usize> = <[u8; N] as AssocInlineSize>::Size;

// The blocks with the layout of a vector's header that are alive, in the whole process.
static HEADERS: AtomicIsize = AtomicIsize::new(0);

// `HEADERS` belongs to the process, so the tests that compare it run one after another.
static ALONE: Mutex<()> = Mutex::new(());

fn alone() -> MutexGuard<'static, ()> {
  ALONE.lock().unwrap_or_else(PoisonError::into_inner)
}

thread_local! {
  static REQUESTS: Cell<usize> = const { Cell::new(0) };
  static REFUSE: Cell<usize> = const { Cell::new(0) };
}

fn header(layout: Layout) -> bool {
  layout.size() == 4 * size_of::<usize>() && layout.align() == align_of::<usize>()
}

struct Counting;

// SAFETY: `System` serves every request that is not refused. The counters allocate nothing.
unsafe impl GlobalAlloc for Counting {
  unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
    let _ = REQUESTS.try_with(|c| c.set(c.get() + 1));
    let refuse = REFUSE
      .try_with(|c| {
        let n = c.get();
        if n == 0 {
          return false;
        }
        c.set(n - 1);
        n == 1
      })
      .unwrap_or(false);
    if refuse {
      return core::ptr::null_mut();
    }
    // SAFETY: The caller's.
    let block = unsafe { System.alloc(layout) };
    if !block.is_null() && header(layout) {
      HEADERS.fetch_add(1, SeqCst);
    }
    block
  }

  unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
    if header(layout) {
      HEADERS.fetch_sub(1, SeqCst);
    }
    // SAFETY: The caller's.
    unsafe { System.dealloc(block, layout) }
  }
}

#[global_allocator]
static G: Counting = Counting;

fn requests<R>(f: impl FnOnce() -> R) -> (R, usize) {
  let before = REQUESTS.get();
  let result = f();
  (result, REQUESTS.get() - before)
}

fn exact(len: usize) -> Vec<u8> {
  let mut data = Vec::with_capacity(len);
  data.extend((0..len).map(|i| i as u8));
  assert_eq!(data.capacity(), len);
  data
}

fn refused_then_shared<S: InlineSize>(trim: usize) {
  let len = 200;
  let headers = HEADERS.load(SeqCst);
  let data = exact(len);
  let base = data.as_ptr();
  let mut handle = PVec::<u8, S>::try_from_vec(data).ok().unwrap();
  if trim != 0 {
    handle.advance(trim);
    handle.truncate(len - 2 * trim);
  }
  let before = HEADERS.load(SeqCst);
  assert!(handle.is_unique());

  // The one request is refused: an error, and nothing has changed.
  REFUSE.set(1);
  let (refused, asked) = requests(|| handle.try_to_default_bytes());
  REFUSE.set(0);
  let fresh = trim == 0 || S::USIZE != 2 * size_of::<usize>();
  if fresh {
    assert_eq!(asked, 1, "a vector without a block asks for one");
    assert!(
      matches!(refused, Err(TryReserveError::AllocError)),
      "{refused:?}"
    );
    assert_eq!(HEADERS.load(SeqCst), before, "a refusal left a block");
  } else {
    // A trimmed two-word handle has its block already.
    assert_eq!(asked, 0);
    drop(refused.unwrap());
  }
  assert!(handle.is_unique(), "a refusal left a reference");
  assert_eq!(handle.as_slice().as_ptr(), base.wrapping_add(trim));
  assert_eq!(handle.len(), len - 2 * trim);

  // Served: the bytes are shared where they lie, and the next call asks for nothing.
  let (shared, asked) = requests(|| handle.try_to_default_bytes().unwrap());
  assert_eq!(asked, fresh as usize);
  assert_eq!(shared.as_slice().as_ptr(), base.wrapping_add(trim));
  assert_eq!(shared.as_slice(), handle.as_slice());
  assert!(!handle.is_unique() && !shared.is_unique());
  let (again, asked) = requests(|| handle.to_default_bytes());
  assert_eq!(asked, 0);
  let (peer, asked) = requests(|| handle.clone());
  assert_eq!(asked, 0);
  drop((shared, again, peer));
  assert!(handle.is_unique());
  let original = handle.try_into_vec().ok().unwrap();
  assert_eq!(original.capacity(), len);
  assert_eq!(original.as_slice(), &exact(len)[trim..len - trim]);
  drop(original);
  assert_eq!(HEADERS.load(SeqCst), headers, "a block was never freed");
}

#[test]
fn a_refused_block_is_an_error_and_changes_nothing() {
  let _alone = alone();
  for trim in [0, 3] {
    refused_then_shared::<B<16>>(trim);
    refused_then_shared::<B<24>>(trim);
    refused_then_shared::<B<32>>(trim);
    refused_then_shared::<B<0>>(trim);
    refused_then_shared::<B<40>>(trim);
    refused_then_shared::<B<136>>(trim);
  }
}

fn race<S: InlineSize>(rounds: usize, threads: usize) {
  for round in 0..rounds {
    let data = exact(64);
    let base = data.as_ptr().addr();
    let handle = PVec::<u8, S>::try_from_vec(data).ok().unwrap();
    let barrier = Barrier::new(threads);
    std::thread::scope(|scope| {
      for t in 0..threads {
        let (handle, barrier) = (&handle, &barrier);
        scope.spawn(move || {
          barrier.wait();
          for turn in 0..3 {
            match (t + turn + round) % 3 {
              0 => {
                let copy = handle.clone();
                assert_eq!(copy.as_slice().as_ptr().addr(), base);
              }
              1 => {
                let shared = handle.try_to_default_bytes().unwrap();
                assert_eq!(shared.as_slice().as_ptr().addr(), base);
                assert_eq!(shared.len(), 64);
              }
              _ => {
                // This thread's own request is refused, if it makes one.
                REFUSE.set(1);
                let result = handle.try_to_default_bytes();
                REFUSE.set(0);
                match result {
                  Ok(shared) => assert_eq!(shared.as_slice().as_ptr().addr(), base),
                  Err(error) => assert!(matches!(error, TryReserveError::AllocError)),
                }
              }
            }
          }
        });
      }
    });
    assert!(
      handle.is_unique(),
      "round {round}: a reference was left behind"
    );
    assert_eq!(handle.as_slice().as_ptr().addr(), base);
    let original = handle.try_into_vec().ok().unwrap();
    assert_eq!((original.as_ptr().addr(), original.capacity()), (base, 64));
  }
}

#[test]
fn borrowers_at_once_install_one_header() {
  let _alone = alone();
  let (rounds, threads) = if cfg!(miri) { (8, 3) } else { (3000, 4) };
  // The first rounds let the runtime make what it keeps.
  race::<B<32>>(rounds / 10 + 1, threads);
  let headers = HEADERS.load(SeqCst);
  race::<B<32>>(rounds, threads);
  race::<B<16>>(rounds, threads);
  race::<B<0>>(rounds, threads);
  race::<B<24>>(rounds, threads);
  race::<B<136>>(rounds, threads);
  assert_eq!(
    HEADERS.load(SeqCst),
    headers,
    "a header was leaked or freed twice"
  );
}
