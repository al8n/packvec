//! Heap blocks: the count that shares one, and the memory that an allocator gives and takes back.
//!
//! Every call of an `Allocator` in the crate is here, but for those that std's vectors make.

#[cfg(all(packvec_atomic, not(feature = "extra-platforms")))]
pub(crate) use core::sync::atomic::AtomicUsize;
#[cfg(packvec_atomic)]
use core::sync::atomic::Ordering;
use core::{
  alloc::{AllocError, Allocator, Layout as AllocLayout},
  cell::Cell,
  mem::ManuallyDrop,
  ptr::NonNull,
};
#[cfg(all(packvec_atomic, feature = "extra-platforms"))]
pub(crate) use portable_atomic::AtomicUsize;

/// The strong count of a block: `AtomicUsize` for a handle that crosses threads, and `Cell<usize>`
/// for one that does not.
///
/// Every `&self` here must borrow the count field alone, as `&*(&raw const (*header).count)`, and
/// never come from a reference to the whole header. Once a decrement has released a reference,
/// another holder may free the block at once, while that `&self` is still live, even inside
/// `decrement`. That is sound only because both count types are interior-mutable: a shared
/// reference to interior-mutable bytes is neither `dereferenceable` for the length of a call nor
/// protected by the aliasing model, as for the count of `Arc` (rust-lang/rust#55005). A reference
/// that covered a frozen field of the header would be protected while passed to a call, and freeing
/// the block under it is undefined behaviour.
pub(crate) trait Count {
  fn new(value: usize) -> Self;
  /// `Acquire`, for an atomic count: what the other holders did with the block before they gave
  /// their references up happened before. A holder that reads 1 and that nobody can clone from owns
  /// the block alone, and may take it apart.
  fn get(&self) -> usize;
  /// Aborts the process when the count passes `isize::MAX`.
  fn increment(&self);
  /// Releases one strong reference and returns `true` if it was the last.
  ///
  /// When it returns `false`, another holder may already have freed the block, so an
  /// implementation must not touch `self` after the read-modify-write that released the reference.
  fn decrement(&self) -> bool;
}

#[cfg(packvec_atomic)]
impl Count for AtomicUsize {
  #[inline]
  fn new(value: usize) -> Self {
    AtomicUsize::new(value)
  }

  #[inline]
  fn get(&self) -> usize {
    self.load(Ordering::Acquire)
  }

  #[inline]
  fn increment(&self) {
    let old = self.fetch_add(1, Ordering::Relaxed);
    if old > isize::MAX as usize {
      count_overflow();
    }
  }

  #[inline]
  fn decrement(&self) -> bool {
    if self.fetch_sub(1, Ordering::Release) != 1 {
      // Another holder may free the block from here on, so `self` is not touched again.
      false
    } else {
      // A load and not a fence, which ThreadSanitizer does not see.
      self.load(Ordering::Acquire);
      true
    }
  }
}

impl Count for Cell<usize> {
  #[inline]
  fn new(value: usize) -> Self {
    Cell::new(value)
  }

  #[inline]
  fn get(&self) -> usize {
    self.get()
  }

  #[inline]
  fn increment(&self) {
    let old = self.get();
    if old > isize::MAX as usize {
      count_overflow();
    }
    self.set(old + 1);
  }

  #[inline]
  fn decrement(&self) -> bool {
    let old = self.get();
    debug_assert!(old >= 1);
    self.set(old - 1);
    old == 1
  }
}

#[cold]
#[inline(never)]
extern "C" fn count_overflow() -> ! {
  #[cfg(feature = "std")]
  std::process::abort();
  // A panic cannot unwind across this ABI, including in alloc-only builds.
  #[cfg(not(feature = "std"))]
  panic!("reference count overflow")
}

/// Memory from `alloc`, given back to it when this is dropped.
///
/// It borrows the allocator, so it is dropped before the allocator is, also on an unwind.
pub(crate) struct Memory<'a, A: Allocator> {
  ptr: NonNull<u8>,
  layout: AllocLayout,
  alloc: &'a A,
}

impl<'a, A: Allocator> Memory<'a, A> {
  #[inline]
  pub(crate) fn allocate(alloc: &'a A, layout: AllocLayout) -> Result<Self, AllocError> {
    let ptr = alloc.allocate(layout)?.cast::<u8>();
    debug_assert!(ptr.addr().get().is_multiple_of(layout.align()));
    Ok(Self { ptr, layout, alloc })
  }

  /// # Safety
  ///
  /// `alloc` made the block at `ptr` with `layout`, or is that allocator moved or borrowed. It does
  /// not live in the block, so an allocator that did is moved out first. The caller gives the block
  /// up: nothing uses it once this is dropped.
  #[inline]
  pub(crate) unsafe fn adopt(ptr: NonNull<u8>, layout: AllocLayout, alloc: &'a A) -> Self {
    Self { ptr, layout, alloc }
  }

  #[inline]
  pub(crate) fn layout(&self) -> AllocLayout {
    self.layout
  }

  /// The block, which the caller owns from here.
  #[inline]
  pub(crate) fn into_ptr(self) -> NonNull<u8> {
    ManuallyDrop::new(self).ptr
  }
}

impl<A: Allocator> Drop for Memory<'_, A> {
  #[inline]
  fn drop(&mut self) {
    // SAFETY: `alloc` made the block at `ptr` with `layout`: `allocate` asked it, or the caller of
    // `adopt` promised so, and that `alloc` does not live in the block. `into_ptr` forgets `self`, so
    // the block is still owned here, and nothing uses it after this.
    unsafe { self.alloc.deallocate(self.ptr, self.layout) };
  }
}

/// Grows the buffer at `base` from `old` to `new` elements, or makes it when `old` is zero. The
/// first `old` elements are in the new buffer, which may be the old one, longer. A refusal, which a
/// length past the limit of a layout is too, leaves the old buffer as it was.
///
/// # Safety
///
/// `T` has a size, and `new` is not zero and not below `old`. Where `old` is not zero, `alloc` made
/// the buffer at `base`, or is that allocator moved or borrowed, for exactly `old` elements, and the
/// caller owns it. After `Ok` the old buffer is gone.
pub(crate) unsafe fn grow<T, A: Allocator>(
  alloc: &A,
  base: NonNull<T>,
  old: usize,
  new: usize,
) -> Result<NonNull<T>, AllocError> {
  let layout = AllocLayout::array::<T>(new).map_err(|_| AllocError)?;
  if old == 0 {
    return Memory::allocate(alloc, layout).map(|memory| memory.into_ptr().cast());
  }
  let old = AllocLayout::array::<T>(old).map_err(|_| AllocError)?;
  // SAFETY: The caller's: `alloc` made the block at `base` with the layout `old`, and `layout`, of
  // the same alignment, is not smaller.
  unsafe { alloc.grow(base.cast(), old, layout) }.map(NonNull::cast)
}
