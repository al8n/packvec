//! Heap blocks: the count that shares one, and the memory that an allocator gives and takes back.
//!
//! Every call of an `Allocator` in the crate is here, but for those that std's vectors make.
//! An allocator must not unwind, as its trait says; one that does may leak.

#[cfg(all(packvec_atomic, not(feature = "extra-platforms")))]
pub(crate) use core::sync::atomic::AtomicUsize;
#[cfg(packvec_atomic)]
use core::sync::atomic::Ordering;
use core::{
  alloc::{AllocError, Allocator, Layout as AllocLayout},
  cell::Cell,
  mem::ManuallyDrop,
  ptr::{self, NonNull},
};
#[cfg(all(packvec_atomic, feature = "extra-platforms"))]
pub(crate) use portable_atomic::AtomicUsize;

use crate::error::ConversionError;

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

/// The block of an owner that handles share, behind a table of operations of type `V`.
///
/// `repr(C)` with this order puts the table first and the count second, in one place for all of them,
/// and the allocator in one place for every `O`. So a handle that does not know the owner's type
/// reaches all three. The alignment leaves the low three bits of the block's address free for a tag.
///
/// The value does not move from when the block is made until its destructor has run, unless
/// [`Self::take`] takes it out, and no `&mut` to it is formed before that. An owner may hold the very
/// elements that it shows. As for any count, no reference covers more than one field.
#[repr(C, align(8))]
pub(crate) struct Managed<V, C, A: Allocator, O> {
  ops: *const V,
  strong: C,
  alloc: A,
  value: O,
}

impl<V, C: Count, A: Allocator, O> Managed<V, C, A, O> {
  const LAYOUT: AllocLayout = AllocLayout::new::<Self>();

  /// Memory for a block from `alloc`, or the layout that it refused.
  #[inline]
  pub(crate) fn reserve(alloc: &A) -> Result<NonNull<u8>, AllocLayout> {
    Memory::allocate(alloc, Self::LAYOUT)
      .map(Memory::into_ptr)
      .map_err(|_| Self::LAYOUT)
  }

  /// Makes a block with one reference.
  ///
  /// # Safety
  ///
  /// `memory` came from `reserve` with this `alloc`, and the caller owns it.
  #[inline]
  pub(crate) unsafe fn fill(
    memory: NonNull<u8>,
    ops: *const V,
    value: O,
    alloc: A,
  ) -> NonNull<Self> {
    let block = memory.cast::<Self>();
    // SAFETY: The caller's: fresh memory with this layout.
    unsafe {
      block.as_ptr().write(Self {
        ops,
        strong: C::new(1),
        alloc,
        value,
      });
    }
    block
  }

  /// Moves `value` and `alloc` into a new block with one reference. A refusal gives `value` back and
  /// drops `alloc`.
  #[inline]
  pub(crate) fn new(
    ops: *const V,
    value: O,
    alloc: A,
  ) -> Result<NonNull<Self>, ConversionError<O>> {
    match Self::reserve(&alloc) {
      // SAFETY: Fresh memory from `alloc`.
      Ok(memory) => Ok(unsafe { Self::fill(memory, ops, value, alloc) }),
      Err(layout) => Err(ConversionError::refused(value, layout)),
    }
  }

  /// Whether the caller's reference is the only one. If it is, and nobody can clone from it, the
  /// caller owns the block alone.
  ///
  /// # Safety
  ///
  /// The caller has a reference to the block.
  #[cfg(packvec_atomic)]
  #[inline]
  pub(crate) unsafe fn is_unique(block: NonNull<Self>) -> bool {
    // SAFETY: The caller's. The borrow covers the count alone.
    unsafe {
      let strong = &raw const (*block.as_ptr()).strong;
      (*strong).get() == 1
    }
  }

  /// # Safety
  ///
  /// The caller has a reference to the block, which outlives `'a`.
  #[inline]
  pub(crate) unsafe fn value<'a>(block: NonNull<Self>) -> &'a O {
    // SAFETY: The caller's. The field is written before the block is shared.
    unsafe {
      let value = &raw const (*block.as_ptr()).value;
      &*value
    }
  }

  /// # Safety
  ///
  /// As for `value`, and `block` is a block of any owner over this `A`: `O` is not read.
  #[inline]
  pub(crate) unsafe fn allocator<'a>(block: NonNull<Self>) -> &'a A {
    // SAFETY: The caller's. `repr(C)` puts the field in one place for every owner.
    unsafe {
      let alloc = &raw const (*block.as_ptr()).alloc;
      &*alloc
    }
  }

  /// Moves the value and the allocator out, and frees the block.
  ///
  /// # Safety
  ///
  /// The caller gives up the only reference, whether counted or already released.
  #[inline]
  pub(crate) unsafe fn take(block: NonNull<Self>) -> (O, A) {
    let this = block.as_ptr();
    // SAFETY: The caller owns the block. Each field moves out once. The allocator, which made the
    // block, is out of it before the block is freed.
    unsafe {
      let value = (&raw const (*this).value).read();
      let alloc = (&raw const (*this).alloc).read();
      drop(Memory::adopt(block.cast(), Self::LAYOUT, &alloc));
      (value, alloc)
    }
  }

  /// Gives one reference up, and says whether it was the last. The caller of the last one takes the
  /// block apart.
  ///
  /// # Safety
  ///
  /// The caller owns the reference, and after `false` does not use the block again.
  #[inline]
  pub(crate) unsafe fn decrement(block: NonNull<Self>) -> bool {
    // SAFETY: The reference keeps the block alive until `decrement` releases it. The borrow covers the
    // count alone, as `Count` requires.
    unsafe {
      let strong = &raw const (*block.as_ptr()).strong;
      (*strong).decrement()
    }
  }

  /// Gives one reference up. The last one drops the value where it lies, frees the block and drops
  /// the allocator, in that order, also when the value's destructor unwinds.
  ///
  /// # Safety
  ///
  /// The caller owns the reference, and does not use the block again.
  pub(crate) unsafe fn release(block: NonNull<Self>) {
    let this = block.as_ptr();
    // SAFETY: The caller's. After the last reference nothing else uses the block. The allocator, which
    // made the block, is out of it before the block is freed, and outlives `_memory`.
    unsafe {
      if Self::decrement(block) {
        let alloc = (&raw const (*this).alloc).read();
        let _memory = Memory::adopt(block.cast(), Self::LAYOUT, &alloc);
        ptr::drop_in_place(&raw mut (*this).value);
      }
    }
  }
}

/// An owner in its block, whose one reference this holds: dropping it drops the owner. So a panic
/// while the owner shows its elements leaks nothing.
pub(crate) struct Kept<V, C: Count, A: Allocator, O>(NonNull<Managed<V, C, A, O>>);

impl<V, C: Count, A: Allocator, O> Kept<V, C, A, O> {
  /// `ops` must be a table for exactly this kind of block. A refusal gives the owner back and drops
  /// `alloc`.
  #[inline]
  pub(crate) fn new(ops: *const V, owner: O, alloc: A) -> Result<Self, ConversionError<O>> {
    Managed::new(ops, owner, alloc).map(Self)
  }

  /// The owner, at its final address.
  #[inline]
  pub(crate) fn owner(&self) -> &O {
    // SAFETY: This has a reference to the block.
    unsafe { Managed::value(self.0) }
  }

  /// The block, whose reference stays here.
  #[inline]
  pub(crate) fn block(&self) -> NonNull<Managed<V, C, A, O>> {
    self.0
  }

  /// The owner, out of its block, which is freed. The allocator is dropped.
  pub(crate) fn into_owner(self) -> O {
    let this = ManuallyDrop::new(self);
    // SAFETY: The one reference was this one, which is not used again.
    let (owner, _) = unsafe { Managed::take(this.0) };
    owner
  }
}

impl<V, C: Count, A: Allocator, O> Drop for Kept<V, C, A, O> {
  fn drop(&mut self) {
    // SAFETY: This gives up the reference that it has.
    unsafe { Managed::release(self.0) };
  }
}

/// Adds a reference to a block of any owner, any allocator and any table.
///
/// # Safety
///
/// `block` is a live [`Managed`] whose count is a `C`, and the caller has a reference to it.
#[inline]
pub(crate) unsafe fn retain_managed<C: Count>(block: *const ()) {
  // SAFETY: `repr(C)` puts the count behind one thin pointer, whatever the other parameters are. The
  // borrow covers the count alone.
  unsafe {
    let strong = &raw const (*block.cast::<Managed<(), C, std::alloc::Global, ()>>()).strong;
    (*strong).increment();
  }
}
