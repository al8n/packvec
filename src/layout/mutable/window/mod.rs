use core::{
  alloc::{AllocError, Allocator, Layout as AllocLayout},
  marker::PhantomData,
  mem::{self, ManuallyDrop},
  ops::Range,
  ptr::{self, NonNull},
  slice,
};
use std::{alloc::handle_alloc_error, vec::Vec as StdVec};

use crate::{
  block::{self, Memory},
  error::TryReserveError,
  layout::DefaultAlloc,
};
#[cfg(packvec_atomic)]
use crate::{
  block::{AtomicUsize, Count},
  error::Refusal,
};

/// Why a request was not served: the length passes the limit of an allocation, or the allocator
/// refused this layout.
#[derive(Clone, Copy)]
pub(super) enum Refused {
  Overflow,
  Memory(AllocLayout),
}

impl Refused {
  /// Ends the operation as `std::vec::Vec` does.
  #[cold]
  #[inline(never)]
  #[track_caller]
  pub(super) fn end(self) -> ! {
    match self {
      Self::Overflow => panic!("capacity overflow"),
      Self::Memory(layout) => handle_alloc_error(layout),
    }
  }
}

impl From<Refused> for TryReserveError {
  fn from(refused: Refused) -> Self {
    match refused {
      Refused::Overflow => Self::CapacityOverflow,
      Refused::Memory(_) => Self::AllocError,
    }
  }
}

/// A buffer's address and capacity. Whoever holds it holds the allocator that made it, and its
/// elements belong to windows. It has no destructor.
///
/// Sibling windows may each shorten lifetimes and write new `T` values, so each window drops its
/// own initialized elements, using its *current* `T`.
pub(crate) struct Allocation<T> {
  base: NonNull<T>,
  capacity: usize,
}

impl<T> Allocation<T> {
  /// No memory: the buffer of a zero-sized `T`, or one without room.
  const fn empty() -> Self {
    Self {
      base: NonNull::dangling(),
      capacity: if size_of::<T>() == 0 { usize::MAX } else { 0 },
    }
  }

  /// Room for exactly `capacity` elements from `alloc`.
  ///
  /// It asks for the exact layout, as `std::vec::Vec::with_capacity` does. `try_reserve_exact`
  /// takes std's general growth path, which costs more.
  #[inline(always)]
  fn make<A: Allocator>(alloc: &A, capacity: usize) -> Result<Self, Refused> {
    if size_of::<T>() == 0 || capacity == 0 {
      return Ok(Self::empty());
    }
    let layout = AllocLayout::array::<T>(capacity).map_err(|_| Refused::Overflow)?;
    let memory = Memory::allocate(alloc, layout).map_err(|_| Refused::Memory(layout))?;
    Ok(Self {
      base: memory.into_ptr().cast(),
      capacity,
    })
  }

  /// # Safety
  ///
  /// `alloc` made the buffer, or is that allocator moved or borrowed, and nothing uses it again.
  #[inline]
  unsafe fn free<A: Allocator>(self, alloc: &A) {
    // SAFETY: The caller's.
    drop(unsafe { self.guard(alloc) });
  }

  /// Frees the buffer when it is dropped. `None` for one without memory.
  ///
  /// # Safety
  ///
  /// As for `free`, unless the guard is forgotten.
  #[inline(always)]
  unsafe fn guard<'a, A: Allocator>(&self, alloc: &'a A) -> Option<Memory<'a, A>> {
    if size_of::<T>() == 0 || self.capacity == 0 {
      return None;
    }
    // SAFETY: The buffer was made with this layout. The caller gives it up.
    unsafe {
      let layout =
        AllocLayout::from_size_align_unchecked(self.capacity * size_of::<T>(), align_of::<T>());
      Some(Memory::adopt(self.base.cast(), layout, alloc))
    }
  }

  /// # Safety
  ///
  /// `alloc` made the buffer, the caller owns it, and its first `len` elements are initialized and
  /// the caller's.
  unsafe fn into_vec<A: Allocator>(self, len: usize, alloc: A) -> StdVec<T, A> {
    // SAFETY: The caller's.
    unsafe { StdVec::from_raw_parts_in(self.base.as_ptr(), len, self.capacity, alloc) }
  }

  // The capacity grow asks for: std::vec::Vec's amortized growth, twice the capacity
  // and at least the required length and std::vec::Vec's smallest non-zero capacity,
  // but capped at the length limit, as grown_capacity is. The caller keeps
  // `len + additional` within the limit.
  fn grown_capacity(&self, len: usize, additional: usize) -> usize {
    grown_capacity::<T>(self.capacity, len + additional)
      .max(min_non_zero_capacity::<T>().min(max_len::<T>()))
  }

  /// Makes room for `additional` slots after the first `len`, which it keeps. A refusal changes
  /// nothing.
  ///
  /// # Safety
  ///
  /// `alloc` made the buffer, nothing else uses it, and `len + additional` is within the length
  /// limit.
  unsafe fn grow<A: Allocator>(
    &mut self,
    alloc: &A,
    len: usize,
    additional: usize,
  ) -> Result<(), Refused> {
    if additional <= self.capacity - len {
      return Ok(());
    }
    let capacity = self.grown_capacity(len, additional);
    // SAFETY: The caller's. The buffer is full, so `T` has a size, and the capacity rises.
    unsafe { self.grow_to(alloc, capacity) }
  }

  /// Grows the buffer to exactly `capacity` slots, and keeps those it has. A refusal changes
  /// nothing.
  ///
  /// # Safety
  ///
  /// `alloc` made the buffer, nothing else uses it, `T` has a size, and `capacity` is above the
  /// present one.
  unsafe fn grow_to<A: Allocator>(&mut self, alloc: &A, capacity: usize) -> Result<(), Refused> {
    // SAFETY: The caller's.
    match unsafe { block::grow(alloc, self.base, self.capacity, capacity) } {
      Ok(base) => {
        *self = Self { base, capacity };
        Ok(())
      }
      Err(AllocError) => Err(match AllocLayout::array::<T>(capacity) {
        Ok(layout) => Refused::Memory(layout),
        Err(_) => Refused::Overflow,
      }),
    }
  }
}

// The most elements an allocation can hold: isize::MAX bytes, or any number of
// zero-sized elements.
pub(super) const fn max_len<T>() -> usize {
  if size_of::<T>() == 0 {
    usize::MAX
  } else {
    isize::MAX as usize / size_of::<T>()
  }
}

// What an exact request's refusal stands for. Past isize::MAX bytes it is an
// overflow; otherwise the allocator failed.
pub(super) fn exact_error<T>(required: usize) -> TryReserveError {
  if required > max_len::<T>() {
    TryReserveError::CapacityOverflow
  } else {
    TryReserveError::AllocError
  }
}

// The capacity an amortized growth asks for: twice the old capacity, and at
// least the required length, but never past the length limit. std::vec::Vec doubles
// past it and then refuses, which made reserve panic, and its twin fail, on a
// length that fits. `required` must not exceed the limit.
fn grown_capacity<T>(capacity: usize, required: usize) -> usize {
  required.max(capacity.saturating_mul(2).min(max_len::<T>()))
}

// std::vec::Vec's smallest non-zero capacity, the floor of its amortized growth.
const fn min_non_zero_capacity<T>() -> usize {
  if size_of::<T>() == 1 {
    8
  } else if size_of::<T>() <= 1024 {
    4
  } else {
    1
  }
}

/// Where a window's elements lie.
enum Buffer<T, A: Allocator> {
  /// A buffer of this window alone. The allocator beside the window made it.
  Exclusive(Allocation<T>),
  /// A buffer that windows share, in a block that holds a [`Shared`]. This window has one
  /// reference to it.
  #[cfg(packvec_atomic)]
  Shared(NonNull<WindowBlock<T, A>>),
  /// Uses `A` where no buffer is shared. It has no value.
  #[cfg(not(packvec_atomic))]
  #[allow(dead_code, reason = "it has no value")]
  Never(core::convert::Infallible, PhantomData<A>),
}

/// The buffer that windows share, in the block that held the first of them. Its allocator made the
/// buffer and this block.
///
/// `allocation` changes only while one reference is left. A reference may cover `strong` alone, or
/// be short: another holder may free the block while a `&self` to the count is live, which
/// [`Count`] allows for the count field alone.
#[cfg(packvec_atomic)]
struct Shared<T, A: Allocator> {
  strong: AtomicUsize,
  allocation: Allocation<T>,
  alloc: A,
}

#[cfg(packvec_atomic)]
impl<T, A: Allocator> Shared<T, A> {
  /// Gives one reference up. The last one frees the buffer and the block, through the allocator
  /// inside, and drops that.
  ///
  /// # Safety
  ///
  /// `block` holds a `Shared`, and the caller owns one reference to it, which it does not use again.
  #[inline]
  unsafe fn release(block: NonNull<WindowBlock<T, A>>) {
    let shared = block.as_ptr().cast::<Self>();
    // SAFETY: The caller's reference keeps the block alive until `decrement` releases it. The borrow
    // covers the count alone, as `Count` requires.
    let last = unsafe {
      let strong = &raw const (*shared).strong;
      (*strong).decrement()
    };
    if last {
      // SAFETY: That was the last reference, so nothing else uses the block or the buffer, and the
      // allocator inside made both.
      unsafe {
        let (allocation, alloc) = Self::take(block);
        allocation.free(&alloc);
      }
    }
  }

  /// Moves the buffer and the allocator that made it out of the block, and frees the block alone,
  /// through that allocator.
  ///
  /// # Safety
  ///
  /// `block` holds a `Shared` that nothing else uses, and the caller does not use it again.
  unsafe fn take(block: NonNull<WindowBlock<T, A>>) -> (Allocation<T>, A) {
    let shared = block.as_ptr().cast::<Self>();
    // SAFETY: The caller owns the block. Each field moves out once. The allocator, which made the
    // block, is out of it before the block is freed.
    unsafe {
      let allocation = (&raw const (*shared).allocation).read();
      let alloc = (&raw const (*shared).alloc).read();
      drop(Memory::adopt(
        block.cast(),
        WindowBlock::<T, A>::LAYOUT,
        &alloc,
      ));
      (allocation, alloc)
    }
  }
}

/// Owns initialized elements in `owned_start..end` and exclusive access to
/// `owned_start..limit`. Advancing only changes `start`. Every live window of
/// the same allocation has a disjoint range, including its writable spare space.
///
/// It has no destructor. Whoever holds it holds its allocator beside it, and calls `release`: a
/// mutable handle, or an [`OwnedWindow`]. That allocator is the `alloc` of each method here. It made
/// an exclusive buffer, and makes the next one. A shared buffer has its own maker beside it.
pub(crate) struct Window<T, A: Allocator> {
  buffer: Buffer<T, A>,
  owned_start: usize,
  start: usize,
  end: usize,
  limit: usize,
  // Allocation's thread-safety is independent of T. This window owns actual T.
  element: PhantomData<T>,
}

impl<T, A: Allocator> Window<T, A> {
  // The window over a whole exclusive buffer whose first `end` elements are initialized.
  fn over(allocation: Allocation<T>, end: usize) -> Self {
    let limit = allocation.capacity;
    Self {
      buffer: Buffer::Exclusive(allocation),
      owned_start: 0,
      start: 0,
      end,
      limit,
      element: PhantomData,
    }
  }

  /// The window of a vector, and the vector's allocator.
  pub(super) fn from_vec(values: StdVec<T, A>) -> (Self, A) {
    let (base, len, capacity, alloc) = values.into_raw_parts_with_allocator();
    let allocation = Allocation {
      // SAFETY: std::vec::Vec always provides a non-null, aligned pointer.
      base: unsafe { NonNull::new_unchecked(base) },
      capacity,
    };
    (Self::over(allocation, len), alloc)
  }

  fn allocation(&self) -> &Allocation<T> {
    match &self.buffer {
      Buffer::Exclusive(allocation) => allocation,
      #[cfg(packvec_atomic)]
      // SAFETY: This window's reference keeps the block alive for the borrow. The field changes only
      // through `sole`, which borrows the last window mutably.
      Buffer::Shared(block) => unsafe {
        let allocation = &raw const (*block.as_ptr().cast::<Shared<T, A>>()).allocation;
        &*allocation
      },
      #[cfg(not(packvec_atomic))]
      Buffer::Never(never, _) => match *never {},
    }
  }

  /// The buffer together with the allocator that made it, or `None` while a sibling lives. `alloc`
  /// is the allocator beside this window.
  ///
  /// Everything that grows a buffer, or hands it over, asks this.
  fn sole<'a>(&'a mut self, alloc: &'a A) -> Option<(&'a mut Allocation<T>, &'a A)> {
    match &mut self.buffer {
      Buffer::Exclusive(allocation) => Some((allocation, alloc)),
      #[cfg(packvec_atomic)]
      Buffer::Shared(block) => {
        let shared = block.as_ptr().cast::<Shared<T, A>>();
        // SAFETY: This window's reference keeps the block alive. The borrow covers the count alone.
        let strong = unsafe {
          let strong = &raw const (*shared).strong;
          (*strong).get()
        };
        if strong != 1 {
          return None;
        }
        // SAFETY: The one reference is this window's, which is borrowed mutably, and a new one comes
        // only from the split of a window. The `Acquire` load came after the `Release` of each
        // sibling that is gone, so what they did with the buffer happened before.
        unsafe {
          let allocation = &raw mut (*shared).allocation;
          let alloc = &raw const (*shared).alloc;
          Some((&mut *allocation, &*alloc))
        }
      }
      #[cfg(not(packvec_atomic))]
      Buffer::Never(never, _) => match *never {},
    }
  }

  /// Drops the elements and gives the buffer up: an exclusive one is freed through `alloc`, and of
  /// a shared one a reference is released. The buffer is given up also when a destructor unwinds.
  ///
  /// # Safety
  ///
  /// `alloc` is the allocator beside this window.
  pub(super) unsafe fn release(self, alloc: &A) {
    let elements =
      ptr::slice_from_raw_parts_mut(self.ptr(self.owned_start), self.end - self.owned_start);
    let _buffer = GiveUp {
      buffer: ManuallyDrop::new(self.buffer),
      alloc,
    };
    if mem::needs_drop::<T>() {
      // SAFETY: This window owns exactly this initialized range, including consumed elements, and
      // is gone. `_buffer` keeps the buffer until they are dropped.
      unsafe { ptr::drop_in_place(elements) };
    }
  }

  fn ptr(&self, index: usize) -> *mut T {
    self.allocation().base.as_ptr().wrapping_add(index)
  }

  pub(super) fn data_ptr(&self) -> *mut T {
    self.ptr(self.start)
  }

  pub(super) fn len(&self) -> usize {
    self.end - self.start
  }

  pub(super) fn capacity(&self) -> usize {
    self.limit - self.start
  }

  pub(crate) fn as_slice(&self) -> &[T] {
    // SAFETY: The active range is initialized, and its owner is borrowed.
    unsafe { slice::from_raw_parts(self.ptr(self.start), self.len()) }
  }

  pub(super) unsafe fn set_len(&mut self, len: usize) {
    // The caller supplies initialized elements within the current capacity.
    self.end = self.start + len;
  }

  pub(super) fn advance(&mut self, count: usize) {
    assert!(count <= self.len(), "advance past end");
    self.start += count;
  }

  // SAFETY: The caller transfers ownership of this initialized, in-bounds
  // range and updates the window before any user destructor can run.
  unsafe fn drop_elements(&self, range: Range<usize>) {
    if mem::needs_drop::<T>() && !range.is_empty() {
      // SAFETY: See the caller's range invariant.
      unsafe {
        ptr::drop_in_place(ptr::slice_from_raw_parts_mut(
          self.ptr(range.start),
          range.len(),
        ))
      };
    }
  }

  pub(super) fn truncate(&mut self, len: usize) {
    if len < self.len() {
      let end = self.start + len;
      let previous = mem::replace(&mut self.end, end);
      // SAFETY: This tail was initialized and is no longer tracked.
      unsafe { self.drop_elements(end..previous) };
    }
  }

  fn compact(&mut self, floor: usize, limit: usize) {
    let old = mem::replace(&mut self.owned_start, self.start);
    // SAFETY: The consumed prefix belongs only to us; marking it released
    // first keeps the surviving window valid if an element destructor unwinds.
    unsafe { self.drop_elements(old..self.start) };
    let len = self.len();
    if floor != self.start {
      // SAFETY: Both regions belong to us and may overlap. Moving the active
      // elements into their new slots transfers their ownership exactly once.
      unsafe { ptr::copy(self.ptr(self.start), self.ptr(floor), len) };
    }
    self.owned_start = floor;
    self.start = floor;
    self.end = floor + len;
    self.limit = limit;
  }

  pub(super) fn try_reclaim(&mut self, additional: usize, alloc: &A) -> bool {
    self.reclaim(additional, false, alloc)
  }

  // Makes room in place where it can. An amortized reserve compacts only once
  // the consumed prefix is at least as long as the elements, which pays for
  // the move: sliding a full buffer forward one element at a time must not
  // move the whole active range at each append. An explicit try_reclaim can
  // always take that tradeoff.
  fn reclaim(&mut self, additional: usize, amortized: bool, alloc: &A) -> bool {
    if additional <= self.limit - self.end {
      return true;
    }
    let (floor, limit) = match self.sole(alloc) {
      Some((allocation, _)) => (0, allocation.capacity),
      None => (self.owned_start, self.limit),
    };
    // A former sibling may have released the suffix. Reopen it in place.
    if additional <= limit - self.end {
      self.limit = limit;
      return true;
    }
    let len = self.len();
    if additional > limit - floor - len || (amortized && self.start - floor < len) {
      return false;
    }
    self.compact(floor, limit);
    true
  }

  /// Makes room for `additional` elements after the end.
  ///
  /// # Safety
  ///
  /// `alloc` is the allocator beside this window.
  #[track_caller]
  pub(super) unsafe fn reserve(&mut self, additional: usize, alloc: &A) {
    // SAFETY: The caller's.
    if let Err(refused) = unsafe { self.make_room(additional, alloc) } {
      refused.end();
    }
  }

  /// `reserve`'s twin: an error where it panics or the memory is refused, and on an error the
  /// window is as it was.
  ///
  /// # Safety
  ///
  /// As for `reserve`.
  pub(super) unsafe fn try_reserve(
    &mut self,
    additional: usize,
    alloc: &A,
  ) -> Result<(), TryReserveError> {
    // SAFETY: The caller's.
    unsafe { self.make_room(additional, alloc) }.map_err(TryReserveError::from)
  }

  // Inlined into both forms, so that each has its own way out of a refusal and no value between.
  //
  // SAFETY: As for reserve.
  #[inline(always)]
  unsafe fn make_room(&mut self, additional: usize, alloc: &A) -> Result<(), Refused> {
    if self.reclaim(additional, true, alloc) {
      return Ok(());
    }
    let max = max_len::<T>();
    let (len, end, visible) = (self.len(), self.end, self.capacity());
    let required = match len.checked_add(additional) {
      Some(required) if required <= max => required,
      _ => return Err(Refused::Overflow),
    };
    if let Some((allocation, maker)) = self.sole(alloc) {
      if additional <= max - end {
        // Preserve the cursor so the geometric growth leaves room after it.
        //
        // SAFETY: `sole` lends the buffer with its maker, and `end + additional <= max`.
        unsafe { allocation.grow(maker, end, additional) }?;
        self.limit = allocation.capacity;
        return Ok(());
      }
      // The offset would put a growth in place past the length limit
      // (notably for a near-maximum ZST length). Grow, where the allocation
      // cannot already hold the request, with the slots kept in place, and
      // then compact. A refused growth leaves the window as it was.
      if additional > allocation.capacity - len {
        let capacity = allocation.grown_capacity(len, additional);
        // SAFETY: As above. The buffer is too short for a length within the limit, so `T` has a
        // size, and the capacity rises.
        unsafe { allocation.grow_to(maker, capacity) }?;
      }
      let capacity = allocation.capacity;
      self.compact(0, capacity);
      return Ok(());
    }
    // Past a live sibling: a new buffer. It is made first, so a refusal leaves this window as it
    // was. Then the elements move and the new window is in place, so an unwind out of a skipped
    // element's destructor, in `release`, meets a whole window.
    let buffer = Allocation::make(alloc, grown_capacity::<T>(visible, required))?;
    // SAFETY: The new buffer has room for `len` elements, and is `alloc`'s, as the old window's
    // allocator is.
    unsafe {
      let mut old = ptr::read(self);
      old.move_visible(&buffer);
      ptr::write(self, Self::over(buffer, len));
      old.release(alloc);
    }
    Ok(())
  }

  // Moves the visible elements to the start of `buffer`, and out of this window.
  //
  // SAFETY: `buffer` is another one, with room for them. The caller owns them there.
  unsafe fn move_visible(&mut self, buffer: &Allocation<T>) {
    let len = mem::replace(&mut self.end, self.start) - self.start;
    // SAFETY: The caller's. The elements are out of this window's range from here on.
    unsafe { ptr::copy_nonoverlapping(self.ptr(self.start), buffer.base.as_ptr(), len) };
  }

  // Ends this window at `at`, counted from its start, and returns the window from there on, over the
  // same buffer. `buffer` is a reference to it of the new window's own, and `at` is at most the
  // capacity.
  #[cfg(packvec_atomic)]
  #[inline(always)]
  fn cut(&mut self, at: usize, buffer: Buffer<T, A>) -> Self {
    debug_assert!(at <= self.capacity());
    let boundary = self.start + at;
    let part = Self {
      buffer,
      owned_start: boundary,
      start: boundary,
      end: self.end.max(boundary),
      limit: self.limit,
      element: PhantomData,
    };
    self.end = self.end.min(boundary);
    self.limit = boundary;
    part
  }

  #[cfg(packvec_atomic)]
  pub(super) fn try_unsplit(&mut self, other: &mut Self) -> bool {
    let (Buffer::Shared(left), Buffer::Shared(right)) = (&self.buffer, &other.buffer) else {
      return false;
    };
    // Compare slot indices even for ZSTs, whose pointers are all equal.
    if left != right
      || self.end != other.start
      || self.limit != other.owned_start
      || other.start != other.owned_start
    {
      return false;
    }
    self.end = other.end;
    self.limit = other.limit;
    other.owned_start = other.end;
    other.start = other.end;
    other.limit = other.end;
    true
  }
}

/// The buffer of a window that could hand it over whole, as a vector. It owns nothing.
#[cfg(packvec_atomic)]
pub(crate) struct Prefix<'a, T, A> {
  pub(crate) base: *mut T,
  /// The initialized elements from the base on. The window sees them from `start`.
  pub(crate) len: usize,
  pub(crate) capacity: usize,
  pub(crate) start: usize,
  /// The allocator that made the buffer. After a split it is not the one beside the window.
  pub(crate) maker: &'a A,
}

#[cfg(packvec_atomic)]
impl<T, A: Allocator> Window<T, A> {
  /// The whole buffer, where this window is the only one, and has every element from the base to its
  /// end. A former sibling may leave uninitialized slots before `owned_start`. `alloc` is the
  /// allocator beside this window.
  pub(super) fn prefix<'a>(&'a mut self, alloc: &'a A) -> Option<Prefix<'a, T, A>> {
    let len = self.prefix_len()?;
    let start = self.start;
    let (allocation, maker) = self.sole(alloc)?;
    Some(Prefix {
      base: allocation.base.as_ptr(),
      len,
      capacity: allocation.capacity,
      start,
      maker,
    })
  }

  /// The number of elements from the base to this window's end, where they are all its own.
  #[inline(always)]
  pub(super) fn prefix_len(&self) -> Option<usize> {
    (self.owned_start == 0).then_some(self.end)
  }

  // As `sole`, by a shared borrow. No sibling comes back, so the answer stays true.
  fn is_sole(&self) -> bool {
    match &self.buffer {
      Buffer::Exclusive(_) => true,
      // SAFETY: This window's reference keeps the block alive. The borrow covers the count alone.
      Buffer::Shared(block) => unsafe {
        let strong = &raw const (*block.as_ptr().cast::<Shared<T, A>>()).strong;
        (*strong).get() == 1
      },
    }
  }

  /// What [`OwnedWindow::into_vec_of`] needs for `len` of the elements: a new buffer from `alloc`,
  /// which the caller owns, while a sibling lives, and `None` where this window hands its own over.
  pub(crate) fn spare(&self, len: usize, alloc: &A) -> Result<Option<Allocation<T>>, Refusal> {
    if self.is_sole() {
      return Ok(None);
    }
    match Allocation::make(alloc, len) {
      Ok(buffer) => Ok(Some(buffer)),
      Err(Refused::Memory(layout)) => Err(Refusal::Memory(layout)),
      Err(Refused::Overflow) => Err(Refusal::Shape),
    }
  }
}

// Gives a window's buffer up when it is dropped, also while an element's destructor unwinds.
struct GiveUp<'a, T, A: Allocator> {
  buffer: ManuallyDrop<Buffer<T, A>>,
  alloc: &'a A,
}

impl<T, A: Allocator> Drop for GiveUp<'_, T, A> {
  #[inline]
  fn drop(&mut self) {
    // SAFETY: The buffer moves out once, here.
    match unsafe { ManuallyDrop::take(&mut self.buffer) } {
      // SAFETY: `alloc`, which was beside the window, made an exclusive buffer.
      Buffer::Exclusive(allocation) => unsafe { allocation.free(self.alloc) },
      #[cfg(packvec_atomic)]
      // SAFETY: The window had one reference, and is gone.
      Buffer::Shared(block) => unsafe { Shared::release(block) },
    }
  }
}

/// What a mutable handle points to: a window, or, once that window has been split, the buffer it
/// shares.
///
/// Both lie at the start of the block, and are reached by a cast of its pointer. A window block and
/// the allocator that made it never part: the handle that points to the one holds the other.
#[repr(C)]
pub(crate) union WindowBlock<T, A: Allocator> {
  window: ManuallyDrop<Window<T, A>>,
  #[cfg(packvec_atomic)]
  shared: ManuallyDrop<Shared<T, A>>,
}

const _: () = {
  assert!(size_of::<WindowBlock<u8, DefaultAlloc>>() == 6 * size_of::<usize>());
  assert!(align_of::<WindowBlock<u8, DefaultAlloc>>() == align_of::<usize>());
};

impl<T, A: Allocator> WindowBlock<T, A> {
  pub(super) const LAYOUT: AllocLayout = AllocLayout::new::<Self>();

  /// Memory for a block from `alloc`.
  #[inline]
  pub(super) fn reserve(alloc: &A) -> Result<Memory<'_, A>, Refused> {
    Memory::allocate(alloc, Self::LAYOUT).map_err(|_| Refused::Memory(Self::LAYOUT))
  }

  /// Writes a window into a new block.
  ///
  /// # Safety
  ///
  /// `memory` was made with `LAYOUT`, and the caller owns it.
  #[inline]
  pub(super) unsafe fn fill(memory: NonNull<u8>, window: Window<T, A>) -> NonNull<Self> {
    let block = memory.cast::<Self>();
    // SAFETY: The caller's: fresh memory for a block, whose start is a window's place.
    unsafe { block.as_ptr().cast::<Window<T, A>>().write(window) };
    block
  }

  /// A new window over a new buffer with room for exactly `capacity` elements, of which the first
  /// `len` are initialized by `fill`. Both blocks come from `alloc`.
  ///
  /// # Safety
  ///
  /// `fill` gets the start of the buffer. It initializes the first `len <= capacity` elements, which
  /// then belong to the window, and does not unwind.
  #[inline(always)]
  pub(super) unsafe fn make(
    alloc: &A,
    capacity: usize,
    len: usize,
    fill: impl FnOnce(*mut T),
  ) -> Result<NonNull<Self>, Refused> {
    // `memory` frees the block if the buffer is refused. Nothing after the buffer can fail.
    let memory = Self::reserve(alloc)?;
    let buffer = Allocation::<T>::make(alloc, capacity)?;
    fill(buffer.base.as_ptr());
    // SAFETY: Fresh memory for a block.
    Ok(unsafe { Self::fill(memory.into_ptr(), Window::over(buffer, len)) })
  }

  /// Releases the window and frees the block.
  ///
  /// # Safety
  ///
  /// `block` holds a window, `alloc` is the allocator beside it, and nothing uses the block again.
  pub(super) unsafe fn free(block: NonNull<Self>, alloc: &A) {
    // SAFETY: The caller's. The window moves out once. `_block` frees the block after the window is
    // released, also when that unwinds.
    unsafe {
      let window = block.as_ptr().cast::<Window<T, A>>().read();
      let _block = Memory::adopt(block.cast(), Self::LAYOUT, alloc);
      window.release(alloc);
    }
  }

  /// Moves the window out of its block, which is freed.
  ///
  /// # Safety
  ///
  /// `block` holds a window, `alloc` is the allocator beside it, and nothing uses the block again.
  pub(super) unsafe fn take(block: NonNull<Self>, alloc: A) -> OwnedWindow<T, A> {
    // SAFETY: The caller's. The window moves out once, before the block is freed by its maker.
    let window = unsafe {
      let window = block.as_ptr().cast::<Window<T, A>>().read();
      drop(Memory::adopt(block.cast(), Self::LAYOUT, &alloc));
      window
    };
    OwnedWindow { window, alloc }
  }
}

impl<T, A: Allocator + Clone> WindowBlock<T, A> {
  /// Splits the window in `*block` at `at`, counted from its start. Two windows then share the
  /// buffer. It answers the block of the elements from the boundary on, and the allocator that made
  /// that block. `*block` is left with the block of those before it.
  ///
  /// `*block` belongs beside `*alloc`, as this leaves both, and the answer's block beside the
  /// answer's allocator: each is the one that made it. Whoever gives `*block` away gives `*alloc`
  /// with it.
  ///
  /// A clone of an allocator may be another allocator, so the one that made a block stays with that
  /// block, and a clone serves new blocks alone:
  ///
  /// - The first split of a buffer makes two blocks, each from a clone of its own. The window moves
  ///   into the first. The block that it left becomes the [`Shared`] record of the buffer, and takes
  ///   the original allocator, which made both the buffer and this block. The new block and the clone
  ///   that made it take their places in `*block` and `*alloc`.
  /// - A later split makes one block. `*block` and `*alloc` stay, and neither is written: a move of
  ///   the handle right after it still finds the words it was built from.
  ///
  /// The clones and the requests come first, while the window is whole. If one of them unwinds,
  /// nothing has changed. After them nothing can fail.
  ///
  /// It is out of line, and generic over neither the budget nor the public form. For the default
  /// allocator it returns one word in a register.
  ///
  /// # Safety
  ///
  /// `*block` holds a window that the caller owns alone, `alloc` is the allocator beside it, and `at`
  /// is at most the window's capacity.
  #[cfg(packvec_atomic)]
  #[inline(never)]
  pub(super) unsafe fn split(
    block: &mut NonNull<Self>,
    alloc: &mut A,
    at: usize,
  ) -> (NonNull<Self>, A) {
    let rest_alloc = alloc.clone();
    let rest = match Self::reserve(&rest_alloc) {
      Ok(memory) => memory,
      Err(refused) => refused.end(),
    };
    let window = block.as_ptr().cast::<Window<T, A>>();
    // SAFETY: The caller's: `*block` holds a window. The buffer is read out by value, so nothing below
    // borrows the memory that the record is written over. It has no destructor.
    let shared = match unsafe { (&raw const (*window).buffer).read() } {
      Buffer::Exclusive(allocation) => {
        let front_alloc = alloc.clone();
        let front = match Self::reserve(&front_alloc) {
          Ok(memory) => memory.into_ptr(),
          Err(refused) => refused.end(),
        };
        // SAFETY: Nothing below unwinds. The window is read out of its block before the record is
        // written over it, and its copy of the buffer is overwritten, not dropped. The union gives the
        // record room. `front` is fresh memory for a block. The
        // record's allocator made the buffer and the block that holds the record.
        unsafe {
          let shared = *block;
          let mut moved = window.read();
          moved.buffer = Buffer::Shared(shared);
          *block = Self::fill(front, moved);
          shared.as_ptr().cast::<Shared<T, A>>().write(Shared {
            strong: Count::new(2),
            allocation,
            alloc: mem::replace(alloc, front_alloc),
          });
          shared
        }
      }
      Buffer::Shared(shared) => {
        // SAFETY: This window's reference keeps the record alive. The borrow covers the count alone.
        unsafe {
          let strong = &raw const (*shared.as_ptr().cast::<Shared<T, A>>()).strong;
          (*strong).increment();
        }
        shared
      }
    };
    // SAFETY: `*block` holds this window, which nothing else reaches, and `rest` is fresh memory for a
    // block. The two windows cover disjoint ranges of the buffer, and there are references for both.
    unsafe {
      let window = &mut *block.as_ptr().cast::<Window<T, A>>();
      let part = window.cut(at, Buffer::Shared(shared));
      (Self::fill(rest.into_ptr(), part), rest_alloc)
    }
  }

  /// As above. Without a shared buffer the elements from the boundary move into a buffer of their
  /// own, which comes from the same clone as its block. `*block` and `*alloc` stay.
  ///
  /// # Safety
  ///
  /// As above.
  #[cfg(not(packvec_atomic))]
  #[inline(never)]
  pub(super) unsafe fn split(
    block: &mut NonNull<Self>,
    alloc: &mut A,
    at: usize,
  ) -> (NonNull<Self>, A) {
    let rest_alloc = alloc.clone();
    // SAFETY: The caller's: `*block` holds a window that the caller owns alone.
    let window = unsafe { &mut *block.as_ptr().cast::<Window<T, A>>() };
    let boundary = window.start + at;
    let len = window.end.saturating_sub(boundary);
    let capacity = window.limit - boundary;
    let elements = window.ptr(boundary).cast_const();
    // SAFETY: The closure moves the `len` elements from the boundary on into a new buffer with room
    // for them. It runs last, and this window gives them up right after.
    let made = unsafe {
      Self::make(&rest_alloc, capacity, len, |data| {
        ptr::copy_nonoverlapping(elements, data, len)
      })
    };
    let rest = match made {
      Ok(rest) => rest,
      Err(refused) => refused.end(),
    };
    window.end = window.end.min(boundary);
    window.limit = boundary;
    // SAFETY: A new block, which holds a window. The buffer of a zero-sized element has more room
    // than this part of the old one had.
    unsafe { (*rest.as_ptr().cast::<Window<T, A>>()).limit = capacity };
    (rest, rest_alloc)
  }
}

/// A window outside any block, with its allocator. Dropping it releases the window.
pub(crate) struct OwnedWindow<T, A: Allocator = DefaultAlloc> {
  window: Window<T, A>,
  alloc: A,
}

impl<T, A: Allocator> OwnedWindow<T, A> {
  pub(crate) fn from_vec(values: StdVec<T, A>) -> Self {
    let (window, alloc) = Window::from_vec(values);
    Self { window, alloc }
  }

  pub(super) fn allocator(&self) -> &A {
    &self.alloc
  }

  /// Memory for the block of a window, from `alloc`, or the layout that it refused.
  #[cfg(packvec_atomic)]
  #[inline]
  pub(crate) fn reserve(alloc: &A) -> Result<NonNull<u8>, AllocLayout> {
    let layout = WindowBlock::<T, A>::LAYOUT;
    match Memory::allocate(alloc, layout) {
      Ok(memory) => Ok(memory.into_ptr()),
      Err(_) => Err(layout),
    }
  }

  /// # Safety
  ///
  /// `alloc` is the allocator beside `window`.
  #[cfg(packvec_atomic)]
  pub(crate) unsafe fn from_parts(window: Window<T, A>, alloc: A) -> Self {
    Self { window, alloc }
  }

  pub(super) fn into_parts(self) -> (Window<T, A>, A) {
    let this = ManuallyDrop::new(self);
    // SAFETY: Both fields move out once, and the destructor does not run.
    unsafe { (ptr::read(&this.window), ptr::read(&this.alloc)) }
  }

  /// The visible elements as a vector. A window that owns its buffer alone hands it over, with the
  /// allocator that made it. While a sibling lives, the elements move into a new buffer from this
  /// window's allocator.
  pub(crate) fn into_vec(mut self) -> StdVec<T, A> {
    if let Some((allocation, _)) = self.window.sole(&self.alloc) {
      let capacity = allocation.capacity;
      // This may unwind out of a skipped element, while `self` still owns the rest.
      self.window.compact(0, capacity);
      // SAFETY: The window owns the whole buffer, and its elements lie at the start of it.
      return unsafe { self.hand_over() };
    }
    let len = self.window.len();
    let buffer = match Allocation::make(&self.alloc, len) {
      Ok(buffer) => buffer,
      Err(refused) => refused.end(),
    };
    // SAFETY: The allocator beside the window made the new buffer.
    unsafe { self.move_into(buffer) }
  }

  // The visible elements in `buffer`, as a vector.
  //
  // SAFETY: `buffer` is a new one, from this window's allocator, with room for exactly them.
  #[inline(always)]
  unsafe fn move_into(self, buffer: Allocation<T>) -> StdVec<T, A> {
    let len = self.window.len();
    let (mut window, alloc) = self.into_parts();
    // SAFETY: The caller's. The vector owns the elements before the old window is released, where a
    // skipped element's destructor may unwind. The vector's allocator is the one that was beside the
    // window.
    unsafe {
      window.move_visible(&buffer);
      let values = buffer.into_vec(len, alloc);
      window.release(values.allocator());
      values
    }
  }

  /// The elements in `range` of the visible ones, as a vector. Nothing here is refused.
  ///
  /// # Safety
  ///
  /// `spare` is what [`Window::spare`] answered for this window, this allocator and the length of
  /// `range`, which lies within the visible elements.
  #[cfg(packvec_atomic)]
  pub(crate) unsafe fn into_vec_of(
    mut self,
    range: Range<usize>,
    spare: Option<Allocation<T>>,
  ) -> StdVec<T, A> {
    // SAFETY: The caller's: this window's allocator made the buffer. The guard frees it if a hidden
    // element's destructor unwinds, before `self` releases the window, and is forgotten otherwise.
    let guard = spare
      .as_ref()
      .and_then(|spare| unsafe { spare.guard(&self.alloc) });
    self.window.truncate(range.end);
    self.window.advance(range.start);
    mem::forget(guard);
    match spare {
      // SAFETY: The caller's.
      Some(spare) => unsafe { self.move_into(spare) },
      None => self.into_vec(),
    }
  }

  /// The elements from the buffer's base to the window's end as a vector, with the allocator that
  /// made the buffer.
  ///
  /// # Safety
  ///
  /// The window is the only one of its buffer, and owns every element from the base to its end.
  #[inline(always)]
  pub(super) unsafe fn hand_over(self) -> StdVec<T, A> {
    let (window, alloc) = self.into_parts();
    // SAFETY: The caller's. An exclusive buffer was made by `alloc`. A shared one, whose last
    // reference this is, was made by the allocator beside it. Then `alloc`, which is another one, is
    // dropped.
    unsafe {
      match window.buffer {
        Buffer::Exclusive(allocation) => allocation.into_vec(window.end, alloc),
        #[cfg(packvec_atomic)]
        Buffer::Shared(block) => {
          let (allocation, maker) = Shared::take(block);
          allocation.into_vec(window.end, maker)
        }
      }
    }
  }
}

impl<T, A: Allocator> Drop for OwnedWindow<T, A> {
  fn drop(&mut self) {
    // SAFETY: The window moves out once: it has no destructor of its own, and this one runs once.
    // `alloc` is the allocator beside it, and is dropped after this returns or unwinds.
    unsafe { ptr::read(&self.window).release(&self.alloc) };
  }
}

#[cfg(test)]
mod tests;
