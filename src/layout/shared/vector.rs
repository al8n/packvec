#[cfg(not(feature = "extra-platforms"))]
pub(super) use core::sync::atomic::AtomicPtr;
use core::{
  alloc::{Allocator, Layout as AllocLayout},
  hint,
  mem::{ManuallyDrop, MaybeUninit, needs_drop},
  ptr::{self, NonNull},
  sync::atomic::Ordering,
};
#[cfg(feature = "extra-platforms")]
pub(super) use portable_atomic::AtomicPtr;
use std::{alloc::handle_alloc_error, vec::Vec as StdVec};

use crate::{
  block::{AtomicUsize, Count, Memory},
  error::{ConversionError, Refusal},
  layout::DefaultAlloc,
};

// The low two owner bits distinguish real std::vec::Vec headers (00), static or managed
// owners and Arc geometry (01), a full raw std::vec::Vec (10), and raw std::vec::Vec geometry (11).
// The data pointer stays unmodified, including for odd-address allocations.
const TAG_MASK: usize = 0b11;
const RAW_BIT: usize = 0b10;
const GEOMETRY_TAG: usize = RAW_BIT | 1;
const NO_HIDDEN_ELEMENTS: *const () = ptr::without_provenance(GEOMETRY_TAG);
const BITS: u32 = (usize::BITS - 2) / 2;
const MASK: usize = (1 << BITS) - 1;

// Every real VecHeader<T> contains a pointer, including headers placed in spare
// capacity. Four-byte pointer alignment leaves both low bits free. On some
// 32-bit ABIs the handle also provides less alignment than atomic pointers need.
pub(super) const AVAILABLE: bool = align_of::<*const ()>() >= 4
  && align_of::<usize>() >= align_of::<AtomicPtr<()>>()
  && size_of::<*mut ()>() == size_of::<AtomicPtr<()>>()
  && size_of::<*mut ()>().is_multiple_of(align_of::<AtomicPtr<()>>());

/// Whether an exact-capacity vector over `A` is kept without a header, so that its descriptor alone
/// owns it until it is first shared.
///
/// Such a descriptor has no place for an allocator. It needs none for one without bytes: forgetting
/// the vector keeps the one value that came in, and [`take_unit`] gives it back once. An allocator
/// with a destructor takes a header, where its value has an address and one owner.
pub(super) const fn keeps_raw<A>() -> bool {
  AVAILABLE && size_of::<A>() == 0 && !needs_drop::<A>()
}

/// Lends the allocator of a raw vector: a reference to no bytes.
///
/// It is named for every `A`, in arms that run for a raw one alone, and checks that itself.
pub(super) fn unit_ref<'a, A>() -> &'a A {
  assert!(size_of::<A>() == 0 && !needs_drop::<A>());
  // SAFETY: `A` has no bytes, so an aligned, non-null pointer is a valid reference to one. The
  // caller's descriptor holds the value that came in with its vector, which this borrows.
  unsafe { NonNull::<A>::dangling().as_ref() }
}

/// Takes the allocator of a raw vector by value.
///
/// There is one such value, which came in with the vector and was forgotten with it. It goes to
/// whoever takes the vector over: into the `std::vec::Vec` that takes the elements, or that the
/// final drop makes. A descriptor that a header replaces leaves the value in that header's `alloc`
/// field, which has no bytes to write.
///
/// # Safety
///
/// The caller consumes the raw descriptor, or has replaced it, and takes the value once.
pub(super) unsafe fn take_unit<A>() -> A {
  assert!(size_of::<A>() == 0 && !needs_drop::<A>());
  // SAFETY: Reading no bytes makes the value that was forgotten. The caller takes it once.
  unsafe { NonNull::<A>::dangling().read() }
}

// An exact-capacity vector has no hidden elements at adoption. Caching its
// length in the owner word lets consumption recover both raw parts from aligned
// pointer slots. Larger lengths still fit the ordinary zero-prefix/suffix form.
pub(super) const MAX_FULL_LEN: usize = usize::MAX >> 2;

pub(super) fn full_owner(len: usize) -> *const () {
  if len <= MAX_FULL_LEN {
    ptr::without_provenance((len << 2) | RAW_BIT)
  } else {
    NO_HIDDEN_ELEMENTS
  }
}

pub(super) fn full_len(owner: *const ()) -> Option<usize> {
  (AVAILABLE && owner.addr() & TAG_MASK == RAW_BIT).then_some(owner.addr() >> 2)
}

pub(super) fn raw(owner: *const ()) -> bool {
  AVAILABLE && owner.addr() & RAW_BIT != 0
}

fn encode(prefix: usize, suffix: usize) -> Option<*const ()> {
  if prefix > MASK || suffix > MASK {
    return None;
  }
  let counts = prefix | (suffix << BITS);
  Some(ptr::without_provenance((counts << 2) | GEOMETRY_TAG))
}

fn counts(owner: *const ()) -> (usize, usize) {
  if full_len(owner).is_some() {
    // The first trim switches from a cached full length to hidden-end counts.
    return (0, 0);
  }
  let fields = owner.addr() >> 2;
  (fields & MASK, fields >> BITS)
}

// Only the initialized length is capped at isize::MAX, even for ZSTs.
// Its spare high bit distinguishes an embedded header at final release.
const IN_TAIL: usize = 1 << (usize::BITS - 1);

/// Takes a vector apart: its start, its length, its capacity and its allocator.
///
/// The words are read in the order in which the standard library keeps them: capacity, pointer, length.
/// A vector that was just moved was stored as a pair, the first two, and a single word. LLVM joins the
/// first load for AArch64 with a neighbour. Begun with the length, that joins the length with the
/// pointer, and one load from two stores waits until both have left the store buffer, which costs more
/// than the whole adoption. An adoption calls this before it looks at any of the words.
#[inline(always)]
pub(super) fn take_apart<T, A: Allocator>(values: StdVec<T, A>) -> (*mut T, usize, usize, A) {
  let mut values = ManuallyDrop::new(values);
  let capacity = values.capacity();
  let base = values.as_mut_ptr();
  let len = values.len();
  // SAFETY: The vector is never used or dropped again, so its allocator moves out once.
  let alloc = unsafe { ptr::read(values.allocator()) };
  (base, len, capacity, alloc)
}

/// The `MAX` of [`place_header`] for a handle that holds a vector of any length.
pub(super) const ANY_LEN: usize = usize::MAX;

/// What a call that refuses a header leaves behind a null: the vector as it was, and why.
type Refused<T, A> = MaybeUninit<ConversionError<StdVec<T, A>>>;

/// Moves a vector into a header with one reference: in its spare capacity where that holds it, and
/// otherwise in a block of its own from `alloc`, the vector's allocator. Every vector that is not adopted
/// as a raw marker takes its header here.
///
/// One call does it, also where it is no more than arithmetic and four stores. Inlined, the placement
/// and the refusal together make an adoption too large for the compiler to inline into its callers in
/// time, and the vector and the handle are then copied once more on the stack.
///
/// The call takes the words of the vector, and not its address: the callee would load them right after
/// they were stored one by one. It writes the whole error itself. So no word but the start and the
/// length has to outlive it, and the reason, which is a constant, is not known here. The compiler would
/// write a known one into the unused bytes of every handle that shares its place in the `Result`.
///
/// # Errors
///
/// Returns the vector as it was if it has more than `MAX` elements, or if its header is refused.
///
/// # Safety
///
/// The parts are those of one vector, which the caller has taken apart and gives up.
#[inline(always)]
pub(super) unsafe fn place_header<T, A: Allocator, const MAX: usize>(
  base: *mut T,
  len: usize,
  capacity: usize,
  alloc: A,
) -> Result<*const (), ConversionError<StdVec<T, A>>> {
  let mut refused = MaybeUninit::uninit();
  // SAFETY: The caller's.
  let header = unsafe { header_or_refusal::<T, A, MAX>(base, len, capacity, alloc, &mut refused) };
  if header.is_null() {
    // SAFETY: The null says that `refused` is written.
    let refused = unsafe { refused.assume_init() };
    if size_of::<T>() != 0 {
      // SAFETY: No allocation has more than `isize::MAX` bytes, so no vector of elements that have a
      // size has a larger capacity. A `Result` marks its other arm by such a capacity: without this the
      // compiler asks whether the vector is a vector, and keeps a second way to a good handle.
      unsafe { hint::assert_unchecked(refused.value().capacity() <= isize::MAX as usize) };
    }
    return Err(refused);
  }
  Ok(header)
}

/// As [`place_header`], out of line. The answer is null for a refusal, and the vector is then in
/// `refused`, with the reason.
///
/// # Safety
///
/// As for [`place_header`].
#[inline(never)]
unsafe fn header_or_refusal<T, A: Allocator, const MAX: usize>(
  base: *mut T,
  len: usize,
  capacity: usize,
  alloc: A,
  refused: &mut Refused<T, A>,
) -> *const () {
  if len <= MAX
    && let Some(header) = spare_header::<T, A>(base, len, capacity)
  {
    // SAFETY: The caller's. The spare capacity holds the header.
    return unsafe { write_header(header, Parts::new(base, len | IN_TAIL, capacity), alloc) };
  }
  // SAFETY: The caller's.
  unsafe { own_header::<T, A, MAX>(base, len, capacity, alloc, refused) }
}

/// Where the header of a vector goes, with its length word, which says whether that is in the
/// vector's spare capacity. It owns nothing.
pub(crate) struct HeaderPlace<T, A: Allocator> {
  header: *mut VecHeader<T, A>,
  len: usize,
}

/// Finds or makes the place for the header of a vector with these parts, before the vector itself is
/// taken: in its spare capacity where that holds it, and otherwise in a block from `maker`, which the
/// caller then owns, or the layout that was refused.
pub(super) fn reserve_header<T, A: Allocator>(
  base: *mut T,
  len: usize,
  capacity: usize,
  maker: &A,
) -> Result<HeaderPlace<T, A>, AllocLayout> {
  if let Some(header) = spare_header::<T, A>(base, len, capacity) {
    let len = len | IN_TAIL;
    return Ok(HeaderPlace { header, len });
  }
  let layout = VecHeader::<T, A>::LAYOUT;
  match Memory::allocate(maker, layout) {
    Ok(memory) => Ok(HeaderPlace {
      header: memory.into_ptr().as_ptr().cast(),
      len,
    }),
    Err(_) => Err(layout),
  }
}

/// Moves a vector into a header with one reference. It answers the vector's start and the header.
///
/// # Safety
///
/// `place` is in memory made for a header by the vector's allocator, or in the vector's own spare
/// capacity, for a vector of this length.
#[inline(always)]
pub(super) unsafe fn fill_header<T, A: Allocator>(
  values: StdVec<T, A>,
  place: HeaderPlace<T, A>,
) -> (*mut T, *const ()) {
  let HeaderPlace { header, len } = place;
  let (base, _, capacity, alloc) = values.into_raw_parts_with_allocator();
  // SAFETY: The caller's. These are the parts of the vector, which moves into the header.
  let owner = unsafe { write_header(header, Parts::new(base, len, capacity), alloc) };
  (base, owner)
}

// Writes a header with one reference, which takes the vector with these parts and its allocator.
//
// SAFETY: `header` is memory of the header's own, made with its layout by `alloc`, or aligned bytes
// that the exclusive std::vec::Vec owns beyond all of its initialized elements, which the length word
// says. The caller gives the vector up. The raw base retains the original provenance. Nothing unwinds.
#[inline(always)]
unsafe fn write_header<T, A: Allocator>(
  header: *mut VecHeader<T, A>,
  parts: Parts<T>,
  alloc: A,
) -> *const () {
  // SAFETY: The caller's.
  unsafe {
    parts.write::<A>(header, 1);
    (&raw mut (*header).alloc).write(alloc);
  }
  header.cast_const().cast()
}

/// Drops the first `count` elements of a vector, and moves the others to its start, also when a
/// destructor unwinds. It panics if there are not so many. `std::vec::Vec::drain` does the same, but a
/// caller's allocator cannot have it on stable Rust.
pub(super) fn drop_front<T, A: Allocator>(values: &mut StdVec<T, A>, count: usize) {
  struct Rest<'a, T, A: Allocator> {
    values: &'a mut StdVec<T, A>,
    start: usize,
    len: usize,
  }
  impl<T, A: Allocator> Drop for Rest<'_, T, A> {
    fn drop(&mut self) {
      let base = self.values.as_mut_ptr();
      // SAFETY: `drop_front` alone makes this value. The `len` elements from `start` on lie in the
      // vector's buffer, which nothing has replaced, and are initialized, and the vector does not count
      // them. Those before `start` are gone, dropped or lost to an unwind. So the others move over them
      // once, and are counted at the start. The two ranges may overlap.
      unsafe {
        ptr::copy(base.add(self.start), base, self.len);
        self.values.set_len(self.len);
      }
    }
  }
  if count == 0 {
    return;
  }
  assert!(count <= values.len(), "past the end of the vector");
  let len = values.len() - count;
  let base = values.as_mut_ptr();
  // SAFETY: The first `count` elements are initialized. The vector counts none from `set_len` until
  // `_rest` is dropped, which is after them or in their unwind, so each is dropped once, here, and no
  // destructor finds one that is gone. If a destructor unwinds, `drop_in_place` still drops the other
  // ones of the range before `_rest` moves the elements behind it.
  unsafe {
    values.set_len(0);
    let _rest = Rest {
      values,
      start: count,
      len,
    };
    ptr::drop_in_place(ptr::slice_from_raw_parts_mut(base, count));
  }
}

// The header's place in the spare capacity of a vector with these parts. One spare element cannot
// hold a header when the element itself is smaller.
#[inline(always)]
fn spare_header<T, A: Allocator>(
  base: *mut T,
  len: usize,
  capacity: usize,
) -> Option<*mut VecHeader<T, A>> {
  if size_of::<T>() < size_of::<VecHeader<T, A>>() && capacity - len == 1 {
    return None;
  }
  tail_header::<T, A>(base, len, capacity)
}

/// As [`header_or_refusal`], in a block of the header's own. The allocation and its call stay out of the
/// way of a header that needs none. If the allocator unwinds, the vector is dropped.
///
/// # Safety
///
/// As for [`place_header`].
#[inline(never)]
unsafe fn own_header<T, A: Allocator, const MAX: usize>(
  base: *mut T,
  len: usize,
  capacity: usize,
  alloc: A,
  refused: &mut Refused<T, A>,
) -> *const () {
  // SAFETY: The caller's. The vector is whole while the allocator is asked, so that an unwind drops it.
  let values = unsafe { StdVec::from_raw_parts_in(base, len, capacity, alloc) };
  if len > MAX {
    return refuse(values, Refusal::Shape, refused);
  }
  let layout = VecHeader::<T, A>::LAYOUT;
  let memory = Memory::allocate(values.allocator(), layout).map(Memory::into_ptr);
  let Ok(header) = memory else {
    return refuse(values, Refusal::Memory(layout), refused);
  };
  let header = header.as_ptr().cast();
  // SAFETY: Fresh memory with the layout of a header, from the vector's allocator.
  unsafe { fill_header(values, HeaderPlace { header, len }) }.1
}

#[cold]
#[inline(never)]
fn refuse<T, A: Allocator>(
  values: StdVec<T, A>,
  refusal: Refusal,
  refused: &mut Refused<T, A>,
) -> *const () {
  refused.write(ConversionError::new(values, refusal));
  ptr::null()
}

fn tail_header<T, A: Allocator>(
  base: *mut T,
  len: usize,
  capacity: usize,
) -> Option<*mut VecHeader<T, A>> {
  // Non-ZST std::vec::Vec allocations are at most isize::MAX bytes. ZSTs contribute
  // zero bytes even though std::vec::Vec reports usize::MAX capacity for them.
  let spare_bytes = (capacity - len) * size_of::<T>();
  let available = spare_bytes.checked_sub(size_of::<VecHeader<T, A>>())?;
  let tail = base.wrapping_add(len).cast::<u8>();
  let padding = tail.align_offset(align_of::<VecHeader<T, A>>());
  (padding <= available).then(|| tail.wrapping_add(padding).cast())
}

/// The spare elements with which a vector always holds its header: the fewest whose bytes hold a
/// header and, when the header is the more aligned, the padding that brings it to its alignment.
/// `T` has a size.
pub(in crate::layout) const fn header_room<T, A: Allocator>() -> usize {
  let padding = align_of::<VecHeader<T, A>>().saturating_sub(align_of::<T>());
  (size_of::<VecHeader<T, A>>() + padding).div_ceil(size_of::<T>())
}

pub(super) fn narrow(owner: *const (), front: usize, back: usize) -> Option<*const ()> {
  if front == 0 && back == 0 {
    return Some(owner);
  }
  let (prefix, suffix) = counts(owner);
  // Both additions are bounded by the original vector's initialized length.
  encode(prefix + front, suffix + back)
}

/// The block that vector handles share. It owns the vector's buffer, and holds the allocator that
/// made the buffer, and made this block unless it lies in the buffer's spare capacity.
///
/// `repr(C)`, with the allocator last, keeps the first four fields in one place for every `A`. No
/// reference covers more than one field: another holder may free the block while a `&self` to the
/// count is live, which [`Count`] allows for the count alone.
#[repr(C)]
pub(super) struct VecHeader<T, A: Allocator = DefaultAlloc> {
  strong: AtomicUsize,
  pub(super) base: *const T,
  // The vector's length, with `IN_TAIL` for a header in its spare capacity.
  len: usize,
  capacity: usize,
  alloc: A,
}

const _: () = assert!(size_of::<VecHeader<u8>>() == 4 * size_of::<usize>());

/// The raw parts of a vector, all but its allocator. It owns nothing.
pub(super) struct Parts<T> {
  base: *const T,
  len: usize,
  capacity: usize,
}

impl<T> Parts<T> {
  pub(super) fn new(base: *const T, len: usize, capacity: usize) -> Self {
    Self {
      base,
      len,
      capacity,
    }
  }

  // The whole vector behind a raw descriptor with this owner word and window.
  pub(super) fn of_raw(owner: *const (), data: *const (), len: usize) -> Self {
    if owner == NO_HIDDEN_ELEMENTS || full_len(owner).is_some() {
      return Self::new(data.cast(), len, len);
    }
    let (prefix, suffix) = counts(owner);
    let len = prefix + len + suffix;
    Self::new(data.cast::<T>().wrapping_sub(prefix), len, len)
  }

  /// Writes the four words of a header, and leaves its allocator unwritten.
  ///
  /// # Safety
  ///
  /// `header` must be valid for writes and aligned.
  #[inline(always)]
  unsafe fn write<A: Allocator>(self, header: *mut VecHeader<T, A>, strong: usize) {
    // SAFETY: The caller's. Each field is written on its own.
    unsafe {
      (&raw mut (*header).strong).write(Count::new(strong));
      (&raw mut (*header).base).write(self.base);
      (&raw mut (*header).len).write(self.len);
      (&raw mut (*header).capacity).write(self.capacity);
    }
  }
}

impl<T, A: Allocator> VecHeader<T, A> {
  pub(super) const LAYOUT: AllocLayout = AllocLayout::new::<Self>();

  /// The vector behind a raw descriptor.
  ///
  /// # Safety
  ///
  /// The caller consumes the unpromoted descriptor and all its elements, hidden ones included.
  pub(super) unsafe fn take_raw(owner: *const (), data: *const (), len: usize) -> StdVec<T, A> {
    let Parts {
      base,
      len,
      capacity,
    } = Parts::<T>::of_raw(owner, data, len);
    // SAFETY: The caller's: the original allocation, with the value of `A` that came in with it.
    unsafe { StdVec::from_raw_parts_in(base.cast_mut(), len, capacity, take_unit()) }
  }

  /// The vector that the header owns, with the header's allocator. The header is gone.
  ///
  /// The fields move out before the entire allocation returns to std::vec::Vec, so no
  /// pointer to an embedded header is used after the tail becomes writable.
  ///
  /// # Safety
  ///
  /// `owner` is a header whose unique or final strong reference the caller gives up.
  pub(super) unsafe fn finish(owner: *const ()) -> StdVec<T, A> {
    let header = owner.cast_mut().cast::<Self>();
    // SAFETY: No other thread can access any part of this header. Each field moves out once. The
    // allocator made the buffer, and a header that is not in it. It is out of that header before
    // it frees it.
    unsafe {
      let base = (&raw const (*header).base).read();
      let len = (&raw const (*header).len).read();
      let capacity = (&raw const (*header).capacity).read();
      let alloc = (&raw const (*header).alloc).read();
      if len & IN_TAIL == 0 {
        drop(Memory::adopt(
          NonNull::new_unchecked(header).cast(),
          Self::LAYOUT,
          &alloc,
        ));
      }
      StdVec::from_raw_parts_in(base.cast_mut(), len & !IN_TAIL, capacity, alloc)
    }
  }

  /// The allocator in a live header.
  ///
  /// # Safety
  ///
  /// `owner` is a header, and a reference to it outlives `'a`.
  pub(super) unsafe fn allocator<'a>(owner: *const ()) -> &'a A {
    // SAFETY: The caller's. The field is written before the header is published, and moves out only
    // with the last reference.
    unsafe {
      let alloc = &raw const (*owner.cast::<Self>()).alloc;
      &*alloc
    }
  }

  #[inline]
  pub(super) unsafe fn retain(owner: *const ()) {
    // SAFETY: The source handle pins this initialized atomic. The borrow covers the count alone.
    unsafe {
      let strong = &raw const (*owner.cast::<Self>()).strong;
      (*strong).increment();
    }
  }

  pub(super) unsafe fn strong_count(owner: *const ()) -> usize {
    // SAFETY: The caller owns a live reference. Acquire pairs with any prior
    // release of the buffer before a unique consumer reuses its elements.
    unsafe {
      let strong = &raw const (*owner.cast::<Self>()).strong;
      (*strong).get()
    }
  }

  pub(super) unsafe fn try_take(owner: *const ()) -> Option<StdVec<T, A>> {
    // SAFETY: The caller transfers a strong reference on success. No weak
    // pointers exist, and an exclusively consumed final handle cannot be cloned.
    if unsafe { Self::strong_count(owner) } == 1 {
      Some(unsafe { Self::finish(owner) })
    } else {
      None
    }
  }

  #[inline]
  pub(super) unsafe fn release(owner: *const ()) {
    // SAFETY: The handle transfers one live strong reference. The borrow covers the count alone, and
    // from the decrement on another holder may free the header.
    let last = unsafe {
      let strong = &raw const (*owner.cast::<Self>()).strong;
      (*strong).decrement()
    };
    if last {
      // SAFETY: This was the final strong reference, including across threads.
      drop(unsafe { Self::finish(owner) });
    }
  }
}

/// A header of its own for the vector of a raw descriptor, with `strong` references.
///
/// `A` has no bytes, so the header's `alloc` field holds the descriptor's value as soon as the header
/// replaces the descriptor's word.
///
/// # Safety
///
/// `keeps_raw::<A>()` holds, and `parts` are those of a live raw descriptor. The caller replaces its
/// owner word by the header, or frees the header as plain memory.
pub(super) unsafe fn try_raw_header<T, A: Allocator>(
  parts: Parts<T>,
  strong: usize,
) -> Result<NonNull<VecHeader<T, A>>, crate::AllocError> {
  let memory = Memory::allocate(unit_ref::<A>(), VecHeader::<T, A>::LAYOUT)?;
  let header = memory.into_ptr().cast::<VecHeader<T, A>>();
  // SAFETY: Fresh memory with the header's layout.
  unsafe { parts.write::<A>(header.as_ptr(), strong) };
  Ok(header)
}

// SAFETY: As for `try_raw_header`.
unsafe fn raw_header<T, A: Allocator>(parts: Parts<T>, strong: usize) -> NonNull<VecHeader<T, A>> {
  // SAFETY: The caller supplies the raw descriptor and will install or discard the header.
  unsafe { try_raw_header::<T, A>(parts, strong) }
    .unwrap_or_else(|_| handle_alloc_error(VecHeader::<T, A>::LAYOUT))
}

/// Replaces the owner word of a raw descriptor that the caller owns alone.
///
/// # Safety
///
/// The three describe a raw descriptor, whose word the caller overwrites with the result.
pub(super) unsafe fn box_raw<T, A: Allocator>(
  owner: *const (),
  data: *const (),
  len: usize,
) -> *const () {
  // SAFETY: The caller's.
  unsafe { box_parts::<T, A>(Parts::of_raw(owner, data, len)) }
}

/// As `box_raw`, for the parts of the whole vector.
///
/// # Safety
///
/// As for `box_raw`.
pub(super) unsafe fn box_parts<T, A: Allocator>(parts: Parts<T>) -> *const () {
  // SAFETY: The caller's.
  unsafe { raw_header::<T, A>(parts, 1) }
    .as_ptr()
    .cast_const()
    .cast()
}

/// Gives the raw descriptor in `slot` a header that holds the source's one reference, through a shared
/// borrow, and makes no peer. After `Ok` the slot holds a header: this one, or the one that another
/// borrower has published meanwhile. A refusal leaves the slot as it was.
///
/// # Safety
///
/// As for [`publish`]: `expected` is the source's raw owner word, as loaded from `slot`,
/// `keeps_raw::<A>()` holds, and `parts` are those of its whole vector.
pub(super) unsafe fn try_install<T, A: Allocator>(
  slot: &AtomicPtr<()>,
  expected: *const (),
  parts: Parts<T>,
) -> Result<(), crate::AllocError> {
  // SAFETY: The caller's. The loser frees the header as plain memory below.
  let candidate = unsafe { try_raw_header::<T, A>(parts, 1) }?;
  let installed = slot.compare_exchange(
    expected.cast_mut(),
    candidate.as_ptr().cast(),
    Ordering::AcqRel,
    Ordering::Acquire,
  );
  if installed.is_err() {
    // SAFETY: As in `publish`: the unpublished memory is the loser's alone, its raw parts are inert,
    // and it never held a value of `A`. The winner's header already counts the source.
    unsafe {
      drop(Memory::adopt(
        candidate.cast(),
        VecHeader::<T, A>::LAYOUT,
        unit_ref::<A>(),
      ));
    }
  }
  Ok(())
}

/// Publishes a header for the raw descriptor in `slot`, for the source and one new peer, and returns
/// the header that is there: this one, or that of another thread, retained for the peer.
///
/// # Safety
///
/// `owner`, `data` and `len` are the source's owner word, as loaded from `slot`, and its window.
pub(super) unsafe fn promote<T, A: Allocator>(
  slot: &AtomicPtr<()>,
  owner: *const (),
  data: *const (),
  len: usize,
) -> *const () {
  // SAFETY: The caller's.
  unsafe { publish::<T, A>(slot, owner, Parts::of_raw(owner, data, len)) }
}

/// As `promote`, for the parts of the whole vector.
///
/// The header carries the counts of both the source and the peer from the start. Even if a contender
/// is preempted, another clone can immediately retain the winning header.
///
/// # Safety
///
/// The expected word belongs to the borrowed source, `keeps_raw::<A>()` holds, and `parts` are those
/// of its whole vector.
pub(super) unsafe fn publish<T, A: Allocator>(
  slot: &AtomicPtr<()>,
  expected: *const (),
  parts: Parts<T>,
) -> *const () {
  // SAFETY: The caller's. The loser frees the header as plain memory below.
  let candidate = unsafe { raw_header::<T, A>(parts, 2) };
  let published = candidate.as_ptr().cast::<()>();
  match slot.compare_exchange(
    expected.cast_mut(),
    published,
    Ordering::AcqRel,
    Ordering::Acquire,
  ) {
    Ok(_) => published,
    Err(winner) => {
      // SAFETY: The loser owns only its unpublished memory, whose raw parts are inert, and which
      // never held a value of `A`: that is in the winner's header. The borrowed source pins the
      // winning header and this clone needs its own reference.
      unsafe {
        drop(Memory::adopt(
          candidate.cast(),
          VecHeader::<T, A>::LAYOUT,
          unit_ref::<A>(),
        ));
        VecHeader::<T, A>::retain(winner);
      }
      winner
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::Vec;
  use std::vec::Vec as StdVec;

  // The start of a vector and its header.
  fn adopted<T, A: Allocator>(values: StdVec<T, A>) -> (*mut T, *const ()) {
    let (base, len, capacity, alloc) = take_apart(values);
    // SAFETY: These are the parts of the vector, which nothing else holds.
    let header = unsafe { place_header::<_, _, ANY_LEN>(base, len, capacity, alloc) };
    (base, header.ok().unwrap())
  }

  #[test]
  fn full_length_markers_respect_the_encoding_and_alignment_limits() {
    let limit = usize::MAX >> 2;
    for len in [0, 1, limit - 1, limit, limit + 1, isize::MAX as usize] {
      let owner = full_owner(len);
      assert_eq!(raw(owner), AVAILABLE);
      assert_eq!(full_len(owner), (AVAILABLE && len <= limit).then_some(len));
      if len > limit {
        assert_eq!(owner, NO_HIDDEN_ELEMENTS);
      }
      if AVAILABLE {
        assert_eq!(counts(owner), (0, 0));
        let front = len.min(MASK);
        let back = (len - front).min(MASK);
        assert_eq!(counts(narrow(owner, front, back).unwrap()), (front, back));
      }
    }
    let owner = NonNull::<VecHeader<u8>>::dangling()
      .as_ptr()
      .cast_const()
      .cast();
    assert!(!raw(owner));
    assert_eq!(full_len(owner), None);
  }

  #[test]
  fn geometry_leaves_an_odd_data_pointer_untagged() {
    #[repr(align(2))]
    struct Bytes([u8; 8]);
    let mut bytes = Bytes([0; 8]);
    let base = bytes.0.as_mut_ptr().wrapping_add(1);
    assert_eq!(base.addr() & 1, 1);
    let raw = encode(2, 1).unwrap();
    let parts = Parts::<u8>::of_raw(raw, base.wrapping_add(2).cast(), 3);
    assert_eq!(
      (parts.base, parts.len, parts.capacity),
      (base.cast_const(), 6, 6)
    );
  }

  #[test]
  fn an_embedded_header_fits_only_in_aligned_spare_bytes_and_releases_them() {
    let bytes = size_of::<VecHeader<u8>>();
    let align = align_of::<VecHeader<u8>>();
    for len in (0..align).chain(core::iter::once(64)) {
      for spare in [1, bytes - 1, bytes, bytes + align - 1] {
        let mut values = StdVec::with_capacity(len + spare);
        values.resize(len, 7u8);
        let (base, capacity) = (values.as_mut_ptr(), values.capacity());
        let spare = capacity - len;
        let tail = base.wrapping_add(len);
        let padding = tail.align_offset(align);
        let source = Vec::<u8>::try_from_shared_vec(values).unwrap();
        let owner = source.layout.owner();
        assert!(!raw(owner));
        if padding <= spare && bytes <= spare - padding {
          assert_eq!(owner, tail.wrapping_add(padding).cast());
        } else {
          // A separate box lies outside every byte of the original allocation.
          assert!(owner.addr().wrapping_sub(base.addr()) >= capacity);
        }
        // A clone, since an empty slice holds no storage.
        let peer = source.clone();
        assert_eq!(owner, peer.layout.owner());
        assert_eq!(source.as_slice(), peer.as_slice());
        drop(source);
        let mut original = peer.try_into_vec().ok().unwrap();
        assert_eq!(
          (original.as_mut_ptr(), original.capacity()),
          (base, capacity)
        );
        original.resize(capacity, 0xaa);
        assert!(original[..len].iter().all(|&x| x == 7));
        assert!(original[len..].iter().all(|&x| x == 0xaa));
      }
    }
  }

  #[test]
  fn a_placed_header_records_the_vector_in_its_spare_capacity_or_in_a_box() {
    // Word-aligned elements leave the tail aligned, so the spare capacity holds
    // a header exactly when its bytes span one. A single spare element does so
    // only when the element is at least as large as the header.
    fn check<T: Copy>(element: T) {
      assert!(align_of::<T>() >= align_of::<VecHeader<T>>());
      for len in [0, 1, 6] {
        for spare in [0, 1, 3, 4, 9] {
          let mut values = StdVec::with_capacity(len + spare);
          values.resize(len, element);
          let (base, capacity) = (values.as_mut_ptr(), values.capacity());
          // The spare count selects the placement only at this exact capacity.
          assert_eq!(capacity, len + spare);
          let (data, owner) = adopted(values);
          assert_eq!(data, base);
          assert!(!raw(owner));
          let header = owner.cast::<VecHeader<T>>();
          // SAFETY: The new header is live, and this test holds its only reference.
          let (recorded, parts, strong) = unsafe {
            (
              (*header).len,
              ((*header).base, (*header).capacity),
              VecHeader::<T>::strong_count(owner),
            )
          };
          assert_eq!((parts, strong), ((base.cast_const(), capacity), 1));
          let embedded = spare * size_of::<T>() >= size_of::<VecHeader<T>>();
          assert_eq!(recorded, if embedded { len | IN_TAIL } else { len });
          let offset = owner.addr().wrapping_sub(base.addr());
          if embedded {
            assert_eq!(offset, len * size_of::<T>());
          } else {
            // A separate box lies outside every byte of the original allocation.
            assert!(offset >= capacity * size_of::<T>());
          }
          // SAFETY: The only reference moves into the returned vector.
          let mut original = unsafe { VecHeader::<T>::try_take(owner) }.unwrap();
          assert_eq!(
            (original.as_mut_ptr(), original.len(), original.capacity()),
            (base, len, capacity)
          );
          // The bytes that held an embedded header are spare capacity again.
          original.resize(capacity, element);
          assert_eq!(original.as_mut_ptr(), base);
        }
      }
    }
    const { assert!(size_of::<[usize; 4]>() == size_of::<VecHeader<[usize; 4]>>()) };
    check(usize::MAX / 3);
    check([usize::MAX / 3; 4]);
    check([usize::MAX / 3; 5]);

    // A zero-sized vector has no bytes to spare, whatever its capacity.
    let slots = std::vec![(); 5];
    let base = slots.as_ptr();
    let (data, owner) = adopted(slots);
    assert_eq!(data.cast_const(), base);
    assert!(!raw(owner));
    let header = owner.cast::<VecHeader<()>>();
    // SAFETY: The boxed header is live, and its only reference moves into the
    // returned vector.
    let recovered = unsafe {
      assert_eq!(
        ((*header).base, (*header).len, (*header).capacity),
        (base, 5, usize::MAX)
      );
      VecHeader::<()>::try_take(owner)
    }
    .unwrap();
    assert_eq!((recovered.as_ptr(), recovered.len()), (base, 5));
  }

  // Word-aligned elements: an interpreter that hides addresses finds no aligned tail behind bytes.
  #[test]
  fn an_allocator_with_a_size_lies_in_the_header_in_the_spare_capacity() {
    let global = std::alloc::Global;
    let arena = &global;
    let mut values = StdVec::with_capacity_in(2 + 5, arena);
    values.extend([1usize, 2]);
    let base = values.as_ptr();
    let (data, owner) = adopted(values);
    assert_eq!(owner.addr() - data.addr(), 2 * size_of::<usize>());
    // SAFETY: The new header is live, and its only reference moves into the returned vector.
    let recovered = unsafe {
      assert!(ptr::eq(
        *VecHeader::<usize, &std::alloc::Global>::allocator(owner),
        arena
      ));
      VecHeader::<usize, &std::alloc::Global>::try_take(owner)
    }
    .unwrap();
    assert_eq!((recovered.as_ptr(), recovered.capacity()), (base, 7));
    assert_eq!(recovered, [1, 2]);
  }

  #[test]
  fn raw_geometry_uses_both_fields_and_rejects_overflow() {
    let full = narrow(NO_HIDDEN_ELEMENTS, MASK, MASK).unwrap();
    assert_eq!(counts(full), (MASK, MASK));
    assert!(narrow(full, 1, 0).is_none());
    assert!(narrow(full, 0, 1).is_none());
  }

  // On 32-bit targets both geometry fields can overflow in a 32 KiB std::vec::Vec, and on 64-bit
  // targets in one of two GiB. That memory comes zeroed from the system, and the test touches a few
  // pages of it. Miri would fill it, and ThreadSanitizer's shadow memory for it exhausts a runner.
  #[cfg(any(target_pointer_width = "32", all(not(miri), not(packvec_tsan))))]
  #[test]
  fn an_unrepresentable_count_preserves_the_original_allocation() {
    for trim_front in [false, true] {
      let input = std::vec![0u8; MASK + 4];
      let (base, capacity) = (input.as_ptr(), input.capacity());
      let mut source = Vec::<u8>::try_from_shared_vec(input).unwrap();
      assert_eq!(raw(source.layout.owner()), AVAILABLE);
      if trim_front {
        source.advance(MASK + 1);
      } else {
        source.truncate(3);
      }
      assert!(!raw(source.layout.owner()));
      let result = source.try_into_vec().ok().unwrap();
      assert_eq!((result.as_ptr(), result.capacity()), (base, capacity));
      assert_eq!(result, [0; 3]);
    }
  }
}
