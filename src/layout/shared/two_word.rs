use super::vector::{self, AtomicPtr, HeaderPlace, Parts, VecHeader};
use super::{HandleWord, InlineSize, Layout, OwnedWindow, Reason, Vec, VecMut};
use crate::{
  error::{ConversionError, Refusal},
  layout::mutable::{Prefix, Thaw},
};
use core::{
  alloc::{Allocator, Layout as AllocLayout},
  mem::{ManuallyDrop, MaybeUninit},
  num::NonZeroU8,
  ops::Range,
  ptr, slice,
  sync::atomic::Ordering,
};
use std::vec::Vec as StdVec;

// The last address byte is always nonzero. The low field is the visible
// length. A full descriptor stores the original pointer's low bit. A window
// stores its start instead. Limiting the original length
// to MAX_LEN ensures every subsequent subwindow fits without another owner.
const LEN_BITS: u32 = usize::BITS / 2 - 1;
const MAX_LEN: usize = (1 << LEN_BITS) - 1;
// Both full tags lie outside the two inline cursor encodings. Exact even
// buffers with 1..=64 elements use the contiguous 0x80..=0xbf range.
const EVEN_FULL: u8 = 0x20;
const ODD_FULL: u8 = 0x21;
const SHORT: u8 = 0x80;
const WINDOW: usize = 3 << (usize::BITS - 2);
// The tag of `window(0, len)`.
const WHOLE_WINDOW: u8 = (WINDOW >> super::super::TAG_SHIFT) as u8;

fn start(meta: usize) -> usize {
  if meta & WINDOW != WINDOW {
    0
  } else {
    (meta >> LEN_BITS) & MAX_LEN
  }
}

fn window(start: usize, len: usize) -> usize {
  debug_assert!(start <= MAX_LEN && len <= MAX_LEN - start);
  WINDOW | (start << LEN_BITS) | len
}

fn raw_base<T>(state: *mut (), meta: usize) -> *mut T {
  state
    .wrapping_byte_sub(usize::from(
      meta >> super::super::TAG_SHIFT != ODD_FULL as usize,
    ))
    .cast()
}

impl<T, S: InlineSize> Layout<T, S> {
  // The longest vector that `fits_two_word_vec` accepts.
  pub(crate) const TWO_WORD_MAX_LEN: usize = MAX_LEN;

  pub(crate) fn fits_two_word_vec(len: usize) -> bool {
    Self::TWO_WORD_VEC && vector::AVAILABLE && size_of::<T>() != 0 && len <= MAX_LEN
  }

  pub(super) fn is_two_word_vec(&self) -> bool {
    Self::TWO_WORD_VEC && !Self::inline_tag(self.tag)
  }

  const fn two_word_meta(&self) -> usize {
    // SAFETY: This external descriptor initializes the entire second word.
    // It is disjoint from the atomic first word and spans the trailing tag.
    usize::from_le(unsafe { ptr::from_ref(self).cast::<usize>().add(1).read() })
  }

  pub(in crate::layout) const fn two_word_len(&self) -> usize {
    #[cfg(target_pointer_width = "32")]
    type Half = u16;
    #[cfg(target_pointer_width = "64")]
    type Half = u32;
    let words = ptr::from_ref(self).cast::<usize>();
    // SAFETY: The initialized second word stores length in its low field.
    // Reading only that field keeps it independent of the final niche byte.
    (Half::from_le(unsafe { words.add(1).cast::<Half>().read() }) as usize) & MAX_LEN
  }

  fn two_word_slot(&self) -> &AtomicPtr<()> {
    // SAFETY: The first pointer is aligned and initialized in the payload's
    // UnsafeCell. Adoption checked vector::AVAILABLE. All shared accesses to
    // this slot are atomic, including on handles that have already promoted.
    unsafe { AtomicPtr::from_ptr(self.payload.as_ptr().cast_mut().cast()) }
  }

  fn exclusive_state(&mut self) -> *mut () {
    // SAFETY: Exclusive access excludes concurrent promotion. The payload
    // contains the complete, initialized pointer including its provenance.
    unsafe { self.payload.as_mut_ptr().cast::<*mut ()>().read() }
  }

  fn two_words(state: *mut (), meta: usize) -> Self {
    debug_assert!(Self::TWO_WORD_VEC && vector::AVAILABLE);
    let mut layout = Self::empty_inline();
    // SAFETY: The first initialized pointer fits wholly in the aligned
    // payload. The metadata write spans the second word and initializes the
    // final address byte to a valid external tag on either endian.
    unsafe {
      layout.payload.as_mut_ptr().cast::<*mut ()>().write(state);
      ptr::from_mut(&mut layout)
        .cast::<usize>()
        .add(1)
        .write(meta.to_le());
    }
    layout
  }

  // A vector that is too long, or whose header is refused, comes back as it was.
  pub(super) fn two_word_vec<const INLINE_EMPTY: bool, A: Allocator>(
    values: StdVec<T, A>,
  ) -> Result<Self, ConversionError<StdVec<T, A>>> {
    let (base, len, capacity, alloc) = vector::take_apart(values);
    if (!INLINE_EMPTY || !vector::keeps_raw::<A>()) && capacity == 0 {
      // There is no memory to keep, so there is no block for the allocator, which is dropped.
      return Ok(Self::empty_inline());
    }
    // One compare says that the vector is exact and not too long: its capacity is not below its length,
    // and so is equal to what the mask leaves of that only where the mask takes nothing away.
    let (state, tag) = if capacity == (len & MAX_LEN) && vector::keeps_raw::<A>() {
      core::mem::forget(alloc);
      let base = base.cast::<()>();
      let adjustment = usize::from(base.addr() & 1 == 0);
      let tag = if INLINE_EMPTY && len == 0 {
        // The fully initialized zero length supplies every inline cursor byte.
        Self::empty_inline().tag.get()
      } else if (1..=64).contains(&len) && adjustment != 0 {
        SHORT + (len - 1) as u8
      } else {
        EVEN_FULL | (base.addr() & 1) as u8
      };
      (base.wrapping_byte_add(adjustment), tag)
    } else {
      // SAFETY: These are the parts of the vector, which nothing else holds.
      let header = unsafe { vector::place_header::<T, A, MAX_LEN>(base, len, capacity, alloc) }?;
      (header.cast_mut(), WHOLE_WINDOW)
    };
    Ok(Self::two_words(
      state,
      ((tag as usize) << super::super::TAG_SHIFT) | len,
    ))
  }

  // The whole vector behind a raw state.
  fn two_word_parts(state: *mut (), meta: usize) -> Parts<T> {
    let len = meta & MAX_LEN;
    Parts::new(raw_base(state, meta), len, len)
  }

  pub(super) fn try_share_two_word<A: Allocator>(&mut self) -> Result<(), crate::AllocError> {
    let state = self.exclusive_state();
    if state.addr() & 1 != 0 {
      let meta = self.two_word_meta();
      let parts = Self::two_word_parts(state, meta);
      // SAFETY: An odd state owns the whole exact-capacity vector and its zero-sized allocator.
      // Exclusive access rules out promotion by a peer. Only the pointer changes on success, as
      // for a first clone, but this handle still holds the sole reference.
      let header = unsafe { vector::try_raw_header::<T, A>(parts, 1) }?;
      *self = Self::two_words(header.as_ptr().cast(), meta);
    }
    Ok(())
  }

  // As `try_share_two_word`, through a shared borrow: the header is published as a clone publishes it.
  pub(super) fn try_install_two_word<A: Allocator>(&self) -> Result<(), crate::AllocError> {
    let slot = self.two_word_slot();
    let state = slot.load(Ordering::Acquire);
    if state.addr() & 1 != 0 {
      let parts = Self::two_word_parts(state, self.two_word_meta());
      // SAFETY: An odd state, loaded from this slot, is the raw descriptor of the whole exact-capacity
      // vector over a zero-sized allocator. The second word is immutable under a shared borrow.
      return unsafe { vector::try_install::<T, A>(slot, state, parts) };
    }
    Ok(())
  }

  pub(super) fn two_word_unique<A: Allocator>(&self) -> bool {
    let state = self.two_word_slot().load(Ordering::Acquire);
    // SAFETY: An even pointer identifies the header pinned by this handle.
    state.addr() & 1 != 0 || unsafe { VecHeader::<T, A>::strong_count(state) == 1 }
  }

  pub(super) fn two_word_allocator<A: Allocator>(&self) -> &A {
    let state = self.two_word_slot().load(Ordering::Acquire);
    if state.addr() & 1 != 0 {
      vector::unit_ref()
    } else {
      // SAFETY: Acquire observes a fully initialized header, which this handle pins.
      unsafe { VecHeader::<T, A>::allocator(state) }
    }
  }

  pub(super) fn two_word_slice<A: Allocator>(&self) -> &[T] {
    let meta = self.two_word_meta();
    let state = self.two_word_slot().load(Ordering::Acquire);
    let base = if state.addr() & 1 != 0 {
      raw_base(state, meta)
    } else {
      // SAFETY: Acquire observes a fully initialized live header.
      unsafe { (*state.cast::<VecHeader<T, A>>()).base }
    };
    // SAFETY: The checked, immutable window stays within the original
    // allocation, which remains pinned across a concurrent promotion.
    unsafe { slice::from_raw_parts(base.add(start(meta)), meta & MAX_LEN) }
  }

  pub(super) fn share_two_word<A: Allocator>(&self, range: Range<usize>) -> Self {
    let meta = self.two_word_meta();
    let new_meta = window(start(meta) + range.start, range.len());
    let slot = self.two_word_slot();
    let state = slot.load(Ordering::Acquire);
    let owner = if state.addr() & 1 != 0 {
      // SAFETY: The candidate covers the entire input std::vec::Vec with one reference
      // each for the borrowed source and the new peer. Raw state can only be
      // replaced by an aligned header. The source pins the winner on a race.
      unsafe { vector::publish::<T, A>(slot, state, Self::two_word_parts(state, meta)) }
    } else {
      // SAFETY: This source pins a published header. Retain it for the peer.
      unsafe { VecHeader::<T, A>::retain(state) };
      state.cast_const()
    };
    Self::two_words(owner.cast_mut(), new_meta)
  }

  pub(super) fn keep_two_word<A: Allocator>(&mut self, range: Range<usize>) {
    let meta = self.two_word_meta();
    let new_meta = window(start(meta) + range.start, range.len());
    let state = self.exclusive_state();
    let owner = if state.addr() & 1 != 0 {
      // SAFETY: The raw state is replaced below, and this handle is its only owner.
      unsafe { vector::box_parts::<T, A>(Self::two_word_parts(state, meta)) }.cast_mut()
    } else {
      state
    };
    // Move this handle's existing ownership into its narrower descriptor.
    *self = Self::two_words(owner, new_meta);
  }

  unsafe fn take_two_word_original<A: Allocator>(&mut self, meta: usize) -> Option<StdVec<T, A>> {
    let state = self.exclusive_state();
    if state.addr() & 1 != 0 {
      // SAFETY: The caller suppresses Drop and transfers the original std::vec::Vec, with the
      // allocator that came in with it.
      return Some(unsafe { Self::take_raw_two_word(state, meta) });
    }
    // SAFETY: Only a successful take consumes this strong reference.
    unsafe { VecHeader::<T, A>::try_take(state) }
  }

  // SAFETY: The caller consumes the raw state, which is always a full descriptor with the input's own
  // capacity.
  unsafe fn take_raw_two_word<A: Allocator>(state: *mut (), meta: usize) -> StdVec<T, A> {
    let len = meta & MAX_LEN;
    // SAFETY: The caller's.
    unsafe { StdVec::from_raw_parts_in(raw_base(state, meta), len, len, vector::take_unit()) }
  }

  pub(super) unsafe fn drop_two_word<A: Allocator>(&mut self) {
    let state = self.exclusive_state();
    if state.addr() & 1 != 0 {
      // SAFETY: The caller transfers the unpromoted std::vec::Vec exactly once.
      let meta = self.two_word_meta();
      unsafe { drop(Self::take_raw_two_word::<A>(state, meta)) };
    } else {
      // SAFETY: The descriptor transfers its owned reference to the header.
      unsafe { VecHeader::<T, A>::release(state) };
    }
  }

  /// The window of this two-word vector descriptor as the data word, owner word and length of a
  /// wide external descriptor that owns what this one owns.
  ///
  /// # Safety
  ///
  /// The descriptor must be an external two-word vector over `A`, and the caller consumes it: it is never
  /// dropped or used again, as the parts carry its one reference.
  pub(super) unsafe fn take_two_word_parts<A: Allocator>(
    &mut self,
  ) -> (*const T, *const (), usize) {
    const { assert!(MAX_LEN <= vector::MAX_FULL_LEN) };
    // A full marker reads as a header where `AVAILABLE` is false, and a two-word vector exists only
    // where it holds.
    assert!(
      vector::AVAILABLE && self.is_two_word_vec(),
      "expected a two-word vector"
    );
    let meta = self.two_word_meta();
    let len = meta & MAX_LEN;
    let state = self.exclusive_state();
    if state.addr() & 1 != 0 {
      // A raw state is a full descriptor with the input's own capacity: `two_word_vec` takes it
      // only at exact capacity, and a narrowing or a share installs a header first. The window is
      // therefore the whole exact-capacity vector from its base, which is what a wide
      // descriptor's full raw marker says, and `MAX_LEN` keeps the length within that marker.
      debug_assert_eq!(start(meta), 0);
      return (
        raw_base::<T>(state, meta).cast_const(),
        vector::full_owner(len),
        len,
      );
    }
    // SAFETY: An even state is the live header that this descriptor holds a strong reference
    // to, and a header's base never changes. The exclusive borrow orders this read after the
    // header's publication.
    let base = unsafe { (*state.cast::<VecHeader<T, A>>()).base };
    // A window starts `start(meta)` elements into the vector, and a full tag over a header, left
    // by a share that has since been dropped, starts at zero.
    (base.wrapping_add(start(meta)), state.cast_const(), len)
  }
}

// Freezing a buffer that a two-word handle takes over. The header comes first, while the buffer is
// whole, and after it nothing fails.
impl<T, S: InlineSize, A: Allocator> Vec<T, S, A> {
  /// The place for the header that a handle over `prefix` needs, or `None` where its two words hold
  /// all of it. A block for the header comes from the buffer's own maker, and is the caller's.
  pub(crate) fn reserve_prefix(
    prefix: &Prefix<'_, T, A>,
  ) -> Result<Option<HeaderPlace<T, A>>, AllocLayout> {
    let exact = prefix.capacity == prefix.len && prefix.start == 0;
    // Without memory there is nothing to keep, and so nothing for a header to own.
    if prefix.capacity == 0 || (exact && vector::keeps_raw::<A>()) {
      return Ok(None);
    }
    vector::reserve_header(prefix.base, prefix.len, prefix.capacity, prefix.maker).map(Some)
  }

  /// A handle over `values` from `start` on.
  ///
  /// # Safety
  ///
  /// `values` is the vector of the [`Prefix`] for which `reserve_prefix` answered `place`, with that
  /// prefix's `start`, and `Layout::fits_two_word_vec` holds for its length.
  pub(crate) unsafe fn from_prefix(
    values: StdVec<T, A>,
    start: usize,
    place: Option<HeaderPlace<T, A>>,
  ) -> Self {
    let Some(place) = place else {
      return match Layout::two_word_vec::<false, A>(values) {
        Ok(layout) => Self::from_layout(layout),
        Err(_) => unreachable!("this vector needs no header"),
      };
    };
    let len = values.len();
    // SAFETY: The caller's.
    let (_, header) = unsafe { vector::fill_header(values, place) };
    Self::from_layout(Layout::two_words(
      header.cast_mut(),
      window(start, len - start),
    ))
  }
}

impl<T, S: InlineSize, A: Allocator> Vec<T, S, A> {
  // `alloc` serves an inline window alone. A vector comes out with its own allocator.
  #[inline]
  pub(super) fn take_two_word_vec<R: Reason, E>(
    self,
    alloc: A,
    fail: impl FnOnce(Self, R, A) -> E,
  ) -> Result<StdVec<T, A>, E> {
    let mut this = ManuallyDrop::new(self);
    let tag = this.layout.tag.get();
    let exact = if tag & 0xc0 == SHORT || tag & 0xfe == EVEN_FULL {
      let state = this.layout.exclusive_state();
      (state.addr() & 1 != 0).then_some(state)
    } else {
      None
    };
    let (data, len, capacity, maker) = if let Some(state) = exact {
      let (data, len) = if tag < SHORT {
        let adjustment = usize::from(tag == EVEN_FULL);
        (
          state.wrapping_byte_sub(adjustment),
          this.layout.two_word_len(),
        )
      } else {
        (
          state.wrapping_byte_sub(1),
          usize::from(tag) - usize::from(SHORT - 1),
        )
      };
      // SAFETY: The raw state is consumed here, with the allocator that came in with it.
      (data.cast(), len, len, unsafe { vector::take_unit::<A>() })
    } else if tag == Layout::<T, S>::empty_inline().tag.get() {
      // The initial inline tag describes a zero endpoint and owns no elements.
      return Ok(StdVec::new_in(alloc));
    } else {
      let words = ptr::from_ref(&*this).cast::<HandleWord>();
      // SAFETY: The first word, remaining body bytes and niche tag together
      // transfer one owned handle. A failing take restores that handle.
      let values = unsafe {
        Self::take_two_words(
          words.read_unaligned(),
          words.add(1).cast(),
          this.layout.tag,
          alloc,
        )
      };
      match values {
        Ok(values) => values.into_raw_parts_with_allocator(),
        Err((reason, alloc)) => return Err(fail(ManuallyDrop::into_inner(this), reason, alloc)),
      }
    };
    // SAFETY: Both paths return every original std::vec::Vec part, transfer the sole
    // ownership to this std::vec::Vec and suppress the old descriptor's destructor.
    Ok(unsafe { StdVec::from_raw_parts_in(data, len, capacity, maker) })
  }

  // As `take_backing_vec`, for a two-word handle, given as its words.
  #[inline(never)]
  unsafe fn take_two_words<R: Reason>(
    first: HandleWord,
    tail: *const u8,
    tag: NonZeroU8,
    alloc: A,
  ) -> Result<StdVec<T, A>, (R, A)> {
    let mut copy = MaybeUninit::<Self>::uninit();
    let dest = copy.as_mut_ptr().cast::<u8>();
    // SAFETY: The caller supplies the entire live handle. Bytewise copying
    // preserves partial provenance and any uninitialized inline padding.
    let handle = unsafe {
      dest.cast::<HandleWord>().write(first);
      ptr::copy_nonoverlapping(
        tail,
        dest.add(size_of::<HandleWord>()),
        size_of::<HandleWord>() - 1,
      );
      (&raw mut (*copy.as_mut_ptr()).layout.tag).write(tag);
      copy.assume_init()
    };
    if handle.layout.is_inline() {
      // The copy is for this arm alone: it gives its address to a call, which keeps it in memory.
      let inline = ManuallyDrop::new(handle);
      // SAFETY: The caller gives the handle up after a success, and this copy is never dropped.
      return unsafe { inline.copy_into_vec(alloc) };
    }
    let mut this = ManuallyDrop::new(handle);
    let meta = this.layout.two_word_meta();
    // SAFETY: On failure the caller resumes owning the same reference.
    let Some(mut original) = (unsafe { this.layout.take_two_word_original(meta) }) else {
      return Err((R::of(Refusal::Shared), alloc));
    };
    if meta & WINDOW == WINDOW && original.len() != (meta & MAX_LEN) {
      let start = start(meta);
      original.truncate(start + (meta & MAX_LEN));
      vector::drop_front(&mut original, start);
    }
    Ok(original)
  }

  // As `owner::vector_into_mut`, for a two-word handle.
  pub(super) fn take_two_word_mut<R: InlineSize, E>(
    self,
    fail: impl FnOnce(Self, Refusal) -> E,
  ) -> Result<VecMut<T, R, A>, E> {
    let mut this = ManuallyDrop::new(self);
    let meta = this.layout.two_word_meta();
    let state = this.layout.exclusive_state();
    let raw = state.addr() & 1 != 0;
    // SAFETY: An even state is a live header, to which this handle has a reference.
    if !raw && unsafe { VecHeader::<T, A>::strong_count(state) } != 1 {
      return Err(fail(ManuallyDrop::into_inner(this), Refusal::Shared));
    }
    let alloc = if raw {
      vector::unit_ref::<A>()
    } else {
      // SAFETY: As above. The header lives until `finish`, after the last use of this borrow.
      unsafe { VecHeader::<T, A>::allocator(state) }
    };
    let memory = match OwnedWindow::<T, A>::reserve(alloc) {
      Ok(memory) => memory,
      Err(layout) => {
        return Err(fail(
          ManuallyDrop::into_inner(this),
          Refusal::Memory(layout),
        ));
      }
    };
    // SAFETY: This handle is the only owner, and is never dropped or used again. The mutable
    // window owns the complete original allocation. Nothing has failed since the reservation.
    let original = unsafe {
      if raw {
        Layout::<T, S>::take_raw_two_word(state, meta)
      } else {
        VecHeader::<T, A>::finish(state)
      }
    };
    let start = start(meta);
    let range = start..start + (meta & MAX_LEN);
    // SAFETY: The memory is fresh, and from the allocator that came out with the vector.
    let thaw = unsafe { Thaw::new(memory, OwnedWindow::from_vec(original), range) };
    Ok(VecMut::from_thaw(thaw))
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::VecN;
  use std::vec;
  use std::vec::Vec as StdVec;

  type TwoWord<T> = VecN<T, { 2 * size_of::<usize>() }>;

  #[test]
  fn two_word_full_take_preserves_the_input_allocation() {
    if !vector::AVAILABLE {
      return;
    }
    for (len, spare) in [
      (1, 0),
      (7, 0),
      (31, 0),
      (32, 0),
      (64, 0),
      (65, 0),
      (127, 0),
      (4096, 0),
      (64, 1),
      (64, 64),
    ] {
      let mut values = StdVec::with_capacity(len + spare);
      values.extend(0..len);
      let (base, capacity) = (values.as_ptr(), values.capacity());
      let mut vector = TwoWord::try_from_vec(values).unwrap();
      assert_eq!(vector.layout.exclusive_state().addr() & 1 != 0, spare == 0);
      vector.advance(0);
      vector.truncate(len);
      assert!(vector.is_unique());
      assert_eq!(vector.as_slice().as_ptr(), base);
      let mut slot = Some(vector);
      let returned = core::hint::black_box(slot.take().unwrap())
        .try_into_vec()
        .ok()
        .unwrap();
      assert!(slot.is_none());
      assert_eq!((returned.as_ptr(), returned.capacity()), (base, capacity));
      assert!(returned.into_iter().eq(0..len));
    }
  }

  #[test]
  fn two_word_vectors_stay_raw_at_exact_capacity_and_take_one_placed_header_otherwise() {
    if !vector::AVAILABLE {
      return;
    }
    fn check<T>(element: T, shared: bool)
    where
      T: Copy + core::fmt::Debug + PartialEq + Send + Sync,
    {
      for len in [0, 1, 64, 65] {
        for spare in [0, 1, 3, 4, 9] {
          for recover in [false, true] {
            let mut values = StdVec::with_capacity(len + spare);
            values.resize(len, element);
            let (base, capacity) = (values.as_ptr(), values.capacity());
            // The spare count selects the owner only at this exact capacity.
            assert_eq!(capacity, len + spare);
            let mut source = if shared {
              TwoWord::<T>::try_from_shared_vec(values)
            } else {
              TwoWord::<T>::try_from_vec(values)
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
            let meta = source.layout.two_word_meta();
            let state = source.layout.exclusive_state();
            if spare == 0 {
              // An exact vector is its own owner. The odd state is its pointer,
              // and the tag holds a short length or the pointer's parity.
              let tag = if base.addr() & 1 != 0 {
                ODD_FULL
              } else if (1..=64).contains(&len) {
                SHORT + (len - 1) as u8
              } else {
                EVEN_FULL
              };
              assert_eq!((state.addr() & 1, source.layout.tag.get()), (1, tag));
              assert_eq!(
                (raw_base::<T>(state, meta).cast_const(), meta & MAX_LEN),
                (base, len)
              );
            } else {
              // Any spare capacity takes a header, and the window spans the vector.
              assert_eq!(state.addr() & 1, 0);
              assert_eq!(
                (meta & WINDOW, start(meta), meta & MAX_LEN),
                (WINDOW, 0, len)
              );
              // SAFETY: An even state is the live header this handle owns.
              let (held, strong) = unsafe {
                (
                  (*state.cast::<VecHeader<T>>()).base,
                  VecHeader::<T>::strong_count(state),
                )
              };
              assert_eq!((held, strong), (base, 1));
              let offset = state.addr().wrapping_sub(base.addr());
              if spare * size_of::<T>() >= size_of::<VecHeader<T>>() {
                // Nothing pads a word-aligned tail.
                assert!(align_of::<T>() >= align_of::<VecHeader<T>>());
                assert_eq!(offset, len * size_of::<T>());
              } else {
                // A box lies outside every byte of the vector's allocation.
                assert!(offset >= capacity * size_of::<T>());
              }
            }
            // A clone and a range share the window, and the source is the
            // vector's only owner again once both are gone. An empty range
            // holds no storage.
            {
              let peer = source.clone();
              let range = source.slice(..);
              assert!(!source.is_unique() && !peer.is_unique());
              assert_eq!((peer.as_slice().as_ptr(), peer.len()), (base, len));
              if len == 0 {
                assert!(range.layout.is_inline());
              } else {
                assert_eq!((range.as_slice().as_ptr(), range.len()), (base, len));
              }
              drop(peer);
              drop(range);
              assert!(source.is_unique());
              assert_eq!((source.as_slice().as_ptr(), source.len()), (base, len));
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
    const { assert!(size_of::<[usize; 4]>() == size_of::<VecHeader<[usize; 4]>>()) };
    for shared in [false, true] {
      check(usize::MAX / 3, shared);
      // One spare element of this size holds the header itself.
      check([usize::MAX / 3; 4], shared);
      // A byte vector's pointer can be odd, and none of these spare counts
      // gives it room for a header.
      check(0x55u8, shared);
    }
  }

  #[test]
  fn two_word_inline_take_keeps_a_pointer_split_across_the_words() {
    #[derive(Clone, Copy)]
    #[repr(C, packed)]
    struct Packed<'a> {
      byte: u8,
      reference: &'a u8,
    }
    let value = 53;
    let handle = TwoWord::try_inline_from_slice(&[Packed {
      byte: 9,
      reference: &value,
    }])
    .unwrap();
    let mut slot = Some(handle);
    let recovered = core::hint::black_box(slot.take().unwrap())
      .try_into_vec()
      .ok()
      .unwrap();
    let reference = recovered[0].reference;
    assert!(ptr::eq(reference, &value));
    assert_eq!((recovered[0].byte, *reference), (9, 53));
  }

  #[test]
  fn two_word_edited_ranges_thaw_at_their_original_offset() {
    if !vector::AVAILABLE {
      return;
    }
    #[derive(Clone, Copy, Debug, PartialEq)]
    #[repr(C)]
    struct Padded<'a> {
      n: u8,
      reference: &'a u32,
    }

    let referent = 19;
    let mut original = StdVec::with_capacity(32);
    original.extend((0..6).map(|n| Padded {
      n,
      reference: &referent,
    }));
    let (base, capacity) = (original.as_ptr(), original.capacity());
    let mut view = TwoWord::try_from_vec(original).unwrap();
    view.advance(1);
    view.truncate(4);
    let before = view.as_slice();
    let mut middle = view.slice(1..4);
    assert_eq!(before[1].n, 2);
    assert!(ptr::eq(before[1].reference, &referent));
    let middle_base = base.wrapping_add(2);
    assert_eq!(middle.as_slice().as_ptr(), middle_base);
    middle.truncate(2);
    assert!(middle.try_into_vec().is_err());
    let suffix = view.split_off(1);
    let suffix = suffix.try_into_mut().err().unwrap();
    drop(view);
    let mut writable = suffix.try_into_mut().ok().unwrap();
    assert_eq!(writable.as_slice().as_ptr(), middle_base);
    assert_eq!(writable.capacity(), capacity - 2);
    writable.as_mut_slice()[1].n = 42;
    let recovered = writable.into_vec();
    assert_eq!((recovered.as_ptr(), recovered.capacity()), (base, capacity));
    assert_eq!(
      recovered.iter().map(|v| v.n).collect::<StdVec<_>>(),
      [2, 42, 4]
    );
  }

  #[cfg(feature = "std")]
  #[test]
  fn two_word_first_shares_keep_live_borrows_and_one_owner() {
    if !vector::AVAILABLE {
      return;
    }
    let mut original = StdVec::with_capacity(64);
    original.extend(0..64);
    let (base, capacity) = (original.as_ptr(), original.capacity());
    let source = TwoWord::try_from_vec(original).unwrap();
    let borrow = source.as_slice();
    let barrier = std::sync::Barrier::new(3);
    let (whole, middle, tail) = std::thread::scope(|threads| {
      let clone = threads.spawn(|| {
        barrier.wait();
        source.clone()
      });
      let slice = threads.spawn(|| {
        barrier.wait();
        source.slice(5..9)
      });
      barrier.wait();
      let tail = source.slice(63..);
      (clone.join().unwrap(), slice.join().unwrap(), tail)
    });
    assert_eq!((borrow[63], whole.as_slice().as_ptr()), (63, base));
    assert_eq!(tail.as_slice().as_ptr(), base.wrapping_add(63));
    assert!(!middle.is_unique());
    let mut middle = middle.try_into_vec().err().unwrap();
    drop((whole, tail, source));
    assert!(middle.is_unique());
    middle.advance(1);
    let recovered = middle.try_into_vec().ok().unwrap();
    assert_eq!((recovered.as_ptr(), recovered.capacity()), (base, capacity));
    assert_eq!(recovered, [6, 7, 8]);
  }

  #[test]
  fn two_word_metadata_preserves_maximum_ranges_and_both_pointer_parities() {
    assert_eq!(start(window(MAX_LEN, 0)), MAX_LEN);
    assert_eq!(start(window(MAX_LEN - 1, 1)), MAX_LEN - 1);
    assert_eq!(window(0, MAX_LEN) & MAX_LEN, MAX_LEN);
    #[repr(align(2))]
    struct Pair([u8; 2]);
    let mut pair = Pair([13, 17]);
    let even = pair.0.as_mut_ptr();
    let odd = even.wrapping_add(1);
    let shift = super::super::super::TAG_SHIFT;
    assert_eq!(
      raw_base::<u8>(odd.cast(), (EVEN_FULL as usize) << shift),
      even
    );
    assert_eq!(raw_base::<u8>(odd.cast(), (SHORT as usize) << shift), even);
    assert_eq!(
      raw_base::<u8>(odd.cast(), (ODD_FULL as usize) << shift),
      odd
    );
  }

  #[test]
  fn two_word_empty_and_zst_inputs_retain_the_inline_rules() {
    let empty = TwoWord::<u8>::try_from_vec(StdVec::new()).unwrap();
    assert!(empty.layout.is_inline() && empty.is_empty());
    if vector::AVAILABLE {
      let values = StdVec::<u8>::with_capacity(3);
      let base = values.as_ptr();
      let empty = TwoWord::try_from_vec(values).unwrap();
      assert!(empty.is_empty() && empty.is_unique());
      assert_eq!(empty.as_slice().as_ptr(), base);
      let returned = empty.try_into_vec().ok().unwrap();
      assert_eq!((returned.as_ptr(), returned.capacity()), (base, 3));
    }
    let count = TwoWord::<()>::INLINE_CAPACITY;
    assert!(
      TwoWord::try_from_vec(vec![(); count])
        .unwrap()
        .layout
        .is_inline()
    );
    assert_eq!(
      TwoWord::try_from_vec(vec![(); count + 1])
        .err()
        .unwrap()
        .into_value()
        .len(),
      count + 1
    );
  }

  #[test]
  fn two_word_forced_vec_and_box_move_noncopy_and_drop_hidden_elements_once() {
    use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    if !vector::AVAILABLE {
      return;
    }
    struct Counted<'a>(&'a AtomicUsize);
    impl Drop for Counted<'_> {
      fn drop(&mut self) {
        self.0.fetch_add(1, Relaxed);
      }
    }
    for mode in [0, 1, 64, usize::MAX] {
      let counts: [AtomicUsize; 5] = core::array::from_fn(|_| AtomicUsize::new(0));
      let spare = if mode == usize::MAX { 0 } else { mode };
      let mut values = StdVec::with_capacity(5 + spare);
      values.extend(counts.iter().map(Counted));
      let (base, capacity) = (values.as_ptr(), values.capacity());
      let source = if mode == usize::MAX {
        TwoWord::try_from_boxed_slice(values.into_boxed_slice())
          .ok()
          .unwrap()
      } else {
        TwoWord::try_from_shared_vec(values).ok().unwrap()
      };
      let view = source.slice(1..4);
      let view = view.try_into_mut().err().unwrap();
      drop(source);
      let returned = view.try_into_vec().ok().unwrap();
      assert_eq!(
        (returned.as_ptr(), returned.capacity(), returned.len()),
        (base, capacity, 3)
      );
      assert_eq!(counts.each_ref().map(|v| v.load(Relaxed)), [1, 0, 0, 0, 1]);
      drop(returned);
      assert!(counts.iter().all(|v| v.load(Relaxed) == 1));
    }
    for empty in [StdVec::<Counted<'_>>::new(), StdVec::with_capacity(7)] {
      let (base, capacity) = (empty.as_ptr(), empty.capacity());
      let source = TwoWord::try_from_shared_vec(empty).ok().unwrap();
      let peer = source.clone();
      drop(source);
      let returned = peer.try_into_vec().ok().unwrap();
      assert_eq!(
        (returned.as_ptr(), returned.capacity(), returned.len()),
        (base, capacity, 0)
      );
    }
    assert!(TwoWord::try_from_shared_vec(vec![()]).is_err());
    assert!(TwoWord::try_from_boxed_slice(vec![()].into_boxed_slice()).is_err());
  }

  #[cfg(feature = "std")]
  #[test]
  fn two_word_panicking_hidden_drop_releases_the_rest_once() {
    use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    if !vector::AVAILABLE {
      return;
    }
    struct Element<'a> {
      count: &'a AtomicUsize,
      panic: bool,
    }
    impl Drop for Element<'_> {
      fn drop(&mut self) {
        self.count.fetch_add(1, Relaxed);
        if self.panic {
          panic!("hidden tail");
        }
      }
    }
    for thaw in [false, true] {
      let counts: [AtomicUsize; 4] = core::array::from_fn(|_| AtomicUsize::new(0));
      let items = counts
        .iter()
        .enumerate()
        .map(|(i, count)| Element {
          count,
          panic: i == 2,
        })
        .collect();
      let mut source = TwoWord::try_from_shared_vec(items).ok().unwrap();
      source.truncate(2);
      let result = std::panic::catch_unwind(|| {
        if thaw {
          drop(source.try_into_mut());
        } else {
          drop(source.try_into_vec());
        }
      });
      assert!(result.is_err());
      assert!(counts.iter().all(|v| v.load(Relaxed) == 1));
    }
  }

  #[test]
  fn two_word_thaw_and_refreeze_retain_the_visible_address_and_reject_shared_windows() {
    if !vector::AVAILABLE {
      return;
    }
    for offset in [0, 2] {
      let values = b"1234567".to_vec();
      let (base, capacity) = (values.as_ptr(), values.capacity());
      let source = TwoWord::try_from_vec(values).unwrap();
      let mut mutable = source.try_into_mut().ok().unwrap();
      mutable.advance(offset);
      mutable.as_mut_slice()[0] = b'*';
      let frozen = mutable.try_freeze().ok().unwrap();
      assert_eq!(frozen.as_slice().as_ptr(), base.wrapping_add(offset));
      assert_eq!(frozen.as_slice()[0], b'*');
      let mut mutable = frozen.try_into_mut().ok().unwrap();
      let suffix = mutable.split_off(2);
      let mut mutable = mutable.try_freeze().err().unwrap().into_value();
      assert_eq!(mutable.as_slice().as_ptr(), base.wrapping_add(offset));
      mutable.as_mut_slice()[1] = b'!';
      let suffix = suffix.try_freeze().err().unwrap().into_value();
      assert_eq!(suffix.as_slice().as_ptr(), base.wrapping_add(offset + 2));
      drop(suffix);
      let frozen = mutable.try_freeze().ok().unwrap();
      assert_eq!(frozen.as_slice(), b"*!");
      let returned = frozen.try_into_vec().ok().unwrap();
      assert_eq!((returned.as_ptr(), returned.capacity()), (base, capacity));
    }
    let mut head =
      crate::VecMutN::<_, { 2 * size_of::<usize>() }>::try_from_vec(b"abcd".to_vec()).unwrap();
    let tail = head.split_off(2);
    let tail_base = tail.as_slice().as_ptr();
    drop(head);
    let tail = tail.try_freeze().err().unwrap().into_value();
    assert_eq!(tail.as_slice().as_ptr(), tail_base);
  }

  #[cfg(target_pointer_width = "32")]
  #[test]
  fn two_word_length_and_spare_boundaries_keep_the_original() {
    if !vector::AVAILABLE {
      return;
    }
    for spare in [0, 1, 64] {
      let mut values = StdVec::with_capacity(MAX_LEN + spare);
      values.resize(MAX_LEN, 7u8);
      let (base, capacity) = (values.as_ptr(), values.capacity());
      let mut source = TwoWord::try_from_vec(values).unwrap();
      source.advance(MAX_LEN - 1);
      // An empty slice holds no storage, so an advanced clone is the empty window here.
      let mut empty = source.clone();
      empty.advance(1);
      assert_eq!(empty.as_slice().as_ptr(), base.wrapping_add(MAX_LEN));
      drop(source);
      let recovered = empty.try_into_vec().ok().unwrap();
      assert_eq!(
        (recovered.as_ptr(), recovered.capacity(), recovered.len()),
        (base, capacity, 0)
      );
    }
    let values = vec![1u8; MAX_LEN + 1];
    let (base, capacity) = (values.as_ptr(), values.capacity());
    let returned = TwoWord::try_from_vec(values).err().unwrap().into_value();
    assert_eq!(
      (returned.as_ptr(), returned.capacity(), returned.len()),
      (base, capacity, MAX_LEN + 1)
    );
  }

  // The memory comes zeroed from the system, and the test touches a few pages of it. Miri would
  // fill it, and ThreadSanitizer's shadow memory for it exhausts a runner.
  #[cfg(all(target_pointer_width = "64", not(miri), not(packvec_tsan)))]
  #[test]
  fn two_word_length_boundary_at_two_gibibytes() {
    let whole = |values: &StdVec<u8>| (values.as_ptr(), values.len(), values.capacity());

    let values = vec![0u8; MAX_LEN];
    let parts = whole(&values);
    assert_eq!(parts.2, MAX_LEN);
    let source = TwoWord::try_from_vec(values).unwrap();
    let last = source.slice(MAX_LEN - 1..);
    assert_eq!(last.as_slice().as_ptr(), parts.0.wrapping_add(MAX_LEN - 1));
    assert_eq!((source.len(), last.as_slice()), (MAX_LEN, &[0][..]));
    drop(last);
    assert_eq!(whole(&source.try_into_vec().unwrap()), parts);

    // One element more is refused at exact capacity, and also where the header has room.
    for spare in [0, 64] {
      let mut values = vec![0u8; MAX_LEN + 1 + spare];
      values.truncate(MAX_LEN + 1);
      let parts = whole(&values);
      for take in [TwoWord::try_from_vec, TwoWord::try_from_shared_vec] {
        values = take(values).err().unwrap().into_value();
        assert_eq!(whole(&values), parts);
      }
    }
  }

  // An exact-capacity vector of `len` bytes counting from zero.
  fn counting(len: usize) -> StdVec<u8> {
    let mut values = StdVec::with_capacity(len);
    values.extend((0..len).map(|i| i as u8));
    assert_eq!(values.capacity(), len);
    values
  }

  // A raw two-word vector moves whole as the full raw marker of a wide descriptor, which the
  // default budget promotes on its first share and from which it recovers or thaws the vector.
  #[test]
  fn raw_two_word_vectors_move_as_full_markers() {
    if !vector::AVAILABLE {
      return;
    }
    // Short and long exact vectors, under the short or the full tag.
    for len in [2, 64, 65] {
      for frame_first in [false, true] {
        let values = counting(len);
        let base = values.as_ptr();
        let mut source = TwoWord::<u8>::try_from_shared_vec(values).unwrap();
        assert_eq!(source.layout.exclusive_state().addr() & 1, 1);
        let mut moved = source.split_to_default(len).unwrap();
        assert!(source.layout.is_inline());
        assert_eq!(vector::full_len(moved.layout.owner()), Some(len));
        assert_eq!((moved.as_slice().as_ptr(), moved.len()), (base, len));
        assert!(moved.is_unique());
        let peer = moved.clone();
        assert!(!vector::raw(moved.layout.owner()));
        let middle = moved.slice(1..len);
        moved.advance(1);
        assert_eq!(peer.as_slice().as_ptr(), base);
        assert_eq!(middle.as_slice().as_ptr(), base.wrapping_add(1));
        if frame_first {
          drop(peer);
          drop(middle);
        } else {
          drop(middle);
          drop(peer);
        }
        assert!(moved.is_unique());
        let rest = moved.try_into_vec().ok().unwrap();
        assert_eq!((rest.as_ptr(), rest.capacity()), (base, len));
        assert!(rest.iter().copied().eq((1..len).map(|i| i as u8)));
      }
      let values = counting(len);
      let base = values.as_ptr();
      let mut source = TwoWord::<u8>::try_from_shared_vec(values).unwrap();
      let moved = source.split_to_default(len).unwrap();
      let thawed = moved.try_into_mut().ok().unwrap();
      assert_eq!((thawed.as_slice().as_ptr(), thawed.capacity()), (base, len));
    }
  }

  // A two-word header window moves with its start, from which the default budget's thaw and
  // recovery read the window's place in the vector.
  #[test]
  fn a_two_word_header_moves_with_its_window_start() {
    if !vector::AVAILABLE {
      return;
    }
    for thaw in [false, true] {
      let mut values = StdVec::with_capacity(96);
      values.extend(0..64u8);
      let (base, capacity) = (values.as_ptr(), values.capacity());
      let mut source = TwoWord::<u8>::try_from_shared_vec(values).unwrap();
      assert_eq!(source.layout.exclusive_state().addr() & 1, 0);
      source.advance(5);
      let moved = source.split_to_default(source.len()).unwrap();
      assert!(source.layout.is_inline());
      assert_eq!(moved.as_slice().as_ptr(), base.wrapping_add(5));
      assert!(moved.as_slice().iter().copied().eq(5..64u8));
      assert!(moved.is_unique());
      if thaw {
        let thawed = moved.try_into_mut().ok().unwrap();
        assert_eq!(thawed.as_slice().as_ptr(), base.wrapping_add(5));
        assert_eq!(thawed.capacity(), capacity - 5);
      } else {
        let rest = moved.try_into_vec().ok().unwrap();
        assert_eq!((rest.as_ptr(), rest.capacity()), (base, capacity));
        assert!(rest.iter().copied().eq(5..64u8));
      }
    }
  }

  // A share promotes a raw two-word vector in place, and the source keeps its full tag over the
  // header once the share is dropped. That window starts at the vector's base, the empty vector's
  // dangling one included.
  #[test]
  fn a_two_word_header_under_a_full_tag_moves_from_the_base() {
    if !vector::AVAILABLE {
      return;
    }
    for len in [10, 100] {
      let values = counting(len);
      let base = values.as_ptr();
      let mut source = TwoWord::<u8>::try_from_shared_vec(values).unwrap();
      drop(source.clone());
      assert_eq!(source.layout.exclusive_state().addr() & 1, 0);
      assert_ne!(source.layout.two_word_meta() & WINDOW, WINDOW);
      let moved = source.split_to_default(len).unwrap();
      assert_eq!((moved.as_slice().as_ptr(), moved.len()), (base, len));
      let rest = moved.try_into_vec().ok().unwrap();
      assert_eq!((rest.as_ptr(), rest.capacity()), (base, len));
    }
    let mut source = TwoWord::<u8>::try_from_shared_vec(StdVec::new()).unwrap();
    assert!(source.layout.is_inline() && source.allocator().is_none());
    drop(source.clone());
    assert!(source.layout.is_inline());
    assert!(source.split_to_default(0).is_none());
    assert!(source.is_unique());
  }

  // An unallocated empty vector yields an empty inline handle.
  #[test]
  fn an_empty_unallocated_two_word_vector_stays_inline() {
    if !vector::AVAILABLE {
      return;
    }
    let empty = StdVec::<u8>::new();
    let base = empty.as_ptr();
    let mut source = TwoWord::<u8>::try_from_shared_vec(empty).unwrap();
    assert!(source.layout.is_inline() && source.allocator().is_none());
    assert!(source.split_to_default(0).is_none());
    assert!(source.is_empty() && source.is_unique());
    let recovered = source.try_into_vec().ok().unwrap();
    assert_eq!((recovered.as_ptr(), recovered.capacity()), (base, 0));
  }

  // The whole-window thaw refuses a two-word window that another handle shares, and leaves it as
  // it was. Alone, the window thaws in place.
  #[test]
  fn the_two_word_thaw_refuses_a_shared_window() {
    if !vector::AVAILABLE {
      return;
    }
    let values = counting(64);
    let base = values.as_ptr();
    let mut source = TwoWord::<u8>::try_from_shared_vec(values).unwrap();
    let peer = source.clone();
    assert!(source.take_mut_default().is_none());
    assert_eq!((source.as_slice().as_ptr(), source.len()), (base, 64));
    assert!(!source.is_unique());
    drop(peer);
    let thawed = source.take_mut_default().unwrap();
    assert!(source.layout.is_inline());
    assert_eq!((thawed.as_slice().as_ptr(), thawed.capacity()), (base, 64));
  }
}
