#[cfg(any(feature = "std", feature = "alloc"))]
use super::mutable::OwnedWindow;
use super::{COMPACT_STATIC, EXTERNAL, ExternalPrefix, InlineSize, Layout};
use crate::{Vec, VecMut, layout::DEFAULT_ALLOC};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::{
  block::Memory,
  error::{ConversionError, Refusal},
};
use core::{alloc::Allocator, mem::ManuallyDrop, num::NonZeroU8, ops::Range, ptr, slice};
#[cfg(packvec_atomic)]
use std::boxed::Box;
#[cfg(any(feature = "std", feature = "alloc"))]
use std::vec::Vec as StdVec;

#[cfg(packvec_atomic)]
mod arc;
#[cfg(packvec_atomic)]
mod owner;
#[cfg(packvec_atomic)]
mod two_word;
#[cfg(packvec_atomic)]
mod vector;

#[cfg(packvec_atomic)]
pub(super) use vector::header_room;

#[cfg(packvec_atomic)]
pub(super) const fn header_layout<T, A: Allocator>() -> core::alloc::Layout {
  vector::VecHeader::<T, A>::LAYOUT
}

#[cfg(packvec_atomic)]
type HandleWord = core::mem::MaybeUninit<[u8; size_of::<usize>()]>;

/// What a public form is told of a take that failed: the reason, or `()` for a form whose error has one
/// meaning.
///
/// The out-of-line half of a take settles this. Settled in the half that is inlined, it makes that too
/// large for the compiler to inline into its callers.
#[cfg(any(feature = "std", feature = "alloc"))]
trait Reason {
  fn of(refusal: Refusal) -> Self;
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl Reason for Refusal {
  #[inline(always)]
  fn of(refusal: Refusal) -> Self {
    refusal
  }
}

// Refused memory ends the process.
#[cfg(any(feature = "std", feature = "alloc"))]
impl Reason for () {
  #[inline(always)]
  fn of(refusal: Refusal) -> Self {
    ConversionError::new((), refusal).unfit()
  }
}

/// Memory for elements that are about to be shared, and the place of their header where the elements
/// have no bytes that could hold it. It owns nothing.
#[cfg(packvec_atomic)]
pub(crate) struct Room<T, A: Allocator> {
  base: *mut T,
  capacity: usize,
  place: Option<vector::HeaderPlace<T, A>>,
}

// std::vec::Vec's accessors supply the raw parts independently of its private field
// order. This record describes the initialized words of the resulting handle.
#[cfg(packvec_atomic)]
#[repr(C)]
struct WideVecWords {
  prefix: ExternalPrefix,
  len: usize,
  tag_word: usize,
}

#[cfg(packvec_atomic)]
impl WideVecWords {
  fn new<T>(data: *const T, owner: *const (), len: usize, tag: u8) -> Self {
    Self {
      prefix: ExternalPrefix {
        data: data.cast(),
        owner,
      },
      len,
      tag_word: ((tag as usize) << super::TAG_SHIFT).to_le(),
    }
  }
}

// Strong Arc pointers are non-null and aligned. No actual managed pointer
// tagged by adding one can have this address. The sentinel is never dereferenced.
const STATIC_OWNER: *const () = ptr::without_provenance(1);

impl<T, S: InlineSize> Layout<T, S> {
  #[cfg(packvec_atomic)]
  #[inline(always)]
  fn adopt_wide_vec<A: Allocator>(
    values: StdVec<T, A>,
  ) -> Result<Self, ConversionError<StdVec<T, A>>> {
    const {
      assert!(size_of::<WideVecWords>() == 4 * size_of::<usize>());
    }
    assert!(S::HANDLE_BYTES >= 4 * size_of::<usize>() && S::HANDLE_BYTES <= 128);
    assert!(vector::AVAILABLE && size_of::<T>() != 0);
    let (data, len, capacity, alloc) = vector::take_apart(values);
    let owner = if capacity == len && (len == 0 || vector::keeps_raw::<A>()) {
      if len == 0 {
        // There is no memory to keep, so there is no block for the allocator, which is dropped.
        return Ok(Self::empty_inline());
      }
      core::mem::forget(alloc);
      vector::full_owner(len)
    } else {
      // SAFETY: These are the parts of the vector, which nothing else holds.
      unsafe { vector::place_header::<T, A, { vector::ANY_LEN }>(data, len, capacity, alloc) }?
    };
    let parts = WideVecWords::new(data, owner, len, EXTERNAL);
    let mut storage = core::mem::MaybeUninit::<Self>::uninit();
    let dest = storage.as_mut_ptr();
    let count = S::HANDLE_BYTES / size_of::<usize>();
    // SAFETY: Both records are repr(C), and verify_size checks the handle's
    // word alignment, cursor and tag offsets. The first three words hold the
    // typed pointer prefix and native length. At these sizes the final word
    // covers the complete cursor and tag, with a nonzero final address byte
    // on either endian. Any intervening words belong to the MaybeUninit payload.
    unsafe {
      if count == 4 {
        dest.cast::<WideVecWords>().write(parts);
      } else {
        dest.cast::<ExternalPrefix>().write(parts.prefix);
        dest.cast::<usize>().add(2).write(parts.len);
        dest.cast::<usize>().add(count - 1).write(parts.tag_word);
      }
      Ok(storage.assume_init())
    }
  }

  pub(crate) const fn try_static(data: *const T, len: usize) -> Option<Self> {
    if !Self::FITS_EXTERNAL || len > isize::MAX as usize {
      return None;
    }
    let kind = if Self::COMPACT_EXTERNAL {
      COMPACT_STATIC
    } else {
      NonZeroU8::new(EXTERNAL).unwrap()
    };
    Some(Self::external(data, STATIC_OWNER, len, kind))
  }

  fn external_kind(owner: *const ()) -> NonZeroU8 {
    if !Self::COMPACT_EXTERNAL {
      return NonZeroU8::new(EXTERNAL).unwrap();
    }
    if ptr::eq(owner, STATIC_OWNER) {
      COMPACT_STATIC
    } else {
      NonZeroU8::new(EXTERNAL).unwrap()
    }
  }

  #[cfg(packvec_atomic)]
  fn owner_slot(&self) -> &vector::AtomicPtr<()> {
    let prefix = self.external_ptr().cast_mut();
    // SAFETY: The external descriptor guarantees that the whole field exists.
    let word = unsafe { (&raw mut (*prefix).owner).cast::<*mut ()>() };
    debug_assert!(word.cast::<vector::AtomicPtr<()>>().is_aligned());
    // SAFETY: The enclosing layout aligns this initialized pointer word. It
    // is inside a real UnsafeCell. Only the owner word can change through a
    // shared reference, and all accesses to a promotable slot are atomic.
    unsafe { vector::AtomicPtr::from_ptr(word) }
  }

  fn owner(&self) -> *const () {
    #[cfg(packvec_atomic)]
    if vector::AVAILABLE && self.uses_external_owner() {
      return self
        .owner_slot()
        .load(core::sync::atomic::Ordering::Acquire);
    }
    // SAFETY: A compact static descriptor is immutable. Platforms without
    // raw std::vec::Vec owners never update the slot through a shared reference.
    unsafe { (*self.external_ptr()).owner }
  }

  #[cfg(not(packvec_atomic))]
  #[allow(
    clippy::extra_unused_type_parameters,
    reason = "the callers name the allocator of a shared owner in every build"
  )]
  unsafe fn retain_owner<A: Allocator>(
    &self,
    _data: *const (),
    _len: usize,
    _front: usize,
    _back: usize,
  ) -> *const () {
    self.owner()
  }

  /// # Safety
  ///
  /// `data` and `len` must be the current external descriptor's data word and
  /// visible length. Removing `front` and `back` elements must stay within it.
  #[cfg(packvec_atomic)]
  unsafe fn retain_owner<A: Allocator>(
    &self,
    data: *const (),
    len: usize,
    front: usize,
    back: usize,
  ) -> *const () {
    // SAFETY: The source pins this acquired owner and the caller supplies its window.
    unsafe { self.retain_loaded_owner::<A>(self.owner(), data, len, front, back) }
  }

  /// # Safety
  ///
  /// `owner` must come from this live external descriptor, with an acquire
  /// load if its slot can be promoted. `data` and `len` must be the source's
  /// data word and visible length. The ends omitted by `front` and `back`
  /// must fit together within that window.
  #[cfg(packvec_atomic)]
  #[inline]
  unsafe fn retain_loaded_owner<A: Allocator>(
    &self,
    owner: *const (),
    data: *const (),
    len: usize,
    front: usize,
    back: usize,
  ) -> *const () {
    // SAFETY: The borrowed source pins its immutable window. A raw marker can
    // occur only in its atomic owner slot. The full marker carries the original
    // length and capacity. Publication retains the peer even if another
    // borrower wins the race.
    unsafe {
      if let Some(full_len) = vector::full_len(owner) {
        return vector::publish::<T, A>(
          self.owner_slot(),
          owner,
          vector::Parts::new(data.cast(), full_len, full_len),
        );
      }
      if vector::raw(owner) {
        return vector::promote::<T, A>(self.owner_slot(), owner, data, len);
      }
      if owner::retain_direct::<T, A>(owner) {
        return owner;
      }
      if arc::is_arc(owner) {
        if let Some(narrowed) = arc::narrow(owner, front, back) {
          arc::retain::<T>(owner, data, len);
          return narrowed;
        }
        return arc::managed_copy::<T, A>(owner, data, len);
      }
      owner::retain_managed(owner);
      owner
    }
  }

  #[cfg_attr(
    not(packvec_atomic),
    allow(
      clippy::extra_unused_type_parameters,
      reason = "the callers name the allocator of a shared owner in every build"
    )
  )]
  fn narrow_owner<A: Allocator>(&mut self, _front: usize, _back: usize) -> *const () {
    let owner = self.external_prefix_mut().owner;
    #[cfg(packvec_atomic)]
    if vector::raw(owner) {
      let owner = vector::narrow(owner, _front, _back)
        // SAFETY: The descriptor is this handle's alone, and its owner word is replaced below.
        .unwrap_or_else(|| unsafe { vector::box_raw::<T, A>(owner, self.data(), self.len()) });
      self.external_prefix_mut().owner = owner;
      return owner;
    }
    #[cfg(packvec_atomic)]
    if arc::is_arc(owner) {
      let narrowed = arc::narrow(owner, _front, _back).unwrap_or_else(|| {
        let (data, len) = (self.data(), self.external_len());
        // SAFETY: The new managed owner retains the original Arc before this
        // handle relinquishes its reference. Its elements stay live throughout.
        unsafe {
          let managed = arc::managed_copy::<T, A>(owner, data, len);
          arc::release::<T>(owner, data, len);
          managed
        }
      });
      self.external_prefix_mut().owner = narrowed;
      return narrowed;
    }
    owner
  }

  fn external_prefix_mut(&mut self) -> &mut ExternalPrefix {
    assert!(!self.is_inline(), "expected external storage");
    // SAFETY: The external tag guarantees an initialized packed prefix. We
    // have exclusive access to this handle's descriptor, independent of its peers.
    unsafe { &mut *self.payload.as_mut_ptr().cast::<ExternalPrefix>() }
  }
}

impl<T> Vec<T, typenum::U0> {
  /// Creates an empty four-word handle with zero inline capacity.
  /// This uses only `core` and works for every element type.
  pub const fn empty() -> Self {
    Self::blank()
  }
}

/// Shares a vector's buffer with zero inline capacity. An allocated input
/// keeps its original pointer and capacity, even when its length is zero.
/// Clones and ranges share the elements. An empty vector without an
/// allocation yields an empty handle that owns nothing, as [`Vec::new`] does.
/// `Send + Sync` allows the owning handles to be cloned and used across threads.
///
/// # Panics
///
/// Panics if a vector of zero-sized elements is longer than `isize::MAX`, as
/// the conversions of the standard library panic on a capacity overflow.
/// [`Vec::try_from_shared_vec`] returns such a vector instead.
///
/// An exact-capacity vector whose allocator has no size and no destructor, as the default one, is
/// kept without a block. Its first clone, slice or split then allocates one, and refused memory ends
/// the process there, unless [`Vec::try_share`] has asked for it before. Any other vector gets the block here, in its spare capacity where it fits, and
/// a refusal ends the process here: [`Vec::try_from_shared_vec`] gives the vector back instead.
#[cfg(packvec_atomic)]
impl<T: Send + Sync, A: Allocator> From<StdVec<T, A>> for Vec<T, typenum::U0, A> {
  #[inline]
  #[track_caller]
  fn from(values: StdVec<T, A>) -> Self {
    Self::adopt_four_word_vec(values)
  }
}

/// Shares a vector's buffer in the default handle without copying, even when the
/// elements would fit inline. An allocated input keeps its original pointer and
/// capacity, even when its length is zero. Clones and ranges share the elements.
/// An empty vector without an allocation yields an empty handle that owns
/// nothing, as [`Vec::new`] does. `Send + Sync` allows the owning handles to
/// be cloned and used across threads.
///
/// # Panics
///
/// Panics if a vector of zero-sized elements is longer than `isize::MAX`, as
/// the conversions of the standard library panic on a capacity overflow.
/// [`Vec::try_from_shared_vec`] returns such a vector instead.
///
/// An exact-capacity vector whose allocator has no size and no destructor, as the default one, is
/// kept without a block. Its first clone, slice or split then allocates one, and refused memory ends
/// the process there, unless [`Vec::try_share`] has asked for it before. Any other vector gets the block here, in its spare capacity where it fits, and
/// a refusal ends the process here: [`Vec::try_from_shared_vec`] gives the vector back instead.
#[cfg(packvec_atomic)]
impl<T: Send + Sync, A: Allocator> From<StdVec<T, A>> for Vec<T, crate::DefaultSize, A> {
  #[inline]
  #[track_caller]
  fn from(values: StdVec<T, A>) -> Self {
    Self::adopt_four_word_vec(values)
  }
}

#[cfg(packvec_atomic)]
impl<T: Send + Sync, S: InlineSize, A: Allocator> Vec<T, S, A> {
  // The conversion from `std::vec::Vec<T, A>` at the two four-word budgets. Non-zero-sized
  // elements take the adoption path of `try_from_vec`, which needs no Copy.
  #[inline]
  #[track_caller]
  fn adopt_four_word_vec(values: StdVec<T, A>) -> Self {
    if vector::AVAILABLE && size_of::<T>() != 0 {
      return match Layout::adopt_wide_vec(values) {
        Ok(layout) => Self::from_layout(layout),
        Err(refused) => header_refused(refused),
      };
    }
    if values.capacity() == 0 || (size_of::<T>() == 0 && values.is_empty()) {
      return Self::blank();
    }
    match Self::try_from_shared_vec(values) {
      Ok(vector) => vector,
      Err(error) => {
        drop(error.unfit());
        vector_too_long()
      }
    }
  }
}

// The allocator refused the header of a vector, in a conversion that cannot return it.
#[cfg(packvec_atomic)]
#[cold]
#[inline(never)]
fn header_refused<T, A: Allocator>(refused: ConversionError<StdVec<T, A>>) -> ! {
  // The process ends here. No element's destructor runs on the way, where it could unwind.
  core::mem::forget(refused);
  std::alloc::handle_alloc_error(vector::VecHeader::<T, A>::LAYOUT)
}

#[cfg(packvec_atomic)]
#[cold]
#[inline(never)]
#[track_caller]
fn vector_too_long() -> ! {
  panic!("vector length exceeds isize::MAX")
}

#[cfg(packvec_atomic)]
impl<T: Send + Sync, S: InlineSize, A: Allocator> TryFrom<Box<[T], A>> for Vec<T, S, A> {
  type Error = ConversionError<Box<[T], A>>;

  fn try_from(values: Box<[T], A>) -> Result<Self, Self::Error> {
    Self::try_from_boxed_slice(values)
  }
}

/// Transfers a movable window or clones the visible elements of a shared one.
#[cfg(any(feature = "std", feature = "alloc"))]
impl<T: Clone, S: InlineSize> From<Vec<T, S>> for StdVec<T> {
  fn from(vector: Vec<T, S>) -> Self {
    vector.into_vec()
  }
}

/// Transfers a mutable window or clones the visible elements of a shared one.
#[cfg(any(feature = "std", feature = "alloc"))]
impl<T: Clone, S: InlineSize> From<Vec<T, S>> for VecMut<T, S> {
  fn from(vector: Vec<T, S>) -> Self {
    vector.into_mut()
  }
}

impl<T> Vec<T> {
  /// Borrows an owner's slice without copying and drops the owner after all
  /// clones and subranges are gone.
  ///
  /// The owner is moved into its heap allocation before calling `AsRef::as_ref`,
  /// so, once the constructor has succeeded, an address-sensitive owner stays
  /// pinned at that address until final drop.
  /// Available with `alloc` or `std` on targets with pointer-width atomics, or
  /// with the `extra-platforms` feature; `from_static` handles static slices
  /// without allocation. For handle budgets other than
  /// [`DefaultSize`](crate::DefaultSize), use [`Self::try_from_owner`].
  ///
  /// ```
  /// # #[cfg(all(any(feature = "std", feature = "alloc"), any(target_has_atomic = "ptr", feature = "extra-platforms")))]
  /// # {
  /// use packvec::Bytes;
  ///
  /// let data = Bytes::from_owner(b"hello owner".to_vec());
  /// assert_eq!(data.slice(6..).as_slice(), b"owner");
  /// assert!(!data.is_unique());
  /// # }
  /// ```
  ///
  /// ```no_run
  /// # #[cfg(all(feature = "std", any(unix, windows)))]
  /// # fn run() -> std::io::Result<()> {
  /// use memmap2::Mmap;
  /// use packvec::Bytes;
  ///
  /// let file = std::fs::File::open("blob.bin")?;
  /// // SAFETY: callers ensure the mapped file is not truncated or modified while handles live.
  /// let mmap = unsafe { Mmap::map(&file)? };
  /// let bytes = Bytes::from_owner(mmap);
  /// assert!(!bytes.is_empty());
  /// # Ok(())
  /// # }
  /// # #[cfg(all(feature = "std", any(unix, windows)))]
  /// # let _ = run;
  /// ```
  ///
  /// # Panics
  ///
  /// Panics if the owner exposes more than `isize::MAX` elements.
  #[cfg(packvec_atomic)]
  #[track_caller]
  pub fn from_owner<O>(owner: O) -> Self
  where
    T: Sync,
    O: AsRef<[T]> + Send + 'static,
  {
    Self::try_from_owner(owner).unwrap_or_else(|_| panic!("owner slice length exceeds isize::MAX"))
  }

  /// Borrows a static slice in the default four-word handle. Construction and
  /// cloning leave the elements in place and require no allocation or reference counts.
  ///
  /// # Panics
  ///
  /// Panics if the slice has more than `isize::MAX` elements. Only a slice of
  /// zero-sized elements can exceed this limit.
  #[track_caller]
  pub const fn from_static(values: &'static [T]) -> Self
  where
    T: Sync,
  {
    Self::try_from_static(values).expect("static slice length exceeds isize::MAX")
  }
}

#[cfg(packvec_atomic)]
impl<T, A: Allocator> Vec<T, crate::DefaultSize, A> {
  /// Borrows an owner's slice without copying, as [`Vec::from_owner`] does, in a block from `alloc`.
  /// The allocator lives in that block, and is dropped after the owner.
  ///
  /// # Panics
  ///
  /// Panics if the owner exposes more than `isize::MAX` elements. Refused memory ends the process.
  /// [`Self::try_from_owner_in`] returns the owner in both cases.
  #[track_caller]
  pub fn from_owner_in<O>(owner: O, alloc: A) -> Self
  where
    T: Sync,
    O: AsRef<[T]> + Send + 'static,
  {
    match Self::try_from_owner_in(owner, alloc) {
      Ok(vector) => vector,
      Err(error) => {
        drop(error.unfit());
        panic!("owner slice length exceeds isize::MAX")
      }
    }
  }
}

impl<T, S: InlineSize, A: Allocator> Vec<T, S, A> {
  /// Prepares this handle for sharing without moving its elements or making a second handle.
  ///
  /// After success, cloning, slicing, splitting, advancing or truncating this handle or any of
  /// the resulting handles needs no further allocation. Calling this method again also allocates
  /// nothing.
  ///
  /// It needs the handle itself, so call it before the handle is lent to others. A handle that is
  /// taken apart and made again has to be prepared again: [`Vec::try_into_mut`] asks for a block
  /// of the buffer's own, and a full buffer can freeze into a handle that has none.
  ///
  /// An exact-capacity vector can defer its shared header until the first such operation.
  /// This method asks its allocator for that header now. A direct `Arc` window also needs a
  /// block if a subrange could hide more elements at either end than the handle can record.
  /// In all other cases, including inline and static storage, this does nothing.
  ///
  /// # Errors
  ///
  /// Returns [`AllocError`](crate::AllocError) if the allocator refuses the block. The handle
  /// is unchanged, including the address of its elements, and the call can be retried.
  ///
  /// ```
  /// # #[cfg(packvec_atomic)]
  /// # fn example() -> Result<(), packvec::AllocError> {
  /// let mut bytes = packvec::Bytes::from(vec![1, 2, 3]);
  /// bytes.try_share()?;
  /// let tail = bytes.split_off(1);
  /// assert_eq!(tail.as_slice(), &[2, 3]);
  /// # Ok(())
  /// # }
  /// # #[cfg(packvec_atomic)]
  /// # example().unwrap();
  /// ```
  pub fn try_share(&mut self) -> Result<(), crate::AllocError> {
    #[cfg(packvec_atomic)]
    if self.layout.is_two_word_vec() {
      return self.layout.try_share_two_word::<A>();
    } else if self.layout.uses_external_owner() {
      let len = self.layout.external_len();
      let prefix = self.layout.external_prefix_mut();
      let owner = prefix.owner;
      if vector::raw(owner) {
        let parts = vector::Parts::of_raw(owner, prefix.data, len);
        // SAFETY: The raw marker identifies a sole owner over a zero-sized allocator. The
        // window and its hidden ends describe the whole vector. Exclusive access lets us
        // replace its word with the single-reference header as soon as allocation succeeds.
        let header = unsafe { vector::try_raw_header::<T, A>(parts, 1) }?;
        prefix.owner = header.as_ptr().cast();
      } else if arc::is_arc(owner) && arc::narrow(owner, len, len).is_none() {
        // Each end can hide at most the whole remaining window. Check both extremes at once.
        // SAFETY: The direct Arc pins the original slice until a managed copy holds a reference.
        // On refusal the temporary reference drops with the error and the direct one stays here.
        unsafe {
          prefix.owner = arc::try_managed_copy::<T, A>(owner, prefix.data, len)
            .map_err(|_| crate::AllocError)?;
          arc::release::<T>(owner, prefix.data, len);
        }
      }
    }
    Ok(())
  }

  /// What [`Self::try_share`] does for a vector that has no block yet, through a shared borrow: after
  /// `Ok`, [`Clone::clone`] of this handle asks its allocator for nothing. Another borrower may clone
  /// meanwhile, and then its block is the one. An `Arc` window is left alone: a clone hides nothing.
  pub(crate) fn try_install_header(&self) -> Result<(), crate::AllocError> {
    #[cfg(packvec_atomic)]
    if self.layout.is_two_word_vec() {
      return self.layout.try_install_two_word::<A>();
    } else if vector::AVAILABLE && self.layout.uses_external_owner() {
      let slot = self.layout.owner_slot();
      let owner = slot
        .load(core::sync::atomic::Ordering::Acquire)
        .cast_const();
      if vector::raw(owner) {
        let parts = vector::Parts::of_raw(owner, self.layout.data(), self.layout.external_len());
        // SAFETY: The raw word was loaded from this handle's own slot, so the handle is the sole
        // owner of a vector over a zero-sized allocator, and its data and length words, which a
        // shared borrow never changes, give the whole of it.
        return unsafe { vector::try_install::<T, A>(slot, owner, parts) };
      }
    }
    Ok(())
  }

  /// Borrows the allocator in this handle's heap block.
  ///
  /// `None` means that the handle has no block, and so belongs to no allocator: its elements are
  /// inline or static, or it is empty. A direct `Arc` also gives `None`. A window that needs a
  /// separate block for its `Arc` metadata gives that block's allocator.
  /// So this is no source for the allocator that `try_into_mut_in` asks for, which is needed
  /// exactly where there is none here.
  pub fn allocator(&self) -> Option<&A> {
    if self.layout.is_inline() {
      return None;
    }
    #[cfg(packvec_atomic)]
    {
      if Layout::<T, S>::TWO_WORD_VEC {
        return Some(self.layout.two_word_allocator());
      }
      if !self.layout.uses_external_owner() {
        return None;
      }
      // The word is read once: another borrower may promote the vector meanwhile.
      let owner = self.layout.owner();
      if vector::raw(owner) {
        return Some(vector::unit_ref());
      }
      if owner == STATIC_OWNER || arc::is_arc(owner) {
        return None;
      }
      if owner.addr() & 1 == 0 {
        // SAFETY: The acquired owner is a header, and this handle has a reference to it.
        return Some(unsafe { vector::VecHeader::<T, A>::allocator(owner) });
      }
      // SAFETY: Any other owner is a managed one, and this handle has a reference to it.
      Some(unsafe { owner::managed_allocator::<T, A>(owner) })
    }
    #[cfg(not(packvec_atomic))]
    None
  }

  /// Reports whether the current window can become mutable without copying.
  /// An inline handle owns its elements. A vector or frozen mutable window
  /// must have a single immutable owner. Static slices, Arc slices and custom
  /// owners grant shared access only.
  /// Concurrent clones can change the result immediately.
  pub fn is_unique(&self) -> bool {
    if self.layout.is_inline() {
      return true;
    }
    #[cfg(packvec_atomic)]
    {
      if Layout::<T, S>::TWO_WORD_VEC {
        return self.layout.two_word_unique::<A>();
      }
      let owner = self.layout.owner();
      // SAFETY: This handle keeps the tagged owner and its table alive.
      unsafe { (owner::operations::<T, A>(owner).is_unique)(owner) }
    }
    #[cfg(not(packvec_atomic))]
    false
  }

  fn into_inline_mut(self, alloc: A) -> VecMut<T, S, A> {
    debug_assert!(self.layout.is_inline());
    let this = ManuallyDrop::new(self);
    // SAFETY: Transfer the inline elements and cursor exactly once. The move
    // does not require the current T to be Copy after a subtype coercion.
    VecMut::from_inline_layout(unsafe { ptr::read(&this.layout) }, alloc)
  }

  #[cfg(packvec_atomic)]
  unsafe fn take_external<R>(
    owner: *const (),
    data: *const (),
    len: usize,
    select: impl FnOnce(&owner::StorageVtable<T, A>) -> owner::Take<R>,
  ) -> Result<R, Refusal> {
    // SAFETY: The caller transfers the reference corresponding to this table.
    let operation = select(unsafe { owner::operations::<T, A>(owner) });
    // SAFETY: The source's destructor is suppressed. Only a failing callback
    // leaves the reference untouched, including if a skipped element's Drop panics.
    unsafe { operation(owner, data, len) }
  }

  /// Takes exclusive access to the current window without copying its elements, as
  /// [`Vec::try_into_mut`] does for the default allocator.
  ///
  /// A handle that owns its heap block alone becomes a buffer with that block's own allocator, and
  /// `alloc` is dropped. It asks that allocator for one small block. An inline or empty handle has no
  /// allocator, and its elements stay inline in a buffer with `alloc`.
  ///
  /// # Errors
  ///
  /// Returns this handle as it was in a [`ConversionError`]:
  /// [`Shared`](crate::ConversionErrorKind::Shared) if another handle shares the block,
  /// [`ReadOnly`](crate::ConversionErrorKind::ReadOnly) if the storage is a static slice, an `Arc` or a
  /// custom owner, and [`AllocError`](crate::ConversionErrorKind::AllocError) if memory is refused.
  ///
  /// The error drops `alloc`. To keep an arena, pass `&arena`.
  #[cfg(any(feature = "std", feature = "alloc"))]
  pub fn try_into_mut_in(self, alloc: A) -> Result<VecMut<T, S, A>, ConversionError<Self>> {
    if self.layout.is_inline() {
      return Ok(self.into_inline_mut(alloc));
    }
    self.thaw(ConversionError::new)
  }

  // The buffer, at any budget that holds a heap window, of a handle that is not inline, which has an
  // allocator of its own if it can be taken.
  //
  // `fail` makes the error of the public form out of the handle and the reason. So the buffer is
  // written once, into that form's own result: to change the error of a finished result moves the
  // buffer too, by loads that are wider than the stores before them.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[inline(always)]
  fn thaw<R: InlineSize, E>(
    self,
    fail: impl FnOnce(Self, Refusal) -> E,
  ) -> Result<VecMut<T, R, A>, E> {
    #[cfg(packvec_atomic)]
    {
      if Layout::<T, S>::TWO_WORD_VEC {
        return self.take_two_word_mut(fail);
      }
      let mut this = ManuallyDrop::new(self);
      let prefix = this.layout.external_prefix_mut();
      let (owner, data, len) = (prefix.owner, prefix.data, this.layout.external_len());
      // SAFETY: The callback belongs to this handle's owner. It takes the handle's reference on
      // success or unwind, and leaves it here on an error, which restores the handle.
      match unsafe { (owner::operations::<T, A>(owner).into_mut)(owner, data, len) } {
        Ok(thaw) => Ok(VecMut::from_thaw(thaw)),
        Err(refusal) => Err(fail(ManuallyDrop::into_inner(this), refusal)),
      }
    }
    // Without shared ownership only a static slice lies outside the handle.
    #[cfg(not(packvec_atomic))]
    Err(fail(self, Refusal::ReadOnly))
  }

  /// Takes exclusive access to the current window, as [`Self::try_into_mut_in`] does, and otherwise
  /// clones its elements into a buffer in `alloc`. Refused memory ends the process.
  #[cfg(any(feature = "std", feature = "alloc"))]
  pub fn into_mut_in(self, alloc: A) -> VecMut<T, S, A>
  where
    T: Clone,
  {
    if self.layout.is_inline() {
      return self.into_inline_mut(alloc);
    }
    match self.thaw(Self::unfit) {
      Ok(buffer) => buffer,
      Err(shared) => {
        let copy = clone_in(shared.as_slice(), alloc);
        VecMut::from_owned(OwnedWindow::from_vec(copy))
      }
    }
  }

  /// Moves the current window into a vector without cloning elements, as [`Vec::try_into_vec`] does
  /// for the default allocator.
  ///
  /// A handle that owns its heap block alone gives the vector up with the allocator that made its
  /// memory, which after a split of the buffer is not the one [`Self::allocator`] showed, and `alloc`
  /// is dropped. The elements of an inline or empty handle, which has no allocator, move into one new
  /// buffer from `alloc`.
  ///
  /// # Errors
  ///
  /// Returns this handle as it was in a [`ConversionError`]:
  /// [`Shared`](crate::ConversionErrorKind::Shared) if another handle shares the block,
  /// [`ReadOnly`](crate::ConversionErrorKind::ReadOnly) if the storage is a static slice, an `Arc` or a
  /// custom owner, and [`AllocError`](crate::ConversionErrorKind::AllocError) if the memory for a new
  /// buffer is refused. A frozen buffer asks its own allocator for one while a mutable sibling still
  /// shares the memory.
  ///
  /// The error drops `alloc`. To keep an arena, pass `&arena`.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[inline]
  pub fn try_into_vec_in(self, alloc: A) -> Result<StdVec<T, A>, ConversionError<Self>> {
    self.take_vec(alloc, |vector, refusal, _| {
      ConversionError::new(vector, refusal)
    })
  }

  /// Moves the current elements into a vector, as [`Self::try_into_vec_in`] does, and otherwise
  /// clones the visible window into a vector in `alloc`. Refused memory ends the process.
  ///
  /// `ThinVec::into_vec_in` differs: it always clones into `alloc`, whereas this takes the block of a
  /// handle that owns it alone, with the block's allocator, and drops `alloc`. Copy
  /// [`Self::as_slice`] to have the elements in `alloc` in any case.
  #[cfg(any(feature = "std", feature = "alloc"))]
  pub fn into_vec_in(self, alloc: A) -> StdVec<T, A>
  where
    T: Clone,
  {
    match self.take_vec(alloc, |vector, (), alloc| (vector, alloc)) {
      Ok(values) => values,
      Err((shared, alloc)) => clone_in(shared.as_slice(), alloc),
    }
  }

  // This handle, which could not be taken apart, for a form whose error has one meaning. Refused memory
  // ends the process.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[inline(always)]
  fn unfit(self, refusal: Refusal) -> Self {
    ConversionError::new(self, refusal).unfit()
  }

  // `fail` makes the error of the public form out of the handle, the reason and `alloc`, as for `thaw`.
  //
  // Only an exact vector that was never shared is taken here, and it needs no call. Every other handle
  // goes through one call, to `take_backing_vec` or `take_two_words`. This half is inlined into the
  // public forms, and those into their callers, for as long as it is small. A take behind a call
  // returns the vector in memory, stored word by word and often read back by wider loads.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[inline(always)]
  fn take_vec<R: Reason, E>(
    self,
    alloc: A,
    fail: impl FnOnce(Self, R, A) -> E,
  ) -> Result<StdVec<T, A>, E> {
    if S::HANDLE_BYTES == size_of::<usize>() {
      let capacity = Layout::<T, S>::INLINE_CAPACITY;
      if self.layout.tag.get() == super::TINY_INLINE | capacity as u8
        && size_of::<T>() != 0
        && let Ok(layout) = core::alloc::Layout::array::<T>(capacity)
        && layout.size() != 0
      {
        // This initial cursor covers the entire inline payload, whose size is a constant.
        let memory = Memory::allocate(&alloc, layout).map(Memory::into_ptr);
        let Ok(memory) = memory else {
          return Err(fail(self, R::of(Refusal::Memory(layout)), alloc));
        };
        let data = memory.as_ptr().cast::<T>();
        // SAFETY: Copy exactly `capacity` elements, including padding, to fresh memory made for
        // them, which the vector takes with its allocator. An inline handle drops none.
        return Ok(unsafe {
          ptr::copy_nonoverlapping(self.layout.payload.as_ptr().cast(), data, capacity);
          StdVec::from_raw_parts_in(data, capacity, capacity, alloc)
        });
      }
      return self.move_inline_into_vec(alloc, fail);
    }
    #[cfg(packvec_atomic)]
    {
      if Layout::<T, S>::TWO_WORD_VEC {
        return self.take_two_word_vec(alloc, fail);
      }
      let mut this = ManuallyDrop::new(self);
      let full_len = if vector::AVAILABLE && this.layout.uses_external_owner() {
        // SAFETY: The consuming handle has exclusive access to its owner slot.
        vector::full_len(unsafe { (*this.layout.external_ptr()).owner })
      } else {
        None
      };
      let (data, len, capacity, maker) = if let Some(len) = full_len {
        // SAFETY: The raw descriptor is consumed here, with the allocator that came in with it.
        let maker = unsafe { vector::take_unit::<A>() };
        (this.layout.data().cast_mut().cast(), len, len, maker)
      } else {
        if S::USIZE == 0 && this.layout.is_inline() {
          // A zero-budget inline window is empty for every element type.
          return Ok(StdVec::new_in(alloc));
        }
        // SAFETY: Only failure below reads the handle again.
        match unsafe { Self::take_backing_vec(&mut this, alloc) } {
          Ok(values) => values.into_raw_parts_with_allocator(),
          Err((reason, alloc)) => return Err(fail(ManuallyDrop::into_inner(this), reason, alloc)),
        }
      };
      // SAFETY: A full raw marker carries the original length and has matching
      // capacity. For other backings the recovered vector supplies all four parts.
      Ok(unsafe { StdVec::from_raw_parts_in(data, len, capacity, maker) })
    }
    #[cfg(not(packvec_atomic))]
    {
      if !self.layout.is_inline() {
        return Err(fail(self, R::of(Refusal::ReadOnly), alloc));
      }
      if S::USIZE == 0 {
        // A zero-budget inline window is empty for every element type.
        return Ok(StdVec::new_in(alloc));
      }
      self.move_inline_into_vec(alloc, fail)
    }
  }

  // An inline handle's elements in a vector in `alloc`.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[inline(always)]
  fn move_inline_into_vec<R: Reason, E>(
    self,
    alloc: A,
    fail: impl FnOnce(Self, R, A) -> E,
  ) -> Result<StdVec<T, A>, E> {
    // SAFETY: The callers' handle is inline. It is forgotten after a success.
    match unsafe { self.copy_into_vec(alloc) } {
      Ok(values) => {
        core::mem::forget(self);
        Ok(values)
      }
      Err((reason, alloc)) => Err(fail(self, reason, alloc)),
    }
  }

  /// As `move_inline_into_vec`, by one exact request, for a handle that the caller holds.
  ///
  /// # Safety
  ///
  /// The handle is inline. After a success its elements are the vector's, and the caller forgets it.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[inline(always)]
  unsafe fn copy_into_vec<R: Reason>(&self, alloc: A) -> Result<StdVec<T, A>, (R, A)> {
    let (data, len) = self.copy_out(&alloc);
    if data.is_null() {
      let refusal = match core::alloc::Layout::array::<T>(len) {
        Ok(layout) => Refusal::Memory(layout),
        Err(_) => Refusal::Shape,
      };
      return Err((R::of(refusal), alloc));
    }
    // SAFETY: `copy_out` copied the `len` elements into a buffer from `alloc` with room for exactly
    // them, or into none where they have no bytes. The caller gives up those in the handle.
    Ok(unsafe { StdVec::from_raw_parts_in(data, len, len, alloc) })
  }

  // The start and the length of a copy of an inline window in memory from `alloc`, or null for a
  // refusal. Two words in registers: a vector would be returned in memory.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[inline(never)]
  fn copy_out(&self, alloc: &A) -> (*mut T, usize) {
    let range = self.layout.inline_range();
    let len = range.len();
    if size_of::<T>() == 0 || len == 0 {
      return (ptr::NonNull::dangling().as_ptr(), len);
    }
    let refused = (ptr::null_mut(), len);
    let Ok(layout) = core::alloc::Layout::array::<T>(len) else {
      return refused;
    };
    let Ok(memory) = Memory::allocate(alloc, layout) else {
      return refused;
    };
    let data = memory.into_ptr().as_ptr().cast::<T>();
    // SAFETY: The source is the initialized inline window, which lies in the payload. The fresh
    // memory has room for `len` aligned elements. A one-word payload has at most seven bytes.
    unsafe {
      let elements = self.layout.payload.as_ptr().cast::<T>().add(range.start);
      if S::HANDLE_BYTES == size_of::<usize>() {
        super::copy_tiny(elements.cast(), data.cast(), layout.size());
      } else {
        ptr::copy_nonoverlapping(elements, data, len);
      }
    }
    (data, len)
  }

  /// The vector of an external handle, with its own allocator, or an inline handle's elements in one in
  /// `alloc`.
  ///
  /// The external owner is tested first: a vector's header is the most frequent case.
  ///
  /// # Safety
  ///
  /// The caller must own a live descriptor and may use it again only after an error.
  /// Success transfers ownership and unwinding may already have dropped elements.
  #[cfg(packvec_atomic)]
  #[inline(never)]
  unsafe fn take_backing_vec<R: Reason>(
    this: &mut ManuallyDrop<Self>,
    alloc: A,
  ) -> Result<StdVec<T, A>, (R, A)> {
    if this.layout.uses_external_owner() {
      let owner = this.layout.external_prefix_mut().owner;
      let (data, len) = (this.layout.data(), this.layout.external_len());
      // A vector is returned as it comes. To change the error of a finished result moves the vector.
      let refusal = if owner.addr() & 1 == 0 && !vector::raw(owner) {
        // SAFETY: Even non-raw owners are real vector headers, and the
        // caller suppresses this handle's destructor on success or unwind.
        match unsafe { owner::direct_into_vec(owner, data, len) } {
          Ok(values) => return Ok(values),
          Err(refusal) => refusal,
        }
      } else {
        // SAFETY: The caller suppressed Drop. The callback owns a successful take
        // or unwind, while a failed take leaves the original reference untouched.
        match unsafe { Self::take_external(owner, data, len, |ops| ops.into_vec) } {
          Ok(values) => return Ok(values),
          Err(refusal) => refusal,
        }
      };
      return Err((R::of(refusal), alloc));
    }
    if this.layout.is_inline() {
      // SAFETY: The caller gives the handle up after a success.
      return unsafe { this.copy_into_vec(alloc) };
    }
    // What is left is the static slice of a compact handle.
    Err((R::of(Refusal::ReadOnly), alloc))
  }

  /// Takes a vector. A handle of at least three words keeps its allocation,
  /// including its pointer and capacity, even when the vector is short or
  /// empty. An empty vector without an allocation yields an empty inline
  /// handle. Zero-sized elements use inline storage when their count fits.
  /// On targets with suitable pointer alignment, a two-word handle also
  /// keeps an allocated vector of non-zero-sized elements when the length fits
  /// in 31 bits on 64-bit targets or 15 bits on 32-bit targets. Other smaller
  /// handles copy fitting elements inline.
  ///
  /// The shared constructor requires `Send + Sync` because clones can share
  /// their elements across threads. It is available with `alloc` or `std` on
  /// targets with pointer-width atomics, or with the `extra-platforms` feature.
  ///
  /// The vector's allocator goes into the handle's heap block, and is dropped where there is none.
  /// Where the allocator has no size and no destructor, as the default one, a vector of exact
  /// capacity is kept without a block. **Its first clone, slice or split then allocates one, and
  /// refused memory ends the process there.** [`Self::try_share`] requests it fallibly beforehand.
  /// Leaving at least [`Self::SHARED_HEADER_SPARE`]
  /// elements of spare capacity avoids that, and so does [`Self::copy_from_slice_in`]. With any
  /// other allocator the block is made here, in the spare capacity where it fits.
  ///
  /// # Errors
  ///
  /// Returns the vector as it was in a [`ConversionError`]:
  /// [`Unrepresentable`](crate::ConversionErrorKind::Unrepresentable) if the handle cannot hold it,
  /// and [`AllocError`](crate::ConversionErrorKind::AllocError) if the block is refused.
  #[cfg(packvec_atomic)]
  #[inline]
  pub fn try_from_vec(values: StdVec<T, A>) -> Result<Self, ConversionError<StdVec<T, A>>>
  where
    T: Copy + Send + Sync,
  {
    if Layout::<T, S>::fits_two_word_vec(0) {
      // An unrepresentable non-ZST vector cannot fit inline in two words either.
      return Layout::two_word_vec::<true, A>(values).map(Self::from_layout);
    }
    if Layout::<T, S>::FITS_EXTERNAL {
      if size_of::<T>() != 0 {
        if vector::AVAILABLE && S::HANDLE_BYTES >= 4 * size_of::<usize>() && S::HANDLE_BYTES <= 128
        {
          return Layout::adopt_wide_vec(values).map(Self::from_layout);
        }
        if !vector::keeps_raw::<A>() && values.capacity() == 0 {
          return Ok(Self::blank());
        }
        return Self::adopt_vec::<true>(values).map(Self::from_layout);
      }
      if values.len() > Layout::<T, S>::INLINE_CAPACITY {
        return Self::try_from_shared_vec(values);
      }
    }
    if values.len() > Layout::<T, S>::INLINE_CAPACITY {
      return Err(ConversionError::unrepresentable(values));
    }
    Ok(Self::from_layout(Layout::copy_inline(&values)))
  }

  /// Takes ownership of a boxed slice without copying its elements, including
  /// short slices. An empty slice without an allocation yields an empty handle
  /// that owns nothing and drops its allocator, as [`Self::try_from_shared_vec`]
  /// does. An exclusively owned window can recover the original allocation
  /// through [`Self::try_into_vec`].
  ///
  /// Uses the same sizes, element lengths and target requirements as
  /// [`Self::try_from_shared_vec`].
  ///
  /// # Errors
  ///
  /// Returns the box as it was in a [`ConversionError`], as [`Self::try_from_shared_vec`] does.
  #[cfg(packvec_atomic)]
  pub fn try_from_boxed_slice(values: Box<[T], A>) -> Result<Self, ConversionError<Box<[T], A>>>
  where
    T: Send + Sync,
  {
    if (!Layout::<T, S>::FITS_EXTERNAL && !Layout::<T, S>::fits_two_word_vec(values.len()))
      || values.len() > isize::MAX as usize
    {
      return Err(ConversionError::unrepresentable(values));
    }
    if values.is_empty() {
      return Ok(Self::blank());
    }
    Self::try_from_shared_vec(values.into_vec())
      .map_err(|error| error.map(StdVec::into_boxed_slice))
  }

  /// Spare element capacity beyond `len` with which a `std::vec::Vec<T, A>` passed to
  /// [`Self::try_from_shared_vec`] or [`Self::try_from_vec`] needs no further allocation.
  ///
  /// When `values.capacity() >= values.len() + Self::SHARED_HEADER_SPARE`, adopting `values`
  /// places the shared header inside the vector's existing buffer, so neither the conversion nor
  /// any subsequent [`clone`](Clone::clone), [`slice`](Self::slice),
  /// [`split_off`](Self::split_off), or [`split_to`](Self::split_to) asks the allocator for
  /// memory.
  ///
  /// This value may change in any release and must not be persisted or hardcoded across versions.
  /// It is `0` where a budget takes no vector over (one-word handles) and for zero-sized element
  /// types (whose shared header is allocated separately).
  #[cfg(packvec_atomic)]
  #[cfg_attr(docsrs, doc(cfg(packvec_atomic)))]
  pub const SHARED_HEADER_SPARE: usize = if size_of::<T>() != 0
    && (Layout::<T, S>::FITS_EXTERNAL || (Layout::<T, S>::TWO_WORD_VEC && vector::AVAILABLE))
  {
    vector::header_room::<T, A>()
  } else {
    0
  };

  /// Keeps a vector's allocation in shared storage for any `Send + Sync`
  /// element type, including borrowed and non-`Clone` elements. This keeps
  /// the allocation even if the elements would fit inline. An empty vector
  /// without an allocation (`capacity == 0`) yields an empty handle that owns
  /// nothing and drops its allocator, for every allocator. On eligible targets,
  /// exact-capacity vectors of non-zero-sized elements defer allocating an owner
  /// until first shared or until their hidden ends outgrow the descriptor.
  /// `std::vec::Vec`s with spare capacity store their owner in the aligned tail of the
  /// allocation when it fits, or allocate a separate owner at construction.
  /// Zero-sized vectors keep an owner that records their original pointer and
  /// logical offsets.
  ///
  /// Handles of at least three words accept up to `isize::MAX` elements.
  /// On targets with suitable pointer alignment, two words can hold a vector
  /// of non-zero-sized elements with a length up to 2,147,483,647 on 64-bit
  /// targets or 32,767 on 32-bit targets. The first share or window adjustment
  /// of a two-word exact-capacity vector allocates its owner.
  ///
  /// The vector's allocator goes into the handle's heap block, and is dropped where there is none.
  /// Where the allocator has no size and no destructor, as the default one, a vector of exact
  /// capacity is kept without a block. **Its first clone, slice or split then allocates one, and
  /// refused memory ends the process there.** [`Self::try_share`] requests it fallibly beforehand.
  /// Leaving at least [`Self::SHARED_HEADER_SPARE`]
  /// elements of spare capacity avoids that, and so does [`Self::copy_from_slice_in`]. With any
  /// other allocator the block is made here, in the spare capacity where it fits.
  ///
  /// # Errors
  ///
  /// Returns the vector as it was in a [`ConversionError`]:
  /// [`Unrepresentable`](crate::ConversionErrorKind::Unrepresentable) if the handle cannot hold it,
  /// and [`AllocError`](crate::ConversionErrorKind::AllocError) if the block is refused.
  #[cfg(packvec_atomic)]
  #[inline]
  pub fn try_from_shared_vec(values: StdVec<T, A>) -> Result<Self, ConversionError<StdVec<T, A>>>
  where
    T: Send + Sync,
  {
    const { assert!(align_of::<vector::VecHeader<T, A>>() >= 2) };
    if Layout::<T, S>::fits_two_word_vec(0) {
      return Layout::two_word_vec::<false, A>(values).map(Self::from_layout);
    }
    let len = values.len();
    // A non-ZST std::vec::Vec's allocation already limits its length to isize::MAX.
    if !Layout::<T, S>::FITS_EXTERNAL || (size_of::<T>() == 0 && len > isize::MAX as usize) {
      return Err(ConversionError::unrepresentable(values));
    }
    if size_of::<T>() != 0 && values.capacity() == 0 {
      // There is no memory to keep, so there is no block for the allocator, which is dropped.
      return Ok(Self::blank());
    }
    Self::adopt_vec::<false>(values).map(Self::from_layout)
  }

  #[cfg(packvec_atomic)]
  #[inline(always)]
  fn adopt_vec<const INLINE_EMPTY: bool>(
    values: StdVec<T, A>,
  ) -> Result<Layout<T, S>, ConversionError<StdVec<T, A>>> {
    let (data, len, capacity, alloc) = vector::take_apart(values);
    let owner = if capacity == len && size_of::<T>() != 0 && vector::keeps_raw::<A>() {
      core::mem::forget(alloc);
      if INLINE_EMPTY && len == 0 {
        // An exact, zero-capacity non-ZST std::vec::Vec owns no allocation. Its zero length also
        // initializes the inline cursor to zero at every size. The kind goes with the length into one
        // store: a tag that is written over the finished word splits that, for every other vector too,
        // and the handle is then read by loads that are wider than the pieces.
        return Ok(Layout::external(
          data,
          vector::full_owner(0),
          0,
          NonZeroU8::MIN,
        ));
      }
      vector::full_owner(len)
    } else {
      // SAFETY: These are the parts of the vector, which nothing else holds.
      unsafe { vector::place_header::<T, A, { vector::ANY_LEN }>(data, len, capacity, alloc) }?
    };
    Ok(Layout::external(
      owner::initial_data(data),
      owner,
      len,
      NonZeroU8::new(EXTERNAL).unwrap(),
    ))
  }

  /// Memory from `alloc` for `len` elements and the header of a vector over them, by one request, or
  /// why there is none. A handle of at least three words takes it, by `fill_room`.
  #[cfg(packvec_atomic)]
  pub(crate) fn reserve_room(len: usize, alloc: &A) -> Result<Room<T, A>, Refusal> {
    let base = ptr::NonNull::dangling().as_ptr();
    if size_of::<T>() == 0 {
      // There is no buffer whose spare capacity could hold the header.
      return match vector::reserve_header(base, len, usize::MAX, alloc) {
        Ok(place) => Ok(Room {
          base,
          capacity: usize::MAX,
          place: Some(place),
        }),
        Err(layout) => Err(Refusal::Memory(layout)),
      };
    }
    let capacity = if len == 0 || vector::keeps_raw::<A>() {
      len
    } else {
      len + header_room::<T, A>()
    };
    let mut room = Room {
      base,
      capacity,
      place: None,
    };
    if capacity != 0 {
      let layout = core::alloc::Layout::array::<T>(capacity).map_err(|_| Refusal::Shape)?;
      match Memory::allocate(alloc, layout) {
        Ok(memory) => room.base = memory.into_ptr().as_ptr().cast(),
        Err(_) => return Err(Refusal::Memory(layout)),
      }
    }
    Ok(room)
  }

  /// Moves `len` elements into a room that was reserved for them, and shares it. Nothing is refused
  /// here.
  ///
  /// # Safety
  ///
  /// `reserve_room` made `room` for `len` elements with this `alloc`. The elements at `elements` are
  /// initialized, and the caller gives them up. The budget holds an external descriptor, and `len` is
  /// at most `isize::MAX`.
  #[cfg(packvec_atomic)]
  pub(crate) unsafe fn fill_room(room: Room<T, A>, elements: *const T, len: usize, alloc: A) -> Self
  where
    T: Send + Sync,
  {
    // SAFETY: The caller's. The room is new memory with `capacity` slots from `alloc`, or has none
    // where it has no bytes.
    let values = unsafe {
      ptr::copy_nonoverlapping(elements, room.base, len);
      StdVec::from_raw_parts_in(room.base, len, room.capacity, alloc)
    };
    if let Some(place) = room.place {
      // SAFETY: The block was made for the header of this vector.
      let (base, owner) = unsafe { vector::fill_header(values, place) };
      return owner::external(owner::initial_data(base), owner, len);
    }
    match Self::try_from_shared_vec(values) {
      Ok(vector) => vector,
      Err(error) => {
        drop(error.unfit());
        unreachable!("the room holds the vector and its header")
      }
    }
  }

  #[cfg(packvec_atomic)]
  fn indexed_zst_base(&self) -> Option<owner::ZstBase> {
    if size_of::<T>() == 0 {
      let owner = self.layout.owner();
      // SAFETY: This external descriptor holds a live reference to its backing.
      unsafe { owner::operations::<T, A>(owner) }.zst_base
    } else {
      None
    }
  }

  pub(crate) fn shared_slice(&self) -> &[T] {
    #[cfg(packvec_atomic)]
    if Layout::<T, S>::TWO_WORD_VEC {
      return self.layout.two_word_slice::<A>();
    }
    let data = self.layout.data();
    #[cfg(packvec_atomic)]
    let data = match self.indexed_zst_base() {
      // SAFETY: The callback belongs to this live std::vec::Vec or frozen Window and
      // returns its original aligned ZST pointer, independent of slot offset.
      Some(base) => unsafe { base(self.layout.owner()) },
      None => data,
    };
    // SAFETY: The storage is borrowed for 'static or kept alive by our strong
    // reference. data and len describe a checked window of the original slice,
    // including a non-null, aligned pointer for empty or ZST windows.
    unsafe { slice::from_raw_parts(data.cast(), self.len()) }
  }

  // count has been checked against the remainder of this descriptor's window.
  fn subwindow_data(&self, count: usize) -> *const T {
    let data = self.layout.data();
    #[cfg(packvec_atomic)]
    if self.indexed_zst_base().is_some() {
      // This sum is bounded by the originally accepted length (isize::MAX).
      return ptr::without_provenance(data.addr() + count);
    }
    data.cast::<T>().wrapping_add(count)
  }

  /// # Safety
  ///
  /// The source must be external, `len` its visible length, and `range` an
  /// ordered subrange of `0..len`.
  #[track_caller]
  pub(crate) unsafe fn slice_shared(&self, range: Range<usize>, len: usize) -> Self {
    debug_assert!(!self.layout.is_inline() && len == self.len());
    debug_assert!(range.start <= range.end && range.end <= len);
    #[cfg(packvec_atomic)]
    if Layout::<T, S>::TWO_WORD_VEC {
      return Self::from_layout(self.layout.share_two_word::<A>(range));
    }
    let data = self.subwindow_data(range.start);
    let kind = self.layout.tag;
    #[cfg(packvec_atomic)]
    if (Layout::<T, S>::PACKED_LEN || S::HANDLE_BYTES == 4 * size_of::<usize>())
      && vector::AVAILABLE
      && size_of::<T>() != 0
    {
      // SAFETY: The source is a three- or four-word external descriptor for
      // non-ZSTs, and the range is an ordered subrange of the visible length.
      let (owner, kind) = unsafe { self.retain_window(range.start, len - range.end, len) };
      return Self::from_layout(Layout::external(data, owner, range.end - range.start, kind));
    }
    // SAFETY: The original data word and visible length belong to this source.
    // The checked range gives the number of elements omitted at each end.
    let owner = unsafe {
      self
        .layout
        .retain_owner::<A>(self.layout.data(), len, range.start, len - range.end)
    };
    // A packed tag also carries length bits. In wider handles the tag only
    // distinguishes static and owned storage, which retention preserves.
    let kind = if Layout::<T, S>::PACKED_LEN {
      Layout::<T, S>::external_kind(owner)
    } else {
      kind
    };
    let layout = Layout::external(data, owner, range.end - range.start, kind);
    Self::from_layout(layout)
  }

  /// Retains this window's owner for a subwindow that omits `front` elements
  /// before it and `back` after it, and returns the new handle's owner word
  /// and kind. Nothing here returns a handle, so each caller builds the
  /// handle as words, last.
  ///
  /// # Safety
  ///
  /// The source must be a three- or four-word external descriptor for
  /// non-ZSTs, `len` its visible length, and `front + back <= len`.
  /// `vector::AVAILABLE` must hold: the owner slot's atomic load needs the
  /// alignment it guarantees.
  #[cfg(packvec_atomic)]
  #[inline(always)]
  unsafe fn retain_window(&self, front: usize, back: usize, len: usize) -> (*const (), NonZeroU8) {
    if !self.layout.uses_external_owner() {
      // A short static window has this tag in either descriptor size.
      return (STATIC_OWNER, COMPACT_STATIC);
    }
    let owner = self
      .layout
      .owner_slot()
      .load(core::sync::atomic::Ordering::Acquire);
    if owner.addr() & 0b11 != 0 {
      // SAFETY: The acquire observes this window's raw or tagged owner, and
      // the caller's omissions fit within the visible length.
      let owner = unsafe { self.retain_tagged_owner(owner, front, back, len) };
      let kind = if Layout::<T, S>::PACKED_LEN {
        // A long static window may now be short enough for its own tag.
        Layout::<T, S>::external_kind(owner)
      } else {
        NonZeroU8::new(EXTERNAL).unwrap()
      };
      return (owner, kind);
    }
    // SAFETY: Only an initialized, pinned std::vec::Vec header has both low bits clear.
    unsafe { vector::VecHeader::<T, A>::retain(owner) };
    (owner.cast_const(), NonZeroU8::new(EXTERNAL).unwrap())
  }

  /// Whether split_off builds its external arm as words: four-word handles
  /// of 64-bit targets, for non-ZSTs, with atomics, the one class measured.
  /// Every other class keeps `slice` and `truncate` behind one call.
  #[cfg(packvec_atomic)]
  pub(crate) const WORD_SPLIT: bool = S::HANDLE_BYTES == 4 * size_of::<usize>()
    && size_of::<usize>() == 8
    && vector::AVAILABLE
    && size_of::<T>() != 0;

  /// `slice(at..)` then `truncate(at)` on an external source, with the
  /// suffix built from words before the truncation, so that an unwind out of
  /// it releases the suffix's reference, for split_off's arm that stays in the
  /// public method. The retain comes before the narrowing, as in `slice`
  /// then `truncate`, so a promotion it publishes is seen by the narrowing.
  ///
  /// # Safety
  ///
  /// [`Self::WORD_SPLIT`] must hold, the source must be external, `len` its
  /// visible length, and `0 < at < len`.
  #[cfg(packvec_atomic)]
  #[inline(always)]
  pub(crate) unsafe fn split_off_words(&mut self, at: usize, len: usize) -> Self {
    debug_assert!(Self::WORD_SPLIT && !self.layout.is_inline() && len == self.len());
    debug_assert!(0 < at && at < len);
    let data = self.subwindow_data(at);
    // SAFETY: The caller's, with nothing omitted at the back. WORD_SPLIT
    // makes the source a four-word descriptor whose owner slot is atomic.
    let (owner, kind) = unsafe { self.retain_window(at, 0, len) };
    // The suffix owns its reference from here. Its words wait in a guard, so
    // that an unwind out of the narrowing drops the suffix, as `slice` then
    // `truncate` would, while the handle itself is built only once the
    // narrowing returns: built before the call, it waits in memory, and its
    // last word is then stored in pieces that a whole-word reload cannot
    // forward.
    let suffix = PendingSuffix::<T, S, A> {
      data,
      owner,
      len: len - at,
      kind,
      _budget: core::marker::PhantomData,
    };
    self.truncate_shared(at);
    suffix.into_vector()
  }

  /// Retains a raw or tagged owner for a subwindow and returns the owner word
  /// of the new handle, which the caller builds as words, as it builds every
  /// other arm. A call that returned the handle would put the result in
  /// memory on every path.
  ///
  /// # Safety
  ///
  /// The source must be a three- or four-word external descriptor for non-ZSTs.
  /// Its promotable slot must have yielded `owner` with an acquire load and
  /// at least one of the two low bits set. `len` is the source's visible
  /// length, and the subwindow omits `front` elements before it and `back`
  /// after it.
  #[cfg(packvec_atomic)]
  #[inline(never)]
  unsafe fn retain_tagged_owner(
    &self,
    owner: *const (),
    front: usize,
    back: usize,
    len: usize,
  ) -> *const () {
    // SAFETY: The caller acquired this owner from the source's external
    // descriptor and checked both endpoints. Its elements have nonzero size.
    unsafe {
      self
        .layout
        .retain_loaded_owner::<A>(owner, self.layout.data(), len, front, back)
    }
  }

  #[track_caller]
  pub(crate) fn advance_shared(&mut self, count: usize) {
    let len = self.len();
    assert!(count <= len, "advance past end");
    #[cfg(packvec_atomic)]
    if Layout::<T, S>::TWO_WORD_VEC {
      if count != 0 {
        self.layout.keep_two_word::<A>(count..len);
      }
      return;
    }
    let data = self.subwindow_data(count);
    let owner = self.layout.narrow_owner::<A>(count, 0);
    self.layout.external_prefix_mut().data = data.cast();
    self
      .layout
      .set_external_len(len - count, Layout::<T, S>::external_kind(owner));
  }

  pub(crate) fn truncate_shared(&mut self, len: usize) {
    debug_assert!(len <= self.len());
    #[cfg(packvec_atomic)]
    if Layout::<T, S>::TWO_WORD_VEC {
      self.layout.keep_two_word::<A>(0..len);
      return;
    }
    let owner = self.layout.narrow_owner::<A>(0, self.len() - len);
    self
      .layout
      .set_external_len(len, Layout::<T, S>::external_kind(owner));
  }

  #[cfg(packvec_atomic)]
  #[inline(always)]
  unsafe fn copy_retained_descriptor(&self, owner: *const ()) -> Self {
    // On targets that inline the clone, rebuild a four-word descriptor from
    // its fields as separate words. A sixteen-byte copy of the length and
    // final words would be stored and reloaded as one value on its way to
    // the destination, behind the retain. AArch64 keeps the copy: its clone
    // returns through memory, and the caller reloads each sixteen-byte half
    // as one value.
    if cfg!(not(target_arch = "aarch64")) && S::HANDLE_BYTES == 4 * size_of::<usize>() {
      // SAFETY: The caller retained this external window for the new handle.
      return unsafe { self.rebuild_retained_descriptor(owner) };
    }
    // SAFETY: The caller retained this external window for the new handle.
    unsafe { self.copy_retained_words(owner) }
  }

  /// Builds the retained clone of a four-word descriptor from its fields. The
  /// final word of such a descriptor holds only the tag, so the result has
  /// every word that `copy_retained_words` copies.
  ///
  /// # Safety
  ///
  /// This handle must be external, and `owner` must own its window: the word
  /// in its owner slot, or the header that a promotion published there. The
  /// caller must have retained `owner` once for the returned handle, which
  /// releases it when dropped. A static owner needs no retain.
  #[cfg(packvec_atomic)]
  #[inline(always)]
  unsafe fn rebuild_retained_descriptor(&self, owner: *const ()) -> Self {
    Self::from_layout(Layout::external(
      self.layout.data().cast(),
      owner,
      self.layout.external_len(),
      self.layout.tag,
    ))
  }

  /// Copies an external descriptor word by word, with `owner` in place of its
  /// owner word. That slot is the one word a concurrent promotion can replace,
  /// so the copy never reads it.
  ///
  /// # Safety
  ///
  /// This handle must be external, and `owner` must own its window: the word
  /// in its owner slot, or the header that a promotion published there. The
  /// caller must have retained `owner` once for the returned handle, which
  /// releases it when dropped. A static owner needs no retain.
  #[cfg(packvec_atomic)]
  #[inline(always)]
  unsafe fn copy_retained_words(&self, owner: *const ()) -> Self {
    let word = size_of::<usize>();
    let src = ptr::from_ref(self).cast::<u8>();
    let mut copy = core::mem::MaybeUninit::<Self>::uninit();
    let dst = copy.as_mut_ptr().cast::<u8>();
    // SAFETY: The caller has retained this external window. Its data, length
    // and final word (including the entire cursor and tag) are immutable.
    // The two-word prefix fits every such handle. Only the atomic load reads
    // the potentially promotable owner; its retained result replaces that slot.
    // The middle of a wide external payload may remain uninitialized.
    unsafe {
      ptr::copy_nonoverlapping(src, dst, word);
      dst.add(word).cast::<*const ()>().write_unaligned(owner);
      if Layout::<T, S>::COMPACT_EXTERNAL {
        ptr::copy_nonoverlapping(
          src.add(2 * word),
          dst.add(2 * word),
          size_of::<Self>() - 2 * word,
        );
      } else {
        ptr::copy_nonoverlapping(src.add(2 * word), dst.add(2 * word), word);
        let last = size_of::<Self>() - word;
        ptr::copy_nonoverlapping(src.add(last), dst.add(last), word);
      }
      copy.assume_init()
    }
  }

  #[cfg(packvec_atomic)]
  #[inline(never)]
  unsafe fn clone_tagged_owner(&self, owner: *const ()) -> Self {
    if vector::raw(owner) {
      // SAFETY: The source pins this window and its raw geometry. Promotion
      // returns a reference for the peer, even when another clone wins.
      let slot = self.layout.owner_slot();
      let data = self.layout.data();
      let owner = unsafe {
        if let Some(len) = vector::full_len(owner) {
          vector::publish::<T, A>(slot, owner, vector::Parts::new(data.cast(), len, len))
        } else {
          vector::promote::<T, A>(slot, owner, data, self.layout.external_len())
        }
      };
      return unsafe { self.copy_retained_descriptor(owner) };
    }
    if arc::is_arc(owner) {
      // SAFETY: The enclosing handle keeps the original Arc alive.
      unsafe { arc::retain::<T>(owner, self.layout.data(), self.layout.external_len()) };
    } else if owner != STATIC_OWNER {
      // SAFETY: The caller supplied a tagged pointer and excluded raw geometry.
      unsafe { owner::retain_managed(owner) };
    }
    // SAFETY: These owner slots are immutable. Compact descriptors fit in a
    // few words; wide descriptors only need the prefix, length and final word.
    unsafe {
      if Layout::<T, S>::COMPACT_EXTERNAL {
        ptr::read(self)
      } else {
        self.copy_retained_descriptor(owner)
      }
    }
  }

  // A call boundary keeps the inline payload copy separate from construction
  // of a sparse external descriptor in the caller's return slot on AArch64.
  // The owned arm is a call of its own there, so the plain path is a leaf: it
  // saves no register before its tag test.
  #[cfg_attr(all(target_arch = "aarch64", packvec_atomic), inline(never))]
  pub(crate) fn clone_descriptor(&self) -> Self {
    #[cfg(packvec_atomic)]
    if self.layout.uses_external_owner() {
      // SAFETY: The test above found an external owner reference.
      return unsafe { self.clone_owned() };
    }
    // SAFETY: An immutable inline window admits elements under a Copy proof
    // and never overwrites them. A static window can be duplicated freely,
    // and every managed owner has been retained.
    // Reading Self preserves the window, pointer provenance and uninitialized bytes.
    unsafe { ptr::read(self) }
  }

  /// Clones a handle that holds an external owner reference.
  ///
  /// Out of line on AArch64, so that clone_descriptor's plain path is a leaf
  /// that saves no register before its tag test. Inlined, this arm gave that
  /// path a frame on Linux, for its outline-atomic call, and on Windows, for
  /// the refcount overflow call. macOS's atomics are inline and its plain
  /// path was a leaf either way; the attribute keeps one shape on every
  /// AArch64 target. Inlined everywhere else.
  ///
  /// # Safety
  ///
  /// `self.layout.uses_external_owner()` must hold.
  #[cfg(packvec_atomic)]
  #[cfg_attr(target_arch = "aarch64", inline(never))]
  #[cfg_attr(not(target_arch = "aarch64"), inline(always))]
  unsafe fn clone_owned(&self) -> Self {
    // SAFETY: This restates the caller's obligation. Out of line, the
    // function cannot see the caller's tag test, so without it every owned
    // clone would test the tag again before reaching the owner.
    unsafe { core::hint::assert_unchecked(self.layout.uses_external_owner()) };
    let owner = if vector::AVAILABLE {
      self
        .layout
        .owner_slot()
        .load(core::sync::atomic::Ordering::Acquire)
        .cast_const()
    } else {
      self.layout.owner()
    };
    // SAFETY: The caller found an external owner reference. After excluding
    // tagged owners and raw markers, only actual vector headers remain.
    // Acquire observes any published promotion.
    unsafe {
      if owner.addr() & 1 != 0 || vector::raw(owner) {
        return self.clone_tagged_owner(owner);
      }
      vector::VecHeader::<T, A>::retain(owner);
      self.copy_retained_descriptor(owner)
    }
  }

  #[cfg(packvec_atomic)]
  #[inline(never)]
  pub(crate) fn replace_external_clone(&mut self, source: &Self) {
    let data = source.layout.data();
    let len = source.layout.external_len();
    // SAFETY: Cloning retains the source's complete external window.
    let owner = unsafe { source.layout.retain_owner::<A>(data, len, 0, 0) };
    let previous = if self.layout.uses_external_owner() {
      Some((
        *self.layout.external_prefix_mut(),
        self.layout.external_len(),
      ))
    } else {
      None
    };
    // A bare Layout has no destructor. Install the newly retained window first
    // so even an unwinding destructor leaves a valid destination.
    self.layout = Layout::external(data.cast(), owner, len, NonZeroU8::new(EXTERNAL).unwrap());
    if let Some((prefix, len)) = previous {
      // SAFETY: The exclusive destination transferred its old descriptor here.
      // Inline elements are Copy; all other owners are released exactly once.
      unsafe { owner::release_owner::<T, A>(prefix.owner, prefix.data, len) };
    }
  }

  pub(crate) fn clone_shared(&self) -> Self {
    #[cfg(packvec_atomic)]
    if Layout::<T, S>::TWO_WORD_VEC {
      return Self::from_layout(self.layout.share_two_word::<A>(0..self.len()));
    }
    let data = self.layout.data();
    let len = self.layout.external_len();
    // SAFETY: Cloning retains the source's complete external window.
    let owner = unsafe { self.layout.retain_owner::<A>(data, len, 0, 0) };
    let layout = Layout::external(
      data.cast(),
      owner,
      len,
      Layout::<T, S>::external_kind(owner),
    );
    Self::from_layout(layout)
  }
}

// The plain forms, on the default allocator. Refused memory ends the process, and an error has one
// meaning: the storage is shared or read-only.
impl<T, S: InlineSize> Vec<T, S> {
  /// Takes exclusive access to the current window without copying its elements.
  /// Returns the original handle if another immutable view shares the backing
  /// or the storage was supplied by a static slice, Arc slice or custom owner.
  ///
  /// Thawing an empty inline vector, including one created by [`Self::new`],
  /// gives the mutable handle zero capacity. Growing that handle requires a
  /// budget and feature set that support heap storage. `VecMut::new`
  /// starts with writable inline capacity for positive budgets and `Copy` elements.
  pub fn try_into_mut(self) -> Result<VecMut<T, S>, Self> {
    if self.layout.is_inline() {
      return Ok(self.into_inline_mut(DEFAULT_ALLOC));
    }
    #[cfg(any(feature = "std", feature = "alloc"))]
    {
      self.thaw(Self::unfit)
    }
    #[cfg(not(any(feature = "std", feature = "alloc")))]
    {
      Err(self)
    }
  }

  /// Takes exclusive access to the current window, cloning its elements only
  /// when the backing is read-only or another immutable view shares it.
  #[cfg(any(feature = "std", feature = "alloc"))]
  pub fn into_mut(self) -> VecMut<T, S>
  where
    T: Clone,
  {
    self.into_mut_in(DEFAULT_ALLOC)
  }

  /// Moves the current window into a vector without cloning elements. An
  /// exclusively owned vector reuses its allocation. An inline window, or a
  /// disjoint segment whose allocation is still shared, can require a new vector.
  /// Returns the original handle if its elements cannot be moved.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[inline]
  pub fn try_into_vec(self) -> Result<StdVec<T>, Self> {
    self.take_vec(DEFAULT_ALLOC, |vector, (), _| vector)
  }

  /// Moves the current elements into a vector, cloning the visible window
  /// only if it cannot be moved out of its backing storage.
  #[cfg(any(feature = "std", feature = "alloc"))]
  pub fn into_vec(self) -> StdVec<T>
  where
    T: Clone,
  {
    self.into_vec_in(DEFAULT_ALLOC)
  }

  pub(crate) const fn fits_static(len: usize) -> bool {
    Layout::<T, S>::FITS_EXTERNAL && len <= isize::MAX as usize
  }

  /// Borrows a static slice without copying, including when its elements would
  /// fit inline. Returns `None` if the handle is smaller than three machine
  /// words or the slice has more than `isize::MAX` elements.
  ///
  /// This constructor works with just `core`. The elements can be shared
  /// across threads and need only implement `Sync`.
  ///
  /// Because `try_from_static` is `const`, constants for budgets other than
  /// [`DefaultSize`](crate::DefaultSize) (such as [`typenum::U0`]) can be
  /// unwrapped in a `const` item:
  ///
  /// ```
  /// use packvec::BytesN;
  ///
  /// const HELLO: BytesN<0> =
  ///   BytesN::<0>::try_from_static(b"hello").expect("U0 fits static storage");
  /// assert_eq!(HELLO.as_slice(), b"hello");
  /// ```
  ///
  /// ```compile_fail
  /// use core::cell::Cell;
  /// use packvec::Vec;
  ///
  /// fn handle(cells: &'static [Cell<u8>]) -> Vec<Cell<u8>> {
  ///     Vec::from_static(cells)
  /// }
  /// ```
  pub const fn try_from_static(values: &'static [T]) -> Option<Self>
  where
    T: Sync,
  {
    match Layout::try_static(values.as_ptr(), values.len()) {
      Some(layout) => Some(Self::from_layout(layout)),
      None => None,
    }
  }
}

// A copy of a shared window in a given allocator.
#[cfg(any(feature = "std", feature = "alloc"))]
fn clone_in<T: Clone, A: Allocator>(values: &[T], alloc: A) -> StdVec<T, A> {
  let mut copy = StdVec::with_capacity_in(values.len(), alloc);
  copy.extend_from_slice(values);
  copy
}

// The class that the moves into the default budget write: four words, with the length in a word
// of its own and the tag alone in the last word, on both target widths.
const _: () = {
  assert!(<crate::DefaultSize as InlineSize>::HANDLE_BYTES == 4 * size_of::<usize>());
  assert!(Layout::<u8, crate::DefaultSize>::COMPACT_EXTERNAL);
  assert!(!Layout::<u8, crate::DefaultSize>::PACKED_LEN);
};

impl<T, S: InlineSize, A: Allocator> Vec<T, S, A> {
  /// This handle under its plain name, when its allocator is the default one.
  ///
  /// With the one of `VecMut` this alone asks which allocator `A` is. A block goes to a handle of the
  /// default allocator only through what comes out here.
  #[inline(always)]
  pub(crate) fn as_default_alloc(&mut self) -> Option<&mut Vec<T, S>> {
    if !super::is_default::<A>() {
      return None;
    }
    // SAFETY: `A` is the default allocator, so this is a cast of a type to itself.
    Some(unsafe { &mut *ptr::from_mut(self).cast::<Vec<T, S>>() })
  }
}

impl<S: InlineSize, A: Allocator> Vec<u8, S, A> {
  /// Returns the borrowed `'static` slice when this handle was built from static storage.
  pub(crate) fn as_static_slice(&self) -> Option<&'static [u8]> {
    if self.layout.is_inline() {
      return None;
    }
    #[cfg(packvec_atomic)]
    if Layout::<u8, S>::TWO_WORD_VEC {
      return None;
    }
    if !ptr::eq(self.layout.owner(), STATIC_OWNER) {
      return None;
    }
    let len = self.layout.external_len();
    if len == 0 {
      return Some(&[]);
    }
    // SAFETY: `STATIC_OWNER` is installed only by `try_static` from a `'static` `[u8]` slice,
    // whose narrowed view (`data`, `len`) remains valid and immutable for `'static`.
    Some(unsafe { slice::from_raw_parts(self.layout.data().cast::<u8>(), len) })
  }

  /// The `bytes::Bytes` that this handle's owner stores, and this handle's window as a range of
  /// it, when `try_from_bytes_owner` made the owner, and `None` for every other storage. A
  /// conversion into `bytes` returns `stored.slice(range)`, a handle on the original buffer, so
  /// that a value crossing back and forth between the two crates nests no owner.
  #[cfg(any(feature = "bytes", feature = "async-graphql"))]
  pub(crate) fn foreign_bytes(&self) -> Option<(&::bytes::Bytes, Range<usize>)> {
    if self.layout.is_inline() {
      return None;
    }
    #[cfg(packvec_atomic)]
    {
      // A two-word handle holds a vector alone, and a compact static descriptor no owner.
      if Layout::<u8, S>::TWO_WORD_VEC || !self.layout.uses_external_owner() {
        return None;
      }
      // SAFETY: This handle's external descriptor holds its owner, as `owner()` reads it, until
      // the handle is dropped, which the borrow of `self` rules out for the result's lifetime.
      let stored = unsafe { owner::foreign_bytes::<A>(self.layout.owner()) }?;
      // The window lies within the slice that `try_from_bytes_owner` projected from `stored`,
      // which no move or clone of `stored` changes. A range that did not would make `slice`
      // panic, never read out of bounds.
      let start = self.layout.data().addr() - stored.as_ptr().addr();
      Some((stored, start..start + self.layout.external_len()))
    }
    #[cfg(not(packvec_atomic))]
    None
  }

  /// This handle's window as a default-budget handle on the same storage, which takes over this
  /// handle's reference to its owner, or this handle back when the window is inline.
  ///
  /// It belongs to `Vec`, never to `Layout`: a `LocalVec` writes the same descriptor with an owner
  /// vocabulary of its own, whose direct owner word 1 would read here as the static owner.
  pub(crate) fn try_into_default(self) -> Result<crate::Bytes<A>, Self> {
    if self.layout.is_inline() {
      return Err(self);
    }
    // The handle's reference moves into the new handle, so this one is never dropped.
    let mut this = ManuallyDrop::new(self);
    #[cfg(packvec_atomic)]
    if Layout::<u8, S>::TWO_WORD_VEC {
      // SAFETY: The tag selects a two-word vector descriptor, which `this` gives up: it is never
      // dropped or used again.
      let (data, owner, len) = unsafe { this.layout.take_two_word_parts::<A>() };
      return Ok(crate::Bytes::from_layout(Layout::external(
        data,
        owner,
        len,
        NonZeroU8::new(EXTERNAL).unwrap(),
      )));
    }
    // An owner word means the same at every budget: its retains, releases and takes read only the
    // owner, data and length words (`release_owner`). This budget's own decoders read the three,
    // and the default budget encodes them, with the kind its own constructors give the owner. The
    // handle is owned here, so no promotion can reach its owner slot.
    let prefix = *this.layout.external_prefix_mut();
    let len = this.layout.external_len();
    debug_assert!(len <= isize::MAX as usize);
    let kind = Layout::<u8, crate::DefaultSize>::external_kind(prefix.owner);
    Ok(crate::Bytes::from_layout(Layout::external(
      prefix.data.cast(),
      prefix.owner,
      len,
      kind,
    )))
  }
}

// The moves of storage between budgets, on the default allocator.
impl<S: InlineSize> Vec<u8, S> {
  /// The first `at` bytes as a default-budget handle on this handle's static or heap storage, or
  /// `None`, with nothing changed, when the window is inline. This budget's own `split_to` splits
  /// the window, so the frame retains the owner, or promotes a raw vector, as this budget's clone
  /// does, and then moves into the default budget with that reference.
  ///
  /// # Panics
  ///
  /// Panics if `at` exceeds the length, as `split_to` does.
  #[track_caller]
  pub(crate) fn split_to_default(&mut self, at: usize) -> Option<crate::Bytes> {
    if self.layout.is_inline() {
      return None;
    }
    // `split_to` returns the whole handle when `at` is the length, a new empty handle when `at`
    // is zero, and otherwise a range of this window, which is external as the window is. Only the
    // new empty handle comes back inline.
    Some(match self.split_to(at).try_into_default() {
      Ok(frame) => frame,
      Err(empty) => {
        assert!(
          empty.is_empty(),
          "a split of an external window is external"
        );
        crate::Bytes::new()
      }
    })
  }

  /// The whole window as a default-budget buffer on the same storage, thawed as this budget's own
  /// `try_into_mut` thaws it, or `None`, with nothing changed, where the window is inline or not
  /// this handle's alone.
  #[cfg(packvec_atomic)]
  pub(crate) fn take_mut_default(&mut self) -> Option<crate::BytesMut> {
    if self.layout.is_inline() {
      return None;
    }
    // Every external window thaws into a heap window, which the default budget holds.
    match core::mem::take(self).thaw(Self::unfit) {
      Ok(frame) => Some(frame),
      Err(shared) => {
        *self = shared;
        None
      }
    }
  }
}

#[cfg(packvec_atomic)]
impl<T, S: InlineSize, A: Allocator> Drop for Vec<T, S, A> {
  #[inline(always)]
  fn drop(&mut self) {
    if self.layout.is_two_word_vec() {
      // SAFETY: Dropping this descriptor transfers its sole reference.
      unsafe { self.layout.drop_two_word::<A>() };
      return;
    }
    if self.layout.uses_external_owner() {
      let prefix = *self.layout.external_prefix_mut();
      let len = self.layout.external_len();
      // SAFETY: This handle transfers the external owner reference and the
      // window it describes. No concurrent promotion can access this slot.
      unsafe { owner::release_owner::<T, A>(prefix.owner, prefix.data, len) };
    }
  }
}

/// A handle crosses threads only when its allocator is both `Send` and `Sync`: any clone can lend the
/// allocator, and the last one drops it. Only the twin compiles.
///
/// ```
/// fn is_send<T: Send>() {}
/// is_send::<packvec::Bytes<&'static Arena>>();
///
/// struct Arena(core::marker::PhantomData<u8>);
/// // SAFETY: It makes no block.
/// unsafe impl core::alloc::Allocator for Arena {
///   fn allocate(
///     &self,
///     _: core::alloc::Layout,
///   ) -> Result<core::ptr::NonNull<[u8]>, core::alloc::AllocError> {
///     Err(core::alloc::AllocError)
///   }
///   unsafe fn deallocate(&self, _: core::ptr::NonNull<u8>, _: core::alloc::Layout) {}
/// }
/// ```
///
/// ```compile_fail,E0277
/// fn is_send<T: Send>() {}
/// is_send::<packvec::Bytes<&'static Arena>>();
///
/// struct Arena(core::marker::PhantomData<core::cell::Cell<u8>>);
/// // SAFETY: It makes no block.
/// unsafe impl core::alloc::Allocator for Arena {
///   fn allocate(
///     &self,
///     _: core::alloc::Layout,
///   ) -> Result<core::ptr::NonNull<[u8]>, core::alloc::AllocError> {
///     Err(core::alloc::AllocError)
///   }
///   unsafe fn deallocate(&self, _: core::ptr::NonNull<u8>, _: core::alloc::Layout) {}
/// }
/// ```
#[cfg(doctest)]
mod must_not_compile {}

#[cfg(all(test, packvec_atomic))]
mod tests;

// The words of split_off_words' suffix while the source narrows. The suffix
// owns the reference retain_window took, so an unwind out of the narrowing
// drops it as the Vec would; the normal path builds the Vec instead.
#[cfg(packvec_atomic)]
struct PendingSuffix<T, S: InlineSize, A: Allocator> {
  data: *const T,
  owner: *const (),
  len: usize,
  kind: NonZeroU8,
  _budget: core::marker::PhantomData<(S, A)>,
}

#[cfg(packvec_atomic)]
impl<T, S: InlineSize, A: Allocator> PendingSuffix<T, S, A> {
  // Builds the suffix on the normal path, without running the guard.
  #[inline(always)]
  fn into_vector(self) -> Vec<T, S, A> {
    let this = ManuallyDrop::new(self);
    Vec::from_layout(Layout::external(this.data, this.owner, this.len, this.kind))
  }
}

#[cfg(packvec_atomic)]
impl<T, S: InlineSize, A: Allocator> Drop for PendingSuffix<T, S, A> {
  // Reached only by an unwind out of the narrowing: building the suffix and
  // dropping it releases its reference, as dropping the Vec does.
  fn drop(&mut self) {
    drop(Vec::<T, S, A>::from_layout(Layout::external(
      self.data, self.owner, self.len, self.kind,
    )));
  }
}
