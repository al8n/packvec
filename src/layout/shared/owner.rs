use super::vector::{self, VecHeader};
use super::{EXTERNAL, Layout, STATIC_OWNER, arc};
use crate::{
  InlineSize, Vec,
  block::{self, AtomicUsize},
  error::{ConversionError, Refusal},
  layout::{
    DEFAULT_ALLOC, DefaultAlloc,
    mutable::{OwnedWindow, Thaw, Window},
  },
};
use core::{
  alloc::{Allocator, Layout as AllocLayout},
  mem::ManuallyDrop,
  num::NonZeroU8,
  ops::Range,
  ptr::NonNull,
};
use std::vec::Vec as StdVec;

// Each callback receives exactly the tagged or untagged strong reference used to
// select this table. A take callback consumes the reference on success or panic.
// On failure it leaves that same strong reference in the caller's ownership.
// The window pointer retains its provenance but carries no input type: the
// stored table must be covariant in T, just like the Vec exposing its window.
//
// A failure says whether the storage is shared or read-only, or which memory was refused.
pub(super) type Take<R> = unsafe fn(*const (), *const (), usize) -> Result<R, Refusal>;
pub(super) type ZstBase = unsafe fn(*const ()) -> *const ();

// The operations of an owner, for the element and the allocator that it was made with. Both stay
// covariant, as in the handle: an entry returns them and takes neither, so that a handle whose
// lifetimes were shortened still runs the right one.
pub(super) struct StorageVtable<T, A: Allocator = DefaultAlloc> {
  pub(super) into_vec: Take<StdVec<T, A>>,
  pub(super) into_mut: Take<Thaw<T, A>>,
  pub(super) is_unique: unsafe fn(*const ()) -> bool,
  pub(super) drop: unsafe fn(*const ()),
  // A recoverable ZST window stores a logical slot offset in the data word.
  // This callback supplies its real, aligned data pointer for a public borrow.
  pub(super) zst_base: Option<ZstBase>,
  // The kind of foreign handle a managed owner stores, which a conversion back
  // to that handle's crate takes out instead of wrapping again. One table sets
  // it, `BYTES_OPS`, and `foreign_bytes` trusts
  // that alone: a data field, because two uses of one constant need not share
  // an address, so comparing table addresses would prove nothing.
  #[cfg(any(feature = "bytes", feature = "async-graphql"))]
  foreign: Option<ForeignOwner>,
}

// The foreign handles a managed owner can be marked as holding.
#[cfg(any(feature = "bytes", feature = "async-graphql"))]
#[derive(Clone, Copy, PartialEq, Eq)]
enum ForeignOwner {
  // A `bytes::Bytes`, stored in the block that `foreign_bytes` spells out.
  BytesBytes,
}

impl<T, A: Allocator> StorageVtable<T, A> {
  const STATIC: Self = Self {
    into_vec: |_, _, _| Err(Refusal::Shape),
    into_mut: |_, _, _| Err(Refusal::Shape),
    is_unique: |_| false,
    drop: |_| {},
    zst_base: None,
    #[cfg(any(feature = "bytes", feature = "async-graphql"))]
    foreign: None,
  };

  const VECTOR: Self = Self {
    into_vec: vector_into_vec,
    into_mut: vector_into_mut,
    is_unique: |owner| {
      // SAFETY: A direct vector supplies a strong reference to its header.
      vector::raw(owner) || unsafe { VecHeader::<T, A>::strong_count(owner) == 1 }
    },
    drop: VecHeader::<T, A>::release,
    zst_base: Some(|owner| {
      // SAFETY: ZST vectors always use a live direct vector header.
      unsafe { (*owner.cast::<VecHeader<T, A>>()).base.cast() }
    }),
    #[cfg(any(feature = "bytes", feature = "async-graphql"))]
    foreign: None,
  };
}

// Shared std::vec::Vec owners keep their direct VecHeader<T> pointer. Any other owner lies in a block
// that starts with a pointer to its typed operations, and its word is that block's address plus one.
// Keeping the table in constant storage lets scoped T (such as &'a str) use it too.
// Tagging the address by adding one leaves a low 001 on every target,
// distinct from inline Arc geometry (101), raw vectors and actual headers.
type Owner<T, A, O> = block::Managed<StorageVtable<T, A>, AtomicUsize, A, O>;

// A frozen buffer. The allocator in the block made the block, and is the one beside the window.
type Frozen<T, A> = Owner<T, A, Window<T, A>>;

const _: () = assert!(size_of::<Frozen<u8, DefaultAlloc>>() == 8 * size_of::<usize>());

impl<T, A: Allocator, O> Owner<T, A, O> {
  const OPAQUE_OPS: *const StorageVtable<T, A> = &StorageVtable {
    drop: |owner| {
      // SAFETY: This table belongs to a tagged block of this type, and the caller transfers one
      // reference to it.
      unsafe { Self::release(untag(owner)) }
    },
    ..StorageVtable::<T, A>::STATIC
  };
}

impl<T, A: Allocator> Frozen<T, A> {
  const WINDOW_OPS: *const StorageVtable<T, A> = &StorageVtable {
    into_vec: window_into_vec,
    into_mut: window_into_mut,
    is_unique: |owner| {
      // SAFETY: This table belongs only to a tagged frozen buffer, to which the caller has a
      // reference.
      unsafe { Self::is_unique(untag(owner)) }
    },
    drop: release_window::<T, A>,
    zst_base: Some(|owner| {
      // SAFETY: As above.
      unsafe { Self::value(untag(owner)) }
        .as_slice()
        .as_ptr()
        .cast()
    }),
    #[cfg(any(feature = "bytes", feature = "async-graphql"))]
    foreign: None,
  };
}

// The only table whose `foreign` is set. It behaves as `OPAQUE_OPS` does for this owner type.
// `Vec::try_from_bytes_owner` is the one place that stores it, in a block of the type that
// `foreign_bytes` casts to.
#[cfg(any(feature = "bytes", feature = "async-graphql"))]
const BYTES_OPS: *const StorageVtable<u8, DefaultAlloc> = &StorageVtable {
  drop: |owner| {
    // SAFETY: This table belongs to a tagged block of this type, and the caller transfers one
    // reference to it.
    unsafe { Owner::<u8, DefaultAlloc, ::bytes::Bytes>::release(untag(owner)) }
  },
  foreign: Some(ForeignOwner::BytesBytes),
  ..StorageVtable::<u8, DefaultAlloc>::STATIC
};

/// Keeps `value` in a block behind a read-only table, and returns the owner word. Refused memory ends
/// the process.
pub(super) fn manage_read_only<T, A: Allocator, O>(value: O, alloc: A) -> *const () {
  match Owner::<T, A, O>::new(Owner::<T, A, O>::OPAQUE_OPS, value, alloc) {
    Ok(block) => tag(block),
    Err(error) => {
      drop(error.unfit());
      unreachable!("an owner's block is refused for memory alone")
    }
  }
}

// A block's alignment leaves three low bits for the tag.
fn tag<B>(block: NonNull<B>) -> *const () {
  block.as_ptr().cast_const().wrapping_byte_add(1).cast()
}

// SAFETY: `owner` is a tagged owner word.
unsafe fn untag<B>(owner: *const ()) -> NonNull<B> {
  // SAFETY: The caller's: one byte past a block's address, which is not null.
  unsafe { NonNull::new_unchecked(owner.wrapping_byte_sub(1).cast_mut().cast()) }
}

// The caller borrows a live external descriptor for T. Its table is in
// constant storage, while the tagged owner's header lives as long as the handle.
pub(super) unsafe fn operations<'a, T, A: Allocator>(owner: *const ()) -> &'a StorageVtable<T, A> {
  if owner.addr() & 1 == 0 || vector::raw(owner) {
    &StorageVtable::<T, A>::VECTOR
  } else if owner == STATIC_OWNER || arc::is_arc(owner) {
    // Both backings are read-only. Arc clones and releases take their
    // geometry from the handle in the retain and release paths below.
    &StorageVtable::<T, A>::STATIC
  } else {
    // SAFETY: This tagged pointer identifies a managed allocation.
    unsafe { managed_operations(owner) }
  }
}

/// The table of a managed owner.
///
/// # Safety
///
/// `owner` is the word of a live managed owner over `T` and `A`: no geometry marker, and neither the
/// static word nor a vector header.
pub(super) unsafe fn managed_operations<'a, T, A: Allocator>(
  owner: *const (),
) -> &'a StorageVtable<T, A> {
  // SAFETY: The caller's. The table's address is the block's first field.
  unsafe { &**untag::<*const StorageVtable<T, A>>(owner).as_ptr() }
}

/// The allocator in the block of a managed owner.
///
/// # Safety
///
/// As for `managed_operations`, and a reference to the owner outlives `'a`.
pub(super) unsafe fn managed_allocator<'a, T, A: Allocator>(owner: *const ()) -> &'a A {
  // SAFETY: The caller's. The field has one place for every owner.
  unsafe { Owner::<T, A, ()>::allocator(untag(owner)) }
}

/// Adds a reference to a managed owner.
///
/// # Safety
///
/// `owner` is the word of a live managed owner, to which the caller has a reference.
pub(super) unsafe fn retain_managed(owner: *const ()) {
  // SAFETY: The caller's. Every managed owner here is counted by an `AtomicUsize`.
  unsafe { block::retain_managed::<AtomicUsize>(owner.wrapping_byte_sub(1)) };
}

/// The `bytes::Bytes` that `owner` stores, where its table is
/// `BYTES_OPS`, and `None` for every other owner.
///
/// # Safety
///
/// `owner` must be the owner word of a live external descriptor of `u8`, read
/// as `operations` requires, and that descriptor's reference to it must
/// outlive `'a`.
#[cfg(any(feature = "bytes", feature = "async-graphql"))]
pub(super) unsafe fn foreign_bytes<'a>(owner: *const ()) -> Option<&'a ::bytes::Bytes> {
  // SAFETY: The caller's: a live external descriptor of `u8`. `operations`
  // gives a vector or static owner a table in constant storage, whose marker
  // is `None`, and reads a managed owner's table from its first field.
  let ops = unsafe { operations::<u8, DefaultAlloc>(owner) };
  if ops.foreign != Some(ForeignOwner::BytesBytes) {
    return None;
  }
  // SAFETY: `operations` returns a constant table, whose marker is `None`, for
  // every owner but a managed one, and for a managed one the table in the
  // `ops` field of its block. `BytesBytes` is set by one table alone,
  // `BYTES_OPS`, and the one place that stores it is
  // `Vec::try_from_bytes_owner`, in a block of exactly the type below, whose
  // tagged pointer becomes the owner; no `ops` field changes after that. So
  // this owner is such a block, and untagging gives its pointer, with the
  // provenance `tag` kept. The caller's descriptor holds a strong reference
  // until after `'a`, so the value is not dropped before then.
  // Nothing takes `&mut` to the value before its drop, and `bytes::Bytes` is
  // `Sync`, so this shared borrow may overlap another handle's on another
  // thread. A clone through it may publish `bytes`' shared form in the value's
  // own atomic word, which a shared borrow allows; the bytes stay where the
  // projection found them.
  Some(unsafe {
    block::Managed::<
      StorageVtable<u8, DefaultAlloc>,
      AtomicUsize,
      DefaultAlloc,
      ::bytes::Bytes,
    >::value(untag(owner))
  })
}

// The caller has excluded raw markers. Retain a direct std::vec::Vec reference without
// a dynamic call. Static references need no retain. Other owners use their table.
#[inline]
pub(super) unsafe fn retain_direct<T, A: Allocator>(owner: *const ()) -> bool {
  if owner.addr() & 1 != 0 {
    return owner == STATIC_OWNER;
  }
  // SAFETY: The caller holds a live external descriptor. Its untagged owner
  // points to a vector header. Raw descriptors are promoted before retain.
  unsafe { VecHeader::<T, A>::retain(owner) };
  true
}

// Passing only the ownership and window fields keeps destruction independent
// of the inline budget and lets consuming callers move their std::vec::Vec directly.
#[inline(never)]
pub(super) unsafe fn release_owner<T, A: Allocator>(owner: *const (), data: *const (), len: usize) {
  if vector::raw(owner) {
    // SAFETY: The consuming descriptor transfers its unpromoted allocation.
    unsafe { drop(VecHeader::<T, A>::take_raw(owner, data, len)) };
    return;
  }
  if owner.addr() & 1 == 0 {
    // SAFETY: The untagged owner transfers a direct vector reference.
    unsafe { (StorageVtable::<T, A>::VECTOR.drop)(owner) };
  } else if arc::is_arc(owner) {
    // SAFETY: The caller transfers the reference held by this exact window.
    unsafe { arc::release::<T>(owner, data, len) };
  } else if owner != STATIC_OWNER {
    // SAFETY: The tagged managed owner transfers a reference to its own table.
    unsafe { (managed_operations::<T, A>(owner).drop)(owner) };
  }
}

pub(super) fn initial_data<T>(data: *const T) -> *const T {
  if size_of::<T>() == 0 {
    core::ptr::null()
  } else {
    data
  }
}

fn active_range<T>(original: &[T], data: *const T, len: usize) -> Range<usize> {
  // A ZST descriptor for these two recoverable backings stores an element
  // index relative to the original window. It is never used as a reference.
  let start = if size_of::<T>() == 0 {
    data.addr()
  } else {
    (data.addr() - original.as_ptr().addr()) / size_of::<T>()
  };
  debug_assert!(start <= original.len() && len <= original.len() - start);
  start..start + len
}

unsafe fn vector_into_vec<T, A: Allocator>(
  owner: *const (),
  data: *const (),
  len: usize,
) -> Result<StdVec<T, A>, Refusal> {
  // SAFETY: This callback consumes the source's raw vector or its strong reference.
  let original = unsafe { take_vector(owner, data, len) }.ok_or(Refusal::Shape)?;
  Ok(visible_vec(original, data, len))
}

#[inline]
pub(super) unsafe fn direct_into_vec<T, A: Allocator>(
  owner: *const (),
  data: *const (),
  len: usize,
) -> Result<StdVec<T, A>, Refusal> {
  // SAFETY: The caller transfers a strong reference to a real VecHeader<T, A>.
  let original = unsafe { VecHeader::<T, A>::try_take(owner) }.ok_or(Refusal::Shape)?;
  Ok(visible_vec(original, data, len))
}

fn visible_vec<T, A: Allocator>(
  mut original: StdVec<T, A>,
  data: *const (),
  len: usize,
) -> StdVec<T, A> {
  // A window is contained in the original initialized interval. Equal lengths
  // therefore exclude hidden elements at either end, including for ZSTs.
  if original.len() != len {
    let range = active_range(&original, data.cast::<T>(), len);
    original.truncate(range.end);
    drop(original.drain(..range.start));
  }
  original
}

unsafe fn take_vector<T, A: Allocator>(
  owner: *const (),
  data: *const (),
  len: usize,
) -> Option<StdVec<T, A>> {
  if vector::raw(owner) {
    // SAFETY: A consuming take transfers the raw descriptor's original vector.
    Some(unsafe { VecHeader::<T, A>::take_raw(owner, data, len) })
  } else {
    // SAFETY: A direct descriptor transfers its strong reference, or restores
    // it when other immutable views still exist.
    unsafe { VecHeader::<T, A>::try_take(owner) }
  }
}

// The buffer's block is reserved while the vector is still where it was, through a borrow of the
// allocator that owns it, so that a refusal changes nothing. After that nothing fails: the vector
// and its allocator come out, and the caller narrows the buffer once it is whole.
unsafe fn vector_into_mut<T, A: Allocator>(
  owner: *const (),
  data: *const (),
  len: usize,
) -> Result<Thaw<T, A>, Refusal> {
  let raw = vector::raw(owner);
  // SAFETY: The caller transfers a live raw descriptor, or a reference to a header. With a count of
  // 1 that reference is the only one, and a handle that is being consumed cannot be cloned.
  if !raw && unsafe { VecHeader::<T, A>::strong_count(owner) } != 1 {
    return Err(Refusal::Shape);
  }
  let alloc = if raw {
    vector::unit_ref::<A>()
  } else {
    // SAFETY: As above. The header lives until `finish`, after the last use of this borrow.
    unsafe { VecHeader::<T, A>::allocator(owner) }
  };
  let memory = OwnedWindow::<T, A>::reserve(alloc).map_err(Refusal::Memory)?;
  // SAFETY: The caller gives the descriptor up on success, and it is the only owner.
  let original = unsafe {
    if raw {
      VecHeader::<T, A>::take_raw(owner, data, len)
    } else {
      VecHeader::<T, A>::finish(owner)
    }
  };
  let range = active_range(&original, data.cast::<T>(), len);
  Ok(Thaw {
    memory,
    window: OwnedWindow::from_vec(original),
    range,
  })
}

// The thaw of a frozen buffer. As for a vector, the block is reserved through the allocator that is
// still in the frozen one, and after that nothing fails.
unsafe fn window_into_mut<T, A: Allocator>(
  owner: *const (),
  data: *const (),
  len: usize,
) -> Result<Thaw<T, A>, Refusal> {
  // SAFETY: The window table receives a reference to a tagged frozen buffer. If it is the only one
  // the caller owns the block: a handle that is being consumed cannot be cloned.
  unsafe {
    let block = untag(owner);
    if !Frozen::<T, A>::is_unique(block) {
      return Err(Refusal::Shape);
    }
    let range = active_range(Frozen::value(block).as_slice(), data.cast::<T>(), len);
    let memory = OwnedWindow::<T, A>::reserve(Frozen::allocator(block)).map_err(Refusal::Memory)?;
    let (window, alloc) = Frozen::take(block);
    Ok(Thaw {
      memory,
      window: OwnedWindow::from_parts(window, alloc),
      range,
    })
  }
}

// As above. While a mutable sibling lives, the elements need a buffer of their own, which is reserved
// before the frozen block is given up.
unsafe fn window_into_vec<T, A: Allocator>(
  owner: *const (),
  data: *const (),
  len: usize,
) -> Result<StdVec<T, A>, Refusal> {
  // SAFETY: As above. The buffer comes from the allocator that is beside the window all along.
  unsafe {
    let block = untag(owner);
    if !Frozen::<T, A>::is_unique(block) {
      return Err(Refusal::Shape);
    }
    let window = Frozen::value(block);
    let range = active_range(window.as_slice(), data.cast::<T>(), len);
    let spare = window.spare(len, Frozen::allocator(block))?;
    let (window, alloc) = Frozen::take(block);
    Ok(OwnedWindow::from_parts(window, alloc).into_vec_of(range, spare))
  }
}

// The last reference frees the block first. The window and its allocator are whole outside of it, and
// give the elements and the buffer up, also when a destructor unwinds.
unsafe fn release_window<T, A: Allocator>(owner: *const ()) {
  // SAFETY: The window table receives a reference to a tagged frozen buffer, and the caller transfers
  // it. After the last one nothing else uses the block.
  unsafe {
    let block = untag(owner);
    if Frozen::<T, A>::decrement(block) {
      let (window, alloc) = Frozen::take(block);
      drop(OwnedWindow::from_parts(window, alloc));
    }
  }
}

/// An owner in its block, whose one reference this holds: dropping it drops the owner. So a panic
/// while the owner shows its elements leaks nothing.
struct Kept<T, A: Allocator, O>(NonNull<Owner<T, A, O>>);

impl<T, A: Allocator, O> Kept<T, A, O> {
  /// `ops` must be a table for exactly this kind of block. A refusal gives the owner back.
  #[inline]
  fn new(ops: *const StorageVtable<T, A>, owner: O, alloc: A) -> Result<Self, ConversionError<O>> {
    Owner::new(ops, owner, alloc).map(Self)
  }

  /// The owner, at its final address.
  #[inline]
  fn owner(&self) -> &O {
    // SAFETY: This has a reference to the block.
    unsafe { Owner::value(self.0) }
  }

  /// The owner, out of its block, which is freed. The allocator is dropped.
  fn into_owner(self) -> O {
    let this = ManuallyDrop::new(self);
    // SAFETY: The one reference was this one, which is not used again.
    let (owner, _) = unsafe { Owner::take(this.0) };
    owner
  }

  /// A handle over the `len` elements at `data`, which has the reference from here on, or the owner
  /// back where the budget holds no external descriptor or the length is above `isize::MAX`.
  ///
  /// # Safety
  ///
  /// The owner showed these elements, and they stay valid and unchanged until its destructor.
  #[inline]
  unsafe fn into_handle<S: InlineSize>(
    self,
    data: *const T,
    len: usize,
  ) -> Result<Vec<T, S, A>, O> {
    match Layout::try_external(data, tag(self.0), len) {
      Some(layout) => {
        core::mem::forget(self);
        Ok(Vec::from_layout(layout))
      }
      None => Err(self.into_owner()),
    }
  }
}

impl<T, A: Allocator, O> Drop for Kept<T, A, O> {
  fn drop(&mut self) {
    // SAFETY: This gives up the reference that it has.
    unsafe { Owner::release(self.0) };
  }
}

// A handle that takes a reference to `owner`. The caller has checked the budget and the length.
pub(super) fn external<T, S: InlineSize, A: Allocator>(
  data: *const T,
  owner: *const (),
  len: usize,
) -> Vec<T, S, A> {
  Vec::from_layout(Layout::external(
    data,
    owner,
    len,
    NonZeroU8::new(EXTERNAL).unwrap(),
  ))
}

impl<T, S: InlineSize, A: Allocator> Vec<T, S, A> {
  /// Memory from `alloc` for the block of a frozen buffer, or the layout that it refused.
  #[inline]
  pub(crate) fn reserve_frozen(alloc: &A) -> Result<NonNull<u8>, AllocLayout> {
    Frozen::<T, A>::reserve(alloc)
  }

  /// Freezes a window in a new block. Nothing here is refused.
  ///
  /// # Safety
  ///
  /// `alloc` is the allocator beside `window`, and `reserve_frozen` made `memory` with it, which the
  /// caller owns. The budget holds an external descriptor, and the window has at most `isize::MAX`
  /// elements. `T` is `Send + Sync`.
  pub(crate) unsafe fn from_frozen(memory: NonNull<u8>, window: Window<T, A>, alloc: A) -> Self {
    let values = window.as_slice();
    let (data, len) = (initial_data(values.as_ptr()), values.len());
    // SAFETY: The caller's.
    let block = unsafe { Frozen::fill(memory, Frozen::<T, A>::WINDOW_OPS, window, alloc) };
    external(data, tag(block), len)
  }

  /// Keeps an owner alive, as [`Vec::try_from_owner`] does, in a block from `alloc`. The allocator
  /// lives in that block, and is dropped after the owner.
  ///
  /// # Errors
  ///
  /// Returns the owner in a [`ConversionError`]:
  /// [`Unrepresentable`](crate::ConversionErrorKind::Unrepresentable) if the handle is smaller than
  /// three words or the owner shows more than `isize::MAX` elements, and
  /// [`AllocError`](crate::ConversionErrorKind::AllocError) if `alloc` refuses the block.
  ///
  /// The error drops `alloc`. To keep an arena, pass `&arena`.
  pub fn try_from_owner_in<O>(owner: O, alloc: A) -> Result<Self, ConversionError<O>>
  where
    T: Sync,
    O: AsRef<[T]> + Send + 'static,
  {
    if !Layout::<T, S>::FITS_EXTERNAL {
      return Err(ConversionError::unrepresentable(owner));
    }
    // Once projected, an opaque owner's value is never accessed again until
    // final drop. Even a Send, !Sync owner may therefore back concurrent
    // readers of Sync elements.
    Self::keep(Owner::<T, A, O>::OPAQUE_OPS, owner, alloc)
  }

  // The caller has checked `FITS_EXTERNAL`, and `ops` is a table for this owner.
  #[inline]
  fn keep<O: AsRef<[T]>>(
    ops: *const StorageVtable<T, A>,
    owner: O,
    alloc: A,
  ) -> Result<Self, ConversionError<O>> {
    let kept = Kept::new(ops, owner, alloc)?;
    let values = kept.owner().as_ref();
    let (data, len) = (values.as_ptr(), values.len());
    // SAFETY: The owner stays where it was when it showed these elements, and is not touched again
    // until its destructor.
    unsafe { kept.into_handle(data, len) }.map_err(ConversionError::unrepresentable)
  }
}

impl<T, S: InlineSize> Vec<T, S> {
  /// Keeps an owner alive until the last handle or subrange is dropped. The
  /// owner's slice is borrowed once at its final address, even for a short or
  /// empty slice. Returns the owner if the handle cannot hold an external
  /// descriptor or its length exceeds `isize::MAX`.
  ///
  /// A custom owner grants shared access. For `T: Clone`, [`Self::into_vec`]
  /// and [`Self::into_mut`] copy the current window. Available with `alloc` or
  /// `std` on targets with pointer-width atomics, or with the `extra-platforms`
  /// feature; [`Self::try_from_static`] borrows static slices without
  /// allocation.
  pub fn try_from_owner<O>(owner: O) -> Result<Self, O>
  where
    T: Sync,
    O: AsRef<[T]> + Send + 'static,
  {
    Self::try_from_owner_in(owner, DEFAULT_ALLOC).map_err(ConversionError::unfit)
  }
}

#[cfg(any(feature = "bytes", feature = "async-graphql"))]
impl<S: InlineSize> Vec<u8, S> {
  /// Adopts a `bytes::Bytes` as `try_from_owner` does, under the one owner
  /// table that marks it as a `bytes::Bytes`. `foreign_bytes` finds it again
  /// there, so a conversion back to `bytes` returns a slice of this value
  /// instead of wrapping the handle in a second owner. Returns the value where
  /// the budget cannot hold an external descriptor.
  pub(crate) fn try_from_bytes_owner(owner: ::bytes::Bytes) -> Result<Self, ::bytes::Bytes> {
    if !Layout::<u8, S>::FITS_EXTERNAL {
      return Err(owner);
    }
    // `keep` makes a block of exactly the type that `foreign_bytes` casts to:
    // `Managed<StorageVtable<u8, DefaultAlloc>, AtomicUsize, DefaultAlloc, bytes::Bytes>`.
    Self::keep::<::bytes::Bytes>(BYTES_OPS, owner, DEFAULT_ALLOC).map_err(ConversionError::unfit)
  }
}

#[cfg(feature = "bytes")]
impl Vec<u8> {
  /// `try_from_bytes_owner` at the default budget, which holds an external
  /// descriptor and every length a `bytes::Bytes` can have.
  pub(crate) fn from_bytes_owner(owner: ::bytes::Bytes) -> Self {
    Self::try_from_bytes_owner(owner)
      .unwrap_or_else(|_| unreachable!("a default handle holds any bytes::Bytes"))
  }
}

impl<T, S: InlineSize, A: Allocator> Vec<T, S, A> {
  #[cfg(any(feature = "bytemuck", feature = "zerocopy"))]
  fn try_from_byte_owner_with<O>(
    owner: O,
    alloc: A,
    cast: impl FnOnce(&[u8]) -> Result<&[T], crate::error::ByteOwnerErrorKind>,
  ) -> Result<Self, crate::error::ByteOwnerError<O>>
  where
    T: Sync,
    O: AsRef<[u8]> + Send + 'static,
  {
    if !Layout::<T, S>::FITS_EXTERNAL {
      return Err(crate::error::ByteOwnerError::new(
        crate::error::ByteOwnerErrorKind::HandleTooSmall,
        owner,
      ));
    }
    if size_of::<T>() == 0 {
      return Err(crate::error::ByteOwnerError::new(
        crate::error::ByteOwnerErrorKind::ZeroSizedType,
        owner,
      ));
    }
    let kept = match Kept::new(Owner::<T, A, O>::OPAQUE_OPS, owner, alloc) {
      Ok(kept) => kept,
      Err(error) => {
        return Err(crate::error::ByteOwnerError::new(
          crate::error::ByteOwnerErrorKind::AllocError,
          error.into_value(),
        ));
      }
    };
    // Project only after the owner reaches its stable address. Once projected,
    // its value is never accessed again until final drop.
    match cast(kept.owner().as_ref()).map(|values| (values.as_ptr(), values.len())) {
      // SAFETY: The owner stays where it was when it showed these elements, and is not touched again
      // until its destructor. The budget is checked above, and a slice has at most `isize::MAX`
      // elements with a size, so the handle takes them.
      Ok((data, len)) => unsafe { kept.into_handle(data, len) }.map_err(|owner| {
        crate::error::ByteOwnerError::new(crate::error::ByteOwnerErrorKind::HandleTooSmall, owner)
      }),
      Err(kind) => Err(crate::error::ByteOwnerError::new(kind, kept.into_owner())),
    }
  }

  /// Reinterprets a byte owner's slice as `[T]`, as [`Vec::try_from_bytemuck_owner`] does, in a block
  /// from `alloc`. The allocator lives in that block, and is dropped after the owner.
  ///
  /// # Errors
  ///
  /// Returns the errors of [`Vec::try_from_bytemuck_owner`], with
  /// [`AllocError`](crate::ByteOwnerErrorKind::AllocError) if `alloc` refuses the block.
  ///
  /// The error drops `alloc`. To keep an arena, pass `&arena`.
  #[cfg(feature = "bytemuck")]
  #[cfg_attr(docsrs, doc(cfg(all(packvec_atomic, feature = "bytemuck"))))]
  pub fn try_from_bytemuck_owner_in<O>(
    owner: O,
    alloc: A,
  ) -> Result<Self, crate::error::ByteOwnerError<O>>
  where
    T: bytemuck::AnyBitPattern + Sync,
    O: AsRef<[u8]> + Send + 'static,
  {
    Self::try_from_byte_owner_with(owner, alloc, crate::error::cast_bytemuck_bytes::<T>)
  }

  /// Reinterprets a byte owner's slice as `[T]`, as [`Vec::try_from_zerocopy_owner`] does, in a block
  /// from `alloc`. The allocator lives in that block, and is dropped after the owner.
  ///
  /// # Errors
  ///
  /// Returns the errors of [`Vec::try_from_zerocopy_owner`], with
  /// [`AllocError`](crate::ByteOwnerErrorKind::AllocError) if `alloc` refuses the block.
  ///
  /// The error drops `alloc`. To keep an arena, pass `&arena`.
  #[cfg(feature = "zerocopy")]
  #[cfg_attr(docsrs, doc(cfg(all(packvec_atomic, feature = "zerocopy"))))]
  pub fn try_from_zerocopy_owner_in<O>(
    owner: O,
    alloc: A,
  ) -> Result<Self, crate::error::ByteOwnerError<O>>
  where
    T: zerocopy::FromBytes + zerocopy::Immutable + zerocopy::KnownLayout + Sync,
    O: AsRef<[u8]> + Send + 'static,
  {
    Self::try_from_byte_owner_with(owner, alloc, crate::error::cast_zerocopy_bytes::<T>)
  }
}

impl<T, S: InlineSize> Vec<T, S> {
  /// Reinterprets a byte owner's slice as `[T]` using [`bytemuck::AnyBitPattern`]
  /// and keeps the owner alive until the last handle or subrange drops.
  ///
  /// The byte slice is borrowed once after the owner reaches its final address.
  /// Unlike [`Self::try_from_owner`], this supports backing buffers that expose
  /// raw bytes without implementing `AsRef<[T]>`. The elements are read in the
  /// target's byte order; bytes meant to be read on targets of either byte order
  /// want `try_from_zerocopy_owner` with the types of `zerocopy::byteorder`.
  ///
  /// The owner's bytes must already be aligned for `T`. A mapping of a whole
  /// file starts on a page boundary, while a `std::vec::Vec<u8>` is aligned only
  /// as far as its allocator happens to align it, and an empty one is refused as
  /// misaligned for any `T` whose alignment is above 1, as bytemuck and zerocopy
  /// refuse its dangling pointer.
  ///
  /// ```no_run
  /// # #[cfg(all(feature = "std", any(unix, windows)))]
  /// # fn run() -> Result<(), Box<dyn std::error::Error>> {
  /// use memmap2::Mmap;
  /// use packvec::Vec;
  ///
  /// let file = std::fs::File::open("samples.f32")?;
  /// // SAFETY: callers ensure the mapped file is not truncated or modified while handles live.
  /// let mmap = unsafe { Mmap::map(&file)? };
  /// let samples = Vec::<f32>::try_from_bytemuck_owner(mmap)?;
  /// assert!(!samples.is_empty());
  /// # Ok(())
  /// # }
  /// # #[cfg(all(feature = "std", any(unix, windows)))]
  /// # let _ = run;
  /// ```
  ///
  /// # Errors
  ///
  /// Returns [`ByteOwnerError`](crate::ByteOwnerError), which hands the owner
  /// back, if the handle budget is smaller than three machine words, `T` is
  /// zero-sized, the memory for the owner is refused, the byte pointer is
  /// misaligned for `T`, or the byte length is not a multiple of
  /// `size_of::<T>()`. For the last two the owner has been moved to the heap,
  /// borrowed once through `as_ref` there, and moved back out; for the others it
  /// was never borrowed.
  #[cfg(feature = "bytemuck")]
  #[cfg_attr(docsrs, doc(cfg(all(packvec_atomic, feature = "bytemuck"))))]
  pub fn try_from_bytemuck_owner<O>(owner: O) -> Result<Self, crate::error::ByteOwnerError<O>>
  where
    T: bytemuck::AnyBitPattern + Sync,
    O: AsRef<[u8]> + Send + 'static,
  {
    Self::try_from_bytemuck_owner_in(owner, DEFAULT_ALLOC)
  }

  /// Reinterprets a byte owner's slice as `[T]` using [`zerocopy::FromBytes`],
  /// [`zerocopy::Immutable`] and [`zerocopy::KnownLayout`], keeping the owner
  /// alive until the last handle or subrange drops.
  ///
  /// The byte slice is borrowed once after the owner reaches its final address.
  /// Endianness-aware unaligned types from `zerocopy::byteorder` are accepted
  /// with single-byte alignment.
  ///
  /// The owner's bytes must already be aligned for `T`. A mapping of a whole
  /// file starts on a page boundary, while a `std::vec::Vec<u8>` is aligned only
  /// as far as its allocator happens to align it, and an empty one is refused as
  /// misaligned for any `T` whose alignment is above 1, as bytemuck and zerocopy
  /// refuse its dangling pointer.
  ///
  /// # Errors
  ///
  /// Returns [`ByteOwnerError`](crate::ByteOwnerError), which hands the owner
  /// back, if the handle budget is smaller than three machine words, `T` is
  /// zero-sized, the memory for the owner is refused, the byte pointer is
  /// misaligned for `T`, or the byte length is not a multiple of
  /// `size_of::<T>()`. For the last two the owner has been moved to the heap,
  /// borrowed once through `as_ref` there, and moved back out; for the others it
  /// was never borrowed.
  #[cfg(feature = "zerocopy")]
  #[cfg_attr(docsrs, doc(cfg(all(packvec_atomic, feature = "zerocopy"))))]
  pub fn try_from_zerocopy_owner<O>(owner: O) -> Result<Self, crate::error::ByteOwnerError<O>>
  where
    T: zerocopy::FromBytes + zerocopy::Immutable + zerocopy::KnownLayout + Sync,
    O: AsRef<[u8]> + Send + 'static,
  {
    Self::try_from_zerocopy_owner_in(owner, DEFAULT_ALLOC)
  }
}

#[cfg(test)]
mod covariance {
  use super::*;

  type AnyArg = for<'a> fn(&'a str) -> &'a str;
  type StaticArg = fn(&'static str) -> &'static str;

  // A handle can undergo this subtype coercion with its original table and
  // allocation still inside. Both stored types must admit the same coercion.
  const _: fn(StorageVtable<AnyArg>) -> StorageVtable<StaticArg> = |ops| ops;
  const _: fn(Frozen<AnyArg, DefaultAlloc>) -> Frozen<StaticArg, DefaultAlloc> = |block| block;
  const _: fn(VecHeader<AnyArg>) -> VecHeader<StaticArg> = |buffer| buffer;

  // The allocator's lifetime shortens in the same way.
  type Over<'a> = StorageVtable<u8, &'a std::alloc::Global>;
  const _: for<'a> fn(Over<'static>) -> Over<'a> = |ops| ops;
  type FrozenOver<'a> = Frozen<u8, &'a std::alloc::Global>;
  const _: for<'a> fn(FrozenOver<'static>) -> FrozenOver<'a> = |block| block;
}
