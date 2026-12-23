use super::vector::{self, VecHeader};
use super::{Arc, STATIC_OWNER, arc};
use crate::{
  InlineSize, Vec,
  error::Refusal,
  layout::{
    DEFAULT_ALLOC, DefaultAlloc,
    mutable::{OwnedWindow, Thaw},
  },
};
use core::{alloc::Allocator, mem::ManuallyDrop, ops::Range};
use std::vec::Vec as StdVec;

// Each callback receives exactly the tagged or untagged strong reference used to
// select this table. A take callback consumes the reference on success or panic.
// On failure it leaves that same strong reference in the caller's ownership.
// The window pointer retains its provenance but carries no input type: the
// stored table must be covariant in T, just like the Vec exposing its window.
pub(super) type Take<R> = unsafe fn(*const (), *const (), usize) -> Option<R>;
// As `Take`, for a buffer: it says whether the storage is shared or read-only, or which memory was
// refused. Either way the reference stays the caller's.
pub(super) type TakeMut<T, A> =
  unsafe fn(*const (), *const (), usize) -> Result<Thaw<T, A>, Refusal>;
pub(super) type ZstBase = unsafe fn(*const ()) -> *const ();

// Owners other than vectors exist under the default allocator alone, so their tables are `A`'s
// default. A vector's table serves every `A`.
pub(super) struct StorageVtable<T, A: Allocator = DefaultAlloc> {
  pub(super) clone: unsafe fn(*const ()),
  pub(super) into_vec: Take<StdVec<T, A>>,
  pub(super) into_mut: TakeMut<T, A>,
  pub(super) is_unique: unsafe fn(*const ()) -> bool,
  pub(super) drop: unsafe fn(*const ()),
  // A recoverable ZST window stores a logical slot offset in the data word.
  // This callback supplies its real, aligned data pointer for a public borrow.
  pub(super) zst_base: Option<ZstBase>,
  // The kind of foreign handle a managed owner stores, which a conversion back
  // to that handle's crate takes out instead of wrapping again. One table sets
  // it, `Managed::<u8, bytes::Bytes>::BYTES_OPS`, and `foreign_bytes` trusts
  // that alone: a data field, because two uses of one constant need not share
  // an address, so comparing table addresses would prove nothing.
  #[cfg(any(feature = "bytes", feature = "async-graphql"))]
  foreign: Option<ForeignOwner>,
}

// The foreign handles a managed owner can be marked as holding.
#[cfg(any(feature = "bytes", feature = "async-graphql"))]
#[derive(Clone, Copy, PartialEq, Eq)]
enum ForeignOwner {
  // A `bytes::Bytes`, stored as `Managed<u8, bytes::Bytes>`.
  BytesBytes,
}

impl<T, A: Allocator> StorageVtable<T, A> {
  const STATIC: Self = Self {
    clone: |_| {},
    into_vec: |_, _, _| None,
    into_mut: |_, _, _| Err(Refusal::Shape),
    is_unique: |_| false,
    drop: |_| {},
    zst_base: None,
    #[cfg(any(feature = "bytes", feature = "async-graphql"))]
    foreign: None,
  };

  const VECTOR: Self = Self {
    clone: VecHeader::<T, A>::retain,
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

// Shared std::vec::Vec owners keep their direct VecHeader<T> pointer. Other managed owners put
// a pointer to their typed operations first and tag their Arc pointer. Keeping
// the table in constant storage lets scoped T (such as &'a str) use it too.
// Tagging the address by adding one leaves a low 001 on every target,
// distinct from inline Arc geometry (101), raw vectors and actual headers.
#[repr(C, align(8))]
struct Managed<T, O> {
  ops: *const StorageVtable<T>,
  value: O,
}

pub(super) fn manage_read_only<T, O>(value: O) -> *const () {
  Managed::into_owner(Arc::new(Managed {
    ops: Managed::<T, O>::OPAQUE_OPS,
    value,
  }))
}

impl<T, O> Managed<T, O> {
  const OPAQUE_OPS: *const StorageVtable<T> = &StorageVtable {
    clone: retain_tagged::<T, O>,
    drop: release_tagged::<T, O>,
    ..StorageVtable::<T>::STATIC
  };

  fn into_owner(this: Arc<Self>) -> *const () {
    // The eight-byte-aligned value pointer leaves three low bits for the tag.
    Arc::into_raw(this).wrapping_byte_add(1).cast()
  }
}

impl<T> Managed<T, OwnedWindow<T>> {
  const WINDOW_OPS: *const StorageVtable<T> = &StorageVtable {
    clone: retain_tagged::<T, OwnedWindow<T>>,
    into_vec: window_into_vec,
    into_mut: window_into_mut,
    is_unique: |owner| {
      // SAFETY: This table belongs only to tagged Arc<Managed<T, OwnedWindow<T>>>.
      unsafe { unique::<Self>(untag(owner)) }
    },
    drop: release_tagged::<T, OwnedWindow<T>>,
    zst_base: Some(|owner| {
      // SAFETY: This table receives a live tagged Arc<Managed<T, OwnedWindow<T>>>.
      unsafe {
        (&*untag(owner).cast::<Self>())
          .value
          .as_slice()
          .as_ptr()
          .cast()
      }
    }),
    #[cfg(any(feature = "bytes", feature = "async-graphql"))]
    foreign: None,
  };
}

#[cfg(any(feature = "bytes", feature = "async-graphql"))]
impl Managed<u8, ::bytes::Bytes> {
  // The only table whose `foreign` is set. It behaves as `OPAQUE_OPS` does for
  // this owner type. `Vec::try_from_bytes_owner` is the one place that stores
  // it, in the `ops` of an `Arc<Managed<u8, bytes::Bytes>>`.
  const BYTES_OPS: *const StorageVtable<u8> = &StorageVtable {
    clone: retain_tagged::<u8, ::bytes::Bytes>,
    drop: release_tagged::<u8, ::bytes::Bytes>,
    foreign: Some(ForeignOwner::BytesBytes),
    ..StorageVtable::<u8>::STATIC
  };
}

fn untag(owner: *const ()) -> *const () {
  owner.wrapping_byte_sub(1)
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

// A managed owner is made under the default allocator alone, so for any other `A` this never runs,
// and for that one the table's type is the one it was stored with.
pub(super) unsafe fn managed_operations<'a, T, A: Allocator>(
  owner: *const (),
) -> &'a StorageVtable<T, A> {
  // SAFETY: The caller excludes all geometry markers, static and direct owners.
  // Untagging recovers the live Managed<T, O> whose first field holds its table.
  unsafe { &**untag(owner).cast::<*const StorageVtable<T, A>>() }
}

/// The `bytes::Bytes` that `owner` stores, where its table is
/// `Managed::<u8, bytes::Bytes>::BYTES_OPS`, and `None` for every other owner.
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
  // `ops` field of the `Managed` it points to. `BytesBytes` is set by one table
  // alone, `BYTES_OPS`, and the one `Managed` construction that stores it is
  // `Vec::try_from_bytes_owner`'s `Arc<Managed<u8, bytes::Bytes>>`, whose
  // tagged pointer becomes the owner; no `ops` field changes after that. So
  // this owner is such an `Arc`, and untagging gives its value pointer, with
  // the provenance `into_owner` kept. The caller's descriptor holds a strong
  // reference until after `'a`, so the value is not dropped before then.
  // Nothing takes `&mut` to the value before its drop, and `bytes::Bytes` is
  // `Sync`, so this shared borrow may overlap another handle's on another
  // thread. A clone through it may publish `bytes`' shared form in the value's
  // own atomic word, which a shared borrow allows; the bytes stay where the
  // projection found them.
  Some(unsafe { &(*untag(owner).cast::<Managed<u8, ::bytes::Bytes>>()).value })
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
  unsafe { (StorageVtable::<T, A>::VECTOR.clone)(owner) };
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

unsafe fn retain<A>(raw: *const ()) {
  // SAFETY: The selected table identifies A, and the source owns a live Arc.
  unsafe { Arc::<A>::increment_strong_count(raw.cast()) };
}

unsafe fn release<A>(raw: *const ()) {
  // SAFETY: The caller transfers one strong reference to this concrete Arc.
  unsafe { Arc::<A>::decrement_strong_count(raw.cast()) };
}

unsafe fn retain_tagged<T, O>(owner: *const ()) {
  // SAFETY: This callback was installed by Managed<T, O>::into_owner.
  unsafe { retain::<Managed<T, O>>(untag(owner)) };
}

unsafe fn release_tagged<T, O>(owner: *const ()) {
  // SAFETY: This callback was installed by Managed<T, O>::into_owner.
  unsafe { release::<Managed<T, O>>(untag(owner)) };
}

unsafe fn unique<A>(raw: *const ()) -> bool {
  // SAFETY: Borrow the caller's strong reference, without decrementing it.
  let arc = ManuallyDrop::new(unsafe { Arc::<A>::from_raw(raw.cast()) });
  Arc::strong_count(&arc) == 1
}

unsafe fn take_arc<A>(raw: *const ()) -> Option<A> {
  // SAFETY: The caller transfers one strong reference and suppresses its Drop.
  match Arc::try_unwrap(unsafe { Arc::<A>::from_raw(raw.cast()) }) {
    Ok(value) => Some(value),
    Err(arc) => {
      // The caller will resume ownership of exactly this reference.
      let _ = Arc::into_raw(arc);
      None
    }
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
) -> Option<StdVec<T, A>> {
  // SAFETY: This callback consumes the source's raw vector or its strong reference.
  let original = unsafe { take_vector(owner, data, len) }?;
  Some(visible_vec(original, data, len))
}

#[inline]
pub(super) unsafe fn direct_into_vec<T, A: Allocator>(
  owner: *const (),
  data: *const (),
  len: usize,
) -> Option<StdVec<T, A>> {
  // SAFETY: The caller transfers a strong reference to a real VecHeader<T, A>.
  let original = unsafe { VecHeader::<T, A>::try_take(owner) }?;
  Some(visible_vec(original, data, len))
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

unsafe fn take_window<T>(owner: *const (), data: *const (), len: usize) -> Option<OwnedWindow<T>> {
  // SAFETY: The window table receives an Arc<Managed<T, OwnedWindow<T>>> reference.
  let mut window = unsafe { take_arc::<Managed<T, OwnedWindow<T>>>(untag(owner)) }?.value;
  let range = active_range(window.as_slice(), data.cast::<T>(), len);
  window.keep_range(range);
  Some(window)
}

// Refused memory ends the process here: a frozen buffer exists under the default allocator alone.
unsafe fn window_into_mut<T>(
  owner: *const (),
  data: *const (),
  len: usize,
) -> Result<Thaw<T, DefaultAlloc>, Refusal> {
  // SAFETY: The window table supplies the same owner and range as take_window.
  let window = unsafe { take_window(owner, data, len) }.ok_or(Refusal::Shape)?;
  let memory = match OwnedWindow::<T>::reserve(&DEFAULT_ALLOC) {
    Ok(memory) => memory,
    Err(layout) => std::alloc::handle_alloc_error(layout),
  };
  Ok(Thaw {
    memory,
    window,
    range: 0..len,
  })
}

unsafe fn window_into_vec<T>(owner: *const (), data: *const (), len: usize) -> Option<StdVec<T>> {
  // SAFETY: The window table supplies the same owner and range as take_window.
  unsafe { take_window(owner, data, len) }.map(OwnedWindow::into_vec)
}

impl<T, S: InlineSize> Vec<T, S> {
  pub(crate) fn try_from_window(window: OwnedWindow<T>) -> Result<Self, OwnedWindow<T>>
  where
    T: Send + Sync,
  {
    let values = window.as_slice();
    let Some(mut layout) = super::Layout::try_external(
      initial_data(values.as_ptr()),
      core::ptr::null(),
      values.len(),
    ) else {
      return Err(window);
    };
    let managed = Arc::new(Managed {
      ops: Managed::<T, OwnedWindow<T>>::WINDOW_OPS,
      value: window,
    });
    layout.external_prefix_mut().owner = Managed::into_owner(managed);
    Ok(Self::from_layout(layout))
  }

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
    if !super::Layout::<T, S>::FITS_EXTERNAL {
      return Err(owner);
    }
    // Once projected, an opaque owner's value is never accessed again until
    // final drop. Even a Send, !Sync owner may therefore back concurrent
    // readers of Sync elements.
    Self::adopt_managed(Arc::new(Managed {
      ops: Managed::<T, O>::OPAQUE_OPS,
      value: owner,
    }))
  }

  // Projects the owner's slice once its value reaches its stable address and
  // stores the tagged owner, or hands the owner back where the slice is longer
  // than a descriptor holds. The caller has checked `FITS_EXTERNAL`.
  #[inline]
  fn adopt_managed<O: AsRef<[T]>>(managed: Arc<Managed<T, O>>) -> Result<Self, O> {
    let values = managed.value.as_ref();
    let Some(mut layout) =
      super::Layout::try_external(values.as_ptr(), core::ptr::null(), values.len())
    else {
      return Err(
        Arc::try_unwrap(managed)
          .ok()
          .expect("owner has not been shared")
          .value,
      );
    };
    layout.external_prefix_mut().owner = Managed::into_owner(managed);
    Ok(Self::from_layout(layout))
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
    if !super::Layout::<u8, S>::FITS_EXTERNAL {
      return Err(owner);
    }
    // The type is spelled out: `foreign_bytes` casts an owner whose table is
    // `BYTES_OPS` to exactly this `Managed`.
    Self::adopt_managed(Arc::new(Managed::<u8, ::bytes::Bytes> {
      ops: Managed::<u8, ::bytes::Bytes>::BYTES_OPS,
      value: owner,
    }))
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

impl<T, S: InlineSize> Vec<T, S> {
  #[cfg(any(feature = "bytemuck", feature = "zerocopy"))]
  fn try_from_byte_owner_with<O>(
    owner: O,
    cast: impl FnOnce(&[u8]) -> Result<&[T], crate::error::ByteOwnerErrorKind>,
  ) -> Result<Self, crate::error::ByteOwnerError<O>>
  where
    T: Sync,
    O: AsRef<[u8]> + Send + 'static,
  {
    if !super::Layout::<T, S>::FITS_EXTERNAL {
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
    let managed = Arc::new(Managed {
      ops: Managed::<T, O>::OPAQUE_OPS,
      value: owner,
    });
    // Project only after the owner reaches its stable address. Once projected,
    // its value is never accessed again until final drop.
    let result = cast(managed.value.as_ref()).map(|values| {
      // The budget holds an external descriptor, checked above, and a slice of nonzero-sized
      // elements cast from bytes has at most `isize::MAX` of them.
      super::Layout::try_external(values.as_ptr(), core::ptr::null(), values.len())
        .expect("a cast slice fits an external descriptor")
    });
    match result {
      Ok(mut layout) => {
        layout.external_prefix_mut().owner = Managed::into_owner(managed);
        Ok(Self::from_layout(layout))
      }
      Err(kind) => Err(crate::error::ByteOwnerError::new(
        kind,
        Arc::try_unwrap(managed)
          .ok()
          .expect("owner has not been shared")
          .value,
      )),
    }
  }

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
  /// zero-sized, the byte pointer is misaligned for `T`, or the byte length is
  /// not a multiple of `size_of::<T>()`. For the last two the owner has been
  /// moved to the heap, borrowed once through `as_ref` there, and moved back
  /// out; for the first two it was never borrowed.
  #[cfg(feature = "bytemuck")]
  #[cfg_attr(docsrs, doc(cfg(all(packvec_atomic, feature = "bytemuck"))))]
  pub fn try_from_bytemuck_owner<O>(owner: O) -> Result<Self, crate::error::ByteOwnerError<O>>
  where
    T: bytemuck::AnyBitPattern + Sync,
    O: AsRef<[u8]> + Send + 'static,
  {
    Self::try_from_byte_owner_with(owner, crate::error::cast_bytemuck_bytes::<T>)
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
  /// zero-sized, the byte pointer is misaligned for `T`, or the byte length is
  /// not a multiple of `size_of::<T>()`. For the last two the owner has been
  /// moved to the heap, borrowed once through `as_ref` there, and moved back
  /// out; for the first two it was never borrowed.
  #[cfg(feature = "zerocopy")]
  #[cfg_attr(docsrs, doc(cfg(all(packvec_atomic, feature = "zerocopy"))))]
  pub fn try_from_zerocopy_owner<O>(owner: O) -> Result<Self, crate::error::ByteOwnerError<O>>
  where
    T: zerocopy::FromBytes + zerocopy::Immutable + zerocopy::KnownLayout + Sync,
    O: AsRef<[u8]> + Send + 'static,
  {
    Self::try_from_byte_owner_with(owner, crate::error::cast_zerocopy_bytes::<T>)
  }
}

#[cfg(test)]
mod covariance {
  use super::*;

  type AnyArg = for<'a> fn(&'a str) -> &'a str;
  type StaticArg = fn(&'static str) -> &'static str;
  type Frozen<T> = Managed<T, OwnedWindow<T>>;

  // A handle can undergo this subtype coercion with its original table and
  // allocation still inside. Both stored types must admit the same coercion.
  const _: fn(StorageVtable<AnyArg>) -> StorageVtable<StaticArg> = |ops| ops;
  const _: fn(Frozen<AnyArg>) -> Frozen<StaticArg> = |managed| managed;
  const _: fn(VecHeader<AnyArg>) -> VecHeader<StaticArg> = |buffer| buffer;

  // The allocator's lifetime shortens in the same way.
  type Over<'a> = StorageVtable<u8, &'a std::alloc::Global>;
  const _: for<'a> fn(Over<'static>) -> Over<'a> = |ops| ops;
}
