use super::{EXTERNAL, Layout};
use crate::{
  AssocInlineSize, DefaultSize, InlineSize, OutOfBounds, RangeOutOfBounds, checked_range,
  try_checked_range,
};
use core::{
  fmt,
  marker::PhantomData,
  num::NonZeroU8,
  ops::{Range, RangeBounds},
  ptr, slice,
};
use std::rc::Rc;

/// A thread-local window into an `Rc<[T]>` or an arbitrary single-threaded owner.
/// Clones and ranges share the original elements and each keeps its own cursor.
/// Elements can contain borrowed data or use thread-local interior mutability.
///
/// The default handle and its `Option` each occupy four machine words, the
/// size of `bytes::Bytes` (16 bytes on 32-bit targets and 32 on 64-bit targets).
/// A positive `S` specifies the exact size in bytes. Zero also selects four words.
///
/// ```compile_fail
/// fn send<T: Send>() {}
/// send::<packvec::LocalVec<u8>>();
/// ```
///
/// ```compile_fail
/// fn sync<T: Sync>() {}
/// sync::<packvec::LocalVec<u8>>();
/// ```
#[repr(transparent)]
pub struct LocalVec<T, S: InlineSize = DefaultSize> {
  layout: Layout<T, S>,
  _owner: PhantomData<Rc<[T]>>,
}

/// A thread-local shared vector with byte budget `N`.
pub type LocalVecN<T, const N: usize> = LocalVec<T, <[u8; N] as AssocInlineSize>::Size>;

// The most bytes that an `Rc<[u8]>` holds. Its allocation, as std lays it out,
// holds its two counts and then the bytes, padded to the counts' alignment,
// and `Rc::from` panics on a layout past `isize::MAX` bytes. The integrations
// that make a `LocalVec` of bytes refuse a longer input, and its schema states
// this limit.
#[cfg(any(
  feature = "serde",
  feature = "borsh",
  feature = "arbitrary",
  feature = "quickcheck",
  feature = "proptest",
  feature = "schemars",
  feature = "wasm",
  feature = "sqlx"
))]
pub(crate) const MAX_RC_BYTES: usize =
  (isize::MAX as usize & !(align_of::<usize>() - 1)) - 2 * size_of::<usize>();

// Odd owner words (`bits & 1 != 0`) encode the hidden prefix and suffix of a
// directly held `Rc<[T]>`. Even words with both low bits clear (`bits & 3 == 0`)
// are `Rc::into_raw` pointers to `Owner<T>`, while even words with low bits
// `10` (`bits & 3 == 2`) are tagged `Rc::into_raw` pointers to `LocalManaged<O>`.
const DIRECT: *const () = ptr::without_provenance(1);
const MANAGED_TAG: usize = 2;
const COUNT_BITS: u32 = usize::BITS / 2 - 1;
const COUNT_MASK: usize = (1 << COUNT_BITS) - 1;

#[repr(align(4))]
struct Owner<T>(Rc<[T]>);

struct LocalVtable {
  clone: unsafe fn(*const ()),
  drop: unsafe fn(*const ()),
}

#[repr(C, align(4))]
struct LocalManaged<O> {
  ops: *const LocalVtable,
  value: O,
}

const _: () = {
  assert!(align_of::<Owner<()>>() >= 4);
  assert!(align_of::<LocalManaged<()>>() >= 4);
  assert!(size_of::<LocalManaged<()>>() >= size_of::<usize>());
};

impl<O> LocalManaged<O> {
  const OPS: *const LocalVtable = &LocalVtable {
    clone: retain_managed::<O>,
    drop: release_managed::<O>,
  };

  fn into_owner(this: Rc<Self>) -> *const () {
    // `LocalManaged<O>` has alignment at least 4 and spans at least one pointer
    // word, so offsetting by 2 preserves provenance and sets low bits `10`.
    Rc::into_raw(this).wrapping_byte_add(MANAGED_TAG).cast()
  }
}

fn untag_managed(owner: *const ()) -> *const () {
  owner.wrapping_byte_sub(MANAGED_TAG)
}

/// # Safety
///
/// `owner` must be a live tagged pointer produced by `LocalManaged::<O>::into_owner`.
unsafe fn managed_ops(owner: *const ()) -> &'static LocalVtable {
  // SAFETY: `LocalManaged` places `ops` first with 4-byte alignment; untagging
  // recovers the original `Rc::into_raw` pointer to `LocalManaged<O>`.
  unsafe { &**untag_managed(owner).cast::<*const LocalVtable>() }
}

unsafe fn retain_managed<O>(owner: *const ()) {
  // SAFETY: `owner` was tagged by `LocalManaged::<O>::into_owner` from a live `Rc`.
  unsafe { Rc::<LocalManaged<O>>::increment_strong_count(untag_managed(owner).cast()) };
}

unsafe fn release_managed<O>(owner: *const ()) {
  // SAFETY: `owner` was tagged by `LocalManaged::<O>::into_owner` from an owned `Rc`.
  unsafe { Rc::<LocalManaged<O>>::decrement_strong_count(untag_managed(owner).cast()) };
}

enum Backing<T> {
  Direct {
    original: *const [T],
    prefix: usize,
    suffix: usize,
  },
  Indirect(*const Owner<T>),
  Managed(*const ()),
}

impl<T> LocalVec<T> {
  /// Takes a reference to the original `Rc` allocation in a four-word handle.
  ///
  /// # Panics
  ///
  /// Panics if the slice contains more than `isize::MAX` elements.
  #[track_caller]
  pub fn from_rc(values: Rc<[T]>) -> Self {
    Self::try_from_rc(values).unwrap_or_else(|_| panic!("Rc slice length exceeds isize::MAX"))
  }

  /// Borrows an owner's slice on the current thread without copying and drops
  /// the owner after all clones and subranges are gone.
  ///
  /// Unlike `Vec::from_owner`, neither `O` nor `T` needs to implement `Send` or
  /// `Sync`. Requires `alloc` or `std`. For budgets other than
  /// [`DefaultSize`](crate::DefaultSize), use [`Self::try_from_owner`].
  ///
  /// # Panics
  ///
  /// Panics if the owner exposes more than `isize::MAX` elements.
  #[track_caller]
  pub fn from_owner<O>(owner: O) -> Self
  where
    O: AsRef<[T]> + 'static,
  {
    Self::try_from_owner(owner).unwrap_or_else(|_| panic!("owner slice length exceeds isize::MAX"))
  }
}

impl<T, S: InlineSize> LocalVec<T, S> {
  /// Adopts an existing strong reference without copying or allocating.
  /// Returns the original `Rc` if the handle is smaller than three words
  /// or the slice contains more than `isize::MAX` elements.
  pub fn try_from_rc(values: Rc<[T]>) -> Result<Self, Rc<[T]>> {
    let len = values.len();
    if !Layout::<T, S>::FITS_EXTERNAL || len > isize::MAX as usize {
      return Err(values);
    }
    let original = Rc::into_raw(values);
    Ok(Self::window(original.cast(), DIRECT, len))
  }

  /// Keeps an owner alive on the current thread until the last handle or
  /// subrange is dropped. The owner's slice is borrowed once at its final
  /// address, even for a short or empty slice.
  ///
  /// Unlike `Vec::try_from_owner`, neither `O` nor `T` needs to implement
  /// `Send` or `Sync`. Returns the original owner if the handle is smaller than
  /// three machine words or the slice contains more than `isize::MAX` elements.
  /// Requires `alloc` or `std`.
  pub fn try_from_owner<O>(owner: O) -> Result<Self, O>
  where
    O: AsRef<[T]> + 'static,
  {
    if !Layout::<T, S>::FITS_EXTERNAL {
      return Err(owner);
    }
    let managed = Rc::new(LocalManaged {
      ops: LocalManaged::<O>::OPS,
      value: owner,
    });
    // Project only after the owner reaches its final stable address. Once
    // projected, its value is never accessed again until final drop.
    let values = managed.value.as_ref();
    let len = values.len();
    if len > isize::MAX as usize {
      return Err(
        Rc::try_unwrap(managed)
          .ok()
          .expect("owner has not been shared")
          .value,
      );
    }
    let data = values.as_ptr();
    Ok(Self::window(data, LocalManaged::into_owner(managed), len))
  }

  #[cfg(any(feature = "bytemuck", feature = "zerocopy"))]
  fn try_from_byte_owner_with<O>(
    owner: O,
    cast: impl FnOnce(&[u8]) -> Result<&[T], crate::error::ByteOwnerErrorKind>,
  ) -> Result<Self, crate::error::ByteOwnerError<O>>
  where
    O: AsRef<[u8]> + 'static,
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
    let managed = Rc::new(LocalManaged {
      ops: LocalManaged::<O>::OPS,
      value: owner,
    });
    // Project only after the owner reaches its final stable address. Once
    // projected, its value is never accessed again until final drop.
    let result = cast(managed.value.as_ref()).map(|values| (values.as_ptr(), values.len()));
    match result {
      Ok((data, len)) => Ok(Self::window(data, LocalManaged::into_owner(managed), len)),
      Err(kind) => Err(crate::error::ByteOwnerError::new(
        kind,
        Rc::try_unwrap(managed)
          .ok()
          .expect("owner has not been shared")
          .value,
      )),
    }
  }

  /// Reinterprets a byte owner's slice as `[T]` on the current thread using
  /// [`bytemuck::AnyBitPattern`] and keeps the owner alive until the last
  /// handle or subrange drops.
  ///
  /// The byte slice is borrowed once after the owner reaches its final address.
  /// Unlike `Vec::try_from_bytemuck_owner`, `O` does not need to implement
  /// `Send`. The elements are read in the target's byte order; bytes meant to be
  /// read on targets of either byte order want `try_from_zerocopy_owner` with
  /// the types of `zerocopy::byteorder`.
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
  #[cfg(feature = "bytemuck")]
  #[cfg_attr(
    docsrs,
    doc(cfg(all(any(feature = "std", feature = "alloc"), feature = "bytemuck")))
  )]
  pub fn try_from_bytemuck_owner<O>(owner: O) -> Result<Self, crate::error::ByteOwnerError<O>>
  where
    T: bytemuck::AnyBitPattern,
    O: AsRef<[u8]> + 'static,
  {
    Self::try_from_byte_owner_with(owner, crate::error::cast_bytemuck_bytes::<T>)
  }

  /// Reinterprets a byte owner's slice as `[T]` on the current thread using
  /// [`zerocopy::FromBytes`], [`zerocopy::Immutable`] and
  /// [`zerocopy::KnownLayout`], keeping the owner alive until the last handle or
  /// subrange drops.
  ///
  /// The byte slice is borrowed once after the owner reaches its final address.
  /// Unlike `Vec::try_from_zerocopy_owner`, `O` does not need to implement
  /// `Send`. Endianness-aware unaligned types from `zerocopy::byteorder` are
  /// accepted with single-byte alignment.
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
  #[cfg_attr(
    docsrs,
    doc(cfg(all(any(feature = "std", feature = "alloc"), feature = "zerocopy")))
  )]
  pub fn try_from_zerocopy_owner<O>(owner: O) -> Result<Self, crate::error::ByteOwnerError<O>>
  where
    T: zerocopy::FromBytes + zerocopy::Immutable + zerocopy::KnownLayout,
    O: AsRef<[u8]> + 'static,
  {
    Self::try_from_byte_owner_with(owner, crate::error::cast_zerocopy_bytes::<T>)
  }

  fn window(data: *const T, owner: *const (), len: usize) -> Self {
    Self {
      layout: Layout::external(data, owner, len, NonZeroU8::new(EXTERNAL).unwrap()),
      _owner: PhantomData,
    }
  }

  fn owner_word(&self) -> *const () {
    // SAFETY: LocalVec only constructs external descriptors. Its owner
    // word never changes through a shared reference.
    unsafe { (*self.layout.external_ptr()).owner }
  }

  fn backing(&self) -> Backing<T> {
    let owner = self.owner_word();
    let bits = owner.addr();
    if bits & 1 != 0 {
      let prefix = (bits >> 1) & COUNT_MASK;
      let suffix = bits >> (1 + COUNT_BITS);
      let base = self.layout.data().cast::<T>().wrapping_sub(prefix);
      let len = prefix + self.len() + suffix;
      // This reconstitutes both the Rc::into_raw pointer and its original DST
      // metadata. For a ZST the pointer never moves and the counts still apply.
      return Backing::Direct {
        original: ptr::slice_from_raw_parts(base, len),
        prefix,
        suffix,
      };
    }
    if bits & 3 == 0 {
      return Backing::Indirect(owner.cast());
    }
    debug_assert_eq!(bits & 3, MANAGED_TAG);
    Backing::Managed(owner)
  }

  /// Borrows the elements of the current window.
  pub fn as_slice(&self) -> &[T] {
    // SAFETY: Every handle pins its original Rc or custom owner and its window was checked.
    unsafe { slice::from_raw_parts(self.layout.data().cast(), self.len()) }
  }

  /// Returns the number of elements in the current window.
  pub const fn len(&self) -> usize {
    self.layout.external_len()
  }

  /// Returns whether the current window has no elements.
  pub const fn is_empty(&self) -> bool {
    self.len() == 0
  }

  // The range was checked against the current window. Normal adjustments
  // keep this handle's existing reference and only edit the descriptor.
  fn keep_range(&mut self, range: Range<usize>) {
    let data = self.layout.data().cast::<T>().wrapping_add(range.start);
    let owner = match self.backing() {
      Backing::Direct {
        original,
        prefix,
        suffix,
      } => {
        let prefix = prefix + range.start;
        let suffix = suffix + (self.len() - range.end);
        if prefix <= COUNT_MASK && suffix <= COUNT_MASK {
          ptr::without_provenance(1 | (prefix << 1) | (suffix << (1 + COUNT_BITS)))
        } else {
          return self.keep_range_indirect(data, original, range.len());
        }
      }
      Backing::Indirect(header) => header.cast(),
      Backing::Managed(managed) => managed,
    };
    self.layout = Layout::external(data, owner, range.len(), NonZeroU8::new(EXTERNAL).unwrap());
  }

  // keep_range's rare arm, for a window whose hidden ends exceed the compact
  // counts. It stays out of line so that advance and truncate inline as a few
  // word edits.
  #[cold]
  #[inline(never)]
  fn keep_range_indirect(&mut self, data: *const T, original: *const [T], len: usize) {
    // indirect_owner takes the metadata owner's own reference to the original
    // Rc. This handle's direct reference stays intact until the assignment
    // replaces the descriptor and drops the old one, also when the allocation
    // unwinds.
    let header = Self::indirect_owner(original);
    *self = Self::window(data, header, len);
  }

  /// Shares a subrange with an independent cursor. A range whose hidden
  /// ends exceed the compact counts allocates a shared metadata owner once.
  ///
  /// An empty range shares the owner too. This departs from
  /// [`Vec::slice`](crate::Vec::slice) and `bytes::Bytes::slice`, which return
  /// an empty handle that holds no storage: every `LocalVec` holds its owner,
  /// so that [`Self::try_into_original_rc`] gives the same answer for a window
  /// of any length. `bytes` has no thread-local type and no original-`Rc` API.
  ///
  /// # Panics
  ///
  /// Panics if the range is outside the current window. [`Self::try_slice`]
  /// returns an error instead.
  #[track_caller]
  pub fn slice(&self, range: impl RangeBounds<usize>) -> Self {
    let range = checked_range(range, self.len());
    self.slice_within(range)
  }

  /// Shares a subrange with an independent cursor, or returns an error where
  /// [`Self::slice`] panics. An empty range shares the owner, as in
  /// [`Self::slice`].
  pub fn try_slice(&self, range: impl RangeBounds<usize>) -> Result<Self, RangeOutOfBounds> {
    let range = try_checked_range(range, self.len())?;
    Ok(self.slice_within(range))
  }

  // The core both forms of slice share, after their own range check. It takes
  // the new handle's reference and builds the handle from its words as its
  // last step. Cloning the source and narrowing the clone held a whole handle
  // in memory, and a handle that crosses a call or a Result through memory is
  // read back by halves that cannot be forwarded from its stores.
  //
  // The range was checked against the current window.
  #[inline(always)]
  fn slice_within(&self, range: Range<usize>) -> Self {
    let len = self.len();
    let data = self.layout.data().cast::<T>().wrapping_add(range.start);
    let owner: *const () = match self.backing() {
      Backing::Direct {
        original,
        prefix,
        suffix,
      } => {
        let prefix = prefix + range.start;
        let suffix = suffix + (len - range.end);
        if prefix <= COUNT_MASK && suffix <= COUNT_MASK {
          // SAFETY: The source pins the original Rc. The new handle owns the
          // reference taken here.
          unsafe { Rc::increment_strong_count(original) };
          ptr::without_provenance(1 | (prefix << 1) | (suffix << (1 + COUNT_BITS)))
        } else {
          Self::indirect_owner(original)
        }
      }
      Backing::Indirect(header) => {
        // SAFETY: The source pins the metadata owner. The new handle owns the
        // reference taken here.
        unsafe { Rc::increment_strong_count(header) };
        header.cast()
      }
      Backing::Managed(managed) => {
        // SAFETY: The source pins the managed owner. The new handle owns the
        // reference taken here.
        unsafe { (managed_ops(managed).clone)(managed) };
        managed
      }
    };
    Self::window(data, owner, range.len())
  }

  // A shared metadata owner for a window whose hidden ends exceed the compact
  // counts. It returns the owner word, not a handle, so the caller builds the
  // handle in registers.
  #[cold]
  #[inline(never)]
  fn indirect_owner(original: *const [T]) -> *const () {
    // SAFETY: The source pins the original Rc. The new metadata owner holds
    // the reference taken here, and an unwind out of the allocation below
    // releases it with `retained`.
    let retained = unsafe {
      Rc::increment_strong_count(original);
      Rc::from_raw(original)
    };
    Rc::into_raw(Rc::new(Owner(retained))).cast()
  }

  /// Skips `count` elements at the front.
  ///
  /// # Panics
  ///
  /// Panics if `count` exceeds the current length. [`Self::try_advance`]
  /// returns an error instead.
  #[track_caller]
  pub fn advance(&mut self, count: usize) {
    assert!(count <= self.len(), "advance past end");
    if count != 0 {
      self.keep_range(count..self.len());
    }
  }

  /// Skips `count` elements at the front, or returns an error where
  /// [`Self::advance`] panics.
  pub fn try_advance(&mut self, count: usize) -> Result<(), OutOfBounds> {
    let len = self.len();
    if count > len {
      return Err(OutOfBounds::new(count, len));
    }
    self.advance(count);
    Ok(())
  }

  /// Keeps the first `len` elements, or the whole window when it is shorter.
  pub fn truncate(&mut self, len: usize) {
    if len < self.len() {
      self.keep_range(0..len);
    }
  }

  /// Returns a strong reference to the entire original `Rc<[T]>` allocation,
  /// including any elements outside this window, or returns `self` if this
  /// handle is backed by a custom owner rather than an `Rc<[T]>`.
  pub fn try_into_original_rc(self) -> Result<Rc<[T]>, Self> {
    let backing = self.backing();
    match backing {
      Backing::Direct { original, .. } => {
        core::mem::forget(self);
        // SAFETY: The consumed descriptor transfers its strong reference.
        Ok(unsafe { Rc::from_raw(original) })
      }
      Backing::Indirect(header) => {
        core::mem::forget(self);
        // SAFETY: Transfer this descriptor's reference to the metadata owner.
        let owned = unsafe { Rc::from_raw(header) };
        Ok(match Rc::try_unwrap(owned) {
          Ok(owner) => owner.0,
          Err(shared) => Rc::clone(&shared.0),
        })
      }
      Backing::Managed(_) => Err(self),
    }
  }
}

impl<T, S: InlineSize> TryFrom<Rc<[T]>> for LocalVec<T, S> {
  type Error = Rc<[T]>;

  fn try_from(values: Rc<[T]>) -> Result<Self, Self::Error> {
    Self::try_from_rc(values)
  }
}

impl<T, S: InlineSize> Clone for LocalVec<T, S> {
  fn clone(&self) -> Self {
    // SAFETY: The source pins the allocation that produced this raw pointer.
    // The new descriptor owns exactly the additional reference taken here.
    unsafe {
      match self.backing() {
        Backing::Direct { original, .. } => Rc::increment_strong_count(original),
        Backing::Indirect(header) => Rc::increment_strong_count(header),
        Backing::Managed(managed) => (managed_ops(managed).clone)(managed),
      }
      if Layout::<T, S>::COMPACT_EXTERNAL {
        return ptr::read(self);
      }
    }
    Self::window(self.layout.data().cast(), self.owner_word(), self.len())
  }
}

/// Formats the elements as a list, as `[T]` does and as the `Debug` of [`Vec`](crate::Vec) does.
impl<T: fmt::Debug, S: InlineSize> fmt::Debug for LocalVec<T, S> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Debug::fmt(self.as_slice(), f)
  }
}

impl<T, S: InlineSize> Drop for LocalVec<T, S> {
  fn drop(&mut self) {
    // SAFETY: This descriptor owns exactly one reference of the selected
    // type. Releasing the backing drops its elements or managed owner.
    unsafe {
      match self.backing() {
        Backing::Direct { original, .. } => Rc::decrement_strong_count(original),
        Backing::Indirect(header) => Rc::decrement_strong_count(header),
        Backing::Managed(managed) => (managed_ops(managed).drop)(managed),
      }
    }
  }
}

#[cfg(test)]
mod covariance {
  use super::*;

  type AnyArg = for<'a> fn(&'a str) -> &'a str;
  type StaticArg = fn(&'static str) -> &'static str;

  const _: fn(LocalVec<AnyArg>) -> LocalVec<StaticArg> = |vec| vec;
  const _: fn(Owner<AnyArg>) -> Owner<StaticArg> = |owner| owner;
}

#[cfg(test)]
mod tests;
