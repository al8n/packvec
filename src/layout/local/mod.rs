use super::{DEFAULT_ALLOC, DefaultAlloc, EXTERNAL, Layout};
use crate::{
  AssocInlineSize, DefaultSize, InlineSize, OutOfBounds, RangeOutOfBounds, block, checked_range,
  error::ConversionError, try_checked_range,
};
use core::{
  alloc::Allocator,
  cell::Cell,
  fmt,
  marker::PhantomData,
  num::NonZeroU8,
  ops::{Range, RangeBounds},
  ptr::{self, NonNull},
  slice,
};
use std::{rc::Rc, vec::Vec as StdVec};

/// A thread-local window into an `Rc<[T]>`, a vector or an arbitrary single-threaded owner.
/// Clones and ranges share the original elements and each keeps its own cursor.
/// Elements can contain borrowed data or use thread-local interior mutability.
///
/// The default handle and its `Option` each occupy four machine words, the
/// size of `bytes::Bytes` (16 bytes on 32-bit targets and 32 on 64-bit targets).
/// A positive `S` specifies the exact size in bytes. Zero also selects four words.
///
/// The handle has this size for every allocator `A`, which lives in the heap block of the vector or
/// the owner. No method asks for `A: Clone`. An `Rc<[T]>` adopted through [`LocalVec::from_rc`],
/// [`LocalVec::try_from_rc`], or `TryFrom<Rc<[T]>>` uses std's block, so such a handle is on the
/// default allocator and [`Self::allocator`] is `None`; passing an `Rc<[T]>` to an owner
/// constructor treats it as a custom owner. Every `LocalVec` holds an external owner, so it has no
/// allocator-free [`Vec::blank`](crate::Vec::blank) constructor.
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
pub struct LocalVec<T, S: InlineSize = DefaultSize, A: Allocator = DefaultAlloc> {
  layout: Layout<T, S>,
  // The `Rc` keeps every handle on its thread.
  _owner: PhantomData<(Rc<[T]>, A)>,
}

/// A thread-local shared vector with byte budget `N`.
pub type LocalVecN<T, const N: usize, A = DefaultAlloc> =
  LocalVec<T, <[u8; N] as AssocInlineSize>::Size, A>;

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
// are pointers to `Owner<T>`, while even words with low bits
// `10` (`bits & 3 == 2`) are tagged pointers to a `Managed<A, O>`. The first two
// occur under the default allocator alone, whose block the `Rc` is.
const DIRECT: *const () = ptr::without_provenance(1);
const MANAGED_TAG: usize = 2;
const COUNT_BITS: u32 = usize::BITS / 2 - 1;
const COUNT_MASK: usize = (1 << COUNT_BITS) - 1;

// The original Rc must remain recoverable, even when its hidden ends need a separate
// block. An untagged block distinguishes it from an Rc passed as an opaque owner.
type Owner<T> = Managed<DefaultAlloc, Rc<[T]>>;

// What a handle does with an owner whose type it does not know. It names neither the element nor the
// allocator, so a handle whose lifetimes were shortened still runs the right one.
struct LocalVtable {
  drop: unsafe fn(*const ()),
}

// An owner and its allocator, in a block of the crate's own, which is aligned to eight bytes.
type Managed<A, O> = block::Managed<LocalVtable, Cell<usize>, A, O>;
type Kept<A, O> = block::Kept<LocalVtable, Cell<usize>, A, O>;

const _: () = assert!(align_of::<Owner<()>>() >= 4);

impl<A: Allocator, O> Managed<A, O> {
  const OWNER_OPS: *const LocalVtable = &LocalVtable {
    drop: |owner| {
      // SAFETY: This table belongs to a tagged block of this type, and the caller transfers one
      // reference to it.
      unsafe { Self::release(untag(owner)) }
    },
  };
}

/// A vector's address, length and capacity. Its allocator lies beside it in the block.
struct VectorParts<T> {
  base: NonNull<T>,
  len: usize,
  capacity: usize,
}

impl<T, A: Allocator> Managed<A, VectorParts<T>> {
  const VECTOR_OPS: *const LocalVtable = &LocalVtable {
    drop: release_vector::<T, A>,
  };
}

// The last reference frees the block first. The vector is whole outside of it, with its allocator, and
// drops the elements and frees the buffer, also when a destructor unwinds.
unsafe fn release_vector<T, A: Allocator>(owner: *const ()) {
  // SAFETY: The table above receives a reference to a tagged block over the parts of a vector, and the
  // caller transfers it. After the last one nothing else uses the block or the buffer. The parts are
  // those that `try_from_vec` took out of a vector with this allocator.
  unsafe {
    let block = untag(owner);
    if Managed::<A, VectorParts<T>>::decrement(block) {
      let (parts, alloc) = Managed::take(block);
      let VectorParts {
        base,
        len,
        capacity,
      } = parts;
      drop(StdVec::from_raw_parts_in(
        base.as_ptr(),
        len,
        capacity,
        alloc,
      ));
    }
  }
}

fn tag<B>(block: NonNull<B>) -> *const () {
  // The alignment leaves three low bits, and the offset keeps the provenance.
  block
    .as_ptr()
    .cast_const()
    .wrapping_byte_add(MANAGED_TAG)
    .cast()
}

// SAFETY: `owner` is a tagged owner word.
unsafe fn untag<B>(owner: *const ()) -> NonNull<B> {
  // SAFETY: The caller's: the tag past a block's address, which is not null.
  unsafe { NonNull::new_unchecked(owner.wrapping_byte_sub(MANAGED_TAG).cast_mut().cast()) }
}

/// # Safety
///
/// `owner` is the word of a live managed owner.
unsafe fn managed_ops(owner: *const ()) -> &'static LocalVtable {
  // SAFETY: The caller's. The table's address is the block's first field.
  unsafe { &**untag::<*const LocalVtable>(owner).as_ptr() }
}

/// # Safety
///
/// `owner` is the word of a live managed owner, to which the caller has a reference.
unsafe fn retain_managed(owner: *const ()) {
  // SAFETY: The caller's. Every managed owner here is counted by a `Cell`.
  unsafe { block::retain_managed::<Cell<usize>>(owner.wrapping_byte_sub(MANAGED_TAG)) };
}

enum Backing<T> {
  Direct {
    original: *const [T],
    prefix: usize,
    suffix: usize,
  },
  Indirect(NonNull<Owner<T>>),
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

impl<T, A: Allocator> LocalVec<T, DefaultSize, A> {
  /// Borrows an owner's slice on the current thread, as [`LocalVec::from_owner`] does, in a block from
  /// `alloc`. The allocator lives in that block, and is dropped after the owner.
  ///
  /// # Panics
  ///
  /// Panics if the owner exposes more than `isize::MAX` elements. Refused memory ends the process.
  /// [`Self::try_from_owner_in`] returns the owner in both cases.
  #[track_caller]
  pub fn from_owner_in<O>(owner: O, alloc: A) -> Self
  where
    O: AsRef<[T]> + 'static,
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
    Self::try_from_owner_in(owner, DEFAULT_ALLOC).map_err(ConversionError::unfit)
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
  /// zero-sized, the memory for the owner is refused, the byte pointer is
  /// misaligned for `T`, or the byte length is not a multiple of
  /// `size_of::<T>()`. For the last two the owner has been moved to the heap,
  /// borrowed once through `as_ref` there, and moved back out; for the others it
  /// was never borrowed.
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
    Self::try_from_bytemuck_owner_in(owner, DEFAULT_ALLOC)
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
  /// zero-sized, the memory for the owner is refused, the byte pointer is
  /// misaligned for `T`, or the byte length is not a multiple of
  /// `size_of::<T>()`. For the last two the owner has been moved to the heap,
  /// borrowed once through `as_ref` there, and moved back out; for the others it
  /// was never borrowed.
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
    Self::try_from_zerocopy_owner_in(owner, DEFAULT_ALLOC)
  }

  /// Returns a strong reference to the entire original `Rc<[T]>` allocation,
  /// including any elements outside this window, for a handle built with
  /// [`LocalVec::from_rc`], [`LocalVec::try_from_rc`], or `TryFrom<Rc<[T]>>`.
  /// Returns `self` if this handle was built from a vector or through an owner
  /// constructor (including when an `Rc<[T]>` was passed as a custom owner).
  pub fn try_into_original_rc(self) -> Result<Rc<[T]>, Self> {
    let backing = self.backing();
    match backing {
      Backing::Direct { original, .. } => {
        core::mem::forget(self);
        // SAFETY: The consumed descriptor transfers its strong reference.
        Ok(unsafe { Rc::from_raw(original) })
      }
      Backing::Indirect(header) => {
        // SAFETY: This handle holds the metadata block, and thus its original Rc, until
        // the returned reference has been acquired.
        Ok(Rc::clone(unsafe { Owner::value(header) }))
      }
      Backing::Managed(_) => Err(self),
    }
  }
}

impl<T, S: InlineSize, A: Allocator> LocalVec<T, S, A> {
  /// Keeps an owner alive on the current thread, as [`LocalVec::try_from_owner`] does, in a block from
  /// `alloc`. The allocator lives in that block, and is dropped after the owner.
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
    O: AsRef<[T]> + 'static,
  {
    if !Layout::<T, S>::FITS_EXTERNAL {
      return Err(ConversionError::unrepresentable(owner));
    }
    let kept = Kept::new(Managed::<A, O>::OWNER_OPS, owner, alloc)?;
    // Project only after the owner reaches its final stable address. Once
    // projected, its value is never accessed again until final drop.
    let values = kept.owner().as_ref();
    let (data, len) = (values.as_ptr(), values.len());
    if len > isize::MAX as usize {
      return Err(ConversionError::unrepresentable(kept.into_owner()));
    }
    Ok(Self::over(kept, data, len))
  }

  /// Keeps a vector, with its buffer and its allocator, and shares its elements on the current thread.
  /// It copies no element, and makes one block with the vector's allocator, also for an empty vector.
  /// The last handle drops the elements and frees both.
  ///
  /// Unlike an owner, the vector need not be `'static`, so this is how a `LocalVec` holds the elements
  /// of a borrowed arena. `into_vec` of a [`VecMut`](crate::VecMut) before it turns a buffer into
  /// a `LocalVec`, without a copy if the buffer is unique.
  ///
  /// ```
  /// use packvec::{BytesMut, DefaultSize, LocalVec};
  ///
  /// let mut buffer = BytesMut::with_capacity(64);
  /// buffer.extend_from_slice(b"one buffer");
  /// let data = buffer.as_slice().as_ptr();
  /// let shared = LocalVec::<u8, DefaultSize, _>::try_from_vec(buffer.into_vec()).unwrap();
  /// assert_eq!(shared.as_slice(), b"one buffer");
  /// assert_eq!(shared.slice(4..).as_slice(), b"buffer");
  /// assert_eq!(shared.as_slice().as_ptr(), data);
  /// ```
  ///
  /// # Errors
  ///
  /// Returns the vector as it was in a [`ConversionError`]:
  /// [`Unrepresentable`](crate::ConversionErrorKind::Unrepresentable) if the handle is smaller than
  /// three words or the vector has more than `isize::MAX` elements, and
  /// [`AllocError`](crate::ConversionErrorKind::AllocError) if its allocator refuses the block.
  pub fn try_from_vec(values: StdVec<T, A>) -> Result<Self, ConversionError<StdVec<T, A>>> {
    if !Layout::<T, S>::FITS_EXTERNAL || values.len() > isize::MAX as usize {
      return Err(ConversionError::unrepresentable(values));
    }
    let memory = match Managed::<A, VectorParts<T>>::reserve(values.allocator()) {
      Ok(memory) => memory,
      Err(layout) => return Err(ConversionError::refused(values, layout)),
    };
    let (data, len, capacity, alloc) = values.into_raw_parts_with_allocator();
    // SAFETY: A vector's pointer is never null. `alloc` made `memory`, and nothing has failed since.
    // The table is the one for the parts of a vector.
    let block = unsafe {
      let parts = VectorParts {
        base: NonNull::new_unchecked(data),
        len,
        capacity,
      };
      Managed::fill(
        memory,
        Managed::<A, VectorParts<T>>::VECTOR_OPS,
        parts,
        alloc,
      )
    };
    Ok(Self::window(data, tag(block), len))
  }

  #[cfg(any(feature = "bytemuck", feature = "zerocopy"))]
  fn try_from_byte_owner_with<O>(
    owner: O,
    alloc: A,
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
    let kept = match Kept::new(Managed::<A, O>::OWNER_OPS, owner, alloc) {
      Ok(kept) => kept,
      Err(error) => {
        return Err(crate::error::ByteOwnerError::new(
          crate::error::ByteOwnerErrorKind::AllocError,
          error.into_value(),
        ));
      }
    };
    // Project only after the owner reaches its final stable address. Once
    // projected, its value is never accessed again until final drop. A slice of
    // elements with a size has at most `isize::MAX` of them.
    match cast(kept.owner().as_ref()).map(|values| (values.as_ptr(), values.len())) {
      Ok((data, len)) => Ok(Self::over(kept, data, len)),
      Err(kind) => Err(crate::error::ByteOwnerError::new(kind, kept.into_owner())),
    }
  }

  /// Reinterprets a byte owner's slice as `[T]`, as [`LocalVec::try_from_bytemuck_owner`] does, in a
  /// block from `alloc`. The allocator lives in that block, and is dropped after the owner.
  ///
  /// # Errors
  ///
  /// Returns the errors of [`LocalVec::try_from_bytemuck_owner`], with
  /// [`AllocError`](crate::ByteOwnerErrorKind::AllocError) if `alloc` refuses the block.
  ///
  /// The error drops `alloc`. To keep an arena, pass `&arena`.
  #[cfg(feature = "bytemuck")]
  #[cfg_attr(
    docsrs,
    doc(cfg(all(any(feature = "std", feature = "alloc"), feature = "bytemuck")))
  )]
  pub fn try_from_bytemuck_owner_in<O>(
    owner: O,
    alloc: A,
  ) -> Result<Self, crate::error::ByteOwnerError<O>>
  where
    T: bytemuck::AnyBitPattern,
    O: AsRef<[u8]> + 'static,
  {
    Self::try_from_byte_owner_with(owner, alloc, crate::error::cast_bytemuck_bytes::<T>)
  }

  /// Reinterprets a byte owner's slice as `[T]`, as [`LocalVec::try_from_zerocopy_owner`] does, in a
  /// block from `alloc`. The allocator lives in that block, and is dropped after the owner.
  ///
  /// # Errors
  ///
  /// Returns the errors of [`LocalVec::try_from_zerocopy_owner`], with
  /// [`AllocError`](crate::ByteOwnerErrorKind::AllocError) if `alloc` refuses the block.
  ///
  /// The error drops `alloc`. To keep an arena, pass `&arena`.
  #[cfg(feature = "zerocopy")]
  #[cfg_attr(
    docsrs,
    doc(cfg(all(any(feature = "std", feature = "alloc"), feature = "zerocopy")))
  )]
  pub fn try_from_zerocopy_owner_in<O>(
    owner: O,
    alloc: A,
  ) -> Result<Self, crate::error::ByteOwnerError<O>>
  where
    T: zerocopy::FromBytes + zerocopy::Immutable + zerocopy::KnownLayout,
    O: AsRef<[u8]> + 'static,
  {
    Self::try_from_byte_owner_with(owner, alloc, crate::error::cast_zerocopy_bytes::<T>)
  }

  // The handle that takes the reference of `kept`, whose owner showed the `len` elements at `data`.
  fn over<O>(kept: Kept<A, O>, data: *const T, len: usize) -> Self {
    let block = kept.block();
    core::mem::forget(kept);
    Self::window(data, tag(block), len)
  }

  /// Prepares this handle and its descendants for allocation-free cloning, slicing, splitting and
  /// trimming.
  ///
  /// Vectors and custom owners already have a shared block. Only a direct `Rc` window whose
  /// subranges can exceed the space for hidden ends needs a block for its metadata. The
  /// original `Rc` remains available through [`LocalVec::try_into_original_rc`].
  ///
  /// # Errors
  ///
  /// Returns [`AllocError`](crate::AllocError) on refusal, leaving the handle and the
  /// address of its elements unchanged.
  pub fn try_share(&mut self) -> Result<(), crate::AllocError> {
    if let Backing::Direct {
      original,
      prefix,
      suffix,
    } = self.backing()
      && prefix.max(suffix) + self.len() > COUNT_MASK
    {
      let owner = Self::try_indirect_owner(original).map_err(|_| crate::AllocError)?;
      *self = Self::window(self.layout.data().cast(), owner, self.len());
    }
    Ok(())
  }

  /// Borrows the allocator in this handle's heap block. Returns `None` for handles built with
  /// [`LocalVec::from_rc`], [`LocalVec::try_from_rc`], or `TryFrom<Rc<[T]>>`, whose block is std's;
  /// an `Rc<[T]>` passed to an owner constructor is stored as a custom owner and returns `Some`.
  pub fn allocator(&self) -> Option<&A> {
    match self.backing() {
      // SAFETY: The word is that of a managed owner over `A`, to which this handle has a reference.
      // The field has one place for every owner.
      Backing::Managed(owner) => Some(unsafe { Managed::<A, ()>::allocator(untag(owner)) }),
      Backing::Direct { .. } | Backing::Indirect(_) => None,
    }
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
      // SAFETY: An untagged owner is the non-null address of a live Rc metadata block.
      return Backing::Indirect(unsafe { NonNull::new_unchecked(owner.cast_mut().cast()) });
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
      Backing::Indirect(header) => header.as_ptr().cast(),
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
  /// so that on default-allocator handles [`LocalVec::try_into_original_rc`] gives
  /// the same answer for a window of any length. `bytes` has no thread-local type
  /// and no original-`Rc` API.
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
        // SAFETY: The source pins this untagged metadata block with a Cell count.
        // The new handle takes the additional reference.
        unsafe { block::retain_managed::<Cell<usize>>(header.as_ptr().cast()) };
        header.as_ptr().cast()
      }
      Backing::Managed(managed) => {
        // SAFETY: The source pins the managed owner. The new handle owns the
        // reference taken here.
        unsafe { retain_managed(managed) };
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
    Self::try_indirect_owner(original).unwrap_or_else(|error| {
      drop(error.unfit());
      unreachable!("an owner's block is refused for memory alone")
    })
  }

  fn try_indirect_owner(original: *const [T]) -> Result<*const (), ConversionError<Rc<[T]>>> {
    // SAFETY: The source pins this exact Rc pointer and length. The extra reference goes
    // into the metadata block on success and into the error on refusal.
    let retained = unsafe {
      Rc::increment_strong_count(original);
      Rc::from_raw(original)
    };
    Owner::<T>::new(Owner::<T>::OWNER_OPS, retained, DEFAULT_ALLOC)
      .map(|block| block.as_ptr().cast_const().cast())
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
}

impl<T, S: InlineSize> TryFrom<Rc<[T]>> for LocalVec<T, S> {
  type Error = Rc<[T]>;

  fn try_from(values: Rc<[T]>) -> Result<Self, Self::Error> {
    Self::try_from_rc(values)
  }
}

impl<T, S: InlineSize, A: Allocator> Clone for LocalVec<T, S, A> {
  fn clone(&self) -> Self {
    // SAFETY: The source pins the original Rc or a block with a Cell count. An indirect
    // block is already untagged. The copied descriptor owns the extra reference.
    unsafe {
      match self.backing() {
        Backing::Direct { original, .. } => Rc::increment_strong_count(original),
        Backing::Indirect(header) => block::retain_managed::<Cell<usize>>(header.as_ptr().cast()),
        Backing::Managed(managed) => retain_managed(managed),
      }
      if Layout::<T, S>::COMPACT_EXTERNAL {
        return ptr::read(self);
      }
    }
    Self::window(self.layout.data().cast(), self.owner_word(), self.len())
  }
}

/// Formats the elements as a list, as `[T]` does and as the `Debug` of [`Vec`](crate::Vec) does.
impl<T: fmt::Debug, S: InlineSize, A: Allocator> fmt::Debug for LocalVec<T, S, A> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Debug::fmt(self.as_slice(), f)
  }
}

// The block of an `Rc` whose hidden ends passed the compact counts. It is out of line, so that the
// destructor of every other handle stays as short as the count of an `Rc`.
//
// SAFETY: `header` is a live block of that kind, and the caller gives up one reference to it.
#[cold]
#[inline(never)]
unsafe fn release_indirect<T>(header: NonNull<Owner<T>>) {
  // SAFETY: The caller's.
  unsafe { Owner::release(header) }
}

impl<T, S: InlineSize, A: Allocator> Drop for LocalVec<T, S, A> {
  fn drop(&mut self) {
    // SAFETY: This descriptor gives up its one reference. The untagged indirect block
    // contains the original Rc and was made with the default allocator.
    unsafe {
      match self.backing() {
        Backing::Direct { original, .. } => Rc::decrement_strong_count(original),
        Backing::Indirect(header) => release_indirect(header),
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

  // The allocator's lifetime shortens in the same way.
  type Over<'a> = LocalVec<u8, DefaultSize, &'a std::alloc::Global>;
  const _: for<'a> fn(Over<'static>, &'a ()) -> Over<'a> = |vec, ()| vec;
}

#[cfg(test)]
mod tests;
