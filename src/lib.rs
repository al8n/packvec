#![doc = include_str!("../README.md")]
#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(docsrs, allow(unused_attributes))]
#![deny(missing_docs)]

#[cfg(all(
  not(feature = "std"),
  not(feature = "async-graphql"),
  feature = "alloc"
))]
extern crate alloc as std;

#[cfg(any(feature = "std", feature = "async-graphql"))]
extern crate std;

#[cfg(feature = "arbitrary")]
mod arbitrary;
#[cfg(any(feature = "std", feature = "alloc"))]
mod block;
#[cfg(feature = "borsh")]
mod borsh;
pub mod buf;
#[cfg(feature = "bytes")]
mod bytes_interop;
#[cfg(feature = "bytes")]
#[cfg_attr(docsrs, doc(cfg(feature = "bytes")))]
pub mod compat;
#[cfg(feature = "cower")]
mod cower_interop;
pub mod error;
#[cfg(feature = "async-graphql")]
mod graphql;
mod layout;
#[cfg(feature = "proptest")]
pub mod proptest;
#[cfg(all(feature = "pyo3", feature = "std"))]
#[cfg_attr(docsrs, doc(cfg(all(feature = "pyo3", feature = "std"))))]
pub mod python;
#[cfg(feature = "quickcheck")]
mod quickcheck;
#[cfg(feature = "schemars")]
mod schemars;
#[cfg(feature = "serde")]
mod serde;
#[cfg(feature = "sqlx")]
mod sql;
mod thin;
mod traits;
mod utf8;
mod vector;
#[cfg(feature = "vitrina")]
mod vitrina_interop;
#[cfg(feature = "wasm")]
#[cfg_attr(docsrs, doc(cfg(feature = "wasm")))]
pub mod wasm;
pub use buf::{Buf, BufMut};
pub use core::alloc::{AllocError, Allocator};
use core::{
  marker::PhantomData,
  ops::{Bound, Range, RangeBounds},
};
#[cfg(feature = "cower")]
#[doc(hidden)]
pub use cower_interop::PackedRepr;
#[cfg(feature = "cower")]
#[cfg_attr(docsrs, doc(cfg(feature = "cower")))]
pub use cower_interop::{Packed, PackedMut};
pub use error::{
  ByteEditError, ConversionError, ConversionErrorKind, FromBytesError, FromUtf8Error,
  IntegerOutOfRange, InvalidCharBoundary, InvalidIntegerLength, LengthMismatch, OutOfBounds,
  RangeOutOfBounds, TryCopyToBytesError, TryGetError, TryGetIntegerError, TryPutError,
  TryPutIntegerCheckedError, TryPutIntegerError, TryReserveError, Utf8EditError, Utf8FormatError,
  Utf8IndexError,
};
#[cfg(any(feature = "bytemuck", feature = "zerocopy"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "bytemuck", feature = "zerocopy"))))]
pub use error::{ByteOwnerError, ByteOwnerErrorKind};
use layout::Layout;
#[cfg(any(feature = "std", feature = "alloc"))]
pub use layout::local::{LocalVec, LocalVecN};
pub use layout::mutable::WritableSize;
pub use layout::{
  AssocInlineSize, DEFAULT_ALLOC, DefaultAlloc, InlineSize, MAX_HANDLE_BYTES, SharedSize,
};
#[cfg(all(feature = "pyo3", feature = "std"))]
#[cfg_attr(docsrs, doc(cfg(all(feature = "pyo3", feature = "std"))))]
pub use python::register_classes;
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
pub use std::alloc::Global;
#[cfg(any(feature = "std", feature = "alloc"))]
pub use thin::LocalThinVec;
pub use thin::ThinVec;
pub use typenum;
#[doc(hidden)]
pub use utf8::__format_utf8bytes;
#[cfg(any(feature = "std", feature = "alloc"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
pub use utf8::StrExt;
pub use utf8::{
  ToUtf8Bytes, Utf8Buf, Utf8BufMut, Utf8Bytes, Utf8BytesMut, Utf8BytesMutN, Utf8BytesN, Utf8Drain,
  Utf8Vec, Utf8VecMut,
};

/// The default budget of the handles: four machine words, the size of `bytes::Bytes`.
///
/// It is [`typenum::U32`] on 64-bit targets and [`typenum::U16`] on 32-bit targets.
#[cfg(target_pointer_width = "32")]
pub type DefaultSize = typenum::U16;
/// The default budget of the handles: four machine words, the size of `bytes::Bytes`.
///
/// It is [`typenum::U32`] on 64-bit targets and [`typenum::U16`] on 32-bit targets.
#[cfg(target_pointer_width = "64")]
pub type DefaultSize = typenum::U32;

/// A vector with inline storage for `Copy` elements, static borrows, and optional heap storage.
///
/// A positive `S` is the exact size in bytes of the handle and its `Option`. It
/// defaults to four machine words, the size of `bytes::Bytes` (16 bytes on
/// 32-bit targets and 32 bytes on 64-bit targets). [`typenum::U0`] has the same
/// size and disables inline elements.
/// Use [`VecN`] for a numeric byte budget.
/// An inline clone copies the whole handle. Static and heap-backed clones
/// share their elements. Each clone has an independent cursor.
///
/// # The allocator
///
/// `A` is the allocator of the heap storage, `std::alloc::Global` by default. It lives in the heap
/// block, and not in the handle: a handle has its budget's size for every `A`, and no method asks
/// `A: Clone`. A handle without a heap block, whose elements are inline or static or which is empty,
/// has no allocator. [`Self::allocator`] says which one a handle has.
///
/// `Vec<u8, X>` names a budget `X`. [`Bytes<A>`](Bytes) names an allocator.
///
/// # The budget `U0`
///
/// A handle of the budget [`typenum::U0`] never holds elements in itself, whatever is done with it, and
/// the same is true of [`Utf8Vec`] and [`VecMut`]. They lie on the heap, in static storage or with their
/// owner, and stay there while the handle is cloned, sliced, split, advanced or moved. So an address of
/// one is good for as long as a handle over it lives, as a driver needs that gives it to a device or to
/// the kernel.
///
/// Static slices, strings, owned `String`s, `ThinVec`s, and (with feature `bytes`) `bytes::Bytes`
/// and `bytes::BytesMut` convert directly into `BytesN<0>` / `VecN<T, 0>` through `From`:
///
/// ```
/// use packvec::BytesN;
///
/// let borrowed = BytesN::<0>::from("hello");
/// assert_eq!(borrowed.as_slice(), b"hello");
/// ```
///
/// ```
/// # #[cfg(all(any(feature = "std", feature = "alloc"), any(target_has_atomic = "ptr", feature = "extra-platforms")))]
/// # {
/// use packvec::BytesN;
///
/// let text = String::from("hello");
/// let ptr = text.as_ptr();
/// let adopted = BytesN::<0>::from(text);
/// assert_eq!(adopted.as_slice().as_ptr(), ptr);
/// # }
/// ```
#[repr(transparent)]
pub struct Vec<T, S: InlineSize = DefaultSize, A: Allocator = DefaultAlloc> {
  layout: Layout<T, S>,
  _alloc: InBlock<A>,
}

// Marks the allocator in the block that a handle shares. Every handle can lend it, on any thread, and
// the last one drops it, wherever that is.
struct InBlock<A>(PhantomData<A>);
// SAFETY: It has no value of `A`. The handle that it marks lends `&A` from its block while clones
// on other threads do the same, which needs `Sync`, and drops the `A` with the last clone, on any
// thread, which needs `Send`.
unsafe impl<A: Send + Sync> Send for InBlock<A> {}
// SAFETY: As above: a shared handle can be cloned.
unsafe impl<A: Send + Sync> Sync for InBlock<A> {}

/// A [`Vec`] with byte budget `N`. Zero disables inline elements.
pub type VecN<T, const N: usize, A = DefaultAlloc> = Vec<T, <[u8; N] as AssocInlineSize>::Size, A>;

#[track_caller]
pub(crate) fn checked_range(range: impl RangeBounds<usize>, len: usize) -> Range<usize> {
  let start = match range.start_bound() {
    Bound::Included(&start) => start,
    Bound::Excluded(&start) => start.checked_add(1).expect("slice start overflow"),
    Bound::Unbounded => 0,
  };
  let end = match range.end_bound() {
    Bound::Included(&end) => end.checked_add(1).expect("slice end overflow"),
    Bound::Excluded(&end) => end,
    Bound::Unbounded => len,
  };
  assert!(start <= end && end <= len, "slice range out of bounds");
  start..end
}

// The ranges checked_range accepts, as a result. Each try_* twin of a ranged
// method checks with this and then calls the panicking method, whose own check
// can no longer fail, so the unsafe it guards stays behind that check.
pub(crate) fn try_checked_range(
  range: impl RangeBounds<usize>,
  len: usize,
) -> Result<Range<usize>, RangeOutOfBounds> {
  let start = match range.start_bound() {
    Bound::Included(&start) => start,
    Bound::Excluded(&start) => match start.checked_add(1) {
      Some(start) => start,
      // checked_range panics here, before it reads the end bound, so the end
      // is not read either. An endpoint past usize::MAX, or one not read, is
      // reported as usize::MAX.
      None => return Err(RangeOutOfBounds::new(usize::MAX, usize::MAX, len)),
    },
    Bound::Unbounded => 0,
  };
  let end = match range.end_bound() {
    Bound::Included(&end) => end.checked_add(1),
    Bound::Excluded(&end) => Some(end),
    Bound::Unbounded => Some(len),
  };
  match end {
    Some(end) if start <= end && end <= len => Ok(start..end),
    end => Err(RangeOutOfBounds::new(start, end.unwrap_or(usize::MAX), len)),
  }
}

impl<T, S: InlineSize> Vec<T, S> {
  /// The maximum number of inline elements. Each zero-sized element counts as
  /// one payload byte. Nonzero-sized elements requiring greater alignment than
  /// the handle have capacity zero.
  pub const INLINE_CAPACITY: usize = Layout::<T, S>::INLINE_CAPACITY;

  /// Copies `values` inline, returning `None` for any slice that would need the heap.
  ///
  /// Returns `None` if `values.len()` exceeds [`Self::INLINE_CAPACITY`]. Use
  /// [`Self::try_copy_from_slice`] to spill larger inputs into shared storage when available.
  pub fn try_inline_from_slice(values: &[T]) -> Option<Self>
  where
    T: Copy,
  {
    Layout::try_inline(values).map(Self::from_layout)
  }
}

impl<T, S: InlineSize, A: Allocator> Vec<T, S, A> {
  /// The handle of a layout. Every handle is made here, or by a copy of another one's words.
  #[inline(always)]
  const fn from_layout(layout: Layout<T, S>) -> Self {
    Self {
      layout,
      _alloc: InBlock(PhantomData),
    }
  }

  /// An empty handle that needs no allocator.
  ///
  /// Works in `const` contexts for every budget `S` and every allocator `A`, without requiring
  /// `A: Default` or an allocator value. Unlike [`Vec::new`] (which fixes `A` to
  /// [`DefaultAlloc`]), [`Vec::new_in`] (which takes and drops an `A` value), and
  /// [`Vec::empty`] (which fixes both `S` to [`typenum::U0`] and `A` to [`DefaultAlloc`]),
  /// `blank` leaves `S` and `A` unconstrained so generic code can construct an empty handle over
  /// any allocator, including a borrowed arena.
  ///
  /// ```
  /// use packvec::{Allocator, DefaultAlloc, DefaultSize, Vec};
  ///
  /// const fn empty_for<A: Allocator>() -> Vec<u8, DefaultSize, A> {
  ///   Vec::blank()
  /// }
  ///
  /// let empty = empty_for::<DefaultAlloc>();
  /// assert!(empty.is_empty());
  /// assert!(empty.allocator().is_none());
  /// ```
  #[inline(always)]
  pub const fn blank() -> Self {
    Self::from_layout(Layout::empty_inline())
  }

  /// Borrows the remaining elements.
  pub fn as_slice(&self) -> &[T] {
    if !self.layout.is_inline() {
      return self.shared_slice();
    }
    self.layout.as_slice()
  }

  #[cfg(feature = "wasm")]
  #[inline]
  pub(crate) const fn is_inline_storage(&self) -> bool {
    self.layout.is_inline()
  }

  /// Returns an independent view of a range of the remaining elements.
  ///
  /// Static and heap-backed nonempty ranges share their original storage. An
  /// empty range returns a new empty vector that holds no storage, as
  /// `bytes::Bytes::slice` does, so an empty view never keeps an owner alive.
  /// Slicing an inline value copies the handle.
  ///
  /// # Panics
  ///
  /// Panics if the range starts after its end, exceeds [`Self::len`], or
  /// cannot be represented as a half-open range. [`Self::try_slice`] returns an
  /// error instead.
  #[track_caller]
  #[allow(
    clippy::needless_return,
    reason = "each target's tail is a cfg-selected return"
  )]
  pub fn slice(&self, range: impl RangeBounds<usize>) -> Self {
    let len = self.len();
    let range = checked_range(range, len);
    if !self.layout.is_inline() {
      if range.start == range.end {
        return Self::blank();
      }
      // SAFETY: The tag selects external storage and checked_range validated
      // both endpoints against this immutable window's length.
      return unsafe { self.slice_shared(range, len) };
    }
    // On x86-64 the inline arm is one out-of-line call that returns the
    // handle, so that the external arm's words are not joined, in registers,
    // with a 16-byte copy of the inline payload: they would be stored as one
    // 16-byte value behind the owner's locked increment, which the EPYC 7763
    // does not forward (packvec #4). Other targets inline it.
    #[cfg(target_arch = "x86_64")]
    return self.slice_inline_arm(range);
    #[cfg(not(target_arch = "x86_64"))]
    return Self::from_layout(self.layout.slice_inline(range));
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  fn slice_inline_arm(&self, range: Range<usize>) -> Self {
    Self::from_layout(self.layout.slice_inline(range))
  }

  // The other targets' `slice` body, for split_to_within on x86-64, so that
  // the core keeps the code it was measured with there.
  #[cfg(target_arch = "x86_64")]
  #[track_caller]
  pub(crate) fn slice_whole(&self, range: impl RangeBounds<usize>) -> Self {
    let len = self.len();
    let range = checked_range(range, len);
    if !self.layout.is_inline() {
      // SAFETY: The tag selects external storage and checked_range validated
      // both endpoints against this immutable window's length.
      return unsafe { self.slice_shared(range, len) };
    }
    Self::from_layout(self.layout.slice_inline(range))
  }

  /// Returns an independent view of a range of the remaining elements, or an
  /// error where [`Self::slice`] panics.
  pub fn try_slice(&self, range: impl RangeBounds<usize>) -> Result<Self, RangeOutOfBounds> {
    let range = try_checked_range(range, self.len())?;
    Ok(self.slice(range))
  }

  /// Returns the number of remaining elements.
  pub const fn len(&self) -> usize {
    self.layout.len()
  }

  /// Returns whether the remaining vector is empty.
  pub const fn is_empty(&self) -> bool {
    self.len() == 0
  }

  /// Skips the first `count` remaining elements.
  ///
  /// # Panics
  ///
  /// Panics if `count` exceeds [`Self::len`]. [`Self::try_advance`] returns an
  /// error instead.
  #[track_caller]
  pub fn advance(&mut self, count: usize) {
    if !self.layout.is_inline() {
      return self.advance_shared(count);
    }
    self.layout.advance(count);
  }

  /// Skips the first `count` remaining elements, or returns an error where
  /// [`Self::advance`] panics.
  pub fn try_advance(&mut self, count: usize) -> Result<(), OutOfBounds> {
    // The layout is tested first, as advance tests it, and each arm prechecks
    // the length its own assert reads. A check before the dispatch stays a
    // second compare in every arm.
    if !self.layout.is_inline() {
      let len = self.len();
      if count > len {
        return Err(OutOfBounds::new(count, len));
      }
      self.advance_shared(count);
      return Ok(());
    }
    let len = self.len();
    if count > len {
      return Err(OutOfBounds::new(count, len));
    }
    self.layout.advance(count);
    Ok(())
  }
}

// Only the inline constructor copies elements, and it requires T: Copy.
// Cloning an external window duplicates its descriptor regardless of T.
impl<T, S: InlineSize, A: Allocator> Clone for Vec<T, S, A> {
  #[inline]
  fn clone(&self) -> Self {
    if Layout::<T, S>::COMPACT_EXTERNAL || Layout::<T, S>::SPARSE_CLONE {
      return self.clone_descriptor();
    }
    if !self.layout.is_inline() {
      return self.clone_shared();
    }
    Self::from_layout(self.layout.clone_inline())
  }

  #[inline]
  fn clone_from(&mut self, source: &Self) {
    #[cfg(packvec_atomic)]
    if Layout::<T, S>::SPARSE_CLONE {
      if source.layout.is_inline() {
        *self = Self::from_layout(source.layout.clone_inline());
      } else {
        self.replace_external_clone(source);
      }
      return;
    }
    // Keep the external assignment separate so wide shared descriptors can be
    // written without also moving the unused inline storage.
    if Layout::<T, S>::COMPACT_EXTERNAL || source.layout.is_inline() {
      *self = source.clone();
    } else {
      *self = source.clone_shared();
    }
  }
}

/// An owned vector with exclusive access to its elements.
///
/// Positive budgets store `Copy` elements inline. [`typenum::U0`] disables
/// inline elements and can own a vector of any element type with `alloc` or
/// `std`. The default and zero budgets use four machine words, the size of
/// `bytes::Bytes` (16 bytes on 32-bit targets and 32 bytes on 64-bit targets).
/// Use [`VecMutN`] for a numeric byte budget.
///
/// The buffer holds its allocator `A` beside those bytes, as `std::vec::Vec` does. The default
/// allocator takes no room. One with a size makes the handle longer by it, rounded up to the
/// alignment. Heap storage always goes back to the allocator that made it. Because `VecMut` keeps
/// its allocator in the handle, it has no allocator-free [`Vec::blank`] counterpart.
///
/// A buffer of the budget [`typenum::U0`] never holds elements in itself, whatever is done with it. With
/// shared ownership they stay where they are while it is split, advanced, frozen or moved. `clone`
/// copies them, and a write or an `unsplit` that needs more room than there is moves them. A short frame
/// that `copy_to_bytes` takes out is a copy, in a [`Bytes`], which has another budget.
pub type VecMut<T, S = DefaultSize, A = DefaultAlloc> =
  layout::mutable::Mutable<T, S, A, <S as InlineSize>::Mutable<T, A>>;

/// A [`VecMut`] with byte budget `N`. Zero disables inline elements.
pub type VecMutN<T, const N: usize, A = DefaultAlloc> =
  VecMut<T, <[u8; N] as AssocInlineSize>::Size, A>;

/// An immutable byte handle: a [`Vec`] of `u8` with the [`DefaultSize`] budget.
///
/// The alias has no budget parameter, so `Bytes::new()` needs no type annotation.
/// [`BytesN`] names the other budgets.
pub type Bytes<A = DefaultAlloc> = Vec<u8, DefaultSize, A>;

/// A [`Bytes`] with byte budget `N`. Zero disables inline elements.
pub type BytesN<const N: usize, A = DefaultAlloc> = VecN<u8, N, A>;

/// A mutable byte buffer: a [`VecMut`] of `u8` with the [`DefaultSize`] budget.
///
/// The alias has no budget parameter, so `BytesMut::new()` and `BytesMut::with_capacity(n)` need
/// no type annotation. [`BytesMutN`] names the other budgets.
pub type BytesMut<A = DefaultAlloc> = VecMut<u8, DefaultSize, A>;

/// A [`BytesMut`] with byte budget `N`. Zero disables inline elements.
pub type BytesMutN<const N: usize, A = DefaultAlloc> = VecMutN<u8, N, A>;

const _: () = {
  assert!(size_of::<Vec<u32>>() == 4 * size_of::<usize>());
  assert!(size_of::<VecMut<u32>>() == 4 * size_of::<usize>());
  assert!(size_of::<Option<Vec<u32>>>() == 4 * size_of::<usize>());
  assert!(size_of::<Option<VecMut<u32>>>() == 4 * size_of::<usize>());
  assert!(size_of::<ThinVec<u32>>() == size_of::<usize>());
  assert!(size_of::<Option<ThinVec<u32>>>() == size_of::<usize>());
};

#[cfg(any(feature = "std", feature = "alloc"))]
const _: () = {
  assert!(size_of::<LocalThinVec<u32>>() == size_of::<usize>());
  assert!(size_of::<Option<LocalThinVec<u32>>>() == size_of::<usize>());
};

#[cfg(test)]
mod tests;
