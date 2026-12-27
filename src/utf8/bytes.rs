use core::{
  alloc::Allocator,
  borrow::Borrow,
  cmp::Ordering,
  fmt,
  hash::{Hash, Hasher},
  ops::{Deref, Index, RangeBounds},
  slice::SliceIndex,
  str::FromStr,
};

#[cfg(any(feature = "std", feature = "alloc"))]
use std::{borrow::Cow, boxed::Box, rc::Rc, string::String, vec::Vec as StdVec};

use super::{
  bytes_mut::Utf8VecMut,
  traits::{Utf8Buf, sealed},
};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::error::ConversionError;
use crate::{
  AssocInlineSize, DefaultSize, InlineSize, TryPutError, TryReserveError, Vec, VecMut,
  WritableSize,
  error::{FromBytesError, FromUtf8Error, InvalidCharBoundary, Utf8IndexError},
  layout::{DEFAULT_ALLOC, DefaultAlloc, class},
};

/// An immutable UTF-8 validated string handle backed by inline storage, static
/// borrows, or shared heap allocations.
///
/// A positive `S` is the exact size in bytes of the handle and its `Option`,
/// defaulting to [`DefaultSize`]. [`typenum::U0`] disables inline bytes and uses
/// a four-word handle. The size is the same for every allocator `A`, which lives in
/// the heap block and not in the handle. Use [`Utf8Bytes`] for the unparameterized default alias
/// and [`Utf8BytesN`] for a numeric byte budget.
///
/// The inner [`Vec`] is private to this module so every safe constructor and
/// mutator preserves valid UTF-8. The only unchecked entry point is
/// [`Utf8Vec::from_utf8_unchecked`].
#[repr(transparent)]
pub struct Utf8Vec<S: InlineSize = DefaultSize, A: Allocator = DefaultAlloc> {
  inner: Vec<u8, S, A>,
}

/// An immutable UTF-8 string handle with the [`DefaultSize`] budget.
///
/// This alias has no budget parameter, so `Utf8Bytes::new()` and
/// `Utf8Bytes::from("hello")` need no type annotation. [`Utf8BytesN`] names
/// other budgets.
pub type Utf8Bytes<A = DefaultAlloc> = Utf8Vec<DefaultSize, A>;

/// A [`Utf8Vec`] with byte budget `N`. Zero disables inline bytes.
pub type Utf8BytesN<const N: usize, A = DefaultAlloc> =
  Utf8Vec<<[u8; N] as AssocInlineSize>::Size, A>;

#[cfg(packvec_atomic)]
struct StrOwner<O>(O);

#[cfg(packvec_atomic)]
impl<O: AsRef<str>> AsRef<[u8]> for StrOwner<O> {
  #[inline]
  fn as_ref(&self) -> &[u8] {
    self.0.as_ref().as_bytes()
  }
}

impl Utf8Vec<typenum::U0> {
  /// Creates an empty four-word UTF-8 handle with zero inline capacity.
  ///
  /// Works in `core`-only environments without allocation.
  pub const fn empty() -> Self {
    Self {
      inner: Vec::empty(),
    }
  }
}

impl Utf8Vec<DefaultSize> {
  /// Borrows a static string slice in the default four-word handle without
  /// copying or allocating.
  ///
  /// # Panics
  ///
  /// Never panics on 32-bit or 64-bit targets because `&'static str` lengths
  /// are bounded by `isize::MAX`.
  #[track_caller]
  pub const fn from_static(s: &'static str) -> Self {
    Self {
      inner: Vec::from_static(s.as_bytes()),
    }
  }

  /// Borrows an owner's string slice without copying, keeping the owner pinned
  /// on the heap until the final clone and subslice drop.
  ///
  /// Available with `alloc` or `std` when shared ownership is enabled (targets
  /// with pointer-width atomics or the `extra-platforms` feature). For budgets
  /// other than [`DefaultSize`], use [`Self::try_from_owner`].
  ///
  /// # Panics
  ///
  /// Panics if the owner's byte length exceeds `isize::MAX`.
  #[cfg(packvec_atomic)]
  #[cfg_attr(docsrs, doc(cfg(packvec_atomic)))]
  #[track_caller]
  pub fn from_owner<O>(owner: O) -> Self
  where
    O: AsRef<str> + Send + 'static,
  {
    Self::try_from_owner(owner).unwrap_or_else(|_| panic!("owner string length exceeds isize::MAX"))
  }
}

impl<A: Allocator> Utf8Vec<DefaultSize, A> {
  /// Borrows a static string slice, as [`Utf8Vec::from_static`] does, in a handle over `A`. It has no
  /// heap block, so `alloc` is dropped.
  pub fn from_static_in(s: &'static str, alloc: A) -> Self {
    Self {
      inner: Vec::from_static_in(s.as_bytes(), alloc),
    }
  }

  /// Borrows an owner's string slice without copying, as [`Utf8Vec::from_owner`] does, in a block from
  /// `alloc`. The allocator lives in that block, and is dropped after the owner.
  ///
  /// # Panics
  ///
  /// Panics if the owner's byte length exceeds `isize::MAX`. Refused memory ends the process.
  /// [`Self::try_from_owner_in`] returns the owner in both cases.
  #[cfg(packvec_atomic)]
  #[cfg_attr(docsrs, doc(cfg(packvec_atomic)))]
  #[track_caller]
  pub fn from_owner_in<O>(owner: O, alloc: A) -> Self
  where
    O: AsRef<str> + Send + 'static,
  {
    match Self::try_from_owner_in(owner, alloc) {
      Ok(text) => text,
      Err(error) => {
        drop(error.unfit());
        panic!("owner string length exceeds isize::MAX")
      }
    }
  }
}

impl<S: InlineSize> Utf8Vec<S> {
  /// The maximum number of inline UTF-8 bytes stored directly in this handle.
  pub const INLINE_CAPACITY: usize = Vec::<u8, S>::INLINE_CAPACITY;

  /// Creates an empty handle without allocating.
  pub const fn new() -> Self {
    Self { inner: Vec::new() }
  }

  /// Borrows a static string slice without copying, including short strings.
  ///
  /// Returns `None` if `S` is smaller than three machine words or the byte
  /// length exceeds `isize::MAX`. Works in `core`-only environments.
  ///
  /// Because `try_from_static` is `const`, constants for budgets other than
  /// [`DefaultSize`] (such as [`typenum::U0`]) can be unwrapped in a `const`
  /// item:
  ///
  /// ```
  /// use packvec::Utf8BytesN;
  ///
  /// const HELLO: Utf8BytesN<0> =
  ///   Utf8BytesN::<0>::try_from_static("hello").expect("U0 fits static storage");
  /// assert_eq!(HELLO.as_str(), "hello");
  /// ```
  pub const fn try_from_static(s: &'static str) -> Option<Self> {
    if !Vec::<u8, S>::fits_static(s.len()) {
      return None;
    }
    Some(Self {
      inner: Vec::try_from_static(s.as_bytes()).expect("checked static capacity"),
    })
  }

  /// Copies `s` inline, returning `None` for any string that would need the heap.
  ///
  /// Returns `None` if `s.len()` exceeds [`Self::INLINE_CAPACITY`]. Use
  /// [`Self::try_copy_from_str`] to spill larger strings into shared storage when available.
  #[inline]
  pub fn try_inline_from_str(s: &str) -> Option<Self> {
    Vec::try_inline_from_slice(s.as_bytes()).map(|inner| Self { inner })
  }

  /// Copies `s` into a new handle, or returns [`TryPutError`] if it cannot fit.
  ///
  /// `available` reports the longest string in bytes that this handle budget
  /// accepts on the active feature set.
  #[inline]
  pub fn try_copy_from_str(s: &str) -> Result<Self, TryPutError> {
    Vec::try_copy_from_slice(s.as_bytes()).map(|inner| Self { inner })
  }

  /// Decodes `bytes` as UTF-8, replacing invalid sequences with `U+FFFD`.
  ///
  /// Valid UTF-8 keeps its original storage and view without copying. Invalid
  /// sequences allocate the replacement string and copy or adopt it into this
  /// handle budget if it fits.
  ///
  /// # Errors
  ///
  /// Returns `bytes` unchanged if malformed bytes produce a replacement string
  /// that exceeds this handle's storage capacity or fails allocation.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
  pub fn try_from_utf8_lossy(bytes: Vec<u8, S>) -> Result<Self, Vec<u8, S>> {
    let err = match Self::from_utf8(bytes) {
      Ok(valid) => return Ok(valid),
      Err(err) => err,
    };
    let Some(out_len) = super::lossy_utf8_len(err.as_bytes()) else {
      return Err(err.into_bytes());
    };
    if out_len <= Self::INLINE_CAPACITY {
      return Ok(Self::inline_lossy(err.as_bytes(), out_len));
    }
    if out_len > Self::copy_limit() {
      return Err(err.into_bytes());
    }
    let mut text = String::new();
    if text.try_reserve_exact(out_len).is_err() {
      return Err(err.into_bytes());
    }
    super::write_lossy_utf8(err.as_bytes(), |piece| text.push_str(piece));
    debug_assert_eq!(text.len(), out_len);
    Self::try_owned_lossy(text).ok_or_else(|| err.into_bytes())
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  fn inline_lossy(raw: &[u8], out_len: usize) -> Self {
    let mut inline = crate::VecMut::<u8, S>::try_zeroed(out_len).expect("checked inline capacity");
    let dst = inline.as_mut_slice();
    let mut pos = 0;
    super::write_lossy_utf8(raw, |piece| {
      let next = pos + piece.len();
      dst[pos..next].copy_from_slice(piece.as_bytes());
      pos = next;
    });
    debug_assert_eq!(pos, out_len);
    Self {
      inner: inline.freeze_inline_u8(),
    }
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  fn try_owned_lossy(text: String) -> Option<Self> {
    if text.len() <= Self::INLINE_CAPACITY {
      return Self::try_copy_from_str(&text).ok();
    }
    #[cfg(packvec_atomic)]
    {
      Self::try_from_string(text).ok()
    }
    #[cfg(not(packvec_atomic))]
    {
      None
    }
  }

  /// Decodes `bytes` as UTF-8, replacing invalid sequences with `U+FFFD`.
  ///
  /// Valid UTF-8 keeps its original storage and view without copying.
  ///
  /// # Panics
  ///
  /// Panics if malformed bytes produce a replacement string that does not fit
  /// in this handle on the active feature set. [`Self::try_from_utf8_lossy`]
  /// returns an error instead.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
  #[track_caller]
  pub fn from_utf8_lossy(bytes: Vec<u8, S>) -> Self {
    let err = match Self::from_utf8(bytes) {
      Ok(valid) => return valid,
      Err(err) => err,
    };
    let Some(out_len) = super::lossy_utf8_len(err.as_bytes()) else {
      super::panic_lossy_does_not_fit();
    };
    if out_len <= Self::INLINE_CAPACITY {
      return Self::inline_lossy(err.as_bytes(), out_len);
    }
    if out_len > Self::copy_limit() {
      super::panic_lossy_does_not_fit();
    }
    let mut text = String::with_capacity(out_len);
    super::write_lossy_utf8(err.as_bytes(), |piece| text.push_str(piece));
    debug_assert_eq!(text.len(), out_len);
    Self::try_owned_lossy(text).unwrap_or_else(|| super::panic_lossy_does_not_fit())
  }

  /// A clone of `value` as a handle of this budget, sharing its storage, when this budget is
  /// `DefaultSize`, and `None` for every other budget. The clone holds exactly `value`'s bytes, so
  /// the module invariant carries over.
  #[cfg(all(feature = "pyo3", feature = "std"))]
  pub(crate) fn share_default(value: &Utf8Vec) -> Option<Self> {
    let mut inner = Vec::<u8, S>::new();
    *S::as_default_vec(&mut inner)? = value.inner.clone();
    Some(Self { inner })
  }

  /// Wraps a custom string owner in shared storage without copying.
  ///
  /// The owner is moved into its heap allocation before calling `AsRef<str>`,
  /// keeping address-sensitive owners pinned at their final address until drop.
  /// Returns `Err(owner)` if `S` is smaller than three machine words or the
  /// byte length exceeds `isize::MAX`.
  #[cfg(packvec_atomic)]
  #[cfg_attr(docsrs, doc(cfg(packvec_atomic)))]
  pub fn try_from_owner<O>(owner: O) -> Result<Self, O>
  where
    O: AsRef<str> + Send + 'static,
  {
    Vec::try_from_owner(StrOwner(owner))
      .map(|inner| Self { inner })
      .map_err(|wrapped| wrapped.0)
  }

  /// Copies a short `String` inline or adopts a longer one into shared storage
  /// without revalidating UTF-8.
  ///
  /// Returns `Err(s)` untouched if this budget cannot represent the string.
  #[cfg(packvec_atomic)]
  #[cfg_attr(docsrs, doc(cfg(packvec_atomic)))]
  #[inline]
  pub fn try_from_string(s: String) -> Result<Self, String> {
    if let Some(inline) = Self::try_inline_from_str(&s) {
      return Ok(inline);
    }
    Vec::try_from_vec(s.into_bytes())
      .map(|inner| Self { inner })
      .map_err(|error| {
        // SAFETY: The bytes came from `String::into_bytes` without modification.
        unsafe { String::from_utf8_unchecked(error.unfit()) }
      })
  }

  /// Converts into a mutable UTF-8 handle without copying when uniquely owned
  /// or inline, returning `Err(self)` otherwise.
  #[inline]
  pub fn try_into_mut(self) -> Result<Utf8VecMut<S>, Self> {
    self
      .thaw_with(Vec::try_into_mut)
      .map_err(|inner| Self { inner })
  }

  /// Converts into a mutable UTF-8 handle, cloning only when shared or static.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
  #[inline]
  pub fn into_mut(self) -> Utf8VecMut<S> {
    self.into_mut_in(DEFAULT_ALLOC)
  }

  /// Attempts to move the contents into a `String` without cloning bytes when
  /// uniquely owned, returning `Err(self)` if shared or static.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
  #[inline]
  pub fn try_into_string(self) -> Result<String, Self> {
    match self.inner.try_into_vec() {
      Ok(bytes) => {
        debug_assert!(core::str::from_utf8(&bytes).is_ok());
        // SAFETY: `self.inner` holds valid UTF-8 bytes.
        Ok(unsafe { String::from_utf8_unchecked(bytes) })
      }
      Err(inner) => Err(Self { inner }),
    }
  }

  /// Converts into a `String`, reusing uniquely owned allocations when possible.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
  #[inline]
  pub fn into_string(self) -> String {
    let bytes = self.inner.into_vec();
    debug_assert!(core::str::from_utf8(&bytes).is_ok());
    // SAFETY: `self.inner` holds valid UTF-8 bytes.
    unsafe { String::from_utf8_unchecked(bytes) }
  }

  #[inline]
  pub(crate) fn copy_limit() -> usize {
    Vec::<u8, S>::copy_limit()
  }
}

impl<S: crate::SharedSize> Utf8Vec<S> {
  /// Copies `s` into a new UTF-8 handle, inline when it fits and into shared storage otherwise.
  ///
  /// Available for [`SharedSize`](crate::SharedSize) budgets (`U0` and handles of at least three
  /// machine words) when shared ownership is enabled. Smaller budgets and builds without shared
  /// ownership do not implement `SharedSize` and use [`Utf8Vec::try_copy_from_str`] or
  /// [`Utf8Vec::try_inline_from_str`] instead.
  ///
  /// Refused memory ends the process.
  ///
  /// ```compile_fail
  /// use packvec::Utf8BytesN;
  ///
  /// let _ = Utf8BytesN::<8>::copy_from_str("too long for one word");
  /// ```
  #[inline]
  #[track_caller]
  pub fn copy_from_str(s: &str) -> Self {
    Self {
      inner: Vec::copy_from_slice(s.as_bytes()),
    }
  }
}

impl<S: crate::SharedSize, A: Allocator> Utf8Vec<S, A> {
  /// Copies `s` into a handle over `A`, as [`Vec::copy_from_slice_in`] does: inline where it fits
  /// (dropping `alloc`), and into memory from `alloc` otherwise.
  ///
  /// Available for [`SharedSize`](crate::SharedSize) budgets when shared ownership is enabled; use
  /// [`Utf8Vec::try_copy_from_str_in`] for smaller budgets or builds without shared ownership.
  ///
  /// Refused memory ends the process. [`Utf8Vec::try_copy_from_str_in`] returns an error instead.
  #[inline]
  #[track_caller]
  pub fn copy_from_str_in(s: &str, alloc: A) -> Self {
    Self {
      inner: Vec::copy_from_slice_in(s.as_bytes(), alloc),
    }
  }
}

impl<S: InlineSize, A: Allocator> Utf8Vec<S, A> {
  /// Validates an owned byte handle as UTF-8 without copying or losing its
  /// storage backing.
  ///
  /// When the `simdutf8` feature is enabled, valid byte slices are checked with
  /// SIMD acceleration while malformed inputs still produce the exact
  /// [`core::str::Utf8Error`].
  ///
  /// # Errors
  ///
  /// Returns [`FromUtf8Error`] containing the untouched `bytes` and the
  /// underlying [`core::str::Utf8Error`] if validation fails.
  #[inline]
  pub fn from_utf8(bytes: Vec<u8, S, A>) -> Result<Self, FromUtf8Error<Vec<u8, S, A>>> {
    match super::validate_utf8(bytes.as_slice()) {
      Ok(_) => Ok(Self { inner: bytes }),
      Err(error) => Err(FromUtf8Error::new(bytes, error)),
    }
  }

  /// Wraps a byte handle as UTF-8 without validating its contents.
  ///
  /// # Safety
  ///
  /// The visible bytes of `bytes` must be valid UTF-8.
  #[inline]
  pub const unsafe fn from_utf8_unchecked(bytes: Vec<u8, S, A>) -> Self {
    Self { inner: bytes }
  }

  /// An empty handle that needs no allocator.
  ///
  /// Works in `const` contexts for every budget `S` and every allocator `A`, without requiring
  /// `A: Default` or an allocator value. Unlike [`Utf8Vec::new`] (which fixes `A` to
  /// [`DefaultAlloc`]), [`Utf8Vec::new_in`] (which takes and drops an `A` value), and
  /// [`Utf8Vec::empty`] (which fixes both `S` to [`typenum::U0`] and `A` to [`DefaultAlloc`]),
  /// `blank` leaves `S` and `A` unconstrained so generic code can construct an empty handle over
  /// any allocator, including a borrowed arena.
  ///
  /// ```
  /// use packvec::{Allocator, DefaultAlloc, DefaultSize, Utf8Vec};
  ///
  /// const fn empty_for<A: Allocator>() -> Utf8Vec<DefaultSize, A> {
  ///   Utf8Vec::blank()
  /// }
  ///
  /// let empty = empty_for::<DefaultAlloc>();
  /// assert!(empty.is_empty());
  /// assert!(empty.allocator().is_none());
  /// ```
  #[inline(always)]
  pub const fn blank() -> Self {
    Self {
      inner: Vec::blank(),
    }
  }

  /// Creates an empty handle over `A` without allocating. It has no heap block, so `alloc` is dropped.
  ///
  /// Name the allocator's type, or let it be inferred. Explicit arguments apply the defaults, so
  /// `Utf8Vec::<S>::new_in(&arena)` asks for the default allocator and does not compile. Write
  /// `Utf8Bytes::new_in(&arena)`, or `Utf8Vec::<S, _>::new_in(&arena)` for another budget.
  pub fn new_in(alloc: A) -> Self {
    Self {
      inner: Vec::new_in(alloc),
    }
  }

  /// Borrows a static string slice, as [`Utf8Vec::try_from_static`] does, in a handle over `A`. It has
  /// no heap block, so `alloc` is dropped.
  pub fn try_from_static_in(s: &'static str, alloc: A) -> Option<Self> {
    Vec::try_from_static_in(s.as_bytes(), alloc).map(|inner| Self { inner })
  }

  /// Copies `s` into a handle over `A`, returning an error where the handle cannot hold the string
  /// or allocation fails.
  ///
  /// # Errors
  ///
  /// Returns [`TryReserveError::Bounded`] if the handle cannot hold the string,
  /// [`TryReserveError::CapacityOverflow`] if the copy and its block would exceed `isize::MAX` bytes,
  /// and [`TryReserveError::AllocError`] if the allocator refuses the memory.
  ///
  /// The error drops `alloc`. To keep an arena, pass `&arena`.
  pub fn try_copy_from_str_in(s: &str, alloc: A) -> Result<Self, TryReserveError> {
    Vec::try_copy_from_slice_in(s.as_bytes(), alloc).map(|inner| Self { inner })
  }

  /// Wraps a custom string owner, as [`Utf8Vec::try_from_owner`] does, in a block from `alloc`. The
  /// allocator lives in that block, and is dropped after the owner.
  ///
  /// # Errors
  ///
  /// Returns the owner in a [`ConversionError`]:
  /// [`Unrepresentable`](crate::ConversionErrorKind::Unrepresentable) if the handle is smaller than
  /// three words or the string is longer than `isize::MAX` bytes, and
  /// [`AllocError`](crate::ConversionErrorKind::AllocError) if `alloc` refuses the block.
  ///
  /// The error drops `alloc`. To keep an arena, pass `&arena`.
  #[cfg(packvec_atomic)]
  #[cfg_attr(docsrs, doc(cfg(packvec_atomic)))]
  pub fn try_from_owner_in<O>(owner: O, alloc: A) -> Result<Self, ConversionError<O>>
  where
    O: AsRef<str> + Send + 'static,
  {
    Vec::try_from_owner_in(StrOwner(owner), alloc)
      .map(|inner| Self { inner })
      .map_err(|error| error.map(|wrapped| wrapped.0))
  }

  /// Prepares this string for sharing as [`Vec::try_share`] does, without moving its bytes.
  /// After success, clones, slices and splits of this string and the resulting strings
  /// allocate nothing.
  ///
  /// # Errors
  ///
  /// Returns [`AllocError`](crate::AllocError) if the allocator refuses the shared block,
  /// leaving the string and the address of its bytes unchanged.
  #[inline]
  pub fn try_share(&mut self) -> Result<(), crate::AllocError> {
    self.inner.try_share()
  }

  /// Borrows the allocator in this handle's heap block, as [`Vec::allocator`] does. `None` for an
  /// inline, static or empty handle, which has no block.
  #[inline]
  pub fn allocator(&self) -> Option<&A> {
    self.inner.allocator()
  }

  /// Returns the contents as a string slice.
  #[inline]
  pub fn as_str(&self) -> &str {
    let bytes = self.inner.as_slice();
    debug_assert!(super::ends_on_char_boundaries(bytes));
    // SAFETY: The module invariant guarantees valid UTF-8 across all safe constructors.
    unsafe { core::str::from_utf8_unchecked(bytes) }
  }

  /// Returns the contents as a byte slice.
  #[inline]
  pub fn as_bytes(&self) -> &[u8] {
    self.inner.as_slice()
  }

  /// Returns a shared reference to the underlying [`Vec<u8, S>`](Vec).
  #[inline]
  pub const fn as_inner(&self) -> &Vec<u8, S, A> {
    &self.inner
  }

  /// Unwraps `self` into the underlying [`Vec<u8, S>`](Vec) without copying.
  #[inline]
  pub fn into_bytes(self) -> Vec<u8, S, A> {
    self.inner
  }

  /// Converts into a mutable UTF-8 handle without copying, as [`Vec::try_into_mut_in`] does: a handle
  /// that owns its heap block alone becomes a buffer with that block's own allocator, and `alloc` is
  /// dropped. An inline or empty handle has none, and becomes a buffer with `alloc`.
  ///
  /// # Errors
  ///
  /// Returns this handle as it was in a [`ConversionError`]:
  /// [`Shared`](crate::ConversionErrorKind::Shared) if another handle shares the block,
  /// [`ReadOnly`](crate::ConversionErrorKind::ReadOnly) if the storage is a static string or a custom
  /// owner, and [`AllocError`](crate::ConversionErrorKind::AllocError) if memory is refused.
  ///
  /// The error drops `alloc`. To keep an arena, pass `&arena`.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
  pub fn try_into_mut_in(self, alloc: A) -> Result<Utf8VecMut<S, A>, ConversionError<Self>> {
    self
      .thaw_with(|inner| inner.try_into_mut_in(alloc))
      .map_err(|error| error.map(|inner| Self { inner }))
  }

  /// Converts into a mutable UTF-8 handle, as [`Self::try_into_mut_in`] does, and otherwise copies the
  /// string into a buffer in `alloc`. Refused memory ends the process.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "alloc"))))]
  pub fn into_mut_in(self, alloc: A) -> Utf8VecMut<S, A> {
    match self.thaw_with(|inner| Ok::<_, core::convert::Infallible>(inner.into_mut_in(alloc))) {
      Ok(text) => text,
      Err(never) => match never {},
    }
  }

  // Turns the inner handle into a buffer by `thaw`, which is one of the byte handle's own conversions:
  // each of them keeps the visible bytes.
  #[inline(always)]
  fn thaw_with<E>(
    self,
    thaw: impl FnOnce(Vec<u8, S, A>) -> Result<VecMut<u8, S, A>, E>,
  ) -> Result<Utf8VecMut<S, A>, E> {
    let inner = thaw(self.inner)?;
    debug_assert!(core::str::from_utf8(inner.as_slice()).is_ok());
    // SAFETY: `self.inner` held valid UTF-8, and every conversion into a buffer moves or clones those
    // bytes.
    Ok(unsafe { Utf8VecMut::from_utf8_unchecked(inner) })
  }

  /// Returns the byte length of the visible string.
  #[inline]
  pub const fn len(&self) -> usize {
    self.inner.len()
  }

  /// Returns `true` if the visible string has a byte length of zero.
  #[inline]
  pub const fn is_empty(&self) -> bool {
    self.inner.is_empty()
  }

  /// Returns whether this handle can convert into a mutable handle without
  /// copying.
  #[inline]
  pub fn is_unique(&self) -> bool {
    self.inner.is_unique()
  }

  /// Empties the visible view, releasing any shared backing storage.
  #[inline]
  pub fn clear(&mut self) {
    self.inner.clear();
  }

  /// Shortens the visible string to `new_len` bytes if `new_len < self.len()`.
  ///
  /// A length at or beyond [`Self::len`] is a no-op.
  ///
  /// # Panics
  ///
  /// Panics if `new_len < self.len()` and does not lie on a UTF-8 character
  /// boundary. [`Self::try_truncate`] returns an error instead.
  #[track_caller]
  pub fn truncate(&mut self, new_len: usize) {
    if let Err(error) = self.try_truncate(new_len) {
      super::panic_utf8_index(error);
    }
  }

  /// Shortens the visible string at a UTF-8 character boundary.
  ///
  /// # Errors
  ///
  /// Returns [`Utf8IndexError::InvalidCharBoundary`] if `new_len < self.len()`
  /// and `new_len` is not on a UTF-8 character boundary, leaving `self`
  /// unchanged.
  pub fn try_truncate(&mut self, new_len: usize) -> Result<(), Utf8IndexError> {
    if new_len >= self.len() {
      return Ok(());
    }
    if !self.as_str().is_char_boundary(new_len) {
      return Err(InvalidCharBoundary::new(new_len).into());
    }
    self.inner.truncate(new_len);
    Ok(())
  }

  /// Removes and returns the last Unicode scalar value, or `None` if empty.
  #[inline]
  pub fn pop(&mut self) -> Option<char> {
    let ch = self.as_str().chars().next_back()?;
    self.inner.truncate(self.len() - ch.len_utf8());
    Some(ch)
  }

  /// Advances the visible start forward by `count` bytes.
  ///
  /// # Panics
  ///
  /// Panics if `count` exceeds [`Self::len`] or does not lie on a UTF-8
  /// character boundary. [`Self::try_advance`] returns an error instead.
  #[track_caller]
  pub fn advance(&mut self, count: usize) {
    if let Err(error) = self.try_advance(count) {
      super::panic_utf8_index(error);
    }
  }

  /// Advances the visible start forward by `count` bytes, or returns an error.
  ///
  /// # Errors
  ///
  /// Returns [`Utf8IndexError`] if `count` exceeds [`Self::len`] or is not on a
  /// UTF-8 character boundary, leaving `self` unchanged.
  pub fn try_advance(&mut self, count: usize) -> Result<(), Utf8IndexError> {
    super::checked_char_boundary(self.as_str(), count)?;
    self.inner.advance(count);
    Ok(())
  }

  /// Returns an independent view of `range`.
  ///
  /// # Panics
  ///
  /// Panics if `range` is out of bounds or its endpoints do not lie on UTF-8
  /// character boundaries. [`Self::try_slice`] returns an error instead.
  #[track_caller]
  pub fn slice(&self, range: impl RangeBounds<usize>) -> Self {
    <Self as Utf8Buf>::slice(self, range)
  }

  /// Returns an independent view of `range`, or an error where
  /// [`Self::slice`] panics.
  pub fn try_slice(&self, range: impl RangeBounds<usize>) -> Result<Self, Utf8IndexError> {
    <Self as Utf8Buf>::try_slice(self, range)
  }

  /// Returns an independent view matching a sub-slice `subset` contained within
  /// `self`.
  ///
  /// Empty `subset`s return an empty handle, as [`Utf8Vec::new`] does, regardless of pointer origin.
  ///
  /// # Panics
  ///
  /// Panics if a nonempty `subset` lies outside this handle's current visible
  /// range. [`Self::try_slice_ref`] returns `None` instead.
  #[track_caller]
  pub fn slice_ref(&self, subset: &str) -> Self {
    match self.try_slice_ref(subset) {
      Some(slice) => slice,
      None => super::panic_subset_outside(),
    }
  }

  /// Returns an independent view matching a sub-slice `subset` contained within
  /// `self`, or `None` if `subset` lies outside the visible view.
  pub fn try_slice_ref(&self, subset: &str) -> Option<Self> {
    if subset.is_empty() {
      return Some(Self {
        inner: Vec::blank(),
      });
    }
    let start = subset
      .as_ptr()
      .addr()
      .checked_sub(self.as_str().as_ptr().addr())?;
    let len = self.len();
    if start > len || subset.len() > len - start {
      return None;
    }
    self.try_slice(start..start + subset.len()).ok()
  }

  /// Splits at `at`, returning the prefix `[0..at)` and retaining `[at..)`.
  ///
  /// # Panics
  ///
  /// Panics if `at` exceeds [`Self::len`] or is not on a UTF-8 character
  /// boundary. [`Self::try_split_to`] returns an error instead.
  #[must_use = "consider advancing or slicing if the prefix is not needed"]
  #[track_caller]
  pub fn split_to(&mut self, at: usize) -> Self {
    <Self as Utf8Buf>::split_to(self, at)
  }

  /// Splits at `at`, returning `[0..at)` or an error where [`Self::split_to`]
  /// panics.
  pub fn try_split_to(&mut self, at: usize) -> Result<Self, Utf8IndexError> {
    <Self as Utf8Buf>::try_split_to(self, at)
  }

  /// Splits at `at`, returning the suffix `[at..)` and retaining `[0..at)`.
  ///
  /// # Panics
  ///
  /// Panics if `at` exceeds [`Self::len`] or is not on a UTF-8 character
  /// boundary. [`Self::try_split_off`] returns an error instead.
  #[must_use = "consider truncate if the suffix is not needed"]
  #[track_caller]
  pub fn split_off(&mut self, at: usize) -> Self {
    <Self as Utf8Buf>::split_off(self, at)
  }

  /// Splits at `at`, returning `[at..)` or an error where [`Self::split_off`]
  /// panics.
  pub fn try_split_off(&mut self, at: usize) -> Result<Self, Utf8IndexError> {
    <Self as Utf8Buf>::try_split_off(self, at)
  }
}

impl<S: InlineSize, A: Allocator> sealed::Sealed for Utf8Vec<S, A> {}

impl<S: InlineSize, A: Allocator> Utf8Buf for Utf8Vec<S, A> {
  fn try_split_to(&mut self, at: usize) -> Result<Self, Utf8IndexError> {
    super::checked_char_boundary(self.as_str(), at)?;
    let inner = self
      .inner
      .try_split_to(at)
      .expect("checked_char_boundary guarantees at <= len");
    Ok(Self { inner })
  }

  fn try_split_off(&mut self, at: usize) -> Result<Self, Utf8IndexError> {
    super::checked_char_boundary(self.as_str(), at)?;
    let inner = self
      .inner
      .try_split_off(at)
      .expect("checked_char_boundary guarantees at <= len");
    Ok(Self { inner })
  }

  fn try_slice(&self, range: impl RangeBounds<usize>) -> Result<Self, Utf8IndexError> {
    let range = super::checked_char_range(self.as_str(), range)?;
    let inner = self
      .inner
      .try_slice(range)
      .expect("checked_char_range guarantees in-bounds range");
    Ok(Self { inner })
  }
}

impl<S: InlineSize, A: Allocator> Clone for Utf8Vec<S, A> {
  #[inline]
  fn clone(&self) -> Self {
    Self {
      inner: self.inner.clone(),
    }
  }

  #[inline]
  fn clone_from(&mut self, source: &Self) {
    self.inner.clone_from(&source.inner);
  }
}

impl<S: InlineSize> Default for Utf8Vec<S> {
  #[inline]
  fn default() -> Self {
    Self::new()
  }
}

impl<S: InlineSize, A: Allocator> Deref for Utf8Vec<S, A> {
  type Target = str;

  #[inline]
  fn deref(&self) -> &str {
    self.as_str()
  }
}

impl<S: InlineSize, A: Allocator> AsRef<str> for Utf8Vec<S, A> {
  #[inline]
  fn as_ref(&self) -> &str {
    self.as_str()
  }
}

impl<S: InlineSize, A: Allocator> AsRef<[u8]> for Utf8Vec<S, A> {
  #[inline]
  fn as_ref(&self) -> &[u8] {
    self.as_bytes()
  }
}

impl<S: InlineSize, A: Allocator> Borrow<str> for Utf8Vec<S, A> {
  #[inline]
  fn borrow(&self) -> &str {
    self.as_str()
  }
}

#[cfg(feature = "std")]
impl<S: InlineSize, A: Allocator> AsRef<std::ffi::OsStr> for Utf8Vec<S, A> {
  #[inline]
  fn as_ref(&self) -> &std::ffi::OsStr {
    std::ffi::OsStr::new(self.as_str())
  }
}

#[cfg(feature = "std")]
impl<S: InlineSize, A: Allocator> AsRef<std::path::Path> for Utf8Vec<S, A> {
  #[inline]
  fn as_ref(&self) -> &std::path::Path {
    std::path::Path::new(self.as_str())
  }
}

impl<S: InlineSize, A: Allocator> fmt::Debug for Utf8Vec<S, A> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Debug::fmt(self.as_str(), f)
  }
}

impl<S: InlineSize, A: Allocator> fmt::Display for Utf8Vec<S, A> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Display::fmt(self.as_str(), f)
  }
}

impl<S: InlineSize, R: InlineSize, A: Allocator, B: Allocator> PartialEq<Utf8Vec<R, B>>
  for Utf8Vec<S, A>
{
  #[inline]
  fn eq(&self, other: &Utf8Vec<R, B>) -> bool {
    self.as_str() == other.as_str()
  }
}

impl<S: InlineSize, A: Allocator> Eq for Utf8Vec<S, A> {}

impl<S: InlineSize, R: InlineSize, A: Allocator, B: Allocator> PartialOrd<Utf8Vec<R, B>>
  for Utf8Vec<S, A>
{
  #[inline]
  fn partial_cmp(&self, other: &Utf8Vec<R, B>) -> Option<Ordering> {
    Some(self.as_str().cmp(other.as_str()))
  }
}

impl<S: InlineSize, A: Allocator> Ord for Utf8Vec<S, A> {
  #[inline]
  fn cmp(&self, other: &Self) -> Ordering {
    self.as_str().cmp(other.as_str())
  }
}

impl<S: InlineSize, A: Allocator> Hash for Utf8Vec<S, A> {
  #[inline]
  fn hash<H: Hasher>(&self, state: &mut H) {
    self.as_str().hash(state);
  }
}

impl<S: InlineSize, R: InlineSize, A: Allocator, B: Allocator> PartialEq<Utf8VecMut<R, B>>
  for Utf8Vec<S, A>
{
  #[inline]
  fn eq(&self, other: &Utf8VecMut<R, B>) -> bool {
    self.as_str() == other.as_str()
  }
}

impl<S: InlineSize, R: InlineSize, A: Allocator, B: Allocator> PartialOrd<Utf8VecMut<R, B>>
  for Utf8Vec<S, A>
{
  #[inline]
  fn partial_cmp(&self, other: &Utf8VecMut<R, B>) -> Option<Ordering> {
    Some(self.as_str().cmp(other.as_str()))
  }
}

macro_rules! compare_utf8_text {
  ($(#[$attr:meta])* $other:ty, |$value:ident| $view:expr) => {
    $(#[$attr])*
    impl<S: InlineSize, A: Allocator> PartialEq<$other> for Utf8Vec<S, A> {
      #[inline]
      fn eq(&self, other: &$other) -> bool {
        let $value = other;
        self.as_str() == $view
      }
    }

    $(#[$attr])*
    impl<S: InlineSize, A: Allocator> PartialEq<Utf8Vec<S, A>> for $other {
      #[inline]
      fn eq(&self, other: &Utf8Vec<S, A>) -> bool {
        let $value = self;
        $view == other.as_str()
      }
    }

    $(#[$attr])*
    impl<S: InlineSize, A: Allocator> PartialOrd<$other> for Utf8Vec<S, A> {
      #[inline]
      fn partial_cmp(&self, other: &$other) -> Option<Ordering> {
        let $value = other;
        self.as_str().partial_cmp($view)
      }
    }

    $(#[$attr])*
    impl<S: InlineSize, A: Allocator> PartialOrd<Utf8Vec<S, A>> for $other {
      #[inline]
      fn partial_cmp(&self, other: &Utf8Vec<S, A>) -> Option<Ordering> {
        let $value = self;
        $view.partial_cmp(other.as_str())
      }
    }
  };
}

compare_utf8_text!(str, |value| value);
compare_utf8_text!(&str, |value| *value);
compare_utf8_text!(
  #[cfg(any(feature = "std", feature = "alloc"))]
  String,
  |value| value.as_str()
);
compare_utf8_text!(
  #[cfg(any(feature = "std", feature = "alloc"))]
  Cow<'_, str>,
  |value| value.as_ref()
);

impl<S: InlineSize, A: Allocator, I: SliceIndex<str>> Index<I> for Utf8Vec<S, A> {
  type Output = I::Output;

  #[inline]
  fn index(&self, index: I) -> &Self::Output {
    &self.as_str()[index]
  }
}

/// Borrows a static string slice without copying, as [`Utf8Bytes::from_static`] does.
impl From<&'static str> for Utf8Vec<DefaultSize> {
  #[inline]
  fn from(s: &'static str) -> Self {
    Self::from_static(s)
  }
}

/// Borrows a static string slice without copying in a zero-inline handle.
impl From<&'static str> for Utf8Vec<typenum::U0> {
  #[inline]
  fn from(s: &'static str) -> Self {
    Self::try_from_static(s).expect("static string fits zero-inline handle")
  }
}

/// Copies a string that fits inline, or adopts its allocation without copying.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(packvec_atomic)))]
impl From<String> for Utf8Vec<DefaultSize> {
  #[inline]
  fn from(s: String) -> Self {
    if let Some(inline) = Self::try_inline_from_str(&s) {
      return inline;
    }
    Self {
      inner: Vec::from(s),
    }
  }
}

/// Drops an unused empty allocation or adopts the string's allocation without copying in a
/// zero-inline handle.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(packvec_atomic)))]
impl From<String> for Utf8Vec<typenum::U0> {
  #[inline]
  fn from(s: String) -> Self {
    if let Some(inline) = Self::try_inline_from_str(&s) {
      return inline;
    }
    Self {
      inner: Vec::from(s.into_bytes()),
    }
  }
}

/// Copies a boxed string that fits inline, or adopts its allocation without copying.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(packvec_atomic)))]
impl From<Box<str>> for Utf8Vec<DefaultSize> {
  #[inline]
  fn from(s: Box<str>) -> Self {
    Self::from(String::from(s))
  }
}

/// Drops an empty boxed string or adopts its allocation without copying in a zero-inline handle.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(packvec_atomic)))]
impl From<Box<str>> for Utf8Vec<typenum::U0> {
  #[inline]
  fn from(s: Box<str>) -> Self {
    Self::from(String::from(s))
  }
}

/// Copies borrowed or short owned strings inline, or adopts longer owned strings into
/// [`Utf8Bytes`].
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(packvec_atomic)))]
impl From<Cow<'_, str>> for Utf8Vec<DefaultSize> {
  #[inline]
  fn from(s: Cow<'_, str>) -> Self {
    match s {
      Cow::Borrowed(text) => Self::copy_from_str(text),
      Cow::Owned(text) => Self::from(text),
    }
  }
}

/// Copies borrowed strings or adopts non-empty owned strings into a zero-inline handle.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(packvec_atomic)))]
impl From<Cow<'_, str>> for Utf8Vec<typenum::U0> {
  #[inline]
  fn from(s: Cow<'_, str>) -> Self {
    match s {
      Cow::Borrowed(text) => Self::copy_from_str(text),
      Cow::Owned(text) => Self::from(text),
    }
  }
}

/// Validates an owned `Vec<u8>` as UTF-8, copying it inline when it fits or adopting its
/// allocation without copying.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(packvec_atomic)))]
impl TryFrom<StdVec<u8>> for Utf8Vec<DefaultSize> {
  type Error = FromUtf8Error<StdVec<u8>>;

  fn try_from(bytes: StdVec<u8>) -> Result<Self, Self::Error> {
    match super::validate_utf8(&bytes) {
      Ok(text) => {
        if let Some(inline) = Self::try_inline_from_str(text) {
          return Ok(inline);
        }
        Ok(Self {
          inner: Vec::from(bytes),
        })
      }
      Err(error) => Err(FromUtf8Error::new(bytes, error)),
    }
  }
}

/// Validates an owned `Vec<u8>` as UTF-8 in a zero-inline handle, dropping any unused empty
/// allocation or adopting non-empty bytes without copying.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(packvec_atomic)))]
impl TryFrom<StdVec<u8>> for Utf8Vec<typenum::U0> {
  type Error = FromUtf8Error<StdVec<u8>>;

  fn try_from(bytes: StdVec<u8>) -> Result<Self, Self::Error> {
    match super::validate_utf8(&bytes) {
      Ok(text) => {
        if let Some(inline) = Self::try_inline_from_str(text) {
          return Ok(inline);
        }
        Ok(Self {
          inner: Vec::from(bytes),
        })
      }
      Err(error) => Err(FromUtf8Error::new(bytes, error)),
    }
  }
}

/// Freezes the mutable UTF-8 handle on budgets where freezing is infallible.
impl<S: WritableSize<u8> + class::InfallibleFreeze, A: Allocator> From<Utf8VecMut<S, A>>
  for Utf8Vec<S, A>
{
  #[inline]
  #[track_caller]
  fn from(buffer: Utf8VecMut<S, A>) -> Self {
    buffer.freeze()
  }
}

impl<S: InlineSize, A: Allocator> From<Utf8Vec<S, A>> for Vec<u8, S, A> {
  #[inline]
  fn from(value: Utf8Vec<S, A>) -> Self {
    value.inner
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: InlineSize> From<Utf8Vec<S>> for String {
  #[inline]
  fn from(value: Utf8Vec<S>) -> Self {
    value.into_string()
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: InlineSize> From<Utf8Vec<S>> for StdVec<u8> {
  #[inline]
  fn from(value: Utf8Vec<S>) -> Self {
    value.inner.into_vec()
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: InlineSize> From<Utf8Vec<S>> for Utf8VecMut<S> {
  #[inline]
  fn from(value: Utf8Vec<S>) -> Self {
    value.into_mut()
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: InlineSize> From<Utf8Vec<S>> for Box<str> {
  #[inline]
  fn from(value: Utf8Vec<S>) -> Self {
    value.into_string().into_boxed_str()
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: InlineSize> From<Utf8Vec<S>> for Rc<str> {
  #[inline]
  fn from(value: Utf8Vec<S>) -> Self {
    Rc::from(value.as_str())
  }
}

#[cfg(all(any(feature = "std", feature = "alloc"), target_has_atomic = "ptr"))]
impl<S: InlineSize> From<Utf8Vec<S>> for std::sync::Arc<str> {
  #[inline]
  fn from(value: Utf8Vec<S>) -> Self {
    std::sync::Arc::from(value.as_str())
  }
}

impl<S: InlineSize, A: Allocator> TryFrom<Vec<u8, S, A>> for Utf8Vec<S, A> {
  type Error = FromUtf8Error<Vec<u8, S, A>>;

  #[inline]
  fn try_from(bytes: Vec<u8, S, A>) -> Result<Self, Self::Error> {
    Self::from_utf8(bytes)
  }
}

impl<S: InlineSize> TryFrom<&[u8]> for Utf8Vec<S> {
  type Error = FromBytesError;

  #[inline]
  fn try_from(bytes: &[u8]) -> Result<Self, Self::Error> {
    let available = Self::copy_limit();
    if bytes.len() > available {
      return Err(TryPutError::new(bytes.len(), available).into());
    }
    let s = super::validate_utf8(bytes)?;
    Ok(Self::try_copy_from_str_in(s, DEFAULT_ALLOC)?)
  }
}

impl<S: InlineSize> FromStr for Utf8Vec<S> {
  type Err = TryPutError;

  #[inline]
  fn from_str(s: &str) -> Result<Self, Self::Err> {
    Self::try_copy_from_str(s)
  }
}

/// Collects the characters or strings into a [`Utf8VecMut`] and freezes it.
///
/// # Panics
///
/// Panics when the buffer cannot hold the text, as its `extend` does, or cannot freeze it: heap
/// storage needs shared ownership, which targets without pointer-width atomics get only with the
/// `extra-platforms` feature. `try_extend` and `try_freeze` on a new buffer report either failure
/// instead.
impl<T, S: WritableSize<u8>> FromIterator<T> for Utf8Vec<S>
where
  Utf8VecMut<S>: Extend<T>,
{
  fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
    iter.into_iter().collect::<Utf8VecMut<S>>().freeze()
  }
}
