use core::{
  alloc::Allocator,
  any::TypeId,
  fmt::Debug,
  marker::PhantomData,
  mem::{self, MaybeUninit},
  num::NonZeroU8,
  ops::Range,
  ptr::{self, NonNull},
};
use typenum::Unsigned;

#[cfg(any(feature = "std", feature = "alloc"))]
pub(super) mod local;
pub(super) mod mutable;
mod shared;

/// The default allocator of every handle in builds with `std` or `alloc`: [`std::alloc::Global`].
///
/// In a `core`-only build (with neither `std` nor `alloc`), `DefaultAlloc` is a zero-sized unit
/// struct of the same name whose [`Allocator`] implementation refuses every request with
/// [`AllocError`](core::alloc::AllocError). Use [`DEFAULT_ALLOC`] to obtain a value of this type
/// in a `const` or `const fn` across every feature tier.
#[cfg(any(feature = "std", feature = "alloc"))]
pub type DefaultAlloc = std::alloc::Global;

/// The value of [`DefaultAlloc`] in every build tier, usable in `const` items and `const fn`s.
///
/// A type alias to a unit struct cannot be constructed by name in value position, so code that
/// works across all feature tiers uses this constant.
#[cfg(any(feature = "std", feature = "alloc"))]
pub const DEFAULT_ALLOC: DefaultAlloc = std::alloc::Global;

/// The default allocator of every handle in `core`-only builds (with neither `std` nor `alloc`).
///
/// Without a heap this is a zero-sized placeholder whose [`Allocator`] implementation refuses
/// every request with [`AllocError`](core::alloc::AllocError). In builds with `std` or `alloc`,
/// `DefaultAlloc` is a type alias for `std::alloc::Global`. Use [`DEFAULT_ALLOC`] to obtain a
/// value of this type in a `const` or `const fn` across every feature tier.
#[cfg(not(any(feature = "std", feature = "alloc")))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DefaultAlloc;

/// The value of [`DefaultAlloc`] in every build tier, usable in `const` items and `const fn`s.
///
/// In builds with `std` or `alloc`, [`DefaultAlloc`] is a type alias for `std::alloc::Global` and
/// cannot be constructed by name in value position, so code that works across all feature tiers
/// uses this constant.
#[cfg(not(any(feature = "std", feature = "alloc")))]
pub const DEFAULT_ALLOC: DefaultAlloc = DefaultAlloc;

#[cfg(not(any(feature = "std", feature = "alloc")))]
// SAFETY: `allocate` always refuses with `AllocError` and never hands out a memory block, so
// `deallocate` is unreachable under `Allocator`'s safety precondition.
unsafe impl Allocator for DefaultAlloc {
  #[inline]
  fn allocate(
    &self,
    _layout: core::alloc::Layout,
  ) -> Result<core::ptr::NonNull<[u8]>, core::alloc::AllocError> {
    Err(core::alloc::AllocError)
  }

  #[inline]
  unsafe fn deallocate(&self, _ptr: core::ptr::NonNull<u8>, _layout: core::alloc::Layout) {
    unreachable!("DefaultAlloc never allocates memory")
  }
}

/// Whether `A` is the default allocator.
///
/// `TypeId::of` asks for a `'static` type, and most arenas are borrowed, so the question is asked of
/// `A` with its lifetimes erased. `DefaultAlloc` has no lifetime and no parameter, so no other type
/// answers `true`.
///
/// Never compare two callers' allocators this way: `&'a Arena` and `&'b Arena` have one id, and a
/// block of the arena that goes first must not pass for a block of the other.
#[inline(always)]
pub(crate) fn is_default<A: Allocator>() -> bool {
  trait Erased {
    fn id(&self) -> TypeId
    where
      Self: 'static;
  }
  impl<A> Erased for PhantomData<A> {
    #[inline(always)]
    fn id(&self) -> TypeId
    where
      Self: 'static,
    {
      TypeId::of::<A>()
    }
  }
  let marker = PhantomData::<A>;
  // SAFETY: Only the lifetime bound of the trait object changes. The one method behind it reads
  // nothing that a lifetime guards: it answers a constant, in which lifetimes are erased anyway.
  let erased = unsafe { mem::transmute::<&dyn Erased, &(dyn Erased + 'static)>(&marker) };
  erased.id() == TypeId::of::<DefaultAlloc>()
}

/// The layout of a block that vector handles share, where it has memory of its own.
#[cfg(packvec_atomic)]
pub(crate) const fn header_layout<T, A: Allocator>() -> core::alloc::Layout {
  shared::header_layout::<T, A>()
}

/// The spare elements in which a vector always holds that block. `T` has a size.
#[cfg(packvec_atomic)]
pub(crate) const fn header_room<T, A: Allocator>() -> usize {
  shared::header_room::<T, A>()
}

/// The byte arrays used by the inline cursor and raw element storage.
///
/// # Safety
///
/// Both types must be arrays of `u8`. Together with the one-byte tag they
/// must fill the physical handle. The cursor must have the width
/// required to encode every index in the payload.
#[doc(hidden)]
unsafe trait Repr: Send + Sync + 'static {
  type Payload: Send + Sync;
  type Cursor: Copy + Send + Sync + AsRef<[u8]> + AsMut<[u8]>;
  const ZERO_CURSOR: Self::Cursor;
}

/// A type-level byte size for a [`Vec`](crate::Vec) or [`VecMut`](crate::VecMut).
///
/// A positive size is a multiple of the target's word size through [`MAX_HANDLE_BYTES`]
/// and counts all handle bytes, including the cursor. [`typenum::U0`] disables
/// inline elements and uses a four-word handle. The trait is sealed.
/// [`INLINE_CAPACITY`](crate::Vec::INLINE_CAPACITY) also depends on the element type.
#[allow(
  private_bounds,
  reason = "the backing arrays are private to the layout"
)]
pub trait InlineSize: Unsigned + Debug + Repr {
  /// The size in bytes of the handle and its `Option`. A mutable handle holds its allocator beside
  /// these bytes, so with one that has a size it is longer, rounded up to the alignment.
  const HANDLE_BYTES: usize = handle_bytes(Self::USIZE);

  #[doc(hidden)]
  type Mutable<T, A: Allocator>: mutable::Storage<T, Self, A>;

  // The vector as a default-budget one when this budget is `DefaultSize`, and `None` for every
  // other budget. `size!` overrides it for `DefaultSize` alone, with the identity, which
  // type-checks for no other budget. Code generic over the budget reaches the default budget's
  // own methods through it, such as a `split_to` that returns a `Bytes`.
  #[doc(hidden)]
  #[inline]
  fn as_default_vec<T>(vector: &mut crate::Vec<T, Self>) -> Option<&mut crate::Vec<T>> {
    let _ = vector;
    None
  }

  // `as_default_vec` for a mutable buffer.
  #[doc(hidden)]
  #[inline]
  fn as_default_vec_mut<T>(buffer: &mut crate::VecMut<T, Self>) -> Option<&mut crate::VecMut<T>> {
    let _ = buffer;
    None
  }
}

const fn handle_bytes(budget: usize) -> usize {
  if budget == 0 {
    4 * size_of::<usize>()
  } else {
    budget
  }
}

/// Maps an array of `N` bytes to the type-level handle size used by
/// [`VecN`](crate::VecN) and [`VecMutN`](crate::VecMutN).
///
/// Use `where [u8; N]: AssocInlineSize` in code generic over `const N: usize`.
pub trait AssocInlineSize {
  /// The [`InlineSize`] for this byte budget.
  type Size: InlineSize;
}

/// A budget on which the copying constructors take shared storage at any length, so that none of
/// them fails for lack of capacity. The trait is sealed.
///
/// For `S: SharedSize`, [`Vec::copy_from_slice`](crate::Vec::copy_from_slice) and
/// [`Utf8Vec::copy_from_str`](crate::Utf8Vec::copy_from_str) never panic, and
/// [`Vec::try_copy_from_slice`](crate::Vec::try_copy_from_slice) and
/// [`Utf8Vec::try_copy_from_str`](crate::Utf8Vec::try_copy_from_str) never return an error, for
/// lack of capacity. An input that fits the inline capacity is stored inline, and a longer one is
/// copied into shared storage, up to `isize::MAX` elements. No slice of non-zero-sized elements is
/// longer than that. The promise is about capacity alone: a copy past the inline capacity
/// allocates as `std::vec::Vec::to_vec` does, and an allocation failure follows that contract.
///
/// Budgets without `SharedSize` do not provide `copy_from_slice`, `copy_from_slice_in`,
/// `copy_from_str`, or `copy_from_str_in`; use `try_copy_from_slice` / `try_copy_from_str`
/// (which return [`TryPutError`](crate::error::TryPutError) for inputs that do not fit) or
/// `try_inline_from_slice` / `try_inline_from_str` instead. Generic code that builds handles
/// from borrowed input bounds its budget by `SharedSize`, so that a budget without shared storage
/// is a compile error and not a panic.
///
/// ```
/// use packvec::{SharedSize, Utf8Vec};
///
/// fn copy<S: SharedSize>(text: &str) -> Utf8Vec<S> {
///   Utf8Vec::copy_from_str(text)
/// }
/// ```
///
/// A budget of one or two words does not satisfy it. The same function refuses `U8`, which is one
/// word on a 64-bit target and two on a 32-bit one:
///
/// ```compile_fail
/// use packvec::{SharedSize, Utf8Vec, typenum::U8};
///
/// fn copy<S: SharedSize>(text: &str) -> Utf8Vec<S> {
///   Utf8Vec::copy_from_str(text)
/// }
/// let _ = copy::<U8>("a text longer than eight bytes");
/// ```
///
/// # The budgets
///
/// A handle holds an owner from three machine words. The trait is implemented for
/// [`typenum::U0`], whose handle is four words, and for every positive budget of three words or
/// more, through [`MAX_HANDLE_BYTES`]:
///
/// - On a 64-bit target: `U0`, and the multiples of 8 from 24, which include the default budget
///   [`DefaultSize`](crate::DefaultSize).
/// - On a 32-bit target: `U0`, and the multiples of 4 from 12, which include the default budget.
///
/// A one-word handle stores inline only. A two-word handle, 16 bytes on a 64-bit target and 8 on
/// a 32-bit one, also holds a vector, but only one of non-zero-sized elements with at most
/// 2,147,483,647 of them on a 64-bit target or 32,767 on a 32-bit one. It is not covered.
///
/// # Availability
///
/// Shared storage needs `std` or `alloc`, and either pointer-width atomics or the
/// `extra-platforms` feature. Where a build has none of them, the copying constructors store
/// inline only, and no budget implements the trait.
///
/// [`typenum::U0`]: crate::typenum::U0
pub trait SharedSize: InlineSize + class::SharedStorage {}

impl<S: InlineSize + class::SharedStorage> SharedSize for S {}

// Sealed traits that mark the budgets on which a conversion cannot fail, and
// those on which a `LocalVec` has values. `class!` implements them for each
// budget by the class of its handle, and the impls that need a class take its
// trait as a bound.
pub(crate) mod class {
  /// A budget whose `VecMut::freeze` cannot fail, so that its byte buffer
  /// converts into a `Vec` with `From`.
  pub trait InfallibleFreeze {}

  /// A budget whose `VecMut` can grow into a heap window, so that a byte
  /// buffer converts from any slice with `From`.
  #[cfg(any(feature = "std", feature = "alloc"))]
  pub trait Growable {}

  /// A budget whose copying constructors take shared storage at every length: a handle of three
  /// machine words or more, where shared ownership is available. `SharedSize` is its public name.
  pub trait SharedStorage {}

  /// A budget whose handle holds an external window. A `LocalVec` holds
  /// nothing else, so it has values on these budgets alone, and the
  /// integrations that make or describe one are implemented on them.
  #[cfg(all(
    any(feature = "std", feature = "alloc"),
    any(
      feature = "serde",
      feature = "borsh",
      feature = "arbitrary",
      feature = "quickcheck",
      feature = "proptest",
      feature = "schemars",
      feature = "wasm",
      feature = "sqlx"
    )
  ))]
  pub trait External {}
}

// Implements the class traits for a budget by the machine words of its handle,
// which the assertion checks. A one-word payload cannot hold a heap window's
// pointer, so the buffer never grows and `freeze` keeps it inline. Two words
// hold a heap window, which freezes only as a unique vector prefix and only
// with shared ownership. Three or more words freeze any heap window into an
// external descriptor where shared ownership is available. With `alloc` or
// `std` but without shared ownership, `freeze` refuses every heap window. Only
// three or more words hold an external window, which a `LocalVec` needs.
//
// With shared ownership, `copy_from_slice` takes shared storage at any length where `FITS_EXTERNAL`
// holds, so each budget's arm asserts that predicate, or its negation, and only the wide arm
// implements `SharedStorage`, the trait behind `SharedSize`. A two-word handle also holds a vector,
// but under a length limit, so it is not one.
macro_rules! class {
  (one, $size:ty) => {
    const _: () = assert!(<$size as InlineSize>::HANDLE_BYTES == size_of::<usize>());
    const _: () = assert!(!Layout::<u8, $size>::FITS_EXTERNAL);
    impl class::InfallibleFreeze for $size {}
  };
  (two, $size:ty) => {
    const _: () = assert!(<$size as InlineSize>::HANDLE_BYTES == 2 * size_of::<usize>());
    const _: () = assert!(!Layout::<u8, $size>::FITS_EXTERNAL);
    #[cfg(any(feature = "std", feature = "alloc"))]
    impl class::Growable for $size {}
  };
  (wide, $size:ty) => {
    const _: () = assert!(<$size as InlineSize>::HANDLE_BYTES >= 3 * size_of::<usize>());
    #[cfg(packvec_atomic)]
    const _: () = assert!(Layout::<u8, $size>::FITS_EXTERNAL);
    #[cfg(packvec_atomic)]
    impl class::SharedStorage for $size {}
    #[cfg(any(feature = "std", feature = "alloc"))]
    impl class::Growable for $size {}
    #[cfg(all(
      not(packvec_no_atomic),
      any(target_has_atomic = "ptr", feature = "extra-platforms")
    ))]
    impl class::InfallibleFreeze for $size {}
    #[cfg(all(
      any(feature = "std", feature = "alloc"),
      any(
        feature = "serde",
        feature = "borsh",
        feature = "arbitrary",
        feature = "quickcheck",
        feature = "proptest",
        feature = "schemars",
        feature = "wasm",
        feature = "sqlx"
      )
    ))]
    impl class::External for $size {}
  };
}

// Stable Rust cannot subtract metadata from a generic array length. Select the
// concrete arrays generated for the target and verify every supported size.
// Eight bytes are one word on 64-bit targets and two on 32-bit targets, and
// sixteen bytes are two words and four.
//
// The last argument is a cfg that holds where the size is `DefaultSize`: four
// words, sixteen bytes on 32-bit targets and thirty-two on 64-bit ones. Only
// there does its impl of `InlineSize` override the `as_default_*` identities.
macro_rules! size {
  (4, $size:ty, $cursor:literal) => {
    size!(4, $size, $cursor, mutable::Inline<T, $size, A>);
    class!(one, $size);
  };
  (8, $size:ty, $cursor:literal) => {
    size!(8, $size, $cursor, mutable::EightBytes<T, $size, A>);
    #[cfg(target_pointer_width = "64")]
    class!(one, $size);
    #[cfg(target_pointer_width = "32")]
    class!(two, $size);
  };
  (16, $size:ty, $cursor:literal) => {
    size!(16, $size, $cursor, mutable::Spill<T, $size, A>, cfg(target_pointer_width = "32"));
    #[cfg(target_pointer_width = "64")]
    class!(two, $size);
    #[cfg(target_pointer_width = "32")]
    class!(wide, $size);
  };
  (32, $size:ty, $cursor:literal) => {
    size!(32, $size, $cursor, mutable::Spill<T, $size, A>, cfg(target_pointer_width = "64"));
    class!(wide, $size);
  };
  ($bytes:literal, $size:ty, $cursor:literal) => {
    size!($bytes, $size, $cursor, mutable::Spill<T, $size, A>);
    class!(wide, $size);
  };
  ($bytes:literal, $size:ty, $cursor:literal, $mutable:ty) => {
    size!($bytes, $size, $cursor, $mutable, cfg(any()));
  };
  ($bytes:literal, $size:ty, $cursor:literal, $mutable:ty, $default:meta) => {
    // SAFETY: Both fields are byte arrays. verify_size checks their lengths
    // against the cursor encoding and the typenum value for every mapping.
    unsafe impl Repr for $size {
      type Payload = [u8; handle_bytes($bytes) - $cursor - 1];
      type Cursor = [u8; $cursor];
      const ZERO_CURSOR: Self::Cursor = [0; $cursor];
    }
    impl InlineSize for $size {
      type Mutable<T, A: Allocator> = $mutable;

      #[$default]
      #[inline]
      fn as_default_vec<T>(vector: &mut crate::Vec<T, Self>) -> Option<&mut crate::Vec<T>> {
        Some(vector)
      }

      #[$default]
      #[inline]
      fn as_default_vec_mut<T>(
        buffer: &mut crate::VecMut<T, Self>,
      ) -> Option<&mut crate::VecMut<T>> {
        Some(buffer)
      }
    }
    impl AssocInlineSize for [u8; $bytes] {
      type Size = $size;
    }
    const _: () = verify_size::<<[u8; $bytes] as AssocInlineSize>::Size>($bytes);
  };
}
size!(0, typenum::U0, 1, mutable::Spill<T, typenum::U0, A>);
class!(wide, typenum::U0);
include!(concat!(env!("OUT_DIR"), "/sizes.rs"));

#[allow(dead_code, reason = "called from anonymous constants alone")]
const fn verify_size<S: InlineSize>(budget: usize) {
  use crate::{Vec, VecMut};

  let bytes = S::HANDLE_BYTES;
  let payload = size_of::<S::Payload>();
  let cursor = size_of::<S::Cursor>();
  let expected_cursor = if bytes <= 8 {
    0
  } else if bytes <= 128 {
    1
  } else {
    3
  };
  let cursor_limit = match cursor {
    0 => 7,
    1 => 126,
    3 => 32511,
    _ => 0,
  };
  assert!(bytes > 0 && bytes % size_of::<usize>() == 0 && bytes <= MAX_HANDLE_BYTES);
  assert!(S::USIZE == budget);
  assert!(cursor == expected_cursor);
  assert!(cursor < size_of::<usize>());
  assert!(payload + cursor + 1 == bytes);
  assert!(payload <= cursor_limit);
  if Layout::<u8, S>::COMPACT_EXTERNAL {
    assert!(cursor == 1 && payload + 1 < COMPACT_STATIC.get() as usize);
  }
  if Layout::<u8, S>::FITS_EXTERNAL {
    assert!(size_of::<ExternalPrefix>() == 2 * size_of::<usize>());
    if bytes == 3 * size_of::<usize>() {
      assert!(cursor == 1 && payload + 2 == bytes);
    } else {
      assert!(payload >= 3 * size_of::<usize>());
    }
  }
  assert!(Layout::<u8, S>::INLINE_CAPACITY == if budget == 0 { 0 } else { payload });
  assert!(core::mem::offset_of!(Layout<u8, S>, payload) == 0);
  assert!(core::mem::offset_of!(Layout<u8, S>, cursor) == payload);
  assert!(core::mem::offset_of!(Layout<u8, S>, tag) == bytes - 1);
  assert!(align_of::<Vec<u8, S>>() == align_of::<usize>());
  assert!(align_of::<VecMut<u8, S>>() == align_of::<usize>());
  assert!(size_of::<Vec<u8, S>>() == bytes);
  assert!(size_of::<Option<Vec<u8, S>>>() == bytes);
  assert!(size_of::<VecMut<u8, S>>() == bytes);
  assert!(size_of::<Option<VecMut<u8, S>>>() == bytes);
  if !cfg!(any(feature = "std", feature = "alloc")) || budget == size_of::<usize>() {
    assert!(!core::mem::needs_drop::<VecMut<u8, S>>());
  }
}

const TINY_INLINE: u8 = 0x40;
// An external-capable handle of at most 32 bytes uses tags 1..=31 for inline
// endpoints. 0x40 identifies the real static owner. In a three-word handle
// the high length byte shares the tag, so long windows use 0x80..=0xff
// regardless of owner. Tiny inline-only handles have a separate tag encoding.
const COMPACT_STATIC: NonZeroU8 = NonZeroU8::new(0x40).unwrap();
const EXTERNAL: u8 = 0x80;
const TAG_SHIFT: u32 = usize::BITS - 8;

// Both pointers stay typed when written to or read from the payload.
// The next word stores the length. In three-word handles its last byte
// doubles as the tag; the word is little-endian there, even on big-endian targets.
// Recoverable ZST owners use the data word for a provenance-free logical index
// and supply the original aligned pointer themselves.
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct ExternalPrefix {
  data: *const (),
  owner: *const (),
}

#[repr(transparent)]
struct Payload<P> {
  #[cfg(packvec_atomic)]
  bytes: core::cell::UnsafeCell<MaybeUninit<P>>,
  #[cfg(not(packvec_atomic))]
  bytes: MaybeUninit<P>,
}

impl<P> Payload<P> {
  const fn new(bytes: MaybeUninit<P>) -> Self {
    Self {
      #[cfg(packvec_atomic)]
      bytes: core::cell::UnsafeCell::new(bytes),
      #[cfg(not(packvec_atomic))]
      bytes,
    }
  }

  const fn as_ptr(&self) -> *const P {
    #[cfg(packvec_atomic)]
    return self.bytes.get().cast();
    #[cfg(not(packvec_atomic))]
    self.bytes.as_ptr()
  }

  const fn as_mut_ptr(&mut self) -> *mut P {
    ptr::from_mut(self).cast()
  }
}

// SAFETY: Shared writes are confined to the aligned atomic owner word of a
// promotable external descriptor. A handle's tag, window and inline elements
// are immutable through shared references. P is a sealed byte array.
#[cfg(packvec_atomic)]
unsafe impl<P: Sync> Sync for Payload<P> {}
#[cfg(packvec_atomic)]
impl<P: core::panic::RefUnwindSafe> core::panic::RefUnwindSafe for Payload<P> {}

#[repr(C)]
pub struct Layout<T, S: InlineSize> {
  // This zero-sized field aligns the start of the payload. Both byte arrays
  // have alignment one and no padding. Moving MaybeUninit preserves pointer
  // provenance and any uninitialized bytes in a stored T's padding.
  _align: [usize; 0],
  payload: Payload<S::Payload>,
  cursor: S::Cursor,
  tag: NonZeroU8,
  _element: PhantomData<T>,
}

impl<T, S: InlineSize> Layout<T, S> {
  const PAYLOAD_BYTES: usize = size_of::<S::Payload>();
  const TWO_WORD_VEC: bool = cfg!(packvec_atomic) && S::HANDLE_BYTES == 2 * size_of::<usize>();
  const FITS_EXTERNAL: bool = S::HANDLE_BYTES >= 3 * size_of::<usize>();
  const PACKED_LEN: bool = S::HANDLE_BYTES == 3 * size_of::<usize>();
  pub(super) const COMPACT_EXTERNAL: bool = Self::FITS_EXTERNAL && S::HANDLE_BYTES <= 32;
  pub(super) const SPARSE_CLONE: bool = cfg!(packvec_atomic)
    && Self::FITS_EXTERNAL
    && !Self::COMPACT_EXTERNAL
    && S::HANDLE_BYTES <= 128;
  pub(super) const INLINE_CAPACITY: usize = if S::USIZE == 0 {
    0
  } else if size_of::<T>() == 0 {
    Self::PAYLOAD_BYTES
  } else if align_of::<T>() > align_of::<Self>() {
    0
  } else {
    Self::PAYLOAD_BYTES / size_of::<T>()
  };

  pub(crate) const fn empty_inline() -> Self {
    Self {
      _align: [],
      payload: Payload::new(MaybeUninit::uninit()),
      cursor: S::ZERO_CURSOR,
      tag: if size_of::<S::Cursor>() == 0 {
        NonZeroU8::new(TINY_INLINE).unwrap()
      } else {
        NonZeroU8::MIN
      },
      _element: PhantomData,
    }
  }

  // empty_inline's handle, written as one last word. empty_inline writes the
  // cursor and the tag as bytes, and a returned handle whose other paths are
  // built as words then leaves in pieces. Every other word stays
  // uninitialized.
  #[inline(always)]
  pub(super) fn empty_words() -> Self {
    // SAFETY: The empty range has no elements.
    unsafe { Self::inline_words(Self::inline_cursor(0..0), false) }
  }

  // An inline handle with `cursor` and `tag` in its last word. verify_size
  // checks that the cursor is shorter than a word and directly precedes the
  // tag, the handle's last byte, so that word holds both. Its other bytes are
  // payload, written as zero. With `zeroed`, every other word is zero too;
  // otherwise it stays uninitialized.
  //
  // SAFETY: The cursor and tag must come from inline_cursor for a range within
  // the inline capacity. That range must be empty, or `zeroed` must be set
  // and a zero byte pattern must be a valid T for each element in it.
  #[inline(always)]
  unsafe fn inline_words((cursor, tag): (S::Cursor, NonZeroU8), zeroed: bool) -> Self {
    let last = S::HANDLE_BYTES / size_of::<usize>() - 1;
    let mut bytes = [0; size_of::<usize>()];
    let tag_byte = size_of::<usize>() - 1;
    let cursor = cursor.as_ref();
    bytes[tag_byte - cursor.len()..tag_byte].copy_from_slice(cursor);
    bytes[tag_byte] = tag.get();
    let mut layout = MaybeUninit::<Self>::uninit();
    let words = layout.as_mut_ptr().cast::<usize>();
    // SAFETY: verify_size checks that the handle is usize-aligned and a whole
    // number of words.
    unsafe {
      if zeroed {
        for index in 0..last {
          words.add(index).write(0);
        }
      }
      words.add(last).write(usize::from_ne_bytes(bytes));
    }
    // SAFETY: The last word initialized the cursor and a nonzero tag. Any
    // other byte is payload, which may stay uninitialized outside the
    // caller's range, and the caller's range is empty or zeroed.
    unsafe { layout.assume_init() }
  }

  pub(super) fn try_inline(values: &[T]) -> Option<Self>
  where
    T: Copy,
  {
    (values.len() <= Self::INLINE_CAPACITY).then(|| Self::copy_inline(values))
  }

  fn copy_inline(values: &[T]) -> Self
  where
    T: Copy,
  {
    let len = values.len();
    assert!(len <= Self::INLINE_CAPACITY);
    let (cursor, tag) = Self::inline_cursor(0..len);
    let mut layout = Self {
      _align: [],
      payload: Payload::new(MaybeUninit::uninit()),
      cursor,
      tag,
      _element: PhantomData,
    };
    if size_of::<T>() != 0 && len != 0 {
      // SAFETY: The capacity check guarantees alignment and space for len elements.
      // The fresh payload cannot overlap values. T: Copy permits the duplicates.
      unsafe {
        if S::HANDLE_BYTES == size_of::<usize>() {
          copy_tiny(
            values.as_ptr().cast(),
            layout.payload.as_mut_ptr().cast(),
            core::mem::size_of_val(values),
          );
        } else {
          ptr::copy_nonoverlapping(values.as_ptr(), layout.payload.as_mut_ptr().cast(), len);
        }
      }
    }
    layout
  }

  pub(super) const fn is_inline(&self) -> bool {
    Self::inline_tag(self.tag)
  }

  const fn inline_tag(tag: NonZeroU8) -> bool {
    if Self::TWO_WORD_VEC {
      // Tiny inline endpoints set bit 6. A sixteen-byte inline handle
      // has a one-byte endpoint in the range 1 through 15.
      return if size_of::<S::Cursor>() == 0 {
        tag.get() & 0xc0 == TINY_INLINE
      } else {
        tag.get() <= Self::PAYLOAD_BYTES as u8 + 1
      };
    }
    let first_external = if Self::COMPACT_EXTERNAL {
      COMPACT_STATIC.get()
    } else {
      EXTERNAL
    };
    !Self::FITS_EXTERNAL || tag.get() < first_external
  }

  // Inline and compact static descriptors can be copied without an owner.
  #[cfg(packvec_atomic)]
  fn uses_external_owner(&self) -> bool {
    Self::FITS_EXTERNAL && self.tag.get() >= EXTERNAL
  }

  pub(super) fn clone_inline(&self) -> Self {
    assert!(self.is_inline(), "expected inline storage");
    // SAFETY: self is a valid, aligned layout. The inline tag excludes an external
    // owner. Nonempty immutable inline elements entered with a Copy proof;
    // they cannot be replaced while immutable. Refreezing checks Copy again.
    // Reading the MaybeUninit payload as part of Self preserves both
    // pointer provenance and uninitialized bytes, including element padding.
    unsafe { ptr::read(self) }
  }

  #[track_caller]
  pub(super) fn slice_inline(&self, range: Range<usize>) -> Self {
    let current = self.inline_range();
    assert!(
      range.start <= range.end && range.end <= current.len(),
      "slice range out of bounds"
    );
    // The new absolute endpoints stay inside the initialized window. Copy the
    // inline elements with their padding and provenance before changing the cursor.
    let mut layout = self.clone_inline();
    (layout.cursor, layout.tag) =
      Self::inline_cursor(current.start + range.start..current.start + range.end);
    layout
  }

  pub(super) fn truncate_inline(&mut self, len: usize) {
    let current = self.inline_range();
    if len < current.len() {
      // Only the end moves, and it stays within the initialized window.
      (self.cursor, self.tag) = Self::inline_cursor(current.start..current.start + len);
    }
  }

  const fn external_ptr(&self) -> *const ExternalPrefix {
    assert!(!Self::inline_tag(self.tag), "expected external storage");
    self.payload.as_ptr().cast()
  }

  const fn data(&self) -> *const () {
    // SAFETY: This field is initialized in every external descriptor and only
    // changes through &mut. Do not borrow the whole prefix across a promotion.
    unsafe { (*self.external_ptr()).data }
  }

  pub(super) const fn len(&self) -> usize {
    if Self::inline_tag(self.tag) {
      let range = self.inline_range();
      return range.end - range.start;
    }
    #[cfg(packvec_atomic)]
    if Self::TWO_WORD_VEC {
      return self.two_word_len();
    }
    self.external_len()
  }

  #[inline]
  const fn external_len(&self) -> usize {
    assert!(!Self::inline_tag(self.tag), "expected external storage");
    // SAFETY: Every external constructor initializes this entire word. Its
    // address derives from the enclosing handle, as the packed form spans the
    // payload, cursor and tag. It is disjoint from the mutable owner slot.
    let word = unsafe { ptr::from_ref(self).cast::<usize>().add(2).read() };
    if !Self::PACKED_LEN {
      return word;
    }
    let len = usize::from_le(word);
    if self.tag.get() < EXTERNAL {
      len & ((1 << TAG_SHIFT) - 1)
    } else {
      len & (isize::MAX as usize)
    }
  }

  const fn cursor_bytes(&self) -> &[u8] {
    // SAFETY: Sealed Repr guarantees that Cursor is an initialized [u8; N].
    // Borrow exactly its N bytes, including the zero-byte cursor of tiny layouts.
    unsafe {
      core::slice::from_raw_parts(ptr::from_ref(&self.cursor).cast(), size_of::<S::Cursor>())
    }
  }

  const fn inline_range(&self) -> Range<usize> {
    let tag = self.tag.get();
    assert!(Self::inline_tag(self.tag), "expected inline storage");
    // Tiny tags contain both 3-bit cursors. Larger tags encode the high part
    // of end plus one, leaving zero for Option and the top bit for external.
    match self.cursor_bytes() {
      [] => ((tag >> 3) & 7) as usize..(tag & 7) as usize,
      [start] => *start as usize..(tag - 1) as usize,
      [lo, hi, end_low] => {
        u16::from_le_bytes([*lo, *hi]) as usize..u16::from_le_bytes([*end_low, tag - 1]) as usize
      }
      _ => unreachable!(),
    }
  }

  // Callers supply a window within the inline capacity for this size.
  fn inline_cursor(range: Range<usize>) -> (S::Cursor, NonZeroU8) {
    let mut cursor = S::ZERO_CURSOR;
    let tag = match cursor.as_mut() {
      [] => TINY_INLINE | ((range.start as u8) << 3) | range.end as u8,
      [start] => {
        *start = range.start as u8;
        range.end as u8 + 1
      }
      [lo, hi, end_low] => {
        [*lo, *hi] = (range.start as u16).to_le_bytes();
        let [low, high] = (range.end as u16).to_le_bytes();
        *end_low = low;
        high + 1
      }
      _ => unreachable!(),
    };
    (cursor, NonZeroU8::new(tag).unwrap())
  }

  // Empty and zero-sized slices need only a non-null, T-aligned pointer.
  // Nonempty, non-ZST windows lie wholly in the aligned payload initialized by try_inline.
  fn window(payload: NonNull<T>, range: Range<usize>) -> *mut [T] {
    let data = if range.is_empty() || size_of::<T>() == 0 {
      NonNull::dangling().as_ptr()
    } else {
      payload.as_ptr().wrapping_add(range.start)
    };
    ptr::slice_from_raw_parts_mut(data, range.len())
  }

  pub(super) fn as_slice(&self) -> &[T] {
    // SAFETY: window selects initialized elements (or an aligned empty slice) and
    // the shared payload borrow covers the lifetime of the returned slice.
    unsafe { &*Self::window(NonNull::from(&self.payload).cast(), self.inline_range()) }
  }

  #[track_caller]
  pub(super) fn advance(&mut self, count: usize) {
    let range = self.inline_range();
    assert!(count <= range.len(), "advance past end");
    let start = range.start + count;
    match self.cursor.as_mut() {
      [] => {
        self.tag = NonZeroU8::new(TINY_INLINE | ((start as u8) << 3) | range.end as u8).unwrap()
      }
      [cursor] => *cursor = start as u8,
      [lo, hi, _] => [*lo, *hi] = (start as u16).to_le_bytes(),
      _ => unreachable!(),
    }
  }
}

/// Copies up to seven bytes between disjoint ranges.
///
/// # Safety
///
/// Both ranges must be valid for `bytes` bytes, and `bytes` must be at most seven.
#[inline]
unsafe fn copy_tiny(src: *const u8, dst: *mut u8, bytes: usize) {
  debug_assert!(bytes <= 7);
  // The first and last blocks may overlap each other. Each individual copy
  // goes between disjoint allocations and never extends beyond either range.
  unsafe {
    if bytes >= 4 {
      ptr::copy_nonoverlapping(src, dst, 4);
      ptr::copy_nonoverlapping(src.add(bytes - 4), dst.add(bytes - 4), 4);
    } else if bytes >= 2 {
      ptr::copy_nonoverlapping(src, dst, 2);
      ptr::copy_nonoverlapping(src.add(bytes - 2), dst.add(bytes - 2), 2);
    } else if bytes == 1 {
      ptr::copy_nonoverlapping(src, dst, 1);
    }
  }
}

impl<S: InlineSize> Layout<u8, S> {
  // An inline handle of `len` zero bytes, written as words. `len` must be
  // within the inline capacity.
  #[inline(always)]
  fn zeroed_words(len: usize) -> Self {
    assert!(len <= Self::INLINE_CAPACITY);
    // SAFETY: Zero is a valid byte.
    unsafe { Self::inline_words(Self::inline_cursor(0..len), true) }
  }
}

// A bare Layout describes a window. Its enclosing Vec manages the external owner.
impl<T, S: InlineSize> Layout<T, S> {
  const fn set_external_len(&mut self, len: usize, kind: NonZeroU8) {
    assert!(Self::FITS_EXTERNAL);
    let word = if Self::PACKED_LEN {
      // The owner-specific tag is available only when the high byte is free.
      let tag = if len >> TAG_SHIFT == 0 {
        kind.get()
      } else {
        EXTERNAL
      };
      (len | ((tag as usize) << TAG_SHIFT)).to_le()
    } else {
      if Self::COMPACT_EXTERNAL {
        // Initialize the whole final word, including the byte cursor. Compact
        // handles are routinely moved as words, even when their spare bytes
        // have no semantic meaning. The separate length precedes this word.
        let last = S::HANDLE_BYTES / size_of::<usize>() - 1;
        let tag_word = ((kind.get() as usize) << TAG_SHIFT).to_le();
        // SAFETY: The fourth or later word is aligned and disjoint from the
        // other three. Its final address byte receives the nonzero tag.
        unsafe {
          ptr::from_mut(self)
            .cast::<usize>()
            .add(last)
            .write(tag_word)
        };
      } else {
        self.tag = kind;
      }
      len
    };
    // SAFETY: verify_size checks that the third word fits, and the handle
    // is usize-aligned. The packed write initializes the cursor and writes
    // a nonzero high byte into the tag. The wide write is wholly in the payload.
    unsafe { ptr::from_mut(self).cast::<usize>().add(2).write(word) };
  }

  #[cfg(any(test, packvec_atomic))]
  const fn try_external(data: *const T, owner: *const (), len: usize) -> Option<Self> {
    if !Self::FITS_EXTERNAL || len > isize::MAX as usize {
      return None;
    }
    Some(Self::external(
      data,
      owner,
      len,
      NonZeroU8::new(EXTERNAL).unwrap(),
    ))
  }

  #[inline]
  const fn external(data: *const T, owner: *const (), len: usize, kind: NonZeroU8) -> Self {
    assert!(Self::FITS_EXTERNAL);
    let mut layout = Self::empty_inline();
    let prefix = ExternalPrefix {
      data: data.cast(),
      owner,
    };
    // SAFETY: The two-pointer prefix fits the checked external payload.
    unsafe {
      layout
        .payload
        .as_mut_ptr()
        .cast::<ExternalPrefix>()
        .write(prefix)
    };
    layout.set_external_len(len, kind);
    layout
  }
}

#[cfg(test)]
mod tests;
