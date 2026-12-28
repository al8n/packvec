use super::{DEFAULT_ALLOC, DefaultAlloc, InlineSize, Layout};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::block::Memory;
#[cfg(packvec_atomic)]
use crate::error::Refusal;
use crate::{
  Vec, VecMut,
  error::{
    ByteEditError, ConversionError, OutOfBounds, TryPutError, TryReserveError, Utf8FormatError,
  },
  try_checked_range,
};
#[cfg(any(feature = "std", feature = "alloc"))]
use core::mem::ManuallyDrop;
use core::{
  alloc::Allocator,
  marker::PhantomData,
  mem::{self, MaybeUninit},
  num::NonZeroU8,
  ops::{Range, RangeBounds},
  ptr::{self, NonNull},
  slice,
};
#[cfg(any(feature = "std", feature = "alloc"))]
use std::vec::Vec as StdVec;

#[cfg(any(feature = "std", feature = "alloc"))]
mod window;
#[cfg(any(feature = "std", feature = "alloc"))]
pub(crate) use window::OwnedWindow;
#[cfg(packvec_atomic)]
pub(crate) use window::Prefix;
#[cfg(any(feature = "std", feature = "alloc"))]
pub(crate) use window::Window;
#[cfg(any(feature = "std", feature = "alloc"))]
use window::{Refused, WindowBlock};

// The pointer occupies a whole, aligned word in the payload. Its provenance
// never overlaps the tag. The one-word handle therefore stays inline-only.
#[cfg(any(feature = "std", feature = "alloc"))]
const HEAP: NonZeroU8 = NonZeroU8::MAX;
// An empty immutable handle can exist for arbitrary T, including types that
// require destruction. Its mutable form begins without writable inline slots.
const EMPTY_WITHOUT_COPY: NonZeroU8 = NonZeroU8::new(0xfe).unwrap();

/// A mutable handle: `S` bytes, and its allocator beside them.
///
/// `A` is a parameter of its own because an `impl` cannot name one that occurs only inside the
/// projection to `B`.
#[repr(transparent)]
pub struct Mutable<T, S, A, B> {
  storage: B,
  marker: PhantomData<(T, S, A)>,
}

/// What a handle that owns its storage alone becomes a buffer from: the block with the window over all of
/// that storage, their allocator, and the range that stays visible, if that is not all of it.
///
/// It is made with nothing left that can fail, and goes into `VecMut::from_thaw` at once.
#[cfg(packvec_atomic)]
pub(crate) struct Thaw<T, A: Allocator> {
  block: NonNull<WindowBlock<T, A>>,
  alloc: A,
  part: Option<Range<usize>>,
}

#[cfg(packvec_atomic)]
impl<T, A: Allocator> Thaw<T, A> {
  /// Writes `window` into its block. Whoever makes this returns it through memory, so the window goes to
  /// its place here: returned beside the block's address, its words are stored in other pairs than the
  /// caller then loads.
  ///
  /// # Safety
  ///
  /// `memory` is fresh, for a block, and from the window's allocator.
  #[inline(always)]
  pub(crate) unsafe fn new(
    memory: NonNull<u8>,
    window: OwnedWindow<T, A>,
    range: Range<usize>,
  ) -> Self {
    let (window, alloc) = window.into_parts();
    let part = (range != (0..window.len())).then_some(range);
    // SAFETY: The caller's.
    let block = unsafe { WindowBlock::fill(memory, window) };
    Self { block, alloc, part }
  }
}

/// How a budget stores its layout and its allocator.
///
/// Code outside the crate can reach the trait through `InlineSize::Mutable`, and `parts_mut` lends
/// the allocator, whose change would lose the blocks it made. So nothing public returns a storage or
/// a reference to one, and nothing safe outside the crate makes one.
pub trait Storage<T, S: InlineSize, A: Allocator>: Sized {
  /// An empty buffer, all but its allocator. Of an allocator without a size nothing is missing.
  const EMPTY: MaybeUninit<Self>;
  fn new(layout: Layout<T, S>, alloc: A) -> Self;
  fn layout(&self) -> &Layout<T, S>;
  fn allocator(&self) -> &A;
  fn parts_mut(&mut self) -> (&mut Layout<T, S>, &mut A);
  fn into_parts(self) -> (Layout<T, S>, A);
}

macro_rules! storage {
  ($storage:ident, |$this:ident| $parts:expr) => {
    impl<T, S: InlineSize, A: Allocator> Storage<T, S, A> for $storage<T, S, A> {
      const EMPTY: MaybeUninit<Self> = {
        let mut storage = MaybeUninit::<Self>::uninit();
        // SAFETY: A field of the local value, which may be uninitialized.
        unsafe { (&raw mut (*storage.as_mut_ptr()).layout).write(Layout::empty_inline()) };
        storage
      };

      #[inline(always)]
      fn new(layout: Layout<T, S>, alloc: A) -> Self {
        Self { layout, alloc }
      }
      #[inline(always)]
      fn layout(&self) -> &Layout<T, S> {
        &self.layout
      }
      #[inline(always)]
      fn allocator(&self) -> &A {
        &self.alloc
      }
      #[inline(always)]
      fn parts_mut(&mut self) -> (&mut Layout<T, S>, &mut A) {
        (&mut self.layout, &mut self.alloc)
      }
      #[inline(always)]
      fn into_parts(self) -> (Layout<T, S>, A) {
        let $this = self;
        $parts
      }
    }
  };
}

/// The storage of a one-word budget, and of every budget without an allocator. It has no destructor
/// of its own.
pub struct Inline<T, S: InlineSize, A: Allocator> {
  layout: Layout<T, S>,
  alloc: A,
}

storage!(Inline, |this| (this.layout, this.alloc));

/// The storage of a budget that can hold a window.
#[cfg(any(feature = "std", feature = "alloc"))]
pub struct Spill<T, S: InlineSize, A: Allocator> {
  layout: Layout<T, S>,
  alloc: A,
}

#[cfg(any(feature = "std", feature = "alloc"))]
storage!(Spill, |this| {
  let this = ManuallyDrop::new(this);
  // SAFETY: Both fields move out once, and the destructor does not run.
  unsafe { (ptr::read(&this.layout), ptr::read(&this.alloc)) }
});

#[cfg(any(feature = "std", feature = "alloc"))]
impl<T, S: InlineSize, A: Allocator> Drop for Spill<T, S, A> {
  fn drop(&mut self) {
    if let Some(block) = self.layout.block_ptr::<A>() {
      // SAFETY: The block and its window are this handle's alone, and `alloc` is the allocator beside
      // them. It is dropped after this returns or unwinds.
      unsafe { WindowBlock::free(block, &self.alloc) };
    }
  }
}

#[cfg(not(any(feature = "std", feature = "alloc")))]
pub type Spill<T, S, A> = Inline<T, S, A>;
#[cfg(target_pointer_width = "64")]
pub type EightBytes<T, S, A> = Inline<T, S, A>;
#[cfg(target_pointer_width = "32")]
pub type EightBytes<T, S, A> = Spill<T, S, A>;

// Seal the element parameter too: Rust's orphan rules would otherwise allow
// downstream impls of WritableSize<LocalNonCopy> for a foreign positive size.
mod writable {
  pub trait Sealed<T> {}
  impl<T> Sealed<T> for typenum::U0 {}
  impl<T: Copy, U, B> Sealed<T> for typenum::UInt<U, B> {}
}

/// A budget that can construct a fresh mutable buffer for `T`.
///
/// Every positive budget implements this trait for `T: Copy`. The zero budget
/// accepts every element type. Use this bound on code generic over the budget
/// that calls `VecMut::new`, `VecMut::with_capacity`, or `VecMut::freeze`.
///
/// ```compile_fail
/// use packvec::{WritableSize, typenum::U24};
/// struct Element(String);
/// impl WritableSize<Element> for U24 {}
/// ```
///
/// A concrete mutable handle can be coerced to a wider element type. Freezing
/// into inline storage checks that the element type is still `Copy` after
/// that coercion.
///
/// ```compile_fail
/// use core::marker::PhantomData;
/// use packvec::VecMut;
/// struct Element<F>(u8, PhantomData<F>);
/// impl Copy for Element<fn(&())> {}
/// impl Clone for Element<fn(&())> { fn clone(&self) -> Self { *self } }
/// let value = Element::<fn(&())>(1, PhantomData);
/// let original = VecMut::<_>::try_inline_from_slice(&[value]).unwrap();
/// let widened: VecMut<Element<fn(&'static ())>> = original;
/// let _ = widened.freeze();
/// ```
pub trait WritableSize<T>: InlineSize + writable::Sealed<T> {}
impl<T, S: InlineSize + writable::Sealed<T>> WritableSize<T> for S {}

impl<T, S: InlineSize> Layout<T, S> {
  #[cfg(any(feature = "std", feature = "alloc"))]
  const FITS_WINDOW: bool = Self::PAYLOAD_BYTES >= size_of::<NonNull<()>>();

  // `A` is the allocator beside this layout.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[inline(always)]
  fn block_ptr<A: Allocator>(&self) -> Option<NonNull<WindowBlock<T, A>>> {
    if Self::FITS_WINDOW && self.tag == HEAP {
      // SAFETY: `heap` alone writes the heap tag, with a full pointer. Layout's
      // payload starts at the word-aligned handle address.
      Some(unsafe {
        self
          .payload
          .as_ptr()
          .cast::<NonNull<WindowBlock<T, A>>>()
          .read()
      })
    } else {
      None
    }
  }

  // The heap handle, written as whole words. Word 0 is the block pointer and the
  // last word holds only the tag. On a handle of at most 32 bytes every word
  // between is zero, so each sixteen-byte half that a move of the handle
  // reloads is covered by these stores. A tag written as a byte would leave
  // the last word in pieces. Nothing reads the cursor of a heap handle.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[inline(always)]
  fn heap<A: Allocator>(block: NonNull<WindowBlock<T, A>>) -> Self {
    assert!(Self::FITS_WINDOW);
    let last = S::HANDLE_BYTES / size_of::<usize>() - 1;
    let mut layout = MaybeUninit::<Self>::uninit();
    let words = layout.as_mut_ptr().cast::<usize>();
    // SAFETY: verify_size checks that the handle is usize-aligned and a whole
    // number of words. FITS_WINDOW puts the typed pointer in the payload's
    // first word, and a handle with room for it has at least two words, so
    // the last word is another one. The last word, little-endian as in
    // set_external_len, ends in the tag byte.
    unsafe {
      words.cast::<NonNull<WindowBlock<T, A>>>().write(block);
      if S::HANDLE_BYTES <= 32 {
        for index in 1..last {
          words.add(index).write(0);
        }
      }
      words
        .add(last)
        .write(((HEAP.get() as usize) << super::TAG_SHIFT).to_le());
    }
    // SAFETY: The last word initialized the cursor, which precedes the tag
    // within that word (verify_size), and a nonzero tag. Any other byte is
    // payload, which may stay uninitialized.
    unsafe { layout.assume_init() }
  }

  // The word that holds the block's pointer.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[inline(always)]
  fn block_mut<A: Allocator>(&mut self) -> Option<&mut NonNull<WindowBlock<T, A>>> {
    if Self::FITS_WINDOW && self.tag == HEAP {
      // SAFETY: As in block_ptr. The word is aligned, holds a pointer, and is borrowed with the
      // handle.
      Some(unsafe {
        &mut *self
          .payload
          .as_mut_ptr()
          .cast::<NonNull<WindowBlock<T, A>>>()
      })
    } else {
      None
    }
  }

  fn writable_range(&self) -> Range<usize> {
    if self.tag == EMPTY_WITHOUT_COPY {
      0..0
    } else {
      self.inline_range()
    }
  }

  fn inline_limit(&self) -> usize {
    if self.tag == EMPTY_WITHOUT_COPY {
      0
    } else {
      Self::INLINE_CAPACITY
    }
  }

  fn inline_ptr(&mut self, index: usize) -> *mut T {
    if Self::INLINE_CAPACITY == 0 || size_of::<T>() == 0 {
      NonNull::dangling().as_ptr()
    } else {
      self.payload.as_mut_ptr().cast::<T>().wrapping_add(index)
    }
  }

  fn set_range(&mut self, range: Range<usize>) {
    (self.cursor, self.tag) = Self::inline_cursor(range);
  }

  fn move_inline(&mut self, src: usize, dst: usize, len: usize) {
    if src != dst && len != 0 {
      let base = self.inline_ptr(0);
      // SAFETY: Both ranges are inside the payload. Transfer the initialized
      // elements, including across overlapping ranges; only dst stays visible.
      unsafe { ptr::copy(base.add(src), base.add(dst), len) };
    }
    self.set_range(dst..dst + len);
  }
}

impl<T, S: InlineSize> VecMut<T, S> {
  /// The maximum number of inline elements, as in [`Vec::INLINE_CAPACITY`].
  pub const INLINE_CAPACITY: usize = Vec::<T, S>::INLINE_CAPACITY;

  // Whether `reserve` can grow this buffer past its inline storage into a heap
  // window: with an allocator, on a budget whose payload holds the window's
  // pointer. Otherwise the buffer is bounded by its inline storage, and
  // `reserve` past it panics.
  #[cfg(any(feature = "std", feature = "alloc"))]
  pub(crate) const GROWS: bool = Layout::<T, S>::FITS_WINDOW;
  #[cfg(not(any(feature = "std", feature = "alloc")))]
  pub(crate) const GROWS: bool = false;

  const fn blank() -> Self {
    Self {
      // SAFETY: `EMPTY` leaves out the allocator alone, and the default one has no bytes.
      storage: unsafe {
        <S::Mutable<T, DefaultAlloc> as Storage<T, S, DefaultAlloc>>::EMPTY.assume_init()
      },
      marker: PhantomData,
    }
  }

  /// Creates an allocation-free, empty buffer. Positive budgets start with
  /// inline capacity and require `Copy` elements. A zero budget accepts any T.
  pub const fn new() -> Self
  where
    S: WritableSize<T>,
  {
    Self::blank()
  }

  /// Creates an empty buffer with space for at least `capacity` elements.
  ///
  /// # Panics
  ///
  /// Panics if the requested capacity cannot be represented. Without an
  /// allocator, or with a one-word budget, only the inline capacity is available.
  /// [`Self::try_with_capacity`] returns an error instead, allocation failure included.
  #[inline]
  #[track_caller]
  pub fn with_capacity(capacity: usize) -> Self
  where
    S: WritableSize<T>,
  {
    Self::with_capacity_in(capacity, DEFAULT_ALLOC)
  }

  /// Creates an empty buffer with space for at least `capacity` elements, or
  /// returns an error where [`Self::with_capacity`] panics or the allocation fails.
  #[inline]
  pub fn try_with_capacity(capacity: usize) -> Result<Self, TryReserveError>
  where
    S: WritableSize<T>,
  {
    Self::try_with_capacity_in(capacity, DEFAULT_ALLOC)
  }

  /// Copies `values` inline, returning `None` for any slice that would need the heap.
  ///
  /// Returns `None` if `values.len()` exceeds [`Self::INLINE_CAPACITY`]. Use
  /// [`Self::try_copy_from_slice`] to allocate on the heap when the buffer can grow.
  pub fn try_inline_from_slice(values: &[T]) -> Option<Self>
  where
    T: Copy,
  {
    Layout::try_inline(values).map(|layout| Self::wrap(layout, DEFAULT_ALLOC))
  }

  /// Copies `values` into a new buffer: inline when they fit, and otherwise
  /// into a heap window where the buffer can grow. It allocates as
  /// [`Self::try_with_capacity`] does and copies as
  /// [`Self::try_extend_from_slice`] does. [`Self::try_inline_from_slice`] copies
  /// inline only.
  ///
  /// # Errors
  ///
  /// Returns [`TryReserveError::Bounded`] when `values` exceed the inline
  /// capacity of a buffer that cannot grow: with a one-word budget, or without
  /// `alloc` and `std`. Its `requested` is their length and its `available`
  /// the inline capacity. Returns [`TryReserveError::AllocError`] when the
  /// allocator refuses the memory.
  #[inline]
  pub fn try_copy_from_slice(values: &[T]) -> Result<Self, TryReserveError>
  where
    T: Copy,
    S: WritableSize<T>,
  {
    Self::try_copy_from_slice_in(values, DEFAULT_ALLOC)
  }
}

impl<T, S: InlineSize, A: Allocator> VecMut<T, S, A> {
  #[inline(always)]
  fn wrap(layout: Layout<T, S>, alloc: A) -> Self {
    Self {
      storage: S::Mutable::new(layout, alloc),
      marker: PhantomData,
    }
  }

  fn unproven_empty_in(alloc: A) -> Self {
    let mut layout = Layout::empty_inline();
    layout.tag = EMPTY_WITHOUT_COPY;
    Self::wrap(layout, alloc)
  }

  pub(crate) fn from_inline_layout(layout: Layout<T, S>, alloc: A) -> Self {
    if layout.len() == 0 {
      return Self::unproven_empty_in(alloc);
    }
    // This is an ownership transfer. Construction-time Copy may no longer
    // hold for the current T after covariance; refreezing checks it anew.
    Self::wrap(layout, alloc)
  }

  // An empty buffer in `alloc`, with inline capacity only when this one has it, so that a copy of
  // this buffer writes inline elements only under the Copy proof that gave this buffer its own.
  fn empty_like_in(&self, alloc: A) -> Self {
    #[cfg(any(feature = "std", feature = "alloc"))]
    if self.window().is_some() {
      return Self::unproven_empty_in(alloc);
    }
    if self.storage.layout().tag == EMPTY_WITHOUT_COPY {
      Self::unproven_empty_in(alloc)
    } else {
      Self::wrap(Layout::empty_inline(), alloc)
    }
  }

  // The handle of a block. `alloc` is the allocator that made it, and belongs beside its window.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[inline(always)]
  fn from_block(block: NonNull<WindowBlock<T, A>>, alloc: A) -> Self {
    Self::wrap(Layout::heap(block), alloc)
  }

  // Refused memory ends the process, as in std.
  #[cfg(any(feature = "std", feature = "alloc"))]
  pub(crate) fn from_owned(window: OwnedWindow<T, A>) -> Self {
    let memory = match WindowBlock::<T, A>::reserve(window.allocator()) {
      Ok(memory) => memory.into_ptr(),
      Err(refused) => refused.end(),
    };
    let (window, alloc) = window.into_parts();
    // SAFETY: Fresh memory for a block.
    let block = unsafe { WindowBlock::fill(memory, window) };
    Self::from_block(block, alloc)
  }

  // The buffer of a thawed handle. The whole of it owns the elements before any hidden one is
  // dropped, so a destructor that unwinds leaves nothing behind.
  #[cfg(packvec_atomic)]
  pub(crate) fn from_thaw(thaw: Thaw<T, A>) -> Self {
    let Thaw { block, alloc, part } = thaw;
    // A buffer that is narrowed below gives its address to a call. The usual one stays in registers.
    let Some(range) = part else {
      return Self::from_block(block, alloc);
    };
    let mut buffer = Self::from_block(block, alloc);
    buffer.truncate(range.end);
    buffer.advance(range.start);
    buffer
  }

  // This buffer's window, out of its block, or the buffer back when it is inline.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[inline(always)]
  fn into_window(self) -> Result<OwnedWindow<T, A>, Self> {
    let Some(block) = self.storage.layout().block_ptr::<A>() else {
      return Err(self);
    };
    let (_, alloc) = self.storage.into_parts();
    // SAFETY: The handle, which owned the block alone, is gone, and `alloc` was beside the window.
    Ok(unsafe { WindowBlock::take(block, alloc) })
  }

  #[inline(always)]
  fn layout_mut(&mut self) -> &mut Layout<T, S> {
    self.storage.parts_mut().0
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  #[inline(always)]
  fn window(&self) -> Option<&Window<T, A>> {
    let block = self.storage.layout().block_ptr::<A>()?;
    // SAFETY: A handle's own block holds a window, and lives as long as the handle.
    Some(unsafe { block.cast::<Window<T, A>>().as_ref() })
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  #[inline(always)]
  fn window_mut(&mut self) -> Option<&mut Window<T, A>> {
    self.heap_mut().map(|(window, _)| window)
  }

  // The window, with the allocator beside it.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[inline(always)]
  fn heap_mut(&mut self) -> Option<(&mut Window<T, A>, &A)> {
    let (layout, alloc) = self.storage.parts_mut();
    let block = layout.block_ptr::<A>()?;
    // SAFETY: A handle's own block holds a window, which this handle alone reaches.
    Some((unsafe { block.cast::<Window<T, A>>().as_mut() }, &*alloc))
  }

  // The pointer covers the whole writable view, even when its initialized
  // length is zero. In particular it is never derived from a shorter slice.
  fn writable_parts(&mut self) -> (*mut T, usize, usize) {
    #[cfg(any(feature = "std", feature = "alloc"))]
    if let Some(window) = self.window_mut() {
      return (window.data_ptr(), window.len(), window.capacity());
    }
    let layout = self.layout_mut();
    let range = layout.writable_range();
    let capacity = layout.inline_limit() - range.start;
    (layout.inline_ptr(range.start), range.len(), capacity)
  }

  /// Creates an empty buffer in `alloc` without allocating. Positive budgets start with inline
  /// capacity and require `Copy` elements. A zero budget accepts any `T`.
  ///
  /// Name the allocator's type, or let it be inferred. Explicit arguments apply the defaults, so
  /// `VecMut::<u8>::new_in(&arena)` asks for the default allocator and does not compile, as
  /// `std::vec::Vec::<u8>::new_in(&arena)` does not:
  ///
  /// ```
  /// use core::alloc::Allocator;
  /// use packvec::{BytesMut, DefaultSize, VecMut};
  ///
  /// fn buffers<A: Allocator>(arena: &A) -> (BytesMut<&A>, VecMut<u16, DefaultSize, &A>) {
  ///   (BytesMut::new_in(arena), VecMut::<u16, DefaultSize, _>::new_in(arena))
  /// }
  /// ```
  #[inline]
  pub fn new_in(alloc: A) -> Self
  where
    S: WritableSize<T>,
  {
    Self::wrap(Layout::empty_inline(), alloc)
  }

  /// Creates an empty buffer in `alloc` with space for at least `capacity` elements.
  ///
  /// # Panics
  ///
  /// Panics where [`Self::with_capacity`] does. [`Self::try_with_capacity_in`] returns an error
  /// instead, allocation failure included.
  #[track_caller]
  pub fn with_capacity_in(capacity: usize, alloc: A) -> Self
  where
    S: WritableSize<T>,
  {
    // The arms of reserve on a new buffer. Each one ends in the handle's
    // words, and no arm returns a handle from a call, which would make the
    // result a temporary in memory for every arm.
    if capacity <= Layout::<T, S>::INLINE_CAPACITY {
      return Self::wrap(Layout::empty_words(), alloc);
    }
    #[cfg(any(feature = "std", feature = "alloc"))]
    if Layout::<T, S>::FITS_WINDOW {
      // Out of line as the twin's allocator is, so that both forms cost the
      // same, and ending at the first refusal, where the twin errs.
      let block = window_with_capacity(&alloc, capacity);
      return Self::from_block(block, alloc);
    }
    capacity_refused()
  }

  /// Creates an empty buffer in `alloc` with space for at least `capacity` elements, or returns an
  /// error where [`Self::with_capacity_in`] panics or the allocation fails.
  ///
  /// The error drops `alloc`. To keep an arena, pass `&arena`.
  pub fn try_with_capacity_in(capacity: usize, alloc: A) -> Result<Self, TryReserveError>
  where
    S: WritableSize<T>,
  {
    // The arms of with_capacity_in, each returning the result itself.
    if capacity <= Layout::<T, S>::INLINE_CAPACITY {
      return Ok(Self::wrap(Layout::empty_words(), alloc));
    }
    #[cfg(any(feature = "std", feature = "alloc"))]
    if Layout::<T, S>::FITS_WINDOW {
      return match try_window_with_capacity(&alloc, capacity) {
        Some(block) => Ok(Self::from_block(block, alloc)),
        None => Err(window::exact_error::<T>(capacity)),
      };
    }
    Err(TryReserveError::Bounded(TryPutError::new(
      capacity,
      Layout::<T, S>::INLINE_CAPACITY,
    )))
  }

  /// Copies `values` into a new buffer in `alloc`, as [`Self::try_copy_from_slice`] does with the
  /// default allocator.
  ///
  /// # Errors
  ///
  /// Returns the errors of [`Self::try_copy_from_slice`].
  ///
  /// The error drops `alloc`. To keep an arena, pass `&arena`.
  pub fn try_copy_from_slice_in(values: &[T], alloc: A) -> Result<Self, TryReserveError>
  where
    T: Copy,
    S: WritableSize<T>,
  {
    let mut buffer = Self::try_with_capacity_in(values.len(), alloc)?;
    buffer.try_extend_from_slice(values)?;
    Ok(buffer)
  }

  // Copies `values` into a buffer in `alloc`: inline where they fit, and otherwise into one of
  // exactly their length. Refused memory ends the process, and a budget that can hold neither panics.
  pub(crate) fn copy_in(values: &[T], alloc: A) -> Self
  where
    T: Copy,
  {
    if let Some(layout) = Layout::try_inline(values) {
      return Self::wrap(layout, alloc);
    }
    #[cfg(any(feature = "std", feature = "alloc"))]
    if Layout::<T, S>::FITS_WINDOW {
      let len = values.len();
      // SAFETY: The closure copies `len` elements into a new buffer with room for them.
      let made = unsafe {
        WindowBlock::make(&alloc, len, len, |data| {
          ptr::copy_nonoverlapping(values.as_ptr(), data, len)
        })
      };
      return match made {
        Ok(block) => Self::from_block(block, alloc),
        Err(refused) => refused.end(),
      };
    }
    capacity_refused()
  }

  /// Borrows this buffer's allocator, which makes its next heap storage.
  ///
  /// After a split it may be a clone of the one the buffer was made in. A half that is left alone
  /// still grows through the allocator that made the storage which it holds, and
  /// `into_vec` returns that one and drops this.
  #[inline]
  pub fn allocator(&self) -> &A {
    self.storage.allocator()
  }

  /// Borrows the remaining elements.
  pub fn as_slice(&self) -> &[T] {
    #[cfg(any(feature = "std", feature = "alloc"))]
    if let Some(window) = self.window() {
      return window.as_slice();
    }
    let layout = self.storage.layout();
    if layout.tag == EMPTY_WITHOUT_COPY {
      return &[];
    }
    layout.as_slice()
  }

  /// Mutably borrows the remaining elements.
  pub fn as_mut_slice(&mut self) -> &mut [T] {
    let (data, len, _) = self.writable_parts();
    // SAFETY: The first len slots are initialized and exclusive to this handle.
    unsafe { slice::from_raw_parts_mut(data, len) }
  }

  /// Returns the number of initialized elements in this view.
  pub fn len(&self) -> usize {
    #[cfg(any(feature = "std", feature = "alloc"))]
    if let Some(window) = self.window() {
      return window.len();
    }
    self.storage.layout().writable_range().len()
  }

  /// Returns whether the current view is empty.
  pub fn is_empty(&self) -> bool {
    self.len() == 0
  }

  /// Returns the number of elements this view can hold without reclaiming or growing.
  pub fn capacity(&self) -> usize {
    #[cfg(any(feature = "std", feature = "alloc"))]
    if let Some(window) = self.window() {
      return window.capacity();
    }
    let layout = self.storage.layout();
    layout.inline_limit() - layout.writable_range().start
  }

  // The room of a buffer that cannot grow: its inline storage less its length. It counts the
  // room before the cursor, which `try_reclaim` recovers by moving the elements to the front, so
  // `reserve` makes room for this many elements without growing. A heap window, which only a
  // buffer that grows has, counts its spare capacity.
  pub(crate) fn bounded_room(&self) -> usize {
    #[cfg(any(feature = "std", feature = "alloc"))]
    if let Some(window) = self.window() {
      return window.capacity() - window.len();
    }
    let layout = self.storage.layout();
    layout.inline_limit() - layout.writable_range().len()
  }

  // Whether the storage is this handle's own inline payload, rather than a heap window, which
  // can share its allocation with the windows split from it.
  #[cfg(any(packvec_atomic, all(feature = "pyo3", feature = "std")))]
  pub(crate) fn is_inline(&self) -> bool {
    #[cfg(any(feature = "std", feature = "alloc"))]
    {
      self.window().is_none()
    }
    #[cfg(not(any(feature = "std", feature = "alloc")))]
    {
      true
    }
  }

  #[cfg(feature = "wasm")]
  #[inline]
  pub(crate) fn is_inline_storage(&self) -> bool {
    #[cfg(any(feature = "std", feature = "alloc"))]
    {
      self.window().is_none()
    }
    #[cfg(not(any(feature = "std", feature = "alloc")))]
    {
      true
    }
  }

  /// Skips the first `count` elements in constant time. Heap storage keeps
  /// skipped elements until their prefix is reclaimed or the view drops.
  ///
  /// # Panics
  ///
  /// Panics if `count` exceeds the current length. [`Self::try_advance`]
  /// returns an error instead.
  #[track_caller]
  pub fn advance(&mut self, count: usize) {
    #[cfg(any(feature = "std", feature = "alloc"))]
    if let Some(window) = self.window_mut() {
      return window.advance(count);
    }
    if count != 0 {
      assert!(count <= self.len(), "advance past end");
      self.layout_mut().advance(count);
    }
  }

  /// Skips the first `count` elements, or returns an error where
  /// [`Self::advance`] panics.
  pub fn try_advance(&mut self, count: usize) -> Result<(), OutOfBounds> {
    // The storage is tested first, as advance tests it, and each arm prechecks
    // the length its own assert reads. A check before the dispatch stays a
    // second compare in every arm.
    #[cfg(any(feature = "std", feature = "alloc"))]
    if let Some(window) = self.window_mut() {
      let len = window.len();
      if count > len {
        return Err(OutOfBounds::new(count, len));
      }
      window.advance(count);
      return Ok(());
    }
    let len = self.len();
    if count > len {
      return Err(OutOfBounds::new(count, len));
    }
    if count != 0 {
      self.layout_mut().advance(count);
    }
    Ok(())
  }

  /// Shortens the initialized view to at most `len` elements and drops its tail.
  pub fn truncate(&mut self, len: usize) {
    #[cfg(any(feature = "std", feature = "alloc"))]
    if let Some(window) = self.window_mut() {
      return window.truncate(len);
    }
    let layout = self.layout_mut();
    let range = layout.writable_range();
    if len < range.len() {
      layout.set_range(range.start..range.start + len);
    }
  }

  /// Drops the current elements while preserving the view's capacity.
  pub fn clear(&mut self) {
    self.truncate(0);
  }

  /// Returns the uninitialized tail exclusively owned by this handle.
  pub fn spare_capacity_mut(&mut self) -> &mut [MaybeUninit<T>] {
    let (data, len, capacity) = self.writable_parts();
    // SAFETY: The remaining slots are writable and outside our initialized range.
    unsafe { slice::from_raw_parts_mut(data.add(len).cast(), capacity - len) }
  }

  /// Sets the length without initializing or dropping elements.
  ///
  /// # Safety
  ///
  /// `len` must be at most [`Self::capacity`]. Every newly exposed slot must
  /// already contain a valid T. Shortening the view leaks the removed elements
  /// unless the caller has moved or dropped them.
  pub unsafe fn set_len(&mut self, len: usize) {
    assert!(len <= self.capacity(), "length exceeds capacity");
    #[cfg(any(feature = "std", feature = "alloc"))]
    if let Some(window) = self.window_mut() {
      // SAFETY: The length and initialization preconditions are as above.
      return unsafe { window.set_len(len) };
    }
    let layout = self.layout_mut();
    if layout.tag != EMPTY_WITHOUT_COPY {
      let start = layout.inline_range().start;
      layout.set_range(start..start + len);
    }
  }

  /// Makes room for `additional` elements using existing storage, returning
  /// false if an allocation would be required. May move the current elements.
  #[must_use]
  pub fn try_reclaim(&mut self, additional: usize) -> bool {
    #[cfg(any(feature = "std", feature = "alloc"))]
    if let Some((window, alloc)) = self.heap_mut() {
      return window.try_reclaim(additional, alloc);
    }
    let layout = self.layout_mut();
    let range = layout.writable_range();
    let limit = layout.inline_limit();
    if additional <= limit - range.end {
      return true;
    }
    if additional > limit - range.len() {
      return false;
    }
    layout.move_inline(range.start, 0, range.len());
    true
  }

  /// Ensures space for `additional` elements after the current length.
  ///
  /// # Panics
  ///
  /// Panics when the length would pass the most elements an allocation can hold, or when a
  /// bounded buffer cannot fit the request. Growth doubles the capacity but stops at that limit,
  /// so a length that fits never overflows. [`Self::try_reserve`] returns an error instead,
  /// allocation failure included.
  #[inline]
  #[track_caller]
  pub fn reserve(&mut self, additional: usize) {
    if self.has_room(additional) {
      return;
    }
    self.reserve_slow(additional);
  }

  // The room test of reserve and try_reserve: their own postcondition. Spare
  // capacity is capacity minus length on every storage, and both reclaim
  // paths return at once when this holds, so a call that passes it would
  // have changed nothing.
  #[inline(always)]
  fn has_room(&self, additional: usize) -> bool {
    additional <= self.capacity() - self.len()
  }

  #[cold]
  #[inline(never)]
  #[track_caller]
  fn reserve_slow(&mut self, additional: usize) {
    #[cfg(any(feature = "std", feature = "alloc"))]
    if let Some((window, alloc)) = self.heap_mut() {
      // SAFETY: `alloc` is the allocator beside the window.
      return unsafe { window.reserve(additional, alloc) };
    }
    if self.try_reclaim(additional) {
      return;
    }
    #[cfg(any(feature = "std", feature = "alloc"))]
    if Layout::<T, S>::FITS_WINDOW {
      if let Err(refused) = self.spill(additional) {
        refused.end();
      }
      return;
    }
    capacity_refused()
  }

  /// Ensures space for `additional` elements after the current length, or
  /// returns an error where [`Self::reserve`] panics or the allocation fails.
  #[inline]
  pub fn try_reserve(&mut self, additional: usize) -> Result<(), TryReserveError> {
    if self.has_room(additional) {
      return Ok(());
    }
    self.try_reserve_slow(additional)
  }

  #[cold]
  #[inline(never)]
  fn try_reserve_slow(&mut self, additional: usize) -> Result<(), TryReserveError> {
    #[cfg(any(feature = "std", feature = "alloc"))]
    if let Some((window, alloc)) = self.heap_mut() {
      // SAFETY: `alloc` is the allocator beside the window.
      return unsafe { window.try_reserve(additional, alloc) };
    }
    if self.try_reclaim(additional) {
      return Ok(());
    }
    #[cfg(any(feature = "std", feature = "alloc"))]
    if Layout::<T, S>::FITS_WINDOW {
      return self.spill(additional).map_err(TryReserveError::from);
    }
    let layout = self.layout_mut();
    Err(TryReserveError::Bounded(TryPutError::new(
      additional,
      layout.inline_limit() - layout.writable_range().len(),
    )))
  }

  // Moves the inline elements into a new window with room for `additional` more. A refusal leaves the
  // buffer as it was.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[inline(always)]
  fn spill(&mut self, additional: usize) -> Result<(), Refused> {
    let (layout, alloc) = self.storage.parts_mut();
    let range = layout.writable_range();
    let len = range.len();
    let required = len.checked_add(additional).ok_or(Refused::Overflow)?;
    let elements = layout.inline_ptr(range.start).cast_const();
    // SAFETY: The closure moves the `len` initialized elements into a new buffer with room for them.
    // The old range is gone with the next statement.
    let block = unsafe {
      WindowBlock::make(&*alloc, required, len, |data| {
        ptr::copy_nonoverlapping(elements, data, len)
      })
    }?;
    // The block is `alloc`'s own, so the allocator stays beside it.
    *layout = Layout::heap(block);
    Ok(())
  }

  /// Copies `elements` onto the end of the buffer.
  ///
  /// # Panics
  ///
  /// Panics on capacity overflow, or when a bounded buffer cannot fit the combined length.
  /// [`Self::try_extend_from_slice`] returns an error instead, allocation failure included.
  #[track_caller]
  pub fn extend_from_slice(&mut self, elements: &[T])
  where
    T: Copy,
  {
    self.reserve(elements.len());
    // SAFETY: reserve returned, so there is room for every element.
    unsafe { self.append_within(elements) }
  }

  /// Copies `elements` onto the end of the buffer, or returns an error where
  /// [`Self::extend_from_slice`] panics or the allocation fails. On an error
  /// the buffer is unchanged.
  pub fn try_extend_from_slice(&mut self, elements: &[T]) -> Result<(), TryReserveError>
  where
    T: Copy,
  {
    self.try_reserve(elements.len())?;
    // SAFETY: try_reserve returned Ok, so there is room for every element.
    unsafe { self.append_within(elements) };
    Ok(())
  }

  // The tail both forms of extend_from_slice share, after their own reserve.
  // Calling the panicking form from the twin kept its reserve as a second room
  // check that the compiler does not fold.
  //
  // SAFETY: The spare capacity must hold at least `elements.len()` elements.
  #[inline]
  unsafe fn append_within(&mut self, elements: &[T])
  where
    T: Copy,
  {
    let len = self.len();
    // SAFETY: The caller provides the room. The source is borrowed apart from
    // this exclusive handle, and the destination is past its active elements.
    // The pointer is taken here, after the reserve that may have moved them.
    unsafe {
      ptr::copy_nonoverlapping(
        elements.as_ptr(),
        self.spare_capacity_mut().as_mut_ptr().cast(),
        elements.len(),
      );
      self.set_len(len + elements.len());
    }
  }

  /// Copies the elements in `range` onto the end of the buffer.
  ///
  /// # Panics
  ///
  /// Panics if the range falls outside the current view or growth exceeds capacity limits.
  /// [`Self::try_extend_from_within`] returns an error instead.
  #[track_caller]
  pub fn extend_from_within(&mut self, range: impl RangeBounds<usize>)
  where
    T: Copy,
  {
    let len = self.len();
    let range = crate::checked_range(range, len);
    self.reserve(range.len());
    // SAFETY: The range was checked against `len`, the current length, and
    // reserve returned, so there is room for it; reserve keeps the length.
    unsafe { self.append_range_within(range, len) }
  }

  /// Copies the elements in `range` onto the end of the buffer, or returns an
  /// error where [`Self::extend_from_within`] panics or the allocation fails.
  /// On an error the buffer is unchanged.
  pub fn try_extend_from_within(
    &mut self,
    range: impl RangeBounds<usize>,
  ) -> Result<(), ByteEditError>
  where
    T: Copy,
  {
    let len = self.len();
    let range = try_checked_range(range, len)?;
    self.try_reserve(range.len())?;
    // SAFETY: The range was checked against `len`, the current length, and
    // try_reserve returned Ok, so there is room for it; it keeps the length.
    unsafe { self.append_range_within(range, len) };
    Ok(())
  }

  // The tail both forms of extend_from_within share, after their own check
  // and reserve.
  //
  // SAFETY: `len` must be the current length, `range` must lie within
  // `0..len`, and the spare capacity must hold at least `range.len()` elements.
  #[inline]
  unsafe fn append_range_within(&mut self, range: Range<usize>, len: usize)
  where
    T: Copy,
  {
    // The base is read here, after the reserve that may have moved the elements.
    let (base, _, _) = self.writable_parts();
    // SAFETY: Both pointers derive from one base covering the entire writable
    // window. The initialized source and reserved destination are disjoint.
    unsafe {
      ptr::copy_nonoverlapping(base.add(range.start), base.add(len), range.len());
      self.set_len(len + range.len());
    }
  }

  // Appends one element, growing the storage as `reserve` does.
  #[track_caller]
  pub(crate) fn push(&mut self, value: T) {
    self.reserve(1);
    self.push_within(value);
  }

  // The tail of push and of try_extend's appends, after their own reserve. Its
  // write is bounds-checked, so it needs no precondition: the indexing finds
  // the spare slot that makes the length change sound.
  #[inline]
  fn push_within(&mut self, value: T) {
    let len = self.len();
    self.spare_capacity_mut()[0].write(value);
    // SAFETY: The indexing above found a spare slot, and the write initialized it.
    unsafe { self.set_len(len + 1) };
  }

  /// Changes the length, cloning `value` into newly initialized slots.
  /// Shrinking drops the removed elements.
  ///
  /// # Panics
  ///
  /// Panics on capacity overflow, or when a bounded buffer cannot fit the new length.
  /// [`Self::try_resize`] returns an error instead, allocation failure included.
  #[track_caller]
  pub fn resize(&mut self, new_len: usize, value: T)
  where
    T: Clone,
  {
    let len = self.len();
    if new_len <= len {
      return self.truncate(new_len);
    }
    self.reserve(new_len - len);
    for initialized in len + 1..new_len {
      self.spare_capacity_mut()[0].write(value.clone());
      // SAFETY: One new element was written. Record it before the next clone can panic.
      unsafe { self.set_len(initialized) };
    }
    self.spare_capacity_mut()[0].write(value);
    // SAFETY: The final slot now contains the original value.
    unsafe { self.set_len(new_len) };
  }

  /// Changes the length as [`Self::resize`] does, or returns an error where it
  /// panics or the allocation fails. On an error the elements are unchanged.
  pub fn try_resize(&mut self, new_len: usize, value: T) -> Result<(), TryReserveError>
  where
    T: Clone,
  {
    let len = self.len();
    if new_len > len {
      // Once the room is reserved, resize's own reserve finds it and neither
      // allocates nor panics.
      self.try_reserve(new_len - len)?;
    }
    self.resize(new_len, value);
    Ok(())
  }

  /// Appends the elements as the `Extend<T>` implementation does, or returns an
  /// error where it panics or an allocation fails.
  ///
  /// It takes extend's own steps, with [`Self::try_reserve`] for
  /// [`Self::reserve`]: it reserves the lower size hint before it takes any
  /// element, and then one more element whenever the room runs out. So it
  /// polls the iterator, reclaims skipped elements and grows the storage
  /// where extend does. On an error it drops the rest of the iterator and the
  /// elements it appended, and the elements are as they were, as std's
  /// `try_reserve` preserves them. The reserves that succeeded before the
  /// error stay made: the capacity may have grown and the storage moved.
  pub fn try_extend<I: IntoIterator<Item = T>>(&mut self, iter: I) -> Result<(), TryReserveError> {
    let len = self.len();
    let result = self.try_append(iter.into_iter());
    if result.is_err() {
      self.truncate(len);
    }
    result
  }

  // try_extend's appends: extend's, with try_reserve in place of reserve.
  fn try_append(&mut self, iter: impl Iterator<Item = T>) -> Result<(), TryReserveError> {
    self.try_reserve(iter.size_hint().0)?;
    for value in iter {
      self.try_reserve(1)?;
      self.push_within(value);
    }
    Ok(())
  }

  /// Joins adjacent views of the same heap allocation without moving elements.
  /// A zero-capacity `other` is always accepted and returns `Ok(())`, even when
  /// the views are unrelated or shared ownership is unavailable. Otherwise,
  /// returns the original `other` when the views cannot be joined in place.
  pub fn try_unsplit(&mut self, other: Self) -> Result<(), Self> {
    if other.capacity() == 0 {
      return Ok(());
    }
    #[cfg(packvec_atomic)]
    {
      let mut other = other;
      if let (Some(left), Some(right)) = (self.window_mut(), other.window_mut())
        && left.try_unsplit(right)
      {
        return Ok(());
      }
      Err(other)
    }
    #[cfg(not(packvec_atomic))]
    {
      Err(other)
    }
  }

  /// Appends `other`, joining adjacent heap views in place when possible. An empty buffer takes the
  /// other one as it is, with its storage and its allocator.
  ///
  /// # Panics
  ///
  /// Panics on capacity overflow, or when a bounded buffer cannot fit the combined length.
  #[track_caller]
  pub fn unsplit(&mut self, other: Self) {
    if self.is_empty() {
      *self = other;
      return;
    }
    if let Err(mut other) = self.try_unsplit(other) {
      let count = other.len();
      self.reserve(count);
      let len = self.len();
      // SAFETY: Each view owns a disjoint range (or a distinct inline handle).
      // Transfer the initialized elements exactly once without invoking Clone.
      unsafe {
        ptr::copy_nonoverlapping(
          other.as_slice().as_ptr(),
          self.spare_capacity_mut().as_mut_ptr().cast(),
          count,
        );
        other.set_len(0);
        self.set_len(len + count);
      }
    }
  }

  /// Takes a vector without moving its elements, including its spare capacity, and its allocator. It
  /// asks that allocator for one small block, unless the capacity is zero.
  ///
  /// # Errors
  ///
  /// Returns the vector as it was in a [`ConversionError`]:
  /// [`Unrepresentable`](crate::ConversionErrorKind::Unrepresentable) on a one-word budget, which can
  /// hold only a vector whose capacity is zero, and
  /// [`AllocError`](crate::ConversionErrorKind::AllocError) if the allocator refuses the block.
  #[cfg(any(feature = "std", feature = "alloc"))]
  pub fn try_from_vec(values: StdVec<T, A>) -> Result<Self, ConversionError<StdVec<T, A>>> {
    if values.capacity() == 0 {
      let (.., alloc) = values.into_raw_parts_with_allocator();
      return Ok(Self::unproven_empty_in(alloc));
    }
    if !Layout::<T, S>::FITS_WINDOW {
      return Err(ConversionError::unrepresentable(values));
    }
    // The block as a pointer alone: a `Memory` would borrow the vector that the refusal gives back.
    let memory = WindowBlock::<T, A>::reserve(values.allocator()).map(Memory::into_ptr);
    let Ok(memory) = memory else {
      return Err(ConversionError::refused(
        values,
        WindowBlock::<T, A>::LAYOUT,
      ));
    };
    let (window, alloc) = Window::from_vec(values);
    // SAFETY: Fresh memory for a block.
    let block = unsafe { WindowBlock::fill(memory, window) };
    Ok(Self::from_block(block, alloc))
  }

  /// Returns the visible elements as a vector. A uniquely held heap buffer
  /// reuses its original allocation, moving a consumed view back to its base.
  /// A still-shared window transfers its elements into a separate vector.
  ///
  /// The vector's allocator is the one that made its memory: for a reused allocation that may be the
  /// allocator the buffer had before a split, and [`Self::allocator`] is dropped. A separate vector
  /// comes from [`Self::allocator`].
  #[cfg(any(feature = "std", feature = "alloc"))]
  pub fn into_vec(self) -> StdVec<T, A> {
    let this = match self.into_window() {
      Ok(window) => return window.into_vec(),
      Err(this) => this,
    };
    let (mut layout, alloc) = this.storage.into_parts();
    let range = layout.writable_range();
    let len = range.len();
    let mut values = StdVec::with_capacity_in(len, alloc);
    // SAFETY: The fresh destination has enough space. The initialized slots move, and the handle that
    // held them is gone. An inline layout drops no elements.
    unsafe {
      ptr::copy_nonoverlapping(layout.inline_ptr(range.start), values.as_mut_ptr(), len);
      values.set_len(len);
    }
    values
  }
}

impl<T, S: InlineSize, A: Allocator + Clone> VecMut<T, S, A> {
  /// Splits at an index relative to the current start, including in spare capacity.
  /// The left view gets capacity `at`. The returned view gets the remaining space.
  /// Inline splits move elements between handles. Heap splits share disjoint ranges when the
  /// target supports shared allocation ownership, and move the suffix otherwise.
  ///
  /// Each half has an allocator of its own from then on: the returned view gets a clone of this
  /// buffer's. The heap storage that they share stays with the allocator that made it, and goes back
  /// to it when the last half is gone.
  ///
  /// # Panics
  ///
  /// Panics if `at` exceeds the current capacity. [`Self::try_split_off`]
  /// returns an error instead.
  #[must_use]
  #[track_caller]
  pub fn split_off(&mut self, at: usize) -> Self {
    assert!(at <= self.capacity(), "split_off past capacity");
    #[cfg(any(feature = "std", feature = "alloc"))]
    if let Some((rest, alloc)) = self.split_off_heap(at) {
      return Self::from_block(rest, alloc);
    }
    self.split_off_inline(at)
  }

  /// Splits at an index relative to the current start, as [`Self::split_off`]
  /// does, or returns [`OutOfBounds`] if `at` exceeds the capacity. The `try_` is for that bound
  /// alone: **refused memory still ends the process.**
  ///
  /// Each half needs one small block from a clone of the allocator, and the first split two. Where
  /// shared ownership is enabled (targets with pointer-width atomics or feature `extra-platforms`),
  /// `T: Send + Sync`, and [`Self::try_freeze`] succeeds, freezing the buffer once and splitting the
  /// resulting immutable handle avoids that risk: its parts share that block and ask for nothing. A
  /// two-word handle alone can still ask for one, at its first split: if the buffer was full, and its
  /// allocator has no size and no destructor. [`Vec::try_share`](crate::Vec::try_share) asks for it
  /// beforehand, and can fail.
  pub fn try_split_off(&mut self, at: usize) -> Result<Self, OutOfBounds> {
    let capacity = self.capacity();
    if at > capacity {
      return Err(OutOfBounds::new(at, capacity));
    }
    // Each arm returns the result itself: the heap arm from words in
    // registers, the inline arms through one call that returns it. A wrap
    // around a call that returns the handle would take the handle apart.
    #[cfg(any(feature = "std", feature = "alloc"))]
    if let Some((rest, alloc)) = self.split_off_heap(at) {
      return Ok(Self::from_block(rest, alloc));
    }
    self.try_split_off_inline(at)
  }

  // split_off's heap arm, for `at` within the capacity: the block of the rest and the allocator that
  // made it, or `None` with nothing changed when the storage is inline.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[inline(always)]
  fn split_off_heap(&mut self, at: usize) -> Option<(NonNull<WindowBlock<T, A>>, A)> {
    debug_assert!(at <= self.capacity());
    let (layout, alloc) = self.storage.parts_mut();
    let block = layout.block_mut::<A>()?;
    // The front stays here, beside `alloc`, as the split leaves both.
    //
    // SAFETY: The block is this handle's, `alloc` is beside it, and `at` is within the capacity.
    Some(unsafe { WindowBlock::split(block, alloc, at) })
  }

  // The inline arms of split_off, out of line, one wrapper per form, so that
  // each form reaches them in one call. Left in the public methods, they
  // share a handle temporary with the heap arm and take its words apart.
  #[inline(never)]
  fn split_off_inline(&mut self, at: usize) -> Self {
    self.split_inline(at)
  }

  #[inline(never)]
  fn try_split_off_inline(&mut self, at: usize) -> Result<Self, OutOfBounds> {
    Ok(self.split_inline(at))
  }

  // The inline arms of split_off. `at` is at most the capacity, and the
  // buffer has no heap window.
  #[inline(always)]
  fn split_inline(&mut self, at: usize) -> Self {
    let (layout, alloc) = self.storage.parts_mut();
    let alloc = alloc.clone();
    if layout.tag == EMPTY_WITHOUT_COPY {
      return Self::unproven_empty_in(alloc);
    }
    let range = layout.inline_range();
    let boundary = range.start + at;
    let mut right = Layout::empty_inline();
    let suffix = range.end.saturating_sub(boundary);
    // SAFETY: The suffix, if present, is initialized. The fresh handle has
    // disjoint storage; we retire these slots from the left before returning.
    unsafe {
      ptr::copy_nonoverlapping(
        layout.inline_ptr(boundary),
        right.inline_ptr(boundary),
        suffix,
      )
    };
    right.set_range(boundary..boundary + suffix);
    // Each inline handle has its own payload. Right-align the left capacity
    // so its implicit end-of-capacity is exactly the split boundary.
    layout.move_inline(
      range.start,
      Layout::<T, S>::INLINE_CAPACITY - at,
      range.len().min(at),
    );
    Self::wrap(right, alloc)
  }

  /// Removes and returns the first `at` initialized elements.
  ///
  /// The returned view takes this buffer's allocator, or a clone of it. This buffer goes on with a new
  /// clone, which [`Self::allocator`] returns from then on. The heap storage that the two share stays
  /// with the allocator that made it.
  ///
  /// # Panics
  ///
  /// Panics if `at` exceeds the current length. [`Self::try_split_to`]
  /// returns an error instead.
  #[must_use]
  #[track_caller]
  pub fn split_to(&mut self, at: usize) -> Self {
    if at > self.len() {
      split_to_past_end();
    }
    #[cfg(any(feature = "std", feature = "alloc"))]
    if let Some((front, alloc)) = self.split_to_heap(at) {
      return Self::from_block(front, alloc);
    }
    self.split_to_inline(at)
  }

  /// Removes and returns the first `at` initialized elements, as
  /// [`Self::split_to`] does, or an error if there are not so many. The `try_` is for that bound
  /// alone: **refused memory still ends the process.** [`Self::try_split_off`] says what a split asks
  /// for, and when freezing first avoids that risk.
  ///
  /// # Errors
  ///
  /// Returns [`OutOfBounds`] if `at` exceeds the current length, and leaves
  /// the buffer unchanged.
  pub fn try_split_to(&mut self, at: usize) -> Result<Self, OutOfBounds> {
    let len = self.len();
    if at > len {
      return Err(OutOfBounds::new(at, len));
    }
    // Each arm returns the result itself, as in try_split_off.
    #[cfg(any(feature = "std", feature = "alloc"))]
    if let Some((front, alloc)) = self.split_to_heap(at) {
      return Ok(Self::from_block(front, alloc));
    }
    self.try_split_to_inline(at)
  }

  // split_to's heap arm, for `at` within the length: the block of the front and the allocator that
  // made it, or `None` with nothing changed when the storage is inline.
  //
  // Two whole handles change places here, as `mem::replace(self, rest)` would change them: the front
  // leaves with its block and with the allocator beside it, which made that block, and this handle
  // goes on with the other block and the clone that made that one. Were the allocators to stay
  // where they are, each half would free the other's block.
  #[cfg(any(feature = "std", feature = "alloc"))]
  #[inline(always)]
  fn split_to_heap(&mut self, at: usize) -> Option<(NonNull<WindowBlock<T, A>>, A)> {
    debug_assert!(at <= self.len());
    let (layout, alloc) = self.storage.parts_mut();
    let block = layout.block_mut::<A>()?;
    // SAFETY: The block is this handle's, `alloc` is beside it, and `at` is within the length, which
    // the capacity covers.
    let (rest, clone) = unsafe { WindowBlock::split(block, alloc, at) };
    let front = *block;
    *layout = Layout::heap(rest);
    Some((front, mem::replace(alloc, clone)))
  }

  // The inline arms of split_to, one wrapper per form, as for split_off.
  #[inline(never)]
  fn split_to_inline(&mut self, at: usize) -> Self {
    let right = self.split_inline(at);
    mem::replace(self, right)
  }

  #[inline(never)]
  fn try_split_to_inline(&mut self, at: usize) -> Result<Self, OutOfBounds> {
    let right = self.split_inline(at);
    Ok(mem::replace(self, right))
  }

  /// Removes and returns the initialized elements, leaving the spare capacity here. The allocators go
  /// as in [`Self::split_to`].
  #[must_use]
  pub fn split(&mut self) -> Self {
    self.split_to(self.len())
  }
}

// An immutable handle holds no allocator: it lies in the handle's heap block. So an inline buffer drops
// its allocator here, and a heap window takes it along.
impl<T, S: InlineSize, A: Allocator> VecMut<T, S, A> {
  fn freeze_inline(mut self) -> Vec<T, S, A>
  where
    S: WritableSize<T>,
  {
    // U0 has no inline elements. For positive budgets the sealed bound proves
    // the *current* T is Copy, including values written after covariance.
    let mut layout = mem::replace(self.layout_mut(), Layout::empty_inline());
    if layout.tag == EMPTY_WITHOUT_COPY {
      layout = Layout::empty_inline();
    }
    Vec::from_layout(layout)
  }

  /// Freezes this view and preserves the addresses of heap elements. Handles
  /// of at least three words can freeze disjoint ranges while mutable siblings
  /// are live. A two-word heap window must have a unique allocation and own
  /// the initialized prefix from its base through the visible end. A window
  /// that already relinquished its prefix is returned intact, as is any
  /// window outside the immutable descriptor's limits. Positive budgets
  /// require the current element type to be `Copy`.
  ///
  /// A heap window keeps its allocator, which moves into the handle's heap block. That block is one
  /// request to it, and the window's own block is given back. A two-word handle asks for a block only
  /// if the buffer's spare capacity cannot hold it, and it asks the allocator that made the buffer.
  /// **An inline buffer has no block, so freezing it drops its allocator: an arena that the buffer owns
  /// is gone if the elements were few.** A buffer in a thread's own arena freezes on that thread, and
  /// the handle stays there.
  ///
  /// # Errors
  ///
  /// Returns this buffer as it was in a [`ConversionError`]:
  /// [`Unrepresentable`](crate::ConversionErrorKind::Unrepresentable) if the handle cannot hold the
  /// window, [`Shared`](crate::ConversionErrorKind::Shared) if only mutable siblings keep a two-word
  /// handle from it, and [`AllocError`](crate::ConversionErrorKind::AllocError) if the block is refused.
  #[cfg(packvec_atomic)]
  pub fn try_freeze(self) -> Result<Vec<T, S, A>, ConversionError<Self>>
  where
    S: WritableSize<T>,
    T: Send + Sync,
  {
    if self.window().is_none() {
      return Ok(self.freeze_inline());
    }
    self.try_freeze_shared()
  }

  /// Freezes into a shared allocation for any `Send + Sync` element type.
  /// Heap elements stay at their current address. With at least three words,
  /// inline elements can move into a new allocation. Returns the original
  /// handle when its byte budget or length cannot represent an external window.
  /// A two-word handle can freeze a unique heap allocation when its initialized
  /// elements begin at the allocation base and their count fits the two-word
  /// vector descriptor. The visible window can start within that prefix.
  ///
  /// A heap window keeps its allocator, as in [`Self::try_freeze`]. Inline elements move into memory
  /// from this buffer's allocator, by one request, and the allocator goes with them. An empty inline
  /// buffer of elements with a size has none to move, and drops its allocator.
  ///
  /// # Errors
  ///
  /// Returns this buffer as it was in a [`ConversionError`], as [`Self::try_freeze`] does.
  #[cfg(packvec_atomic)]
  pub fn try_freeze_shared(self) -> Result<Vec<T, S, A>, ConversionError<Self>>
  where
    T: Send + Sync,
  {
    if Layout::<T, S>::TWO_WORD_VEC {
      return self.freeze_prefix();
    }
    if !Layout::<T, S>::FITS_EXTERNAL || self.len() > isize::MAX as usize {
      return Err(ConversionError::unrepresentable(self));
    }
    let Some(block) = self.storage.layout().block_ptr::<A>() else {
      return self.share_inline();
    };
    let memory = match Vec::<T, S, A>::reserve_frozen(self.allocator()) {
      Ok(memory) => memory,
      Err(layout) => return Err(ConversionError::refused(self, layout)),
    };
    let (_, alloc) = self.storage.into_parts();
    // SAFETY: The handle, which owned the window's block alone, is gone, and `alloc` was beside the
    // window. The same allocator made `memory`. The budget and the length are checked above.
    Ok(unsafe {
      let (window, alloc) = WindowBlock::take(block, alloc).into_parts();
      Vec::from_frozen(memory, window, alloc)
    })
  }

  // A two-word handle takes the whole buffer over, as a vector, so it needs one that no sibling shares
  // and that is initialized from its start. The header comes from the allocator that made the buffer,
  // which after a split is not the one beside the window.
  #[cfg(packvec_atomic)]
  fn freeze_prefix(mut self) -> Result<Vec<T, S, A>, ConversionError<Self>> {
    let prefix = self
      .heap_mut()
      .and_then(|(window, alloc)| window.prefix(alloc));
    let (start, place) = match prefix {
      Some(prefix) if Layout::<T, S>::fits_two_word_vec(prefix.len) => {
        (prefix.start, Vec::<T, S, A>::reserve_prefix(&prefix))
      }
      _ => return Err(self.prefix_refused()),
    };
    let place = match place {
      Ok(place) => place,
      Err(layout) => return Err(ConversionError::refused(self, layout)),
    };
    let Ok(window) = self.into_window() else {
      unreachable!("the buffer has a heap window")
    };
    // SAFETY: `prefix` answered for this window, `place` was reserved for it, and its length fits.
    // Nothing has come between.
    Ok(unsafe { Vec::from_prefix(window.hand_over(), start, place) })
  }

  // Why `freeze_prefix` cannot take this buffer over. The count of the windows is not read again: a
  // window that could be taken over by its place and its length was held back by its siblings.
  #[cfg(packvec_atomic)]
  #[cold]
  fn prefix_refused(self) -> ConversionError<Self> {
    let refusal = match self.window().and_then(Window::prefix_len) {
      Some(len) if Layout::<T, S>::fits_two_word_vec(len) => Refusal::Shared,
      _ => Refusal::Shape,
    };
    ConversionError::new(self, refusal)
  }

  // The elements of an inline buffer move into shared memory, which is reserved first, by one request.
  #[cfg(packvec_atomic)]
  fn share_inline(self) -> Result<Vec<T, S, A>, ConversionError<Self>>
  where
    T: Send + Sync,
  {
    let len = self.len();
    let room = match Vec::<T, S, A>::reserve_room(len, self.allocator()) {
      Ok(room) => room,
      Err(refusal) => return Err(ConversionError::new(self, refusal)),
    };
    let (mut layout, alloc) = self.storage.into_parts();
    let start = layout.writable_range().start;
    // SAFETY: The room was made for these elements by this allocator. They are initialized, and the
    // handle that held them is gone: an inline layout drops no elements. The caller has checked the
    // budget and the length.
    Ok(unsafe { Vec::fill_room(room, layout.inline_ptr(start), len, alloc) })
  }

  /// Freezes an inline view, whose allocator is dropped. Without a shared allocation owner, heap
  /// windows are returned intact in a [`ConversionError`].
  #[cfg(not(packvec_atomic))]
  pub fn try_freeze(self) -> Result<Vec<T, S, A>, ConversionError<Self>>
  where
    S: WritableSize<T>,
  {
    #[cfg(any(feature = "std", feature = "alloc"))]
    if self.window().is_some() {
      return Err(ConversionError::unrepresentable(self));
    }
    Ok(self.freeze_inline())
  }

  /// Freezes this view, preserving the allocation for heap elements.
  ///
  /// A heap window keeps its allocator, in the handle's heap block. **An inline buffer has no block, so
  /// freezing it drops its allocator: an arena that the buffer owns is gone if the elements were few.**
  /// A buffer in a thread's own arena freezes on that thread, and the handle stays there.
  ///
  /// # Panics
  ///
  /// Panics when [`Self::try_freeze`] cannot represent the view. This includes
  /// a two-word heap window with live mutable siblings or a relinquished prefix.
  /// Refused memory ends the process.
  #[cfg(packvec_atomic)]
  #[track_caller]
  pub fn freeze(self) -> Vec<T, S, A>
  where
    S: WritableSize<T>,
    T: Send + Sync,
  {
    match self.try_freeze() {
      Ok(frozen) => frozen,
      Err(error) => {
        drop(error.unfit());
        panic!("heap window cannot fit immutable handle")
      }
    }
  }

  /// Freezes an inline view, whose allocator is dropped.
  ///
  /// # Panics
  ///
  /// Panics if the view uses a heap allocation on a target without shared ownership.
  #[cfg(not(packvec_atomic))]
  #[track_caller]
  pub fn freeze(self) -> Vec<T, S, A>
  where
    S: WritableSize<T>,
  {
    match self.try_freeze() {
      Ok(frozen) => frozen,
      Err(_) => panic!("heap freezing requires shared allocation support"),
    }
  }
}

impl<T, S: InlineSize, A: Allocator> VecMut<T, S, A> {
  /// This buffer under its plain name, when its allocator is the default one, as
  /// `Vec::as_default_alloc`. Without shared ownership a buffer hands nothing over.
  #[cfg(packvec_atomic)]
  #[inline(always)]
  pub(crate) fn as_default_alloc(&mut self) -> Option<&mut VecMut<T, S>> {
    if !super::is_default::<A>() {
      return None;
    }
    // SAFETY: `A` is the default allocator, so this is a cast of a type to itself.
    Some(unsafe { &mut *ptr::from_mut(self).cast::<VecMut<T, S>>() })
  }
}

// The moves of a heap window between budgets, for `Buf` and `BufMut`.
impl<T, S: InlineSize> VecMut<T, S> {
  /// Whether a heap window of this budget gives frames away by splitting, and takes them over:
  /// where `freeze` adopts a window that shares its allocation, at three words or more. A two-word
  /// buffer freezes only a window that owns its allocation alone from its start, which a split
  /// gives up for good, so it copies its frames instead.
  #[cfg(packvec_atomic)]
  pub(crate) const SHARES_FRAMES: bool = Layout::<T, S>::FITS_EXTERNAL;

  /// This buffer's heap window in a buffer of budget `R`, or this buffer back when its storage is
  /// inline or `R` cannot hold a window. The window's block moves as it is: the heap tag holds a block
  /// that this buffer owns alone, and every budget that holds a window stores it the same way.
  #[cfg(packvec_atomic)]
  #[inline]
  pub(crate) fn try_into_budget<R: InlineSize>(self) -> Result<VecMut<T, R>, Self> {
    if !Layout::<T, R>::FITS_WINDOW {
      return Err(self);
    }
    let Some(block) = self.storage.layout().block_ptr::<DefaultAlloc>() else {
      return Err(self);
    };
    // Taking this buffer apart hands its block, and the allocator that made it, to the new one.
    let (_, alloc) = self.storage.into_parts();
    Ok(VecMut::<T, R>::from_block(block, alloc))
  }

  /// The first `at` elements of a heap window as a default-budget buffer, split off as
  /// `split_to` splits them, or `None`, with nothing changed, when the storage is inline or the
  /// budget does not share frames.
  ///
  /// # Panics
  ///
  /// Panics if `at` exceeds the length, as `split_to` does.
  #[cfg(packvec_atomic)]
  #[track_caller]
  pub(crate) fn split_to_default(&mut self, at: usize) -> Option<crate::VecMut<T>> {
    if !Self::SHARES_FRAMES || self.window().is_none() {
      return None;
    }
    // `split_to`'s heap arm writes both halves as heap windows, and the default budget holds
    // every heap window.
    Some(
      match self.split_to(at).try_into_budget::<crate::DefaultSize>() {
        Ok(frame) => frame,
        Err(_) => unreachable!("a split of a heap window is a heap window"),
      },
    )
  }
}

impl<S: InlineSize> VecMut<u8, S> {
  /// Creates a buffer of `len` initialized zero bytes.
  ///
  /// # Panics
  ///
  /// Panics where [`Self::reserve`] does. [`Self::try_zeroed`] returns an error
  /// instead, allocation failure included.
  #[inline]
  #[track_caller]
  pub fn zeroed(len: usize) -> Self {
    Self::zeroed_in(len, DEFAULT_ALLOC)
  }

  /// Creates a buffer of `len` initialized zero bytes, or returns an error
  /// where [`Self::zeroed`] panics or the allocation fails.
  #[inline]
  pub fn try_zeroed(len: usize) -> Result<Self, TryReserveError> {
    Self::try_zeroed_in(len, DEFAULT_ALLOC)
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  pub(crate) fn freeze_inline_u8(mut self) -> Vec<u8, S> {
    debug_assert!(self.storage.layout().is_inline());
    let mut layout = mem::replace(self.layout_mut(), Layout::empty_inline());
    if layout.tag == EMPTY_WITHOUT_COPY {
      layout = Layout::empty_inline();
    }
    Vec::from_layout(layout)
  }
}

impl<S: InlineSize, A: Allocator> VecMut<u8, S, A> {
  /// Creates a buffer of `len` initialized zero bytes in `alloc`.
  ///
  /// # Panics
  ///
  /// Panics where [`Self::reserve`] does. [`Self::try_zeroed_in`] returns an error instead,
  /// allocation failure included.
  #[track_caller]
  pub fn zeroed_in(len: usize, alloc: A) -> Self {
    // The arms of with_capacity_in, with the zeros written in each.
    if len <= Layout::<u8, S>::INLINE_CAPACITY {
      return Self::wrap(Layout::<u8, S>::zeroed_words(len), alloc);
    }
    #[cfg(any(feature = "std", feature = "alloc"))]
    if Layout::<u8, S>::FITS_WINDOW {
      let block = zeroed_window(&alloc, len);
      return Self::from_block(block, alloc);
    }
    capacity_refused()
  }

  /// Creates a buffer of `len` initialized zero bytes in `alloc`, or returns an error where
  /// [`Self::zeroed_in`] panics or the allocation fails.
  ///
  /// The error drops `alloc`. To keep an arena, pass `&arena`.
  pub fn try_zeroed_in(len: usize, alloc: A) -> Result<Self, TryReserveError> {
    if len <= Layout::<u8, S>::INLINE_CAPACITY {
      return Ok(Self::wrap(Layout::<u8, S>::zeroed_words(len), alloc));
    }
    #[cfg(any(feature = "std", feature = "alloc"))]
    if Layout::<u8, S>::FITS_WINDOW {
      return match try_zeroed_window(&alloc, len) {
        Some(block) => Ok(Self::from_block(block, alloc)),
        None => Err(window::exact_error::<u8>(len)),
      };
    }
    Err(TryReserveError::Bounded(TryPutError::new(
      len,
      Layout::<u8, S>::INLINE_CAPACITY,
    )))
  }

  /// Formats `args` into this buffer without changing its visible bytes on failure.
  ///
  /// Each piece passed to `write_str` is appended through [`Self::try_extend_from_slice`].
  /// If a capacity or allocation error occurs, or if the formatter returns an error, any
  /// bytes written by earlier pieces of this call are truncated back to the original length.
  /// If a formatter ignores a writer failure and still returns `Ok(())`, the capacity error
  /// takes precedence.
  pub fn try_write_fmt(&mut self, args: core::fmt::Arguments<'_>) -> Result<(), Utf8FormatError> {
    struct FormatTruncateGuard<'a, S: InlineSize, A: Allocator> {
      buffer: &'a mut VecMut<u8, S, A>,
      original_len: usize,
    }

    impl<S: InlineSize, A: Allocator> Drop for FormatTruncateGuard<'_, S, A> {
      fn drop(&mut self) {
        self.buffer.truncate(self.original_len);
      }
    }

    struct FormatWriteAdapter<'a, S: InlineSize, A: Allocator> {
      buffer: &'a mut VecMut<u8, S, A>,
      capacity_error: Option<TryReserveError>,
    }

    impl<S: InlineSize, A: Allocator> core::fmt::Write for FormatWriteAdapter<'_, S, A> {
      #[inline]
      fn write_str(&mut self, text: &str) -> core::fmt::Result {
        if self.capacity_error.is_some() {
          return Err(core::fmt::Error);
        }
        match self.buffer.try_extend_from_slice(text.as_bytes()) {
          Ok(()) => Ok(()),
          Err(error) => {
            self.capacity_error = Some(error);
            Err(core::fmt::Error)
          }
        }
      }
    }

    let original_len = self.len();
    let guard = FormatTruncateGuard {
      buffer: self,
      original_len,
    };
    let (format_result, capacity_error) = {
      let mut writer = FormatWriteAdapter {
        buffer: guard.buffer,
        capacity_error: None,
      };
      let result = core::fmt::write(&mut writer, args);
      (result, writer.capacity_error)
    };
    if let Some(error) = capacity_error {
      return Err(error.into());
    }
    if let Err(error) = format_result {
      return Err(error.into());
    }
    mem::forget(guard);
    Ok(())
  }
}

impl<T> VecMut<T, typenum::U0> {
  /// Creates an allocation-free four-word buffer for any element type.
  pub const fn empty() -> Self {
    Self::blank()
  }
}

impl<T, S: WritableSize<T>> Default for VecMut<T, S> {
  #[inline]
  fn default() -> Self {
    Self::new()
  }
}

/// Clones the visible elements into a new buffer. An inline buffer clones into inline storage,
/// and a heap buffer into a new allocation, from a clone of the allocator.
impl<T: Clone, S: InlineSize, A: Allocator + Clone> Clone for VecMut<T, S, A> {
  fn clone(&self) -> Self {
    let mut clone = self.empty_like_in(self.allocator().clone());
    clone.extend(self.as_slice().iter().cloned());
    clone
  }
}

/// Appends the elements, growing the storage as `reserve` does.
///
/// # Panics
///
/// Panics where `reserve` panics: when the elements exceed the room of a buffer that cannot grow.
/// The elements appended before the panic stay in the buffer. `try_extend` returns an error
/// instead, and leaves the elements unchanged.
impl<T, S: InlineSize, A: Allocator> Extend<T> for VecMut<T, S, A> {
  #[track_caller]
  fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
    let iter = iter.into_iter();
    self.reserve(iter.size_hint().0);
    for value in iter {
      self.push(value);
    }
  }
}

/// Appends copies of the elements, as the `Extend<T>` implementation does.
impl<'a, T: Copy + 'a, S: InlineSize, A: Allocator> Extend<&'a T> for VecMut<T, S, A> {
  #[track_caller]
  fn extend<I: IntoIterator<Item = &'a T>>(&mut self, iter: I) {
    self.extend(iter.into_iter().copied());
  }
}

/// Appends the elements of each handle in turn, as `extend_from_slice` does.
impl<T: Copy, S: InlineSize, R: InlineSize, A: Allocator, B: Allocator> Extend<Vec<T, R, B>>
  for VecMut<T, S, A>
{
  #[track_caller]
  fn extend<I: IntoIterator<Item = Vec<T, R, B>>>(&mut self, iter: I) {
    for vector in iter {
      self.extend_from_slice(vector.as_slice());
    }
  }
}

/// Collects the elements into a new buffer, as `new` and `extend` do.
///
/// # Panics
///
/// Panics where `extend` panics: when the elements exceed the room of a buffer that cannot grow.
/// `try_extend` on a new buffer returns an error instead.
impl<T, S: WritableSize<T>> FromIterator<T> for VecMut<T, S> {
  fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
    let mut buffer = Self::new();
    buffer.extend(iter);
    buffer
  }
}

/// Collects copies of the elements, as the `FromIterator<T>` implementation does.
impl<'a, T: Copy + 'a, S: WritableSize<T>> FromIterator<&'a T> for VecMut<T, S> {
  fn from_iter<I: IntoIterator<Item = &'a T>>(iter: I) -> Self {
    iter.into_iter().copied().collect()
  }
}

/// Takes a vector of any element type with its original allocation and its allocator.
///
/// ```compile_fail
/// use packvec::VecMutN;
/// use std::rc::Rc;
/// fn send<T: Send>(_: T) {}
/// send(VecMutN::<_, 0>::from(vec![Rc::new(1)]));
/// ```
///
/// ```compile_fail
/// use core::cell::Cell;
/// use packvec::VecMutN;
/// fn sync<T: Sync>() {}
/// sync::<VecMutN<Cell<u8>, 0>>();
/// ```
///
/// ```compile_fail
/// use core::cell::Cell;
/// use packvec::VecMutN;
/// struct OnDrop<'a>(&'a Cell<bool>);
/// impl Drop for OnDrop<'_> {
///     fn drop(&mut self) { self.0.set(true); }
/// }
/// let handle;
/// {
///     let flag = Cell::new(false);
///     handle = VecMutN::<_, 0>::from(vec![OnDrop(&flag)]);
/// }
/// drop(handle);
/// ```
#[cfg(any(feature = "std", feature = "alloc"))]
impl<T, A: Allocator> From<StdVec<T, A>> for VecMut<T, typenum::U0, A> {
  fn from(values: StdVec<T, A>) -> Self {
    match Self::try_from_vec(values) {
      Ok(buffer) => buffer,
      Err(error) => {
        drop(error.unfit());
        unreachable!("a zero-budget mutable handle fits a vector")
      }
    }
  }
}

#[cold]
#[inline(never)]
#[track_caller]
fn split_to_past_end() -> ! {
  panic!("split_to past end")
}

#[cold]
#[inline(never)]
#[track_caller]
fn capacity_refused() -> ! {
  panic!("requested capacity exceeds bounded inline storage")
}

// The block of a new window with room for `capacity` elements, returned in a register.
#[cfg(any(feature = "std", feature = "alloc"))]
#[inline(never)]
fn try_window_with_capacity<T, A: Allocator>(
  alloc: &A,
  capacity: usize,
) -> Option<NonNull<WindowBlock<T, A>>> {
  // SAFETY: No element is initialized, and none is claimed.
  unsafe { WindowBlock::make(alloc, capacity, 0, |_| {}) }.ok()
}

// with_capacity_in's window: allocated as try_window_with_capacity allocates it,
// and ended at the first refusal. A capacity overflow panics, and a refused
// request calls the allocation-failure handler with its own layout.
#[cfg(any(feature = "std", feature = "alloc"))]
#[inline(never)]
#[track_caller]
fn window_with_capacity<T, A: Allocator>(alloc: &A, capacity: usize) -> NonNull<WindowBlock<T, A>> {
  // SAFETY: No element is initialized, and none is claimed.
  match unsafe { WindowBlock::make(alloc, capacity, 0, |_| {}) } {
    Ok(block) => block,
    Err(refused) => refused.end(),
  }
}

// zeroed_in's window, as window_with_capacity is with_capacity_in's.
#[cfg(any(feature = "std", feature = "alloc"))]
#[inline(never)]
#[track_caller]
fn zeroed_window<A: Allocator>(alloc: &A, len: usize) -> NonNull<WindowBlock<u8, A>> {
  // SAFETY: The closure writes `len` bytes into a new buffer with room for them.
  match unsafe { WindowBlock::make(alloc, len, len, |data| ptr::write_bytes(data, 0, len)) } {
    Ok(block) => block,
    Err(refused) => refused.end(),
  }
}

// The window of `len` zero bytes, returned in a register.
#[cfg(any(feature = "std", feature = "alloc"))]
#[inline(never)]
fn try_zeroed_window<A: Allocator>(alloc: &A, len: usize) -> Option<NonNull<WindowBlock<u8, A>>> {
  // SAFETY: As in zeroed_window.
  unsafe { WindowBlock::make(alloc, len, len, |data| ptr::write_bytes(data, 0, len)) }.ok()
}

/// A buffer crosses threads as its allocator does. Only the twin compiles.
///
/// ```
/// fn is_send<T: Send>() {}
/// is_send::<packvec::BytesMut<Allocator>>();
///
/// struct Allocator(core::marker::PhantomData<core::cell::Cell<u8>>);
/// // SAFETY: It makes no block.
/// unsafe impl core::alloc::Allocator for Allocator {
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
/// fn is_sync<T: Sync>() {}
/// is_sync::<packvec::BytesMut<Allocator>>();
///
/// struct Allocator(core::marker::PhantomData<core::cell::Cell<u8>>);
/// // SAFETY: It makes no block.
/// unsafe impl core::alloc::Allocator for Allocator {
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
/// A handle is covariant in its allocator, so a buffer whose allocator was coerced to a shorter
/// lifetime must not give the longer one back through a clone. No block stores a function typed by
/// an allocator that would. Only the twin compiles.
///
/// ```
/// use packvec::{Allocator, BytesMut};
///
/// fn shorter<'l: 's, 's, A>(buffer: BytesMut<&'l A>) -> &'s A
/// where
///   A: Allocator,
/// {
///   let mut buffer: BytesMut<&'s A> = buffer;
///   *buffer.split_off(0).allocator()
/// }
/// ```
///
/// ```compile_fail
/// use packvec::{Allocator, BytesMut};
///
/// fn longer<'l: 's, 's, A>(buffer: BytesMut<&'l A>) -> &'l A
/// where
///   A: Allocator,
/// {
///   let mut buffer: BytesMut<&'s A> = buffer;
///   *buffer.split_off(0).allocator()
/// }
/// ```
#[cfg(doctest)]
mod must_not_compile {}

#[cfg(all(test, packvec_atomic))]
mod tests;
