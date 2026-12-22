use crate::{
  error::{LengthMismatch, OutOfBounds, RangeOutOfBounds},
  try_checked_range,
};
use core::{
  fmt,
  mem::MaybeUninit,
  ops::{
    Index, IndexMut, Range, RangeBounds, RangeFrom, RangeFull, RangeInclusive, RangeTo,
    RangeToInclusive,
  },
  ptr,
  slice::{self, SliceIndex},
};

// The error of a range that slice indexing refused, with the endpoints that its bounds read. The
// bounds of an exhausted inclusive range read differently across releases of the standard
// library, and can read as an empty range within `len` that indexing still refuses; such a range
// is reported as it reads.
fn refused_range(range: impl RangeBounds<usize>, len: usize) -> RangeOutOfBounds {
  match try_checked_range(range, len) {
    Err(error) => error,
    Ok(range) => RangeOutOfBounds::new(range.start, range.end, len),
  }
}

/// Uninitialized byte slice.
///
/// Returned by `BufMut::chunk_mut()`, the referenced byte slice may be
/// uninitialized. The wrapper provides safe access without introducing
/// undefined behavior.
///
/// The safety invariants of this wrapper are:
///
///  1. Reading an uninitialized byte of an `UninitSlice` is undefined behavior. Any byte may be
///     uninitialized until an initialized one is written to it, and can be read back after that.
///  2. Writing uninitialized bytes to an `UninitSlice` is undefined behavior.
///
/// The difference between `&mut UninitSlice` and `&mut [MaybeUninit<u8>]` is
/// that it is possible in safe code to write uninitialized bytes to an
/// `&mut [MaybeUninit<u8>]`, which this type prohibits.
///
/// The type, its methods and their contracts are those of `bytes::buf::UninitSlice`. Each method
/// that panics also has a `try_*` twin, which returns an error where it panics, and so does
/// indexing with a range: [`UninitSlice::try_index`] and [`UninitSlice::try_index_mut`].
#[repr(transparent)]
pub struct UninitSlice([MaybeUninit<u8>]);

#[allow(
  clippy::len_without_is_empty,
  reason = "the surface is that of bytes::buf::UninitSlice, which has no is_empty"
)]
impl UninitSlice {
  /// Creates a `&mut UninitSlice` wrapping a slice of initialised memory.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::buf::UninitSlice;
  ///
  /// let mut buffer = [0u8; 64];
  /// let slice = UninitSlice::new(&mut buffer[..]);
  /// ```
  #[inline]
  pub fn new(slice: &mut [u8]) -> &mut UninitSlice {
    // SAFETY: `UninitSlice` is `repr(transparent)` over `[MaybeUninit<u8>]`, which has the layout
    // of `[u8]`, so the casts keep the address and the length. Viewing initialized bytes as
    // possibly uninitialized is sound because the wrapper lets safe code neither read them nor
    // write an uninitialized byte back, so the bytes stay initialized for the `&mut [u8]` they
    // are borrowed from.
    unsafe { &mut *(ptr::from_mut(slice) as *mut [MaybeUninit<u8>] as *mut UninitSlice) }
  }

  /// Creates a `&mut UninitSlice` wrapping a slice of uninitialised memory.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::buf::UninitSlice;
  /// use core::mem::MaybeUninit;
  ///
  /// let mut buffer = [MaybeUninit::uninit(); 64];
  /// let slice = UninitSlice::uninit(&mut buffer[..]);
  ///
  /// let mut vec = Vec::<u8>::with_capacity(1024);
  /// let spare: &mut UninitSlice = vec.spare_capacity_mut().into();
  /// ```
  #[inline]
  pub fn uninit(slice: &mut [MaybeUninit<u8>]) -> &mut UninitSlice {
    // SAFETY: `UninitSlice` is `repr(transparent)` over `[MaybeUninit<u8>]`, so the cast keeps
    // the address, the length and the validity of every byte.
    unsafe { &mut *(ptr::from_mut(slice) as *mut UninitSlice) }
  }

  fn uninit_ref(slice: &[MaybeUninit<u8>]) -> &UninitSlice {
    // SAFETY: As in `uninit`, for a shared borrow.
    unsafe { &*(ptr::from_ref(slice) as *const UninitSlice) }
  }

  /// Create a `&mut UninitSlice` from a pointer and a length.
  ///
  /// # Safety
  ///
  /// The caller must ensure that `ptr` references a valid memory region owned
  /// by the caller representing a byte slice for the duration of `'a`. These
  /// are the requirements of [`slice::from_raw_parts_mut`] for a slice of
  /// `MaybeUninit<u8>`:
  ///
  /// - `ptr` is non-null, even when `len` is zero, and valid for reads and
  ///   writes of `len` bytes, all within one allocation;
  /// - `len` is at most `isize::MAX`;
  /// - nothing else reads or writes those bytes for the lifetime `'a`, through
  ///   any pointer or reference that does not derive from the returned slice,
  ///   which is an exclusive borrow.
  ///
  /// The bytes need not be initialized.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::buf::UninitSlice;
  ///
  /// let mut bytes = *b"hello world";
  /// let ptr = bytes.as_mut_ptr();
  /// let len = bytes.len();
  ///
  /// // SAFETY: `ptr` and `len` cover `bytes`, which nothing else uses while
  /// // `slice` lives.
  /// let slice = unsafe { UninitSlice::from_raw_parts_mut(ptr, len) };
  /// slice.write_byte(0, b'H');
  ///
  /// assert_eq!(&bytes, b"Hello world");
  /// ```
  #[inline]
  pub unsafe fn from_raw_parts_mut<'a>(ptr: *mut u8, len: usize) -> &'a mut UninitSlice {
    // SAFETY: The caller provides `len` bytes at `ptr`, valid and exclusively theirs for `'a`, as
    // `slice::from_raw_parts_mut` requires. `MaybeUninit<u8>` has the layout of `u8` and accepts
    // any byte, initialized or not.
    let maybe_init: &mut [MaybeUninit<u8>] =
      unsafe { slice::from_raw_parts_mut(ptr.cast::<MaybeUninit<u8>>(), len) };
    Self::uninit(maybe_init)
  }

  /// Write a single byte at the specified offset.
  ///
  /// # Panics
  ///
  /// The function panics if `index` is out of bounds. [`UninitSlice::try_write_byte`] returns an
  /// error instead.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::buf::UninitSlice;
  ///
  /// let mut data = [b'f', b'o', b'o'];
  /// let slice = unsafe { UninitSlice::from_raw_parts_mut(data.as_mut_ptr(), 3) };
  ///
  /// slice.write_byte(0, b'b');
  ///
  /// assert_eq!(b"boo", &data[..]);
  /// ```
  #[inline]
  #[track_caller]
  pub fn write_byte(&mut self, index: usize, byte: u8) {
    assert!(index < self.len());

    self.0[index].write(byte);
  }

  /// Copies bytes from `src` into `self`.
  ///
  /// The length of `src` must be the same as `self`.
  ///
  /// # Panics
  ///
  /// The function panics if `src` has a different length than `self`.
  /// [`UninitSlice::try_copy_from_slice`] returns an error instead.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::buf::UninitSlice;
  ///
  /// let mut data = [b'f', b'o', b'o'];
  /// let slice = unsafe { UninitSlice::from_raw_parts_mut(data.as_mut_ptr(), 3) };
  ///
  /// slice.copy_from_slice(b"bar");
  ///
  /// assert_eq!(b"bar", &data[..]);
  /// ```
  #[inline]
  #[track_caller]
  pub fn copy_from_slice(&mut self, src: &[u8]) {
    assert_eq!(self.len(), src.len());

    // SAFETY: Both regions hold `self.len()` bytes, as just asserted. They cannot overlap: `self`
    // is borrowed exclusively and `src` shared. `src` is initialized, so every byte written is.
    unsafe {
      ptr::copy_nonoverlapping(src.as_ptr(), self.as_mut_ptr(), self.len());
    }
  }

  /// Writes a single byte at the specified offset, or returns an error where
  /// [`UninitSlice::write_byte`] panics.
  ///
  /// Returns [`OutOfBounds`] when `index` is not less than `self.len()`, and writes nothing.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::{OutOfBounds, buf::UninitSlice};
  ///
  /// let mut data = [b'f', b'o', b'o'];
  /// let slice = UninitSlice::new(&mut data[..]);
  ///
  /// assert_eq!(slice.try_write_byte(0, b'b'), Ok(()));
  /// assert_eq!(slice.try_write_byte(3, b'!'), Err(OutOfBounds::new(3, 3)));
  ///
  /// assert_eq!(b"boo", &data[..]);
  /// ```
  #[inline]
  pub fn try_write_byte(&mut self, index: usize, byte: u8) -> Result<(), OutOfBounds> {
    let len = self.len();
    if index >= len {
      return Err(OutOfBounds::new(index, len));
    }
    self.write_byte(index, byte);
    Ok(())
  }

  /// Copies bytes from `src` into `self`, or returns an error where
  /// [`UninitSlice::copy_from_slice`] panics.
  ///
  /// Returns [`LengthMismatch`] when `src` has a different length than `self`, and writes
  /// nothing.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::{LengthMismatch, buf::UninitSlice};
  ///
  /// let mut data = [b'f', b'o', b'o'];
  /// let slice = UninitSlice::new(&mut data[..]);
  ///
  /// assert_eq!(
  ///     slice.try_copy_from_slice(b"ba"),
  ///     Err(LengthMismatch { expected: 3, found: 2 })
  /// );
  /// assert_eq!(slice.try_copy_from_slice(b"bar"), Ok(()));
  ///
  /// assert_eq!(b"bar", &data[..]);
  /// ```
  #[inline]
  pub fn try_copy_from_slice(&mut self, src: &[u8]) -> Result<(), LengthMismatch> {
    let expected = self.len();
    if src.len() != expected {
      return Err(LengthMismatch {
        expected,
        found: src.len(),
      });
    }
    self.copy_from_slice(src);
    Ok(())
  }

  /// Returns the bytes in `range`, or an error where indexing with it panics.
  ///
  /// `range` is any of the range types that index a slice, and the check is the slice's own.
  /// Returns [`RangeOutOfBounds`] where it refuses the range: one that is reversed, ends past
  /// `self.len()` or past `usize::MAX`, or an exhausted `RangeInclusive` whose end is the length.
  /// The error reports the endpoints that the range's bounds read.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::{RangeOutOfBounds, buf::UninitSlice};
  ///
  /// let mut data = [0, 1, 2];
  /// let slice = UninitSlice::new(&mut data[..]);
  ///
  /// assert_eq!(slice.try_index(1..).map(UninitSlice::len), Ok(2));
  /// assert_eq!(
  ///     slice.try_index(..4).map(UninitSlice::len),
  ///     Err(RangeOutOfBounds::new(0, 4, 3))
  /// );
  /// ```
  #[inline]
  pub fn try_index<R>(&self, range: R) -> Result<&UninitSlice, RangeOutOfBounds>
  where
    R: RangeBounds<usize> + SliceIndex<[MaybeUninit<u8>], Output = [MaybeUninit<u8>]> + Clone,
  {
    let len = self.len();
    match self.0.get(range.clone()) {
      Some(slice) => Ok(UninitSlice::uninit_ref(slice)),
      None => Err(refused_range(range, len)),
    }
  }

  /// Returns the bytes in `range` for writing, or an error where indexing with it panics.
  ///
  /// Returns [`RangeOutOfBounds`] as [`UninitSlice::try_index`] does.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::buf::UninitSlice;
  ///
  /// let mut data = [0, 1, 2];
  /// let slice = UninitSlice::new(&mut data[..]);
  ///
  /// slice.try_index_mut(1..).unwrap().copy_from_slice(b"ab");
  /// assert!(slice.try_index_mut(2..1).is_err());
  ///
  /// assert_eq!(data, [0, b'a', b'b']);
  /// ```
  #[inline]
  pub fn try_index_mut<R>(&mut self, range: R) -> Result<&mut UninitSlice, RangeOutOfBounds>
  where
    R: RangeBounds<usize> + SliceIndex<[MaybeUninit<u8>], Output = [MaybeUninit<u8>]> + Clone,
  {
    let len = self.len();
    match self.0.get_mut(range.clone()) {
      Some(slice) => Ok(UninitSlice::uninit(slice)),
      None => Err(refused_range(range, len)),
    }
  }

  /// Return a raw pointer to the slice's buffer.
  ///
  /// # Safety
  ///
  /// The caller **must not** read a byte that may still be uninitialized, and **must not** write
  /// **uninitialized** bytes to the slice either. A byte that the caller has written may be read
  /// back.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::buf::UninitSlice;
  ///
  /// let mut data = [0, 1, 2];
  /// let slice = UninitSlice::new(&mut data[..]);
  /// let ptr = slice.as_mut_ptr();
  /// ```
  #[inline]
  pub fn as_mut_ptr(&mut self) -> *mut u8 {
    self.0.as_mut_ptr().cast()
  }

  /// Return a `&mut [MaybeUninit<u8>]` to this slice's buffer.
  ///
  /// # Safety
  ///
  /// The caller **must not** read a byte that may still be uninitialized, and **must not** write
  /// **uninitialized** bytes to the slice either. A byte that the caller has written may be read
  /// back. This is because the `BufMut` implementation that created the `UninitSlice` knows which
  /// parts are initialized, and the caller knows only what it wrote. Writing uninitialized
  /// bytes to the slice may cause the `BufMut` to read those bytes and trigger undefined
  /// behavior.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::buf::UninitSlice;
  ///
  /// let mut data = [0, 1, 2];
  /// let slice = UninitSlice::new(&mut data[..]);
  /// unsafe {
  ///     let uninit_slice = slice.as_uninit_slice_mut();
  /// };
  /// ```
  #[inline]
  pub unsafe fn as_uninit_slice_mut(&mut self) -> &mut [MaybeUninit<u8>] {
    &mut self.0
  }

  /// Returns the number of bytes in the slice.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::buf::UninitSlice;
  ///
  /// let mut data = [0, 1, 2];
  /// let len = UninitSlice::new(&mut data[..]).len();
  ///
  /// assert_eq!(len, 3);
  /// ```
  #[inline]
  pub fn len(&self) -> usize {
    self.0.len()
  }
}

impl fmt::Debug for UninitSlice {
  fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt.debug_struct("UninitSlice[...]").finish()
  }
}

impl<'a> From<&'a mut [u8]> for &'a mut UninitSlice {
  #[inline]
  fn from(slice: &'a mut [u8]) -> Self {
    UninitSlice::new(slice)
  }
}

impl<'a> From<&'a mut [MaybeUninit<u8>]> for &'a mut UninitSlice {
  #[inline]
  fn from(slice: &'a mut [MaybeUninit<u8>]) -> Self {
    UninitSlice::uninit(slice)
  }
}

macro_rules! impl_index {
  ($($t:ty),*) => {
    $(
      impl Index<$t> for UninitSlice {
        type Output = UninitSlice;

        #[inline]
        fn index(&self, index: $t) -> &UninitSlice {
          UninitSlice::uninit_ref(&self.0[index])
        }
      }

      impl IndexMut<$t> for UninitSlice {
        #[inline]
        fn index_mut(&mut self, index: $t) -> &mut UninitSlice {
          UninitSlice::uninit(&mut self.0[index])
        }
      }
    )*
  };
}

impl_index!(
  Range<usize>,
  RangeFrom<usize>,
  RangeFull,
  RangeInclusive<usize>,
  RangeTo<usize>,
  RangeToInclusive<usize>
);
