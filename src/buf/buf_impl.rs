use super::{
  Chain, Take, copy_bytes, copy_to_bytes_check, fell_by, panic_advance, panic_copy_to_bytes,
  panic_does_not_fit,
};
#[cfg(feature = "std")]
use super::{IO_SLICE_MAX, Reader, io_slices};
use crate::{
  Bytes, BytesMut,
  error::{
    InvalidIntegerLength, OutOfBounds, TryCopyToBytesError, TryGetError, TryGetIntegerError,
  },
};
#[cfg(any(feature = "std", feature = "alloc"))]
use core::alloc::Allocator;
#[cfg(any(feature = "std", feature = "alloc"))]
use std::boxed::Box;
#[cfg(feature = "std")]
use std::io::IoSlice;

// The next `N` bytes of `buf`, taken from its current chunk when that holds them all and copied
// across chunks otherwise, through the twin of `copy_to_slice`, which refuses a source that
// breaks its contract. The fixed-width getters and their twins share it.
#[inline]
fn get_array<B: Buf + ?Sized, const N: usize>(buf: &mut B) -> Result<[u8; N], TryGetError> {
  let available = buf.remaining();
  if available < N {
    return Err(TryGetError {
      requested: N,
      available,
    });
  }
  if let Some(&array) = buf.chunk().first_chunk::<N>() {
    buf.advance(N);
    return Ok(array);
  }
  let mut array = [0; N];
  buf.try_copy_to_slice(&mut array)?;
  Ok(array)
}

// https://en.wikipedia.org/wiki/Sign_extension
fn sign_extend(val: u64, nbytes: usize) -> i64 {
  debug_assert!(nbytes <= 8, "nbytes must be in [0, 8]");
  if nbytes == 0 {
    // avoid `val << 64` panic
    0
  } else {
    let shift = (8 - nbytes) * 8;
    (val << shift) as i64 >> shift
  }
}

// A fixed-width getter and its twin, in one byte order.
macro_rules! get {
  ($typ:ident, $size:literal, $order:literal, $get:ident, $try_get:ident, $conv:ident) => {
    #[doc = concat!(
          "Gets a `", stringify!($typ), "` from `self` in ", $order, " byte order."
        )]
    ///
    #[doc = concat!("The current position is advanced by ", stringify!($size), ".")]
    ///
    /// # Panics
    ///
    /// This function panics if there is not enough remaining data in `self`.
    #[doc = concat!("[`Buf::", stringify!($try_get), "`] returns an error instead.")]
    #[inline]
    fn $get(&mut self) -> $typ {
      match get_array::<Self, { $size }>(self) {
        Ok(bytes) => $typ::$conv(bytes),
        Err(error) => panic_advance(&error),
      }
    }

    #[doc = concat!(
          "Gets a `", stringify!($typ), "` from `self` in ", $order, " byte order, or returns an ",
          "error where [`Buf::", stringify!($get), "`] panics."
        )]
    ///
    #[doc = concat!("The current position is advanced by ", stringify!($size), ".")]
    ///
    /// Returns `Err(TryGetError)` when there are not enough remaining bytes to read the value,
    /// and leaves `self` unchanged.
    #[inline]
    fn $try_get(&mut self) -> Result<$typ, TryGetError> {
      get_array::<Self, { $size }>(self).map($typ::$conv)
    }
  };
}

// A floating-point getter and its twin, on the integer getters of the same width.
macro_rules! get_float {
  ($typ:ident, $order:literal, $get:ident, $try_get:ident, $get_bits:ident, $try_get_bits:ident) => {
    #[doc = concat!(
          "Gets an IEEE754 `", stringify!($typ), "` from `self` in ", $order, " byte order."
        )]
    ///
    #[doc = concat!(
          "The current position is advanced by ", stringify!($typ), "'s size, as [`Buf::",
          stringify!($get_bits), "`] advances it."
        )]
    ///
    /// # Panics
    ///
    /// This function panics if there is not enough remaining data in `self`.
    #[doc = concat!("[`Buf::", stringify!($try_get), "`] returns an error instead.")]
    #[inline]
    fn $get(&mut self) -> $typ {
      $typ::from_bits(self.$get_bits())
    }

    #[doc = concat!(
          "Gets an IEEE754 `", stringify!($typ), "` from `self` in ", $order, " byte order, or ",
          "returns an error where [`Buf::", stringify!($get), "`] panics."
        )]
    ///
    /// Returns `Err(TryGetError)` when there are not enough remaining bytes to read the value,
    /// and leaves `self` unchanged.
    #[inline]
    fn $try_get(&mut self) -> Result<$typ, TryGetError> {
      Ok($typ::from_bits(self.$try_get_bits()?))
    }
  };
}

/// Read bytes from a buffer.
///
/// A buffer stores bytes in memory such that read operations are infallible.
/// The underlying storage may or may not be in contiguous memory. A `Buf` value
/// is a cursor into the buffer. Reading from `Buf` advances the cursor
/// position. It can be thought of as an efficient `Iterator` for collections of
/// bytes.
///
/// The simplest `Buf` is a `&[u8]`.
///
/// ```
/// use packvec::Buf;
///
/// let mut buf = &b"hello world"[..];
///
/// assert_eq!(b'h', buf.get_u8());
/// assert_eq!(b'e', buf.get_u8());
/// assert_eq!(b'l', buf.get_u8());
///
/// let mut rest = [0; 8];
/// buf.copy_to_slice(&mut rest);
///
/// assert_eq!(&rest[..], &b"lo world"[..]);
/// ```
///
/// The trait is that of `bytes::Buf`: the same methods, defaults and panics. Each method that
/// panics on its arguments has a `try_*` twin that returns an error instead, and the
/// variable-width integer twins, such as [`Buf::try_get_uint`], also return an error for a byte
/// count past 8, where those of `bytes` panic. `&mut dyn Buf` works, as with `bytes`.
pub trait Buf {
  /// Returns the number of bytes between the current position and the end of
  /// the buffer.
  ///
  /// This value is greater than or equal to the length of the slice returned
  /// by `chunk()`.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::Buf;
  ///
  /// let mut buf = &b"hello world"[..];
  ///
  /// assert_eq!(buf.remaining(), 11);
  ///
  /// buf.get_u8();
  ///
  /// assert_eq!(buf.remaining(), 10);
  /// ```
  ///
  /// # Implementer notes
  ///
  /// Implementations of `remaining` should ensure that the return value does
  /// not change unless a call is made to `advance` or any other function that
  /// is documented to change the `Buf`'s current position.
  fn remaining(&self) -> usize;

  /// Returns a slice starting at the current position and of length between 0
  /// and `Buf::remaining()`. Note that this *can* return a shorter slice (this
  /// allows non-continuous internal representation).
  ///
  /// This is a lower level function. Most operations are done with other
  /// functions.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::Buf;
  ///
  /// let mut buf = &b"hello world"[..];
  ///
  /// assert_eq!(buf.chunk(), &b"hello world"[..]);
  ///
  /// buf.advance(6);
  ///
  /// assert_eq!(buf.chunk(), &b"world"[..]);
  /// ```
  ///
  /// # Implementer notes
  ///
  /// This function should never panic. `chunk()` should return an empty
  /// slice **if and only if** `remaining()` returns 0. In other words,
  /// `chunk()` returning an empty slice implies that `remaining()` will
  /// return 0 and `remaining()` returning 0 implies that `chunk()` will
  /// return an empty slice.
  fn chunk(&self) -> &[u8];

  /// Fills `dst` with potentially multiple slices starting at `self`'s
  /// current position.
  ///
  /// If the `Buf` is backed by disjoint slices of bytes, `chunk_vectored` enables
  /// fetching more than one slice at once. `dst` is a slice of `IoSlice`
  /// references, enabling the slice to be directly used with `writev`
  /// without any further conversion. The sum of the lengths of all the
  /// buffers written to `dst` will be less than or equal to `Buf::remaining()`.
  ///
  /// The entries in `dst` will be overwritten, but the data **contained** by
  /// the slices **will not** be modified. The return value is the number of
  /// slices written to `dst`. If `Buf::remaining()` is non-zero, then this
  /// writes at least one non-empty slice to `dst`.
  ///
  /// This is a lower level function. Most operations are done with other
  /// functions.
  ///
  /// # Implementer notes
  ///
  /// This function should never panic. Once the end of the buffer is reached,
  /// i.e., `Buf::remaining` returns 0, calls to `chunk_vectored` must return 0
  /// without mutating `dst`.
  ///
  /// Implementations should also take care to properly handle being called
  /// with `dst` being a zero length slice.
  ///
  /// The default writes `chunk()`, in several slices where one `IoSlice` cannot hold it: on
  /// Windows and UEFI an `IoSlice` holds at most `u32::MAX` bytes, and `bytes` panics past that.
  #[cfg(feature = "std")]
  fn chunks_vectored<'a>(&'a self, dst: &mut [IoSlice<'a>]) -> usize {
    if dst.is_empty() {
      return 0;
    }

    if self.has_remaining() {
      io_slices(&[self.chunk()], dst, IO_SLICE_MAX)
    } else {
      0
    }
  }

  /// Advance the internal cursor of the Buf
  ///
  /// The next call to `chunk()` will return a slice starting `cnt` bytes
  /// further into the underlying buffer.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::Buf;
  ///
  /// let mut buf = &b"hello world"[..];
  ///
  /// assert_eq!(buf.chunk(), &b"hello world"[..]);
  ///
  /// buf.advance(6);
  ///
  /// assert_eq!(buf.chunk(), &b"world"[..]);
  /// ```
  ///
  /// # Panics
  ///
  /// This function **may** panic if `cnt > self.remaining()`.
  /// [`Buf::try_advance`] returns an error instead.
  ///
  /// # Implementer notes
  ///
  /// It is recommended for implementations of `advance` to panic if `cnt >
  /// self.remaining()`. If the implementation does not panic, the call must
  /// behave as if `cnt == self.remaining()`.
  ///
  /// A call with `cnt == 0` should never panic and be a no-op.
  fn advance(&mut self, cnt: usize);

  /// Advances the internal cursor, as [`Buf::advance`] does, or returns an error where that
  /// method may panic.
  ///
  /// Returns [`OutOfBounds`] when `cnt > self.remaining()`, and leaves `self` unchanged.
  /// Otherwise it calls [`Buf::advance`]. The byte handles' own `try_advance` returns the same
  /// error.
  ///
  /// The default refuses exactly where the contract of `advance` allows it to panic, whatever a
  /// given implementation's `advance` does there. An `advance` that clamps past `remaining()`
  /// instead, as the contract also allows, succeeds where this method refuses: an implementation
  /// whose `advance` clamps, and whose twin should match it, overrides `try_advance`. [`Take`]
  /// and [`Chain`] keep the default, so over a buffer that clamps, their `try_advance` refuses an
  /// advance that their `advance` accepts.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::{Buf, OutOfBounds};
  ///
  /// let mut buf = &b"hello"[..];
  ///
  /// assert_eq!(buf.try_advance(2), Ok(()));
  /// assert_eq!(buf.try_advance(4), Err(OutOfBounds::new(4, 3)));
  /// assert_eq!(buf.chunk(), &b"llo"[..]);
  /// ```
  #[inline]
  fn try_advance(&mut self, cnt: usize) -> Result<(), OutOfBounds> {
    let available = self.remaining();
    if cnt > available {
      return Err(OutOfBounds::new(cnt, available));
    }
    self.advance(cnt);
    Ok(())
  }

  /// Returns true if there are any more bytes to consume
  ///
  /// This is equivalent to `self.remaining() != 0`.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::Buf;
  ///
  /// let mut buf = &b"a"[..];
  ///
  /// assert!(buf.has_remaining());
  ///
  /// buf.get_u8();
  ///
  /// assert!(!buf.has_remaining());
  /// ```
  fn has_remaining(&self) -> bool {
    self.remaining() > 0
  }

  /// Copies bytes from `self` into `dst`.
  ///
  /// The cursor is advanced by the number of bytes copied. `self` must have
  /// enough remaining bytes to fill `dst`.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::Buf;
  ///
  /// let mut buf = &b"hello world"[..];
  /// let mut dst = [0; 5];
  ///
  /// buf.copy_to_slice(&mut dst);
  /// assert_eq!(&b"hello"[..], &dst);
  /// assert_eq!(6, buf.remaining());
  /// ```
  ///
  /// # Panics
  ///
  /// This function panics if `self.remaining() < dst.len()`, and where the copy stops on a
  /// buffer that breaks its contract, as [`Buf::try_copy_to_slice`] describes.
  /// `try_copy_to_slice` returns an error instead.
  fn copy_to_slice(&mut self, dst: &mut [u8]) {
    if let Err(error) = self.try_copy_to_slice(dst) {
      panic_advance(&error)
    }
  }

  /// Copies bytes from `self` into `dst`, or returns an error where [`Buf::copy_to_slice`]
  /// panics.
  ///
  /// The cursor is advanced by the number of bytes copied.
  ///
  /// Returns `Err(TryGetError)` when there are not enough remaining bytes to fill `dst`, and
  /// leaves `self` unchanged.
  ///
  /// A buffer that yields an empty chunk while it reports bytes, or whose `remaining` does not
  /// fall by exactly the bytes it gave, breaks its contract: the copy stops there with the
  /// error, which holds the bytes `dst` still needs and the count the buffer reports, after the
  /// bytes it copied. A count of `usize::MAX` can be a saturated one, as a `Chain`'s is, which
  /// stays there as bytes go: from it, any count of at least `usize::MAX` less the bytes given
  /// passes, and the first count below it is checked from then on. The copy takes no more than
  /// `dst` holds.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::{Buf, TryGetError};
  ///
  /// let mut buf = &b"hello world"[..];
  /// let mut dst = [0; 5];
  ///
  /// assert_eq!(Ok(()), buf.try_copy_to_slice(&mut dst));
  /// assert_eq!(&b"hello"[..], &dst);
  /// assert_eq!(6, buf.remaining());
  ///
  /// let mut dst = [0; 12];
  /// assert_eq!(
  ///   Err(TryGetError { requested: 12, available: 6 }),
  ///   buf.try_copy_to_slice(&mut dst)
  /// );
  /// assert_eq!(6, buf.remaining());
  /// ```
  fn try_copy_to_slice(&mut self, mut dst: &mut [u8]) -> Result<(), TryGetError> {
    let mut count = self.remaining();
    if count < dst.len() {
      return Err(TryGetError {
        requested: dst.len(),
        available: count,
      });
    }

    while !dst.is_empty() {
      let src = self.chunk();
      let cnt = usize::min(src.len(), dst.len());
      if cnt == 0 {
        return Err(TryGetError {
          requested: dst.len(),
          available: self.remaining(),
        });
      }

      dst[..cnt].copy_from_slice(&src[..cnt]);
      dst = &mut dst[cnt..];

      self.advance(cnt);
      let next = self.remaining();
      if !fell_by(count, next, cnt) {
        return Err(TryGetError {
          requested: dst.len(),
          available: next,
        });
      }
      count = next;
    }
    Ok(())
  }

  /// Gets an unsigned 8 bit integer from `self`.
  ///
  /// The current position is advanced by 1.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::Buf;
  ///
  /// let mut buf = &b"\x08 hello"[..];
  /// assert_eq!(8, buf.get_u8());
  /// ```
  ///
  /// # Panics
  ///
  /// This function panics if there is no more remaining data in `self`.
  /// [`Buf::try_get_u8`] returns an error instead.
  fn get_u8(&mut self) -> u8 {
    if self.remaining() < 1 {
      panic_advance(&TryGetError {
        requested: 1,
        available: 0,
      })
    }
    let ret = self.chunk()[0];
    self.advance(1);
    ret
  }

  /// Gets an unsigned 8 bit integer from `self`, or returns an error where [`Buf::get_u8`]
  /// panics.
  ///
  /// The current position is advanced by 1.
  ///
  /// Returns `Err(TryGetError)` when there are not enough remaining bytes to read the value.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::{Buf, TryGetError};
  ///
  /// let mut buf = &b"\x08 hello"[..];
  /// assert_eq!(Ok(0x08_u8), buf.try_get_u8());
  /// assert_eq!(6, buf.remaining());
  ///
  /// let mut buf = &b""[..];
  /// assert_eq!(Err(TryGetError { requested: 1, available: 0 }), buf.try_get_u8());
  /// ```
  fn try_get_u8(&mut self) -> Result<u8, TryGetError> {
    // An empty chunk while bytes remain breaks the contract of the buffer, and is refused as
    // well.
    match self.chunk().first() {
      Some(&ret) if self.remaining() >= 1 => {
        self.advance(1);
        Ok(ret)
      }
      _ => Err(TryGetError {
        requested: 1,
        available: self.remaining(),
      }),
    }
  }

  /// Gets a signed 8 bit integer from `self`.
  ///
  /// The current position is advanced by 1.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::Buf;
  ///
  /// let mut buf = &b"\x08 hello"[..];
  /// assert_eq!(8, buf.get_i8());
  /// ```
  ///
  /// # Panics
  ///
  /// This function panics if there is no more remaining data in `self`.
  /// [`Buf::try_get_i8`] returns an error instead.
  fn get_i8(&mut self) -> i8 {
    if self.remaining() < 1 {
      panic_advance(&TryGetError {
        requested: 1,
        available: 0,
      });
    }
    let ret = self.chunk()[0] as i8;
    self.advance(1);
    ret
  }

  /// Gets a signed 8 bit integer from `self`, or returns an error where [`Buf::get_i8`] panics.
  ///
  /// The current position is advanced by 1.
  ///
  /// Returns `Err(TryGetError)` when there are not enough remaining bytes to read the value.
  fn try_get_i8(&mut self) -> Result<i8, TryGetError> {
    self.try_get_u8().map(|byte| byte as i8)
  }

  get!(u16, 2, "big-endian", get_u16, try_get_u16, from_be_bytes);
  get!(
    u16,
    2,
    "little-endian",
    get_u16_le,
    try_get_u16_le,
    from_le_bytes
  );
  get!(
    u16,
    2,
    "native-endian",
    get_u16_ne,
    try_get_u16_ne,
    from_ne_bytes
  );
  get!(i16, 2, "big-endian", get_i16, try_get_i16, from_be_bytes);
  get!(
    i16,
    2,
    "little-endian",
    get_i16_le,
    try_get_i16_le,
    from_le_bytes
  );
  get!(
    i16,
    2,
    "native-endian",
    get_i16_ne,
    try_get_i16_ne,
    from_ne_bytes
  );
  get!(u32, 4, "big-endian", get_u32, try_get_u32, from_be_bytes);
  get!(
    u32,
    4,
    "little-endian",
    get_u32_le,
    try_get_u32_le,
    from_le_bytes
  );
  get!(
    u32,
    4,
    "native-endian",
    get_u32_ne,
    try_get_u32_ne,
    from_ne_bytes
  );
  get!(i32, 4, "big-endian", get_i32, try_get_i32, from_be_bytes);
  get!(
    i32,
    4,
    "little-endian",
    get_i32_le,
    try_get_i32_le,
    from_le_bytes
  );
  get!(
    i32,
    4,
    "native-endian",
    get_i32_ne,
    try_get_i32_ne,
    from_ne_bytes
  );
  get!(u64, 8, "big-endian", get_u64, try_get_u64, from_be_bytes);
  get!(
    u64,
    8,
    "little-endian",
    get_u64_le,
    try_get_u64_le,
    from_le_bytes
  );
  get!(
    u64,
    8,
    "native-endian",
    get_u64_ne,
    try_get_u64_ne,
    from_ne_bytes
  );
  get!(i64, 8, "big-endian", get_i64, try_get_i64, from_be_bytes);
  get!(
    i64,
    8,
    "little-endian",
    get_i64_le,
    try_get_i64_le,
    from_le_bytes
  );
  get!(
    i64,
    8,
    "native-endian",
    get_i64_ne,
    try_get_i64_ne,
    from_ne_bytes
  );
  get!(
    u128,
    16,
    "big-endian",
    get_u128,
    try_get_u128,
    from_be_bytes
  );
  get!(
    u128,
    16,
    "little-endian",
    get_u128_le,
    try_get_u128_le,
    from_le_bytes
  );
  get!(
    u128,
    16,
    "native-endian",
    get_u128_ne,
    try_get_u128_ne,
    from_ne_bytes
  );
  get!(
    i128,
    16,
    "big-endian",
    get_i128,
    try_get_i128,
    from_be_bytes
  );
  get!(
    i128,
    16,
    "little-endian",
    get_i128_le,
    try_get_i128_le,
    from_le_bytes
  );
  get!(
    i128,
    16,
    "native-endian",
    get_i128_ne,
    try_get_i128_ne,
    from_ne_bytes
  );

  /// Gets an unsigned n-byte integer from `self` in big-endian byte order.
  ///
  /// The current position is advanced by `nbytes`.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::Buf;
  ///
  /// let mut buf = &b"\x01\x02\x03 hello"[..];
  /// assert_eq!(0x010203, buf.get_uint(3));
  /// ```
  ///
  /// # Panics
  ///
  /// This function panics if there is not enough remaining data in `self`, or
  /// if `nbytes` is greater than 8. [`Buf::try_get_uint`] returns an error instead.
  fn get_uint(&mut self, nbytes: usize) -> u64 {
    let slice_at = match 8_usize.checked_sub(nbytes) {
      Some(slice_at) => slice_at,
      None => panic_does_not_fit(8, nbytes),
    };
    let mut buf = [0; 8];
    if let Err(error) = self.try_copy_to_slice(&mut buf[slice_at..]) {
      panic_advance(&error)
    }
    u64::from_be_bytes(buf)
  }

  /// Gets an unsigned n-byte integer from `self` in big-endian byte order, or returns an error
  /// where [`Buf::get_uint`] panics.
  ///
  /// The current position is advanced by `nbytes`.
  ///
  /// Returns [`TryGetIntegerError::InvalidLength`] when `nbytes` is greater than 8, and
  /// [`TryGetIntegerError::NotEnoughBytes`] when there are not enough remaining bytes to read the
  /// value. Either leaves `self` unchanged.
  ///
  /// `bytes::Buf::try_get_uint` panics where `nbytes` is greater than 8, and returns a
  /// `TryGetError`: this is a departure from `bytes`, so that no twin panics.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::{Buf, InvalidIntegerLength, TryGetError, TryGetIntegerError};
  ///
  /// let mut buf = &b"\x01\x02\x03 hello"[..];
  /// assert_eq!(Ok(0x010203_u64), buf.try_get_uint(3));
  /// assert_eq!(6, buf.remaining());
  ///
  /// let mut buf = &b"\x01\x02\x03"[..];
  /// assert_eq!(
  ///   Err(TryGetIntegerError::NotEnoughBytes(TryGetError { requested: 4, available: 3 })),
  ///   buf.try_get_uint(4)
  /// );
  /// assert_eq!(
  ///   Err(TryGetIntegerError::InvalidLength(InvalidIntegerLength::new(9))),
  ///   buf.try_get_uint(9)
  /// );
  /// assert_eq!(3, buf.remaining());
  /// ```
  fn try_get_uint(&mut self, nbytes: usize) -> Result<u64, TryGetIntegerError> {
    let slice_at = 8_usize
      .checked_sub(nbytes)
      .ok_or(InvalidIntegerLength::new(nbytes))?;
    let mut buf = [0; 8];
    self.try_copy_to_slice(&mut buf[slice_at..])?;
    Ok(u64::from_be_bytes(buf))
  }

  /// Gets an unsigned n-byte integer from `self` in little-endian byte order.
  ///
  /// The current position is advanced by `nbytes`.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::Buf;
  ///
  /// let mut buf = &b"\x03\x02\x01 hello"[..];
  /// assert_eq!(0x010203, buf.get_uint_le(3));
  /// ```
  ///
  /// # Panics
  ///
  /// This function panics if there is not enough remaining data in `self`, or
  /// if `nbytes` is greater than 8. [`Buf::try_get_uint_le`] returns an error instead.
  fn get_uint_le(&mut self, nbytes: usize) -> u64 {
    let mut buf = [0; 8];
    let subslice = match buf.get_mut(..nbytes) {
      Some(subslice) => subslice,
      None => panic_does_not_fit(8, nbytes),
    };
    if let Err(error) = self.try_copy_to_slice(subslice) {
      panic_advance(&error)
    }
    u64::from_le_bytes(buf)
  }

  /// Gets an unsigned n-byte integer from `self` in little-endian byte order, or returns an
  /// error where [`Buf::get_uint_le`] panics.
  ///
  /// The current position is advanced by `nbytes`. The errors are those of
  /// [`Buf::try_get_uint`].
  fn try_get_uint_le(&mut self, nbytes: usize) -> Result<u64, TryGetIntegerError> {
    let mut buf = [0; 8];
    let subslice = buf
      .get_mut(..nbytes)
      .ok_or(InvalidIntegerLength::new(nbytes))?;
    self.try_copy_to_slice(subslice)?;
    Ok(u64::from_le_bytes(buf))
  }

  /// Gets an unsigned n-byte integer from `self` in native-endian byte order.
  ///
  /// The current position is advanced by `nbytes`.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::Buf;
  ///
  /// let mut buf: &[u8] = match cfg!(target_endian = "big") {
  ///     true => b"\x01\x02\x03 hello",
  ///     false => b"\x03\x02\x01 hello",
  /// };
  /// assert_eq!(0x010203, buf.get_uint_ne(3));
  /// ```
  ///
  /// # Panics
  ///
  /// This function panics if there is not enough remaining data in `self`, or
  /// if `nbytes` is greater than 8. [`Buf::try_get_uint_ne`] returns an error instead.
  fn get_uint_ne(&mut self, nbytes: usize) -> u64 {
    if cfg!(target_endian = "big") {
      self.get_uint(nbytes)
    } else {
      self.get_uint_le(nbytes)
    }
  }

  /// Gets an unsigned n-byte integer from `self` in native-endian byte order, or returns an
  /// error where [`Buf::get_uint_ne`] panics.
  ///
  /// The current position is advanced by `nbytes`. The errors are those of
  /// [`Buf::try_get_uint`].
  fn try_get_uint_ne(&mut self, nbytes: usize) -> Result<u64, TryGetIntegerError> {
    if cfg!(target_endian = "big") {
      self.try_get_uint(nbytes)
    } else {
      self.try_get_uint_le(nbytes)
    }
  }

  /// Gets a signed n-byte integer from `self` in big-endian byte order.
  ///
  /// The current position is advanced by `nbytes`.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::Buf;
  ///
  /// let mut buf = &b"\x01\x02\x03 hello"[..];
  /// assert_eq!(0x010203, buf.get_int(3));
  /// ```
  ///
  /// # Panics
  ///
  /// This function panics if there is not enough remaining data in `self`, or
  /// if `nbytes` is greater than 8. [`Buf::try_get_int`] returns an error instead.
  fn get_int(&mut self, nbytes: usize) -> i64 {
    sign_extend(self.get_uint(nbytes), nbytes)
  }

  /// Gets a signed n-byte integer from `self` in big-endian byte order, or returns an error
  /// where [`Buf::get_int`] panics.
  ///
  /// The current position is advanced by `nbytes`. The errors are those of
  /// [`Buf::try_get_uint`].
  fn try_get_int(&mut self, nbytes: usize) -> Result<i64, TryGetIntegerError> {
    Ok(sign_extend(self.try_get_uint(nbytes)?, nbytes))
  }

  /// Gets a signed n-byte integer from `self` in little-endian byte order.
  ///
  /// The current position is advanced by `nbytes`.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::Buf;
  ///
  /// let mut buf = &b"\x03\x02\x01 hello"[..];
  /// assert_eq!(0x010203, buf.get_int_le(3));
  /// ```
  ///
  /// # Panics
  ///
  /// This function panics if there is not enough remaining data in `self`, or
  /// if `nbytes` is greater than 8. [`Buf::try_get_int_le`] returns an error instead.
  fn get_int_le(&mut self, nbytes: usize) -> i64 {
    sign_extend(self.get_uint_le(nbytes), nbytes)
  }

  /// Gets a signed n-byte integer from `self` in little-endian byte order, or returns an error
  /// where [`Buf::get_int_le`] panics.
  ///
  /// The current position is advanced by `nbytes`. The errors are those of
  /// [`Buf::try_get_uint`].
  fn try_get_int_le(&mut self, nbytes: usize) -> Result<i64, TryGetIntegerError> {
    Ok(sign_extend(self.try_get_uint_le(nbytes)?, nbytes))
  }

  /// Gets a signed n-byte integer from `self` in native-endian byte order.
  ///
  /// The current position is advanced by `nbytes`.
  ///
  /// # Panics
  ///
  /// This function panics if there is not enough remaining data in `self`, or
  /// if `nbytes` is greater than 8. [`Buf::try_get_int_ne`] returns an error instead.
  fn get_int_ne(&mut self, nbytes: usize) -> i64 {
    if cfg!(target_endian = "big") {
      self.get_int(nbytes)
    } else {
      self.get_int_le(nbytes)
    }
  }

  /// Gets a signed n-byte integer from `self` in native-endian byte order, or returns an error
  /// where [`Buf::get_int_ne`] panics.
  ///
  /// The current position is advanced by `nbytes`. The errors are those of
  /// [`Buf::try_get_uint`].
  fn try_get_int_ne(&mut self, nbytes: usize) -> Result<i64, TryGetIntegerError> {
    if cfg!(target_endian = "big") {
      self.try_get_int(nbytes)
    } else {
      self.try_get_int_le(nbytes)
    }
  }

  get_float!(
    f32,
    "big-endian",
    get_f32,
    try_get_f32,
    get_u32,
    try_get_u32
  );
  get_float!(
    f32,
    "little-endian",
    get_f32_le,
    try_get_f32_le,
    get_u32_le,
    try_get_u32_le
  );
  get_float!(
    f32,
    "native-endian",
    get_f32_ne,
    try_get_f32_ne,
    get_u32_ne,
    try_get_u32_ne
  );
  get_float!(
    f64,
    "big-endian",
    get_f64,
    try_get_f64,
    get_u64,
    try_get_u64
  );
  get_float!(
    f64,
    "little-endian",
    get_f64_le,
    try_get_f64_le,
    get_u64_le,
    try_get_u64_le
  );
  get_float!(
    f64,
    "native-endian",
    get_f64_ne,
    try_get_f64_ne,
    get_u64_ne,
    try_get_u64_ne
  );

  /// Consumes `len` bytes inside self and returns new instance of `Bytes`
  /// with this data.
  ///
  /// This function may be optimized by the underlying type to avoid actual
  /// copies. For example, `Bytes` implementation will do a shallow copy
  /// (ref-count increment).
  ///
  /// The [`Bytes`] is one of the default allocator, which alone may free its storage. What is said
  /// below of the handles of this crate holds for a handle over that allocator. One over any other
  /// copies a frame out of its heap block, and names the free way in its own docs.
  ///
  /// The default copies the bytes into a new [`Bytes`]: inline when they fit there, and into
  /// shared storage otherwise. Shared storage needs `alloc` or `std` and shared ownership, which
  /// native pointer-width atomics or the `extra-platforms` feature provide. Without it a newly
  /// copied `Bytes` holds only the inline capacity. That limits a copy, not every `Bytes`: one
  /// over static storage holds any length, and the `copy_to_bytes` of a byte `Vec` of any budget
  /// over static or shared storage splits a frame off it without copying. That of a `LocalVec`
  /// copies, and that of a `VecMut` copies a frame that fits a `Bytes` inline, and every frame at
  /// the two-word budget or without shared ownership.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::Buf;
  ///
  /// let bytes = (&b"hello world"[..]).copy_to_bytes(5);
  /// assert_eq!(&bytes[..], &b"hello"[..]);
  /// ```
  ///
  /// # Panics
  ///
  /// This function panics if `len > self.remaining()`, or if `len` is longer than a newly copied
  /// `Bytes` can hold: past its inline capacity without shared storage. The default also panics
  /// where its copy stops on a buffer that breaks its contract. [`Buf::try_copy_to_bytes`]
  /// returns an error instead.
  ///
  /// # Implementer notes
  ///
  /// The default calls [`Buf::try_copy_to_bytes`] and panics with its error, so that a type
  /// specializes both methods by overriding that one. A type that overrides `copy_to_bytes`
  /// overrides `try_copy_to_bytes` as well, so that the twin refuses no read that this method
  /// performs: code ported from `bytes`, which has no twin, overrides only this method.
  fn copy_to_bytes(&mut self, len: usize) -> Bytes {
    match self.try_copy_to_bytes(len) {
      Ok(bytes) => bytes,
      Err(error) => panic_copy_to_bytes(error),
    }
  }

  /// Consumes `len` bytes inside self and returns new instance of `Bytes` with this data, as
  /// [`Buf::copy_to_bytes`] does, or returns an error where that method panics.
  ///
  /// Returns [`TryCopyToBytesError::NotEnoughBytes`] when `len > self.remaining()`, and
  /// [`TryCopyToBytesError::Capacity`] when `len` is longer than a newly copied `Bytes` can
  /// hold. Either leaves `self` unchanged. The default also returns `NotEnoughBytes` where its
  /// copy stops on a buffer that breaks its contract, as [`Buf::try_copy_to_slice`] describes,
  /// after the bytes it took.
  ///
  /// # Implementer notes
  ///
  /// This is the method to override: the default of `copy_to_bytes` calls it. The default checks
  /// both bounds and then copies the bytes, chunk by chunk. An override calls `copy_to_bytes`
  /// only where the type overrides that method too, since its default would call back into the
  /// override.
  fn try_copy_to_bytes(&mut self, len: usize) -> Result<Bytes, TryCopyToBytesError> {
    copy_to_bytes_check(self.remaining(), len)?;
    copy_bytes(self, len)
  }

  /// Hands the next `len` bytes over to `dst` without copying them, or declines. Not part of the
  /// public API: packvec's own buffers and adapters implement it, and an override outside packvec
  /// is unsupported.
  ///
  /// `dst` is an empty buffer of the default budget, and `len` is at most `self.remaining()`. The
  /// hook has two outcomes and no other:
  ///
  /// - It accepts: it replaces `dst` with a handle on exactly the next `len` bytes, on storage
  ///   that can go to `dst` as it is, advances `self` past exactly those `len` bytes, and returns
  ///   `true`.
  /// - It declines: it returns `false` with `self` as it was, as the default does. Anything it
  ///   wrote into `dst` is dropped.
  ///
  /// With shared ownership, `put` into a byte buffer takes a frame this way, through a new buffer
  /// that it passes as `dst`: a buffer of the default budget takes that buffer as it is, and one of
  /// another budget takes over its heap window or copies the bytes of an inline one. After a
  /// decline, `put` copies. Adapters such as `Take` forward the hook to their buffer without
  /// checking it. Any other outcome is a breach of this contract, a logic error: `put` and
  /// `try_put` may then copy bytes outside the requested frame, or fail, and the contents of the
  /// buffer they write are unspecified, but nothing is ever memory-unsafe. `bytes::BytesMut::put`
  /// calls `copy_to_bytes` instead; this hook never calls into a buffer's own `copy_to_bytes`,
  /// which may call `put` again.
  #[doc(hidden)]
  #[inline]
  fn __move_into(&mut self, _dst: &mut BytesMut, _len: usize) -> bool {
    false
  }

  /// Creates an adaptor which will read at most `limit` bytes from `self`.
  ///
  /// This function returns a new instance of `Buf` which will read at most
  /// `limit` bytes.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::{Buf, BufMut};
  ///
  /// let mut buf = b"hello world"[..].take(5);
  /// let mut dst = [0; 11];
  /// let mut out = &mut dst[..];
  ///
  /// out.put(&mut buf);
  /// assert_eq!(&dst[..5], b"hello");
  ///
  /// let mut buf = buf.into_inner();
  /// let mut out = &mut dst[5..];
  /// out.put(&mut buf);
  /// assert_eq!(&dst[..], b"hello world");
  /// ```
  fn take(self, limit: usize) -> Take<Self>
  where
    Self: Sized,
  {
    Take::new(self, limit)
  }

  /// Creates an adaptor which will chain this buffer with another.
  ///
  /// The returned `Buf` instance will first consume all bytes from `self`.
  /// Afterwards the output is equivalent to the output of next.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::Buf;
  ///
  /// let mut chain = b"hello "[..].chain(&b"world"[..]);
  ///
  /// let full = chain.copy_to_bytes(11);
  /// assert_eq!(full.chunk(), b"hello world");
  /// ```
  fn chain<U: Buf>(self, next: U) -> Chain<Self, U>
  where
    Self: Sized,
  {
    Chain::new(self, next)
  }

  /// Creates an adaptor which implements the `Read` trait for `self`.
  ///
  /// This function returns a new value which implements `Read` by adapting
  /// the `Read` trait functions to the `Buf` trait functions. Given that
  /// `Buf` operations are infallible, none of the `Read` functions will
  /// return with `Err`.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::{Buf, Bytes};
  /// use std::io::Read;
  ///
  /// let buf = Bytes::from("hello world");
  ///
  /// let mut reader = buf.reader();
  /// let mut dst = [0; 1024];
  ///
  /// let num = reader.read(&mut dst).unwrap();
  ///
  /// assert_eq!(11, num);
  /// assert_eq!(&dst[..11], &b"hello world"[..]);
  /// ```
  #[cfg(feature = "std")]
  fn reader(self) -> Reader<Self>
  where
    Self: Sized,
  {
    Reader::new(self)
  }
}

// Forwards every method of `Buf` that a `?Sized` target can take, so that its overrides survive
// the indirection.
macro_rules! deref_forward_buf {
  () => {
    #[inline]
    fn remaining(&self) -> usize {
      (**self).remaining()
    }

    #[inline]
    fn chunk(&self) -> &[u8] {
      (**self).chunk()
    }

    #[cfg(feature = "std")]
    #[inline]
    fn chunks_vectored<'b>(&'b self, dst: &mut [IoSlice<'b>]) -> usize {
      (**self).chunks_vectored(dst)
    }

    #[inline]
    fn advance(&mut self, cnt: usize) {
      (**self).advance(cnt)
    }

    #[inline]
    fn try_advance(&mut self, cnt: usize) -> Result<(), OutOfBounds> {
      (**self).try_advance(cnt)
    }

    #[inline]
    fn has_remaining(&self) -> bool {
      (**self).has_remaining()
    }

    #[inline]
    fn copy_to_slice(&mut self, dst: &mut [u8]) {
      (**self).copy_to_slice(dst)
    }

    #[inline]
    fn try_copy_to_slice(&mut self, dst: &mut [u8]) -> Result<(), TryGetError> {
      (**self).try_copy_to_slice(dst)
    }

    #[inline]
    fn copy_to_bytes(&mut self, len: usize) -> Bytes {
      (**self).copy_to_bytes(len)
    }

    #[inline]
    fn try_copy_to_bytes(&mut self, len: usize) -> Result<Bytes, TryCopyToBytesError> {
      (**self).try_copy_to_bytes(len)
    }

    #[inline]
    fn __move_into(&mut self, dst: &mut BytesMut, len: usize) -> bool {
      (**self).__move_into(dst, len)
    }

    deref_forward_buf!(@get
      get_u8 try_get_u8 u8, get_i8 try_get_i8 i8,
      get_u16 try_get_u16 u16, get_u16_le try_get_u16_le u16, get_u16_ne try_get_u16_ne u16,
      get_i16 try_get_i16 i16, get_i16_le try_get_i16_le i16, get_i16_ne try_get_i16_ne i16,
      get_u32 try_get_u32 u32, get_u32_le try_get_u32_le u32, get_u32_ne try_get_u32_ne u32,
      get_i32 try_get_i32 i32, get_i32_le try_get_i32_le i32, get_i32_ne try_get_i32_ne i32,
      get_u64 try_get_u64 u64, get_u64_le try_get_u64_le u64, get_u64_ne try_get_u64_ne u64,
      get_i64 try_get_i64 i64, get_i64_le try_get_i64_le i64, get_i64_ne try_get_i64_ne i64,
      get_u128 try_get_u128 u128, get_u128_le try_get_u128_le u128,
      get_u128_ne try_get_u128_ne u128,
      get_i128 try_get_i128 i128, get_i128_le try_get_i128_le i128,
      get_i128_ne try_get_i128_ne i128,
      get_f32 try_get_f32 f32, get_f32_le try_get_f32_le f32, get_f32_ne try_get_f32_ne f32,
      get_f64 try_get_f64 f64, get_f64_le try_get_f64_le f64, get_f64_ne try_get_f64_ne f64
    );

    deref_forward_buf!(@get_n
      get_uint try_get_uint u64, get_uint_le try_get_uint_le u64,
      get_uint_ne try_get_uint_ne u64,
      get_int try_get_int i64, get_int_le try_get_int_le i64, get_int_ne try_get_int_ne i64
    );
  };
  (@get $($get:ident $try_get:ident $typ:ident),* $(,)?) => {
    $(
      #[inline]
      fn $get(&mut self) -> $typ {
        (**self).$get()
      }

      #[inline]
      fn $try_get(&mut self) -> Result<$typ, TryGetError> {
        (**self).$try_get()
      }
    )*
  };
  (@get_n $($get:ident $try_get:ident $typ:ident),* $(,)?) => {
    $(
      #[inline]
      fn $get(&mut self, nbytes: usize) -> $typ {
        (**self).$get(nbytes)
      }

      #[inline]
      fn $try_get(&mut self, nbytes: usize) -> Result<$typ, TryGetIntegerError> {
        (**self).$try_get(nbytes)
      }
    )*
  };
}

impl<T: Buf + ?Sized> Buf for &mut T {
  deref_forward_buf!();
}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<T: Buf + ?Sized, A: Allocator> Buf for Box<T, A> {
  deref_forward_buf!();
}

impl Buf for &[u8] {
  #[inline]
  fn remaining(&self) -> usize {
    self.len()
  }

  #[inline]
  fn chunk(&self) -> &[u8] {
    self
  }

  #[inline]
  fn advance(&mut self, cnt: usize) {
    if self.len() < cnt {
      panic_advance(&TryGetError {
        requested: cnt,
        available: self.len(),
      });
    }

    *self = &self[cnt..];
  }

  #[inline]
  fn copy_to_slice(&mut self, dst: &mut [u8]) {
    if self.len() < dst.len() {
      panic_advance(&TryGetError {
        requested: dst.len(),
        available: self.len(),
      });
    }

    dst.copy_from_slice(&self[..dst.len()]);
    self.advance(dst.len());
  }
}

#[cfg(feature = "std")]
impl<T: AsRef<[u8]>> Buf for std::io::Cursor<T> {
  #[inline]
  fn remaining(&self) -> usize {
    saturating_sub_usize_u64(self.get_ref().as_ref().len(), self.position())
  }

  #[inline]
  fn chunk(&self) -> &[u8] {
    let slice = self.get_ref().as_ref();
    let pos = min_u64_usize(self.position(), slice.len());
    &slice[pos..]
  }

  #[inline]
  fn advance(&mut self, cnt: usize) {
    let len = self.get_ref().as_ref().len();
    let pos = self.position();

    // We intentionally allow `cnt == 0` here even if `pos > len`.
    let max_cnt = saturating_sub_usize_u64(len, pos);
    if cnt > max_cnt {
      panic_advance(&TryGetError {
        requested: cnt,
        available: max_cnt,
      });
    }

    // This will not overflow because either `cnt == 0` or the sum is not
    // greater than `len`.
    self.set_position(pos + cnt as u64);
  }
}

#[cfg(feature = "std")]
#[inline]
fn saturating_sub_usize_u64(a: usize, b: u64) -> usize {
  match usize::try_from(b) {
    Ok(b) => a.saturating_sub(b),
    Err(_) => 0,
  }
}

#[cfg(feature = "std")]
#[inline]
fn min_u64_usize(a: u64, b: usize) -> usize {
  match usize::try_from(a) {
    Ok(a) => usize::min(a, b),
    Err(_) => b,
  }
}

// The existence of this function makes the compiler catch if the Buf
// trait is "object-safe" or not.
fn _assert_trait_object(_b: &dyn Buf) {}
