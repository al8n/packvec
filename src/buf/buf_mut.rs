#[cfg(feature = "std")]
use super::Writer;
#[cfg(any(feature = "std", feature = "alloc"))]
use super::reserve_std_vec;
use super::{Buf, Chain, Limit, UninitSlice, panic_advance, panic_does_not_fit, panic_put};
use crate::error::{
  InvalidIntegerLength, TryGetError, TryPutError, TryPutIntegerCheckedError, TryPutIntegerError,
};
#[cfg(any(feature = "std", feature = "alloc"))]
use core::alloc::Allocator;
use core::{
  mem::{self, MaybeUninit},
  ptr,
};
#[cfg(any(feature = "std", feature = "alloc"))]
use std::{boxed::Box, vec::Vec as StdVec};

// The values an unsigned integer of `nbytes` bytes holds, as the checked putters of smol-bytes
// check them: `0..=2^(8 * nbytes) - 1`, and only zero for zero bytes.
fn checked_unsigned_range(n: u64, nbytes: usize) -> Result<(), TryPutIntegerCheckedError> {
  if nbytes > 8 {
    return Err(InvalidIntegerLength(nbytes).into());
  }

  let max = if nbytes == 8 {
    i128::from(u64::MAX)
  } else {
    (1_i128 << (nbytes * 8)) - 1
  };
  let value = i128::from(n);
  if value > max {
    return Err(TryPutIntegerCheckedError::OutOfRange {
      value,
      min: 0,
      max,
      nbytes,
    });
  }

  Ok(())
}

// The values a signed integer of `nbytes` bytes holds, in two's complement:
// `-2^(8 * nbytes - 1)..=2^(8 * nbytes - 1) - 1`, and only zero for zero bytes.
fn checked_signed_range(n: i64, nbytes: usize) -> Result<(), TryPutIntegerCheckedError> {
  if nbytes > 8 {
    return Err(InvalidIntegerLength(nbytes).into());
  }

  let (min, max) = if nbytes == 0 {
    (0, 0)
  } else {
    let limit = 1_i128 << (nbytes * 8 - 1);
    (-limit, limit - 1)
  };
  let value = i128::from(n);
  if !(min..=max).contains(&value) {
    return Err(TryPutIntegerCheckedError::OutOfRange {
      value,
      min,
      max,
      nbytes,
    });
  }

  Ok(())
}

// A fixed-width putter and its twin, in one byte order.
macro_rules! put {
  ($typ:ident, $size:literal, $order:literal, $put:ident, $try_put:ident, $conv:ident) => {
    #[doc = concat!("Writes a `", stringify!($typ), "` to `self` in ", $order, " byte order.")]
    ///
    #[doc = concat!("The current position is advanced by ", stringify!($size), ".")]
    ///
    /// # Panics
    ///
    /// This function panics if there is not enough remaining capacity in
    /// `self`.
    #[doc = concat!("[`BufMut::", stringify!($try_put), "`] returns an error instead.")]
    #[inline]
    fn $put(&mut self, n: $typ) {
      self.put_slice(&n.$conv())
    }

    #[doc = concat!(
      "Writes a `", stringify!($typ), "` to `self` in ", $order, " byte order, or returns an ",
      "error where [`BufMut::", stringify!($put), "`] panics."
    )]
    ///
    #[doc = concat!(
      "Returns [`TryPutError`] when `remaining_mut()` is less than ", stringify!($size), ", and ",
      "writes nothing. Otherwise it calls [`BufMut::", stringify!($put), "`]."
    )]
    #[inline]
    fn $try_put(&mut self, n: $typ) -> Result<(), TryPutError> {
      let available = self.remaining_mut();
      if available < $size {
        return Err(TryPutError {
          requested: $size,
          available,
        });
      }
      self.$put(n);
      Ok(())
    }
  };
}

// A floating-point putter and its twin, on the integer putters of the same width.
macro_rules! put_float {
  ($typ:ident, $size:literal, $order:literal, $put:ident, $try_put:ident, $put_bits:ident) => {
    #[doc = concat!(
      "Writes an IEEE754 `", stringify!($typ), "` to `self` in ", $order, " byte order."
    )]
    ///
    #[doc = concat!("The current position is advanced by ", stringify!($size), ".")]
    ///
    /// # Panics
    ///
    /// This function panics if there is not enough remaining capacity in
    /// `self`.
    #[doc = concat!("[`BufMut::", stringify!($try_put), "`] returns an error instead.")]
    #[inline]
    fn $put(&mut self, n: $typ) {
      self.$put_bits(n.to_bits());
    }

    #[doc = concat!(
      "Writes an IEEE754 `", stringify!($typ), "` to `self` in ", $order, " byte order, or ",
      "returns an error where [`BufMut::", stringify!($put), "`] panics."
    )]
    ///
    #[doc = concat!(
      "Returns [`TryPutError`] when `remaining_mut()` is less than ", stringify!($size), ", and ",
      "writes nothing. Otherwise it calls [`BufMut::", stringify!($put), "`]."
    )]
    #[inline]
    fn $try_put(&mut self, n: $typ) -> Result<(), TryPutError> {
      let available = self.remaining_mut();
      if available < $size {
        return Err(TryPutError {
          requested: $size,
          available,
        });
      }
      self.$put(n);
      Ok(())
    }
  };
}

// A variable-width putter and its twin, in one byte order. Big- and little-endian take the byte
// count out of the integer's bytes as `bytes` does; native-endian dispatches to one of them.
macro_rules! put_n {
  (be, $typ:ident, $kind:literal, $put:ident, $try_put:ident) => {
    #[doc = concat!(
      "Writes ", $kind, " n-byte integer to `self` in big-endian byte order."
    )]
    ///
    /// The current position is advanced by `nbytes`.
    ///
    /// # Panics
    ///
    /// This function panics if there is not enough remaining capacity in
    /// `self` or if `nbytes` is greater than 8.
    #[doc = concat!("[`BufMut::", stringify!($try_put), "`] returns an error instead.")]
    #[inline]
    fn $put(&mut self, n: $typ, nbytes: usize) {
      let start = match mem::size_of_val(&n).checked_sub(nbytes) {
        Some(start) => start,
        None => panic_does_not_fit(mem::size_of_val(&n), nbytes),
      };

      self.put_slice(&n.to_be_bytes()[start..]);
    }

    put_n!(@try $typ, $kind, "big-endian", $put, $try_put);
  };
  (le, $typ:ident, $kind:literal, $put:ident, $try_put:ident) => {
    #[doc = concat!(
      "Writes ", $kind, " n-byte integer to `self` in the little-endian byte order."
    )]
    ///
    /// The current position is advanced by `nbytes`.
    ///
    /// # Panics
    ///
    /// This function panics if there is not enough remaining capacity in
    /// `self` or if `nbytes` is greater than 8.
    #[doc = concat!("[`BufMut::", stringify!($try_put), "`] returns an error instead.")]
    #[inline]
    fn $put(&mut self, n: $typ, nbytes: usize) {
      let slice = n.to_le_bytes();
      let slice = match slice.get(..nbytes) {
        Some(slice) => slice,
        None => panic_does_not_fit(slice.len(), nbytes),
      };

      self.put_slice(slice);
    }

    put_n!(@try $typ, $kind, "little-endian", $put, $try_put);
  };
  (ne, $typ:ident, $kind:literal, $put:ident, $try_put:ident, $be:ident, $le:ident) => {
    #[doc = concat!(
      "Writes ", $kind, " n-byte integer to `self` in the native-endian byte order."
    )]
    ///
    /// The current position is advanced by `nbytes`.
    ///
    /// # Panics
    ///
    /// This function panics if there is not enough remaining capacity in
    /// `self` or if `nbytes` is greater than 8.
    #[doc = concat!("[`BufMut::", stringify!($try_put), "`] returns an error instead.")]
    #[inline]
    fn $put(&mut self, n: $typ, nbytes: usize) {
      if cfg!(target_endian = "big") {
        self.$be(n, nbytes)
      } else {
        self.$le(n, nbytes)
      }
    }

    put_n!(@try $typ, $kind, "native-endian", $put, $try_put);
  };
  (@try $typ:ident, $kind:literal, $order:literal, $put:ident, $try_put:ident) => {
    #[doc = concat!(
      "Writes ", $kind, " n-byte integer to `self` in ", $order, " byte order, or returns an ",
      "error where [`BufMut::", stringify!($put), "`] panics."
    )]
    ///
    /// Returns [`TryPutIntegerError::InvalidLength`] when `nbytes` is greater than 8, and
    /// [`TryPutIntegerError::NotEnoughSpace`] when `remaining_mut()` is less than `nbytes`.
    /// Either writes nothing.
    #[inline]
    fn $try_put(&mut self, n: $typ, nbytes: usize) -> Result<(), TryPutIntegerError> {
      if nbytes > 8 {
        return Err(InvalidIntegerLength(nbytes).into());
      }
      let available = self.remaining_mut();
      if available < nbytes {
        return Err(TryPutIntegerError::NotEnoughSpace(TryPutError {
          requested: nbytes,
          available,
        }));
      }
      self.$put(n, nbytes);
      Ok(())
    }
  };
}

// A checked variable-width putter, in one byte order: it refuses a value that `nbytes` bytes
// cannot represent before it writes, as smol-bytes' do.
macro_rules! put_checked {
  ($typ:ident, $kind:literal, $order:literal, $try_put:ident, $try_put_unchecked:ident,
   $range:ident) => {
    #[doc = concat!(
          "Writes ", $kind, " n-byte integer to `self` in ", $order, " byte order, after checking ",
          "that `nbytes` bytes represent `n`."
        )]
    ///
    /// Returns [`TryPutIntegerCheckedError::InvalidLength`] when `nbytes` is greater than 8,
    /// [`TryPutIntegerCheckedError::OutOfRange`] when `nbytes` bytes cannot represent `n`, and
    /// [`TryPutIntegerCheckedError::NotEnoughSpace`] when `remaining_mut()` is less than
    /// `nbytes`. Each writes nothing.
    #[inline]
    fn $try_put(&mut self, n: $typ, nbytes: usize) -> Result<(), TryPutIntegerCheckedError> {
      $range(n, nbytes)?;
      match self.$try_put_unchecked(n, nbytes) {
        Ok(()) => Ok(()),
        Err(TryPutIntegerError::InvalidLength(error)) => Err(error.into()),
        Err(TryPutIntegerError::NotEnoughSpace(error)) => Err(error.into()),
      }
    }
  };
}

/// A trait for values that provide sequential write access to bytes.
///
/// Write bytes to a buffer
///
/// A buffer stores bytes in memory such that write operations are infallible.
/// The underlying storage may or may not be in contiguous memory. A `BufMut`
/// value is a cursor into the buffer. Writing to `BufMut` advances the cursor
/// position.
///
/// The simplest `BufMut` is a `Vec<u8>`.
///
/// ```
/// use packvec::{BufMut, BytesMut};
///
/// let mut buf = BytesMut::new();
///
/// buf.put(&b"hello world"[..]);
///
/// assert_eq!(buf, *b"hello world");
/// ```
///
/// The trait is that of `bytes::BufMut`: the same methods, defaults and panics. Each method that
/// panics on its arguments has a `try_*` twin that returns an error instead. The default of each
/// twin checks `remaining_mut()` before it calls the panicking method, except that of
/// [`BufMut::try_put`], which copies itself and which the default of `put` calls.
/// `&mut dyn BufMut` works, as with `bytes`.
///
/// # Safety
///
/// Implementing `BufMut` is `unsafe` because its callers trust the implementation with
/// uninitialized memory. A caller writes bytes through the slice that [`BufMut::chunk_mut`]
/// returns and then exposes them with [`BufMut::advance_mut`], and the provided methods of this
/// trait do so as well.
///
/// The contract is the one `bytes::BufMut` states, word for word: the implementer notes of
/// [`BufMut::remaining_mut`], [`BufMut::advance_mut`] and [`BufMut::chunk_mut`] below, the
/// safety section of `advance_mut`, and the note that `chunk_mut` may return uninitialized
/// memory, are the text of `bytes` 1.12. As in `bytes`, a call of `advance_mut(cnt)` exposes the
/// first `cnt` bytes of the slice that `chunk_mut` last returned, which the provided methods of
/// both crates rely on, and a `remaining_mut` larger than the bytes written so far promises
/// that the buffer grows to hold them, unless an allocation fails.
///
/// The equality is deliberate. An adapter that implements this trait for a `bytes::BufMut`, or
/// `bytes::BufMut` for an implementation of this trait, is sound only if neither contract is
/// stricter than the other.
pub unsafe trait BufMut {
  /// Returns the number of bytes that can be written from the current
  /// position until the end of the buffer is reached.
  ///
  /// This value is greater than or equal to the length of the slice returned
  /// by `chunk_mut()`.
  ///
  /// Writing to a `BufMut` may involve allocating more memory on the fly.
  /// Implementations may fail before reaching the number of bytes indicated
  /// by this method if they encounter an allocation failure.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::BufMut;
  ///
  /// let mut dst = [0; 10];
  /// let mut buf = &mut dst[..];
  ///
  /// let original_remaining = buf.remaining_mut();
  /// buf.put(&b"hello"[..]);
  ///
  /// assert_eq!(original_remaining - 5, buf.remaining_mut());
  /// ```
  ///
  /// # Implementer notes
  ///
  /// Implementations of `remaining_mut` should ensure that the return value
  /// does not change unless a call is made to `advance_mut` or any other
  /// function that is documented to change the `BufMut`'s current position.
  ///
  /// # Note
  ///
  /// `remaining_mut` may return value smaller than actual available space.
  fn remaining_mut(&self) -> usize;

  /// Advance the internal cursor of the BufMut
  ///
  /// The next call to `chunk_mut` will return a slice starting `cnt` bytes
  /// further into the underlying buffer.
  ///
  /// # Safety
  ///
  /// The caller must ensure that the next `cnt` bytes of `chunk` are
  /// initialized.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::{BufMut, BytesMut};
  ///
  /// let mut buf = BytesMut::with_capacity(5);
  ///
  /// // Write some data
  /// buf.chunk_mut()[0..2].copy_from_slice(b"he");
  /// unsafe { buf.advance_mut(2) };
  ///
  /// // write more bytes
  /// buf.chunk_mut()[0..3].copy_from_slice(b"llo");
  ///
  /// unsafe { buf.advance_mut(3); }
  ///
  /// assert_eq!(5, buf.len());
  /// assert_eq!(buf, *b"hello");
  /// ```
  ///
  /// # Panics
  ///
  /// This function **may** panic if `cnt > self.remaining_mut()`.
  /// [`BufMut::try_advance_mut`] returns an error instead.
  ///
  /// # Implementer notes
  ///
  /// It is recommended for implementations of `advance_mut` to panic if
  /// `cnt > self.remaining_mut()`. If the implementation does not panic,
  /// the call must behave as if `cnt == self.remaining_mut()`.
  ///
  /// A call with `cnt == 0` should never panic and be a no-op.
  unsafe fn advance_mut(&mut self, cnt: usize);

  /// Advances the internal cursor, as [`BufMut::advance_mut`] does, or returns an error where
  /// that method panics.
  ///
  /// Returns [`TryPutError`] when `cnt` passes the room that `advance_mut` checks it against,
  /// and leaves `self` unchanged. Otherwise it calls `advance_mut`.
  ///
  /// # Safety
  ///
  /// As for [`BufMut::advance_mut`]: the caller must ensure that the next `cnt` bytes of
  /// `chunk` are initialized.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::BufMut;
  ///
  /// let mut dst = [0; 4];
  /// let mut buf = &mut dst[..];
  ///
  /// buf.chunk_mut()[..2].copy_from_slice(b"hi");
  /// // SAFETY: The first two bytes of the chunk were just written.
  /// assert_eq!(unsafe { buf.try_advance_mut(2) }, Ok(()));
  /// assert_eq!(buf.remaining_mut(), 2);
  /// assert_eq!(&dst[..2], b"hi");
  /// ```
  ///
  /// # Implementer notes
  ///
  /// The default checks `cnt` against `remaining_mut()` and then calls `advance_mut`. An
  /// implementation whose `advance_mut` panics on a smaller `cnt`, because its chunk can be
  /// shorter than `remaining_mut()`, as that of a buffer that grows is, overrides this method
  /// with its own check.
  #[inline]
  unsafe fn try_advance_mut(&mut self, cnt: usize) -> Result<(), TryPutError> {
    let available = self.remaining_mut();
    if cnt > available {
      return Err(TryPutError {
        requested: cnt,
        available,
      });
    }
    // SAFETY: The caller initialized the next `cnt` bytes of the chunk, as `advance_mut`
    // requires.
    unsafe { self.advance_mut(cnt) };
    Ok(())
  }

  /// Returns true if there is space in `self` for more bytes.
  ///
  /// This is equivalent to `self.remaining_mut() != 0`.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::BufMut;
  ///
  /// let mut dst = [0; 5];
  /// let mut buf = &mut dst[..];
  ///
  /// assert!(buf.has_remaining_mut());
  ///
  /// buf.put(&b"hello"[..]);
  ///
  /// assert!(!buf.has_remaining_mut());
  /// ```
  #[inline]
  fn has_remaining_mut(&self) -> bool {
    self.remaining_mut() > 0
  }

  /// Returns a mutable slice starting at the current BufMut position and of
  /// length between 0 and `BufMut::remaining_mut()`. Note that this *can* be shorter than the
  /// whole remainder of the buffer (this allows non-continuous implementation).
  ///
  /// This is a lower level function. Most operations are done with other
  /// functions.
  ///
  /// The returned byte slice may represent uninitialized memory.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::{BufMut, BytesMut};
  ///
  /// let mut buf = BytesMut::with_capacity(5);
  ///
  /// unsafe {
  ///     // MaybeUninit::as_mut_ptr
  ///     buf.chunk_mut()[0..].as_mut_ptr().write(b'h');
  ///     buf.chunk_mut()[1..].as_mut_ptr().write(b'e');
  ///
  ///     buf.advance_mut(2);
  ///
  ///     buf.chunk_mut()[0..].as_mut_ptr().write(b'l');
  ///     buf.chunk_mut()[1..].as_mut_ptr().write(b'l');
  ///     buf.chunk_mut()[2..].as_mut_ptr().write(b'o');
  ///
  ///     buf.advance_mut(3);
  /// }
  ///
  /// assert_eq!(5, buf.len());
  /// assert_eq!(buf, *b"hello");
  /// ```
  ///
  /// # Implementer notes
  ///
  /// This function should never panic. `chunk_mut()` should return an empty
  /// slice **if and only if** `remaining_mut()` returns 0. In other words,
  /// `chunk_mut()` returning an empty slice implies that `remaining_mut()` will
  /// return 0 and `remaining_mut()` returning 0 implies that `chunk_mut()` will
  /// return an empty slice.
  ///
  /// This function may trigger an out-of-memory abort if it tries to allocate
  /// memory and fails to do so.
  fn chunk_mut(&mut self) -> &mut UninitSlice;

  /// Transfer bytes into `self` from `src` and advance the cursor by the
  /// number of bytes written.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::{BufMut, BytesMut};
  ///
  /// let mut buf = BytesMut::new();
  ///
  /// buf.put_u8(b'h');
  /// buf.put(&b"ello"[..]);
  /// buf.put(&b" world"[..]);
  ///
  /// assert_eq!(buf, *b"hello world");
  /// ```
  ///
  /// # Panics
  ///
  /// Panics if `self` does not have enough capacity to contain `src`, as when `src.remaining()`
  /// is `usize::MAX`, a count that can be a saturated one, and where the copy stops on a source
  /// or buffer that breaks its contract, as [`BufMut::try_put`] describes. `try_put` returns an
  /// error instead.
  ///
  /// # Implementer notes
  ///
  /// The default calls [`BufMut::try_put`] and panics with its error, so that a type
  /// specializes both methods by overriding that one. A type that overrides `put` overrides
  /// `try_put` as well.
  #[inline]
  fn put<T: Buf>(&mut self, src: T)
  where
    Self: Sized,
  {
    if let Err(error) = self.try_put(src) {
      panic_put(error)
    }
  }

  /// Transfer bytes into `self` from `src` and advance the cursor by the number of bytes
  /// written, or returns an error where [`BufMut::put`] panics.
  ///
  /// Returns [`TryPutError`] when `src.remaining()` is more than `remaining_mut()`, or is
  /// `usize::MAX`, which can be a saturated count that no room holds, and writes nothing; `src`
  /// drops unread.
  ///
  /// The copy takes no more bytes than that first `src.remaining()`, and after each chunk it
  /// checks that `src.remaining()` fell by exactly the bytes it took. A source that yields an
  /// empty chunk while it reports bytes, or whose count does not fall by exactly the bytes it
  /// gave, breaks its contract, and so does a buffer whose chunk is empty while it reports room:
  /// the copy stops there with the error, which holds the bytes the source still reports and the
  /// room left, after the bytes it wrote.
  ///
  /// # Implementer notes
  ///
  /// This is the method to override: the default of `put` calls it. The default copies chunk by
  /// chunk, through `chunk_mut` and `advance_mut`.
  #[inline]
  fn try_put<T: Buf>(&mut self, src: T) -> Result<(), TryPutError>
  where
    Self: Sized,
  {
    copy_buf_checked(self, src)
  }

  /// Transfer bytes into `self` from `src` and advance the cursor by the
  /// number of bytes written.
  ///
  /// `self` must have enough remaining capacity to contain all of `src`.
  ///
  /// ```
  /// use packvec::BufMut;
  ///
  /// let mut dst = [0; 6];
  ///
  /// {
  ///     let mut buf = &mut dst[..];
  ///     buf.put_slice(b"hello");
  ///
  ///     assert_eq!(1, buf.remaining_mut());
  /// }
  ///
  /// assert_eq!(b"hello\0", &dst);
  /// ```
  ///
  /// # Panics
  ///
  /// This function panics if there is not enough remaining capacity in `self`.
  /// [`BufMut::try_put_slice`] returns an error instead.
  #[inline]
  fn put_slice(&mut self, mut src: &[u8]) {
    if self.remaining_mut() < src.len() {
      panic_advance(&TryGetError {
        requested: src.len(),
        available: self.remaining_mut(),
      });
    }

    while !src.is_empty() {
      let dst = self.chunk_mut();
      let cnt = usize::min(src.len(), dst.len());

      dst[..cnt].copy_from_slice(&src[..cnt]);
      src = &src[cnt..];

      // SAFETY: We just initialized `cnt` bytes in `self`.
      unsafe { self.advance_mut(cnt) };
    }
  }

  /// Transfer bytes into `self` from `src` and advance the cursor by the number of bytes
  /// written, or returns an error where [`BufMut::put_slice`] panics.
  ///
  /// Returns [`TryPutError`] when `remaining_mut()` is less than `src.len()`, and writes
  /// nothing. Otherwise it calls [`BufMut::put_slice`].
  #[inline]
  fn try_put_slice(&mut self, src: &[u8]) -> Result<(), TryPutError> {
    let available = self.remaining_mut();
    if available < src.len() {
      return Err(TryPutError {
        requested: src.len(),
        available,
      });
    }
    self.put_slice(src);
    Ok(())
  }

  /// Put `cnt` bytes `val` into `self`.
  ///
  /// Logically equivalent to calling `self.put_u8(val)` `cnt` times, but may work faster.
  ///
  /// `self` must have at least `cnt` remaining capacity.
  ///
  /// ```
  /// use packvec::BufMut;
  ///
  /// let mut dst = [0; 6];
  ///
  /// {
  ///     let mut buf = &mut dst[..];
  ///     buf.put_bytes(b'a', 4);
  ///
  ///     assert_eq!(2, buf.remaining_mut());
  /// }
  ///
  /// assert_eq!(b"aaaa\0\0", &dst);
  /// ```
  ///
  /// # Panics
  ///
  /// This function panics if there is not enough remaining capacity in
  /// `self`. [`BufMut::try_put_bytes`] returns an error instead.
  #[inline]
  fn put_bytes(&mut self, val: u8, mut cnt: usize) {
    if self.remaining_mut() < cnt {
      panic_advance(&TryGetError {
        requested: cnt,
        available: self.remaining_mut(),
      })
    }

    while cnt > 0 {
      let dst = self.chunk_mut();
      let dst_len = usize::min(dst.len(), cnt);
      // SAFETY: The pointer is valid for `dst_len <= dst.len()` bytes, and an initialized byte
      // may be written to an `UninitSlice`.
      unsafe { ptr::write_bytes(dst.as_mut_ptr(), val, dst_len) };
      // SAFETY: We just initialized `dst_len` bytes in `self`.
      unsafe { self.advance_mut(dst_len) };
      cnt -= dst_len;
    }
  }

  /// Put `cnt` bytes `val` into `self`, or returns an error where [`BufMut::put_bytes`] panics.
  ///
  /// Returns [`TryPutError`] when `remaining_mut()` is less than `cnt`, and writes nothing.
  /// Otherwise it calls [`BufMut::put_bytes`].
  #[inline]
  fn try_put_bytes(&mut self, val: u8, cnt: usize) -> Result<(), TryPutError> {
    let available = self.remaining_mut();
    if available < cnt {
      return Err(TryPutError {
        requested: cnt,
        available,
      });
    }
    self.put_bytes(val, cnt);
    Ok(())
  }

  /// Writes an unsigned 8 bit integer to `self`.
  ///
  /// The current position is advanced by 1.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::{BufMut, BytesMut};
  ///
  /// let mut buf = BytesMut::new();
  /// buf.put_u8(0x01);
  /// assert_eq!(buf, *b"\x01");
  /// ```
  ///
  /// # Panics
  ///
  /// This function panics if there is not enough remaining capacity in
  /// `self`. [`BufMut::try_put_u8`] returns an error instead.
  #[inline]
  fn put_u8(&mut self, n: u8) {
    let src = [n];
    self.put_slice(&src);
  }

  /// Writes an unsigned 8 bit integer to `self`, or returns an error where [`BufMut::put_u8`]
  /// panics.
  ///
  /// Returns [`TryPutError`] when `remaining_mut()` is 0, and writes nothing. Otherwise it calls
  /// [`BufMut::put_u8`].
  #[inline]
  fn try_put_u8(&mut self, n: u8) -> Result<(), TryPutError> {
    let available = self.remaining_mut();
    if available < 1 {
      return Err(TryPutError {
        requested: 1,
        available,
      });
    }
    self.put_u8(n);
    Ok(())
  }

  /// Writes a signed 8 bit integer to `self`.
  ///
  /// The current position is advanced by 1.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::{BufMut, BytesMut};
  ///
  /// let mut buf = BytesMut::new();
  /// buf.put_i8(0x01);
  /// assert_eq!(buf, *b"\x01");
  /// ```
  ///
  /// # Panics
  ///
  /// This function panics if there is not enough remaining capacity in
  /// `self`. [`BufMut::try_put_i8`] returns an error instead.
  #[inline]
  fn put_i8(&mut self, n: i8) {
    let src = [n as u8];
    self.put_slice(&src)
  }

  /// Writes a signed 8 bit integer to `self`, or returns an error where [`BufMut::put_i8`]
  /// panics.
  ///
  /// Returns [`TryPutError`] when `remaining_mut()` is 0, and writes nothing. Otherwise it calls
  /// [`BufMut::put_i8`].
  #[inline]
  fn try_put_i8(&mut self, n: i8) -> Result<(), TryPutError> {
    let available = self.remaining_mut();
    if available < 1 {
      return Err(TryPutError {
        requested: 1,
        available,
      });
    }
    self.put_i8(n);
    Ok(())
  }

  put!(u16, 2, "big-endian", put_u16, try_put_u16, to_be_bytes);
  put!(
    u16,
    2,
    "little-endian",
    put_u16_le,
    try_put_u16_le,
    to_le_bytes
  );
  put!(
    u16,
    2,
    "native-endian",
    put_u16_ne,
    try_put_u16_ne,
    to_ne_bytes
  );
  put!(i16, 2, "big-endian", put_i16, try_put_i16, to_be_bytes);
  put!(
    i16,
    2,
    "little-endian",
    put_i16_le,
    try_put_i16_le,
    to_le_bytes
  );
  put!(
    i16,
    2,
    "native-endian",
    put_i16_ne,
    try_put_i16_ne,
    to_ne_bytes
  );
  put!(u32, 4, "big-endian", put_u32, try_put_u32, to_be_bytes);
  put!(
    u32,
    4,
    "little-endian",
    put_u32_le,
    try_put_u32_le,
    to_le_bytes
  );
  put!(
    u32,
    4,
    "native-endian",
    put_u32_ne,
    try_put_u32_ne,
    to_ne_bytes
  );
  put!(i32, 4, "big-endian", put_i32, try_put_i32, to_be_bytes);
  put!(
    i32,
    4,
    "little-endian",
    put_i32_le,
    try_put_i32_le,
    to_le_bytes
  );
  put!(
    i32,
    4,
    "native-endian",
    put_i32_ne,
    try_put_i32_ne,
    to_ne_bytes
  );
  put!(u64, 8, "big-endian", put_u64, try_put_u64, to_be_bytes);
  put!(
    u64,
    8,
    "little-endian",
    put_u64_le,
    try_put_u64_le,
    to_le_bytes
  );
  put!(
    u64,
    8,
    "native-endian",
    put_u64_ne,
    try_put_u64_ne,
    to_ne_bytes
  );
  put!(i64, 8, "big-endian", put_i64, try_put_i64, to_be_bytes);
  put!(
    i64,
    8,
    "little-endian",
    put_i64_le,
    try_put_i64_le,
    to_le_bytes
  );
  put!(
    i64,
    8,
    "native-endian",
    put_i64_ne,
    try_put_i64_ne,
    to_ne_bytes
  );
  put!(u128, 16, "big-endian", put_u128, try_put_u128, to_be_bytes);
  put!(
    u128,
    16,
    "little-endian",
    put_u128_le,
    try_put_u128_le,
    to_le_bytes
  );
  put!(
    u128,
    16,
    "native-endian",
    put_u128_ne,
    try_put_u128_ne,
    to_ne_bytes
  );
  put!(i128, 16, "big-endian", put_i128, try_put_i128, to_be_bytes);
  put!(
    i128,
    16,
    "little-endian",
    put_i128_le,
    try_put_i128_le,
    to_le_bytes
  );
  put!(
    i128,
    16,
    "native-endian",
    put_i128_ne,
    try_put_i128_ne,
    to_ne_bytes
  );

  put_n!(be, u64, "an unsigned", put_uint, try_put_uint);
  put_n!(le, u64, "an unsigned", put_uint_le, try_put_uint_le);
  put_n!(
    ne,
    u64,
    "an unsigned",
    put_uint_ne,
    try_put_uint_ne,
    put_uint,
    put_uint_le
  );
  put_n!(be, i64, "a signed", put_int, try_put_int);
  put_n!(le, i64, "a signed", put_int_le, try_put_int_le);
  put_n!(
    ne,
    i64,
    "a signed",
    put_int_ne,
    try_put_int_ne,
    put_int,
    put_int_le
  );

  put_checked!(
    u64,
    "an unsigned",
    "big-endian",
    try_put_uint_checked,
    try_put_uint,
    checked_unsigned_range
  );
  put_checked!(
    u64,
    "an unsigned",
    "little-endian",
    try_put_uint_checked_le,
    try_put_uint_le,
    checked_unsigned_range
  );
  put_checked!(
    u64,
    "an unsigned",
    "native-endian",
    try_put_uint_checked_ne,
    try_put_uint_ne,
    checked_unsigned_range
  );
  put_checked!(
    i64,
    "a signed",
    "big-endian",
    try_put_int_checked,
    try_put_int,
    checked_signed_range
  );
  put_checked!(
    i64,
    "a signed",
    "little-endian",
    try_put_int_checked_le,
    try_put_int_le,
    checked_signed_range
  );
  put_checked!(
    i64,
    "a signed",
    "native-endian",
    try_put_int_checked_ne,
    try_put_int_ne,
    checked_signed_range
  );

  put_float!(f32, 4, "big-endian", put_f32, try_put_f32, put_u32);
  put_float!(
    f32,
    4,
    "little-endian",
    put_f32_le,
    try_put_f32_le,
    put_u32_le
  );
  put_float!(
    f32,
    4,
    "native-endian",
    put_f32_ne,
    try_put_f32_ne,
    put_u32_ne
  );
  put_float!(f64, 8, "big-endian", put_f64, try_put_f64, put_u64);
  put_float!(
    f64,
    8,
    "little-endian",
    put_f64_le,
    try_put_f64_le,
    put_u64_le
  );
  put_float!(
    f64,
    8,
    "native-endian",
    put_f64_ne,
    try_put_f64_ne,
    put_u64_ne
  );

  /// Creates an adaptor which can write at most `limit` bytes to `self`.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::BufMut;
  ///
  /// let arr = &mut [0u8; 128][..];
  /// assert_eq!(arr.remaining_mut(), 128);
  ///
  /// let dst = arr.limit(10);
  /// assert_eq!(dst.remaining_mut(), 10);
  /// ```
  #[inline]
  fn limit(self, limit: usize) -> Limit<Self>
  where
    Self: Sized,
  {
    Limit::new(self, limit)
  }

  /// Creates an adaptor which implements the `Write` trait for `self`.
  ///
  /// This function returns a new value which implements `Write` by adapting
  /// the `Write` trait functions to the `BufMut` trait functions. `write` and
  /// `flush` never return `Err`: `write` writes as many bytes as
  /// `remaining_mut()` allows, which can be none. `write_all` is the default
  /// of `Write`, which calls `write` until every byte is written and returns
  /// an error of kind `WriteZero` when a `write` writes none, after the bytes
  /// that fit. `bytes` overrides it to take `remaining_mut()` once, which fails
  /// part way on a buffer that reports less room than it takes.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::BufMut;
  /// use std::io::Write;
  ///
  /// let mut buf = vec![].writer();
  ///
  /// let num = buf.write(&b"hello world"[..]).unwrap();
  /// assert_eq!(11, num);
  ///
  /// let buf = buf.into_inner();
  ///
  /// assert_eq!(*buf, b"hello world"[..]);
  /// ```
  #[cfg(feature = "std")]
  #[inline]
  fn writer(self) -> Writer<Self>
  where
    Self: Sized,
  {
    Writer::new(self)
  }

  /// Creates an adapter which will chain this buffer with another.
  ///
  /// The returned `BufMut` instance will first write to all bytes from
  /// `self`. Afterwards, it will write to `next`.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::BufMut;
  ///
  /// let mut a = [0u8; 5];
  /// let mut b = [0u8; 6];
  ///
  /// let mut chain = (&mut a[..]).chain_mut(&mut b[..]);
  ///
  /// chain.put_slice(b"hello world");
  ///
  /// assert_eq!(&a[..], b"hello");
  /// assert_eq!(&b[..], b" world");
  /// ```
  #[inline]
  fn chain_mut<U: BufMut>(self, next: U) -> Chain<Self, U>
  where
    Self: Sized,
  {
    Chain::new(self, next)
  }
}

// Forwards every method of `BufMut` that a `?Sized` target can take, so that its overrides
// survive the indirection.
macro_rules! deref_forward_bufmut {
  () => {
    #[inline]
    fn remaining_mut(&self) -> usize {
      (**self).remaining_mut()
    }

    #[inline]
    fn chunk_mut(&mut self) -> &mut UninitSlice {
      (**self).chunk_mut()
    }

    #[inline]
    unsafe fn advance_mut(&mut self, cnt: usize) {
      // SAFETY: The caller keeps the contract of `advance_mut` for this chunk, which is the
      // target's own `chunk_mut`.
      unsafe { (**self).advance_mut(cnt) }
    }

    #[inline]
    unsafe fn try_advance_mut(&mut self, cnt: usize) -> Result<(), TryPutError> {
      // SAFETY: The caller keeps the contract of `try_advance_mut` for this chunk, which is the
      // target's own `chunk_mut`.
      unsafe { (**self).try_advance_mut(cnt) }
    }

    #[inline]
    fn has_remaining_mut(&self) -> bool {
      (**self).has_remaining_mut()
    }

    #[inline]
    fn put_slice(&mut self, src: &[u8]) {
      (**self).put_slice(src)
    }

    #[inline]
    fn try_put_slice(&mut self, src: &[u8]) -> Result<(), TryPutError> {
      (**self).try_put_slice(src)
    }

    #[inline]
    fn put_bytes(&mut self, val: u8, cnt: usize) {
      (**self).put_bytes(val, cnt)
    }

    #[inline]
    fn try_put_bytes(&mut self, val: u8, cnt: usize) -> Result<(), TryPutError> {
      (**self).try_put_bytes(val, cnt)
    }

    deref_forward_bufmut!(@put
      put_u8 try_put_u8 u8, put_i8 try_put_i8 i8,
      put_u16 try_put_u16 u16, put_u16_le try_put_u16_le u16, put_u16_ne try_put_u16_ne u16,
      put_i16 try_put_i16 i16, put_i16_le try_put_i16_le i16, put_i16_ne try_put_i16_ne i16,
      put_u32 try_put_u32 u32, put_u32_le try_put_u32_le u32, put_u32_ne try_put_u32_ne u32,
      put_i32 try_put_i32 i32, put_i32_le try_put_i32_le i32, put_i32_ne try_put_i32_ne i32,
      put_u64 try_put_u64 u64, put_u64_le try_put_u64_le u64, put_u64_ne try_put_u64_ne u64,
      put_i64 try_put_i64 i64, put_i64_le try_put_i64_le i64, put_i64_ne try_put_i64_ne i64,
      put_u128 try_put_u128 u128, put_u128_le try_put_u128_le u128,
      put_u128_ne try_put_u128_ne u128,
      put_i128 try_put_i128 i128, put_i128_le try_put_i128_le i128,
      put_i128_ne try_put_i128_ne i128,
      put_f32 try_put_f32 f32, put_f32_le try_put_f32_le f32, put_f32_ne try_put_f32_ne f32,
      put_f64 try_put_f64 f64, put_f64_le try_put_f64_le f64, put_f64_ne try_put_f64_ne f64
    );

    deref_forward_bufmut!(@put_n
      put_uint try_put_uint u64, put_uint_le try_put_uint_le u64,
      put_uint_ne try_put_uint_ne u64,
      put_int try_put_int i64, put_int_le try_put_int_le i64, put_int_ne try_put_int_ne i64
    );

    deref_forward_bufmut!(@put_checked
      try_put_uint_checked u64, try_put_uint_checked_le u64, try_put_uint_checked_ne u64,
      try_put_int_checked i64, try_put_int_checked_le i64, try_put_int_checked_ne i64
    );
  };
  (@put $($put:ident $try_put:ident $typ:ident),* $(,)?) => {
    $(
      #[inline]
      fn $put(&mut self, n: $typ) {
        (**self).$put(n)
      }

      #[inline]
      fn $try_put(&mut self, n: $typ) -> Result<(), TryPutError> {
        (**self).$try_put(n)
      }
    )*
  };
  (@put_n $($put:ident $try_put:ident $typ:ident),* $(,)?) => {
    $(
      #[inline]
      fn $put(&mut self, n: $typ, nbytes: usize) {
        (**self).$put(n, nbytes)
      }

      #[inline]
      fn $try_put(&mut self, n: $typ, nbytes: usize) -> Result<(), TryPutIntegerError> {
        (**self).$try_put(n, nbytes)
      }
    )*
  };
  (@put_checked $($try_put:ident $typ:ident),* $(,)?) => {
    $(
      #[inline]
      fn $try_put(&mut self, n: $typ, nbytes: usize) -> Result<(), TryPutIntegerCheckedError> {
        (**self).$try_put(n, nbytes)
      }
    )*
  };
}

// SAFETY: Each required method forwards to the target's, so the target's contract holds for this
// handle unchanged: the chunk is the target's chunk, and its advance is the target's advance.
unsafe impl<T: BufMut + ?Sized> BufMut for &mut T {
  deref_forward_bufmut!();
}

// SAFETY: As for `&mut T`: every required method forwards to the boxed target's.
#[cfg(any(feature = "std", feature = "alloc"))]
unsafe impl<T: BufMut + ?Sized, A: Allocator> BufMut for Box<T, A> {
  deref_forward_bufmut!();
}

// SAFETY: The chunk is the whole slice, which is initialized, writable and borrowed exclusively.
// `remaining_mut` is its length, so the chunk is empty exactly when that is zero. `advance_mut`
// checks `cnt` against the length and then moves the start of the slice past the first `cnt`
// bytes of the chunk.
unsafe impl BufMut for &mut [u8] {
  #[inline]
  fn remaining_mut(&self) -> usize {
    self.len()
  }

  #[inline]
  fn chunk_mut(&mut self) -> &mut UninitSlice {
    UninitSlice::new(self)
  }

  #[inline]
  unsafe fn advance_mut(&mut self, cnt: usize) {
    if self.len() < cnt {
      panic_advance(&TryGetError {
        requested: cnt,
        available: self.len(),
      });
    }

    // Lifetime dance taken from `impl Write for &mut [u8]`.
    let (_, b) = mem::take(self).split_at_mut(cnt);
    *self = b;
  }

  #[inline]
  fn put_slice(&mut self, src: &[u8]) {
    if self.len() < src.len() {
      panic_advance(&TryGetError {
        requested: src.len(),
        available: self.len(),
      });
    }

    self[..src.len()].copy_from_slice(src);
    // SAFETY: We just initialized `src.len()` bytes.
    unsafe { self.advance_mut(src.len()) };
  }

  #[inline]
  fn put_bytes(&mut self, val: u8, cnt: usize) {
    if self.len() < cnt {
      panic_advance(&TryGetError {
        requested: cnt,
        available: self.len(),
      });
    }

    self[..cnt].fill(val);
    // SAFETY: We just initialized `cnt` bytes.
    unsafe { self.advance_mut(cnt) };
  }
}

// SAFETY: The chunk is the whole slice, which is writable and borrowed exclusively; its bytes
// may be uninitialized, which `UninitSlice` allows. `remaining_mut` is its length, so the chunk
// is empty exactly when that is zero. `advance_mut` checks `cnt` against the length and then
// moves the start of the slice past the first `cnt` bytes of the chunk.
unsafe impl BufMut for &mut [MaybeUninit<u8>] {
  #[inline]
  fn remaining_mut(&self) -> usize {
    self.len()
  }

  #[inline]
  fn chunk_mut(&mut self) -> &mut UninitSlice {
    UninitSlice::uninit(self)
  }

  #[inline]
  unsafe fn advance_mut(&mut self, cnt: usize) {
    if self.len() < cnt {
      panic_advance(&TryGetError {
        requested: cnt,
        available: self.len(),
      });
    }

    // Lifetime dance taken from `impl Write for &mut [u8]`.
    let (_, b) = mem::take(self).split_at_mut(cnt);
    *self = b;
  }

  #[inline]
  fn put_slice(&mut self, src: &[u8]) {
    if self.len() < src.len() {
      panic_advance(&TryGetError {
        requested: src.len(),
        available: self.len(),
      });
    }

    UninitSlice::uninit(&mut self[..src.len()]).copy_from_slice(src);
    // SAFETY: We just initialized `src.len()` bytes.
    unsafe { self.advance_mut(src.len()) };
  }

  #[inline]
  fn put_bytes(&mut self, val: u8, cnt: usize) {
    if self.len() < cnt {
      panic_advance(&TryGetError {
        requested: cnt,
        available: self.len(),
      });
    }

    self[..cnt].fill(MaybeUninit::new(val));
    // SAFETY: We just initialized `cnt` bytes.
    unsafe { self.advance_mut(cnt) };
  }
}

/// Appends to the vector, over any allocator. A vector in an arena takes writes here, and becomes a
/// [`Bytes`](crate::Bytes) by `From`, which keeps the buffer.
///
/// Refused memory ends the process, in the `try_` forms too, as std's own appends do. The vector's
/// `try_reserve(n)` first avoids that for the next `n` bytes.
// SAFETY: The chunk is the vector's spare capacity: the slots past its initialized elements,
// which the vector owns and borrows out exclusively. `advance_mut` checks `cnt` against that
// spare capacity before `set_len` exposes its first `cnt` slots, which the caller initialized.
// `remaining_mut` is `isize::MAX - len`, the most bytes an allocation holds, and `chunk_mut`
// grows a full vector before it returns, so the chunk is empty only when that is zero. Growth
// goes through `reserve_std_vec`, which never asks for more than `isize::MAX` bytes while the
// length it makes room for fits.
#[cfg(any(feature = "std", feature = "alloc"))]
unsafe impl<A: Allocator> BufMut for StdVec<u8, A> {
  #[inline]
  fn remaining_mut(&self) -> usize {
    // A vector can never have more than isize::MAX bytes
    isize::MAX as usize - self.len()
  }

  #[inline]
  unsafe fn advance_mut(&mut self, cnt: usize) {
    let len = self.len();
    let remaining = self.capacity() - len;

    if remaining < cnt {
      panic_advance(&TryGetError {
        requested: cnt,
        available: remaining,
      });
    }

    // SAFETY: Addition will not overflow since the sum is at most the capacity, and the caller
    // initialized the `cnt` slots after `len`, the start of the chunk.
    unsafe { self.set_len(len + cnt) };
  }

  #[inline]
  unsafe fn try_advance_mut(&mut self, cnt: usize) -> Result<(), TryPutError> {
    let available = self.capacity() - self.len();
    if cnt > available {
      return Err(TryPutError {
        requested: cnt,
        available,
      });
    }
    // SAFETY: The caller initialized the next `cnt` bytes of the chunk, and `cnt` is within the
    // spare capacity that `advance_mut` checks it against.
    unsafe { self.advance_mut(cnt) };
    Ok(())
  }

  #[inline]
  fn chunk_mut(&mut self) -> &mut UninitSlice {
    if self.capacity() == self.len() {
      // Grow the vec by 64 bytes, or by what remains below isize::MAX, so that this never
      // panics on a capacity overflow.
      reserve_std_vec(self, usize::min(64, isize::MAX as usize - self.len()));
    }

    self.spare_capacity_mut().into()
  }

  // Specialize these methods to write through the vector's own appends. Each reserves through
  // `reserve_std_vec` before the append, which then does not grow, so that a write
  // `remaining_mut` admits never panics on a capacity overflow. `put` and its twin share
  // `put_std_vec`.

  #[inline]
  fn put<T: Buf>(&mut self, src: T)
  where
    Self: Sized,
  {
    if let Err(error) = put_std_vec(self, src) {
      panic_put(error)
    }
  }

  #[inline]
  fn try_put<T: Buf>(&mut self, src: T) -> Result<(), TryPutError>
  where
    Self: Sized,
  {
    put_std_vec(self, src)
  }

  #[inline]
  fn put_u8(&mut self, n: u8) {
    reserve_std_vec(self, 1);
    self.push(n);
  }

  #[inline]
  fn put_i8(&mut self, n: i8) {
    self.put_u8(n as u8);
  }

  #[inline]
  fn put_slice(&mut self, src: &[u8]) {
    reserve_std_vec(self, src.len());
    self.extend_from_slice(src);
  }

  #[inline]
  fn put_bytes(&mut self, val: u8, cnt: usize) {
    // The reservation panics where `len + cnt` overflows. Otherwise it made room for `cnt`
    // bytes, so the sum fits and the resize does not grow.
    reserve_std_vec(self, cnt);
    let new_len = self.len() + cnt;
    self.resize(new_len, val);
  }
}

// `put` and its twin on a standard vector, as the default `try_put` checks: a source that
// `remaining_mut` cannot hold is refused before any byte moves, the copy takes no more than the
// first count, and a source whose count does not fall by exactly the bytes it gave, or that
// yields an empty chunk while it reports bytes, ends the copy with an error before the next
// append.
#[cfg(any(feature = "std", feature = "alloc"))]
fn put_std_vec<T: Buf, A: Allocator>(
  vec: &mut StdVec<u8, A>,
  mut src: T,
) -> Result<(), TryPutError> {
  let requested = src.remaining();
  let available = vec.remaining_mut();
  // An empty first chunk while the source reports bytes is refused here as well, before the
  // reservation.
  if requested > available || (requested != 0 && src.chunk().is_empty()) {
    return Err(TryPutError {
      requested,
      available,
    });
  }

  // In case the src isn't contiguous, reserve upfront, as `bytes` does, so a source that
  // misreports its count can have the vector reserve what it reported.
  reserve_std_vec(vec, requested);

  let mut left = requested;
  while left != 0 {
    let s = src.chunk();
    let cnt = usize::min(s.len(), left);
    if cnt == 0 {
      return Err(TryPutError {
        requested: src.remaining(),
        available: vec.remaining_mut(),
      });
    }
    vec.put_slice(&s[..cnt]);
    src.advance(cnt);
    left -= cnt;
    if src.remaining() != left {
      return Err(TryPutError {
        requested: src.remaining(),
        available: vec.remaining_mut(),
      });
    }
  }
  Ok(())
}

// The validated transfer loop shared by `BufMut::try_put` and compatibility adapters:
// refuses requests past `remaining_mut` or `usize::MAX`, checks for stalled chunks and mismatched
// cursor drops, and returns an error instead of panicking or looping.
pub(crate) fn copy_buf_checked<D: BufMut + ?Sized, S: Buf>(
  dst: &mut D,
  mut src: S,
) -> Result<(), TryPutError> {
  let requested = src.remaining();
  let available = dst.remaining_mut();
  if requested > available || requested == usize::MAX {
    return Err(TryPutError {
      requested,
      available,
    });
  }

  let mut left = requested;
  while left != 0 {
    // An empty source chunk is refused before `chunk_mut`, which can grow `dst`, and an
    // empty chunk of `dst` after it.
    let s = src.chunk();
    let cnt = if s.is_empty() {
      0
    } else {
      let d = dst.chunk_mut();
      let cnt = usize::min(usize::min(s.len(), d.len()), left);
      d[..cnt].copy_from_slice(&s[..cnt]);
      cnt
    };
    if cnt == 0 {
      return Err(TryPutError {
        requested: src.remaining(),
        available: dst.remaining_mut(),
      });
    }

    // SAFETY: We just initialized `cnt` bytes in `dst`.
    unsafe { dst.advance_mut(cnt) };
    src.advance(cnt);
    left -= cnt;
    if src.remaining() != left {
      return Err(TryPutError {
        requested: src.remaining(),
        available: dst.remaining_mut(),
      });
    }
  }
  Ok(())
}

// The existence of this function makes the compiler catch if the BufMut
// trait is "object-safe" or not.
fn _assert_trait_object(_b: &dyn BufMut) {}
