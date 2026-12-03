use super::Buf;
use crate::{
  Bytes, BytesMut,
  error::{TryCopyToBytesError, TryGetError},
};
use core::cmp;
#[cfg(feature = "std")]
use std::io::IoSlice;

/// A `Buf` adapter which limits the bytes read from an underlying buffer.
///
/// This struct is generally created by calling `take()` on `Buf`. See
/// documentation of [`take()`](crate::Buf::take) for more details.
///
/// It is a logic error for the underlying buffer to break the contract of [`Buf`]: to return a
/// chunk that is empty while bytes remain, or a count that does not fall by what is advanced.
/// The behavior resulting from such a logic error is not specified: the limit is then
/// unspecified, and a later read may pass the end of the frame. It is never undefined behavior.
#[derive(Debug)]
pub struct Take<T> {
  inner: T,
  limit: usize,
}

impl<T> Take<T> {
  pub(crate) fn new(inner: T, limit: usize) -> Take<T> {
    Take { inner, limit }
  }

  /// Consumes this `Take`, returning the underlying value.
  ///
  /// # Examples
  ///
  /// ```rust
  /// use packvec::{Buf, BufMut};
  ///
  /// let mut buf = b"hello world".take(2);
  /// let mut dst = [0; 2];
  /// (&mut dst[..]).put(&mut buf);
  /// assert_eq!(&dst, b"he");
  ///
  /// let mut buf = buf.into_inner();
  ///
  /// let mut dst = [0; 9];
  /// (&mut dst[..]).put(&mut buf);
  /// assert_eq!(&dst, b"llo world");
  /// ```
  pub fn into_inner(self) -> T {
    self.inner
  }

  /// Gets a reference to the underlying `Buf`.
  ///
  /// It is inadvisable to directly read from the underlying `Buf`.
  ///
  /// # Examples
  ///
  /// ```rust
  /// use packvec::Buf;
  ///
  /// let buf = b"hello world".take(2);
  ///
  /// assert_eq!(11, buf.get_ref().remaining());
  /// ```
  pub fn get_ref(&self) -> &T {
    &self.inner
  }

  /// Gets a mutable reference to the underlying `Buf`.
  ///
  /// It is inadvisable to directly read from the underlying `Buf`.
  ///
  /// # Examples
  ///
  /// ```rust
  /// use packvec::{Buf, BufMut};
  ///
  /// let mut buf = b"hello world".take(2);
  /// let mut dst = [0; 2];
  ///
  /// buf.get_mut().advance(2);
  ///
  /// (&mut dst[..]).put(&mut buf);
  /// assert_eq!(&dst, b"ll");
  /// ```
  pub fn get_mut(&mut self) -> &mut T {
    &mut self.inner
  }

  /// Returns the maximum number of bytes that can be read.
  ///
  /// # Note
  ///
  /// If the inner `Buf` has fewer bytes than indicated by this method then
  /// that is the actual number of available bytes.
  ///
  /// # Examples
  ///
  /// ```rust
  /// use packvec::Buf;
  ///
  /// let mut buf = b"hello world".take(2);
  ///
  /// assert_eq!(2, buf.limit());
  /// assert_eq!(b'h', buf.get_u8());
  /// assert_eq!(1, buf.limit());
  /// ```
  pub fn limit(&self) -> usize {
    self.limit
  }

  /// Sets the maximum number of bytes that can be read.
  ///
  /// # Note
  ///
  /// If the inner `Buf` has fewer bytes than `lim` then that is the actual
  /// number of available bytes.
  ///
  /// # Examples
  ///
  /// ```rust
  /// use packvec::{Buf, BufMut};
  ///
  /// let mut buf = b"hello world".take(2);
  /// let mut dst = [0; 5];
  ///
  /// (&mut dst[..2]).put(&mut buf);
  /// assert_eq!(&dst[..2], b"he");
  ///
  /// buf.set_limit(3);
  ///
  /// (&mut dst[2..]).put(&mut buf);
  /// assert_eq!(&dst, b"hello");
  /// ```
  pub fn set_limit(&mut self, lim: usize) {
    self.limit = lim
  }
}

impl<T: Buf> Buf for Take<T> {
  fn remaining(&self) -> usize {
    cmp::min(self.inner.remaining(), self.limit)
  }

  fn chunk(&self) -> &[u8] {
    let bytes = self.inner.chunk();
    &bytes[..cmp::min(bytes.len(), self.limit)]
  }

  // An inner buffer may clamp an advance past its count instead of panicking, as `Buf::advance`
  // allows. An advance past both the inner count and the inner chunk is charged the count, so
  // this adapter clamps the same way. One within the chunk is charged in full, even past the
  // count: its bytes were shown, and a chunk longer than the count breaks the contract. `bytes`
  // charges `cnt`.
  fn advance(&mut self, cnt: usize) {
    assert!(cnt <= self.limit);
    let available = self.inner.remaining();
    let charge = if cnt <= available || cnt <= self.inner.chunk().len() {
      cnt
    } else {
      available
    };
    self.inner.advance(cnt);
    self.limit -= charge;
  }

  fn copy_to_bytes(&mut self, len: usize) -> Bytes {
    assert!(len <= self.remaining(), "`len` greater than remaining");

    let r = self.inner.copy_to_bytes(len);
    self.limit -= len;
    r
  }

  // Refuses where `copy_to_bytes` panics: past the count, and where the inner twin refuses,
  // which a buffer that keeps its contract does before anything moves, so the limit stays.
  fn try_copy_to_bytes(&mut self, len: usize) -> Result<Bytes, TryCopyToBytesError> {
    let available = self.remaining();
    if len > available {
      return Err(TryCopyToBytesError::NotEnoughBytes(TryGetError {
        requested: len,
        available,
      }));
    }

    let r = self.inner.try_copy_to_bytes(len)?;
    self.limit -= len;
    Ok(r)
  }

  // The inner buffer's hand-over, within the limit.
  #[inline]
  fn __move_into(&mut self, dst: &mut BytesMut, len: usize) -> bool {
    if len > self.limit || !self.inner.__move_into(dst, len) {
      return false;
    }
    self.limit -= len;
    true
  }

  #[cfg(feature = "std")]
  fn chunks_vectored<'a>(&'a self, dst: &mut [IoSlice<'a>]) -> usize {
    if self.limit == 0 {
      return 0;
    }

    const LEN: usize = 16;
    let mut slices: [IoSlice<'a>; LEN] = [IoSlice::new(&[]); LEN];

    let cnt = self
      .inner
      .chunks_vectored(&mut slices[..dst.len().min(LEN)]);
    let mut limit = self.limit;
    for (i, (dst, slice)) in dst[..cnt].iter_mut().zip(slices.iter()).enumerate() {
      if let Some(buf) = slice.get(..limit) {
        // SAFETY: `slice` is one of the `IoSlice<'a>`s that `chunks_vectored` filled from
        // `&'a self.inner`, so its bytes stay borrowed, unmodified, for `'a`. `IoSlice`'s `Deref`
        // ties `buf` to the borrow of the local array instead of to `'a`; `buf` is a prefix of
        // those same bytes, so it is valid for `'a` too. `IoSlice::as_slice`, which would return
        // the `&'a [u8]` safely, is unstable (rust-lang/rust#132818).
        let buf: &'a [u8] = unsafe { core::slice::from_raw_parts(buf.as_ptr(), buf.len()) };
        *dst = IoSlice::new(buf);
        return i + 1;
      } else {
        *dst = *slice;
        limit -= slice.len();
      }
    }
    cnt
  }
}
