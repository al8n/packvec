use super::{Buf, Take};
use crate::{InlineSize, Vec, VecMut};
use core::alloc::Allocator;
#[cfg(any(feature = "std", feature = "alloc"))]
use std::{boxed::Box, collections::VecDeque};

/// Iterator over the bytes contained by the buffer.
///
/// Its size hint is the buffer's `remaining` count. Unlike `bytes`, which implements
/// [`ExactSizeIterator`] for every buffer, it does so only where the count is exact: over byte
/// slices, [`Bytes`](crate::Bytes) and [`BytesMut`](crate::BytesMut) at any budget,
/// `VecDeque<u8>` and `std::io::Cursor`, and [`Take`], `&mut T` and `Box<T>` over one of these.
/// The count of a [`Chain`](super::Chain) saturates at `usize::MAX`, and there the size hint has
/// no upper bound.
///
/// # Examples
///
/// Basic usage:
///
/// ```
/// use packvec::Bytes;
///
/// let buf = Bytes::from(&b"abc"[..]);
/// let mut iter = buf.into_iter();
///
/// assert_eq!(iter.next(), Some(b'a'));
/// assert_eq!(iter.next(), Some(b'b'));
/// assert_eq!(iter.next(), Some(b'c'));
/// assert_eq!(iter.next(), None);
/// ```
#[derive(Debug)]
pub struct IntoIter<T> {
  inner: T,
}

impl<T> IntoIter<T> {
  /// Creates an iterator over the bytes contained by the buffer.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::Bytes;
  ///
  /// let buf = Bytes::from_static(b"abc");
  /// let mut iter = buf.into_iter();
  ///
  /// assert_eq!(iter.next(), Some(b'a'));
  /// assert_eq!(iter.next(), Some(b'b'));
  /// assert_eq!(iter.next(), Some(b'c'));
  /// assert_eq!(iter.next(), None);
  /// ```
  pub fn new(inner: T) -> IntoIter<T> {
    IntoIter { inner }
  }

  /// Consumes this `IntoIter`, returning the underlying value.
  ///
  /// # Examples
  ///
  /// ```rust
  /// use packvec::{Buf, Bytes};
  ///
  /// let buf = Bytes::from(&b"abc"[..]);
  /// let mut iter = buf.into_iter();
  ///
  /// assert_eq!(iter.next(), Some(b'a'));
  ///
  /// let buf = iter.into_inner();
  /// assert_eq!(2, buf.remaining());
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
  /// use packvec::{Buf, Bytes};
  ///
  /// let buf = Bytes::from(&b"abc"[..]);
  /// let mut iter = buf.into_iter();
  ///
  /// assert_eq!(iter.next(), Some(b'a'));
  ///
  /// assert_eq!(2, iter.get_ref().remaining());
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
  /// use packvec::{Buf, Bytes};
  ///
  /// let buf = Bytes::from(&b"abc"[..]);
  /// let mut iter = buf.into_iter();
  ///
  /// assert_eq!(iter.next(), Some(b'a'));
  ///
  /// iter.get_mut().advance(1);
  ///
  /// assert_eq!(iter.next(), Some(b'c'));
  /// ```
  pub fn get_mut(&mut self) -> &mut T {
    &mut self.inner
  }
}

impl<T: Buf> Iterator for IntoIter<T> {
  type Item = u8;

  fn next(&mut self) -> Option<u8> {
    if !self.inner.has_remaining() {
      return None;
    }

    let b = self.inner.chunk()[0];
    self.inner.advance(1);

    Some(b)
  }

  fn size_hint(&self) -> (usize, Option<usize>) {
    let rem = self.inner.remaining();
    // A count of `usize::MAX` can be a saturated one, as a `Chain`'s is past it, with more
    // bytes behind it.
    if rem == usize::MAX {
      (rem, None)
    } else {
      (rem, Some(rem))
    }
  }
}

mod sealed {
  /// A buffer whose `remaining` is its exact count of bytes, which is below `usize::MAX`: the
  /// bytes of one allocation, or a `Take`, `&mut T` or `Box<T>` over such a buffer.
  pub trait ExactRemaining: super::Buf {}
}

use sealed::ExactRemaining;

impl ExactRemaining for &[u8] {}

impl<S: InlineSize, A: Allocator> ExactRemaining for Vec<u8, S, A> {}

impl<S: InlineSize, A: Allocator> ExactRemaining for VecMut<u8, S, A> {}

#[cfg(any(feature = "std", feature = "alloc"))]
impl ExactRemaining for VecDeque<u8> {}

#[cfg(feature = "std")]
impl<T: AsRef<[u8]>> ExactRemaining for std::io::Cursor<T> {}

impl<T: ExactRemaining> ExactRemaining for Take<T> {}

impl<T: ExactRemaining + ?Sized> ExactRemaining for &mut T {}

#[cfg(any(feature = "std", feature = "alloc"))]
impl<T: ExactRemaining + ?Sized, A: Allocator> ExactRemaining for Box<T, A> {}

impl<T: ExactRemaining> ExactSizeIterator for IntoIter<T> {}
