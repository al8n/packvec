use core::{alloc::Allocator, fmt, iter::FusedIterator};

use super::bytes_mut::Utf8VecMut;
use crate::{DefaultSize, InlineSize, layout::DefaultAlloc};

/// A borrowing iterator over a UTF-8 range that is removed when the iterator drops.
///
/// While alive, the original range stays intact in the underlying [`Utf8VecMut`], preserving
/// valid UTF-8 at all times. Dropping the iterator removes the entire selected range even if it
/// was only partly consumed. Calling `core::mem::forget` on it leaves the original string
/// whole and valid UTF-8.
///
/// # Examples
///
/// ```
/// use packvec::Utf8BytesMut;
///
/// let mut text = Utf8BytesMut::try_copy_from_str("aéz").unwrap();
/// let removed: String = text.drain(1..3).collect();
/// assert_eq!(removed, "é");
/// assert_eq!(text.as_str(), "az");
/// ```
pub struct Utf8Drain<'a, S: InlineSize = DefaultSize, A: Allocator = DefaultAlloc> {
  buf: &'a mut Utf8VecMut<S, A>,
  start: usize,
  end: usize,
  front: usize,
  back: usize,
}

impl<'a, S: InlineSize, A: Allocator> Utf8Drain<'a, S, A> {
  /// # Safety
  ///
  /// `start <= end <= buf.len()`, and both lie on UTF-8 character boundaries of `buf`: the
  /// guarantee of a range that `checked_char_range` returned for `buf`. The drop removes
  /// `start..end` unchecked, and the drain holds the only borrow of `buf` until then.
  #[inline]
  pub(super) unsafe fn new(buf: &'a mut Utf8VecMut<S, A>, start: usize, end: usize) -> Self {
    debug_assert!(start <= end && end <= buf.len());
    debug_assert!(buf.as_str().is_char_boundary(start));
    debug_assert!(buf.as_str().is_char_boundary(end));
    Self {
      buf,
      start,
      end,
      front: start,
      back: end,
    }
  }

  /// Returns the remaining not-yet-yielded portion of the drained range.
  #[inline]
  pub fn as_str(&self) -> &str {
    &self.buf.as_str()[self.front..self.back]
  }
}

impl<S: InlineSize, A: Allocator> fmt::Debug for Utf8Drain<'_, S, A> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_tuple("Utf8Drain").field(&self.as_str()).finish()
  }
}

impl<S: InlineSize, A: Allocator> AsRef<str> for Utf8Drain<'_, S, A> {
  #[inline]
  fn as_ref(&self) -> &str {
    self.as_str()
  }
}

impl<S: InlineSize, A: Allocator> AsRef<[u8]> for Utf8Drain<'_, S, A> {
  #[inline]
  fn as_ref(&self) -> &[u8] {
    self.as_str().as_bytes()
  }
}

impl<S: InlineSize, A: Allocator> Iterator for Utf8Drain<'_, S, A> {
  type Item = char;

  #[inline]
  fn next(&mut self) -> Option<Self::Item> {
    let ch = self.as_str().chars().next()?;
    self.front += ch.len_utf8();
    Some(ch)
  }

  #[inline]
  fn size_hint(&self) -> (usize, Option<usize>) {
    let bytes = self.back - self.front;
    (bytes.div_ceil(4), Some(bytes))
  }
}

impl<S: InlineSize, A: Allocator> DoubleEndedIterator for Utf8Drain<'_, S, A> {
  #[inline]
  fn next_back(&mut self) -> Option<Self::Item> {
    let ch = self.as_str().chars().next_back()?;
    self.back -= ch.len_utf8();
    Some(ch)
  }
}

impl<S: InlineSize, A: Allocator> FusedIterator for Utf8Drain<'_, S, A> {}

impl<S: InlineSize, A: Allocator> Drop for Utf8Drain<'_, S, A> {
  fn drop(&mut self) {
    // SAFETY: The caller of `Utf8Drain::new` guaranteed `self.start <= self.end <=
    // self.buf.len()` at UTF-8 character boundaries, and `self.buf` has been exclusively
    // borrowed, unchanged, since then: the drain only reads it.
    unsafe { self.buf.remove_char_range(self.start, self.end) };
  }
}
