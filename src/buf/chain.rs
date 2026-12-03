use super::{
  Buf, BufMut, IntoIter, UninitSlice, copy_bytes_across, copy_to_bytes_check, panic_copy_to_bytes,
};
use crate::{
  Bytes,
  error::{TryCopyToBytesError, TryPutError},
};
#[cfg(feature = "std")]
use std::io::IoSlice;

/// A `Chain` sequences two buffers.
///
/// `Chain` is an adapter that links two underlying buffers and provides a
/// continuous view across both buffers. It is able to sequence either immutable
/// buffers, [values of `Buf`](crate::Buf), or mutable buffers, [values of
/// `BufMut`](crate::BufMut).
///
/// This struct is generally created by calling [`chain()`](crate::Buf::chain) on `Buf`. Please
/// see that function's documentation for more detail.
///
/// Its count saturates at `usize::MAX`, as in `bytes`. That takes more than `usize::MAX` bytes in
/// all, which buffers in memory cannot reach on a 64-bit target. Once the count saturates,
/// `chunks_vectored` may return slices that cover more bytes than `remaining()` reports, and may
/// skip bytes that it has not returned, so that its slices are not a contiguous prefix of the
/// bytes. `bytes` 1.12.2 behaves the same.
///
/// # Examples
///
/// ```
/// use packvec::{Bytes, Buf};
///
/// let mut buf = (&b"hello "[..])
///     .chain(&b"world"[..]);
///
/// let full: Bytes = buf.copy_to_bytes(11);
/// assert_eq!(full[..], b"hello world"[..]);
/// ```
#[derive(Debug)]
pub struct Chain<T, U> {
  a: T,
  b: U,
}

impl<T, U> Chain<T, U> {
  /// Creates a new `Chain` sequencing the provided values.
  pub(crate) fn new(a: T, b: U) -> Chain<T, U> {
    Chain { a, b }
  }

  /// Gets a reference to the first underlying `Buf`.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::Buf;
  ///
  /// let buf = (&b"hello"[..])
  ///     .chain(&b"world"[..]);
  ///
  /// assert_eq!(buf.first_ref()[..], b"hello"[..]);
  /// ```
  pub fn first_ref(&self) -> &T {
    &self.a
  }

  /// Gets a mutable reference to the first underlying `Buf`.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::Buf;
  ///
  /// let mut buf = (&b"hello"[..])
  ///     .chain(&b"world"[..]);
  ///
  /// buf.first_mut().advance(1);
  ///
  /// let full = buf.copy_to_bytes(9);
  /// assert_eq!(full, b"elloworld"[..]);
  /// ```
  pub fn first_mut(&mut self) -> &mut T {
    &mut self.a
  }

  /// Gets a reference to the last underlying `Buf`.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::Buf;
  ///
  /// let buf = (&b"hello"[..])
  ///     .chain(&b"world"[..]);
  ///
  /// assert_eq!(buf.last_ref()[..], b"world"[..]);
  /// ```
  pub fn last_ref(&self) -> &U {
    &self.b
  }

  /// Gets a mutable reference to the last underlying `Buf`.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::Buf;
  ///
  /// let mut buf = (&b"hello "[..])
  ///     .chain(&b"world"[..]);
  ///
  /// buf.last_mut().advance(1);
  ///
  /// let full = buf.copy_to_bytes(10);
  /// assert_eq!(full, b"hello orld"[..]);
  /// ```
  pub fn last_mut(&mut self) -> &mut U {
    &mut self.b
  }

  /// Consumes this `Chain`, returning the underlying values.
  ///
  /// # Examples
  ///
  /// ```
  /// use packvec::Buf;
  ///
  /// let chain = (&b"hello"[..])
  ///     .chain(&b"world"[..]);
  ///
  /// let (first, last) = chain.into_inner();
  /// assert_eq!(first[..], b"hello"[..]);
  /// assert_eq!(last[..], b"world"[..]);
  /// ```
  pub fn into_inner(self) -> (T, U) {
    (self.a, self.b)
  }
}

impl<T, U> Buf for Chain<T, U>
where
  T: Buf,
  U: Buf,
{
  fn remaining(&self) -> usize {
    self.a.remaining().saturating_add(self.b.remaining())
  }

  fn chunk(&self) -> &[u8] {
    if self.a.has_remaining() {
      self.a.chunk()
    } else {
      self.b.chunk()
    }
  }

  fn advance(&mut self, mut cnt: usize) {
    let a_rem = self.a.remaining();

    if a_rem != 0 {
      if a_rem >= cnt {
        self.a.advance(cnt);
        return;
      }

      // Consume what is left of a
      self.a.advance(a_rem);

      cnt -= a_rem;
    }

    self.b.advance(cnt);
  }

  // The code of `bytes`: the second buffer's slices follow only once the first's cover all of it,
  // so that the bytes stay in order. The first's slices are summed with checked arithmetic, where
  // `bytes` overflows: slices whose sum passes `usize::MAX` cover more than any count, so the
  // second buffer's do not follow them. A first buffer whose count saturates passes the check
  // with slices of exactly `usize::MAX` bytes that do not cover all of it, as in `bytes`, and the
  // second buffer's slices then skip the bytes it has not returned, as the type's docs state.
  #[cfg(feature = "std")]
  fn chunks_vectored<'a>(&'a self, dst: &mut [IoSlice<'a>]) -> usize {
    let mut n = self.a.chunks_vectored(dst);
    if n == dst.len() {
      return n;
    }
    let a_len = dst[..n]
      .iter()
      .try_fold(0_usize, |sum, slice| sum.checked_add(slice.len()));
    if a_len == Some(self.a.remaining()) {
      n += self.b.chunks_vectored(&mut dst[n..]);
    }
    n
  }

  fn copy_to_bytes(&mut self, len: usize) -> Bytes {
    let a_rem = self.a.remaining();
    if a_rem >= len {
      self.a.copy_to_bytes(len)
    } else if a_rem == 0 {
      self.b.copy_to_bytes(len)
    } else {
      let b_rem = self.b.remaining();
      assert!(len - a_rem <= b_rem, "`len` greater than remaining");
      match self.copy_across(a_rem, b_rem, len) {
        Ok(bytes) => bytes,
        Err(error) => panic_copy_to_bytes(error),
      }
    }
  }

  fn try_copy_to_bytes(&mut self, len: usize) -> Result<Bytes, TryCopyToBytesError> {
    let a_rem = self.a.remaining();
    if a_rem >= len {
      self.a.try_copy_to_bytes(len)
    } else if a_rem == 0 {
      self.b.try_copy_to_bytes(len)
    } else {
      let b_rem = self.b.remaining();
      self.copy_across(a_rem, b_rem, len)
    }
  }
}

impl<T: Buf, U: Buf> Chain<T, U> {
  // The copy of a frame that takes all `a_rem` bytes of the first buffer, at least one and fewer
  // than `len`, and the rest from the second, which holds `b_rem`: one destination, filled from
  // each buffer on its own, as in `bytes`. The count and the room of a `Bytes` are checked before
  // any byte moves, so that a refusal leaves both buffers as they were.
  fn copy_across(
    &mut self,
    a_rem: usize,
    b_rem: usize,
    len: usize,
  ) -> Result<Bytes, TryCopyToBytesError> {
    let available = a_rem.saturating_add(b_rem);
    copy_to_bytes_check(available, len)?;
    copy_bytes_across(&mut self.a, a_rem, &mut self.b, len, available)
  }
}

// SAFETY: `remaining_mut` is the saturating sum of both parts'. `chunk_mut` is the first part's
// chunk while the first part has room and the last part's after, and `advance_mut` advances the
// part whose chunk it was: the first part, by `cnt` when it has that much room, and otherwise all
// of the first part and the rest of `cnt` from the last. Each part keeps its own contract for its
// own chunk, and the chunk is empty only when both parts have no room left.
unsafe impl<T, U> BufMut for Chain<T, U>
where
  T: BufMut,
  U: BufMut,
{
  fn remaining_mut(&self) -> usize {
    self
      .a
      .remaining_mut()
      .saturating_add(self.b.remaining_mut())
  }

  fn chunk_mut(&mut self) -> &mut UninitSlice {
    if self.a.has_remaining_mut() {
      self.a.chunk_mut()
    } else {
      self.b.chunk_mut()
    }
  }

  unsafe fn advance_mut(&mut self, mut cnt: usize) {
    let a_rem = self.a.remaining_mut();

    if a_rem != 0 {
      if a_rem >= cnt {
        // SAFETY: The first part has room, so the chunk was its chunk, and the caller
        // initialized the first `cnt` bytes of it. A caller that keeps the contract passes at
        // most the chunk's length, which is at most this room, so it always takes this branch.
        unsafe { self.a.advance_mut(cnt) };
        return;
      }

      // Consume what is left of a
      // SAFETY: `cnt` passes the first part's room, which its chunk cannot hold. As in `bytes`,
      // the call then vouches for every byte it advances over, in both parts.
      unsafe { self.a.advance_mut(a_rem) };

      cnt -= a_rem;
    }

    // SAFETY: Either the first part has no room, so the chunk was the last part's and the caller
    // initialized `cnt` of its bytes, or the call vouches for them as above.
    unsafe { self.b.advance_mut(cnt) };
  }

  // Refuses where `advance_mut` panics, through the twins of the parts. A `cnt` past the room
  // that both parts report is refused before either part moves. Where `cnt` spans both parts and
  // the last refuses its share below the room it reports, the first part stays advanced, as
  // `advance_mut` leaves it before it panics.
  unsafe fn try_advance_mut(&mut self, cnt: usize) -> Result<(), TryPutError> {
    let a_rem = self.a.remaining_mut();
    let available = a_rem.saturating_add(self.b.remaining_mut());
    if cnt > available {
      return Err(TryPutError {
        requested: cnt,
        available,
      });
    }

    if a_rem != 0 {
      if a_rem >= cnt {
        // SAFETY: As in `advance_mut`, the first part has room, so the chunk was its chunk, and
        // the caller initialized the first `cnt` bytes of it.
        return unsafe { self.a.try_advance_mut(cnt) };
      }

      // SAFETY: As in `advance_mut`, `cnt` passes the first part's room, and the call vouches for
      // every byte it advances over, in both parts.
      unsafe { self.a.try_advance_mut(a_rem) }.map_err(|error| TryPutError {
        requested: cnt,
        available: error.available,
      })?;
      // SAFETY: As above, for the rest of `cnt`, in the last part.
      return unsafe { self.b.try_advance_mut(cnt - a_rem) }.map_err(|error| TryPutError {
        requested: cnt,
        available: a_rem.saturating_add(error.available),
      });
    }

    // SAFETY: As in `advance_mut`, the first part has no room, so the chunk was the last part's
    // and the caller initialized `cnt` of its bytes.
    unsafe { self.b.try_advance_mut(cnt) }
  }
}

impl<T, U> IntoIterator for Chain<T, U>
where
  T: Buf,
  U: Buf,
{
  type Item = u8;
  type IntoIter = IntoIter<Chain<T, U>>;

  fn into_iter(self) -> Self::IntoIter {
    IntoIter::new(self)
  }
}
