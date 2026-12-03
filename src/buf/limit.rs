use super::{BufMut, UninitSlice};
use crate::error::TryPutError;
use core::cmp;

/// A `BufMut` adapter which limits the amount of bytes that can be written
/// to an underlying buffer.
///
/// This struct is generally created by calling [`limit()`](crate::BufMut::limit) on `BufMut`.
#[derive(Debug)]
pub struct Limit<T> {
  inner: T,
  limit: usize,
}

impl<T> Limit<T> {
  pub(crate) fn new(inner: T, limit: usize) -> Limit<T> {
    Limit { inner, limit }
  }

  /// Consumes this `Limit`, returning the underlying value.
  pub fn into_inner(self) -> T {
    self.inner
  }

  /// Gets a reference to the underlying `BufMut`.
  ///
  /// It is inadvisable to directly write to the underlying `BufMut`.
  pub fn get_ref(&self) -> &T {
    &self.inner
  }

  /// Gets a mutable reference to the underlying `BufMut`.
  ///
  /// It is inadvisable to directly write to the underlying `BufMut`.
  pub fn get_mut(&mut self) -> &mut T {
    &mut self.inner
  }

  /// Returns the maximum number of bytes that can be written
  ///
  /// # Note
  ///
  /// If the inner `BufMut` has fewer bytes than indicated by this method then
  /// that is the actual number of available bytes.
  pub fn limit(&self) -> usize {
    self.limit
  }

  /// Sets the maximum number of bytes that can be written.
  ///
  /// # Note
  ///
  /// If the inner `BufMut` has fewer bytes than `lim` then that is the actual
  /// number of available bytes.
  pub fn set_limit(&mut self, lim: usize) {
    self.limit = lim
  }
}

// SAFETY: `remaining_mut` is the smaller of the limit and the inner room, and `chunk_mut` is the
// inner chunk cut to the limit: a prefix of it, so its bytes are the inner chunk's first bytes,
// and it is empty only when the limit or the inner room is zero. At a limit of zero it is an
// empty slice, which `advance_mut(0)` alone may follow. `advance_mut` checks `cnt` against the
// limit and passes it to the inner buffer, whose chunk starts where this one does.
unsafe impl<T: BufMut> BufMut for Limit<T> {
  fn remaining_mut(&self) -> usize {
    cmp::min(self.inner.remaining_mut(), self.limit)
  }

  fn chunk_mut(&mut self) -> &mut UninitSlice {
    // A limit of zero takes no byte, so the inner buffer is not asked for a chunk that it could
    // grow to give. `bytes` asks it.
    if self.limit == 0 {
      return UninitSlice::new(&mut []);
    }
    let bytes = self.inner.chunk_mut();
    let end = cmp::min(bytes.len(), self.limit);
    &mut bytes[..end]
  }

  unsafe fn advance_mut(&mut self, cnt: usize) {
    assert!(cnt <= self.limit);
    // SAFETY: The caller initialized the first `cnt` bytes of this chunk, which are the first
    // `cnt` bytes of the inner chunk.
    unsafe { self.inner.advance_mut(cnt) };
    self.limit -= cnt;
  }

  // Refuses where `advance_mut` panics: past the limit, or where the inner twin refuses.
  unsafe fn try_advance_mut(&mut self, cnt: usize) -> Result<(), TryPutError> {
    if cnt > self.limit {
      return Err(TryPutError {
        requested: cnt,
        available: self.limit,
      });
    }
    // SAFETY: As in `advance_mut`: the first `cnt` bytes of this chunk, which the caller
    // initialized, are the first `cnt` bytes of the inner chunk.
    unsafe { self.inner.try_advance_mut(cnt) }?;
    self.limit -= cnt;
    Ok(())
  }
}
