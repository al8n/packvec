//! `Buf` for the byte handles, `BufMut` for the mutable one, and their by-value iterators.

use super::{Buf, BufMut, IntoIter, UninitSlice, panic_advance, panic_copy_to_bytes, panic_put};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::LocalVec;
use crate::{
  Bytes, BytesMut, InlineSize, Vec, VecMut,
  error::{OutOfBounds, TryCopyToBytesError, TryGetError, TryPutError},
};
use core::mem::{self, MaybeUninit};

/// Reads from the cursor: `advance` is [`Vec::advance`], `try_advance` is [`Vec::try_advance`],
/// and `chunk` is the remaining elements.
///
/// `copy_to_bytes` splits a static or heap-backed window without copying it, at every budget, as
/// [`Vec::split_to`] splits it, and returns the frame as a [`Bytes`] on the same storage, as
/// `bytes::Bytes` does. The frame keeps that storage alive. An inline window is copied, which
/// allocates nothing where the frame fits the inline capacity of a `Bytes`.
impl<S: InlineSize> Buf for Vec<u8, S> {
  #[inline]
  fn remaining(&self) -> usize {
    self.len()
  }

  #[inline]
  fn chunk(&self) -> &[u8] {
    self.as_slice()
  }

  #[inline]
  fn advance(&mut self, cnt: usize) {
    <Vec<u8, S>>::advance(self, cnt)
  }

  #[inline]
  fn try_advance(&mut self, cnt: usize) -> Result<(), OutOfBounds> {
    <Vec<u8, S>>::try_advance(self, cnt)
  }

  fn copy_to_bytes(&mut self, len: usize) -> Bytes {
    let available = self.len();
    if len > available {
      panic_advance(&TryGetError {
        requested: len,
        available,
      });
    }
    if let Some(bytes) = S::as_default_vec(self) {
      return bytes.split_to(len);
    }
    if let Some(frame) = self.split_to_default(len) {
      return frame;
    }
    match Bytes::try_copy_from_slice(&self.as_slice()[..len]) {
      Ok(copy) => {
        <Vec<u8, S>>::advance(self, len);
        copy
      }
      Err(error) => panic_copy_to_bytes(TryCopyToBytesError::Capacity(error)),
    }
  }

  fn try_copy_to_bytes(&mut self, len: usize) -> Result<Bytes, TryCopyToBytesError> {
    let available = self.len();
    if len > available {
      return Err(TryCopyToBytesError::NotEnoughBytes(TryGetError {
        requested: len,
        available,
      }));
    }
    if let Some(bytes) = S::as_default_vec(self) {
      return Ok(bytes.split_to(len));
    }
    if let Some(frame) = self.split_to_default(len) {
      return Ok(frame);
    }
    let copy = Bytes::try_copy_from_slice(&self.as_slice()[..len])?;
    <Vec<u8, S>>::advance(self, len);
    Ok(copy)
  }

  // The whole window, when this handle owns it alone: `try_into_mut` refuses a window that
  // another handle shares or that is read-only, and part of a window would share it with the
  // rest. At another budget the window thaws as that budget's own `try_into_mut` thaws it, and
  // its heap window goes to `dst` as it is.
  #[inline]
  fn __move_into(&mut self, dst: &mut BytesMut, len: usize) -> bool {
    if len != self.len() {
      return false;
    }
    let Some(bytes) = S::as_default_vec(self) else {
      return take_whole(self, dst);
    };
    match mem::take(bytes).try_into_mut() {
      Ok(frame) => {
        *dst = frame;
        true
      }
      Err(frame) => {
        *bytes = frame;
        false
      }
    }
  }
}

/// Reads from the window: `advance` is [`LocalVec::advance`], `try_advance` is
/// [`LocalVec::try_advance`], and `chunk` is the window's elements.
///
/// `copy_to_bytes` copies the frame, as the default of [`Buf::copy_to_bytes`] does: a [`Bytes`]
/// can move to another thread, and the `Rc` that a `LocalVec` holds cannot. For the same reason
/// `put` takes nothing over from it.
#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: InlineSize> Buf for LocalVec<u8, S> {
  #[inline]
  fn remaining(&self) -> usize {
    self.len()
  }

  #[inline]
  fn chunk(&self) -> &[u8] {
    self.as_slice()
  }

  #[inline]
  fn advance(&mut self, cnt: usize) {
    <LocalVec<u8, S>>::advance(self, cnt)
  }

  #[inline]
  fn try_advance(&mut self, cnt: usize) -> Result<(), OutOfBounds> {
    <LocalVec<u8, S>>::try_advance(self, cnt)
  }
}

/// Reads from the front, as `bytes::BytesMut` does: `advance` and `try_advance` are the buffer's
/// own, and `chunk` is the elements.
///
/// `copy_to_bytes` copies a frame that fits a `Bytes` inline. With shared ownership it splits a
/// longer frame off a heap window and freezes it without copying, as `bytes::BytesMut` does, at
/// every budget but the two-word one. A two-word buffer freezes only a window that owns its
/// allocation alone from its start, which a split would give up, so it copies its frames and its
/// `freeze` keeps working. Otherwise the frame is copied.
impl<S: InlineSize> Buf for VecMut<u8, S> {
  #[inline]
  fn remaining(&self) -> usize {
    self.len()
  }

  #[inline]
  fn chunk(&self) -> &[u8] {
    self.as_slice()
  }

  #[inline]
  fn advance(&mut self, cnt: usize) {
    <VecMut<u8, S>>::advance(self, cnt)
  }

  #[inline]
  fn try_advance(&mut self, cnt: usize) -> Result<(), OutOfBounds> {
    <VecMut<u8, S>>::try_advance(self, cnt)
  }

  fn copy_to_bytes(&mut self, len: usize) -> Bytes {
    let available = self.len();
    if len > available {
      panic_advance(&TryGetError {
        requested: len,
        available,
      });
    }
    // The default budget freezes without failing where shared ownership exists. Another budget
    // splits its heap window as its own `split_to` does, and the frame freezes at the default
    // budget.
    #[cfg(packvec_atomic)]
    if len > Bytes::INLINE_CAPACITY {
      if let Some(buffer) = S::as_default_vec_mut(self) {
        return buffer.split_to(len).freeze();
      }
      if let Some(frame) = self.split_to_default(len) {
        return frame.freeze();
      }
    }
    match Bytes::try_copy_from_slice(&self.as_slice()[..len]) {
      Ok(copy) => {
        <VecMut<u8, S>>::advance(self, len);
        copy
      }
      Err(error) => panic_copy_to_bytes(TryCopyToBytesError::Capacity(error)),
    }
  }

  fn try_copy_to_bytes(&mut self, len: usize) -> Result<Bytes, TryCopyToBytesError> {
    let available = self.len();
    if len > available {
      return Err(TryCopyToBytesError::NotEnoughBytes(TryGetError {
        requested: len,
        available,
      }));
    }
    #[cfg(packvec_atomic)]
    if len > Bytes::INLINE_CAPACITY {
      if let Some(buffer) = S::as_default_vec_mut(self) {
        return Ok(buffer.split_to(len).freeze());
      }
      if let Some(frame) = self.split_to_default(len) {
        return Ok(frame.freeze());
      }
    }
    let copy = Bytes::try_copy_from_slice(&self.as_slice()[..len])?;
    <VecMut<u8, S>>::advance(self, len);
    Ok(copy)
  }

  // The front `len` bytes of a heap window, split off as a window of their own: the halves of a
  // split own their writable ranges apart, so the front needs no unique owner, and this buffer
  // keeps the rest of its storage. Another budget splits as its own `split_to` does, and the
  // front goes to `dst` as it is; a two-word buffer hands nothing over, so that its `freeze`
  // keeps working. Only with shared ownership: without it, a split moves the rest of the window
  // into a new allocation, a copy as long as the rest, so the default hands nothing over and
  // `put` copies the frame.
  #[cfg(packvec_atomic)]
  #[inline]
  fn __move_into(&mut self, dst: &mut BytesMut, len: usize) -> bool {
    match S::as_default_vec_mut(self) {
      Some(buffer) if !buffer.is_inline() && len <= buffer.len() => {
        *dst = buffer.split_to(len);
        true
      }
      Some(_) => false,
      None => {
        if len > self.len() {
          return false;
        }
        match self.split_to_default(len) {
          Some(frame) => {
            *dst = frame;
            true
          }
          None => false,
        }
      }
    }
  }
}

// The whole window of a handle at a budget other than the default, thawed as that budget's own
// `try_into_mut` thaws it, into the default budget's `dst`. Only with shared ownership: without it
// no static or heap window thaws.
#[cfg(packvec_atomic)]
#[inline]
fn take_whole<S: InlineSize>(source: &mut Vec<u8, S>, dst: &mut BytesMut) -> bool {
  match source.take_mut_default() {
    Some(frame) => {
      *dst = frame;
      true
    }
    None => false,
  }
}

#[cfg(not(packvec_atomic))]
#[inline(always)]
fn take_whole<S: InlineSize>(_: &mut Vec<u8, S>, _: &mut BytesMut) -> bool {
  false
}

/// Writes after the elements, into the buffer's own storage.
///
/// - **A buffer that can grow**, with `alloc` or `std` on a budget of two words or more, reports
///   `isize::MAX - len` as `remaining_mut`, as `bytes::BytesMut` and `std::vec::Vec<u8>` do.
///   `chunk_mut` grows a full buffer by 64 bytes first, as `bytes::BytesMut` does, and the
///   writes grow it as its `reserve` does.
/// - **A buffer that cannot grow**, with a one-word budget or without `alloc` and `std`, reports
///   the bytes its inline storage holds less its `len`: the room after its elements, and the
///   room that reading freed before them. `chunk_mut` is the room after the elements. Where that
///   is full, `chunk_mut` first moves the elements to the front, as `reserve` reclaims, so that
///   the chunk is empty only when `remaining_mut` is zero. The writes reclaim the same way where
///   the room after the elements falls short. A write past `remaining_mut` panics, and its
///   `try_*` twin returns an error.
///
/// `put` into an empty buffer whose storage is inline, at the default budget or any budget of
/// three words or more, takes over the storage of a frame longer than its inline capacity,
/// without copying: the whole heap window of a [`Vec`] of bytes at any budget, where
/// [`Vec::try_into_mut`] would take it without copying, or the front of a heap-backed `VecMut` of
/// bytes at any budget but the two-word one, either directly or through `Take`, `&mut` or `Box`.
/// The inline window of a `Vec`, and a part of its window that `Take` selects, are copied. That
/// needs shared ownership: `alloc` or `std` with native pointer-width atomics or the
/// `extra-platforms` feature. A two-word buffer neither takes a frame over nor hands one over, so
/// that its `freeze` keeps a window that owns its allocation alone. Without shared ownership, and
/// from other sources or for shorter frames, `put` copies the bytes.
///
/// ```
/// use packvec::{BufMut, BytesMutN};
///
/// const ONE_WORD: usize = size_of::<usize>();
/// let storage = BytesMutN::<ONE_WORD>::INLINE_CAPACITY;
/// let mut buffer = BytesMutN::<ONE_WORD>::new();
/// buffer.put_bytes(b'x', storage);
/// assert_eq!(buffer.remaining_mut(), 0);
///
/// // Reading frees room before the cursor, which `remaining_mut` counts and the
/// // next chunk reaches.
/// buffer.advance(2);
/// assert_eq!(buffer.remaining_mut(), 2);
/// assert_eq!(buffer.chunk_mut().len(), 2);
/// buffer.put_slice(b"yz");
/// assert_eq!(buffer.remaining_mut(), 0);
/// assert_eq!(&buffer[storage - 2..], b"yz");
/// ```
// SAFETY: The contract of `BufMut` holds:
// - `chunk_mut` is `spare_capacity_mut`, the slots from `len()` to `capacity()`. This buffer owns
//   them exclusively, inline or in its heap window, whose writable range no sibling window
//   shares, and no element lives there. When they are empty and `remaining_mut` is not, a buffer
//   that can grow reserves first, and one that cannot moves its elements to the front of its
//   inline storage, all of which it owns: the slots after them are then the `remaining_mut`
//   slots. So the chunk is empty exactly when `remaining_mut` is zero. Neither moves a slot that
//   a caller wrote and has not exposed, since the chunk was empty.
// - `advance_mut(cnt)` panics when `cnt` passes that spare capacity. Otherwise `set_len` exposes
//   exactly the first `cnt` slots of the chunk, which the caller initialized, and a `u8` is valid
//   for any initialized byte.
// - `remaining_mut` is `isize::MAX - len` for a buffer that can grow: a `u8` window holds
//   `isize::MAX` bytes, `reserve` grows to any length up to that, and only an allocation failure
//   stops it. For one that cannot, it is the inline storage less the length, which `reserve`
//   reaches by reclaiming. It changes only when the length does.
unsafe impl<S: InlineSize> BufMut for VecMut<u8, S> {
  #[inline]
  fn remaining_mut(&self) -> usize {
    if Self::GROWS {
      // A `u8` window never holds more than isize::MAX bytes.
      isize::MAX as usize - self.len()
    } else {
      self.bounded_room()
    }
  }

  #[inline]
  unsafe fn advance_mut(&mut self, cnt: usize) {
    let len = self.len();
    let remaining = self.capacity() - len;
    if cnt > remaining {
      panic_advance(&TryGetError {
        requested: cnt,
        available: remaining,
      });
    }
    // SAFETY: `cnt` is at most the spare capacity, so `len + cnt` neither overflows nor passes
    // the capacity. The caller initialized the first `cnt` bytes of `chunk_mut`, the slots from
    // `len` to `len + cnt` that `set_len` exposes.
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
      if Self::GROWS {
        // Grow by 64 bytes, as `bytes::BytesMut` does, or by what remains below `isize::MAX`, so
        // that this never panics on a capacity overflow: then there is spare capacity whenever
        // `remaining_mut` is not zero.
        self.reserve(usize::min(64, isize::MAX as usize - self.len()));
      } else {
        // Move the elements to the front where reading freed room before them, so that there is
        // spare capacity whenever `remaining_mut` is not zero. Full storage stays as it is.
        let _ = self.try_reclaim(1);
      }
    }
    self.spare_capacity_mut().into()
  }

  // Specialize these methods to write through the buffer's own appends. A buffer that cannot
  // grow checks its room first, so that the append that follows fits, where it reclaims the room
  // before the elements if the room after them falls short; one that can grows as
  // `extend_from_slice` and `reserve` do, which panic exactly where `remaining_mut` falls short.
  // `put` and its twin share `put_buf`, which checks `remaining_mut` for both.

  #[inline]
  fn put<T: Buf>(&mut self, src: T)
  where
    Self: Sized,
  {
    if let Err(error) = put_buf(self, src) {
      panic_put(error)
    }
  }

  #[inline]
  fn try_put<T: Buf>(&mut self, src: T) -> Result<(), TryPutError>
  where
    Self: Sized,
  {
    put_buf(self, src)
  }

  #[inline]
  fn put_slice(&mut self, src: &[u8]) {
    if !Self::GROWS {
      check_room(self.bounded_room(), src.len());
    }
    self.extend_from_slice(src);
  }

  #[inline]
  fn put_bytes(&mut self, val: u8, cnt: usize) {
    if !Self::GROWS {
      check_room(self.bounded_room(), cnt);
    }
    self.reserve(cnt);
    let len = self.len();
    self.spare_capacity_mut()[..cnt].fill(MaybeUninit::new(val));
    // SAFETY: `reserve` left at least `cnt` spare slots after `len` and kept the length, and the
    // fill initialized the first `cnt` of them.
    unsafe { self.set_len(len + cnt) };
  }

  #[inline]
  fn put_u8(&mut self, n: u8) {
    if !Self::GROWS {
      check_room(self.bounded_room(), 1);
    }
    self.push(n);
  }

  #[inline]
  fn put_i8(&mut self, n: i8) {
    self.put_u8(n as u8);
  }
}

// The check of a write of `requested` bytes into `room` bytes, with the panic of `bytes`.
#[inline]
#[track_caller]
fn check_room(room: usize, requested: usize) {
  if requested > room {
    panic_advance(&TryGetError {
      requested,
      available: room,
    });
  }
}

// `put` and its twin on a buffer, as the default `try_put` checks: a source that `remaining_mut`
// cannot hold is refused before any byte moves, the copy takes no more than the first count, and
// a source whose count does not fall by exactly the bytes it gave, or that yields an empty chunk
// while it reports bytes, ends the copy with an error before the next append. So the appends
// never pass the room that `remaining_mut` reported, and a buffer that cannot grow never
// reaches the panic of its `reserve`.
fn put_buf<S: InlineSize, T: Buf>(
  buffer: &mut VecMut<u8, S>,
  mut src: T,
) -> Result<(), TryPutError> {
  let requested = src.remaining();
  let available = buffer.remaining_mut();
  if requested > available {
    return Err(TryPutError {
      requested,
      available,
    });
  }

  // With shared ownership, an empty buffer whose storage is its own inline payload takes over the
  // storage of a frame longer than that payload, where `src` can hand it over as it is, as
  // `bytes::BytesMut` takes a uniquely owned frame. A shorter frame is copied inline. A heap
  // window keeps its storage, which it may share with the windows split from it. The frame comes
  // through `Buf::__move_into`, never through a `copy_to_bytes` of `src`, which may call `put`
  // again with an empty buffer. Without shared ownership every frame is copied, whatever a hook
  // would hand over.
  #[cfg(packvec_atomic)]
  if requested > VecMut::<u8, S>::INLINE_CAPACITY
    && buffer.is_empty()
    && buffer.is_inline()
    && take_frame(buffer, &mut src, requested)?
  {
    return Ok(());
  }

  // An empty first chunk while the source reports bytes is refused before the reservation,
  // which then moves nothing.
  let first = src.chunk().len();
  if first == 0 && requested != 0 {
    return Err(TryPutError {
      requested,
      available,
    });
  }
  if first < requested {
    // In case the src isn't contiguous, reserve upfront, as `bytes` does, so a source that
    // misreports its count can have the buffer reserve what it reported. A buffer that cannot
    // grow reclaims, and `requested` fits `remaining_mut` either way.
    buffer.reserve(requested);
  }

  let mut left = requested;
  while left != 0 {
    let s = src.chunk();
    let cnt = usize::min(s.len(), left);
    if cnt == 0 {
      return Err(TryPutError {
        requested: src.remaining(),
        available: buffer.remaining_mut(),
      });
    }
    buffer.extend_from_slice(&s[..cnt]);
    src.advance(cnt);
    left -= cnt;
    if src.remaining() != left {
      return Err(TryPutError {
        requested: src.remaining(),
        available: buffer.remaining_mut(),
      });
    }
  }
  Ok(())
}

// The frame that `src` hands over to an empty buffer whose storage is inline: `requested` bytes,
// all of `src`, which `remaining_mut` was checked to hold. The hook writes a new buffer of the
// default budget, the carrier, and this buffer is touched only once the hook's outcome is checked.
// Every outcome of the hook, as `src` shows it, at every budget that asks it:
//
// | The hook                                     | What follows                                   |
// |----------------------------------------------|------------------------------------------------|
// | returns `true` with a frame of `requested`   | the hand-over below                            |
// | bytes, and the count of `src` fell to zero   |                                                |
// | returns `true` with another length, or the   | an error: the carrier is dropped with the      |
// | count of `src` did not fall to zero          | frame, and this buffer is left as it was       |
// | returns `false`, the count of `src` as it    | the carrier is dropped with anything the hook  |
// | was                                          | wrote into it, and `put` copies                |
// | returns `false`, the count of `src` changed  | an error at once, before any byte is copied:   |
// |                                              | the carrier is dropped, this buffer as it was  |
// | panics                                       | the unwind drops the carrier once, with        |
// |                                              | anything the hook wrote into it, and this      |
// |                                              | buffer, untouched, keeps its length and room   |
//
// The hook's contract (`Buf::__move_into`) allows the first and the third rows only: it accepts
// with exactly `requested` bytes and advances `src` past them, or it declines with `src` as it
// was. Any other outcome is a breach, a logic error that only an override of the hidden hook
// outside packvec can commit: `put` and `try_put` may then copy bytes outside the requested frame,
// or fail, and the contents of this buffer are unspecified, but nothing is ever memory-unsafe,
// whatever the hook does. The checks of the other rows narrow a breach's effect where `src` shows
// it, and do not make breaches supported: a breaching hook may have taken bytes from `src`, so
// nothing is copied from it after an error, as the copy stops at a source that breaks its
// contract. Adapters forward the hook without checking it, so a breach behind one can pass them:
// a `Take` caps its count at its limit, which can hide its buffer's cursor.
//
// The hand-over: a buffer of the default budget takes the carrier as it is, and another budget
// takes over its heap window or copies the bytes of an inline one, which a default-budget `Vec`
// hands over to a buffer that holds less inline than it does. A buffer of one or two words asks
// no hook and takes nothing over. Without shared ownership no hook is asked: `put` copies.
#[cfg(packvec_atomic)]
#[inline]
fn take_frame<S: InlineSize, T: Buf>(
  buffer: &mut VecMut<u8, S>,
  src: &mut T,
  requested: usize,
) -> Result<bool, TryPutError> {
  if !VecMut::<u8, S>::SHARES_FRAMES {
    return Ok(false);
  }
  let mut frame = BytesMut::new();
  let handed = src.__move_into(&mut frame, requested);
  let left = src.remaining();
  if !handed && left == requested {
    return Ok(false);
  }
  if !handed || frame.len() != requested || left != 0 {
    return Err(TryPutError {
      requested: left,
      available: buffer.remaining_mut(),
    });
  }
  if let Some(buffer) = S::as_default_vec_mut(buffer) {
    *buffer = frame;
  } else {
    match frame.try_into_budget::<S>() {
      Ok(frame) => *buffer = frame,
      Err(frame) => buffer.extend_from_slice(&frame),
    }
  }
  Ok(true)
}

/// Iterates over the remaining bytes by value, as `bytes::Bytes` does, through [`IntoIter`].
impl<S: InlineSize> IntoIterator for Vec<u8, S> {
  type Item = u8;
  type IntoIter = IntoIter<Vec<u8, S>>;

  #[inline]
  fn into_iter(self) -> Self::IntoIter {
    IntoIter::new(self)
  }
}

/// Iterates over the bytes by value, as `bytes::BytesMut` does, through [`IntoIter`].
impl<S: InlineSize> IntoIterator for VecMut<u8, S> {
  type Item = u8;
  type IntoIter = IntoIter<VecMut<u8, S>>;

  #[inline]
  fn into_iter(self) -> Self::IntoIter {
    IntoIter::new(self)
  }
}
