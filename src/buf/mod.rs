//! Reading bytes from buffers and writing bytes to them: [`Buf`] and [`BufMut`], with their
//! adapters.
//!
//! A buffer is any structure that contains a sequence of bytes, contiguous or not. [`Buf`] reads
//! from one and [`BufMut`] writes to one. They can be thought of as iterators for byte
//! structures, with an API made for byte slices.
//!
//! The traits mirror `bytes::Buf` and `bytes::BufMut` of `bytes` 1.12: the same methods,
//! defaults, panics and safety contract, so that code ports by changing its imports. Each method
//! that panics on its arguments also has a `try_*` twin, which returns an error where the method
//! panics: from [`Buf::try_advance`] and [`BufMut::try_advance_mut`] to the twins of
//! [`UninitSlice`], whose range indexing has [`UninitSlice::try_index`] and
//! [`UninitSlice::try_index_mut`]. The default `try_advance` refuses wherever the contract allows
//! `advance` to panic, past `remaining()`, even over a buffer whose `advance` clamps there
//! instead, as the contract also allows. Such a buffer overrides `try_advance` to match, and
//! [`Take`] and [`Chain`], which keep the default, refuse over it what their `advance` accepts.
//!
//! Code ported from `bytes` meets these differences:
//!
//! - The twins of the variable-width integer reads, such as [`Buf::try_get_uint`], return
//!   [`TryGetIntegerError`] where those of `bytes` return `TryGetError`, and a byte count past 8
//!   is an error where `bytes` panics. A caller handles both arms.
//! - The default of [`Buf::copy_to_bytes`] calls [`Buf::try_copy_to_bytes`], the method to
//!   override, so that the two cannot disagree. A type that overrides `copy_to_bytes` alone, as
//!   code written for `bytes` does, keeps the copying default of the twin. So does the default
//!   of [`BufMut::put`] call [`BufMut::try_put`].
//! - [`BufMut::put`] refuses a source whose `remaining` is `usize::MAX`, a count that can be a
//!   saturated one. The copies that pull a source chunk by chunk, `put`, `copy_to_slice`, the
//!   reads that span chunks and the default `copy_to_bytes`, check that the source keeps its
//!   contract: a chunk that is empty while bytes remain, or a `remaining` that does not fall by
//!   exactly the bytes taken, stops the copy, with an error from the twin and a panic from the
//!   form, where `bytes` copies the same bytes again or loops without end.
//! - The `Write` of `Writer` keeps the default `write_all`, which calls `write` until every
//!   byte is written. `bytes` overrides it to take `remaining_mut()` once, which fails part way
//!   on a buffer that reports less room than it takes.
//! - `put` into a byte buffer never calls the source's `copy_to_bytes`, which `bytes` does to take
//!   over a frame, and then only into a buffer with no capacity. With shared ownership, an empty
//!   buffer whose storage is inline, at the default budget or any budget of three words or more,
//!   takes over the storage of a frame longer than its inline capacity: the whole heap window of
//!   a byte `Vec` of any budget, where its `try_into_mut` would take the window without copying,
//!   or the front of a heap-backed byte `VecMut` of any budget but the two-word one. The inline
//!   window of a `Vec`, and a part of its window that `Take` selects, are copied. This holds between
//!   two handles over the default allocator, and any other pair copies. A two-word
//!   buffer neither takes a frame over nor hands one over, so that its `freeze` keeps working.
//!   `put` copies from every other source, and from every source without shared ownership.
//! - The `copy_to_bytes` of a byte `VecMut` copies a frame that fits a `Bytes` inline, and every
//!   frame at the two-word budget or without shared ownership, where `bytes` splits every frame
//!   off. It copies every frame over an allocator other than the default one, and so does that of a
//!   byte `Vec` with a heap block, since the frame is a `Bytes` of the default allocator.
//! - [`IntoIter`] is an `ExactSizeIterator` only over buffers whose count is exact, which a
//!   [`Chain`] is not: its count saturates at `usize::MAX`.
//! - A chunk longer than one `IoSlice` holds, past `u32::MAX` bytes on Windows and UEFI, goes out
//!   of `chunks_vectored` in several slices, where `bytes` panics.
//! - [`Take`] charges its limit `cnt` for an advance, as `bytes` does, except for an advance past
//!   both the count and the chunk of its buffer, which it charges the count: a buffer that clamps
//!   such an advance, as `Buf::advance` allows, is charged what it took.
//! - An exhausted [`Limit`] returns an empty chunk from `chunk_mut` without asking its buffer,
//!   which a full vector would grow to give. `bytes` asks it.
//! - A [`Take`] over a buffer that breaks the `Buf` contract, with a chunk that is empty while
//!   bytes remain or a count that does not fall by what is advanced, is a logic error: the limit
//!   is then unspecified, and a later read may pass the end of the frame. It is never undefined
//!   behavior.
//!
//! [`TryGetIntegerError`]: crate::error::TryGetIntegerError

mod buf_impl;
mod buf_mut;
mod chain;
mod handle;
mod iter;
mod limit;
#[cfg(feature = "std")]
mod reader;
mod take;
#[cfg(all(test, any(feature = "std", feature = "alloc")))]
mod tests;
mod uninit_slice;
#[cfg(any(feature = "std", feature = "alloc"))]
mod vec_deque;
#[cfg(feature = "std")]
mod writer;

pub use buf_impl::Buf;
pub use buf_mut::BufMut;
pub use chain::Chain;
pub use iter::IntoIter;
pub use limit::Limit;
#[cfg(feature = "std")]
pub use reader::Reader;
pub use take::Take;
pub use uninit_slice::UninitSlice;
#[cfg(feature = "std")]
pub use writer::Writer;

#[cfg(feature = "bytes")]
pub(crate) use buf_mut::copy_buf_checked;

use crate::{
  Bytes, BytesMut,
  error::{TryCopyToBytesError, TryGetError, TryPutError},
};
#[cfg(any(feature = "std", feature = "alloc"))]
use core::alloc::Allocator;
#[cfg(feature = "std")]
use std::io::IoSlice;
#[cfg(any(feature = "std", feature = "alloc"))]
use std::vec::Vec as StdVec;

// The panic of a read or write past the end, with the text of `bytes`.
#[cold]
#[inline(never)]
#[track_caller]
pub(crate) fn panic_advance(error: &TryGetError) -> ! {
  panic!(
    "advance out of bounds: the len is {} but advancing by {}",
    error.available, error.requested
  )
}

// The panic of `put` where `try_put` returns `error`, with the text of `bytes`.
#[cold]
#[inline(never)]
#[track_caller]
fn panic_put(error: TryPutError) -> ! {
  panic_advance(&TryGetError {
    requested: error.requested(),
    available: error.available(),
  })
}

// The panic of a variable-width integer whose byte count `nbytes` exceeds the `size` bytes of its
// integer type, with the text of `bytes`.
#[cold]
#[inline(never)]
#[track_caller]
pub(crate) fn panic_does_not_fit(size: usize, nbytes: usize) -> ! {
  panic!("size too large: the integer type can fit {size} bytes, but nbytes is {nbytes}")
}

// The panic of `copy_to_bytes` where `try_copy_to_bytes` returns `error`.
#[cold]
#[inline(never)]
#[track_caller]
pub(crate) fn panic_copy_to_bytes(error: TryCopyToBytesError) -> ! {
  match error {
    TryCopyToBytesError::NotEnoughBytes(error) => panic_advance(&error),
    TryCopyToBytesError::Capacity(error) => panic!(
      "copy out of bounds: Bytes can hold {} bytes but copying {}",
      error.available(),
      error.requested()
    ),
  }
}

// The check of `copy_to_bytes` and of its twin, against the `remaining` bytes of the source and
// the room of a `Bytes`: the length that `Bytes::try_copy_from_slice` accepts.
#[inline]
pub(crate) fn copy_to_bytes_check(remaining: usize, len: usize) -> Result<(), TryCopyToBytesError> {
  if remaining < len {
    return Err(TryCopyToBytesError::NotEnoughBytes(TryGetError {
      requested: len,
      available: remaining,
    }));
  }
  let available = Bytes::copy_limit();
  if len > available {
    return Err(TryCopyToBytesError::Capacity(TryPutError::new(
      len, available,
    )));
  }
  Ok(())
}

// Copies the next `len` bytes of `buf` into a new `Bytes`, chunk by chunk, as the default
// `copy_to_bytes` of `bytes` does. `copy_to_bytes_check` must have accepted `len` for `buf`.
//
// A source that yields an empty chunk before `len` bytes, or whose `remaining` does not move as
// `fell_by` requires after an advance, breaks its contract, and the copy stops there with an
// error. The copy takes no more than `len` bytes. An empty first chunk is refused before the
// allocation, so a source that reports more than it yields does not make it allocate `len`.
fn copy_bytes<B: Buf + ?Sized>(buf: &mut B, len: usize) -> Result<Bytes, TryCopyToBytesError> {
  if len != 0 && buf.chunk().is_empty() {
    return Err(stalled_copy(len, buf.remaining()));
  }
  let mut copy = Gather::new(len);
  pull(buf, len, |bytes| copy.push(bytes))?;
  Ok(copy.finish())
}

// Copies the next `len` bytes of a chain as `bytes` does: all `a_len` bytes of its first buffer
// `a`, at least one and fewer than `len`, and then the rest from `b`, each buffer drained on its
// own, so that `a` is not asked again while `b` is read. `available` is the count of the chain,
// against which `copy_to_bytes_check` must have accepted `len`. Each buffer is held to the
// checks of `copy_bytes`, and an error reports the bytes that the frame still wants and the
// count of the chain.
fn copy_bytes_across<A: Buf + ?Sized, B: Buf + ?Sized>(
  a: &mut A,
  a_len: usize,
  b: &mut B,
  len: usize,
  available: usize,
) -> Result<Bytes, TryCopyToBytesError> {
  if a.chunk().is_empty() {
    return Err(stalled_copy(len, available));
  }
  let mut copy = Gather::new(len);
  pull(a, a_len, |bytes| copy.push(bytes)).map_err(|error| match error {
    TryCopyToBytesError::NotEnoughBytes(error) => stalled_copy(
      error.requested + (len - a_len),
      error.available.saturating_add(b.remaining()),
    ),
    error => error,
  })?;
  pull(b, len - a_len, |bytes| copy.push(bytes))?;
  Ok(copy.finish())
}

// The destination of a copy of `len` bytes. A frame that fits inline is gathered in an inline
// `BytesMut`, which allocates nothing and freezes inline. A longer frame, which
// `copy_to_bytes_check` admits only with shared ownership, is gathered in a vector of exactly
// `len` bytes that the `Bytes` adopts without a copy: the one allocation of
// `Bytes::copy_from_slice`.
enum Gather {
  Inline(BytesMut),
  #[cfg(packvec_atomic)]
  Vector(StdVec<u8>),
}

impl Gather {
  fn new(len: usize) -> Self {
    #[cfg(packvec_atomic)]
    if len > Bytes::INLINE_CAPACITY {
      return Self::Vector(StdVec::with_capacity(len));
    }
    Self::Inline(BytesMut::with_capacity(len))
  }

  #[inline]
  fn push(&mut self, bytes: &[u8]) {
    match self {
      Self::Inline(copy) => copy.extend_from_slice(bytes),
      #[cfg(packvec_atomic)]
      Self::Vector(copy) => copy.extend_from_slice(bytes),
    }
  }

  fn finish(self) -> Bytes {
    match self {
      Self::Inline(copy) => copy.freeze(),
      #[cfg(packvec_atomic)]
      Self::Vector(copy) => Bytes::from(copy),
    }
  }
}

// Takes `len` bytes of `buf` into `push`, chunk by chunk, with the checks that `copy_bytes`
// describes.
pub(crate) fn pull<B: Buf + ?Sized>(
  buf: &mut B,
  len: usize,
  mut push: impl FnMut(&[u8]),
) -> Result<(), TryCopyToBytesError> {
  let mut taken = 0;
  let mut count = buf.remaining();
  while taken < len {
    let chunk = buf.chunk();
    let cnt = usize::min(chunk.len(), len - taken);
    if cnt == 0 {
      return Err(stalled_copy(len - taken, buf.remaining()));
    }
    push(&chunk[..cnt]);
    taken += cnt;
    buf.advance(cnt);
    let next = buf.remaining();
    if !fell_by(count, next, cnt) {
      return Err(stalled_copy(len - taken, next));
    }
    count = next;
  }
  Ok(())
}

// Whether a buffer's `remaining` moved from `before` to `after` as an advance by `cnt` moves it:
// down by exactly `cnt` from a finite count. A count of `usize::MAX` can be a saturated one, as a
// `Chain`'s is, which stays there while bytes go, so from it any count of at least
// `usize::MAX - cnt` passes; the first count below it is checked from then on.
#[inline]
fn fell_by(before: usize, after: usize, cnt: usize) -> bool {
  if before == usize::MAX {
    after >= usize::MAX - cnt
  } else {
    before.checked_sub(cnt) == Some(after)
  }
}

// The error of a copy that a source stopped, with the bytes still wanted and the count it
// reports.
#[cold]
pub(crate) fn stalled_copy(requested: usize, available: usize) -> TryCopyToBytesError {
  TryCopyToBytesError::NotEnoughBytes(TryGetError {
    requested,
    available,
  })
}

// Makes room in `vec` for `additional` more bytes, as `Vec::reserve` does, except that it
// reserves exactly where the doubling of `reserve` would pass `isize::MAX` bytes. `reserve`
// panics there even when `len + additional` fits, and `remaining_mut` counts every length up to
// that bound.
#[cfg(any(feature = "std", feature = "alloc"))]
#[inline]
fn reserve_std_vec<A: Allocator>(vec: &mut StdVec<u8, A>, additional: usize) {
  if additional > vec.capacity() - vec.len() {
    grow_std_vec(vec, additional);
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[cold]
#[inline(never)]
fn grow_std_vec<A: Allocator>(vec: &mut StdVec<u8, A>, additional: usize) {
  if doubling_passes(vec.capacity(), isize::MAX as usize) {
    vec.reserve_exact(additional);
  } else {
    vec.reserve(additional);
  }
}

// Whether `Vec::reserve`, which grows a capacity to at least twice its size, asks for more than
// `max` bytes when it grows `capacity`.
#[cfg(any(feature = "std", feature = "alloc"))]
const fn doubling_passes(capacity: usize, max: usize) -> bool {
  capacity > max / 2
}

// The most bytes that one `IoSlice` holds. On Windows and UEFI its length is 32 bits wide, and
// `IoSlice::new` panics past `u32::MAX`.
#[cfg(feature = "std")]
const IO_SLICE_MAX: usize = if cfg!(any(windows, target_os = "uefi")) {
  u32::MAX as usize
} else {
  usize::MAX
};

// Writes `chunks` into `dst` in order, each as slices of at most `max` bytes, and returns how
// many slices it wrote. A chunk starts only once every byte before it has gone out, so the slices
// hold a prefix of the bytes even where `dst` runs out inside a chunk.
#[cfg(feature = "std")]
fn io_slices<'a>(chunks: &[&'a [u8]], dst: &mut [IoSlice<'a>], max: usize) -> usize {
  let mut written = 0;
  for &chunk in chunks {
    let mut rest = chunk;
    while !rest.is_empty() {
      let Some(slot) = dst.get_mut(written) else {
        return written;
      };
      let (head, tail) = rest.split_at(usize::min(rest.len(), max));
      *slot = IoSlice::new(head);
      written += 1;
      rest = tail;
    }
  }
  written
}
