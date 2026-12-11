//! UTF-8 validated string handles over [`Vec`](crate::Vec) and [`VecMut`](crate::VecMut).
//!
//! [`Utf8Vec`] and [`Utf8VecMut`] (and their default-budget aliases [`Utf8Bytes`] and
//! [`Utf8BytesMut`]) maintain valid UTF-8 across every safe constructor and mutator, enforced by
//! module privacy around the inner byte handles. The sole unchecked constructors are
//! `from_utf8_unchecked` on each type.
//!
//! When the optional `simdutf8` feature is enabled, runtime byte-to-UTF-8 validation uses
//! SIMD-accelerated checking (`AVX2` / `SSE4.2` on `x86` and `x86_64`, `NEON` on `aarch64`, and
//! `simd128` on `wasm32` when enabled) on the valid fast path while delegating malformed inputs to
//! [`core::str::from_utf8`] so [`FromUtf8Error`](crate::FromUtf8Error) and
//! [`FromBytesError`](crate::FromBytesError) report exact [`core::str::Utf8Error`] offsets under
//! every feature combination.
//!
//! # Structural UTF-8 Invariant
//!
//! Inner storage fields are private and raw byte-mutation APIs are intentionally omitted:
//!
//! ```compile_fail
//! use packvec::Utf8Bytes;
//! let s = Utf8Bytes::from("ok");
//! let _inner = s.inner;
//! ```
//!
//! ```compile_fail
//! use packvec::Utf8BytesMut;
//! let mut s = Utf8BytesMut::new();
//! let _inner = s.inner;
//! ```
//!
//! ```compile_fail
//! use packvec::{Buf, Utf8Bytes};
//! fn needs_buf<B: Buf>(_: B) {}
//! needs_buf(Utf8Bytes::from("ok"));
//! ```
//!
//! ```compile_fail
//! use packvec::{BufMut, Utf8BytesMut};
//! fn needs_buf_mut<B: BufMut>(_: B) {}
//! needs_buf_mut(Utf8BytesMut::new());
//! ```
//!
//! ```compile_fail
//! use packvec::Utf8BytesMut;
//! let mut s = Utf8BytesMut::new();
//! s.extend([0xff_u8]);
//! ```
//!
//! ```compile_fail
//! use packvec::Utf8BytesMut;
//! let mut s = Utf8BytesMut::new();
//! let _raw: &mut [u8] = s.as_mut();
//! ```
//!
//! ```compile_fail
//! use core::borrow::BorrowMut;
//! use packvec::Utf8BytesMut;
//! let mut s = Utf8BytesMut::new();
//! let _raw: &mut [u8] = s.borrow_mut();
//! ```
//!
//! ```compile_fail
//! use std::io::Write;
//! use packvec::Utf8BytesMut;
//! let mut s = Utf8BytesMut::new();
//! let _ = s.write_all(b"\xff");
//! ```
//!
//! ```compile_fail
//! use packvec::{Bytes, Utf8Bytes};
//! let _ = Utf8Bytes::from_utf8_unchecked(Bytes::from_static(b"\xff"));
//! ```
//!
//! ```compile_fail
//! use packvec::Utf8BytesMut;
//! let mut s = Utf8BytesMut::new();
//! let _raw: &mut [u8] = &mut *s;
//! ```
//!
//! ```compile_fail
//! use packvec::Utf8BytesMut;
//! let mut s = Utf8BytesMut::new();
//! unsafe { s.set_len(1); }
//! ```
//!
//! ```compile_fail
//! use packvec::Utf8BytesMut;
//! let mut s = Utf8BytesMut::new();
//! s.resize(8, 0_u8);
//! ```

mod bytes;
mod bytes_mut;
mod drain;
mod traits;

#[cfg(test)]
mod tests;

pub use bytes::{Utf8Bytes, Utf8BytesN, Utf8Vec};
pub use bytes_mut::{Utf8BytesMut, Utf8BytesMutN, Utf8VecMut};
pub use drain::Utf8Drain;
#[cfg(any(feature = "std", feature = "alloc"))]
pub use traits::StrExt;
pub use traits::{ToUtf8Bytes, Utf8Buf, Utf8BufMut};

use crate::error::{InvalidCharBoundary, OutOfBounds, Utf8EditError, Utf8IndexError};
use core::ops::{Range, RangeBounds};

#[cfg(all(feature = "simdutf8", not(miri)))]
#[cold]
#[inline(never)]
fn validate_utf8_slow(bytes: &[u8]) -> Result<&str, core::str::Utf8Error> {
  core::str::from_utf8(bytes)
}

#[inline]
pub(crate) fn validate_utf8(bytes: &[u8]) -> Result<&str, core::str::Utf8Error> {
  #[cfg(all(feature = "simdutf8", not(miri)))]
  {
    if let Ok(text) = simdutf8::basic::from_utf8(bytes) {
      return Ok(text);
    }
    validate_utf8_slow(bytes)
  }
  #[cfg(not(all(feature = "simdutf8", not(miri))))]
  {
    core::str::from_utf8(bytes)
  }
}

#[inline]
pub(super) fn checked_char_boundary(s: &str, at: usize) -> Result<(), Utf8IndexError> {
  let len = s.len();
  if at > len {
    return Err(OutOfBounds::new(at, len).into());
  }
  if !s.is_char_boundary(at) {
    return Err(InvalidCharBoundary::new(at).into());
  }
  Ok(())
}

#[inline]
pub(super) fn checked_char_range(
  s: &str,
  range: impl RangeBounds<usize>,
) -> Result<Range<usize>, Utf8IndexError> {
  let range = crate::try_checked_range(range, s.len())?;
  if !s.is_char_boundary(range.start) {
    return Err(InvalidCharBoundary::new(range.start).into());
  }
  if !s.is_char_boundary(range.end) {
    return Err(InvalidCharBoundary::new(range.end).into());
  }
  Ok(range)
}

#[cold]
#[inline(never)]
#[track_caller]
pub(super) fn panic_utf8_index(error: Utf8IndexError) -> ! {
  panic!("{error}")
}

#[cold]
#[inline(never)]
#[track_caller]
pub(super) fn panic_utf8_edit(op: &'static str, error: Utf8EditError) -> ! {
  panic!("{op} failed: {error}")
}

#[cold]
#[inline(never)]
#[track_caller]
pub(super) fn panic_subset_outside() -> ! {
  panic!("subset is outside this string")
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[cold]
#[inline(never)]
#[track_caller]
pub(super) fn panic_lossy_does_not_fit() -> ! {
  panic!("lossy UTF-8 string does not fit this handle")
}

const _: () = {
  assert!(size_of::<Utf8Bytes>() == size_of::<crate::Bytes>());
  assert!(size_of::<Option<Utf8Bytes>>() == size_of::<crate::Bytes>());
  assert!(align_of::<Utf8Bytes>() == align_of::<crate::Bytes>());
  assert!(size_of::<Utf8BytesMut>() == size_of::<crate::BytesMut>());
  assert!(size_of::<Option<Utf8BytesMut>>() == size_of::<crate::BytesMut>());
  assert!(align_of::<Utf8BytesMut>() == align_of::<crate::BytesMut>());

  assert!(size_of::<Utf8BytesN<0>>() == size_of::<crate::BytesN<0>>());
  assert!(size_of::<Option<Utf8BytesN<0>>>() == size_of::<crate::BytesN<0>>());
  assert!(size_of::<Utf8BytesMutN<0>>() == size_of::<crate::BytesMutN<0>>());
  assert!(size_of::<Option<Utf8BytesMutN<0>>>() == size_of::<crate::BytesMutN<0>>());

  assert!(size_of::<Utf8BytesN<8>>() == size_of::<crate::BytesN<8>>());
  assert!(size_of::<Option<Utf8BytesN<8>>>() == size_of::<crate::BytesN<8>>());
  assert!(size_of::<Utf8BytesMutN<8>>() == size_of::<crate::BytesMutN<8>>());
  assert!(size_of::<Option<Utf8BytesMutN<8>>>() == size_of::<crate::BytesMutN<8>>());

  assert!(size_of::<Utf8BytesN<16>>() == size_of::<crate::BytesN<16>>());
  assert!(size_of::<Option<Utf8BytesN<16>>>() == size_of::<crate::BytesN<16>>());
  assert!(size_of::<Utf8BytesMutN<16>>() == size_of::<crate::BytesMutN<16>>());
  assert!(size_of::<Option<Utf8BytesMutN<16>>>() == size_of::<crate::BytesMutN<16>>());

  assert!(size_of::<Utf8BytesN<24>>() == size_of::<crate::BytesN<24>>());
  assert!(size_of::<Option<Utf8BytesN<24>>>() == size_of::<crate::BytesN<24>>());
  assert!(size_of::<Utf8BytesMutN<24>>() == size_of::<crate::BytesMutN<24>>());
  assert!(size_of::<Option<Utf8BytesMutN<24>>>() == size_of::<crate::BytesMutN<24>>());

  assert!(size_of::<Utf8BytesN<64>>() == size_of::<crate::BytesN<64>>());
  assert!(size_of::<Option<Utf8BytesN<64>>>() == size_of::<crate::BytesN<64>>());
  assert!(size_of::<Utf8BytesMutN<64>>() == size_of::<crate::BytesMutN<64>>());
  assert!(size_of::<Option<Utf8BytesMutN<64>>>() == size_of::<crate::BytesMutN<64>>());
};
