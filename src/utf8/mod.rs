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
//! use packvec::{Buf, Utf8BytesMut};
//! fn needs_buf<B: Buf>(_: B) {}
//! needs_buf(Utf8BytesMut::new());
//! ```
//!
//! A string over another allocator has no way in either:
//!
//! ```compile_fail
//! use packvec::{Buf, Global, Utf8Bytes};
//! fn needs_buf<B: Buf>(_: B) {}
//! let text_over_an_arena = Utf8Bytes::try_copy_from_str_in("ok", &Global).unwrap();
//! needs_buf(text_over_an_arena);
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
//! s.extend([&0xff_u8]);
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
#[doc(hidden)]
pub use traits::__format_utf8bytes;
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

// A debug check of a handle's window at its two ends only: the first byte starts a character and
// the last character is whole. The module's structure holds the invariant, so validating the whole
// string on every access would only make loops over a string quadratic in debug builds and under
// Miri. A window cut through a character, the likely way an edit could break the invariant, shows
// at its ends.
#[inline]
pub(super) fn ends_on_char_boundaries(bytes: &[u8]) -> bool {
  let Some(&first) = bytes.first() else {
    return true;
  };
  // A continuation byte, `0b10xx_xxxx`, cannot start a character.
  if first & 0xc0 == 0x80 {
    return false;
  }
  // The last character starts in the last four bytes.
  let tail = &bytes[bytes.len().saturating_sub(4)..];
  match tail.iter().rposition(|&byte| byte & 0xc0 != 0x80) {
    Some(start) => core::str::from_utf8(&tail[start..]).is_ok(),
    None => false,
  }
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

#[cfg(any(feature = "std", feature = "alloc", feature = "wasm"))]
pub(crate) fn lossy_utf8_len(bytes: &[u8]) -> Option<usize> {
  const REPLACEMENT_LEN: usize = '\u{FFFD}'.len_utf8();
  let mut total = 0_usize;
  for chunk in bytes.utf8_chunks() {
    total = total.checked_add(chunk.valid().len())?;
    if !chunk.invalid().is_empty() {
      total = total.checked_add(REPLACEMENT_LEN)?;
    }
  }
  if total > isize::MAX as usize {
    return None;
  }
  Some(total)
}

#[cfg(any(feature = "std", feature = "alloc", feature = "wasm"))]
pub(crate) fn write_lossy_utf8(bytes: &[u8], mut push: impl FnMut(&str)) {
  for chunk in bytes.utf8_chunks() {
    let valid = chunk.valid();
    if !valid.is_empty() {
      push(valid);
    }
    if !chunk.invalid().is_empty() {
      push("\u{FFFD}");
    }
  }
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

// The routes by which safe code could write bytes that split a character, or move a cursor into
// one, must not exist. Each assertion fails the build where the type implements any of the traits:
// both impls of `AmbiguousIfImpl` then apply, and the call cannot pick one. The `compile_fail`
// examples in this module's documentation show the same routes to a reader.
macro_rules! assert_not_impl_any {
  ($ty:ty: $($trait:path),+ $(,)?) => {
    const _: fn() = || {
      trait AmbiguousIfImpl<A> {
        fn some_item() {}
      }
      impl<T: ?Sized> AmbiguousIfImpl<()> for T {}
      // One marker type per trait, each in its own scope, so that the impls cannot overlap.
      $({
        #[allow(dead_code)]
        struct Invalid;
        impl<T: ?Sized + $trait> AmbiguousIfImpl<Invalid> for T {}
      })+
      let _ = <$ty as AmbiguousIfImpl<_>>::some_item;
    };
  };
}

macro_rules! assert_no_byte_writes {
  ($($ty:ty),+ $(,)?) => {
    $(
      assert_not_impl_any!(
        $ty: crate::Buf,
        crate::BufMut,
        Extend<u8>,
        Extend<&'static u8>,
        AsMut<[u8]>,
        core::borrow::BorrowMut<[u8]>,
      );
      #[cfg(feature = "std")]
      assert_not_impl_any!($ty: std::io::Write);
      #[cfg(feature = "bytes")]
      assert_not_impl_any!($ty: ::bytes::Buf, ::bytes::BufMut);
    )+
  };
}

assert_no_byte_writes!(
  Utf8Bytes,
  Utf8BytesMut,
  Utf8Vec<typenum::U0>,
  Utf8VecMut<typenum::U0>,
  Utf8Bytes<&'static crate::layout::DefaultAlloc>,
  Utf8BytesMut<&'static crate::layout::DefaultAlloc>,
);
