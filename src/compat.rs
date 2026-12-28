//! Explicit compatibility adapters between `packvec` and `bytes` buffer traits.
//!
//! When the `bytes` feature is enabled, this crate's own handles ([`Bytes`],
//! [`BytesMut`](crate::BytesMut), [`Vec<u8, S>`](crate::Vec), [`VecMut<u8, S>`](crate::VecMut)) and
//! [`bytes::Bytes`], [`bytes::BytesMut`] implement both traits directly.
//!
//! For arbitrary third-party types, or to adapt a `bytes` wrapper without writing a new impl, each
//! adapter is named for the side whose buffer it wraps. [`BytesBuf`] wraps a buffer of the `bytes`
//! crate, a `bytes::Buf` or `bytes::BufMut`, and implements [`packvec::Buf`](crate::Buf) or
//! [`packvec::BufMut`](crate::BufMut) for it. [`PackvecBuf`] wraps a buffer of this crate and
//! implements `bytes::Buf` or `bytes::BufMut` for it. Both forward every required and provided
//! method so custom overrides stay intact, apart from the cases below.
//!
//! # Variable-width `try_get_*` and `try_advance_mut` behavior
//!
//! `bytes::Buf::try_get_uint` and `try_get_int` (and their `_le` / `_ne` variants) return
//! `bytes::TryGetError` and panic if `nbytes > 8`, whereas [`Buf`] returns
//! [`TryGetIntegerError::InvalidLength`]. [`BytesBuf`] checks `nbytes > 8` before forwarding so
//! its `try_*` reads never panic; [`PackvecBuf`] maps `InvalidLength` back into `bytes`' panic and
//! `NotEnoughBytes` into `bytes::TryGetError`.
//!
//! Because `bytes::BufMut` exposes no non-mutating spare-capacity query (`chunk_mut` may grow a
//! full buffer), [`BufMut::try_advance_mut`] on [`BytesBuf`] checks `B::remaining_mut()` rather
//! than the current uninitialized spare slice length (unlike the direct [`BufMut`] implementation
//! on [`bytes::BytesMut`]). So on a buffer that grows, whose chunk can be shorter than
//! `remaining_mut()`, a `cnt` past the current chunk and within `remaining_mut()` reaches
//! `B::advance_mut`, which panics, as `bytes` asks of it. Only a caller that has already broken
//! the safety contract of `try_advance_mut`, by exposing bytes of no chunk it wrote, gets there.
//!
//! # `copy_to_bytes` without shared ownership and checked `BytesBuf::put`
//!
//! Without shared ownership, `bytes::Buf::copy_to_bytes` on [`PackvecBuf`] calls the wrapped
//! buffer's `try_copy_to_bytes` and not its `copy_to_bytes`, and copies the frame itself where that
//! refuses past the inline capacity. So there an override of `copy_to_bytes` alone is not called.
//!
//! [`BufMut::put`] on [`BytesBuf`] uses the trait's default checked [`BufMut::try_put`] loop rather
//! than `B::put`, so a `usize::MAX` count or a stalled source or destination stops and panics as
//! [`BufMut::put`] specifies; an override of `bytes::BufMut::put` on `B` is not called.
//!
//! # Growth through `BytesBuf`
//!
//! [`BytesBuf`] writes through `B`'s own `bytes::BufMut` methods, so `B` grows as it does under
//! `bytes`, panics included. A `bytes::BytesMut` keeps its consumed prefix (`advance`,
//! `split_to`) in the vector it grows, while its `remaining_mut()` counts only its length. So on a
//! wrapped `bytes::BytesMut` with such a prefix, a write within `remaining_mut()` that grows it
//! past `isize::MAX` bytes with the prefix counted panics with a capacity overflow inside `bytes`,
//! and so do the `try_*` forms, which check `remaining_mut()` alone. The direct [`BufMut`]
//! implementation on `bytes::BytesMut` leaves the prefix behind where keeping it would overflow.
//!
//! ```
//! use packvec::Buf;
//! use packvec::compat::{BytesBuf, PackvecBuf};
//!
//! let src = b"\x00\x2ahello";
//! let mut reader = BytesBuf::new(&src[..]);
//! assert_eq!(reader.try_get_uint(2), Ok(42));
//!
//! let mut out = [0u8; 5];
//! {
//!   let mut writer = PackvecBuf::new(&mut out[..]);
//!   bytes::BufMut::put_slice(&mut writer, reader.chunk());
//! }
//! assert_eq!(&out, b"hello");
//! ```

#[cfg(feature = "std")]
use std::io::IoSlice;

use crate::{
  Buf, BufMut, Bytes, InvalidIntegerLength, TryCopyToBytesError, TryGetError, TryGetIntegerError,
  TryPutError,
  buf::{
    UninitSlice, copy_buf_checked, copy_to_bytes_check, panic_copy_to_bytes, panic_does_not_fit,
  },
};

/// Wraps a buffer of the `bytes` crate, a [`bytes::Buf`] or [`bytes::BufMut`], to implement
/// [`packvec::Buf`](crate::Buf) or [`packvec::BufMut`](crate::BufMut).
#[derive(Debug, Clone)]
pub struct BytesBuf<B>(B);

/// Wraps a buffer of this crate, a [`packvec::Buf`](crate::Buf) or
/// [`packvec::BufMut`](crate::BufMut), to implement [`bytes::Buf`] or [`bytes::BufMut`].
#[derive(Debug, Clone)]
pub struct PackvecBuf<B>(B);

macro_rules! compat_accessors {
  ($($wrapper:ident),* $(,)?) => {
    $(
      impl<B> $wrapper<B> {
        /// Wraps `inner` in the compatibility adapter.
        #[inline]
        pub const fn new(inner: B) -> Self {
          Self(inner)
        }

        /// Consumes the adapter and returns the underlying buffer.
        #[inline]
        pub fn into_inner(self) -> B {
          self.0
        }

        /// Returns a shared reference to the underlying buffer.
        #[inline]
        pub const fn get_ref(&self) -> &B {
          &self.0
        }

        /// Returns a mutable reference to the underlying buffer.
        #[inline]
        pub fn get_mut(&mut self) -> &mut B {
          &mut self.0
        }
      }

      impl<B> From<B> for $wrapper<B> {
        #[inline]
        fn from(inner: B) -> Self {
          Self(inner)
        }
      }
    )*
  };
}

compat_accessors!(BytesBuf, PackvecBuf);

macro_rules! forward_buf_core {
  ($get_err:ty) => {
    #[inline]
    fn remaining(&self) -> usize {
      self.0.remaining()
    }

    #[inline]
    fn chunk(&self) -> &[u8] {
      self.0.chunk()
    }

    #[cfg(feature = "std")]
    #[inline]
    fn chunks_vectored<'a>(&'a self, dst: &mut [IoSlice<'a>]) -> usize {
      self.0.chunks_vectored(dst)
    }

    #[inline]
    fn advance(&mut self, cnt: usize) {
      self.0.advance(cnt)
    }

    #[inline]
    fn has_remaining(&self) -> bool {
      self.0.has_remaining()
    }

    #[inline]
    fn copy_to_slice(&mut self, dst: &mut [u8]) {
      self.0.copy_to_slice(dst)
    }

    #[inline]
    fn try_copy_to_slice(&mut self, dst: &mut [u8]) -> Result<(), $get_err> {
      self.0.try_copy_to_slice(dst).map_err(Into::into)
    }

    forward_buf_core!(
      @fixed $get_err,
      get_u8 try_get_u8 u8,
      get_i8 try_get_i8 i8,
      get_u16 try_get_u16 u16,
      get_u16_le try_get_u16_le u16,
      get_u16_ne try_get_u16_ne u16,
      get_i16 try_get_i16 i16,
      get_i16_le try_get_i16_le i16,
      get_i16_ne try_get_i16_ne i16,
      get_u32 try_get_u32 u32,
      get_u32_le try_get_u32_le u32,
      get_u32_ne try_get_u32_ne u32,
      get_i32 try_get_i32 i32,
      get_i32_le try_get_i32_le i32,
      get_i32_ne try_get_i32_ne i32,
      get_u64 try_get_u64 u64,
      get_u64_le try_get_u64_le u64,
      get_u64_ne try_get_u64_ne u64,
      get_i64 try_get_i64 i64,
      get_i64_le try_get_i64_le i64,
      get_i64_ne try_get_i64_ne i64,
      get_u128 try_get_u128 u128,
      get_u128_le try_get_u128_le u128,
      get_u128_ne try_get_u128_ne u128,
      get_i128 try_get_i128 i128,
      get_i128_le try_get_i128_le i128,
      get_i128_ne try_get_i128_ne i128,
      get_f32 try_get_f32 f32,
      get_f32_le try_get_f32_le f32,
      get_f32_ne try_get_f32_ne f32,
      get_f64 try_get_f64 f64,
      get_f64_le try_get_f64_le f64,
      get_f64_ne try_get_f64_ne f64
    );

    forward_buf_core!(
      @var_panic
      get_uint u64,
      get_uint_le u64,
      get_uint_ne u64,
      get_int i64,
      get_int_le i64,
      get_int_ne i64
    );
  };
  (@fixed $get_err:ty, $($get:ident $try_get:ident $typ:ty),* $(,)?) => {
    $(
      #[inline]
      fn $get(&mut self) -> $typ {
        self.0.$get()
      }

      #[inline]
      fn $try_get(&mut self) -> Result<$typ, $get_err> {
        self.0.$try_get().map_err(Into::into)
      }
    )*
  };
  (@var_panic $($get:ident $typ:ty),* $(,)?) => {
    $(
      #[inline]
      fn $get(&mut self, nbytes: usize) -> $typ {
        self.0.$get(nbytes)
      }
    )*
  };
}

macro_rules! forward_bufmut_puts {
  () => {
    #[inline]
    fn remaining_mut(&self) -> usize {
      self.0.remaining_mut()
    }

    #[inline]
    fn has_remaining_mut(&self) -> bool {
      self.0.has_remaining_mut()
    }

    #[inline]
    fn put_slice(&mut self, src: &[u8]) {
      self.0.put_slice(src)
    }

    #[inline]
    fn put_bytes(&mut self, val: u8, cnt: usize) {
      self.0.put_bytes(val, cnt)
    }

    forward_bufmut_puts!(
      @put
      put_u8 u8,
      put_i8 i8,
      put_u16 u16,
      put_u16_le u16,
      put_u16_ne u16,
      put_i16 i16,
      put_i16_le i16,
      put_i16_ne i16,
      put_u32 u32,
      put_u32_le u32,
      put_u32_ne u32,
      put_i32 i32,
      put_i32_le i32,
      put_i32_ne i32,
      put_u64 u64,
      put_u64_le u64,
      put_u64_ne u64,
      put_i64 i64,
      put_i64_le i64,
      put_i64_ne i64,
      put_u128 u128,
      put_u128_le u128,
      put_u128_ne u128,
      put_i128 i128,
      put_i128_le i128,
      put_i128_ne i128,
      put_f32 f32,
      put_f32_le f32,
      put_f32_ne f32,
      put_f64 f64,
      put_f64_le f64,
      put_f64_ne f64
    );

    forward_bufmut_puts!(
      @put_n
      put_uint u64,
      put_uint_le u64,
      put_uint_ne u64,
      put_int i64,
      put_int_le i64,
      put_int_ne i64
    );
  };
  (@put $($put:ident $typ:ty),* $(,)?) => {
    $(
      #[inline]
      fn $put(&mut self, n: $typ) {
        self.0.$put(n)
      }
    )*
  };
  (@put_n $($put:ident $typ:ty),* $(,)?) => {
    $(
      #[inline]
      fn $put(&mut self, n: $typ, nbytes: usize) {
        self.0.$put(n, nbytes)
      }
    )*
  };
}

macro_rules! forward_from_bytes_try_var {
  ($($method:ident $typ:ty),* $(,)?) => {
    $(
      #[inline]
      fn $method(&mut self, nbytes: usize) -> Result<$typ, TryGetIntegerError> {
        if nbytes > 8 {
          return Err(InvalidIntegerLength::new(nbytes).into());
        }
        self.0.$method(nbytes).map_err(|err| TryGetError::from(err).into())
      }
    )*
  };
}

macro_rules! forward_to_bytes_try_var {
  ($($method:ident $typ:ty),* $(,)?) => {
    $(
      #[inline]
      fn $method(&mut self, nbytes: usize) -> Result<$typ, bytes::TryGetError> {
        match self.0.$method(nbytes) {
          Ok(value) => Ok(value),
          Err(TryGetIntegerError::NotEnoughBytes(error)) => Err(error.into()),
          Err(TryGetIntegerError::InvalidLength(error)) => panic_does_not_fit(8, error.nbytes()),
        }
      }
    )*
  };
}

impl<B: bytes::Buf> Buf for BytesBuf<B> {
  forward_buf_core!(TryGetError);

  forward_from_bytes_try_var!(
    try_get_uint u64,
    try_get_uint_le u64,
    try_get_uint_ne u64,
    try_get_int i64,
    try_get_int_le i64,
    try_get_int_ne i64,
  );

  #[inline]
  fn copy_to_bytes(&mut self, len: usize) -> Bytes {
    match self.try_copy_to_bytes(len) {
      Ok(bytes) => bytes,
      Err(error) => panic_copy_to_bytes(error),
    }
  }

  fn try_copy_to_bytes(&mut self, len: usize) -> Result<Bytes, TryCopyToBytesError> {
    copy_to_bytes_check(self.0.remaining(), len)?;
    #[cfg(packvec_atomic)]
    {
      Ok(Bytes::from(self.0.copy_to_bytes(len)))
    }
    #[cfg(not(packvec_atomic))]
    {
      let bytes = self.0.copy_to_bytes(len);
      Bytes::try_copy_from_slice(&bytes).map_err(Into::into)
    }
  }
}

/// Forwards to the wrapped `bytes::BufMut`. `try_advance_mut` keeps the trait's default check of
/// `remaining_mut()`, so on a buffer that grows a `cnt` past the current chunk reaches
/// `B::advance_mut`, which panics: the [module documentation](crate::compat) says when.
// SAFETY: `bytes::BufMut` and `packvec::BufMut` state the exact same safety contract:
// - `remaining_mut` forwards to `B::remaining_mut`.
// - `chunk_mut` converts `&mut bytes::buf::UninitSlice` to `&mut crate::buf::UninitSlice` via
//   `UninitSlice::uninit(chunk.as_uninit_slice_mut())`; both types enforce identical invariants
//   (no reads of uninitialized bytes and no writes of uninitialized values) over the same
//   exclusively borrowed slice, empty iff `remaining_mut() == 0`.
// - `advance_mut(cnt)` forwards to `B::advance_mut(cnt)`, exposing the first `cnt`
//   caller-initialized bytes of `chunk_mut()`.
unsafe impl<B: bytes::BufMut> BufMut for BytesBuf<B> {
  forward_bufmut_puts!();

  #[inline]
  unsafe fn advance_mut(&mut self, cnt: usize) {
    // SAFETY: The caller initialized the next `cnt` bytes of `chunk_mut()`, and both traits share
    // the exact same contract.
    unsafe { self.0.advance_mut(cnt) }
  }

  #[inline]
  fn chunk_mut(&mut self) -> &mut UninitSlice {
    let chunk = self.0.chunk_mut();
    // SAFETY: `bytes::buf::UninitSlice` and `crate::buf::UninitSlice` share identical invariants
    // and representation, and `uninit` preserves the exclusive borrow lifetime of `chunk`.
    UninitSlice::uninit(unsafe { chunk.as_uninit_slice_mut() })
  }

  #[inline]
  fn try_put<T: Buf>(&mut self, src: T) -> Result<(), TryPutError>
  where
    Self: Sized,
  {
    copy_buf_checked(self, src)
  }
}

impl<B: Buf> bytes::Buf for PackvecBuf<B> {
  forward_buf_core!(bytes::TryGetError);

  forward_to_bytes_try_var!(
    try_get_uint u64,
    try_get_uint_le u64,
    try_get_uint_ne u64,
    try_get_int i64,
    try_get_int_le i64,
    try_get_int_ne i64,
  );

  fn copy_to_bytes(&mut self, len: usize) -> bytes::Bytes {
    #[cfg(packvec_atomic)]
    {
      bytes::Bytes::from(self.0.copy_to_bytes(len))
    }
    #[cfg(not(packvec_atomic))]
    match self.0.try_copy_to_bytes(len) {
      Ok(bytes) => bytes::Bytes::from(bytes),
      Err(TryCopyToBytesError::NotEnoughBytes(error)) => crate::buf::panic_advance(&error),
      Err(TryCopyToBytesError::Capacity(_)) => {
        // Without shared ownership in `packvec`, `try_copy_to_bytes` cannot allocate a
        // heap `Bytes` past `INLINE_CAPACITY`, whereas `bytes` always has heap allocation.
        if len != 0 && self.0.chunk().is_empty() {
          panic_copy_to_bytes(crate::buf::stalled_copy(len, self.0.remaining()));
        }
        let mut dst = bytes::BytesMut::with_capacity(len);
        if let Err(err) = crate::buf::pull(&mut self.0, len, |b| dst.extend_from_slice(b)) {
          panic_copy_to_bytes(err);
        }
        dst.freeze()
      }
    }
  }
}

// SAFETY: `packvec::BufMut` and `bytes::BufMut` state the exact same safety contract:
// - `remaining_mut` forwards to `B::remaining_mut`.
// - `chunk_mut` converts `&mut crate::buf::UninitSlice` to `&mut bytes::buf::UninitSlice` via
//   `bytes::buf::UninitSlice::uninit(chunk.as_uninit_slice_mut())`; both types enforce identical
//   invariants over the same exclusively borrowed slice, empty iff `remaining_mut() == 0`.
// - `advance_mut(cnt)` forwards to `B::advance_mut(cnt)`, exposing the first `cnt`
//   caller-initialized bytes of `chunk_mut()`.
unsafe impl<B: BufMut> bytes::BufMut for PackvecBuf<B> {
  forward_bufmut_puts!();

  #[inline]
  unsafe fn advance_mut(&mut self, cnt: usize) {
    // SAFETY: The caller initialized the next `cnt` bytes of `chunk_mut()`, and both traits share
    // the exact same contract.
    unsafe { self.0.advance_mut(cnt) }
  }

  #[inline]
  fn chunk_mut(&mut self) -> &mut bytes::buf::UninitSlice {
    let chunk = self.0.chunk_mut();
    // SAFETY: `crate::buf::UninitSlice` and `bytes::buf::UninitSlice` share identical invariants
    // and representation, and `uninit` preserves the exclusive borrow lifetime of `chunk`.
    bytes::buf::UninitSlice::uninit(unsafe { chunk.as_uninit_slice_mut() })
  }

  #[inline]
  fn put<T: bytes::Buf>(&mut self, src: T)
  where
    Self: Sized,
  {
    self.0.put(BytesBuf::new(src))
  }
}
