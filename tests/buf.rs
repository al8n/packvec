//! `Buf`: the tests of `bytes` 1.12.2 (`tests/test_buf.rs`) with the imports changed and the
//! inputs extended to the handles, then the `try_*` twins against the panicking forms.

use core::{cmp, mem};
#[cfg(any(feature = "std", feature = "alloc"))]
use packvec::BytesMut;
use packvec::{
  Buf, Bytes, BytesMutN, BytesN, InvalidIntegerLength, OutOfBounds, TryCopyToBytesError,
  TryGetError, TryGetIntegerError, TryPutError,
};
#[cfg(feature = "std")]
use std::io::IoSlice;
use std::panic::{AssertUnwindSafe, catch_unwind};

// A random 64-byte ascii string, with the first 8 bytes altered to
// give valid representations of f32 and f64 (making them easier to compare)
// and negative signed numbers when interpreting as big endian
// (testing Sign Extension for `Buf::get_int' and `Buf::get_int_ne`).
static INPUT: &[u8] = b"\xffFqrjrDqPhvTc45vvq33f6bJrUtyHESuTeklWKgYd64xgzxJwvAkpYYnpNJyZSRn";

// Whether a `Bytes` has shared storage, and so holds a copy past its inline capacity.
const SHARED: bool = cfg!(packvec_atomic);

// A machine word: the budgets whose class depends on the target's width are written in words.
const WORD: usize = size_of::<usize>();

// The message of the panic that `operation` raises.
fn panic_message(operation: impl FnOnce()) -> String {
  let payload = catch_unwind(AssertUnwindSafe(operation)).expect_err("the operation panics");
  match payload.downcast::<&str>() {
    Ok(message) => (*message).to_owned(),
    Err(payload) => *payload.downcast::<String>().expect("a text panic payload"),
  }
}

macro_rules! e {
  ($big_endian_val:expr, $little_endian_val:expr) => {
    if cfg!(target_endian = "big") {
      $big_endian_val
    } else {
      $little_endian_val
    }
  };
}

// `$copies` is false for a buffer whose `copy_to_bytes` splits its own storage without copying,
// which needs no room in a new `Bytes`.
macro_rules! buf_tests {
  ($make_input:ident) => {
    buf_tests!($make_input, true, true);
  };
  ($make_input:ident, $checks_vectored_is_complete:expr) => {
    buf_tests!($make_input, $checks_vectored_is_complete, true);
  };
  ($make_input:ident, $checks_vectored_is_complete:expr, $copies:expr) => {
    use super::*;

    #[test]
    fn empty_state() {
      let buf = $make_input(&[]);
      assert_eq!(buf.remaining(), 0);
      assert!(!buf.has_remaining());
      assert!(buf.chunk().is_empty());
    }

    #[test]
    fn fresh_state() {
      let buf = $make_input(INPUT);
      assert_eq!(buf.remaining(), 64);
      assert!(buf.has_remaining());

      let chunk = buf.chunk();
      assert!(chunk.len() <= 64);
      assert!(INPUT.starts_with(chunk));
    }

    #[test]
    fn advance() {
      let mut buf = $make_input(INPUT);
      buf.advance(8);
      assert_eq!(buf.remaining(), 64 - 8);
      assert!(buf.has_remaining());

      let chunk = buf.chunk();
      assert!(chunk.len() <= 64 - 8);
      assert!(INPUT[8..].starts_with(chunk));
    }

    #[test]
    fn advance_to_end() {
      let mut buf = $make_input(INPUT);
      buf.advance(64);
      assert_eq!(buf.remaining(), 0);
      assert!(!buf.has_remaining());

      let chunk = buf.chunk();
      assert!(chunk.is_empty());
    }

    #[test]
    #[should_panic]
    fn advance_past_end() {
      let mut buf = $make_input(INPUT);
      buf.advance(65);
    }

    #[test]
    #[cfg(feature = "std")]
    fn chunks_vectored_empty() {
      let buf = $make_input(&[]);
      let mut bufs = [IoSlice::new(&[]); 16];

      let n = buf.chunks_vectored(&mut bufs);
      assert_eq!(n, 0);
      assert!(bufs.iter().all(|buf| buf.is_empty()));
    }

    #[test]
    #[cfg(feature = "std")]
    fn chunks_vectored_is_complete() {
      let buf = $make_input(INPUT);
      let mut bufs = [IoSlice::new(&[]); 16];

      let n = buf.chunks_vectored(&mut bufs);
      assert!(n > 0);
      assert!(n <= 16);

      let bufs_concat = bufs[..n]
        .iter()
        .flat_map(|b| b.iter().copied())
        .collect::<Vec<u8>>();
      let complete: bool = $checks_vectored_is_complete;
      if complete {
        assert_eq!(bufs_concat, INPUT);
      } else {
        // If this panics then `buf` implements `chunks_vectored`.
        // Remove the `false` argument from `buf_tests!` for that type.
        assert!(bufs_concat.len() < INPUT.len());
        assert!(INPUT.starts_with(&bufs_concat));
      }

      assert!(bufs[n..].iter().all(|buf| buf.is_empty()));
    }

    #[test]
    fn copy_to_slice() {
      let mut buf = $make_input(INPUT);

      let mut chunk = [0u8; 8];
      buf.copy_to_slice(&mut chunk);
      assert_eq!(buf.remaining(), 64 - 8);
      assert!(buf.has_remaining());
      assert_eq!(chunk, INPUT[..8]);

      let chunk = buf.chunk();
      assert!(chunk.len() <= 64 - 8);
      assert!(INPUT[8..].starts_with(chunk));
    }

    #[test]
    fn copy_to_slice_big() {
      let mut buf = $make_input(INPUT);

      let mut chunk = [0u8; 56];
      buf.copy_to_slice(&mut chunk);
      assert_eq!(buf.remaining(), 64 - 56);
      assert!(buf.has_remaining());
      assert_eq!(chunk, INPUT[..56]);

      let chunk = buf.chunk();
      assert!(chunk.len() <= 64 - 56);
      assert!(INPUT[56..].starts_with(chunk));
    }

    #[test]
    fn copy_to_slice_to_end() {
      let mut buf = $make_input(INPUT);

      let mut chunk = [0u8; 64];
      buf.copy_to_slice(&mut chunk);
      assert_eq!(buf.remaining(), 0);
      assert!(!buf.has_remaining());
      assert_eq!(chunk, INPUT);

      assert!(buf.chunk().is_empty());
    }

    #[test]
    #[should_panic]
    fn copy_to_slice_overflow() {
      let mut buf = $make_input(INPUT);

      let mut chunk = [0u8; 65];
      buf.copy_to_slice(&mut chunk);
    }

    #[test]
    fn copy_to_bytes() {
      let mut buf = $make_input(INPUT);

      let chunk = buf.copy_to_bytes(8);
      assert_eq!(buf.remaining(), 64 - 8);
      assert!(buf.has_remaining());
      assert_eq!(chunk, INPUT[..8]);

      let chunk = buf.chunk();
      assert!(chunk.len() <= 64 - 8);
      assert!(INPUT[8..].starts_with(chunk));
    }

    // A copy into a `Bytes` holds more than its inline capacity only in shared storage.
    #[test]
    fn copy_to_bytes_big() {
      let copies: bool = $copies;
      if copies && !SHARED {
        return;
      }
      let mut buf = $make_input(INPUT);

      let chunk = buf.copy_to_bytes(56);
      assert_eq!(buf.remaining(), 64 - 56);
      assert!(buf.has_remaining());
      assert_eq!(chunk, INPUT[..56]);

      let chunk = buf.chunk();
      assert!(chunk.len() <= 64 - 56);
      assert!(INPUT[56..].starts_with(chunk));
    }

    #[test]
    fn copy_to_bytes_to_end() {
      let copies: bool = $copies;
      if copies && !SHARED {
        return;
      }
      let mut buf = $make_input(INPUT);

      let chunk = buf.copy_to_bytes(64);
      assert_eq!(buf.remaining(), 0);
      assert!(!buf.has_remaining());
      assert_eq!(chunk, INPUT);

      assert!(buf.chunk().is_empty());
    }

    // Without shared storage a copy past the inline capacity of `Bytes` panics, and its twin
    // returns the error without consuming a byte.
    #[test]
    fn copy_to_bytes_past_the_inline_capacity() {
      let copies: bool = $copies;
      if !copies || SHARED {
        return;
      }
      let mut buf = $make_input(INPUT);
      let len = Bytes::INLINE_CAPACITY + 1;

      assert_eq!(
        buf.try_copy_to_bytes(len).unwrap_err(),
        TryCopyToBytesError::Capacity(TryPutError::new(len, Bytes::INLINE_CAPACITY))
      );
      assert_eq!(buf.remaining(), 64);
      let message = panic_message(|| {
        let _ = buf.copy_to_bytes(len);
      });
      assert_eq!(
        message,
        format!(
          "copy out of bounds: Bytes can hold {} bytes but copying {len}",
          Bytes::INLINE_CAPACITY
        )
      );
    }

    #[test]
    #[should_panic]
    fn copy_to_bytes_overflow() {
      let mut buf = $make_input(INPUT);

      let _ = buf.copy_to_bytes(65);
    }

    #[test]
    fn try_copy_to_bytes_overflow() {
      let mut buf = $make_input(INPUT);

      assert_eq!(
        buf.try_copy_to_bytes(65).unwrap_err(),
        TryCopyToBytesError::NotEnoughBytes(TryGetError {
          requested: 65,
          available: 64,
        })
      );
      assert_eq!(buf.remaining(), 64);
      let chunk = buf.try_copy_to_bytes(8).unwrap();
      assert_eq!(chunk, INPUT[..8]);
      assert_eq!(buf.remaining(), 64 - 8);
    }

    buf_tests!(number $make_input, get_u8, get_u8_overflow, u8, get_u8, 0xff);
    buf_tests!(number $make_input, get_i8, get_i8_overflow, i8, get_i8, 0xffu8 as i8);
    buf_tests!(number $make_input, get_u16_be, get_u16_be_overflow, u16, get_u16, 0xff46);
    buf_tests!(number $make_input, get_u16_le, get_u16_le_overflow, u16, get_u16_le, 0x46ff);
    buf_tests!(number $make_input, get_u16_ne, get_u16_ne_overflow, u16, get_u16_ne, e!(0xff46, 0x46ff));
    buf_tests!(number $make_input, get_i16_be, get_i16_be_overflow, i16, get_i16, 0xff46u16 as i16);
    buf_tests!(number $make_input, get_i16_le, get_i16_le_overflow, i16, get_i16_le, 0x46ff);
    buf_tests!(number $make_input, get_i16_ne, get_i16_ne_overflow, i16, get_i16_ne, e!(0xff46u16 as i16, 0x46ff));
    buf_tests!(number $make_input, get_u32_be, get_u32_be_overflow, u32, get_u32, 0xff467172);
    buf_tests!(number $make_input, get_u32_le, get_u32_le_overflow, u32, get_u32_le, 0x727146ff);
    buf_tests!(number $make_input, get_u32_ne, get_u32_ne_overflow, u32, get_u32_ne, e!(0xff467172, 0x727146ff));
    buf_tests!(number $make_input, get_i32_be, get_i32_be_overflow, i32, get_i32, 0xff467172u32 as i32);
    buf_tests!(number $make_input, get_i32_le, get_i32_le_overflow, i32, get_i32_le, 0x727146ff);
    buf_tests!(number $make_input, get_i32_ne, get_i32_ne_overflow, i32, get_i32_ne, e!(0xff467172u32 as i32, 0x727146ff));
    buf_tests!(number $make_input, get_u64_be, get_u64_be_overflow, u64, get_u64, 0xff4671726a724471);
    buf_tests!(number $make_input, get_u64_le, get_u64_le_overflow, u64, get_u64_le, 0x7144726a727146ff);
    buf_tests!(number $make_input, get_u64_ne, get_u64_ne_overflow, u64, get_u64_ne, e!(0xff4671726a724471, 0x7144726a727146ff));
    buf_tests!(number $make_input, get_i64_be, get_i64_be_overflow, i64, get_i64, 0xff4671726a724471u64 as i64);
    buf_tests!(number $make_input, get_i64_le, get_i64_le_overflow, i64, get_i64_le, 0x7144726a727146ff);
    buf_tests!(number $make_input, get_i64_ne, get_i64_ne_overflow, i64, get_i64_ne, e!(0xff4671726a724471u64 as i64, 0x7144726a727146ff));
    buf_tests!(number $make_input, get_u128_be, get_u128_be_overflow, u128, get_u128, 0xff4671726a7244715068765463343576);
    buf_tests!(number $make_input, get_u128_le, get_u128_le_overflow, u128, get_u128_le, 0x76353463547668507144726a727146ff);
    buf_tests!(number $make_input, get_u128_ne, get_u128_ne_overflow, u128, get_u128_ne, e!(0xff4671726a7244715068765463343576, 0x76353463547668507144726a727146ff));
    buf_tests!(number $make_input, get_i128_be, get_i128_be_overflow, i128, get_i128, 0xff4671726a7244715068765463343576u128 as i128);
    buf_tests!(number $make_input, get_i128_le, get_i128_le_overflow, i128, get_i128_le, 0x76353463547668507144726a727146ff);
    buf_tests!(number $make_input, get_i128_ne, get_i128_ne_overflow, i128, get_i128_ne, e!(0xff4671726a7244715068765463343576u128 as i128, 0x76353463547668507144726a727146ff));
    buf_tests!(number $make_input, get_f32_be, get_f32_be_overflow, f32, get_f32, f32::from_bits(0xff467172));
    buf_tests!(number $make_input, get_f32_le, get_f32_le_overflow, f32, get_f32_le, f32::from_bits(0x727146ff));
    buf_tests!(number $make_input, get_f32_ne, get_f32_ne_overflow, f32, get_f32_ne, f32::from_bits(e!(0xff467172, 0x727146ff)));
    buf_tests!(number $make_input, get_f64_be, get_f64_be_overflow, f64, get_f64, f64::from_bits(0xff4671726a724471));
    buf_tests!(number $make_input, get_f64_le, get_f64_le_overflow, f64, get_f64_le, f64::from_bits(0x7144726a727146ff));
    buf_tests!(number $make_input, get_f64_ne, get_f64_ne_overflow, f64, get_f64_ne, f64::from_bits(e!(0xff4671726a724471, 0x7144726a727146ff)));

    buf_tests!(var_number $make_input, get_uint_be, get_uint_be_zero, get_uint_be_overflow, u64, get_uint, 3, 0xff4671);
    buf_tests!(var_number $make_input, get_uint_le, get_uint_le_zero, get_uint_le_overflow, u64, get_uint_le, 3, 0x7146ff);
    buf_tests!(var_number $make_input, get_uint_ne, get_uint_ne_zero, get_uint_ne_overflow, u64, get_uint_ne, 3, e!(0xff4671, 0x7146ff));
    buf_tests!(var_number $make_input, get_int_be, get_int_be_zero, get_int_be_overflow, i64, get_int, 3, 0xffffffffffff4671u64 as i64);
    buf_tests!(var_number $make_input, get_int_le, get_int_le_zero, get_int_le_overflow, i64, get_int_le, 3, 0x7146ff);
    buf_tests!(var_number $make_input, get_int_ne, get_int_ne_zero, get_int_ne_overflow, i64, get_int_ne, 3, e!(0xffffffffffff4671u64 as i64, 0x7146ff));
  };
  (number $make_input:ident, $ok_name:ident, $panic_name:ident, $number:ty, $method:ident, $value:expr) => {
    #[test]
    fn $ok_name() {
      let mut buf = $make_input(INPUT);

      let value = buf.$method();
      assert_eq!(buf.remaining(), 64 - mem::size_of::<$number>());
      assert!(buf.has_remaining());
      assert_eq!(value, $value);
    }

    #[test]
    #[should_panic]
    fn $panic_name() {
      let mut buf = $make_input(&[]);

      let _ = buf.$method();
    }
  };
  (var_number $make_input:ident, $ok_name:ident, $ok_zero_name:ident, $panic_name:ident, $number:ty, $method:ident, $len:expr, $value:expr) => {
    #[test]
    fn $ok_name() {
      let mut buf = $make_input(INPUT);

      let value = buf.$method($len);
      assert_eq!(buf.remaining(), 64 - $len);
      assert!(buf.has_remaining());
      assert_eq!(value, $value);
    }

    // Regression test for https://github.com/tokio-rs/bytes/issues/798
    #[test]
    fn $ok_zero_name() {
      let mut buf = $make_input(INPUT);

      let value = buf.$method(0);
      assert_eq!(buf.remaining(), 64);
      assert!(buf.has_remaining());
      assert_eq!(value, 0);
    }

    #[test]
    #[should_panic]
    fn $panic_name() {
      let mut buf = $make_input(&[]);

      let _ = buf.$method($len);
    }
  };
}

mod u8_slice {
  fn make_input(buf: &'static [u8]) -> &'static [u8] {
    buf
  }

  buf_tests!(make_input);
}

mod bytes {
  fn make_input(buf: &'static [u8]) -> impl Buf {
    Bytes::from_static(buf)
  }

  buf_tests!(make_input, true, false);
}

// A shared heap window, which `copy_to_bytes` splits without copying.
#[cfg(packvec_atomic)]
mod bytes_shared {
  fn make_input(buf: &'static [u8]) -> impl Buf {
    Bytes::from(buf.to_vec())
  }

  buf_tests!(make_input, true, false);
}

// A heap window at a sparse budget, which `copy_to_bytes` splits without copying.
#[cfg(packvec_atomic)]
mod bytes_n_shared {
  fn make_input(buf: &'static [u8]) -> impl Buf {
    BytesN::<40>::try_from_vec(buf.to_vec()).unwrap()
  }

  buf_tests!(make_input, true, false);
}

// A heap window at the two-word budget, which `copy_to_bytes` splits without copying.
#[cfg(packvec_atomic)]
mod bytes_two_word {
  fn make_input(buf: &'static [u8]) -> impl Buf {
    BytesN::<{ 2 * WORD }>::try_from_vec(buf.to_vec()).unwrap()
  }

  buf_tests!(make_input, true, false);
}

// A heap window at the zero budget, which `copy_to_bytes` splits without copying.
#[cfg(packvec_atomic)]
mod bytes_zero_budget {
  fn make_input(buf: &'static [u8]) -> impl Buf {
    BytesN::<0>::try_from_vec(buf.to_vec()).unwrap()
  }

  buf_tests!(make_input, true, false);
}

// A static window at the three-word budget, which `copy_to_bytes` splits without copying, also
// without shared ownership.
mod bytes_n_static {
  fn make_input(buf: &'static [u8]) -> impl Buf {
    BytesN::<{ 3 * WORD }>::try_from_static(buf).unwrap()
  }

  buf_tests!(make_input, true, false);
}

// An inline window at a budget other than the default, which `copy_to_bytes` copies.
mod bytes_inline {
  fn make_input(buf: &'static [u8]) -> impl Buf {
    BytesN::<128>::try_inline_from_slice(buf).unwrap()
  }

  buf_tests!(make_input);
}

#[cfg(any(feature = "std", feature = "alloc"))]
mod bytes_mut {
  fn make_input(buf: &'static [u8]) -> impl Buf {
    BytesMut::from(buf)
  }

  buf_tests!(make_input);
}

mod bytes_mut_inline {
  fn make_input(buf: &'static [u8]) -> impl Buf {
    BytesMutN::<128>::try_inline_from_slice(buf).unwrap()
  }

  buf_tests!(make_input);
}

// A heap buffer at the three-word budget, which `copy_to_bytes` splits and freezes without
// copying, with shared ownership, where its frame is longer than a `Bytes` holds inline.
#[cfg(any(feature = "std", feature = "alloc"))]
mod bytes_mut_n_heap {
  fn make_input(buf: &'static [u8]) -> impl Buf {
    BytesMutN::<{ 3 * WORD }>::from(buf)
  }

  buf_tests!(make_input);
}

// A heap buffer at the two-word budget, which `copy_to_bytes` copies.
#[cfg(any(feature = "std", feature = "alloc"))]
mod bytes_mut_two_word {
  fn make_input(buf: &'static [u8]) -> impl Buf {
    BytesMutN::<{ 2 * WORD }>::from(buf)
  }

  buf_tests!(make_input);
}

// A window of an `Rc`, which `copy_to_bytes` copies: a `Bytes` can move to another thread, and
// an `Rc` cannot.
#[cfg(any(feature = "std", feature = "alloc"))]
mod local_vec {
  fn make_input(buf: &'static [u8]) -> impl Buf {
    packvec::LocalVec::<u8>::from_rc(std::rc::Rc::from(buf))
  }

  buf_tests!(make_input);
}

// A `LocalVec` frame is a copy, and the `Rc` it was read from keeps only its own references.
#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn local_vec_copies_its_frames() {
  let rc: std::rc::Rc<[u8]> = std::rc::Rc::from(INPUT);
  let mut source = packvec::LocalVec::<u8>::from_rc(std::rc::Rc::clone(&rc));
  let head = source.copy_to_bytes(4);
  assert_eq!(head, INPUT[..4]);
  assert_ne!(head.as_ptr(), rc.as_ptr());
  assert_eq!(source.as_slice().as_ptr(), rc.as_ptr().wrapping_add(4));
  assert_eq!(std::rc::Rc::strong_count(&rc), 2);
  drop(head);
  assert_eq!(std::rc::Rc::strong_count(&rc), 2);
  let rest = source.remaining();
  if SHARED || rest <= Bytes::INLINE_CAPACITY {
    let tail = source.try_copy_to_bytes(rest).unwrap();
    assert_eq!(tail, INPUT[4..]);
    assert_ne!(tail.as_ptr(), rc.as_ptr().wrapping_add(4));
  } else {
    assert!(source.try_copy_to_bytes(rest).is_err());
    assert_eq!(source.remaining(), rest);
  }
  drop(source);
  assert_eq!(std::rc::Rc::strong_count(&rc), 1);
}

#[cfg(any(feature = "std", feature = "alloc"))]
mod vec_deque {
  use std::collections::VecDeque;

  fn make_input(buf: &'static [u8]) -> impl Buf {
    let mut deque = VecDeque::new();

    if !buf.is_empty() {
      // Construct |b|some bytes|a| `VecDeque`
      let mid = buf.len() / 2;
      let (a, b) = buf.split_at(mid);

      deque.reserve_exact(buf.len() + 1);

      let extra_space = deque.capacity() - b.len() - 1;
      deque.resize(extra_space, 0);

      deque.extend(a);
      deque.drain(..extra_space);
      deque.extend(b);

      let (a, b) = deque.as_slices();
      assert!(
        !a.is_empty(),
        "could not setup test - attempt to create discontiguous VecDeque failed"
      );
      assert!(
        !b.is_empty(),
        "could not setup test - attempt to create discontiguous VecDeque failed"
      );
    }

    deque
  }

  buf_tests!(make_input, true);
}

#[cfg(feature = "std")]
mod cursor {
  use std::io::Cursor;

  fn make_input(buf: &'static [u8]) -> impl Buf {
    Cursor::new(buf)
  }

  buf_tests!(make_input);
}

#[cfg(any(feature = "std", feature = "alloc"))]
mod box_bytes {
  fn make_input(buf: &'static [u8]) -> impl Buf {
    Box::new(Bytes::from_static(buf))
  }

  buf_tests!(make_input, true, false);
}

mod chain_u8_slice {
  fn make_input(buf: &'static [u8]) -> impl Buf {
    let (a, b) = buf.split_at(buf.len() / 2);
    Buf::chain(a, b)
  }

  buf_tests!(make_input);
}

mod chain_small_big_u8_slice {
  fn make_input(buf: &'static [u8]) -> impl Buf {
    let mid = cmp::min(1, buf.len());
    let (a, b) = buf.split_at(mid);
    Buf::chain(a, b)
  }

  buf_tests!(make_input);
}

mod chain_limited_slices {
  fn make_input(buf: &'static [u8]) -> impl Buf {
    let buf3 = &buf[cmp::min(buf.len(), 3)..];
    let a = Buf::take(buf3, 0);
    let b = Buf::take(buf, 3);
    let c = Buf::take(buf3, usize::MAX);
    let d = buf;
    Buf::take(Buf::chain(Buf::chain(a, b), Buf::chain(c, d)), buf.len())
  }

  buf_tests!(make_input, true);
}

#[allow(unused_allocation)] // This is intentional.
#[test]
fn test_deref_buf_forwards() {
  struct Special;

  impl Buf for Special {
    fn remaining(&self) -> usize {
      unreachable!("remaining");
    }

    fn chunk(&self) -> &[u8] {
      unreachable!("chunk");
    }

    fn advance(&mut self, _: usize) {
      unreachable!("advance");
    }

    fn get_u8(&mut self) -> u8 {
      // specialized!
      b'x'
    }

    fn try_get_u8(&mut self) -> Result<u8, TryGetError> {
      // specialized!
      Ok(b'y')
    }
  }

  // these should all use the specialized method
  assert_eq!(Special.get_u8(), b'x');
  assert_eq!((&mut Special as &mut dyn Buf).get_u8(), b'x');
  assert_eq!((&mut Special as &mut dyn Buf).try_get_u8(), Ok(b'y'));
  #[cfg(any(feature = "std", feature = "alloc"))]
  {
    assert_eq!((Box::new(Special) as Box<dyn Buf>).get_u8(), b'x');
    assert_eq!(Box::new(Special).get_u8(), b'x');
    assert_eq!(Box::new(Special).try_get_u8(), Ok(b'y'));
  }
}

// `bytes`' `copy_to_bytes_mut`: a buffer's whole contents become a `Bytes` without a copy, on a
// heap buffer longer than the inline capacity of `Bytes`.
#[cfg(packvec_atomic)]
#[test]
fn copy_to_bytes_mut() {
  let mut bytes_mut = BytesMut::from(INPUT);
  let ptr = bytes_mut.as_ptr();
  let ret = bytes_mut.copy_to_bytes(bytes_mut.len());
  assert_eq!(ret.as_ptr(), ptr);
  assert_eq!(ret, INPUT);
  assert!(bytes_mut.is_empty());
}

#[test]
fn try_get_int_sign_extends() {
  // 3-byte big-endian 0xffffff == -1; must match get_int
  let mut a = &[0xff, 0xff, 0xff][..];
  assert_eq!(a.try_get_int(3), Ok(-1));
  assert_eq!(a.remaining(), 0);
  let mut ctrl = &[0xff, 0xff, 0xff][..];
  assert_eq!(ctrl.get_int(3), -1);
  // little-endian variant
  let mut le = &[0xff, 0xff, 0xff][..];
  assert_eq!(le.try_get_int_le(3), Ok(-1));
  // native-endian delegates
  let mut ne = &[0xff, 0xff, 0xff][..];
  assert_eq!(ne.try_get_int_ne(3), Ok(-1));
  // positive value unchanged
  let mut pos = &[0x01, 0x02, 0x03][..];
  assert_eq!(pos.try_get_int(3), Ok(0x010203));
  // full width
  let mut full = &[0xff; 8][..];
  assert_eq!(full.try_get_int(8), Ok(-1));
  // insufficient data still errors with the documented shape
  let mut short = &[0x01, 0x02, 0x03][..];
  assert_eq!(
    short.try_get_int(4),
    Err(TryGetIntegerError::NotEnoughBytes(TryGetError {
      requested: 4,
      available: 3
    }))
  );
}

macro_rules! fixed_twin_pair {
  ($make:expr, $input:expr, $len:expr, $get:ident, $try_get:ident, $size:expr) => {{
    let size: usize = $size;
    let mut panicking = ($make)($input);
    let mut fallible = ($make)($input);
    if $len >= size {
      let expected = panicking.$get();
      assert_eq!(fallible.$try_get(), Ok(expected));
      assert_eq!(fallible.remaining(), $len - size);
      assert_eq!(panicking.remaining(), $len - size);
    } else {
      assert_eq!(
        fallible.$try_get(),
        Err(TryGetError {
          requested: size,
          available: $len,
        })
      );
      assert_eq!(fallible.remaining(), $len);
      let message = panic_message(|| {
        let _ = panicking.$get();
      });
      assert_eq!(
        message,
        format!(
          "advance out of bounds: the len is {} but advancing by {size}",
          $len
        )
      );
    }
  }};
}

fn fixed_twin_lengths() -> &'static [usize] {
  if cfg!(miri) {
    &[0, 3, 8, 17]
  } else {
    &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
  }
}

// The fixed-width getters and their twins, on every buffer length through 17: each twin returns
// the value where the getter returns it, and an error with the numbers of the getter's panic,
// leaving the buffer unchanged, where it panics. Split into three groups so parallel test runners
// can distribute the unwind-heavy cases across cores.
fn check_fixed_twins_small_ints<B: Buf>(make: impl Fn(&'static [u8]) -> B) {
  for &len in fixed_twin_lengths() {
    let input = &INPUT[..len];
    fixed_twin_pair!(make, input, len, get_u8, try_get_u8, 1);
    fixed_twin_pair!(make, input, len, get_i8, try_get_i8, 1);
    fixed_twin_pair!(make, input, len, get_u16, try_get_u16, 2);
    fixed_twin_pair!(make, input, len, get_u16_le, try_get_u16_le, 2);
    fixed_twin_pair!(make, input, len, get_u16_ne, try_get_u16_ne, 2);
    fixed_twin_pair!(make, input, len, get_i16, try_get_i16, 2);
    fixed_twin_pair!(make, input, len, get_i16_le, try_get_i16_le, 2);
    fixed_twin_pair!(make, input, len, get_i16_ne, try_get_i16_ne, 2);
  }
}

fn check_fixed_twins_wide_ints<B: Buf>(make: impl Fn(&'static [u8]) -> B) {
  for &len in fixed_twin_lengths() {
    let input = &INPUT[..len];
    fixed_twin_pair!(make, input, len, get_u32, try_get_u32, 4);
    fixed_twin_pair!(make, input, len, get_u32_le, try_get_u32_le, 4);
    fixed_twin_pair!(make, input, len, get_u32_ne, try_get_u32_ne, 4);
    fixed_twin_pair!(make, input, len, get_i32, try_get_i32, 4);
    fixed_twin_pair!(make, input, len, get_i32_le, try_get_i32_le, 4);
    fixed_twin_pair!(make, input, len, get_i32_ne, try_get_i32_ne, 4);
    fixed_twin_pair!(make, input, len, get_u64, try_get_u64, 8);
    fixed_twin_pair!(make, input, len, get_u64_le, try_get_u64_le, 8);
    fixed_twin_pair!(make, input, len, get_u64_ne, try_get_u64_ne, 8);
    fixed_twin_pair!(make, input, len, get_i64, try_get_i64, 8);
    fixed_twin_pair!(make, input, len, get_i64_le, try_get_i64_le, 8);
    fixed_twin_pair!(make, input, len, get_i64_ne, try_get_i64_ne, 8);
  }
}

fn check_fixed_twins_128_and_floats<B: Buf>(make: impl Fn(&'static [u8]) -> B) {
  for &len in fixed_twin_lengths() {
    let input = &INPUT[..len];
    // Every input starts with INPUT's first bytes, whose floats are not NaN, so the floats
    // compare by value.
    fixed_twin_pair!(make, input, len, get_u128, try_get_u128, 16);
    fixed_twin_pair!(make, input, len, get_u128_le, try_get_u128_le, 16);
    fixed_twin_pair!(make, input, len, get_u128_ne, try_get_u128_ne, 16);
    fixed_twin_pair!(make, input, len, get_i128, try_get_i128, 16);
    fixed_twin_pair!(make, input, len, get_i128_le, try_get_i128_le, 16);
    fixed_twin_pair!(make, input, len, get_i128_ne, try_get_i128_ne, 16);
    fixed_twin_pair!(make, input, len, get_f32, try_get_f32, 4);
    fixed_twin_pair!(make, input, len, get_f32_le, try_get_f32_le, 4);
    fixed_twin_pair!(make, input, len, get_f32_ne, try_get_f32_ne, 4);
    fixed_twin_pair!(make, input, len, get_f64, try_get_f64, 8);
    fixed_twin_pair!(make, input, len, get_f64_le, try_get_f64_le, 8);
    fixed_twin_pair!(make, input, len, get_f64_ne, try_get_f64_ne, 8);
  }
}

macro_rules! variable_twin_pair {
  ($make:expr, $input:expr, $len:expr, $nbytes:expr, $get:ident, $try_get:ident) => {{
    let mut panicking = ($make)($input);
    let mut fallible = ($make)($input);
    if $nbytes > 8 {
      assert_eq!(
        fallible.$try_get($nbytes),
        Err(TryGetIntegerError::InvalidLength(
          InvalidIntegerLength::new($nbytes)
        ))
      );
      assert_eq!(fallible.remaining(), $len);
      let message = panic_message(|| {
        let _ = panicking.$get($nbytes);
      });
      assert_eq!(
        message,
        format!(
          "size too large: the integer type can fit 8 bytes, but nbytes is {}",
          $nbytes
        )
      );
    } else if $len < $nbytes {
      assert_eq!(
        fallible.$try_get($nbytes),
        Err(TryGetIntegerError::NotEnoughBytes(TryGetError {
          requested: $nbytes,
          available: $len,
        }))
      );
      assert_eq!(fallible.remaining(), $len);
      let message = panic_message(|| {
        let _ = panicking.$get($nbytes);
      });
      assert_eq!(
        message,
        format!(
          "advance out of bounds: the len is {} but advancing by {}",
          $len, $nbytes
        )
      );
    } else {
      let expected = panicking.$get($nbytes);
      assert_eq!(fallible.$try_get($nbytes), Ok(expected));
      assert_eq!(fallible.remaining(), $len - $nbytes);
    }
  }};
}

fn variable_twin_counts() -> &'static [usize] {
  if cfg!(miri) {
    &[0, 3, 8, 9]
  } else {
    &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
  }
}

// The variable-width getters and their twins, on every buffer length and byte count through 9:
// a byte count past 8 is an `InvalidLength` error before the length is read, and too few bytes a
// `NotEnoughBytes` one, each where the getter panics with the same numbers.
fn check_variable_twins_uint<B: Buf>(make: impl Fn(&'static [u8]) -> B) {
  let counts = variable_twin_counts();
  for &len in counts {
    for &nbytes in counts {
      let input = &INPUT[..len];
      variable_twin_pair!(make, input, len, nbytes, get_uint, try_get_uint);
      variable_twin_pair!(make, input, len, nbytes, get_uint_le, try_get_uint_le);
      variable_twin_pair!(make, input, len, nbytes, get_uint_ne, try_get_uint_ne);
    }
  }
}

fn check_variable_twins_int<B: Buf>(make: impl Fn(&'static [u8]) -> B) {
  let counts = variable_twin_counts();
  for &len in counts {
    for &nbytes in counts {
      let input = &INPUT[..len];
      variable_twin_pair!(make, input, len, nbytes, get_int, try_get_int);
      variable_twin_pair!(make, input, len, nbytes, get_int_le, try_get_int_le);
      variable_twin_pair!(make, input, len, nbytes, get_int_ne, try_get_int_ne);
    }
  }
}

// A chain of one-byte pieces reads each value across chunks, through `copy_to_slice`.
fn split_across_chunks(input: &'static [u8]) -> impl Buf {
  let (head, tail) = input.split_at(input.len().min(1));
  let (middle, tail) = tail.split_at(tail.len().min(2));
  head.chain(middle).chain(tail)
}

fn make_bytes_mut_n(input: &'static [u8]) -> BytesMutN<64> {
  BytesMutN::<64>::try_inline_from_slice(input).unwrap()
}

#[test]
fn getter_twins_on_slices_small_ints() {
  check_fixed_twins_small_ints(|input| input);
}

#[test]
fn getter_twins_on_slices_wide_ints() {
  check_fixed_twins_wide_ints(|input| input);
}

#[test]
fn getter_twins_on_slices_128_and_floats() {
  check_fixed_twins_128_and_floats(|input| input);
}

#[test]
fn getter_twins_on_slices_variable_uint() {
  check_variable_twins_uint(|input| input);
}

#[test]
fn getter_twins_on_slices_variable_int() {
  check_variable_twins_int(|input| input);
}

#[test]
fn getter_twins_on_bytes_small_ints() {
  check_fixed_twins_small_ints(Bytes::from_static);
}

#[test]
fn getter_twins_on_bytes_wide_ints() {
  check_fixed_twins_wide_ints(Bytes::from_static);
}

#[test]
fn getter_twins_on_bytes_128_and_floats() {
  check_fixed_twins_128_and_floats(Bytes::from_static);
}

#[test]
fn getter_twins_on_bytes_variable_uint() {
  check_variable_twins_uint(Bytes::from_static);
}

#[test]
fn getter_twins_on_bytes_variable_int() {
  check_variable_twins_int(Bytes::from_static);
}

#[test]
fn getter_twins_on_bytes_mut_n_small_ints() {
  check_fixed_twins_small_ints(make_bytes_mut_n);
}

#[test]
fn getter_twins_on_bytes_mut_n_wide_ints() {
  check_fixed_twins_wide_ints(make_bytes_mut_n);
}

#[test]
fn getter_twins_on_bytes_mut_n_128_and_floats() {
  check_fixed_twins_128_and_floats(make_bytes_mut_n);
}

#[test]
fn getter_twins_on_bytes_mut_n_variable_uint() {
  check_variable_twins_uint(make_bytes_mut_n);
}

#[test]
fn getter_twins_on_bytes_mut_n_variable_int() {
  check_variable_twins_int(make_bytes_mut_n);
}

#[test]
fn getter_twins_across_chunks_small_ints() {
  check_fixed_twins_small_ints(split_across_chunks);
}

#[test]
fn getter_twins_across_chunks_wide_ints() {
  check_fixed_twins_wide_ints(split_across_chunks);
}

#[test]
fn getter_twins_across_chunks_128_and_floats() {
  check_fixed_twins_128_and_floats(split_across_chunks);
}

#[test]
fn getter_twins_across_chunks_variable_uint() {
  check_variable_twins_uint(split_across_chunks);
}

#[test]
fn getter_twins_across_chunks_variable_int() {
  check_variable_twins_int(split_across_chunks);
}

#[test]
fn copy_to_slice_twin_leaves_the_buffer_where_it_panics() {
  for len in 0..=4 {
    for want in 0..=5 {
      let mut panicking = Bytes::from_static(&INPUT[..len]);
      let mut fallible = panicking.clone();
      let mut expected = [0; 5];
      let mut got = [0; 5];
      if want <= len {
        panicking.copy_to_slice(&mut expected[..want]);
        assert_eq!(fallible.try_copy_to_slice(&mut got[..want]), Ok(()));
        assert_eq!(got, expected);
        assert_eq!(fallible, panicking);
      } else {
        assert_eq!(
          fallible.try_copy_to_slice(&mut got[..want]),
          Err(TryGetError {
            requested: want,
            available: len,
          })
        );
        assert_eq!(fallible.len(), len);
        assert_eq!(got, [0; 5]);
        let message = panic_message(|| panicking.copy_to_slice(&mut expected[..want]));
        assert_eq!(
          message,
          format!("advance out of bounds: the len is {len} but advancing by {want}")
        );
      }
    }
  }
}

// `try_advance` refuses past `remaining`, where `advance` panics, and leaves the buffer as it
// was; otherwise it advances.
fn check_try_advance<B: Buf>(mut buf: B, len: usize) {
  assert_eq!(buf.remaining(), len);
  assert_eq!(
    Buf::try_advance(&mut buf, len + 1),
    Err(OutOfBounds::new(len + 1, len))
  );
  assert_eq!(buf.remaining(), len);
  assert_eq!(Buf::try_advance(&mut buf, 1), Ok(()));
  assert_eq!(buf.chunk()[0], INPUT[1]);
  assert_eq!(Buf::try_advance(&mut buf, len - 1), Ok(()));
  assert_eq!(Buf::try_advance(&mut buf, 0), Ok(()));
  assert_eq!(Buf::try_advance(&mut buf, 1), Err(OutOfBounds::new(1, 0)));
  panic_message(|| Buf::advance(&mut buf, 1));
}

#[test]
fn try_advance_refuses_where_advance_panics() {
  check_try_advance(&INPUT[..8], 8);
  check_try_advance(Bytes::from_static(&INPUT[..8]), 8);
  check_try_advance(
    BytesMutN::<24>::try_inline_from_slice(&INPUT[..8]).unwrap(),
    8,
  );
  check_try_advance((&INPUT[..10]).take(8), 8);
  check_try_advance((&INPUT[..3]).chain(&INPUT[3..8]), 8);
  check_try_advance(&mut &INPUT[..8], 8);
  #[cfg(any(feature = "std", feature = "alloc"))]
  check_try_advance(Box::new(&INPUT[..8]), 8);

  // The byte handles' own `try_advance` returns the same error.
  let mut bytes = Bytes::from_static(&INPUT[..2]);
  assert_eq!(bytes.try_advance(3), Err(OutOfBounds::new(3, 2)));
}

// `copy_to_bytes` splits a shared window without copying at every budget, as `bytes::Bytes`
// does: the frame is a `Bytes` on the window's storage.
#[cfg(packvec_atomic)]
#[test]
fn copy_to_bytes_splits_heap_windows_at_every_budget() {
  fn check<const N: usize>()
  where
    [u8; N]: packvec::AssocInlineSize,
  {
    let source = BytesN::<N>::try_from_vec(INPUT.to_vec()).unwrap();
    let ptr = source.as_ptr();
    let mut buf = source.clone();
    let head = buf.copy_to_bytes(40);
    assert_eq!(head.as_ptr(), ptr);
    assert_eq!(buf.as_ptr(), ptr.wrapping_add(40));
    assert_eq!(head, INPUT[..40]);
    assert_eq!(buf, INPUT[40..]);
    let head = buf.try_copy_to_bytes(4).unwrap();
    assert_eq!(head.as_ptr(), ptr.wrapping_add(40));
    let rest = buf.remaining();
    let tail = buf.copy_to_bytes(rest);
    assert_eq!(tail.as_ptr(), ptr.wrapping_add(44));
    assert_eq!(tail, INPUT[44..]);
    assert!(buf.is_empty());
  }
  check::<{ 4 * WORD }>();
  check::<0>();
  check::<{ 2 * WORD }>();
  check::<{ 3 * WORD }>();
  check::<{ 6 * WORD }>();
  check::<40>();
  check::<136>();
}

// `copy_to_bytes` splits a static window without copying at every budget that holds one, also
// without shared ownership, at any length.
#[test]
fn copy_to_bytes_splits_static_windows_at_every_budget() {
  fn check<const N: usize>()
  where
    [u8; N]: packvec::AssocInlineSize,
  {
    let mut source = BytesN::<N>::try_from_static(INPUT).unwrap();
    let head = source.copy_to_bytes(40);
    assert_eq!(head.as_ptr(), INPUT.as_ptr());
    assert_eq!(head, INPUT[..40]);
    assert_eq!(source.as_ptr(), INPUT.as_ptr().wrapping_add(40));
    let tail = source.try_copy_to_bytes(24).unwrap();
    assert_eq!(tail.as_ptr(), INPUT.as_ptr().wrapping_add(40));
    assert_eq!(tail, INPUT[40..]);
    assert!(source.is_empty());
  }
  check::<0>();
  check::<{ 3 * WORD }>();
  check::<{ 6 * WORD }>();
  check::<40>();
  check::<136>();
  check::<8192>();
}

// A frame of another budget makes the default budget's allocations for the same storage: one
// header on a raw vector's first split, and none for a later split or for the whole window.
#[cfg(all(feature = "std", packvec_atomic))]
#[test]
fn vector_frames_allocate_at_every_budget_what_the_default_allocates() {
  fn counts<const N: usize>() -> [u64; 3]
  where
    [u8; N]: packvec::AssocInlineSize,
  {
    let mut source = BytesN::<N>::try_from_vec(INPUT.to_vec()).unwrap();
    let first = allocation_counter::measure(|| drop(source.copy_to_bytes(40)));
    let second = allocation_counter::measure(|| drop(source.copy_to_bytes(4)));
    let rest = source.remaining();
    let whole = allocation_counter::measure(|| drop(source.copy_to_bytes(rest)));
    [first.count_total, second.count_total, whole.count_total]
  }
  let default = counts::<{ 4 * WORD }>();
  assert_eq!(default, [1, 0, 0]);
  assert_eq!(counts::<0>(), default);
  assert_eq!(counts::<{ 2 * WORD }>(), default);
  assert_eq!(counts::<{ 3 * WORD }>(), default);
  assert_eq!(counts::<40>(), default);
  assert_eq!(counts::<136>(), default);
}

// A `BytesMut` frame longer than the inline capacity of `Bytes` freezes in place at the default
// budget, and a shorter one copies inline.
#[cfg(packvec_atomic)]
#[test]
fn copy_to_bytes_freezes_long_frames_of_the_default_buffer() {
  let mut buffer = BytesMut::from(INPUT);
  let ptr = buffer.as_ptr();
  let frame = buffer.copy_to_bytes(Bytes::INLINE_CAPACITY + 1);
  assert_eq!(frame.as_ptr(), ptr);
  assert_eq!(frame, INPUT[..Bytes::INLINE_CAPACITY + 1]);
  assert_eq!(
    buffer.as_ptr(),
    ptr.wrapping_add(Bytes::INLINE_CAPACITY + 1)
  );
  let short = buffer.try_copy_to_bytes(3).unwrap();
  assert_eq!(
    short,
    INPUT[Bytes::INLINE_CAPACITY + 1..Bytes::INLINE_CAPACITY + 4]
  );
  assert_eq!(
    buffer.as_ptr(),
    ptr.wrapping_add(Bytes::INLINE_CAPACITY + 4)
  );
  assert_eq!(buffer, INPUT[Bytes::INLINE_CAPACITY + 4..]);
}

// A frame longer than the inline capacity of `Bytes` freezes where it lies at every buffer budget
// of three words or more, as at the default budget, and a shorter one is copied inline. A two-word
// buffer copies every frame.
#[cfg(packvec_atomic)]
#[test]
fn copy_to_bytes_freezes_long_frames_of_every_buffer_budget_but_two_words() {
  fn check<const N: usize>(shares: bool)
  where
    [u8; N]: packvec::AssocInlineSize,
  {
    let mut buffer = BytesMutN::<N>::try_from_vec(INPUT.to_vec()).unwrap();
    let ptr = buffer.as_ptr();
    let long = Bytes::INLINE_CAPACITY + 1;
    let frame = buffer.copy_to_bytes(long);
    assert_eq!(frame, INPUT[..long]);
    assert_eq!(frame.as_ptr() == ptr, shares);
    assert_eq!(buffer.as_ptr(), ptr.wrapping_add(long));
    let short = buffer.try_copy_to_bytes(3).unwrap();
    assert_eq!(short, INPUT[long..long + 3]);
    assert_eq!(buffer, INPUT[long + 3..]);
  }
  check::<0>(true);
  check::<{ 3 * WORD }>(true);
  check::<{ 6 * WORD }>(true);
  check::<40>(true);
  check::<136>(true);
  check::<{ 2 * WORD }>(false);
}

// A two-word buffer copies its frames, so that its `freeze` keeps working after `copy_to_bytes`,
// with the frame alive or dropped.
#[cfg(packvec_atomic)]
#[test]
fn a_two_word_buffer_freezes_after_copy_to_bytes() {
  let long = Bytes::INLINE_CAPACITY + 1;
  for keep in [false, true] {
    let mut buffer = BytesMutN::<{ 2 * WORD }>::try_from_vec(INPUT.to_vec()).unwrap();
    let ptr = buffer.as_ptr();
    let frame = buffer.copy_to_bytes(long);
    assert_ne!(frame.as_ptr(), ptr);
    if !keep {
      drop(frame);
    }
    let frozen = buffer.try_freeze().ok().unwrap();
    assert_eq!(frozen.as_ptr(), ptr.wrapping_add(long));
    assert_eq!(frozen, INPUT[long..]);
  }
}

// A long frame of a buffer of three words or more makes the default budget's allocations: a box
// for the rest, the allocation's shared owner on its first split, and the frozen window's owner. A
// two-word buffer makes the one allocation of its copy.
#[cfg(all(feature = "std", packvec_atomic))]
#[test]
fn buffer_frames_allocate_at_every_budget_what_the_default_allocates() {
  fn counts<const N: usize>() -> [u64; 2]
  where
    [u8; N]: packvec::AssocInlineSize,
  {
    let mut buffer = BytesMutN::<N>::try_from_vec(INPUT.to_vec()).unwrap();
    let long = Bytes::INLINE_CAPACITY + 1;
    let first = allocation_counter::measure(|| drop(buffer.copy_to_bytes(long)));
    let second = allocation_counter::measure(|| drop(buffer.copy_to_bytes(long)));
    [first.count_total, second.count_total]
  }
  let default = counts::<{ 4 * WORD }>();
  assert_eq!(default, [3, 2]);
  assert_eq!(counts::<0>(), default);
  assert_eq!(counts::<{ 3 * WORD }>(), default);
  assert_eq!(counts::<40>(), default);
  assert_eq!(counts::<136>(), default);
  assert_eq!(counts::<{ 2 * WORD }>(), [1, 1]);
}

// A buffer that forwards to a `Bytes` and specializes only `try_copy_to_bytes`.
struct Forward(Bytes);

impl Buf for Forward {
  fn remaining(&self) -> usize {
    self.0.remaining()
  }

  fn chunk(&self) -> &[u8] {
    self.0.chunk()
  }

  fn advance(&mut self, cnt: usize) {
    Buf::advance(&mut self.0, cnt);
  }

  fn try_copy_to_bytes(&mut self, len: usize) -> Result<Bytes, TryCopyToBytesError> {
    self.0.try_copy_to_bytes(len)
  }
}

// The default `copy_to_bytes` calls `try_copy_to_bytes`, so both take the forwarded path: a
// static frame longer than a `Bytes` holds inline comes out without a copy in every
// configuration, the one without an allocator included, where a copy of it would not fit.
#[test]
fn copy_to_bytes_takes_the_path_of_try_copy_to_bytes() {
  assert!(INPUT.len() > Bytes::INLINE_CAPACITY + 2);
  let mut forward = Forward(Bytes::from_static(INPUT));

  let head = forward.copy_to_bytes(INPUT.len() - 2);
  assert_eq!(head.as_ptr(), INPUT.as_ptr());
  assert_eq!(head, INPUT[..INPUT.len() - 2]);
  let tail = forward.try_copy_to_bytes(2).unwrap();
  assert_eq!(tail, INPUT[INPUT.len() - 2..]);
  assert!(!forward.has_remaining());

  assert_eq!(
    forward.try_copy_to_bytes(1),
    Err(TryCopyToBytesError::NotEnoughBytes(TryGetError {
      requested: 1,
      available: 0,
    }))
  );
  assert_eq!(
    panic_message(|| {
      forward.copy_to_bytes(1);
    }),
    "advance out of bounds: the len is 0 but advancing by 1"
  );
}

// A buffer that reports three bytes and gives the same one after every advance, against its
// contract.
struct Stall;

impl Buf for Stall {
  fn remaining(&self) -> usize {
    3
  }

  fn chunk(&self) -> &[u8] {
    b"x"
  }

  fn advance(&mut self, _cnt: usize) {}
}

// A buffer that reports three bytes and yields an empty chunk, against its contract.
struct Empty;

impl Buf for Empty {
  fn remaining(&self) -> usize {
    3
  }

  fn chunk(&self) -> &[u8] {
    &[]
  }

  fn advance(&mut self, cnt: usize) {
    assert_eq!(cnt, 0, "advance past the chunk");
  }
}

// The reads that copy across chunks stop where the buffer breaks its contract: each twin returns
// the error, with the bytes still wanted and the count the buffer reports, and each panicking
// form panics there. Without the checks the copy would take the same byte again, or loop on the
// empty chunk without end.
#[test]
fn reads_stop_on_a_buffer_that_breaks_its_contract() {
  let stalled = TryGetError {
    requested: 1,
    available: 3,
  };
  let empty = TryGetError {
    requested: 2,
    available: 3,
  };

  let mut dst = [0; 2];
  assert_eq!(Stall.try_copy_to_slice(&mut dst), Err(stalled));
  assert_eq!(dst, [b'x', 0]);
  assert_eq!(Empty.try_copy_to_slice(&mut dst), Err(empty));
  assert_eq!(
    panic_message(|| Stall.copy_to_slice(&mut [0; 2])),
    "advance out of bounds: the len is 3 but advancing by 1"
  );
  assert_eq!(
    panic_message(|| Empty.copy_to_slice(&mut [0; 2])),
    "advance out of bounds: the len is 3 but advancing by 2"
  );

  assert_eq!(Stall.try_get_u16(), Err(stalled));
  assert_eq!(Empty.try_get_u16(), Err(empty));
  assert_eq!(
    Stall.try_get_uint(2),
    Err(TryGetIntegerError::NotEnoughBytes(stalled))
  );
  assert_eq!(
    Empty.try_get_u8(),
    Err(TryGetError {
      requested: 1,
      available: 3,
    })
  );
  assert_eq!(
    Empty.try_get_i8(),
    Err(TryGetError {
      requested: 1,
      available: 3,
    })
  );
  assert_eq!(
    panic_message(|| {
      Stall.get_u16();
    }),
    "advance out of bounds: the len is 3 but advancing by 1"
  );

  assert_eq!(
    Stall.try_copy_to_bytes(2),
    Err(TryCopyToBytesError::NotEnoughBytes(stalled))
  );
  assert_eq!(
    Empty.try_copy_to_bytes(2),
    Err(TryCopyToBytesError::NotEnoughBytes(empty))
  );
  assert_eq!(
    panic_message(|| {
      Stall.copy_to_bytes(2);
    }),
    "advance out of bounds: the len is 3 but advancing by 1"
  );

  // `Reader::read` copies through `copy_to_slice`, so it panics there too.
  #[cfg(feature = "std")]
  {
    use std::io::Read;

    let mut reader = Stall.reader();
    assert_eq!(
      panic_message(|| {
        let _ = reader.read(&mut [0; 2]);
      }),
      "advance out of bounds: the len is 3 but advancing by 1"
    );
  }
}

// A source of ones, read from a one-byte chunk: long enough to saturate a `Chain` without
// holding its bytes.
struct Ones(usize);

impl Buf for Ones {
  fn remaining(&self) -> usize {
    self.0
  }

  fn chunk(&self) -> &[u8] {
    if self.0 == 0 { &[] } else { &[1] }
  }

  fn advance(&mut self, cnt: usize) {
    assert!(cnt <= self.0, "advance past the end");
    self.0 -= cnt;
  }
}

// A buffer whose count starts at `usize::MAX`, as a saturated one may, falls by its first byte,
// and then stalls at that finite count, against its contract.
struct LateStall(usize);

impl Buf for LateStall {
  fn remaining(&self) -> usize {
    self.0
  }

  fn chunk(&self) -> &[u8] {
    &[7]
  }

  fn advance(&mut self, cnt: usize) {
    if self.0 == usize::MAX {
      self.0 -= cnt;
    }
  }
}

// A count of `usize::MAX` may stay there as bytes go, but the first finite count is held to an
// exact fall: a chain that stays saturated across an advance reads as it should, and a count
// that leaves `usize::MAX` and then stalls stops the copy.
#[test]
fn a_saturated_count_is_checked_once_it_is_finite() {
  let half = usize::MAX / 2 + 1;
  let mut chain = Ones(half).chain(Ones(half));
  let mut dst = [0; 4];
  assert_eq!(chain.try_copy_to_slice(&mut dst), Ok(()));
  assert_eq!(dst, [1; 4]);
  assert_eq!(chain.remaining(), usize::MAX - 3);

  let stalled = TryGetError {
    requested: 1,
    available: usize::MAX - 1,
  };
  assert_eq!(
    LateStall(usize::MAX).try_copy_to_slice(&mut [0; 3]),
    Err(stalled)
  );
  assert_eq!(
    LateStall(usize::MAX).try_copy_to_bytes(3),
    Err(TryCopyToBytesError::NotEnoughBytes(stalled))
  );
}

// `Take` hands every copy to its inner buffer, so both forms return a static frame without
// copying it: under an inner count saturated at `usize::MAX`, and in the configuration without
// an allocator too, where a copy would not fit.
#[test]
fn take_returns_a_static_frame_from_both_forms() {
  assert!(INPUT.len() > Bytes::INLINE_CAPACITY);
  let len = INPUT.len();
  let source = || Bytes::from_static(INPUT).chain(Ones(usize::MAX)).take(len);

  let mut take = source();
  assert_eq!(take.get_ref().remaining(), usize::MAX);
  let frame = take.copy_to_bytes(len);
  assert_eq!(frame.as_ptr(), INPUT.as_ptr());
  assert_eq!(frame, INPUT[..]);
  assert_eq!(take.limit(), 0);

  let mut take = source();
  let frame = take.try_copy_to_bytes(len).unwrap();
  assert_eq!(frame.as_ptr(), INPUT.as_ptr());
  assert_eq!(frame, INPUT[..]);
  assert_eq!(take.limit(), 0);
  assert!(!take.into_inner().first_ref().has_remaining());
}

// A buffer over a `Bytes` that shows one byte per chunk, as `Buf` allows, and hands its frames
// over through the `Bytes`.
struct Narrow(Bytes);

impl Buf for Narrow {
  fn remaining(&self) -> usize {
    self.0.remaining()
  }

  fn chunk(&self) -> &[u8] {
    let chunk = self.0.chunk();
    &chunk[..usize::min(chunk.len(), 1)]
  }

  fn advance(&mut self, cnt: usize) {
    Buf::advance(&mut self.0, cnt);
  }

  fn try_copy_to_bytes(&mut self, len: usize) -> Result<Bytes, TryCopyToBytesError> {
    self.0.try_copy_to_bytes(len)
  }
}

// A frame that the inner buffer hands over without a copy comes out of both forms of `Take` the
// same way, however short the inner chunk: here a static frame longer than the chunk.
#[test]
fn take_hands_a_frame_over_past_the_inner_chunk() {
  let len = INPUT.len();
  let mut take = Narrow(Bytes::from_static(INPUT)).take(len);
  assert_eq!(take.chunk().len(), 1);
  let frame = take.copy_to_bytes(len);
  assert_eq!(frame.as_ptr(), INPUT.as_ptr());
  assert_eq!(frame, INPUT[..]);
  assert_eq!(take.limit(), 0);

  let mut take = Narrow(Bytes::from_static(INPUT)).take(len);
  let frame = take.try_copy_to_bytes(len).unwrap();
  assert_eq!(frame.as_ptr(), INPUT.as_ptr());
  assert_eq!(frame, INPUT[..]);
  assert_eq!(take.limit(), 0);
}

// A buffer that reports `0` bytes and yields an empty chunk, against its contract.
struct Hollow(usize);

impl Buf for Hollow {
  fn remaining(&self) -> usize {
    self.0
  }

  fn chunk(&self) -> &[u8] {
    &[]
  }

  fn advance(&mut self, cnt: usize) {
    assert_eq!(cnt, 0, "advance past the chunk");
  }
}

// The default copy reads the first chunk before it allocates, so a buffer that reports a large
// count and yields an empty chunk gets `NotEnoughBytes`, with nothing allocated for a copy that
// no allocator could hold.
#[test]
fn copy_to_bytes_refuses_an_empty_first_chunk_before_it_allocates() {
  assert_eq!(
    Hollow(3).try_copy_to_bytes(2),
    Err(TryCopyToBytesError::NotEnoughBytes(TryGetError {
      requested: 2,
      available: 3,
    }))
  );

  // A copy past the inline capacity needs shared storage, so the long copy is checked where it
  // exists; elsewhere `Capacity` refuses it first.
  #[cfg(packvec_atomic)]
  {
    let len = usize::MAX / 4;
    assert_eq!(
      Hollow(usize::MAX / 2).try_copy_to_bytes(len),
      Err(TryCopyToBytesError::NotEnoughBytes(TryGetError {
        requested: len,
        available: usize::MAX / 2,
      }))
    );
  }
}

// The default copy of a frame longer than the inline capacity gathers it in a vector that the
// `Bytes` adopts, so it makes the allocations of `Bytes::copy_from_slice`, one on a 64-bit
// target, whether one chunk holds the frame or it spans two. A frame that fits inline makes
// none.
#[cfg(all(feature = "std", packvec_atomic))]
#[test]
fn copy_to_bytes_allocates_once_for_a_long_frame() {
  use core::hint::black_box;

  let len = INPUT.len();
  assert!(len > Bytes::INLINE_CAPACITY);
  let reference = allocation_counter::measure(|| {
    black_box(Bytes::copy_from_slice(INPUT));
  });
  if cfg!(target_pointer_width = "64") {
    assert_eq!(reference.count_total, 1);
  }

  let whole = allocation_counter::measure(|| {
    let mut source = INPUT;
    black_box(source.copy_to_bytes(len));
  });
  assert_eq!(whole.count_total, reference.count_total);

  let spanning = allocation_counter::measure(|| {
    let mut source = (&INPUT[..40]).chain(&INPUT[24..]);
    black_box(source.copy_to_bytes(len));
  });
  assert_eq!(spanning.count_total, reference.count_total);

  let inline = allocation_counter::measure(|| {
    let mut source = INPUT;
    black_box(source.copy_to_bytes(Bytes::INLINE_CAPACITY));
  });
  assert_eq!(inline.count_total, 0);
}

// The default budget's frames: `copy_to_bytes` splits a heap window off without copying, and
// publishes the header of a raw vector on its first split only; the whole window moves without
// an allocation. A heap `BytesMut` freezes a long frame where it lies, with a box for the rest,
// the allocation's shared owner and the frozen window's owner, and copies a short one inline.
#[cfg(all(feature = "std", packvec_atomic))]
#[test]
fn default_frames_keep_their_storage_and_allocations() {
  let mut source = Bytes::from(INPUT.to_vec());
  let ptr = source.as_ptr();
  let first = allocation_counter::measure(|| {
    let head = source.copy_to_bytes(40);
    assert_eq!(head.as_ptr(), ptr);
    assert_eq!(head, INPUT[..40]);
  });
  assert_eq!(first.count_total, 1);
  let second = allocation_counter::measure(|| {
    let head = source.copy_to_bytes(4);
    assert_eq!(head.as_ptr(), ptr.wrapping_add(40));
  });
  assert_eq!(second.count_total, 0);
  let rest = source.remaining();
  let whole = allocation_counter::measure(|| {
    let tail = source.copy_to_bytes(rest);
    assert_eq!(tail.as_ptr(), ptr.wrapping_add(44));
    assert_eq!(tail, INPUT[44..]);
  });
  assert_eq!(whole.count_total, 0);
  assert!(source.is_empty());

  let mut buffer = BytesMut::from(INPUT);
  let ptr = buffer.as_ptr();
  let frozen = allocation_counter::measure(|| {
    let frame = buffer.copy_to_bytes(40);
    assert_eq!(frame.as_ptr(), ptr);
    assert_eq!(frame, INPUT[..40]);
  });
  assert_eq!(frozen.count_total, 3);
  let short = Bytes::INLINE_CAPACITY.min(buffer.len());
  let copied = allocation_counter::measure(|| {
    let frame = buffer.copy_to_bytes(short);
    assert_ne!(frame.as_ptr(), ptr.wrapping_add(40));
    assert_eq!(frame, INPUT[40..40 + short]);
  });
  assert_eq!(copied.count_total, 0);
}

#[test]
fn byte_handles_iterate_by_value() {
  let bytes = Bytes::from_static(b"abc");
  assert_eq!(bytes.into_iter().collect::<Vec<u8>>(), b"abc");
  let mut buffer = BytesMutN::<24>::try_inline_from_slice(b"xabc").unwrap();
  buffer.advance(1);
  let mut iter = buffer.into_iter();
  assert_eq!(iter.len(), 3);
  assert_eq!(iter.next(), Some(b'a'));
  assert_eq!(iter.collect::<Vec<u8>>(), b"bc");
}

#[test]
fn buf_is_dyn_compatible() {
  let mut source = Bytes::from_static(b"\x01\x02\x03\x04\x05");
  let buf: &mut dyn Buf = &mut source;
  assert_eq!(buf.get_u16(), 0x0102);
  assert_eq!(buf.try_get_u16(), Ok(0x0304));
  assert_eq!(buf.remaining(), 1);
  assert_eq!(buf.copy_to_bytes(1), b"\x05"[..]);
}
