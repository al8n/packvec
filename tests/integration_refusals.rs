//! Memory that Rust's allocator refuses in a conversion raises `MemoryError` in Python.
//! `tests/pyo3_memory_error.rs` refuses Python's own requests.
//!
//! The refusal needs a global allocator that can refuse, so this binary has one.

#![cfg(all(feature = "pyo3", feature = "std", packvec_atomic, not(miri)))]

use packvec::{
  BytesMut, FromBytesError, TryReserveError, Utf8Bytes, Utf8BytesN, python::PyBytesMut,
};
use pyo3::{
  exceptions::PyMemoryError,
  prelude::*,
  types::{PyByteArray, PyBytes},
};
use std::{
  alloc::{GlobalAlloc, Layout, System},
  cell::Cell,
  ptr,
};

thread_local! {
  // How many requests of this thread are served before one is refused, once.
  static ARMED: Cell<Option<usize>> = const { Cell::new(None) };
}

fn refused() -> bool {
  ARMED
    .try_with(|armed| match armed.get() {
      None => false,
      Some(0) => {
        armed.set(None);
        true
      }
      Some(n) => {
        armed.set(Some(n - 1));
        false
      }
    })
    .unwrap_or(false)
}

struct Refusing;

// SAFETY: `System` serves every request that is not refused, and a refusal is a null pointer, which
// leaves a block that was to grow as it was.
unsafe impl GlobalAlloc for Refusing {
  unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
    if refused() {
      return ptr::null_mut();
    }
    // SAFETY: The caller's.
    unsafe { System.alloc(layout) }
  }

  unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
    if refused() {
      return ptr::null_mut();
    }
    // SAFETY: The caller's.
    unsafe { System.alloc_zeroed(layout) }
  }

  unsafe fn realloc(&self, block: *mut u8, layout: Layout, size: usize) -> *mut u8 {
    if refused() {
      return ptr::null_mut();
    }
    // SAFETY: The caller's: `System` made the block.
    unsafe { System.realloc(block, layout, size) }
  }

  unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
    // SAFETY: The caller's: `System` made the block.
    unsafe { System.dealloc(block, layout) }
  }
}

#[global_allocator]
static ALLOCATOR: Refusing = Refusing;

// Longer than every handle holds inline.
const TEXT: &[u8] = b"a text that is longer than the inline capacity of the default budget";

#[test]
fn a_refused_freeze_raises_and_keeps_the_buffer() {
  Python::initialize();
  Python::attach(|py| {
    let make = || {
      let inner = BytesMut::try_copy_from_slice(TEXT).unwrap();
      Bound::new(py, PyBytesMut::new(inner)).unwrap()
    };
    // A first call makes what the call path makes once.
    make().call_method0("freeze").unwrap();

    let buffer = make();
    let freeze = buffer.getattr("freeze").unwrap();
    ARMED.set(Some(0));
    let result = freeze.call0();
    assert_eq!(ARMED.replace(None), None, "nothing was refused");
    let error = result.unwrap_err();
    assert!(error.is_instance_of::<PyMemoryError>(py), "{error}");
    let left = buffer.call_method0("__bytes__").unwrap();
    assert_eq!(left.cast_into::<PyBytes>().unwrap().as_bytes(), TEXT);
    // Memory is back, and so is the method.
    assert!(freeze.call0().is_ok());
  });
}

#[test]
fn a_refused_extraction_raises() {
  Python::initialize();
  Python::attach(|py| {
    let source = PyByteArray::new(py, TEXT);
    assert_eq!(source.extract::<BytesMut>().unwrap(), *TEXT);
    // The copy of the bytes is served, and the block of the buffer over it is refused.
    ARMED.set(Some(1));
    let result = source.extract::<BytesMut>();
    assert_eq!(ARMED.replace(None), None, "nothing was refused");
    let error = result.unwrap_err();
    assert!(error.is_instance_of::<PyMemoryError>(py), "{error}");
  });
}

#[test]
fn a_refused_utf8_try_from_bytes_returns_alloc_error() {
  // Warm up thread-local and allocator paths before arming a refusal.
  assert_eq!(Utf8Bytes::try_from(TEXT).unwrap().as_bytes(), TEXT);
  assert_eq!(Utf8BytesN::<0>::try_from(&b"x"[..]).unwrap().as_str(), "x");
  assert_eq!(
    Utf8BytesN::<{ 2 * size_of::<usize>() }>::try_from(TEXT)
      .unwrap()
      .as_bytes(),
    TEXT
  );

  ARMED.set(Some(0));
  let default_err = Utf8Bytes::try_from(TEXT).unwrap_err();
  assert_eq!(ARMED.replace(None), None, "nothing was refused");
  assert_eq!(
    default_err,
    FromBytesError::Capacity(TryReserveError::AllocError)
  );

  ARMED.set(Some(0));
  let zero_err = Utf8BytesN::<0>::try_from(&b"x"[..]).unwrap_err();
  assert_eq!(ARMED.replace(None), None, "nothing was refused");
  assert_eq!(
    zero_err,
    FromBytesError::Capacity(TryReserveError::AllocError)
  );

  ARMED.set(Some(0));
  let two_word_err = Utf8BytesN::<{ 2 * size_of::<usize>() }>::try_from(TEXT).unwrap_err();
  assert_eq!(ARMED.replace(None), None, "nothing was refused");
  assert_eq!(
    two_word_err,
    FromBytesError::Capacity(TryReserveError::AllocError)
  );
}
