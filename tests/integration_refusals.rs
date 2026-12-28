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

#[cfg(feature = "wasm")]
#[test]
fn a_refused_wasm_from_bytes_does_not_abort() {
  use packvec::wasm::{WasmBytes, WasmUtf8Bytes};

  assert_eq!(WasmBytes::from_bytes(TEXT).unwrap().as_slice(), TEXT);
  assert_eq!(
    WasmUtf8Bytes::from_bytes_lossy(TEXT)
      .unwrap()
      .as_inner()
      .as_bytes(),
    TEXT
  );

  // On non-wasm32 targets `JsError::from` panics at the wasm-bindgen FFI stub after
  // `try_copy_from_*_in` returns `Err(TryReserveError::AllocError)`; before the fix both calls
  // aborted the process with SIGABRT inside `values.to_vec()`.
  ARMED.set(Some(0));
  let res = std::panic::catch_unwind(|| WasmBytes::from_bytes(TEXT));
  assert_eq!(ARMED.replace(None), None, "nothing was refused");
  assert!(matches!(res, Ok(Err(_)) | Err(_)));

  ARMED.set(Some(0));
  let res = std::panic::catch_unwind(|| WasmUtf8Bytes::from_bytes_lossy(TEXT));
  assert_eq!(ARMED.replace(None), None, "nothing was refused");
  assert!(matches!(res, Ok(Err(_)) | Err(_)));
}

#[cfg(feature = "serde")]
#[test]
fn a_refused_serde_deserialize_returns_error() {
  use packvec::Bytes;
  use serde_core::{
    Deserialize,
    de::value::{BytesDeserializer, Error as ValueError, StrDeserializer},
  };

  let text = core::str::from_utf8(TEXT).unwrap();
  assert_eq!(
    Bytes::deserialize(BytesDeserializer::<ValueError>::new(TEXT))
      .unwrap()
      .as_slice(),
    TEXT
  );
  assert_eq!(
    Utf8Bytes::deserialize(StrDeserializer::<ValueError>::new(text))
      .unwrap()
      .as_str(),
    text
  );

  ARMED.set(Some(0));
  let err = Bytes::deserialize(BytesDeserializer::<ValueError>::new(TEXT)).unwrap_err();
  assert_eq!(ARMED.replace(None), None, "nothing was refused");
  assert!(err.to_string().contains("allocator"), "{err}");

  ARMED.set(Some(0));
  let err = Utf8Bytes::deserialize(StrDeserializer::<ValueError>::new(text)).unwrap_err();
  assert_eq!(ARMED.replace(None), None, "nothing was refused");
  assert!(err.to_string().contains("allocator"), "{err}");
}

#[cfg(feature = "sqlx")]
#[test]
fn a_refused_sqlx_decode_returns_alloc_error() {
  use packvec::Bytes;
  use sqlx::{
    Any, Arguments, Decode, Value,
    any::{AnyArguments, AnyValue},
  };

  let text = core::str::from_utf8(TEXT).unwrap();
  let mut args = AnyArguments::default();
  args.add(TEXT).unwrap();
  let blob = AnyValue {
    kind: args.values.0.pop().unwrap(),
  };
  let mut text_args = AnyArguments::default();
  text_args.add(text).unwrap();
  let text_val = AnyValue {
    kind: text_args.values.0.pop().unwrap(),
  };

  assert_eq!(
    <Bytes as Decode<'_, Any>>::decode(blob.as_ref())
      .unwrap()
      .as_slice(),
    TEXT
  );
  assert_eq!(
    <Utf8Bytes as Decode<'_, Any>>::decode(text_val.as_ref())
      .unwrap()
      .as_str(),
    text
  );

  ARMED.set(Some(0));
  let err = <Bytes as Decode<'_, Any>>::decode(blob.as_ref()).unwrap_err();
  assert_eq!(ARMED.replace(None), None, "nothing was refused");
  assert_eq!(
    err.downcast_ref::<TryReserveError>(),
    Some(&TryReserveError::AllocError)
  );

  ARMED.set(Some(0));
  let err = <Utf8Bytes as Decode<'_, Any>>::decode(text_val.as_ref()).unwrap_err();
  assert_eq!(ARMED.replace(None), None, "nothing was refused");
  assert_eq!(
    err.downcast_ref::<TryReserveError>(),
    Some(&TryReserveError::AllocError)
  );
}

#[cfg(feature = "async-graphql")]
#[test]
fn a_refused_graphql_parse_returns_error() {
  use async_graphql::{ScalarType, Value};
  use packvec::BytesN;

  type TwoWords = BytesN<{ 2 * size_of::<usize>() }>;
  let val = Value::Binary(::bytes::Bytes::from_static(TEXT));
  assert_eq!(TwoWords::parse(val.clone()).unwrap().as_slice(), TEXT);

  ARMED.set(Some(0));
  let err = TwoWords::parse(val).unwrap_err();
  assert_eq!(ARMED.replace(None), None, "nothing was refused");
  assert!(!err.into_server_error(Default::default()).message.is_empty());
}

#[cfg(feature = "arbitrary")]
#[test]
fn a_refused_arbitrary_returns_error() {
  use arbitrary::{Arbitrary, Unstructured};
  use packvec::Bytes;

  let raw = [b'a'; 256];
  let mut u = Unstructured::new(&raw);
  assert!(Bytes::arbitrary(&mut u).unwrap().len() > Bytes::INLINE_CAPACITY);
  let mut u = Unstructured::new(&raw);
  assert!(Utf8Bytes::arbitrary(&mut u).unwrap().len() > Utf8Bytes::INLINE_CAPACITY);

  let mut u = Unstructured::new(&raw);
  ARMED.set(Some(0));
  let err = Bytes::arbitrary(&mut u).unwrap_err();
  assert_eq!(ARMED.replace(None), None, "nothing was refused");
  assert_eq!(err, arbitrary::Error::IncorrectFormat);

  let mut u = Unstructured::new(&raw);
  ARMED.set(Some(0));
  let err = Utf8Bytes::arbitrary(&mut u).unwrap_err();
  assert_eq!(ARMED.replace(None), None, "nothing was refused");
  assert_eq!(err, arbitrary::Error::IncorrectFormat);
}

#[test]
fn a_refused_try_to_default_bytes_returns_alloc_error() {
  use packvec::{Bytes, BytesN, Vec as PackVec, typenum::U136};

  let long = [0xABu8; 96];
  let mid_len = Bytes::INLINE_CAPACITY + 16;

  // 1. Default-allocator wide inline handle (inline in `U136`, longer than `Bytes::INLINE_CAPACITY`):
  //    copies through `DEFAULT_ALLOC`, so a refused allocation returns `AllocError`.
  let default_wide_inline = PackVec::<u8, U136>::try_inline_from_slice(&long[..mid_len]).unwrap();
  assert_eq!(
    default_wide_inline
      .try_to_default_bytes()
      .unwrap()
      .as_slice(),
    &long[..mid_len]
  );
  ARMED.set(Some(0));
  let err = default_wide_inline.try_to_default_bytes().unwrap_err();
  assert_eq!(ARMED.replace(None), None, "nothing was refused");
  assert_eq!(err, TryReserveError::AllocError);

  // 2. Non-default allocator (`&Global`) heap handle: must copy via `DEFAULT_ALLOC`, so a refused
  //    allocation returns `AllocError` while the original handle remains intact.
  let foreign_heap = Bytes::copy_from_slice_in(&long, &packvec::Global);
  assert_eq!(
    foreign_heap.try_to_default_bytes().unwrap().as_slice(),
    &long
  );
  ARMED.set(Some(0));
  let err = foreign_heap.try_to_default_bytes().unwrap_err();
  assert_eq!(ARMED.replace(None), None, "nothing was refused");
  assert_eq!(err, TryReserveError::AllocError);
  assert_eq!(foreign_heap.as_slice(), &long);

  // 3. Non-default allocator wide inline handle: refused copy returns `AllocError`.
  let foreign_wide_inline =
    BytesN::<136, _>::try_copy_from_slice_in(&long[..mid_len], &packvec::Global).unwrap();
  assert_eq!(
    foreign_wide_inline
      .try_to_default_bytes()
      .unwrap()
      .as_slice(),
    &long[..mid_len]
  );
  ARMED.set(Some(0));
  let err = foreign_wide_inline.try_to_default_bytes().unwrap_err();
  assert_eq!(ARMED.replace(None), None, "nothing was refused");
  assert_eq!(err, TryReserveError::AllocError);

  // 4. Default-allocator already-shared heap handles and static handles allocate nothing even when
  //    the next global allocation is armed to fail.
  let shared = Bytes::copy_from_slice_in(&long, packvec::Global);
  ARMED.set(Some(0));
  let shared_out = shared.try_to_default_bytes().unwrap();
  assert_eq!(ARMED.replace(None), Some(0), "unexpected allocation");
  assert!(ptr::eq(shared_out.as_ptr(), shared.as_ptr()));

  let promoted = Bytes::copy_from_slice(&long);
  let _keep_shared = promoted.clone();
  ARMED.set(Some(0));
  let promoted_out = promoted.try_to_default_bytes().unwrap();
  assert_eq!(ARMED.replace(None), Some(0), "unexpected allocation");
  assert!(ptr::eq(promoted_out.as_ptr(), promoted.as_ptr()));

  let static_handle = Bytes::from_static_in(TEXT, &packvec::Global);
  ARMED.set(Some(0));
  let static_out = static_handle.try_to_default_bytes().unwrap();
  assert_eq!(ARMED.replace(None), Some(0), "unexpected allocation");
  assert!(ptr::eq(static_out.as_ptr(), static_handle.as_ptr()));
}
