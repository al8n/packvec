//! A consuming method of the Python classes that returns one of them allocates it before it takes
//! anything from its receiver, so a `MemoryError` leaves the receiver as it was.
//!
//! `_testcapi.set_nomemory` replaces Python's allocators for the whole process, and a thread that
//! starts a Python thread state allocates without holding the GIL. So this binary holds one test.

#![cfg(all(feature = "pyo3", feature = "std", not(miri)))]

use packvec::{
  Bytes, BytesMut, Utf8Bytes, Utf8BytesMut,
  python::{PyBytesMut, PySharedBytes, PySharedUtf8Bytes, PyUtf8BytesMut},
};
use pyo3::{
  exceptions::PyMemoryError,
  prelude::*,
  types::{PyBytes, PyTuple},
};

// Heap storage where there is shared ownership; without it the immutable classes hold only what
// fits inline.
#[cfg(packvec_atomic)]
const TEXT: &str = "a consuming method that cannot allocate its result keeps every byte";
#[cfg(not(packvec_atomic))]
const TEXT: &str = "keep it!";

// `set_nomemory(k, k + 1)` fails only the k-th allocation after it, so a sweep over k fails each
// allocation the call makes in turn, until k passes them all and the call succeeds.
fn sweep<'py>(
  py: Python<'py>,
  make: &dyn Fn() -> Bound<'py, PyAny>,
  method: &str,
  args: &Bound<'py, PyTuple>,
) {
  let testcapi = py.import("_testcapi").unwrap();
  let set_nomemory = testcapi.getattr("set_nomemory").unwrap();
  let remove_mem_hooks = testcapi.getattr("remove_mem_hooks").unwrap();
  let contents = |receiver: &Bound<'py, PyAny>| {
    receiver
      .call_method0("__bytes__")
      .unwrap()
      .cast_into::<PyBytes>()
      .unwrap()
      .as_bytes()
      .to_vec()
  };
  // A first call with every allocation granted makes what the call path makes once, such as the
  // type object of the class it returns, so the sweep refuses only the call's own allocations.
  make().getattr(method).unwrap().call1(args).unwrap();
  for k in 0..64_i32 {
    let receiver = make();
    let before = contents(&receiver);
    let call = receiver.getattr(method).unwrap();
    let window = PyTuple::new(py, [k, k + 1]).unwrap();
    set_nomemory.call1(&window).unwrap();
    let result = call.call1(args);
    remove_mem_hooks.call0().unwrap();
    match result {
      Ok(_) => {
        assert!(k > 0, "{method} allocated nothing");
        return;
      }
      Err(error) => {
        assert!(
          error.is_instance_of::<PyMemoryError>(py),
          "{method}: {error}"
        );
        assert_eq!(
          contents(&receiver),
          before,
          "{method} changed its receiver when allocation {k} failed"
        );
      }
    }
  }
  panic!("{method} failed with each of its first 64 allocations refused");
}

#[test]
fn consuming_methods_leave_the_receiver_whole_when_the_result_cannot_be_allocated() {
  Python::initialize();
  Python::attach(|py| {
    // `_testcapi` comes with CPython's test modules, which a build may leave out.
    if py.import("_testcapi").is_err() {
      return;
    }
    let none = PyTuple::empty(py);
    let four = PyTuple::new(py, [4]).unwrap();

    let bytes_mut = || {
      let inner = BytesMut::try_copy_from_slice(TEXT.as_bytes()).unwrap();
      Bound::new(py, PyBytesMut::new(inner)).unwrap().into_any()
    };
    for (method, args) in [
      ("freeze", &none),
      ("split", &none),
      ("split_to", &four),
      ("split_off", &four),
      ("copy_to_bytes", &four),
    ] {
      sweep(py, &bytes_mut, method, args);
    }

    let bytes = || {
      let inner = Bytes::try_copy_from_slice(TEXT.as_bytes()).unwrap();
      Bound::new(py, PySharedBytes::new(inner))
        .unwrap()
        .into_any()
    };
    for (method, args) in [
      ("split_to", &four),
      ("split_off", &four),
      ("copy_to_bytes", &four),
    ] {
      sweep(py, &bytes, method, args);
    }

    let utf8 = || {
      let inner = Utf8Bytes::try_copy_from_str(TEXT).unwrap();
      Bound::new(py, PySharedUtf8Bytes::new(inner))
        .unwrap()
        .into_any()
    };
    for (method, args) in [
      ("into_bytes", &none),
      ("split_to_chars", &four),
      ("split_off_chars", &four),
    ] {
      sweep(py, &utf8, method, args);
    }

    let utf8_mut = || {
      let inner = Utf8BytesMut::try_copy_from_str(TEXT).unwrap();
      Bound::new(py, PyUtf8BytesMut::new(inner))
        .unwrap()
        .into_any()
    };
    for (method, args) in [
      ("into_bytes", &none),
      ("split_to_chars", &four),
      ("split_off_chars", &four),
      ("split", &none),
      ("freeze", &none),
    ] {
      sweep(py, &utf8_mut, method, args);
    }
  });
}
