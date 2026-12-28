//! Integration tests for the optional `pyo3` feature.

#![cfg(all(feature = "pyo3", feature = "std", not(miri)))]

use pyo3::{
  buffer::PyBuffer,
  exceptions::{
    PyBufferError, PyIndexError, PyMemoryError, PyOverflowError, PyTypeError, PyUnicodeDecodeError,
    PyUnicodeEncodeError, PyValueError,
  },
  ffi,
  prelude::*,
  types::{PyByteArray, PyBytes as RawPyBytes, PyDict, PyString},
};

use packvec::{
  BufMut, ByteEditError, Bytes, BytesMut, BytesMutN, BytesN, FromBytesError, IntegerOutOfRange,
  InvalidCharBoundary, InvalidIntegerLength, LengthMismatch, OutOfBounds, RangeOutOfBounds,
  TryCopyToBytesError, TryGetError, TryGetIntegerError, TryPutError, TryPutIntegerCheckedError,
  TryPutIntegerError, TryReserveError, Utf8Bytes, Utf8BytesMut, Utf8BytesMutN, Utf8BytesN,
  Utf8EditError, Utf8FormatError, Utf8IndexError, Utf8Vec, Vec,
  python::{PyBytesMut, PySharedBytes, PySharedUtf8Bytes, PyUtf8BytesMut},
  register_classes,
  typenum::U0,
};

const WORD: usize = size_of::<usize>();

fn with_py<R>(f: impl FnOnce(Python<'_>) -> R) -> R {
  Python::initialize();
  Python::attach(f)
}

fn setup_test_module<'py>(py: Python<'py>, module_name: &str) -> Bound<'py, PyModule> {
  let module = PyModule::new(py, module_name).expect("create test module");
  register_classes(&module, module_name).expect("register packvec classes");
  let sys = py.import("sys").expect("import sys");
  let modules = sys
    .getattr("modules")
    .expect("sys.modules")
    .cast_into::<PyDict>()
    .expect("sys.modules is a dict");
  modules
    .set_item(module_name, &module)
    .expect("insert module into sys.modules");
  module
}

#[test]
fn direct_bytes_and_bytearray_conversions() {
  with_py(|py| {
    // Empty fast path
    let empty_py = RawPyBytes::new(py, b"");
    let empty_bytes: Bytes = empty_py.extract().unwrap();
    assert!(empty_bytes.is_empty());
    let empty_mut: BytesMut = empty_py.extract().unwrap();
    assert!(empty_mut.is_empty());

    // Inline-sized bytes & bytearray roundtrips
    let inline_py = RawPyBytes::new(py, b"hello pyo3");
    let extracted: Bytes = inline_py.extract().unwrap();
    assert_eq!(extracted.as_slice(), b"hello pyo3");

    let back_ref = IntoPyObject::into_pyobject(&extracted, py).unwrap();
    assert!(back_ref.is_instance_of::<RawPyBytes>());
    assert_eq!(back_ref.as_bytes(), b"hello pyo3");

    let back_owned = extracted.into_pyobject(py).unwrap();
    assert_eq!(back_owned.as_bytes(), b"hello pyo3");

    // Bytearray extraction isolates a copy from subsequent Python mutation
    let ba = PyByteArray::new(py, b"mutable");
    let b_from_ba: Bytes = ba.extract().unwrap();
    let bm_from_ba: BytesMut = ba.extract().unwrap();
    let b_try = Bytes::try_from(&ba).unwrap();
    let bm_try = BytesMut::try_from(&ba).unwrap();
    let bm_from_pybytes = BytesMut::try_from(&inline_py).unwrap();
    assert_eq!(bm_from_pybytes.as_slice(), b"hello pyo3");

    let locals = PyDict::new(py);
    locals.set_item("ba", &ba).unwrap();
    py.run(c"ba[0] = ord('X')", None, Some(&locals)).unwrap();

    assert_eq!(b_from_ba.as_slice(), b"mutable");
    assert_eq!(bm_from_ba.as_slice(), b"mutable");
    assert_eq!(b_try.as_slice(), b"mutable");
    assert_eq!(bm_try.as_slice(), b"mutable");

    // BytesMut converts into Python bytearray
    let out_ba_ref = IntoPyObject::into_pyobject(&bm_from_ba, py).unwrap();
    assert!(out_ba_ref.is_instance_of::<PyByteArray>());
    assert_eq!(out_ba_ref.to_vec(), b"mutable");
    let out_ba = bm_from_ba.into_pyobject(py).unwrap();
    assert_eq!(out_ba.to_vec(), b"mutable");

    // memoryview, array('B'), and array('b') buffer inputs
    let mv_u8 = py.eval(c"memoryview(b'abcdef')[1:5]", None, None).unwrap();
    let b_mv: Bytes = mv_u8.extract().unwrap();
    assert_eq!(b_mv.as_slice(), b"bcde");
    let bm_mv: BytesMut = mv_u8.extract().unwrap();
    assert_eq!(bm_mv.as_slice(), b"bcde");

    let arr_u8 = py
      .eval(
        c"__import__('array').array('B', [10, 20, 30, 255])",
        None,
        None,
      )
      .unwrap();
    let b_arr_u8: Bytes = arr_u8.extract().unwrap();
    assert_eq!(b_arr_u8.as_slice(), &[10, 20, 30, 255]);

    let arr_i8 = py
      .eval(
        c"__import__('array').array('b', [-1, 0, 1, 127, -128])",
        None,
        None,
      )
      .unwrap();
    let b_arr_i8: Bytes = arr_i8.extract().unwrap();
    assert_eq!(b_arr_i8.as_slice(), &[255, 0, 1, 127, 128]);
    let bm_arr_i8: BytesMut = arr_i8.extract().unwrap();
    assert_eq!(bm_arr_i8.as_slice(), &[255, 0, 1, 127, 128]);

    // Rejections on non-buffers and non-1D/non-byte buffers
    let not_buf = py.eval(c"'not bytes'", None, None).unwrap();
    assert!(
      not_buf
        .extract::<Bytes>()
        .unwrap_err()
        .is_instance_of::<PyTypeError>(py)
    );
    assert!(
      not_buf
        .extract::<BytesMut>()
        .unwrap_err()
        .is_instance_of::<PyTypeError>(py)
    );

    let u16_arr = py
      .eval(c"__import__('array').array('H', [1, 2, 3])", None, None)
      .unwrap();
    assert!(
      u16_arr
        .extract::<Bytes>()
        .unwrap_err()
        .is_instance_of::<PyBufferError>(py)
    );
    assert!(
      u16_arr
        .extract::<BytesMut>()
        .unwrap_err()
        .is_instance_of::<PyBufferError>(py)
    );

    let strided_mv = py.eval(c"memoryview(b'abcdef')[::2]", None, None).unwrap();
    assert!(
      strided_mv
        .extract::<Bytes>()
        .unwrap_err()
        .is_instance_of::<PyBufferError>(py)
    );
    assert!(
      strided_mv
        .extract::<BytesMut>()
        .unwrap_err()
        .is_instance_of::<PyBufferError>(py)
    );
  });
}

#[test]
fn rust_wrapper_types_and_from_py_object_api() {
  with_py(|py| {
    // PyBytes
    let mut wb = PySharedBytes::from(Bytes::try_copy_from_slice(b"abcdef").unwrap());
    assert_eq!(wb.as_slice(), b"abcdef");
    assert_eq!(AsRef::<[u8]>::as_ref(&wb), b"abcdef");
    assert_eq!(AsRef::<Bytes>::as_ref(&wb).as_slice(), b"abcdef");
    assert_eq!(wb.as_inner().as_slice(), b"abcdef");
    wb.as_inner_mut().advance(2);
    assert_eq!(&*wb, b"cdef");
    let py_wb = Py::new(py, wb.clone()).unwrap();
    let extracted_wb: PySharedBytes = py_wb.bind(py).extract().unwrap();
    assert_eq!(extracted_wb, wb);
    let unwrapped_b: Bytes = extracted_wb.into_inner();
    assert_eq!(unwrapped_b.as_slice(), b"cdef");
    assert_eq!(Bytes::from(PySharedBytes::default()).as_slice(), b"");

    // PyBytesMut
    let mut wbm = PyBytesMut::from(BytesMut::try_copy_from_slice(b"hello").unwrap());
    assert_eq!(wbm.as_slice(), b"hello");
    wbm.as_mut_slice()[0] = b'H';
    assert_eq!(AsRef::<[u8]>::as_ref(&wbm), b"Hello");
    AsMut::<[u8]>::as_mut(&mut wbm)[4] = b'O';
    assert_eq!(AsRef::<BytesMut>::as_ref(&wbm).as_slice(), b"HellO");
    AsMut::<BytesMut>::as_mut(&mut wbm).truncate(4);
    assert_eq!(wbm.as_inner().as_slice(), b"Hell");
    wbm.as_inner_mut().try_put_u8(b'!').unwrap();
    assert_eq!(&*wbm, b"Hell!");
    let py_wbm = Py::new(py, wbm.clone()).unwrap();
    let extracted_wbm: PyBytesMut = py_wbm.bind(py).extract().unwrap();
    assert_eq!(extracted_wbm, wbm);
    assert_eq!(extracted_wbm.into_inner().as_slice(), b"Hell!");
    assert_eq!(BytesMut::from(PyBytesMut::default()).as_slice(), b"");

    // PyUtf8Bytes
    let mut wu = PySharedUtf8Bytes::from(Utf8Bytes::try_copy_from_str("rust-py").unwrap());
    assert_eq!(wu.as_str(), "rust-py");
    assert_eq!(wu.as_bytes(), b"rust-py");
    assert_eq!(AsRef::<str>::as_ref(&wu), "rust-py");
    assert_eq!(AsRef::<[u8]>::as_ref(&wu), b"rust-py");
    assert_eq!(AsRef::<Utf8Bytes>::as_ref(&wu).as_str(), "rust-py");
    assert_eq!(wu.as_inner().as_str(), "rust-py");
    wu.as_inner_mut().advance(5);
    assert_eq!(&*wu, "py");
    let py_wu = Py::new(py, wu.clone()).unwrap();
    let extracted_wu: PySharedUtf8Bytes = py_wu.bind(py).extract().unwrap();
    assert_eq!(extracted_wu, wu);
    assert_eq!(extracted_wu.into_inner().as_str(), "py");
    assert_eq!(Utf8Bytes::from(PySharedUtf8Bytes::default()).as_str(), "");

    // PyUtf8BytesMut
    let mut wum = PyUtf8BytesMut::from(Utf8BytesMut::try_copy_from_str("edit").unwrap());
    assert_eq!(wum.as_str(), "edit");
    assert_eq!(wum.as_bytes(), b"edit");
    wum.as_mut_str().make_ascii_uppercase();
    assert_eq!(AsRef::<str>::as_ref(&wum), "EDIT");
    assert_eq!(AsRef::<[u8]>::as_ref(&wum), b"EDIT");
    AsMut::<str>::as_mut(&mut wum).make_ascii_lowercase();
    assert_eq!(AsRef::<Utf8BytesMut>::as_ref(&wum).as_str(), "edit");
    AsMut::<Utf8BytesMut>::as_mut(&mut wum)
      .try_push('!')
      .unwrap();
    assert_eq!(wum.as_inner().as_str(), "edit!");
    wum.as_inner_mut().try_push('?').unwrap();
    assert_eq!(&*wum, "edit!?");
    let py_wum = Py::new(py, wum.clone()).unwrap();
    let extracted_wum: PyUtf8BytesMut = py_wum.bind(py).extract().unwrap();
    assert_eq!(extracted_wum, wum);
    assert_eq!(extracted_wum.into_inner().as_str(), "edit!?");
    assert_eq!(Utf8BytesMut::from(PyUtf8BytesMut::default()).as_str(), "");
  });
}

#[test]
fn bounded_handle_budgets_and_no_atomic_limits() {
  with_py(|py| {
    // 1-word handles (`BytesN<WORD>` holds `WORD - 1` inline bytes on both 32-bit and 64-bit)
    let fit_bytes = &b"1234567"[..WORD - 1];
    let over_bytes = &b"12345678"[..WORD];
    let fit_text = &"1234567"[..WORD - 1];
    let over_text = &"12345678"[..WORD];

    let ok_small = RawPyBytes::new(py, fit_bytes);
    let small_b: BytesN<WORD> = ok_small.extract().unwrap();
    assert_eq!(small_b.as_slice(), fit_bytes);
    let small_bm: BytesMutN<WORD> = ok_small.extract().unwrap();
    assert_eq!(small_bm.as_slice(), fit_bytes);

    let too_big_word = RawPyBytes::new(py, over_bytes);
    assert!(
      too_big_word
        .extract::<BytesN<WORD>>()
        .unwrap_err()
        .is_instance_of::<PyBufferError>(py)
    );
    assert!(
      too_big_word
        .extract::<BytesMutN<WORD>>()
        .unwrap_err()
        .is_instance_of::<PyBufferError>(py)
    );

    let small_str = PyString::new(py, fit_text);
    let small_u: Utf8BytesN<WORD> = small_str.extract().unwrap();
    assert_eq!(small_u.as_str(), fit_text);
    let small_um: Utf8BytesMutN<WORD> = small_str.extract().unwrap();
    assert_eq!(small_um.as_str(), fit_text);

    let big_str = PyString::new(py, over_text);
    assert!(
      big_str
        .extract::<Utf8BytesN<WORD>>()
        .unwrap_err()
        .is_instance_of::<PyBufferError>(py)
    );
    assert!(
      big_str
        .extract::<Utf8BytesMutN<WORD>>()
        .unwrap_err()
        .is_instance_of::<PyBufferError>(py)
    );

    #[cfg(not(packvec_atomic))]
    {
      let over_inline = std::vec![b'a'; Bytes::INLINE_CAPACITY + 1];
      let py_over = RawPyBytes::new(py, &over_inline);
      assert!(
        py_over
          .extract::<Bytes>()
          .unwrap_err()
          .is_instance_of::<PyBufferError>(py)
      );

      let str_over = std::string::String::from_utf8(over_inline).unwrap();
      let py_str_over = PyString::new(py, &str_over);
      assert!(
        py_str_over
          .extract::<Utf8Bytes>()
          .unwrap_err()
          .is_instance_of::<PyBufferError>(py)
      );

      let zero_inline = RawPyBytes::new(py, b"a");
      assert!(
        zero_inline
          .extract::<Vec<u8, U0>>()
          .unwrap_err()
          .is_instance_of::<PyBufferError>(py)
      );
      let zero_str = PyString::new(py, "a");
      assert!(
        zero_str
          .extract::<Utf8Vec<U0>>()
          .unwrap_err()
          .is_instance_of::<PyBufferError>(py)
      );
    }

    #[cfg(any(feature = "std", feature = "alloc"))]
    {
      // Growable BytesMut / Utf8BytesMut succeed past INLINE_CAPACITY even under packvec_no_atomic
      let over_inline = std::vec![b'z'; BytesMut::INLINE_CAPACITY + 37];
      let py_over = PyByteArray::new(py, &over_inline);
      let bm: BytesMut = py_over.extract().unwrap();
      assert_eq!(bm.as_slice(), over_inline.as_slice());

      let str_over = std::string::String::from_utf8(over_inline.clone()).unwrap();
      let py_str_over = PyString::new(py, &str_over);
      let um: Utf8BytesMut = py_str_over.extract().unwrap();
      assert_eq!(um.as_str(), str_over.as_str());

      // `BytesMut` and `Utf8BytesMut` export no buffer, as in smol-bytes: `bytes(x)` copies, even
      // under packvec_no_atomic, and a failed freeze() preserves self.inner intact.
      let py_bm_heap = Py::new(py, PyBytesMut::new(bm)).unwrap();
      let no_export = PyBuffer::<u8>::get(py_bm_heap.bind(py)).unwrap_err();
      assert!(no_export.is_instance_of::<PyTypeError>(py));
      let bm_copy = py_bm_heap.bind(py).call_method0("__bytes__").unwrap();
      assert_eq!(
        bm_copy.cast::<RawPyBytes>().unwrap().as_bytes(),
        over_inline.as_slice()
      );

      let py_um_heap = Py::new(py, PyUtf8BytesMut::new(um)).unwrap();
      let no_export = PyBuffer::<u8>::get(py_um_heap.bind(py)).unwrap_err();
      assert!(no_export.is_instance_of::<PyTypeError>(py));
      let um_copy = py_um_heap.bind(py).call_method0("__bytes__").unwrap();
      assert_eq!(
        um_copy.cast::<RawPyBytes>().unwrap().as_bytes(),
        str_over.as_bytes()
      );

      #[cfg(not(packvec_atomic))]
      {
        let freeze_bm_err = py_bm_heap.bind(py).call_method0("freeze").unwrap_err();
        assert!(freeze_bm_err.is_instance_of::<PyBufferError>(py));
        assert_eq!(py_bm_heap.borrow(py).as_slice(), over_inline.as_slice());

        let freeze_um_err = py_um_heap.bind(py).call_method0("freeze").unwrap_err();
        assert!(freeze_um_err.is_instance_of::<PyBufferError>(py));
        assert_eq!(py_um_heap.borrow(py).as_str(), str_over.as_str());
      }
    }
  });
}

#[cfg(packvec_atomic)]
#[test]
fn zero_copy_pybytes_and_pystring_via_from_owner_and_cross_thread_drop() {
  with_py(|py| {
    // A short `bytes` is copied inline, as the crate copies a short frame, and keeps no object.
    let short = RawPyBytes::new(py, b"short");
    let short_ptr = short.as_bytes().as_ptr();
    let short_extracted: Bytes = short.extract().unwrap();
    assert_eq!(short_extracted.as_slice(), b"short");
    assert_ne!(short_extracted.as_slice().as_ptr(), short_ptr);
    assert!(short_extracted.is_unique());
    assert!(Bytes::from(&short).is_unique());
    let short_wide: BytesN<64> = short.extract().unwrap();
    assert!(short_wide.is_unique());
    // The zero budget has no inline room, so it adopts even a short value.
    let short_zero: Vec<u8, U0> = short.extract().unwrap();
    assert_eq!(short_zero.as_slice().as_ptr(), short_ptr);

    // A longer one is adopted without copying on 3+-word handles.
    {
      let payload = &[b'Q'; 4096][..];
      let py_bytes = RawPyBytes::new(py, payload);
      let expected_ptr = py_bytes.as_bytes().as_ptr();

      let extracted: Bytes = py_bytes.extract().unwrap();
      assert_eq!(extracted.as_slice().as_ptr(), expected_ptr);
      assert!(!extracted.is_unique());

      let from_bound = Bytes::from(&py_bytes);
      assert_eq!(from_bound.as_slice().as_ptr(), expected_ptr);

      let wide: BytesN<64> = py_bytes.extract().unwrap();
      assert_eq!(wide.as_slice().as_ptr(), expected_ptr);

      let zero_budget: Vec<u8, U0> = py_bytes.extract().unwrap();
      assert_eq!(zero_budget.as_slice().as_ptr(), expected_ptr);

      let sub = extracted.slice(1..payload.len() - 1);
      assert_eq!(sub.as_slice().as_ptr(), unsafe { expected_ptr.add(1) });

      // Drop Python Bound handle first, then read and drop Bytes on a separate OS thread
      // while detached from the GIL.
      drop(py_bytes);
      drop(from_bound);
      drop(wide);
      drop(zero_budget);
      let expected_vec = payload.to_vec();
      py.detach(|| {
        let joined = std::thread::spawn(move || {
          assert_eq!(extracted.as_slice(), expected_vec.as_slice());
          assert_eq!(sub.as_slice(), &expected_vec[1..expected_vec.len() - 1]);
          drop(sub);
          drop(extracted);
        })
        .join();
        assert!(joined.is_ok());
      });
    }

    // Zero-copy Utf8Bytes from PyBytes (TryFrom) and PyString (FromPyObject)
    let utf8_py_bytes =
      RawPyBytes::new(py, "héllo 🦀 zero-copy past the inline capacity".as_bytes());
    let expected_b_ptr = utf8_py_bytes.as_bytes().as_ptr();
    let utf8_from_b = Utf8Bytes::try_from(utf8_py_bytes).unwrap();
    assert_eq!(utf8_from_b.as_bytes().as_ptr(), expected_b_ptr);
    assert_eq!(
      utf8_from_b.as_str(),
      "héllo 🦀 zero-copy past the inline capacity"
    );

    let py_str = PyString::new(py, "ascii_zero_copy_pystring_payload_1234567890");
    let expected_s_ptr = py_str.to_str().unwrap().as_ptr();
    let utf8_from_s: Utf8Bytes = py_str.extract().unwrap();
    assert_eq!(utf8_from_s.as_str().as_ptr(), expected_s_ptr);
    let utf8_u0: Utf8Vec<U0> = py_str.extract().unwrap();
    assert_eq!(utf8_u0.as_str().as_ptr(), expected_s_ptr);

    drop(py_str);
    py.detach(|| {
      std::thread::spawn(move || {
        assert_eq!(
          utf8_from_s.as_str(),
          "ascii_zero_copy_pystring_payload_1234567890"
        );
        drop(utf8_u0);
        drop(utf8_from_s);
        drop(utf8_from_b);
      })
      .join()
      .unwrap();
    });
  });
}

#[test]
fn utf8_validation_and_surrogate_rejection() {
  with_py(|py| {
    let text = "🦀 café!";
    let py_str = PyString::new(py, text);

    let u: Utf8Bytes = py_str.extract().unwrap();
    assert_eq!(u.as_str(), text);
    let u_try = Utf8Bytes::try_from(&py_str).unwrap();
    assert_eq!(u_try.as_str(), text);

    let um: Utf8BytesMut = py_str.extract().unwrap();
    assert_eq!(um.as_str(), text);
    let um_try = Utf8BytesMut::try_from(&py_str).unwrap();
    assert_eq!(um_try.as_str(), text);

    assert_eq!(u.into_pyobject(py).unwrap().to_str().unwrap(), text);
    assert_eq!(um.into_pyobject(py).unwrap().to_str().unwrap(), text);

    // Non-str objects rejected by FromPyObject on Utf8Bytes / Utf8BytesMut
    let raw_b = RawPyBytes::new(py, b"hello");
    assert!(
      raw_b
        .extract::<Utf8Bytes>()
        .unwrap_err()
        .is_instance_of::<PyTypeError>(py)
    );
    assert!(
      raw_b
        .extract::<Utf8BytesMut>()
        .unwrap_err()
        .is_instance_of::<PyTypeError>(py)
    );

    // Lone surrogates in Python str raise UnicodeEncodeError
    let surrogate = py.eval(cr#"'\ud800'"#, None, None).unwrap();
    assert!(
      surrogate
        .extract::<Utf8Bytes>()
        .unwrap_err()
        .is_instance_of::<PyUnicodeEncodeError>(py)
    );
    assert!(
      surrogate
        .extract::<Utf8BytesMut>()
        .unwrap_err()
        .is_instance_of::<PyUnicodeEncodeError>(py)
    );

    // Invalid UTF-8 bytes in TryFrom<&Bound<PyByteArray>> and TryFrom<&Bound<PySharedBytes>>
    let bad = b"ok\xff\xfeend";
    let bad_py_bytes = RawPyBytes::new(py, bad);
    let bad_py_ba = PyByteArray::new(py, bad);

    let err_um_b = Utf8BytesMut::try_from(&bad_py_bytes).unwrap_err();
    assert!(err_um_b.is_instance_of::<PyUnicodeDecodeError>(py));

    let err_u_ba = Utf8Bytes::try_from(&bad_py_ba).unwrap_err();
    assert!(err_u_ba.is_instance_of::<PyUnicodeDecodeError>(py));

    let err_um_ba = Utf8BytesMut::try_from(&bad_py_ba).unwrap_err();
    assert!(err_um_ba.is_instance_of::<PyUnicodeDecodeError>(py));

    #[cfg(packvec_atomic)]
    {
      // A long value is adopted, so the error hands back a handle on the same object.
      let long_bad = [&b"ok\xff\xfe"[..], &[b'e'; 64][..]].concat();
      let long_bad_py = RawPyBytes::new(py, &long_bad);
      let expected_ptr = long_bad_py.as_bytes().as_ptr();
      let from_utf8_err = Utf8Bytes::try_from(long_bad_py).unwrap_err();
      assert_eq!(from_utf8_err.utf8_error().valid_up_to(), 2);
      let recovered = from_utf8_err.into_bytes();
      assert_eq!(recovered.as_slice().as_ptr(), expected_ptr);
      assert_eq!(recovered.as_slice(), long_bad.as_slice());

      // A short one is copied inline, so the error hands back the copy.
      let short_err = Utf8Bytes::try_from(bad_py_bytes.clone()).unwrap_err();
      assert_eq!(short_err.utf8_error().valid_up_to(), 2);
      assert_eq!(short_err.into_bytes().as_slice(), bad);
    }
  });
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn memory_error_preflight_guards_hostile_sizes() {
  with_py(|py| {
    let m = setup_test_module(py, "packvec_oom_mod");
    let locals = m.dict();
    locals.set_item("HUGE", isize::MAX as usize).unwrap();

    py.run(
      c"
for expr in [
    lambda: BytesMut.with_capacity(HUGE),
    lambda: BytesMut.zeroed(HUGE),
    lambda: Utf8BytesMut.with_capacity(HUGE),
]:
    try:
        expr()
        raise AssertionError('expected MemoryError')
    except MemoryError:
        pass

bm = BytesMut.from_bytes(b'abc')
for mut_op in [
    lambda: bm.reserve(HUGE),
    lambda: bm.resize(HUGE, 0),
    lambda: bm.put_bytes(0, HUGE - 3),
]:
    try:
        mut_op()
        raise AssertionError('expected MemoryError')
    except MemoryError:
        assert bytes(bm) == b'abc'

# Past `remaining_mut()`, a stated limit, a put is refused before it allocates.
try:
    bm.put_bytes(0, HUGE)
    raise AssertionError('expected BufferError')
except BufferError:
    assert bytes(bm) == b'abc'

um = Utf8BytesMut.from_str('abc')
try:
    um.reserve(HUGE)
    raise AssertionError('expected MemoryError')
except MemoryError:
    assert str(um) == 'abc'
",
      Some(&locals),
      Some(&locals),
    )
    .unwrap();
  });
}

// ctypes writes a byte array's format with a byte order, `<B`, `<b` or `<c` on a little-endian
// host, which a byte has no use for: each array copies every byte value, as a constructor's input
// and as `put_slice`'s.
#[test]
fn ctypes_byte_arrays_copy_every_byte_value() {
  with_py(|py| {
    let m = setup_test_module(py, "packvec_ctypes_mod");
    let locals = m.dict();
    py.run(
      cr#"
import ctypes
values = b'\x00\x80\xff'
arrays = [
    (ctypes.c_ubyte * 3)(0x00, 0x80, 0xff),
    (ctypes.c_byte * 3)(0, -128, -1),
    (ctypes.c_char * 3)(b'\x00', b'\x80', b'\xff'),
]
for array in arrays:
    form = memoryview(array).format
    assert bytes(Bytes.from_bytes(array)) == values, form
    assert bytes(BytesMut.from_bytes(array)) == values, form
    buf = BytesMut.from_bytes(b'')
    buf.put_slice(array)
    assert bytes(buf) == values, form
"#,
      Some(&locals),
      Some(&locals),
    )
    .unwrap();
  });
}

// `unsplit` appends a copy of `other`, which keeps its contents. Passing the receiver itself is
// refused by PyO3's borrow rules, and the refused call leaves the receiver as it was.
#[test]
fn unsplit_keeps_both_buffers_and_a_refused_one_changes_nothing() {
  with_py(|py| {
    let m = setup_test_module(py, "packvec_unsplit_mod");
    let locals = m.dict();
    py.run(
      c"
for make, read in (
    (lambda: BytesMut.from_bytes(b'abc'), bytes),
    (lambda: Utf8BytesMut.from_str('abc'), str),
):
    buf = make()
    try:
        buf.unsplit(buf)
        raise AssertionError('expected RuntimeError')
    except RuntimeError:
        pass
    assert read(buf) == read(make())
    other = make()
    buf.unsplit(other)
    assert read(other) == read(make())
    assert read(buf) == read(make()) * 2
",
      Some(&locals),
      Some(&locals),
    )
    .unwrap();
  });
}

// A second registration keeps the canonical module of the first, so an instance made through
// the second module's classes unpickles with only the canonical module importable. Other tests
// register in parallel, so the canonical module is whichever registered first, and it is read.
#[test]
fn a_second_registration_keeps_the_canonical_pickle_module() {
  with_py(|py| {
    let modules = || -> std::vec::Vec<String> {
      [
        py.get_type::<PySharedBytes>(),
        py.get_type::<PyBytesMut>(),
        py.get_type::<PySharedUtf8Bytes>(),
        py.get_type::<PyUtf8BytesMut>(),
      ]
      .iter()
      .map(|class| class.getattr("__module__").unwrap().extract().unwrap())
      .collect()
    };
    setup_test_module(py, "packvec_pickle_first");
    let canonical = modules();
    let second = setup_test_module(py, "packvec_pickle_second");
    assert_eq!(modules(), canonical);

    let locals = second.dict();
    py.run(
      c"
import pickle, sys
values = [
    Bytes.from_bytes(b'abc'),
    BytesMut.from_bytes(b'def'),
    Utf8Bytes.from_str('ghi'),
    Utf8BytesMut.from_str('jkl'),
]
blobs = [pickle.dumps(value) for value in values]
del sys.modules['packvec_pickle_second']
for value, blob in zip(values, blobs):
    restored = pickle.loads(blob)
    assert type(restored) is type(value)
    assert bytes(restored) == bytes(value)
",
      Some(&locals),
      Some(&locals),
    )
    .unwrap();
  });
}

#[test]
fn pep3118_buffer_protocol_zero_copy_and_mutation_safety() {
  with_py(|py| {
    // Inline `Bytes` and `Utf8Bytes` buffer protocol + mutation/drop safety while view is open
    let py_b = Py::new(
      py,
      PySharedBytes::new(Bytes::try_copy_from_slice(b"inline-view").unwrap()),
    )
    .unwrap();
    let buf = PyBuffer::<u8>::get(py_b.bind(py)).unwrap();
    assert!(buf.readonly());
    assert_eq!(buf.dimensions(), 1);
    assert!(buf.is_c_contiguous());
    assert_eq!(buf.to_vec(py).unwrap(), b"inline-view");

    // Mutate and drop `py_b` while `buf` is still alive
    py_b.borrow_mut(py).as_inner_mut().advance(7);
    assert_eq!(py_b.borrow(py).as_slice(), b"view");
    drop(py_b);
    assert_eq!(buf.to_vec(py).unwrap(), b"inline-view");
    drop(buf);

    // Writable buffer request (`PyBUF_WRITABLE`) must fail with BufferError without leaking
    let ro_obj = Py::new(
      py,
      PySharedBytes::new(Bytes::try_copy_from_slice(b"readonly").unwrap()),
    )
    .unwrap();
    let mut raw_view = ffi::Py_buffer::new();
    // SAFETY: `ro_obj` is a valid Python object and `raw_view` is stack-allocated for GetBuffer.
    let rc =
      unsafe { ffi::PyObject_GetBuffer(ro_obj.as_ptr(), &raw mut raw_view, ffi::PyBUF_WRITABLE) };
    assert_eq!(rc, -1);
    let err = PyErr::fetch(py);
    assert!(err.is_instance_of::<PyBufferError>(py));

    // The immutable classes' views outlive a later `clear`, and the mutable classes export no
    // buffer, as in smol-bytes.
    let m = setup_test_module(py, "packvec_buf_mod");
    let locals = m.dict();
    py.run(
      cr#"
b = Bytes(b'alpha-beta')
mv_b = memoryview(b)
assert mv_b.readonly
assert mv_b.ndim == 1
assert mv_b.format == 'B'
assert bytes(mv_b) == b'alpha-beta'
b.clear()
assert bytes(b) == b''
assert bytes(mv_b) == b'alpha-beta'
mv_b.release()

u = Utf8Bytes('caf\xe9')
mv_u = memoryview(u)
assert mv_u.readonly
assert bytes(mv_u) == 'caf\xe9'.encode('utf-8')
u.clear()
assert str(u) == ''
assert bytes(mv_u) == 'caf\xe9'.encode('utf-8')
mv_u.release()

bm = BytesMut(b'12345')
try:
    memoryview(bm)
    raise AssertionError('expected TypeError')
except TypeError:
    pass
assert bytes(bm) == b'12345'

um = Utf8BytesMut('hello')
try:
    memoryview(um)
    raise AssertionError('expected TypeError')
except TypeError:
    pass
assert bytes(um) == b'hello'
"#,
      Some(&locals),
      Some(&locals),
    )
    .unwrap();

    #[cfg(packvec_atomic)]
    {
      // Verify zero-copy pointer identity on external `Bytes` and `Utf8Bytes` buffer exports
      let backing = RawPyBytes::new(py, &[b'Z'; 512]);
      let expected_ptr = backing.as_bytes().as_ptr();
      let wrapped = Py::new(py, PySharedBytes::new(Bytes::from(&backing))).unwrap();
      let view = PyBuffer::<u8>::get(wrapped.bind(py)).unwrap();
      assert_eq!(view.buf_ptr().cast_const().cast::<u8>(), expected_ptr);
      drop(view);

      let utf8_backing = RawPyBytes::new(
        py,
        "external-utf8-zero-copy-buffer-protocol-test".as_bytes(),
      );
      let expected_u_ptr = utf8_backing.as_bytes().as_ptr();
      let wrapped_u = Py::new(
        py,
        PySharedUtf8Bytes::new(Utf8Bytes::try_from(utf8_backing).unwrap()),
      )
      .unwrap();
      let view_u = PyBuffer::<u8>::get(wrapped_u.bind(py)).unwrap();
      assert_eq!(view_u.buf_ptr().cast_const().cast::<u8>(), expected_u_ptr);
      drop(view_u);
    }
  });
}

#[test]
fn failed_buffer_requests_leave_view_obj_null() {
  with_py(|py| {
    // A failing `bf_getbuffer` must leave `view->obj` null, and a consumer's `Py_buffer` may hold
    // anything there before the call. Each view starts with a non-null `obj`, which a slot that
    // did not clear it would leave behind.
    let shared = Py::new(
      py,
      PySharedBytes::new(Bytes::try_copy_from_slice(b"read-only").unwrap()),
    )
    .unwrap()
    .into_any();
    let utf8 = Py::new(py, PySharedUtf8Bytes::new(Utf8Bytes::from("read-only")))
      .unwrap()
      .into_any();
    for object in [&shared, &utf8] {
      // A writable request against a read-only export.
      let mut view = ffi::Py_buffer::new();
      view.obj = object.as_ptr();
      // SAFETY: `object` is alive, and `view` is a `Py_buffer` on this stack, released by nobody
      // after the request fails.
      let rc =
        unsafe { ffi::PyObject_GetBuffer(object.as_ptr(), &raw mut view, ffi::PyBUF_WRITABLE) };
      assert_eq!(rc, -1);
      assert!(PyErr::fetch(py).is_instance_of::<PyBufferError>(py));
      assert!(view.obj.is_null());
    }

    // A request while the object is mutably borrowed fails as `BufferError`, with `obj` null.
    let busy = Py::new(
      py,
      PySharedBytes::new(Bytes::try_copy_from_slice(b"busy").unwrap()),
    )
    .unwrap();
    let guard = busy.borrow_mut(py);
    let mut view = ffi::Py_buffer::new();
    view.obj = busy.as_ptr();
    // SAFETY: as above.
    let rc = unsafe { ffi::PyObject_GetBuffer(busy.as_ptr(), &raw mut view, ffi::PyBUF_SIMPLE) };
    assert_eq!(rc, -1);
    assert!(PyErr::fetch(py).is_instance_of::<PyBufferError>(py));
    assert!(view.obj.is_null());
    drop(guard);

    let busy = Py::new(py, PySharedUtf8Bytes::new(Utf8Bytes::from("busy"))).unwrap();
    let guard = busy.borrow_mut(py);
    let mut view = ffi::Py_buffer::new();
    view.obj = busy.as_ptr();
    // SAFETY: as above.
    let rc = unsafe { ffi::PyObject_GetBuffer(busy.as_ptr(), &raw mut view, ffi::PyBUF_SIMPLE) };
    assert_eq!(rc, -1);
    assert!(PyErr::fetch(py).is_instance_of::<PyBufferError>(py));
    assert!(view.obj.is_null());
    drop(guard);

    // Once the borrow ends, the same request succeeds and fills `obj`.
    let mut view = ffi::Py_buffer::new();
    // SAFETY: as above; the view is released below.
    let rc = unsafe { ffi::PyObject_GetBuffer(busy.as_ptr(), &raw mut view, ffi::PyBUF_SIMPLE) };
    assert_eq!(rc, 0);
    assert!(!view.obj.is_null());
    // SAFETY: `view` was filled by the successful request above and is released once.
    unsafe { ffi::PyBuffer_Release(&raw mut view) };
  });
}

/// Taking a handle from a `Bytes` or `Utf8Bytes` object shares the object's own handle at the
/// default budget and copies at any other, so a value that crosses back and forth nests no owner.
#[cfg(packvec_atomic)]
#[test]
fn wrapper_objects_share_at_the_default_budget_and_copy_at_others() {
  with_py(|py| {
    let payload: std::vec::Vec<u8> = (0..=255).collect();
    let original = Bytes::from(payload.clone());
    let ptr = original.as_ptr();
    let mut object = Bound::new(py, PySharedBytes::new(original)).unwrap();

    let copied: BytesN<{ 8 * WORD }> = object.extract().unwrap();
    assert_ne!(copied.as_ptr(), ptr);
    assert_eq!(copied.as_slice(), &payload[..]);
    drop(copied);

    // Each turn takes the object's handle and wraps it in a new object. A turn that nested would
    // put an owner under the handle, and the handle would stay shared after every object is gone.
    for _ in 0..1000 {
      let shared: Bytes = object.extract().unwrap();
      assert_eq!(shared.as_ptr(), ptr);
      object = Bound::new(py, PySharedBytes::new(shared)).unwrap();
    }
    let last: Bytes = object.extract().unwrap();
    drop(object);
    assert_eq!(last.as_ptr(), ptr);
    assert!(last.is_unique());

    let text = "packvec, é and 🦀 ".repeat(16);
    let original = Utf8Bytes::from(text.clone());
    let ptr = original.as_ptr();
    let mut object = Bound::new(py, PySharedUtf8Bytes::new(original)).unwrap();

    let copied: Utf8BytesN<{ 8 * WORD }> = object.extract().unwrap();
    assert_ne!(copied.as_ptr(), ptr);
    assert_eq!(copied.as_str(), text);
    drop(copied);

    for _ in 0..1000 {
      let shared: Utf8Bytes = object.extract().unwrap();
      assert_eq!(shared.as_ptr(), ptr);
      object = Bound::new(py, PySharedUtf8Bytes::new(shared)).unwrap();
    }
    let last: Utf8Bytes = object.extract().unwrap();
    drop(object);
    assert_eq!(last.as_ptr(), ptr);
    assert!(last.as_inner().is_unique());
  });
}

#[pyfunction]
fn roundtrip_rust_handles(
  b: Bytes,
  mut bm: BytesMut,
  u: Utf8Bytes,
  mut um: Utf8BytesMut,
) -> PyResult<(Bytes, BytesMut, Utf8Bytes, Utf8BytesMut)> {
  bm.try_put_u8(b'!').map_err(PyErr::from)?;
  um.try_push('!').map_err(PyErr::from)?;
  Ok((b, bm, u, um))
}

#[test]
fn pyfunction_and_wrapper_classes_full_suite() {
  with_py(|py| {
    let m = setup_test_module(py, "packvec_suite_mod");
    m.add_function(wrap_pyfunction!(roundtrip_rust_handles, &m).unwrap())
      .unwrap();
    let locals = m.dict();

    py.run(
      cr#"
import copy
import pickle

# 1. #[pyfunction] direct FromPyObject / IntoPyObject roundtrip
rb, rbm, ru, rum = roundtrip_rust_handles(b'raw', bytearray(b'mut'), 'txt', 'mtxt')
assert isinstance(rb, bytes) and rb == b'raw'
assert isinstance(rbm, bytearray) and rbm == bytearray(b'mut!')
assert isinstance(ru, str) and ru == 'txt'
assert isinstance(rum, str) and rum == 'mtxt!'

# Also accepts wrapper instances in FromPyObject!
rb2, rbm2, ru2, rum2 = roundtrip_rust_handles(
    Bytes(b'w'), BytesMut(b'wm'), Utf8Bytes('wu'), Utf8BytesMut('wum')
)
assert rb2 == b'w' and rbm2 == bytearray(b'wm!') and ru2 == 'wu' and rum2 == 'wum!'

# 2. Bytes wrapper indexing, slicing, comparisons, copy, pickle, Buf getters
b = Bytes.from_bytes(b'abcdefgh')
assert len(b) == 8 and bool(b) and not bool(Bytes())
assert b[0] == ord('a') and b[-1] == ord('h')
assert b[1:5] == b'bcde'
assert b[::-2] == b'hfdb'
assert b'cd' in b and ord('a') in b and b'zz' not in b
assert list(b) == list(b'abcdefgh')
assert b == b'abcdefgh' and b == bytearray(b'abcdefgh') and b == BytesMut(b'abcdefgh')
assert b < b'z' and b != 123
assert bytes(copy.copy(b)) == b'abcdefgh'
assert bytes(copy.deepcopy(b)) == b'abcdefgh'
assert bytes(pickle.loads(pickle.dumps(b))) == b'abcdefgh'
assert b.decode_utf8() == 'abcdefgh'

head = b.split_to(3)
assert bytes(head) == b'abc' and bytes(b) == b'defgh'
tail = b.split_off(2)
assert bytes(b) == b'de' and bytes(tail) == b'fgh'
assert bytes(tail.slice(1, 3)) == b'gh'
mut_from_b = tail.to_mutable()
assert isinstance(mut_from_b, BytesMut) and bytes(mut_from_b) == b'fgh'
# `to_mutable` copies, as in smol-bytes, and leaves its source as it was.
assert bytes(tail) == b'fgh'
mut_from_b.clear()
assert bytes(tail) == b'fgh'

# A `repr` names the class around the bytes in the `b"..."` form.
assert repr(Bytes(b'hi\n')) == 'Bytes(b"hi\\n")'
assert repr(BytesMut(b'\x00"')) == 'BytesMut(b"\\0\\"")'

# Bad UTF-8 decode raises UnicodeDecodeError
bad_b = Bytes(b'\xff\xfe')
try:
    bad_b.decode_utf8()
    raise AssertionError('expected UnicodeDecodeError')
except UnicodeDecodeError:
    pass

# 3. BytesMut indexing, slice assignment, self-assignment, Buf/BufMut, freeze
bm = BytesMut.from_bytes(b'abcdef')
bm[0] = ord('A')
bm[-1] = ord('F')
assert bytes(bm) == b'AbcdeF'
bm[1:4] = b'BCD'
assert bytes(bm) == b'ABCDeF'

# Self-assignment (unit step and negative step!)
bm[:] = bm
assert bytes(bm) == b'ABCDeF'
bm[::-1] = bm
assert bytes(bm) == b'FeDCBA'

# Extended-step slice assignment, unbounded iterables, and size mismatch error
bm[::2] = b'xyz'
assert bytes(bm) == b'xeyCzA'
try:
    bm[0:2] = b'too-long'
    raise AssertionError('expected ValueError')
except ValueError:
    pass
try:
    bm[0:2] = bm
    raise AssertionError('expected ValueError')
except ValueError:
    pass
import itertools, sys
try:
    bm[0:2] = itertools.repeat(1)
    raise AssertionError('expected ValueError')
except ValueError:
    pass
if sys.version_info >= (3, 12):
    class ChangingExporter:
        def __init__(self):
            self.calls = 0
        def __buffer__(self, flags):
            self.calls += 1
            if self.calls == 1:
                return memoryview(b'xe\x00\x00').cast('H')[::2]
            return memoryview(b'Z' * 1024)
    exp = ChangingExporter()
    bm[0:2] = exp
    assert exp.calls == 1
assert bytes(bm) == b'xeyCzA'

assert bytes(pickle.loads(pickle.dumps(bm))) == b'xeyCzA'
assert bytes(copy.copy(bm)) == b'xeyCzA'

# BufMut & Buf binary wire roundtrip (<= 11 bytes so 32-bit/64-bit core-only inline budgets fit!)
wire = BytesMut()
wire.put_u8(0x12)
wire.put_i8(-5)
wire.put_u16(0x3456)
wire.put_u16_le(0x789a)
wire.put_uint(0xabcdef, 3)
assert len(wire) == 9

frozen = wire.freeze()
assert isinstance(frozen, Bytes)
assert frozen.get_u8() == 0x12
assert frozen.get_i8() == -5
assert frozen.get_u16() == 0x3456
assert frozen.get_u16_le() == 0x789a
assert frozen.get_uint(3) == 0xabcdef
assert frozen.remaining() == 0

wire2 = BytesMut()
wire2.put_i32(-1234567)
assert wire2.freeze().get_i32() == -1234567

try:
    frozen.get_u8()
    raise AssertionError('expected BufferError')
except BufferError:
    pass

# 4. Utf8Bytes & Utf8BytesMut character indexing, lossy decode, boundary-checked Buf reads
u = Utf8Bytes.from_str('a\xe9\U0001f980z')
assert len(u) == 4 and u.char_len() == 4 and u.byte_len() == 8
assert u[0] == 'a' and u[1] == '\xe9' and u[2] == '\U0001f980' and u[-1] == 'z'
assert u[1:3] == '\xe9\U0001f980'
assert u[::-1] == 'z\U0001f980\xe9a'
assert list(u) == ['a', '\xe9', '\U0001f980', 'z']
assert '\U0001f980' in u and 'x' not in u
assert u == 'a\xe9\U0001f980z' and u == Utf8BytesMut('a\xe9\U0001f980z')
assert str(pickle.loads(pickle.dumps(u))) == 'a\xe9\U0001f980z'
assert u.remaining_bytes() == 8
assert repr(Utf8Bytes('hi')) == 'Utf8Bytes("hi")'
assert repr(Utf8BytesMut('hi')) == 'Utf8BytesMut("hi")'
u_mut = u.to_mutable()
u_mut.push('!')
assert str(u) == 'a\xe9\U0001f980z' and str(u_mut) == 'a\xe9\U0001f980z!'

# Boundary-checked byte read on Utf8Bytes: 'a' is 1 byte, '\xe9' is 2 bytes -> get_u16(2 bytes)
# would land in the middle of '\xe9' (byte offset 2 of 'a\xc3\xa9...'), so it MUST raise ValueError
# and leave `u` completely unchanged!
try:
    u.get_u16()
    raise AssertionError('expected ValueError on mid-codepoint read')
except ValueError:
    assert str(u) == 'a\xe9\U0001f980z'

assert u.get_u8() == ord('a')
assert str(u) == '\xe9\U0001f980z'
assert u.pop() == 'z'
assert str(u) == '\xe9\U0001f980'

lossy_u = Utf8Bytes.from_bytes_lossy(b'hi\xff!')
assert str(lossy_u) == 'hi\ufffd!'
lossy_um = Utf8BytesMut.from_bytes_lossy(b'ok\xff')
assert str(lossy_um) == 'ok\ufffd'

try:
    Utf8Bytes.from_bytes(b'bad\xff')
    raise AssertionError('expected UnicodeDecodeError')
except UnicodeDecodeError:
    pass

try:
    Utf8BytesMut.from_bytes(b'bad\xff')
    raise AssertionError('expected UnicodeDecodeError')
except UnicodeDecodeError:
    pass

um = Utf8BytesMut.from_str('ac')
um.insert_chars(1, 'b')
um.push('!')
assert str(um) == 'abc!'
um.replace_range_chars(1, 3, '\xe9')
assert str(um) == 'a\xe9!'
assert list(um) == ['a', '\xe9', '!']
assert str(pickle.loads(pickle.dumps(um))) == 'a\xe9!'
head_um = um.split_to_chars(2)
assert str(head_um) == 'a\xe9' and str(um) == '!'
head_um.unsplit(um)
assert str(head_um) == 'a\xe9!'
frozen_u = head_um.freeze()
assert isinstance(frozen_u, Utf8Bytes) and str(frozen_u) == 'a\xe9!'
"#,
      Some(&locals),
      Some(&locals),
    )
    .unwrap();
  });
}

#[test]
fn error_to_pyerr_mappings() {
  with_py(|py| {
    assert!(PyErr::from(OutOfBounds::new(5, 3)).is_instance_of::<PyIndexError>(py));
    assert!(PyErr::from(RangeOutOfBounds::new(1, 5, 3)).is_instance_of::<PyIndexError>(py));
    assert!(PyErr::from(RangeOutOfBounds::new(4, 2, 5)).is_instance_of::<PyValueError>(py));
    assert!(PyErr::from(LengthMismatch::new(4, 2)).is_instance_of::<PyValueError>(py));

    let put_err = TryPutError::new(10, 4);
    assert!(PyErr::from(put_err).is_instance_of::<PyBufferError>(py));
    assert!(PyErr::from(TryReserveError::Bounded(put_err)).is_instance_of::<PyBufferError>(py));
    assert!(PyErr::from(TryReserveError::AllocError).is_instance_of::<PyMemoryError>(py));
    assert!(PyErr::from(TryReserveError::CapacityOverflow).is_instance_of::<PyMemoryError>(py));

    assert!(
      PyErr::from(ByteEditError::Range(RangeOutOfBounds::new(0, 9, 3)))
        .is_instance_of::<PyIndexError>(py)
    );
    assert!(
      PyErr::from(ByteEditError::Capacity(TryReserveError::AllocError))
        .is_instance_of::<PyMemoryError>(py)
    );

    let get_err = TryGetError {
      requested: 4,
      available: 1,
    };
    assert!(PyErr::from(get_err).is_instance_of::<PyBufferError>(py));
    assert!(PyErr::from(InvalidIntegerLength::new(9)).is_instance_of::<PyValueError>(py));
    assert!(
      PyErr::from(TryGetIntegerError::NotEnoughBytes(get_err)).is_instance_of::<PyBufferError>(py)
    );
    assert!(
      PyErr::from(TryGetIntegerError::InvalidLength(
        InvalidIntegerLength::new(9)
      ))
      .is_instance_of::<PyValueError>(py)
    );
    assert!(
      PyErr::from(TryPutIntegerError::NotEnoughSpace(put_err)).is_instance_of::<PyBufferError>(py)
    );
    assert!(
      PyErr::from(TryPutIntegerError::InvalidLength(
        InvalidIntegerLength::new(9)
      ))
      .is_instance_of::<PyValueError>(py)
    );
    assert!(
      PyErr::from(TryPutIntegerCheckedError::OutOfRange(
        IntegerOutOfRange::new(300, 0, 255, 1)
      ))
      .is_instance_of::<PyOverflowError>(py)
    );
    assert!(
      PyErr::from(TryCopyToBytesError::NotEnoughBytes(get_err)).is_instance_of::<PyBufferError>(py)
    );
    assert!(
      PyErr::from(TryCopyToBytesError::Capacity(put_err)).is_instance_of::<PyBufferError>(py)
    );

    let boundary = InvalidCharBoundary::new(1);
    assert!(PyErr::from(boundary).is_instance_of::<PyValueError>(py));
    assert!(
      PyErr::from(Utf8IndexError::InvalidCharBoundary(boundary)).is_instance_of::<PyValueError>(py)
    );
    assert!(
      PyErr::from(Utf8IndexError::IndexOutOfBounds(OutOfBounds::new(4, 2)))
        .is_instance_of::<PyIndexError>(py)
    );
    assert!(
      PyErr::from(Utf8EditError::Capacity(TryReserveError::AllocError))
        .is_instance_of::<PyMemoryError>(py)
    );
    assert!(
      PyErr::from(Utf8FormatError::Formatter(core::fmt::Error)).is_instance_of::<PyValueError>(py)
    );
    assert!(
      PyErr::from(Utf8FormatError::Capacity(TryReserveError::AllocError))
        .is_instance_of::<PyMemoryError>(py)
    );

    let invalid_bytes = Bytes::try_copy_from_slice(b"\xff").unwrap();
    let utf8_err = Utf8Bytes::from_utf8(invalid_bytes).unwrap_err();
    let raw_utf8_err = utf8_err.utf8_error();
    assert!(PyErr::from(utf8_err).is_instance_of::<PyUnicodeDecodeError>(py));
    assert!(
      PyErr::from(FromBytesError::InvalidUtf8(raw_utf8_err)).is_instance_of::<PyValueError>(py)
    );
    assert!(
      PyErr::from(FromBytesError::Capacity(TryReserveError::Bounded(put_err)))
        .is_instance_of::<PyBufferError>(py)
    );
  });
}

#[test]
fn put_bytes_and_numeric_putters_reserve_fallibly_on_full_buffer() {
  with_py(|py| {
    let mut inner = BytesMut::with_capacity(64);
    let cap = inner.capacity();
    inner.resize(cap, b'Z');
    assert_eq!(inner.len(), inner.capacity());

    let py_buf = Py::new(py, PyBytesMut::new(inner)).unwrap();
    let bound = py_buf.bind(py);

    // Requesting `isize::MAX - len` bytes fits within `remaining_mut()` (`isize::MAX - len`), so
    // on 64-bit targets it reaches `try_reserve` on the actual destination, fails allocation with
    // `MemoryError` rather than aborting, and leaves the receiver untouched.
    let max_rem = (isize::MAX as usize) - cap;
    #[cfg(target_pointer_width = "64")]
    {
      let oom_err = bound
        .call_method1("put_bytes", (0xAAu8, max_rem))
        .unwrap_err();
      assert!(oom_err.is_instance_of::<PyMemoryError>(py));
      assert_eq!(py_buf.borrow(py).as_slice(), vec![b'Z'; cap].as_slice());
    }

    // Requesting past `remaining_mut()` raises `BufferError` before attempting any reservation.
    let buf_err = bound
      .call_method1("put_bytes", (0xAAu8, max_rem + 1))
      .unwrap_err();
    assert!(buf_err.is_instance_of::<PyBufferError>(py));
    assert_eq!(py_buf.borrow(py).as_slice(), vec![b'Z'; cap].as_slice());

    // Invalid variable integer widths > 8 raise `ValueError` without reserving or mutating.
    for method in ["put_uint", "put_uint_le", "put_int", "put_int_le"] {
      let err = bound.call_method1(method, (1i64, 9usize)).unwrap_err();
      assert!(err.is_instance_of::<PyValueError>(py));
      assert_eq!(py_buf.borrow(py).as_slice(), vec![b'Z'; cap].as_slice());
    }

    // Appending via `put_bytes` and numeric putters when `len == capacity` grows cleanly.
    let fill_to_capacity = |obj: &Bound<'_, PyBytesMut>| {
      let current_cap = obj.borrow().as_inner().capacity();
      let current_len = obj.borrow().as_inner().len();
      if current_cap > current_len {
        obj
          .call_method1("put_bytes", (0u8, current_cap - current_len))
          .unwrap();
      }
      assert_eq!(
        obj.borrow().as_inner().len(),
        obj.borrow().as_inner().capacity()
      );
    };

    bound.call_method1("put_bytes", (0x11u8, 3usize)).unwrap();
    assert_eq!(&py_buf.borrow(py).as_slice()[cap..], &[0x11, 0x11, 0x11]);

    fill_to_capacity(bound);
    let before = py_buf.borrow(py).as_inner().len();
    bound.call_method1("put_u8", (0x12u8,)).unwrap();
    bound.call_method1("put_i8", (-2i8,)).unwrap();
    assert_eq!(&py_buf.borrow(py).as_slice()[before..], &[0x12, 0xFE]);

    fill_to_capacity(bound);
    let before = py_buf.borrow(py).as_inner().len();
    bound.call_method1("put_u16", (0x1234u16,)).unwrap();
    bound.call_method1("put_u16_le", (0x1234u16,)).unwrap();
    bound.call_method1("put_i16", (-2i16,)).unwrap();
    bound.call_method1("put_i16_le", (-2i16,)).unwrap();
    assert_eq!(
      &py_buf.borrow(py).as_slice()[before..],
      &[0x12, 0x34, 0x34, 0x12, 0xFF, 0xFE, 0xFE, 0xFF]
    );

    fill_to_capacity(bound);
    let before = py_buf.borrow(py).as_inner().len();
    bound.call_method1("put_u32", (0x0102_0304u32,)).unwrap();
    bound.call_method1("put_u32_le", (0x0102_0304u32,)).unwrap();
    bound.call_method1("put_i32", (-2i32,)).unwrap();
    bound.call_method1("put_i32_le", (-2i32,)).unwrap();
    bound.call_method1("put_f32", (1.5f32,)).unwrap();
    bound.call_method1("put_f32_le", (1.5f32,)).unwrap();
    assert_eq!(py_buf.borrow(py).as_inner().len() - before, 24);

    fill_to_capacity(bound);
    let before = py_buf.borrow(py).as_inner().len();
    bound
      .call_method1("put_u64", (0x0102_0304_0506_0708u64,))
      .unwrap();
    bound
      .call_method1("put_u64_le", (0x0102_0304_0506_0708u64,))
      .unwrap();
    bound.call_method1("put_i64", (-2i64,)).unwrap();
    bound.call_method1("put_i64_le", (-2i64,)).unwrap();
    bound.call_method1("put_f64", (2.25f64,)).unwrap();
    bound.call_method1("put_f64_le", (2.25f64,)).unwrap();
    assert_eq!(py_buf.borrow(py).as_inner().len() - before, 48);

    fill_to_capacity(bound);
    let before = py_buf.borrow(py).as_inner().len();
    bound.call_method1("put_u128", (1u128,)).unwrap();
    bound.call_method1("put_u128_le", (1u128,)).unwrap();
    bound.call_method1("put_i128", (-1i128,)).unwrap();
    bound.call_method1("put_i128_le", (-1i128,)).unwrap();
    assert_eq!(py_buf.borrow(py).as_inner().len() - before, 64);

    fill_to_capacity(bound);
    let before = py_buf.borrow(py).as_inner().len();
    bound
      .call_method1("put_uint", (0x0001_0203_u64, 3usize))
      .unwrap();
    bound
      .call_method1("put_uint_le", (0x0001_0203_u64, 3usize))
      .unwrap();
    bound.call_method1("put_int", (-2i64, 3usize)).unwrap();
    bound.call_method1("put_int_le", (-2i64, 3usize)).unwrap();
    assert_eq!(
      &py_buf.borrow(py).as_slice()[before..],
      &[
        0x01, 0x02, 0x03, 0x03, 0x02, 0x01, 0xFF, 0xFF, 0xFE, 0xFE, 0xFF, 0xFF
      ]
    );
  });
}

#[cfg(packvec_atomic)]
#[test]
fn python_bytes_and_str_subclasses_are_copied_and_do_not_form_uncollectable_cycles() {
  with_py(|py| {
    let module = setup_test_module(py, "_packvec_subclass_cycle_test");
    let locals = PyDict::new(py);
    locals.set_item("mod", &module).unwrap();

    py.run(
      cr#"
import gc
import weakref

class Marker:
    pass

freed = []

class SubBytes(bytes):
    def __del__(self):
        freed.append("bytes")

class SubStr(str):
    def __del__(self):
        freed.append("str")

sub_b = SubBytes(b"B" * 256)
sub_s = SubStr("S" * 256)

def check_cycle(make_obj, make_wrapper, label):
    before = len(freed)
    obj = make_obj()
    marker = Marker()
    obj.marker = marker
    marker.owner = obj
    obj.wrapper = make_wrapper(obj)
    ref = weakref.ref(marker)
    del obj, marker
    gc.collect()
    assert ref() is None, f"{label} cycle survived gc.collect()"
    assert len(freed) == before + 1, f"{label} finalizer did not run"

check_cycle(lambda: SubBytes(b"X" * 256), mod.Bytes, "SubBytes Bytes()")
check_cycle(lambda: SubBytes(b"Y" * 256), mod.Bytes.from_bytes, "SubBytes Bytes.from_bytes()")
check_cycle(lambda: SubBytes(b"Z" * 256), mod.Utf8Bytes.from_bytes, "SubBytes Utf8Bytes.from_bytes()")
check_cycle(lambda: SubStr("W" * 256), mod.Utf8Bytes, "SubStr Utf8Bytes()")
check_cycle(lambda: SubStr("V" * 256), mod.Utf8Bytes.from_str, "SubStr Utf8Bytes.from_str()")
"#,
      Some(&locals),
      Some(&locals),
    )
    .unwrap();

    let sub_b_any = locals.get_item("sub_b").unwrap().unwrap();
    let sub_b = sub_b_any.cast::<RawPyBytes>().unwrap();
    let sub_b_ptr = sub_b.as_bytes().as_ptr();

    let extracted_b: Bytes = sub_b_any.extract().unwrap();
    assert_eq!(extracted_b.as_slice(), &[b'B'; 256]);
    assert_ne!(extracted_b.as_slice().as_ptr(), sub_b_ptr);
    assert!(extracted_b.is_unique());

    let extracted_u0: Vec<u8, U0> = sub_b_any.extract().unwrap();
    assert_eq!(extracted_u0.as_slice(), &[b'B'; 256]);
    assert_ne!(extracted_u0.as_slice().as_ptr(), sub_b_ptr);
    assert!(extracted_u0.is_unique());

    let from_ref = Bytes::from(sub_b);
    assert_eq!(from_ref.as_slice(), &[b'B'; 256]);
    assert_ne!(from_ref.as_slice().as_ptr(), sub_b_ptr);
    assert!(from_ref.is_unique());

    let from_owned = Bytes::from(sub_b.clone());
    assert_eq!(from_owned.as_slice(), &[b'B'; 256]);
    assert_ne!(from_owned.as_slice().as_ptr(), sub_b_ptr);
    assert!(from_owned.is_unique());

    let utf8_from_ref = Utf8Bytes::try_from(sub_b).unwrap();
    assert_eq!(utf8_from_ref.as_bytes(), &[b'B'; 256]);
    assert_ne!(utf8_from_ref.as_bytes().as_ptr(), sub_b_ptr);
    assert!(utf8_from_ref.as_inner().is_unique());

    let utf8_from_owned = Utf8Bytes::try_from(sub_b.clone()).unwrap();
    assert_eq!(utf8_from_owned.as_bytes(), &[b'B'; 256]);
    assert_ne!(utf8_from_owned.as_bytes().as_ptr(), sub_b_ptr);
    assert!(utf8_from_owned.as_inner().is_unique());

    let sub_s_any = locals.get_item("sub_s").unwrap().unwrap();
    let sub_s = sub_s_any.cast::<PyString>().unwrap();
    let sub_s_ptr = sub_s.to_str().unwrap().as_ptr();

    let extracted_s: Utf8Bytes = sub_s_any.extract().unwrap();
    assert_eq!(extracted_s.as_bytes(), &[b'S'; 256]);
    assert_ne!(extracted_s.as_str().as_ptr(), sub_s_ptr);
    assert!(extracted_s.as_inner().is_unique());

    let extracted_s_u0: Utf8Vec<U0> = sub_s_any.extract().unwrap();
    assert_eq!(extracted_s_u0.as_bytes(), &[b'S'; 256]);
    assert_ne!(extracted_s_u0.as_str().as_ptr(), sub_s_ptr);
    assert!(extracted_s_u0.as_inner().is_unique());

    let try_from_s = Utf8Bytes::try_from(sub_s).unwrap();
    assert_eq!(try_from_s.as_bytes(), &[b'S'; 256]);
    assert_ne!(try_from_s.as_str().as_ptr(), sub_s_ptr);
    assert!(try_from_s.as_inner().is_unique());
  });
}

#[test]
fn utf8_bytes_lossy_constructors_store_short_results_inline_and_decode_chunks() {
  with_py(|py| {
    let m = setup_test_module(py, "packvec_lossy_mod");
    let locals = m.dict();

    py.run(
      c"
u_valid_ba = Utf8Bytes.from_bytes_lossy(bytearray(b'a'))
assert str(u_valid_ba) == 'a'
assert u_valid_ba.is_inline() and not u_valid_ba.is_heap()

u_bad_bytes = Utf8Bytes.from_bytes_lossy(b'\\xff')
assert str(u_bad_bytes) == '\\ufffd'
assert u_bad_bytes.is_inline() and not u_bad_bytes.is_heap()

u_bad_ba = Utf8Bytes.from_bytes_lossy(bytearray(b'\\xff'))
assert str(u_bad_ba) == '\\ufffd'
assert u_bad_ba.is_inline() and not u_bad_ba.is_heap()

um_bad_bytes = Utf8BytesMut.from_bytes_lossy(b'\\xff')
assert str(um_bad_bytes) == '\\ufffd'
assert um_bad_bytes.is_inline() and not um_bad_bytes.is_heap()

um_bad_ba = Utf8BytesMut.from_bytes_lossy(bytearray(b'a\\xffb'))
assert str(um_bad_ba) == 'a\\ufffdb'
assert um_bad_ba.is_inline() and not um_bad_ba.is_heap()

long_raw = b'x' * 64 + b'\\xff\\xfe\\xf0\\x9f' + b'y' * 64
expected = 'x' * 64 + '\\ufffd\\ufffd\\ufffd' + 'y' * 64
assert str(Utf8BytesMut.from_bytes_lossy(long_raw)) == expected
assert str(Utf8BytesMut.from_bytes_lossy(bytearray(long_raw))) == expected

# Exercise exact-reservation repr and extended-step string/byte slicing.
assert repr(Bytes(b'\\xff' * 8)) == 'Bytes(b\"' + '\\\\xff' * 8 + '\")'
assert repr(Utf8Bytes('\\x01' * 8)) == 'Utf8Bytes(\"' + '\\\\u{1}' * 8 + '\")'
assert repr(BytesMut(b'\\xff' * 40)) == 'BytesMut(b\"' + '\\\\xff' * 40 + '\")'
assert repr(Utf8BytesMut('\\x01' * 40)) == 'Utf8BytesMut(\"' + '\\\\u{1}' * 40 + '\")'
assert Utf8Bytes('a\\U0001f980b\\U0001f680c')[::-2] == 'cba'
assert bytes(Bytes(b'abcdef')[::-2]) == b'fdb'
assert str(Bytes(b'\\xff\\na')) == str(b'\\xff\\na')
assert str(BytesMut(b'\\xff\\na')) == str(b'\\xff\\na')
assert list(Utf8Bytes('a\\U0001f680b')) == ['a', '\\U0001f680', 'b']
assert list(Utf8BytesMut('a\\U0001f680b')) == ['a', '\\U0001f680', 'b']
u_pop = Utf8Bytes('a\\U0001f680')
assert u_pop.pop() == '\\U0001f680' and str(u_pop) == 'a'
um_pop = Utf8BytesMut('a\\U0001f680')
assert um_pop.pop() == '\\U0001f680' and str(um_pop) == 'a'
",
      Some(&locals),
      Some(&locals),
    )
    .unwrap();

    #[cfg(packvec_atomic)]
    py.run(
      c"
assert str(Utf8Bytes.from_bytes_lossy(long_raw)) == expected
assert str(Utf8Bytes.from_bytes_lossy(bytearray(long_raw))) == expected
assert repr(Bytes(b'\\xff' * 40)) == 'Bytes(b\"' + '\\\\xff' * 40 + '\")'
assert repr(Utf8Bytes('\\x01' * 40)) == 'Utf8Bytes(\"' + '\\\\u{1}' * 40 + '\")'
",
      Some(&locals),
      Some(&locals),
    )
    .unwrap();

    #[cfg(not(packvec_atomic))]
    py.run(
      c"
for src in (long_raw, bytearray(long_raw)):
    try:
        Utf8Bytes.from_bytes_lossy(src)
    except BufferError:
        pass
    else:
        raise AssertionError('expected BufferError without shared ownership')
",
      Some(&locals),
      Some(&locals),
    )
    .unwrap();

    // `From<FromUtf8Error<B>> for PyErr` matches `PyUnicodeDecodeError::new_utf8`'s `start..end`
    // calculation on both truncated trailing prefixes and interior invalid sequences.
    for &(input, expected_start, expected_end) in &[
      (&b"\xe2\x82"[..], 0_usize, 2_usize),
      (&b"hi\xf0\x9f\x9a"[..], 2, 5),
      (&b"a\xffb"[..], 1, 2),
      (&b"a\xe2\x28\xa1"[..], 1, 2),
    ] {
      let utf8_err = Utf8Bytes::from_utf8(Bytes::try_copy_from_slice(input).unwrap()).unwrap_err();
      let py_err = PyErr::from(utf8_err);
      let val = py_err.value(py);
      assert_eq!(
        val.getattr("start").unwrap().extract::<usize>().unwrap(),
        expected_start
      );
      assert_eq!(
        val.getattr("end").unwrap().extract::<usize>().unwrap(),
        expected_end
      );
      assert_eq!(
        val
          .getattr("object")
          .unwrap()
          .cast::<RawPyBytes>()
          .unwrap()
          .as_bytes(),
        input
      );
    }

    // Bounded `TryFrom<&Bound<'_, PyBytes>> for Utf8VecMut<S>` rejects oversized malformed input
    // with `BufferError` before UTF-8 decoding.
    let oversized_invalid = RawPyBytes::new(py, &[0xFF_u8; 64]);
    let bounded_err = Utf8BytesMutN::<WORD>::try_from(&oversized_invalid).unwrap_err();
    assert!(
      bounded_err.is_instance_of::<pyo3::exceptions::PyBufferError>(py),
      "expected BufferError, got {bounded_err:?}"
    );

    // Stepped UTF-8 slices support zero-length, positive-step, and negative-step traversal on
    // multi-byte strings without materializing full-string scratch vectors.
    py.run(
      c"
s_imm = Utf8Bytes('a🚀b✨c')
s_mut = Utf8BytesMut('a🚀b✨c')
for s in (s_imm, s_mut):
    assert s[0:0:2] == ''
    assert s[0:0:-2] == ''
    assert s[1:4:2] == '🚀✨'
    assert s[::-1] == 'c✨b🚀a'
    assert s[3:0:-2] == '✨🚀'
",
      Some(&locals),
      Some(&locals),
    )
    .unwrap();
  });
}
