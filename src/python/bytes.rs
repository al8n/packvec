#[cfg(not(feature = "std"))]
extern crate std;

use core::{
  ffi::c_int,
  ops::{Deref, DerefMut},
};
use std::{format, string::String};

use pyo3::{
  basic::CompareOp,
  ffi,
  prelude::*,
  types::{PyAny, PyBytes as RawPyBytes, PyString},
};

use super::{
  BufferBacking, PyBufExt, PyBytesMut, conversions::extract_vec_u8, fill_readonly_pybuffer,
  py_byte_range, py_check_alloc, py_offset, py_raw_str,
};
use crate::{Buf, Bytes, BytesMut};

#[derive(Debug)]
#[pyclass]
struct ByteIter {
  inner: Bytes,
}

#[pymethods]
impl ByteIter {
  fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
    slf
  }

  fn __next__(mut slf: PyRefMut<'_, Self>) -> Option<u8> {
    let byte = *slf.inner.as_slice().first()?;
    slf.inner.advance(1);
    Some(byte)
  }
}

/// Python `#[pyclass(name = "Bytes")]` wrapper around [`Bytes`].
///
/// Stores short slices inline without heap allocation, borrows Python `bytes` zero-copy when
/// shared ownership is available, and exports a read-only PEP 3118 buffer (`memoryview`).
#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
#[pyclass(name = "Bytes", from_py_object)]
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct PyBytes {
  inner: Bytes,
}

impl PyBytes {
  /// Wraps a Rust [`Bytes`] handle for exposure as a Python `Bytes` object.
  #[inline]
  pub const fn new(inner: Bytes) -> Self {
    Self { inner }
  }

  /// Unwraps this Python wrapper into the underlying [`Bytes`] handle.
  #[inline]
  pub fn into_inner(self) -> Bytes {
    self.inner
  }

  /// Borrows the underlying [`Bytes`] handle.
  #[inline]
  pub const fn as_inner(&self) -> &Bytes {
    &self.inner
  }

  /// Mutably borrows the underlying [`Bytes`] handle.
  #[inline]
  pub fn as_inner_mut(&mut self) -> &mut Bytes {
    &mut self.inner
  }

  /// Returns the visible bytes as a slice.
  #[inline]
  pub fn as_slice(&self) -> &[u8] {
    self.inner.as_slice()
  }
}

impl From<Bytes> for PyBytes {
  #[inline]
  fn from(inner: Bytes) -> Self {
    Self { inner }
  }
}

impl From<PyBytes> for Bytes {
  #[inline]
  fn from(wrapper: PyBytes) -> Self {
    wrapper.inner
  }
}

impl AsRef<[u8]> for PyBytes {
  #[inline]
  fn as_ref(&self) -> &[u8] {
    self.inner.as_slice()
  }
}

impl AsRef<Bytes> for PyBytes {
  #[inline]
  fn as_ref(&self) -> &Bytes {
    &self.inner
  }
}

impl Deref for PyBytes {
  type Target = Bytes;

  #[inline]
  fn deref(&self) -> &Self::Target {
    &self.inner
  }
}

impl DerefMut for PyBytes {
  #[inline]
  fn deref_mut(&mut self) -> &mut Self::Target {
    &mut self.inner
  }
}

#[pymethods]
impl PyBytes {
  #[new]
  #[pyo3(signature = (data = None))]
  fn py_new(data: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
    match data {
      None => Ok(Self::new(Bytes::new())),
      Some(obj) => Self::py_from_bytes(obj),
    }
  }

  #[staticmethod]
  #[pyo3(name = "from_bytes")]
  fn py_from_bytes(data: &Bound<'_, PyAny>) -> PyResult<Self> {
    extract_vec_u8(data).map(Self::new)
  }

  #[staticmethod]
  #[pyo3(name = "from_utf8")]
  fn py_from_utf8(s: &str) -> PyResult<Self> {
    py_check_alloc(s.len())?;
    Bytes::try_copy_from_slice(s.as_bytes())
      .map(Self::new)
      .map_err(Into::into)
  }

  #[staticmethod]
  #[pyo3(name = "from_str")]
  fn py_from_str(s: &str) -> PyResult<Self> {
    Self::py_from_utf8(s)
  }

  fn __bytes__<'py>(&self, py: Python<'py>) -> Bound<'py, RawPyBytes> {
    self.inner.py_bytes(py)
  }

  fn __bool__(&self) -> bool {
    !self.inner.is_empty()
  }

  #[allow(non_upper_case_globals)]
  const __hash__: Option<Py<PyAny>> = None;

  fn __len__(&self) -> usize {
    self.inner.len()
  }

  fn __contains__(&self, item: &Bound<'_, PyAny>) -> PyResult<bool> {
    self.inner.py_contains(item)
  }

  fn __getitem__(&self, index: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    self.inner.py_getitem(index)
  }

  fn __iter__(slf: PyRef<'_, Self>) -> PyResult<Py<ByteIter>> {
    Py::new(
      slf.py(),
      ByteIter {
        inner: slf.inner.clone(),
      },
    )
  }

  fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: CompareOp) -> PyResult<Py<PyAny>> {
    self.inner.py_richcmp(other, op)
  }

  fn __str__(&self, py: Python<'_>) -> PyResult<String> {
    py_raw_str(self.inner.as_slice(), py)
  }

  fn __repr__(&self) -> PyResult<String> {
    py_check_alloc(self.inner.len().saturating_mul(6).saturating_add(64))?;
    Ok(format!("{:?}", self.inner))
  }

  #[pyo3(name = "__copy__")]
  fn py_copy(&self) -> Self {
    self.clone()
  }

  #[pyo3(name = "__deepcopy__")]
  fn py_deepcopy(&self, _memo: &Bound<'_, PyAny>) -> Self {
    self.clone()
  }

  fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, (Py<RawPyBytes>,))> {
    let cls = py.get_type::<Self>();
    let from_bytes = cls.getattr("from_bytes")?;
    let data = RawPyBytes::new(py, self.inner.as_slice());
    Ok((from_bytes.unbind(), (data.unbind(),)))
  }

  unsafe fn __getbuffer__(
    slf: PyRef<'_, Self>,
    view: *mut ffi::Py_buffer,
    flags: c_int,
  ) -> PyResult<()> {
    let py = slf.py();
    let cloned = BufferBacking::Shared(slf.inner.clone());
    // SAFETY: `view` is forwarded directly from Python's `bf_getbuffer` slot.
    unsafe { fill_readonly_pybuffer(py, view, cloned, flags) }
  }

  #[pyo3(name = "as_bytes")]
  fn py_as_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, RawPyBytes> {
    self.inner.py_bytes(py)
  }

  #[pyo3(name = "decode_utf8")]
  fn py_decode_utf8<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyString>> {
    self.inner.py_to_string(py)
  }

  #[pyo3(name = "is_inline")]
  fn py_is_inline(&self) -> bool {
    self.inner.layout.is_inline()
  }

  #[pyo3(name = "is_heap")]
  fn py_is_heap(&self) -> bool {
    !self.inner.layout.is_inline()
  }

  #[pyo3(name = "is_unique")]
  fn py_is_unique(&self) -> bool {
    self.inner.is_unique()
  }

  #[pyo3(name = "len")]
  fn py_len(&self) -> usize {
    self.inner.len()
  }

  #[pyo3(name = "is_empty")]
  fn py_is_empty(&self) -> bool {
    self.inner.is_empty()
  }

  #[pyo3(name = "remaining")]
  fn py_remaining(&self) -> usize {
    self.inner.remaining()
  }

  #[pyo3(name = "has_remaining")]
  fn py_has_remaining(&self) -> bool {
    self.inner.has_remaining()
  }

  #[pyo3(name = "clear")]
  fn py_clear(&mut self) {
    self.inner.clear();
  }

  #[pyo3(name = "truncate")]
  fn py_truncate(&mut self, len: &Bound<'_, PyAny>) -> PyResult<()> {
    self.inner.truncate(py_offset(len, "len")?);
    Ok(())
  }

  #[pyo3(name = "advance")]
  fn py_advance(&mut self, cnt: &Bound<'_, PyAny>) -> PyResult<()> {
    self.inner.py_advance(py_offset(cnt, "cnt")?)
  }

  #[pyo3(name = "split_to")]
  fn py_split_to(&mut self, at: &Bound<'_, PyAny>) -> PyResult<Self> {
    self.inner.py_split_to(py_offset(at, "at")?).map(Self::new)
  }

  #[pyo3(name = "split_off")]
  fn py_split_off(&mut self, at: &Bound<'_, PyAny>) -> PyResult<Self> {
    self.inner.py_split_off(py_offset(at, "at")?).map(Self::new)
  }

  #[pyo3(name = "slice")]
  fn py_slice(&self, start: &Bound<'_, PyAny>, end: &Bound<'_, PyAny>) -> PyResult<Self> {
    let (start, end) = py_byte_range(self.inner.len(), start, end)?;
    self.inner.py_slice(start, end).map(Self::new)
  }

  #[pyo3(name = "copy_to_bytes")]
  fn py_copy_to_bytes(&mut self, len: &Bound<'_, PyAny>) -> PyResult<Self> {
    self
      .inner
      .try_copy_to_bytes(py_offset(len, "len")?)
      .map(Self::new)
      .map_err(Into::into)
  }

  #[pyo3(name = "to_mutable")]
  fn py_to_mutable(&mut self) -> PyResult<PyBytesMut> {
    let taken = core::mem::take(&mut self.inner);
    match taken.try_into_mut() {
      Ok(mutable) => Ok(PyBytesMut::new(mutable)),
      Err(shared) => {
        let result = py_check_alloc(shared.len())
          .and_then(|()| BytesMut::try_copy_from_slice(shared.as_slice()).map_err(Into::into));
        match result {
          Ok(copied) => Ok(PyBytesMut::new(copied)),
          Err(err) => {
            self.inner = shared;
            Err(err)
          }
        }
      }
    }
  }

  #[pyo3(name = "get_u8")]
  fn py_get_u8(&mut self) -> PyResult<u8> {
    self.inner.py_get_u8()
  }

  #[pyo3(name = "get_i8")]
  fn py_get_i8(&mut self) -> PyResult<i8> {
    self.inner.py_get_i8()
  }

  #[pyo3(name = "get_u16")]
  fn py_get_u16(&mut self) -> PyResult<u16> {
    self.inner.py_get_u16()
  }

  #[pyo3(name = "get_u16_le")]
  fn py_get_u16_le(&mut self) -> PyResult<u16> {
    self.inner.py_get_u16_le()
  }

  #[pyo3(name = "get_i16")]
  fn py_get_i16(&mut self) -> PyResult<i16> {
    self.inner.py_get_i16()
  }

  #[pyo3(name = "get_i16_le")]
  fn py_get_i16_le(&mut self) -> PyResult<i16> {
    self.inner.py_get_i16_le()
  }

  #[pyo3(name = "get_u32")]
  fn py_get_u32(&mut self) -> PyResult<u32> {
    self.inner.py_get_u32()
  }

  #[pyo3(name = "get_u32_le")]
  fn py_get_u32_le(&mut self) -> PyResult<u32> {
    self.inner.py_get_u32_le()
  }

  #[pyo3(name = "get_i32")]
  fn py_get_i32(&mut self) -> PyResult<i32> {
    self.inner.py_get_i32()
  }

  #[pyo3(name = "get_i32_le")]
  fn py_get_i32_le(&mut self) -> PyResult<i32> {
    self.inner.py_get_i32_le()
  }

  #[pyo3(name = "get_f32")]
  fn py_get_f32(&mut self) -> PyResult<f32> {
    self.inner.py_get_f32()
  }

  #[pyo3(name = "get_f32_le")]
  fn py_get_f32_le(&mut self) -> PyResult<f32> {
    self.inner.py_get_f32_le()
  }

  #[pyo3(name = "get_u64")]
  fn py_get_u64(&mut self) -> PyResult<u64> {
    self.inner.py_get_u64()
  }

  #[pyo3(name = "get_u64_le")]
  fn py_get_u64_le(&mut self) -> PyResult<u64> {
    self.inner.py_get_u64_le()
  }

  #[pyo3(name = "get_i64")]
  fn py_get_i64(&mut self) -> PyResult<i64> {
    self.inner.py_get_i64()
  }

  #[pyo3(name = "get_i64_le")]
  fn py_get_i64_le(&mut self) -> PyResult<i64> {
    self.inner.py_get_i64_le()
  }

  #[pyo3(name = "get_f64")]
  fn py_get_f64(&mut self) -> PyResult<f64> {
    self.inner.py_get_f64()
  }

  #[pyo3(name = "get_f64_le")]
  fn py_get_f64_le(&mut self) -> PyResult<f64> {
    self.inner.py_get_f64_le()
  }

  #[pyo3(name = "get_u128")]
  fn py_get_u128(&mut self) -> PyResult<u128> {
    self.inner.py_get_u128()
  }

  #[pyo3(name = "get_u128_le")]
  fn py_get_u128_le(&mut self) -> PyResult<u128> {
    self.inner.py_get_u128_le()
  }

  #[pyo3(name = "get_i128")]
  fn py_get_i128(&mut self) -> PyResult<i128> {
    self.inner.py_get_i128()
  }

  #[pyo3(name = "get_i128_le")]
  fn py_get_i128_le(&mut self) -> PyResult<i128> {
    self.inner.py_get_i128_le()
  }

  #[pyo3(name = "get_uint")]
  fn py_get_uint(&mut self, nbytes: &Bound<'_, PyAny>) -> PyResult<u64> {
    self.inner.py_get_uint_object(nbytes)
  }

  #[pyo3(name = "get_uint_le")]
  fn py_get_uint_le(&mut self, nbytes: &Bound<'_, PyAny>) -> PyResult<u64> {
    self.inner.py_get_uint_le_object(nbytes)
  }

  #[pyo3(name = "get_int")]
  fn py_get_int(&mut self, nbytes: &Bound<'_, PyAny>) -> PyResult<i64> {
    self.inner.py_get_int_object(nbytes)
  }

  #[pyo3(name = "get_int_le")]
  fn py_get_int_le(&mut self, nbytes: &Bound<'_, PyAny>) -> PyResult<i64> {
    self.inner.py_get_int_le_object(nbytes)
  }
}
