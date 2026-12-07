#[cfg(not(feature = "std"))]
extern crate std;

use core::{
  ffi::c_int,
  ops::{Deref, DerefMut},
};
use std::{format, string::String};

use pyo3::{
  basic::CompareOp,
  exceptions::{PyUnicodeDecodeError, PyValueError},
  ffi,
  prelude::*,
  types::{PyAny, PyBytes as RawPyBytes, PyString},
};

use super::{
  BufferBacking, PyBytes, PyUtf8BytesMut, char_offset_to_byte,
  conversions::{extract_utf8_vec, extract_vec_u8},
  fill_readonly_pybuffer, py_char_offset, py_char_range, py_check_alloc, py_integer_width,
  py_offset, py_readable_buffer_snapshot, py_str_contains, py_str_getitem, py_str_richcmp,
  validate_utf8_advance,
};
use crate::{Buf, Utf8Bytes, Utf8BytesMut};

#[derive(Debug)]
#[pyclass]
struct Utf8Iter {
  inner: Utf8Bytes,
}

#[pymethods]
impl Utf8Iter {
  fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
    slf
  }

  fn __next__<'py>(mut slf: PyRefMut<'py, Self>) -> Option<Bound<'py, PyString>> {
    let ch = slf.inner.as_str().chars().next()?;
    slf.inner.advance(ch.len_utf8());
    let mut buf = [0u8; 4];
    Some(PyString::new(slf.py(), ch.encode_utf8(&mut buf)))
  }
}

/// Python `#[pyclass(name = "Utf8Bytes")]` wrapper around [`Utf8Bytes`].
///
/// Preserves valid UTF-8 across every constructor, slice, split, and byte-level read, borrows
/// Python `str` and UTF-8 `bytes` zero-copy when shared ownership is available, and exports a
/// read-only PEP 3118 buffer (`memoryview`).
#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
#[pyclass(name = "Utf8Bytes", from_py_object)]
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct PyUtf8Bytes {
  inner: Utf8Bytes,
}

impl PyUtf8Bytes {
  /// Wraps a Rust [`Utf8Bytes`] handle for exposure as a Python `Utf8Bytes` object.
  #[inline]
  pub const fn new(inner: Utf8Bytes) -> Self {
    Self { inner }
  }

  /// Unwraps this Python wrapper into the underlying [`Utf8Bytes`] handle.
  #[inline]
  pub fn into_inner(self) -> Utf8Bytes {
    self.inner
  }

  /// Borrows the underlying [`Utf8Bytes`] handle.
  #[inline]
  pub const fn as_inner(&self) -> &Utf8Bytes {
    &self.inner
  }

  /// Mutably borrows the underlying [`Utf8Bytes`] handle.
  #[inline]
  pub fn as_inner_mut(&mut self) -> &mut Utf8Bytes {
    &mut self.inner
  }

  /// Returns the visible contents as a string slice.
  #[inline]
  pub fn as_str(&self) -> &str {
    self.inner.as_str()
  }

  /// Returns the visible contents as a byte slice.
  #[inline]
  pub fn as_bytes(&self) -> &[u8] {
    self.inner.as_bytes()
  }

  fn read_checked<T>(&mut self, width: usize, decode: impl FnOnce(&mut &[u8]) -> T) -> PyResult<T> {
    validate_utf8_advance(self.inner.as_str(), width)?;
    let mut slice = &self.inner.as_bytes()[..width];
    let value = decode(&mut slice);
    self.inner.advance(width);
    Ok(value)
  }
}

impl From<Utf8Bytes> for PyUtf8Bytes {
  #[inline]
  fn from(inner: Utf8Bytes) -> Self {
    Self { inner }
  }
}

impl From<PyUtf8Bytes> for Utf8Bytes {
  #[inline]
  fn from(wrapper: PyUtf8Bytes) -> Self {
    wrapper.inner
  }
}

impl AsRef<str> for PyUtf8Bytes {
  #[inline]
  fn as_ref(&self) -> &str {
    self.inner.as_str()
  }
}

impl AsRef<[u8]> for PyUtf8Bytes {
  #[inline]
  fn as_ref(&self) -> &[u8] {
    self.inner.as_bytes()
  }
}

impl AsRef<Utf8Bytes> for PyUtf8Bytes {
  #[inline]
  fn as_ref(&self) -> &Utf8Bytes {
    &self.inner
  }
}

impl Deref for PyUtf8Bytes {
  type Target = Utf8Bytes;

  #[inline]
  fn deref(&self) -> &Self::Target {
    &self.inner
  }
}

impl DerefMut for PyUtf8Bytes {
  #[inline]
  fn deref_mut(&mut self) -> &mut Self::Target {
    &mut self.inner
  }
}

#[pymethods]
impl PyUtf8Bytes {
  #[new]
  #[pyo3(signature = (data = None))]
  fn py_new(data: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
    match data {
      None => Ok(Self::new(Utf8Bytes::new())),
      Some(obj) => extract_utf8_vec(obj).map(Self::new),
    }
  }

  #[staticmethod]
  #[pyo3(name = "from_str")]
  fn py_from_str(s: &Bound<'_, PyString>) -> PyResult<Self> {
    extract_utf8_vec(s.as_any()).map(Self::new)
  }

  #[staticmethod]
  #[pyo3(name = "from_bytes")]
  fn py_from_bytes(data: &Bound<'_, PyAny>) -> PyResult<Self> {
    let py = data.py();
    let raw = extract_vec_u8(data)?;
    Utf8Bytes::from_utf8(raw)
      .map(Self::new)
      .map_err(|err| PyUnicodeDecodeError::new_err_from_utf8(py, err.as_bytes(), err.utf8_error()))
  }

  #[staticmethod]
  #[pyo3(name = "from_bytes_lossy")]
  fn py_from_bytes_lossy(data: &Bound<'_, PyAny>) -> PyResult<Self> {
    if let Ok(raw_bytes) = data.cast::<RawPyBytes>() {
      if core::str::from_utf8(raw_bytes.as_bytes()).is_ok() {
        let raw = extract_vec_u8(data)?;
        return Utf8Bytes::from_utf8(raw).map(Self::new).map_err(Into::into);
      }
    }
    let snapshot = py_readable_buffer_snapshot(data)?;
    if core::str::from_utf8(&snapshot).is_ok() {
      #[cfg(packvec_atomic)]
      {
        return Utf8Bytes::try_from(snapshot)
          .map(Self::new)
          .map_err(Into::into);
      }
      #[cfg(not(packvec_atomic))]
      {
        let valid = core::str::from_utf8(&snapshot).expect("checked valid UTF-8");
        return Utf8Bytes::try_copy_from_str(valid)
          .map(Self::new)
          .map_err(Into::into);
      }
    }
    py_check_alloc(snapshot.len().saturating_mul(3))?;
    let replaced = String::from_utf8_lossy(&snapshot).into_owned();
    #[cfg(packvec_atomic)]
    {
      Ok(Self::new(Utf8Bytes::from(replaced)))
    }
    #[cfg(not(packvec_atomic))]
    {
      Utf8Bytes::try_copy_from_str(&replaced)
        .map(Self::new)
        .map_err(Into::into)
    }
  }

  fn __str__(&self) -> &str {
    self.inner.as_str()
  }

  fn __repr__(&self) -> PyResult<String> {
    py_check_alloc(self.inner.len().saturating_mul(6).saturating_add(64))?;
    Ok(format!("{:?}", self.inner))
  }

  fn __len__(&self) -> usize {
    self.inner.as_str().chars().count()
  }

  fn __bool__(&self) -> bool {
    !self.inner.is_empty()
  }

  #[allow(non_upper_case_globals)]
  const __hash__: Option<Py<PyAny>> = None;

  fn __contains__(&self, item: &Bound<'_, PyAny>) -> PyResult<bool> {
    py_str_contains(self.inner.as_str(), item)
  }

  fn __getitem__(&self, index: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    py_str_getitem(self.inner.as_str(), index)
  }

  fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: CompareOp) -> PyResult<Py<PyAny>> {
    py_str_richcmp(self.inner.as_str(), other, op)
  }

  fn __iter__(slf: PyRef<'_, Self>) -> PyResult<Py<Utf8Iter>> {
    Py::new(
      slf.py(),
      Utf8Iter {
        inner: slf.inner.clone(),
      },
    )
  }

  fn __bytes__<'py>(&self, py: Python<'py>) -> Bound<'py, RawPyBytes> {
    RawPyBytes::new(py, self.inner.as_bytes())
  }

  #[pyo3(name = "__copy__")]
  fn py_copy(&self) -> Self {
    self.clone()
  }

  #[pyo3(name = "__deepcopy__")]
  fn py_deepcopy(&self, _memo: &Bound<'_, PyAny>) -> Self {
    self.clone()
  }

  fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, (Py<PyString>,))> {
    let cls = py.get_type::<Self>();
    let from_str = cls.getattr("from_str")?;
    let data = PyString::new(py, self.inner.as_str());
    Ok((from_str.unbind(), (data.unbind(),)))
  }

  unsafe fn __getbuffer__(
    slf: PyRef<'_, Self>,
    view: *mut ffi::Py_buffer,
    flags: c_int,
  ) -> PyResult<()> {
    let py = slf.py();
    let cloned = BufferBacking::Shared(slf.inner.clone().into_bytes());
    // SAFETY: `view` is forwarded directly from Python's `bf_getbuffer` slot.
    unsafe { fill_readonly_pybuffer(py, view, cloned, flags) }
  }

  #[pyo3(name = "as_str")]
  fn py_as_str(&self) -> &str {
    self.inner.as_str()
  }

  #[pyo3(name = "as_bytes")]
  fn py_as_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, RawPyBytes> {
    RawPyBytes::new(py, self.inner.as_bytes())
  }

  #[pyo3(name = "into_bytes")]
  fn py_into_bytes(&mut self) -> PyBytes {
    PyBytes::new(core::mem::take(&mut self.inner).into_bytes())
  }

  #[pyo3(name = "to_mutable")]
  fn py_to_mutable(&mut self) -> PyResult<PyUtf8BytesMut> {
    let taken = core::mem::take(&mut self.inner);
    match taken.try_into_mut() {
      Ok(mutable) => Ok(PyUtf8BytesMut::new(mutable)),
      Err(shared) => {
        let s = shared.as_str();
        let result = py_check_alloc(s.len())
          .and_then(|()| Utf8BytesMut::try_copy_from_str(s).map_err(Into::into));
        match result {
          Ok(copied) => Ok(PyUtf8BytesMut::new(copied)),
          Err(err) => {
            self.inner = shared;
            Err(err)
          }
        }
      }
    }
  }

  #[pyo3(name = "char_len")]
  fn py_char_len(&self) -> usize {
    self.inner.as_str().chars().count()
  }

  #[pyo3(name = "byte_len")]
  fn py_byte_len(&self) -> usize {
    self.inner.len()
  }

  #[pyo3(name = "is_empty")]
  fn py_is_empty(&self) -> bool {
    self.inner.is_empty()
  }

  #[pyo3(name = "is_inline")]
  fn py_is_inline(&self) -> bool {
    self.inner.as_inner().layout.is_inline()
  }

  #[pyo3(name = "is_heap")]
  fn py_is_heap(&self) -> bool {
    !self.inner.as_inner().layout.is_inline()
  }

  #[pyo3(name = "is_unique")]
  fn py_is_unique(&self) -> bool {
    self.inner.is_unique()
  }

  #[pyo3(name = "remaining")]
  fn py_remaining(&self) -> usize {
    self.inner.len()
  }

  #[pyo3(name = "has_remaining")]
  fn py_has_remaining(&self) -> bool {
    !self.inner.is_empty()
  }

  #[pyo3(name = "clear")]
  fn py_clear(&mut self) {
    self.inner.clear();
  }

  #[pyo3(name = "pop")]
  fn py_pop<'py>(&mut self, py: Python<'py>) -> Option<Bound<'py, PyString>> {
    let ch = self.inner.pop()?;
    let mut buf = [0u8; 4];
    Some(PyString::new(py, ch.encode_utf8(&mut buf)))
  }

  #[pyo3(name = "truncate_chars")]
  fn py_truncate_chars(&mut self, new_len: &Bound<'_, PyAny>) -> PyResult<()> {
    let new_len = py_offset(new_len, "new_len")?;
    match char_offset_to_byte(self.inner.as_str(), new_len) {
      Some(byte_len) => self
        .inner
        .try_truncate(byte_len)
        .map_err(|err| PyValueError::new_err(format!("{err}"))),
      None => Ok(()),
    }
  }

  #[pyo3(name = "truncate_bytes")]
  fn py_truncate_bytes(&mut self, new_len: &Bound<'_, PyAny>) -> PyResult<()> {
    let byte_len = py_offset(new_len, "new_len")?;
    self.inner.try_truncate(byte_len).map_err(Into::into)
  }

  #[pyo3(name = "advance_bytes")]
  fn py_advance_bytes(&mut self, cnt: &Bound<'_, PyAny>) -> PyResult<()> {
    let cnt = py_offset(cnt, "cnt")?;
    validate_utf8_advance(self.inner.as_str(), cnt)?;
    self.inner.advance(cnt);
    Ok(())
  }

  #[pyo3(name = "split_to_chars")]
  fn py_split_to_chars(&mut self, at: &Bound<'_, PyAny>) -> PyResult<Self> {
    let byte_at = py_char_offset(self.inner.as_str(), at, "split index")?;
    self
      .inner
      .try_split_to(byte_at)
      .map(Self::new)
      .map_err(Into::into)
  }

  #[pyo3(name = "split_off_chars")]
  fn py_split_off_chars(&mut self, at: &Bound<'_, PyAny>) -> PyResult<Self> {
    let byte_at = py_char_offset(self.inner.as_str(), at, "split index")?;
    self
      .inner
      .try_split_off(byte_at)
      .map(Self::new)
      .map_err(Into::into)
  }

  #[pyo3(name = "slice_chars")]
  fn py_slice_chars(&self, start: &Bound<'_, PyAny>, end: &Bound<'_, PyAny>) -> PyResult<Self> {
    let (start, end) = py_char_range(self.inner.as_str(), start, end)?;
    self
      .inner
      .try_slice(start..end)
      .map(Self::new)
      .map_err(Into::into)
  }

  // ── UTF-8 boundary-checked Buf getters ─────────────────────────────────────

  #[pyo3(name = "get_u8")]
  fn py_get_u8(&mut self) -> PyResult<u8> {
    self.read_checked(1, Buf::get_u8)
  }

  #[pyo3(name = "get_i8")]
  fn py_get_i8(&mut self) -> PyResult<i8> {
    self.read_checked(1, Buf::get_i8)
  }

  #[pyo3(name = "get_u16")]
  fn py_get_u16(&mut self) -> PyResult<u16> {
    self.read_checked(2, Buf::get_u16)
  }

  #[pyo3(name = "get_u16_le")]
  fn py_get_u16_le(&mut self) -> PyResult<u16> {
    self.read_checked(2, Buf::get_u16_le)
  }

  #[pyo3(name = "get_i16")]
  fn py_get_i16(&mut self) -> PyResult<i16> {
    self.read_checked(2, Buf::get_i16)
  }

  #[pyo3(name = "get_i16_le")]
  fn py_get_i16_le(&mut self) -> PyResult<i16> {
    self.read_checked(2, Buf::get_i16_le)
  }

  #[pyo3(name = "get_u32")]
  fn py_get_u32(&mut self) -> PyResult<u32> {
    self.read_checked(4, Buf::get_u32)
  }

  #[pyo3(name = "get_u32_le")]
  fn py_get_u32_le(&mut self) -> PyResult<u32> {
    self.read_checked(4, Buf::get_u32_le)
  }

  #[pyo3(name = "get_i32")]
  fn py_get_i32(&mut self) -> PyResult<i32> {
    self.read_checked(4, Buf::get_i32)
  }

  #[pyo3(name = "get_i32_le")]
  fn py_get_i32_le(&mut self) -> PyResult<i32> {
    self.read_checked(4, Buf::get_i32_le)
  }

  #[pyo3(name = "get_f32")]
  fn py_get_f32(&mut self) -> PyResult<f32> {
    self.read_checked(4, Buf::get_f32)
  }

  #[pyo3(name = "get_f32_le")]
  fn py_get_f32_le(&mut self) -> PyResult<f32> {
    self.read_checked(4, Buf::get_f32_le)
  }

  #[pyo3(name = "get_u64")]
  fn py_get_u64(&mut self) -> PyResult<u64> {
    self.read_checked(8, Buf::get_u64)
  }

  #[pyo3(name = "get_u64_le")]
  fn py_get_u64_le(&mut self) -> PyResult<u64> {
    self.read_checked(8, Buf::get_u64_le)
  }

  #[pyo3(name = "get_i64")]
  fn py_get_i64(&mut self) -> PyResult<i64> {
    self.read_checked(8, Buf::get_i64)
  }

  #[pyo3(name = "get_i64_le")]
  fn py_get_i64_le(&mut self) -> PyResult<i64> {
    self.read_checked(8, Buf::get_i64_le)
  }

  #[pyo3(name = "get_f64")]
  fn py_get_f64(&mut self) -> PyResult<f64> {
    self.read_checked(8, Buf::get_f64)
  }

  #[pyo3(name = "get_f64_le")]
  fn py_get_f64_le(&mut self) -> PyResult<f64> {
    self.read_checked(8, Buf::get_f64_le)
  }

  #[pyo3(name = "get_u128")]
  fn py_get_u128(&mut self) -> PyResult<u128> {
    self.read_checked(16, Buf::get_u128)
  }

  #[pyo3(name = "get_u128_le")]
  fn py_get_u128_le(&mut self) -> PyResult<u128> {
    self.read_checked(16, Buf::get_u128_le)
  }

  #[pyo3(name = "get_i128")]
  fn py_get_i128(&mut self) -> PyResult<i128> {
    self.read_checked(16, Buf::get_i128)
  }

  #[pyo3(name = "get_i128_le")]
  fn py_get_i128_le(&mut self) -> PyResult<i128> {
    self.read_checked(16, Buf::get_i128_le)
  }

  #[pyo3(name = "get_uint")]
  fn py_get_uint(&mut self, nbytes: &Bound<'_, PyAny>) -> PyResult<u64> {
    let width = py_integer_width(nbytes)?;
    self.read_checked(width, |slice| Buf::get_uint(slice, width))
  }

  #[pyo3(name = "get_uint_le")]
  fn py_get_uint_le(&mut self, nbytes: &Bound<'_, PyAny>) -> PyResult<u64> {
    let width = py_integer_width(nbytes)?;
    self.read_checked(width, |slice| Buf::get_uint_le(slice, width))
  }

  #[pyo3(name = "get_int")]
  fn py_get_int(&mut self, nbytes: &Bound<'_, PyAny>) -> PyResult<i64> {
    let width = py_integer_width(nbytes)?;
    self.read_checked(width, |slice| Buf::get_int(slice, width))
  }

  #[pyo3(name = "get_int_le")]
  fn py_get_int_le(&mut self, nbytes: &Bound<'_, PyAny>) -> PyResult<i64> {
    let width = py_integer_width(nbytes)?;
    self.read_checked(width, |slice| Buf::get_int_le(slice, width))
  }
}
