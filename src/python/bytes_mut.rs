#[cfg(not(feature = "std"))]
extern crate std;

use core::{
  ffi::c_int,
  ops::{Deref, DerefMut},
};
use std::{format, string::String, vec::Vec as StdVec};

use pyo3::{
  basic::CompareOp,
  exceptions::PyMemoryError,
  ffi,
  prelude::*,
  types::{PyAny, PyBytes as RawPyBytes, PyString},
};

use super::{
  PyBufExt, PyBufMutExt, PyBytes, conversions::extract_vec_mut_u8, fill_readonly_pybuffer,
  py_byte_range, py_check_alloc, py_offset, py_raw_str, py_readable_buffer_snapshot_bounded,
  snapshot_bytes_for_pybuffer,
};
use crate::{Buf, BufMut, Bytes, BytesMut, TryPutError, TryReserveError};

#[derive(Debug)]
#[pyclass]
struct ByteMutIter {
  data: StdVec<u8>,
  index: usize,
}

#[pymethods]
impl ByteMutIter {
  fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
    slf
  }

  fn __next__(mut slf: PyRefMut<'_, Self>) -> Option<u8> {
    let byte = *slf.data.get(slf.index)?;
    slf.index += 1;
    Some(byte)
  }
}

/// Python `#[pyclass(name = "BytesMut")]` wrapper around [`BytesMut`].
///
/// Keeps short buffers inline, spills larger payloads onto the heap when an allocator is active,
/// and exposes Python indexing, slice assignment, `Buf` reads, `BufMut` writes, and freezing.
#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
#[pyclass(name = "BytesMut", from_py_object)]
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct PyBytesMut {
  inner: BytesMut,
}

impl PyBytesMut {
  /// Wraps a Rust [`BytesMut`] buffer for exposure as a Python `BytesMut` object.
  #[inline]
  pub const fn new(inner: BytesMut) -> Self {
    Self { inner }
  }

  /// Unwraps this Python wrapper into the underlying [`BytesMut`] buffer.
  #[inline]
  pub fn into_inner(self) -> BytesMut {
    self.inner
  }

  /// Borrows the underlying [`BytesMut`] buffer.
  #[inline]
  pub const fn as_inner(&self) -> &BytesMut {
    &self.inner
  }

  /// Mutably borrows the underlying [`BytesMut`] buffer.
  #[inline]
  pub fn as_inner_mut(&mut self) -> &mut BytesMut {
    &mut self.inner
  }

  /// Returns the visible bytes as a shared slice.
  #[inline]
  pub fn as_slice(&self) -> &[u8] {
    self.inner.as_slice()
  }

  /// Returns the visible bytes as a mutable slice.
  #[inline]
  pub fn as_mut_slice(&mut self) -> &mut [u8] {
    self.inner.as_mut_slice()
  }

  fn max_additional(&self) -> usize {
    if BytesMut::GROWS {
      (isize::MAX as usize).saturating_sub(self.inner.len())
    } else {
      self.inner.remaining_mut()
    }
  }
}

impl From<BytesMut> for PyBytesMut {
  #[inline]
  fn from(inner: BytesMut) -> Self {
    Self { inner }
  }
}

impl From<PyBytesMut> for BytesMut {
  #[inline]
  fn from(wrapper: PyBytesMut) -> Self {
    wrapper.inner
  }
}

impl AsRef<[u8]> for PyBytesMut {
  #[inline]
  fn as_ref(&self) -> &[u8] {
    self.inner.as_slice()
  }
}

impl AsMut<[u8]> for PyBytesMut {
  #[inline]
  fn as_mut(&mut self) -> &mut [u8] {
    self.inner.as_mut_slice()
  }
}

impl AsRef<BytesMut> for PyBytesMut {
  #[inline]
  fn as_ref(&self) -> &BytesMut {
    &self.inner
  }
}

impl AsMut<BytesMut> for PyBytesMut {
  #[inline]
  fn as_mut(&mut self) -> &mut BytesMut {
    &mut self.inner
  }
}

impl Deref for PyBytesMut {
  type Target = BytesMut;

  #[inline]
  fn deref(&self) -> &Self::Target {
    &self.inner
  }
}

impl DerefMut for PyBytesMut {
  #[inline]
  fn deref_mut(&mut self) -> &mut Self::Target {
    &mut self.inner
  }
}

#[pymethods]
impl PyBytesMut {
  #[new]
  #[pyo3(signature = (data = None))]
  fn py_new(data: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
    match data {
      None => Ok(Self::new(BytesMut::new())),
      Some(obj) => Self::py_from_bytes(obj),
    }
  }

  #[staticmethod]
  #[pyo3(name = "with_capacity")]
  fn py_with_capacity(capacity: usize) -> PyResult<Self> {
    if capacity > BytesMut::INLINE_CAPACITY && !BytesMut::GROWS {
      return Err(
        TryReserveError::Bounded(TryPutError {
          requested: capacity,
          available: BytesMut::INLINE_CAPACITY,
        })
        .into(),
      );
    }
    py_check_alloc(capacity)?;
    BytesMut::try_with_capacity(capacity)
      .map(Self::new)
      .map_err(Into::into)
  }

  #[staticmethod]
  #[pyo3(name = "zeroed")]
  fn py_zeroed(len: usize) -> PyResult<Self> {
    if len > BytesMut::INLINE_CAPACITY && !BytesMut::GROWS {
      return Err(
        TryReserveError::Bounded(TryPutError {
          requested: len,
          available: BytesMut::INLINE_CAPACITY,
        })
        .into(),
      );
    }
    py_check_alloc(len)?;
    BytesMut::try_zeroed(len).map(Self::new).map_err(Into::into)
  }

  #[staticmethod]
  #[pyo3(name = "from_bytes")]
  fn py_from_bytes(data: &Bound<'_, PyAny>) -> PyResult<Self> {
    extract_vec_mut_u8(data).map(Self::new)
  }

  #[staticmethod]
  #[pyo3(name = "from_utf8")]
  fn py_from_utf8(s: &str) -> PyResult<Self> {
    if s.len() > BytesMut::INLINE_CAPACITY && !BytesMut::GROWS {
      return Err(
        TryReserveError::Bounded(TryPutError {
          requested: s.len(),
          available: BytesMut::INLINE_CAPACITY,
        })
        .into(),
      );
    }
    py_check_alloc(s.len())?;
    BytesMut::try_copy_from_slice(s.as_bytes())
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

  fn __setitem__(
    mut slf: PyRefMut<'_, Self>,
    index: &Bound<'_, PyAny>,
    value: &Bound<'_, PyAny>,
  ) -> PyResult<()> {
    let self_object = (&slf)
      .into_pyobject(slf.py())?
      .to_owned()
      .into_any()
      .unbind();
    let self_assignment = if value.is(&self_object) {
      let slice = slf.inner.as_slice();
      py_check_alloc(slice.len())?;
      let mut copy = StdVec::new();
      copy
        .try_reserve_exact(slice.len())
        .map_err(|_| PyMemoryError::new_err("allocation failed"))?;
      copy.extend_from_slice(slice);
      Some(copy)
    } else {
      None
    };
    slf.inner.py_setitem(index, value, self_assignment)
  }

  fn __iter__(slf: PyRef<'_, Self>) -> PyResult<Py<ByteMutIter>> {
    let slice = slf.inner.as_slice();
    py_check_alloc(slice.len())?;
    let mut data = StdVec::new();
    data
      .try_reserve_exact(slice.len())
      .map_err(|_| PyMemoryError::new_err("allocation failed"))?;
    data.extend_from_slice(slice);
    Py::new(slf.py(), ByteMutIter { data, index: 0 })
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
  fn py_copy(&self) -> PyResult<Self> {
    let slice = self.inner.as_slice();
    py_check_alloc(slice.len())?;
    BytesMut::try_copy_from_slice(slice)
      .map(Self::new)
      .map_err(Into::into)
  }

  #[pyo3(name = "__deepcopy__")]
  fn py_deepcopy(&self, _memo: &Bound<'_, PyAny>) -> PyResult<Self> {
    self.py_copy()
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
    let snapshot = snapshot_bytes_for_pybuffer(slf.inner.as_slice())?;
    // SAFETY: `view` is forwarded directly from Python's `bf_getbuffer` slot.
    unsafe { fill_readonly_pybuffer(py, view, snapshot, flags) }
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
    self.inner.is_inline()
  }

  #[pyo3(name = "is_heap")]
  fn py_is_heap(&self) -> bool {
    !self.inner.is_inline()
  }

  #[pyo3(name = "len")]
  fn py_len(&self) -> usize {
    self.inner.len()
  }

  #[pyo3(name = "is_empty")]
  fn py_is_empty(&self) -> bool {
    self.inner.is_empty()
  }

  #[pyo3(name = "capacity")]
  fn py_capacity(&self) -> usize {
    self.inner.capacity()
  }

  #[pyo3(name = "remaining")]
  fn py_remaining(&self) -> usize {
    self.inner.remaining()
  }

  #[pyo3(name = "remaining_mut")]
  fn py_remaining_mut(&self) -> usize {
    BufMut::remaining_mut(&self.inner)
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

  #[pyo3(name = "reserve")]
  fn py_reserve(&mut self, additional: usize) -> PyResult<()> {
    if additional > self.max_additional() && !BytesMut::GROWS {
      return self.inner.try_reserve(additional).map_err(Into::into);
    }
    py_check_alloc(additional)?;
    self.inner.try_reserve(additional).map_err(Into::into)
  }

  #[pyo3(name = "try_reclaim")]
  fn py_try_reclaim(&mut self, additional: usize) -> bool {
    self.inner.try_reclaim(additional)
  }

  #[pyo3(name = "resize")]
  fn py_resize(&mut self, new_len: usize, value: u8) -> PyResult<()> {
    let additional = new_len.saturating_sub(self.inner.len());
    if additional > self.max_additional() && !BytesMut::GROWS {
      return self.inner.try_resize(new_len, value).map_err(Into::into);
    }
    py_check_alloc(additional)?;
    self.inner.try_resize(new_len, value).map_err(Into::into)
  }

  #[pyo3(name = "extend_from_within")]
  fn py_extend_from_within(
    &mut self,
    start: &Bound<'_, PyAny>,
    end: &Bound<'_, PyAny>,
  ) -> PyResult<()> {
    let (start, end) = py_byte_range(self.inner.len(), start, end)?;
    let count = end - start;
    if count <= self.max_additional() || BytesMut::GROWS {
      py_check_alloc(count)?;
    }
    self
      .inner
      .try_extend_from_within(start..end)
      .map_err(Into::into)
  }

  #[pyo3(name = "split_to")]
  fn py_split_to(&mut self, at: &Bound<'_, PyAny>) -> PyResult<Self> {
    self
      .inner
      .try_split_to(py_offset(at, "at")?)
      .map(Self::new)
      .map_err(Into::into)
  }

  #[pyo3(name = "split_off")]
  fn py_split_off(&mut self, at: &Bound<'_, PyAny>) -> PyResult<Self> {
    self
      .inner
      .try_split_off(py_offset(at, "at")?)
      .map(Self::new)
      .map_err(Into::into)
  }

  #[pyo3(name = "slice")]
  fn py_slice(&self, start: &Bound<'_, PyAny>, end: &Bound<'_, PyAny>) -> PyResult<Self> {
    let (start, end) = py_byte_range(self.inner.len(), start, end)?;
    self.inner.py_slice(start, end).map(Self::new)
  }

  #[pyo3(name = "split")]
  fn py_split(&mut self) -> Self {
    Self::new(self.inner.split())
  }

  #[pyo3(name = "unsplit")]
  fn py_unsplit(&mut self, other: PyRef<'_, Self>) -> PyResult<()> {
    let other_slice = other.inner.as_slice();
    if other_slice.len() <= self.max_additional() || BytesMut::GROWS {
      py_check_alloc(other_slice.len())?;
    }
    self
      .inner
      .try_extend_from_slice(other_slice)
      .map_err(Into::into)
  }

  #[pyo3(name = "freeze")]
  fn py_freeze(&mut self) -> PyResult<PyBytes> {
    let taken = core::mem::take(&mut self.inner);
    match taken.try_freeze() {
      Ok(frozen) => Ok(PyBytes::new(frozen)),
      Err(unfrozen) => match Bytes::try_copy_from_slice(unfrozen.as_slice()) {
        Ok(copied) => Ok(PyBytes::new(copied)),
        Err(err) => {
          self.inner = unfrozen;
          Err(err.into())
        }
      },
    }
  }

  #[pyo3(name = "copy_to_bytes")]
  fn py_copy_to_bytes(&mut self, len: &Bound<'_, PyAny>) -> PyResult<PyBytes> {
    self
      .inner
      .try_copy_to_bytes(py_offset(len, "len")?)
      .map(PyBytes::new)
      .map_err(Into::into)
  }

  // ── Buf getters ────────────────────────────────────────────────────────────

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

  // ── BufMut putters ─────────────────────────────────────────────────────────

  #[pyo3(name = "put_slice")]
  fn py_put_slice(&mut self, src: &Bound<'_, PyAny>) -> PyResult<()> {
    let max_add = self.max_additional();
    let snapshot = py_readable_buffer_snapshot_bounded(src, max_add)?;
    self
      .inner
      .try_extend_from_slice(&snapshot)
      .map_err(Into::into)
  }

  #[pyo3(name = "extend_from_slice")]
  fn py_extend_from_slice(&mut self, src: &Bound<'_, PyAny>) -> PyResult<()> {
    self.py_put_slice(src)
  }

  #[pyo3(name = "put_bytes")]
  fn py_put_bytes(&mut self, val: u8, cnt: usize) -> PyResult<()> {
    if cnt <= self.max_additional() || BytesMut::GROWS {
      py_check_alloc(cnt)?;
    }
    self.inner.try_put_bytes(val, cnt).map_err(Into::into)
  }

  #[pyo3(name = "put_u8")]
  fn py_put_u8(&mut self, value: u8) -> PyResult<()> {
    self.inner.try_put_u8(value).map_err(Into::into)
  }

  #[pyo3(name = "put_i8")]
  fn py_put_i8(&mut self, value: i8) -> PyResult<()> {
    self.inner.try_put_i8(value).map_err(Into::into)
  }

  #[pyo3(name = "put_u16")]
  fn py_put_u16(&mut self, value: u16) -> PyResult<()> {
    self.inner.try_put_u16(value).map_err(Into::into)
  }

  #[pyo3(name = "put_u16_le")]
  fn py_put_u16_le(&mut self, value: u16) -> PyResult<()> {
    self.inner.try_put_u16_le(value).map_err(Into::into)
  }

  #[pyo3(name = "put_i16")]
  fn py_put_i16(&mut self, value: i16) -> PyResult<()> {
    self.inner.try_put_i16(value).map_err(Into::into)
  }

  #[pyo3(name = "put_i16_le")]
  fn py_put_i16_le(&mut self, value: i16) -> PyResult<()> {
    self.inner.try_put_i16_le(value).map_err(Into::into)
  }

  #[pyo3(name = "put_u32")]
  fn py_put_u32(&mut self, value: u32) -> PyResult<()> {
    self.inner.try_put_u32(value).map_err(Into::into)
  }

  #[pyo3(name = "put_u32_le")]
  fn py_put_u32_le(&mut self, value: u32) -> PyResult<()> {
    self.inner.try_put_u32_le(value).map_err(Into::into)
  }

  #[pyo3(name = "put_i32")]
  fn py_put_i32(&mut self, value: i32) -> PyResult<()> {
    self.inner.try_put_i32(value).map_err(Into::into)
  }

  #[pyo3(name = "put_i32_le")]
  fn py_put_i32_le(&mut self, value: i32) -> PyResult<()> {
    self.inner.try_put_i32_le(value).map_err(Into::into)
  }

  #[pyo3(name = "put_f32")]
  fn py_put_f32(&mut self, value: f32) -> PyResult<()> {
    self.inner.try_put_f32(value).map_err(Into::into)
  }

  #[pyo3(name = "put_f32_le")]
  fn py_put_f32_le(&mut self, value: f32) -> PyResult<()> {
    self.inner.try_put_f32_le(value).map_err(Into::into)
  }

  #[pyo3(name = "put_u64")]
  fn py_put_u64(&mut self, value: u64) -> PyResult<()> {
    self.inner.try_put_u64(value).map_err(Into::into)
  }

  #[pyo3(name = "put_u64_le")]
  fn py_put_u64_le(&mut self, value: u64) -> PyResult<()> {
    self.inner.try_put_u64_le(value).map_err(Into::into)
  }

  #[pyo3(name = "put_i64")]
  fn py_put_i64(&mut self, value: i64) -> PyResult<()> {
    self.inner.try_put_i64(value).map_err(Into::into)
  }

  #[pyo3(name = "put_i64_le")]
  fn py_put_i64_le(&mut self, value: i64) -> PyResult<()> {
    self.inner.try_put_i64_le(value).map_err(Into::into)
  }

  #[pyo3(name = "put_f64")]
  fn py_put_f64(&mut self, value: f64) -> PyResult<()> {
    self.inner.try_put_f64(value).map_err(Into::into)
  }

  #[pyo3(name = "put_f64_le")]
  fn py_put_f64_le(&mut self, value: f64) -> PyResult<()> {
    self.inner.try_put_f64_le(value).map_err(Into::into)
  }

  #[pyo3(name = "put_u128")]
  fn py_put_u128(&mut self, value: u128) -> PyResult<()> {
    self.inner.try_put_u128(value).map_err(Into::into)
  }

  #[pyo3(name = "put_u128_le")]
  fn py_put_u128_le(&mut self, value: u128) -> PyResult<()> {
    self.inner.try_put_u128_le(value).map_err(Into::into)
  }

  #[pyo3(name = "put_i128")]
  fn py_put_i128(&mut self, value: i128) -> PyResult<()> {
    self.inner.try_put_i128(value).map_err(Into::into)
  }

  #[pyo3(name = "put_i128_le")]
  fn py_put_i128_le(&mut self, value: i128) -> PyResult<()> {
    self.inner.try_put_i128_le(value).map_err(Into::into)
  }

  #[pyo3(name = "put_uint")]
  fn py_put_uint(&mut self, value: u64, nbytes: usize) -> PyResult<()> {
    self.inner.try_put_uint(value, nbytes).map_err(Into::into)
  }

  #[pyo3(name = "put_uint_le")]
  fn py_put_uint_le(&mut self, value: u64, nbytes: usize) -> PyResult<()> {
    self
      .inner
      .try_put_uint_le(value, nbytes)
      .map_err(Into::into)
  }

  #[pyo3(name = "put_int")]
  fn py_put_int(&mut self, value: i64, nbytes: usize) -> PyResult<()> {
    self.inner.try_put_int(value, nbytes).map_err(Into::into)
  }

  #[pyo3(name = "put_int_le")]
  fn py_put_int_le(&mut self, value: i64, nbytes: usize) -> PyResult<()> {
    self.inner.try_put_int_le(value, nbytes).map_err(Into::into)
  }
}
