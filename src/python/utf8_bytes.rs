use core::{
  ffi::c_int,
  ops::{Deref, DerefMut},
};
#[cfg(packvec_atomic)]
use std::string::String;
use std::{format, string::ToString};

use pyo3::{
  basic::CompareOp,
  exceptions::{PyBufferError, PyMemoryError, PyUnicodeDecodeError, PyValueError},
  ffi,
  prelude::*,
  types::{PyAny, PyBytes as RawPyBytes, PyString},
};

use super::{
  BufferBacking, PySharedBytes, PyUtf8BytesMut, char_offset_to_byte,
  conversions::{extract_utf8_vec, extract_vec_u8},
  fill_readonly_pybuffer, py_char_offset, py_char_range, py_integer_width, py_new_bytes,
  py_new_str, py_offset, py_readable_buffer_snapshot_bounded, py_result, py_str_contains,
  py_str_getitem, py_str_repr, py_str_richcmp, read_utf8_buf, read_utf8_buf_width,
  validate_utf8_advance,
};
use crate::{Buf, TryPutError, Utf8Bytes, Utf8BytesMut};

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

  fn __next__<'py>(mut slf: PyRefMut<'py, Self>) -> PyResult<Option<Bound<'py, PyString>>> {
    let Some(ch) = slf.inner.as_str().chars().next() else {
      return Ok(None);
    };
    let mut buf = [0u8; 4];
    let py_ch = py_new_str(slf.py(), ch.encode_utf8(&mut buf))?;
    slf.inner.advance(ch.len_utf8());
    Ok(Some(py_ch))
  }
}

/// Utf8Bytes
///
/// Immutable shared UTF-8 string, the Python class of `packvec::Utf8Bytes`. Its contents are valid
/// UTF-8 across every constructor, slice, split, and byte-level read. It copies a short Python
/// `str` or UTF-8 `bytes` inline, adopts a longer exact built-in `str` or `bytes` without copying
/// when shared ownership is available (copying subclasses), and exports its UTF-8 bytes as a
/// read-only buffer (`memoryview`) that copies nothing. Lengths and indices count characters, as
/// `str` does; the byte-level methods say so in their names.
#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
#[pyclass(name = "Utf8Bytes", from_py_object)]
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct PySharedUtf8Bytes {
  inner: Utf8Bytes,
}

impl PySharedUtf8Bytes {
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
}

impl From<Utf8Bytes> for PySharedUtf8Bytes {
  #[inline]
  fn from(inner: Utf8Bytes) -> Self {
    Self { inner }
  }
}

impl From<PySharedUtf8Bytes> for Utf8Bytes {
  #[inline]
  fn from(wrapper: PySharedUtf8Bytes) -> Self {
    wrapper.inner
  }
}

impl AsRef<str> for PySharedUtf8Bytes {
  #[inline]
  fn as_ref(&self) -> &str {
    self.inner.as_str()
  }
}

impl AsRef<[u8]> for PySharedUtf8Bytes {
  #[inline]
  fn as_ref(&self) -> &[u8] {
    self.inner.as_bytes()
  }
}

impl AsRef<Utf8Bytes> for PySharedUtf8Bytes {
  #[inline]
  fn as_ref(&self) -> &Utf8Bytes {
    &self.inner
  }
}

impl Deref for PySharedUtf8Bytes {
  type Target = Utf8Bytes;

  #[inline]
  fn deref(&self) -> &Self::Target {
    &self.inner
  }
}

impl DerefMut for PySharedUtf8Bytes {
  #[inline]
  fn deref_mut(&mut self) -> &mut Self::Target {
    &mut self.inner
  }
}

#[pymethods]
impl PySharedUtf8Bytes {
  /// Create a new immutable UTF-8 string, empty or from a `str`.
  ///
  /// Args:
  ///     data: An optional `str`, or a `Utf8Bytes` or `Utf8BytesMut` object.
  #[new]
  #[pyo3(signature = (data = None))]
  fn py_new(data: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
    match data {
      None => Ok(Self::new(Utf8Bytes::new())),
      Some(obj) => extract_utf8_vec(obj).map(Self::new),
    }
  }

  /// Create from a static string.
  ///
  /// Args:
  ///     s: A string to create the bytes from.
  ///
  /// Returns:
  ///     Utf8Bytes: A new immutable UTF-8 bytes object.
  ///
  /// Raises:
  ///     MemoryError: If the requested allocation cannot be satisfied.
  #[staticmethod]
  #[pyo3(name = "from_str")]
  fn py_from_str(s: &Bound<'_, PyString>) -> PyResult<Self> {
    extract_utf8_vec(s.as_any()).map(Self::new)
  }

  /// Create a new immutable UTF-8 string from a bytes-like object that holds valid UTF-8.
  ///
  /// Args:
  ///     data: A bytes-like object (bytes, bytearray, etc.).
  ///
  /// Raises:
  ///     UnicodeDecodeError: If the data is not valid UTF-8.
  #[staticmethod]
  #[pyo3(name = "from_bytes")]
  fn py_from_bytes(data: &Bound<'_, PyAny>) -> PyResult<Self> {
    let py = data.py();
    let raw = extract_vec_u8(data)?;
    Utf8Bytes::from_utf8(raw)
      .map(Self::new)
      .map_err(|err| PyUnicodeDecodeError::new_err_from_utf8(py, err.as_bytes(), err.utf8_error()))
  }

  /// Decode bytes as UTF-8, replacing malformed sequences with `U+FFFD`.
  #[staticmethod]
  #[pyo3(name = "from_bytes_lossy")]
  fn py_from_bytes_lossy(data: &Bound<'_, PyAny>) -> PyResult<Self> {
    let decode_lossy = |raw: &[u8]| -> PyResult<Self> {
      let out_len = crate::utf8::lossy_utf8_len(raw)
        .ok_or_else(|| PyMemoryError::new_err("allocation failed"))?;
      let limit = Utf8Bytes::copy_limit();
      if out_len > limit {
        return Err(
          TryPutError {
            requested: out_len,
            available: limit,
          }
          .into(),
        );
      }
      if out_len <= Utf8Bytes::INLINE_CAPACITY {
        let mut inline = Utf8BytesMut::new();
        crate::utf8::write_lossy_utf8(raw, |piece| inline.push_str(piece));
        debug_assert_eq!(inline.len(), out_len);
        return Ok(Self::new(inline.freeze()));
      }
      #[cfg(packvec_atomic)]
      {
        let mut replaced = String::new();
        replaced
          .try_reserve_exact(out_len)
          .map_err(|_| PyMemoryError::new_err("allocation failed"))?;
        crate::utf8::write_lossy_utf8(raw, |piece| replaced.push_str(piece));
        debug_assert_eq!(replaced.len(), out_len);
        Utf8Bytes::try_from_string(replaced)
          .map(Self::new)
          .map_err(|left| {
            TryPutError {
              requested: left.len(),
              available: limit,
            }
            .into()
          })
      }
      #[cfg(not(packvec_atomic))]
      {
        unreachable!("without shared storage, copy_limit equals INLINE_CAPACITY")
      }
    };

    let limit = Utf8Bytes::copy_limit();
    if let Ok(raw_bytes) = data.cast::<RawPyBytes>() {
      let slice = raw_bytes.as_bytes();
      if slice.len() > limit {
        return Err(
          TryPutError {
            requested: slice.len(),
            available: limit,
          }
          .into(),
        );
      }
      if crate::utf8::validate_utf8(slice).is_ok() {
        let raw = extract_vec_u8(data)?;
        return Utf8Bytes::from_utf8(raw).map(Self::new).map_err(Into::into);
      }
      return decode_lossy(slice);
    }
    let snapshot = py_readable_buffer_snapshot_bounded(data, limit)?;
    if snapshot.len() <= Utf8Bytes::INLINE_CAPACITY {
      if let Ok(valid) = crate::utf8::validate_utf8(&snapshot) {
        return Utf8Bytes::try_copy_from_str(valid)
          .map(Self::new)
          .map_err(Into::into);
      }
      return decode_lossy(&snapshot);
    }
    #[cfg(packvec_atomic)]
    let snapshot = match Utf8Bytes::try_from(snapshot) {
      Ok(utf8) => return Ok(Self::new(utf8)),
      Err(err) => err.into_bytes(),
    };
    decode_lossy(&snapshot)
  }

  /// Return the contents as a Python string.
  fn __str__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyString>> {
    py_new_str(py, self.inner.as_str())
  }

  /// Return a representation that names the class, as `Utf8Bytes("...")`.
  fn __repr__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyString>> {
    py_str_repr(py, "Utf8Bytes", self.inner.as_str())
  }

  /// Return the number of Unicode scalar values.
  fn __len__(&self) -> usize {
    self.inner.as_str().chars().count()
  }

  /// Return whether the bytes are non-empty.
  fn __bool__(&self) -> bool {
    !self.inner.is_empty()
  }

  #[allow(non_upper_case_globals)]
  const __hash__: Option<Py<PyAny>> = None;

  /// Check if a substring is contained.
  fn __contains__(&self, item: &Bound<'_, PyAny>) -> PyResult<bool> {
    py_str_contains(self.inner.as_str(), item)
  }

  /// Support Unicode-character indexing and slicing.
  fn __getitem__(&self, index: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    py_str_getitem(self.inner.as_str(), index)
  }

  /// Perform rich comparisons with native string semantics.
  fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: CompareOp) -> PyResult<Py<PyAny>> {
    py_str_richcmp(self.inner.as_str(), other, op)
  }

  /// Iterate over the characters of the bytes.
  fn __iter__(slf: PyRef<'_, Self>) -> PyResult<Py<Utf8Iter>> {
    Py::new(
      slf.py(),
      Utf8Iter {
        inner: slf.inner.clone(),
      },
    )
  }

  /// Return the UTF-8 bytes as a Python `bytes` object.
  fn __bytes__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, RawPyBytes>> {
    py_new_bytes(py, self.inner.as_bytes())
  }

  /// Support copy.copy.
  #[pyo3(name = "__copy__")]
  fn py_copy(&self) -> Self {
    self.clone()
  }

  /// Support copy.deepcopy.
  #[pyo3(name = "__deepcopy__")]
  fn py_deepcopy(&self, _memo: &Bound<'_, PyAny>) -> Self {
    self.clone()
  }

  /// Support pickling via `pickle.dumps` / `pickle.loads`.
  fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, (Py<PyString>,))> {
    let cls = py.get_type::<Self>();
    let from_str = cls.getattr("from_str")?;
    let data = py_new_str(py, self.inner.as_str())?;
    Ok((from_str.unbind(), (data.unbind(),)))
  }

  unsafe fn __getbuffer__(
    slf: Bound<'_, Self>,
    view: *mut ffi::Py_buffer,
    flags: c_int,
  ) -> PyResult<()> {
    // The object is borrowed in `backing`, which runs after `fill_readonly_pybuffer` has cleared
    // `view->obj`, and not by a `PyRef` receiver, whose failure would return before that.
    let backing = || -> PyResult<BufferBacking> {
      let this = slf
        .try_borrow()
        .map_err(|error| PyBufferError::new_err(error.to_string()))?;
      Ok(BufferBacking::Shared(this.inner.clone().into_bytes()))
    };
    // SAFETY: `view` is forwarded directly from Python's `bf_getbuffer` slot.
    unsafe { fill_readonly_pybuffer(slf.py(), view, flags, backing) }
  }

  /// Return the contents as a Python `str`.
  #[pyo3(name = "as_str")]
  fn py_as_str<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyString>> {
    py_new_str(py, self.inner.as_str())
  }

  /// Return the UTF-8 encoding of the contents as Python `bytes`.
  #[pyo3(name = "as_bytes")]
  fn py_as_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, RawPyBytes>> {
    py_new_bytes(py, self.inner.as_bytes())
  }

  /// Move the contents into a raw `Bytes` object, leaving this string empty.
  #[pyo3(name = "into_bytes")]
  fn py_into_bytes(&mut self, py: Python<'_>) -> PyResult<Py<PySharedBytes>> {
    py_result(py, || {
      Ok(PySharedBytes::new(
        core::mem::take(&mut self.inner).into_bytes(),
      ))
    })
  }

  /// Return an independent mutable copy of the currently visible string.
  #[pyo3(name = "to_mutable")]
  fn py_to_mutable(&self) -> PyResult<PyUtf8BytesMut> {
    Utf8BytesMut::try_copy_from_str(self.inner.as_str())
      .map(PyUtf8BytesMut::new)
      .map_err(Into::into)
  }

  /// Return the number of Unicode scalar values.
  #[pyo3(name = "char_len")]
  fn py_char_len(&self) -> usize {
    self.inner.as_str().chars().count()
  }

  /// Return the length in bytes.
  #[pyo3(name = "byte_len")]
  fn py_byte_len(&self) -> usize {
    self.inner.len()
  }

  /// Return `True` when the string is empty.
  #[pyo3(name = "is_empty")]
  fn py_is_empty(&self) -> bool {
    self.inner.is_empty()
  }

  /// Return whether the bytes are stored inline.
  #[pyo3(name = "is_inline")]
  fn py_is_inline(&self) -> bool {
    self.inner.as_inner().layout.is_inline()
  }

  /// Return whether the bytes are stored on the heap.
  #[pyo3(name = "is_heap")]
  fn py_is_heap(&self) -> bool {
    !self.inner.as_inner().layout.is_inline()
  }

  /// Check whether this object alone holds its storage, so that it could become mutable
  /// without copying. Inline storage is always unique.
  #[pyo3(name = "is_unique")]
  fn py_is_unique(&self) -> bool {
    self.inner.is_unique()
  }

  /// Return the number of bytes remaining for reading.
  ///
  /// Returns:
  ///     int: Number of bytes available for reading.
  #[pyo3(name = "remaining_bytes")]
  fn py_remaining_bytes(&self) -> usize {
    self.inner.len()
  }

  /// Return `True` when any bytes remain readable.
  #[pyo3(name = "has_remaining")]
  fn py_has_remaining(&self) -> bool {
    !self.inner.is_empty()
  }

  /// Clear the string, removing all characters.
  #[pyo3(name = "clear")]
  fn py_clear(&mut self) {
    self.inner.clear();
  }

  /// Remove and return the final Unicode scalar value, or `None` when empty.
  #[pyo3(name = "pop")]
  fn py_pop<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyString>>> {
    let Some(ch) = self.inner.as_str().chars().next_back() else {
      return Ok(None);
    };
    let mut buf = [0u8; 4];
    let py_ch = py_new_str(py, ch.encode_utf8(&mut buf))?;
    let popped = self.inner.pop();
    debug_assert_eq!(popped, Some(ch));
    Ok(Some(py_ch))
  }

  /// Keep the first `new_len` characters, or the whole string when it is shorter.
  ///
  /// Args:
  ///     new_len: The number of characters to keep.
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

  /// Keep the first `new_len` bytes, which must end on a character boundary.
  ///
  /// Args:
  ///     new_len: The number of bytes to keep.
  ///
  /// Raises:
  ///     ValueError: If `new_len` falls inside a character.
  #[pyo3(name = "truncate_bytes")]
  fn py_truncate_bytes(&mut self, new_len: &Bound<'_, PyAny>) -> PyResult<()> {
    let byte_len = py_offset(new_len, "new_len")?;
    self.inner.try_truncate(byte_len).map_err(Into::into)
  }

  /// Advance the read cursor by the specified number of bytes.
  ///
  /// Args:
  ///     cnt: Number of bytes to advance.
  ///
  /// Raises:
  ///     BufferError: If `cnt` exceeds available data.
  ///     ValueError: If it would end inside a UTF-8 character.
  #[pyo3(name = "advance_bytes")]
  fn py_advance_bytes(&mut self, cnt: &Bound<'_, PyAny>) -> PyResult<()> {
    let cnt = py_offset(cnt, "cnt")?;
    validate_utf8_advance(self.inner.as_str(), cnt)?;
    self.inner.advance(cnt);
    Ok(())
  }

  /// Split at the given Unicode scalar value (character) offset.
  ///
  /// Args:
  ///     at: The split offset in Unicode scalar values (characters).
  ///
  /// Returns:
  ///     Utf8Bytes: The content before the split point.
  ///
  /// Raises:
  ///     IndexError: If `at` is out of range.
  #[pyo3(name = "split_to_chars")]
  fn py_split_to_chars(&mut self, py: Python<'_>, at: &Bound<'_, PyAny>) -> PyResult<Py<Self>> {
    let byte_at = py_char_offset(self.inner.as_str(), at, "split index")?;
    py_result(py, || {
      self
        .inner
        .try_split_to(byte_at)
        .map(Self::new)
        .map_err(Into::into)
    })
  }

  /// Split at the given Unicode scalar value (character) offset, returning the tail.
  ///
  /// Args:
  ///     at: The split offset in Unicode scalar values (characters).
  ///
  /// Returns:
  ///     Utf8Bytes: The content after the split point.
  ///
  /// Raises:
  ///     IndexError: If `at` is out of range.
  #[pyo3(name = "split_off_chars")]
  fn py_split_off_chars(&mut self, py: Python<'_>, at: &Bound<'_, PyAny>) -> PyResult<Py<Self>> {
    let byte_at = py_char_offset(self.inner.as_str(), at, "split index")?;
    py_result(py, || {
      self
        .inner
        .try_split_off(byte_at)
        .map(Self::new)
        .map_err(Into::into)
    })
  }

  /// Return a sub-slice of the bytes.
  ///
  /// Args:
  ///     start: The start offset in Unicode scalar values (characters, inclusive).
  ///     end: The end offset in Unicode scalar values (characters, exclusive).
  ///
  /// Returns:
  ///     Utf8Bytes: A new bytes object containing the specified range.
  ///
  /// Raises:
  ///     ValueError: If `start` exceeds `end`.
  ///     IndexError: If either offset is out of range.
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

  /// Read an unsigned 8-bit integer from the underlying bytes.
  ///
  /// Raises:
  ///     BufferError: If fewer than 1 byte remains.
  ///     ValueError: If consuming it would end inside a UTF-8 character.
  #[pyo3(name = "get_u8")]
  fn py_get_u8(&mut self) -> PyResult<u8> {
    read_utf8_buf!(self, 1, get_u8)
  }

  /// Read a signed 8-bit integer from the underlying bytes.
  ///
  /// Raises:
  ///     BufferError: If fewer than 1 byte remains.
  ///     ValueError: If consuming it would end inside a UTF-8 character.
  #[pyo3(name = "get_i8")]
  fn py_get_i8(&mut self) -> PyResult<i8> {
    read_utf8_buf!(self, 1, get_i8)
  }

  /// Read an unsigned 16-bit integer in big-endian byte order.
  ///
  /// Raises:
  ///     BufferError: If fewer than 2 bytes remain.
  ///     ValueError: If consuming them would end inside a UTF-8 character.
  #[pyo3(name = "get_u16")]
  fn py_get_u16(&mut self) -> PyResult<u16> {
    read_utf8_buf!(self, 2, get_u16)
  }

  /// Read an unsigned 16-bit integer in little-endian byte order.
  ///
  /// Raises:
  ///     BufferError: If fewer than 2 bytes remain.
  ///     ValueError: If consuming them would end inside a UTF-8 character.
  #[pyo3(name = "get_u16_le")]
  fn py_get_u16_le(&mut self) -> PyResult<u16> {
    read_utf8_buf!(self, 2, get_u16_le)
  }

  /// Read a signed 16-bit integer in big-endian byte order.
  ///
  /// Raises:
  ///     BufferError: If fewer than 2 bytes remain.
  ///     ValueError: If consuming them would end inside a UTF-8 character.
  #[pyo3(name = "get_i16")]
  fn py_get_i16(&mut self) -> PyResult<i16> {
    read_utf8_buf!(self, 2, get_i16)
  }

  /// Read a signed 16-bit integer in little-endian byte order.
  ///
  /// Raises:
  ///     BufferError: If fewer than 2 bytes remain.
  ///     ValueError: If consuming them would end inside a UTF-8 character.
  #[pyo3(name = "get_i16_le")]
  fn py_get_i16_le(&mut self) -> PyResult<i16> {
    read_utf8_buf!(self, 2, get_i16_le)
  }

  /// Read an unsigned 32-bit integer in big-endian byte order.
  ///
  /// Raises:
  ///     BufferError: If fewer than 4 bytes remain.
  ///     ValueError: If consuming them would end inside a UTF-8 character.
  #[pyo3(name = "get_u32")]
  fn py_get_u32(&mut self) -> PyResult<u32> {
    read_utf8_buf!(self, 4, get_u32)
  }

  /// Read an unsigned 32-bit integer in little-endian byte order.
  ///
  /// Raises:
  ///     BufferError: If fewer than 4 bytes remain.
  ///     ValueError: If consuming them would end inside a UTF-8 character.
  #[pyo3(name = "get_u32_le")]
  fn py_get_u32_le(&mut self) -> PyResult<u32> {
    read_utf8_buf!(self, 4, get_u32_le)
  }

  /// Read a signed 32-bit integer in big-endian byte order.
  ///
  /// Raises:
  ///     BufferError: If fewer than 4 bytes remain.
  ///     ValueError: If consuming them would end inside a UTF-8 character.
  #[pyo3(name = "get_i32")]
  fn py_get_i32(&mut self) -> PyResult<i32> {
    read_utf8_buf!(self, 4, get_i32)
  }

  /// Read a signed 32-bit integer in little-endian byte order.
  ///
  /// Raises:
  ///     BufferError: If fewer than 4 bytes remain.
  ///     ValueError: If consuming them would end inside a UTF-8 character.
  #[pyo3(name = "get_i32_le")]
  fn py_get_i32_le(&mut self) -> PyResult<i32> {
    read_utf8_buf!(self, 4, get_i32_le)
  }

  /// Read a 32-bit floating point number in big-endian byte order.
  ///
  /// Raises:
  ///     BufferError: If fewer than 4 bytes remain.
  ///     ValueError: If consuming them would end inside a UTF-8 character.
  #[pyo3(name = "get_f32")]
  fn py_get_f32(&mut self) -> PyResult<f32> {
    read_utf8_buf!(self, 4, get_f32)
  }

  /// Read a 32-bit floating point number in little-endian byte order.
  ///
  /// Raises:
  ///     BufferError: If fewer than 4 bytes remain.
  ///     ValueError: If consuming them would end inside a UTF-8 character.
  #[pyo3(name = "get_f32_le")]
  fn py_get_f32_le(&mut self) -> PyResult<f32> {
    read_utf8_buf!(self, 4, get_f32_le)
  }

  /// Read an unsigned 64-bit integer in big-endian byte order.
  ///
  /// Raises:
  ///     BufferError: If fewer than 8 bytes remain.
  ///     ValueError: If consuming them would end inside a UTF-8 character.
  #[pyo3(name = "get_u64")]
  fn py_get_u64(&mut self) -> PyResult<u64> {
    read_utf8_buf!(self, 8, get_u64)
  }

  /// Read an unsigned 64-bit integer in little-endian byte order.
  ///
  /// Raises:
  ///     BufferError: If fewer than 8 bytes remain.
  ///     ValueError: If consuming them would end inside a UTF-8 character.
  #[pyo3(name = "get_u64_le")]
  fn py_get_u64_le(&mut self) -> PyResult<u64> {
    read_utf8_buf!(self, 8, get_u64_le)
  }

  /// Read a signed 64-bit integer in big-endian byte order.
  ///
  /// Raises:
  ///     BufferError: If fewer than 8 bytes remain.
  ///     ValueError: If consuming them would end inside a UTF-8 character.
  #[pyo3(name = "get_i64")]
  fn py_get_i64(&mut self) -> PyResult<i64> {
    read_utf8_buf!(self, 8, get_i64)
  }

  /// Read a signed 64-bit integer in little-endian byte order.
  ///
  /// Raises:
  ///     BufferError: If fewer than 8 bytes remain.
  ///     ValueError: If consuming them would end inside a UTF-8 character.
  #[pyo3(name = "get_i64_le")]
  fn py_get_i64_le(&mut self) -> PyResult<i64> {
    read_utf8_buf!(self, 8, get_i64_le)
  }

  /// Read a 64-bit floating point number in big-endian byte order.
  ///
  /// Raises:
  ///     BufferError: If fewer than 8 bytes remain.
  ///     ValueError: If consuming them would end inside a UTF-8 character.
  #[pyo3(name = "get_f64")]
  fn py_get_f64(&mut self) -> PyResult<f64> {
    read_utf8_buf!(self, 8, get_f64)
  }

  /// Read a 64-bit floating point number in little-endian byte order.
  ///
  /// Raises:
  ///     BufferError: If fewer than 8 bytes remain.
  ///     ValueError: If consuming them would end inside a UTF-8 character.
  #[pyo3(name = "get_f64_le")]
  fn py_get_f64_le(&mut self) -> PyResult<f64> {
    read_utf8_buf!(self, 8, get_f64_le)
  }

  /// Read an unsigned 128-bit integer in big-endian byte order.
  ///
  /// Raises:
  ///     BufferError: If fewer than 16 bytes remain.
  ///     ValueError: If consuming them would end inside a UTF-8 character.
  #[pyo3(name = "get_u128")]
  fn py_get_u128(&mut self) -> PyResult<u128> {
    read_utf8_buf!(self, 16, get_u128)
  }

  /// Read an unsigned 128-bit integer in little-endian byte order.
  ///
  /// Raises:
  ///     BufferError: If fewer than 16 bytes remain.
  ///     ValueError: If consuming them would end inside a UTF-8 character.
  #[pyo3(name = "get_u128_le")]
  fn py_get_u128_le(&mut self) -> PyResult<u128> {
    read_utf8_buf!(self, 16, get_u128_le)
  }

  /// Read a signed 128-bit integer in big-endian byte order.
  ///
  /// Raises:
  ///     BufferError: If fewer than 16 bytes remain.
  ///     ValueError: If consuming them would end inside a UTF-8 character.
  #[pyo3(name = "get_i128")]
  fn py_get_i128(&mut self) -> PyResult<i128> {
    read_utf8_buf!(self, 16, get_i128)
  }

  /// Read a signed 128-bit integer in little-endian byte order.
  ///
  /// Raises:
  ///     BufferError: If fewer than 16 bytes remain.
  ///     ValueError: If consuming them would end inside a UTF-8 character.
  #[pyo3(name = "get_i128_le")]
  fn py_get_i128_le(&mut self) -> PyResult<i128> {
    read_utf8_buf!(self, 16, get_i128_le)
  }

  /// Read an unsigned integer spanning `nbytes` in big-endian byte order.
  ///
  /// Raises:
  ///     ValueError: If `nbytes` is outside 0-8.
  ///     BufferError: If fewer than `nbytes` bytes remain.
  ///     ValueError: If consuming them would end inside a UTF-8 character.
  #[pyo3(name = "get_uint")]
  fn py_get_uint(&mut self, nbytes: &Bound<'_, PyAny>) -> PyResult<u64> {
    read_utf8_buf_width!(self, nbytes, get_uint)
  }

  /// Read an unsigned integer spanning `nbytes` in little-endian byte order.
  ///
  /// Raises:
  ///     ValueError: If `nbytes` is outside 0-8.
  ///     BufferError: If fewer than `nbytes` bytes remain.
  ///     ValueError: If consuming them would end inside a UTF-8 character.
  #[pyo3(name = "get_uint_le")]
  fn py_get_uint_le(&mut self, nbytes: &Bound<'_, PyAny>) -> PyResult<u64> {
    read_utf8_buf_width!(self, nbytes, get_uint_le)
  }

  /// Read a signed integer spanning `nbytes` in big-endian byte order.
  ///
  /// Raises:
  ///     ValueError: If `nbytes` is outside 0-8.
  ///     BufferError: If fewer than `nbytes` bytes remain.
  ///     ValueError: If consuming them would end inside a UTF-8 character.
  #[pyo3(name = "get_int")]
  fn py_get_int(&mut self, nbytes: &Bound<'_, PyAny>) -> PyResult<i64> {
    read_utf8_buf_width!(self, nbytes, get_int)
  }

  /// Read a signed integer spanning `nbytes` in little-endian byte order.
  ///
  /// Raises:
  ///     ValueError: If `nbytes` is outside 0-8.
  ///     BufferError: If fewer than `nbytes` bytes remain.
  ///     ValueError: If consuming them would end inside a UTF-8 character.
  #[pyo3(name = "get_int_le")]
  fn py_get_int_le(&mut self, nbytes: &Bound<'_, PyAny>) -> PyResult<i64> {
    read_utf8_buf_width!(self, nbytes, get_int_le)
  }
}
