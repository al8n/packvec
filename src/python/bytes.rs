use core::{
  ffi::c_int,
  ops::{Deref, DerefMut},
};
use std::string::ToString;

use pyo3::{
  basic::CompareOp,
  exceptions::PyBufferError,
  ffi,
  prelude::*,
  types::{PyAny, PyBytes as RawPyBytes, PyString},
};

use super::{
  BufferBacking, PyBufExt, PyBytesMut, conversions::extract_vec_u8, fill_readonly_pybuffer,
  py_byte_range, py_bytes_repr, py_new_bytes, py_offset, py_raw_str, py_result,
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

/// Bytes
///
/// Immutable shared byte buffer, the Python class of `packvec::Bytes`. It stores short
/// contents inline, copying a short Python `bytes` inline too, adopts a longer exact built-in
/// `bytes` without copying when shared ownership is available (copying `bytes` subclasses), and
/// shares heap storage between its slices and splits. All `Buf` getters (such as `get_u16_le`) are
/// available, along with rich comparisons, slicing, and a read-only buffer export (`memoryview`)
/// that copies nothing.
#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
#[pyclass(name = "Bytes", from_py_object)]
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct PySharedBytes {
  inner: Bytes,
}

impl PySharedBytes {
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

impl From<Bytes> for PySharedBytes {
  #[inline]
  fn from(inner: Bytes) -> Self {
    Self { inner }
  }
}

impl From<PySharedBytes> for Bytes {
  #[inline]
  fn from(wrapper: PySharedBytes) -> Self {
    wrapper.inner
  }
}

impl AsRef<[u8]> for PySharedBytes {
  #[inline]
  fn as_ref(&self) -> &[u8] {
    self.inner.as_slice()
  }
}

impl AsRef<Bytes> for PySharedBytes {
  #[inline]
  fn as_ref(&self) -> &Bytes {
    &self.inner
  }
}

impl Deref for PySharedBytes {
  type Target = Bytes;

  #[inline]
  fn deref(&self) -> &Self::Target {
    &self.inner
  }
}

impl DerefMut for PySharedBytes {
  #[inline]
  fn deref_mut(&mut self) -> &mut Self::Target {
    &mut self.inner
  }
}

#[pymethods]
impl PySharedBytes {
  /// Create a new immutable bytes object, empty or from a bytes-like object.
  ///
  /// Args:
  ///     data: An optional bytes-like object, taken as `from_bytes` takes it.
  #[new]
  #[pyo3(signature = (data = None))]
  fn py_new(data: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
    match data {
      None => Ok(Self::new(Bytes::new())),
      Some(obj) => Self::py_from_bytes(obj),
    }
  }

  /// Create a new immutable bytes object from a bytes-like object.
  ///
  /// Contents that fit inline are copied inline. A longer `Bytes` object is shared, and a longer
  /// exact built-in Python `bytes` adopted where shared ownership is available, both without
  /// copying. Any other object (including a `bytes` subclass) is copied.
  ///
  /// Args:
  ///     data: A bytes-like object (bytes, bytearray, etc.).
  ///
  /// Returns:
  ///     Bytes: A new immutable bytes object holding the data.
  ///
  /// Raises:
  ///     MemoryError: If the requested allocation cannot be satisfied.
  ///
  /// Example:
  ///     >>> b = Bytes.from_bytes(b"Hello")
  ///     >>> bytes(b)
  ///     b'Hello'
  #[staticmethod]
  #[pyo3(name = "from_bytes")]
  fn py_from_bytes(data: &Bound<'_, PyAny>) -> PyResult<Self> {
    extract_vec_u8(data).map(Self::new)
  }

  /// Create a new immutable bytes object from a UTF-8 string.
  ///
  /// Encodes the string as UTF-8 bytes and creates an immutable bytes object containing them.
  ///
  /// Args:
  ///     s: A string to encode as UTF-8.
  ///
  /// Returns:
  ///     Bytes: A new immutable bytes object containing the UTF-8 encoded string.
  ///
  /// Raises:
  ///     MemoryError: If the requested allocation cannot be satisfied.
  ///
  /// Example:
  ///     >>> b = Bytes.from_utf8("Hello")
  ///     >>> bytes(b)
  ///     b'Hello'
  #[staticmethod]
  #[pyo3(name = "from_utf8")]
  fn py_from_utf8(s: &str) -> PyResult<Self> {
    if let Some(inline) = Bytes::try_from_slice(s.as_bytes()) {
      return Ok(Self::new(inline));
    }
    #[cfg(packvec_atomic)]
    {
      let limit = Bytes::copy_limit();
      let copy = super::bounded_copy(s.as_bytes(), limit)?;
      Bytes::try_from_vec(copy).map(Self::new).map_err(|error| {
        crate::TryPutError {
          requested: error.unfit().len(),
          available: limit,
        }
        .into()
      })
    }
    #[cfg(not(packvec_atomic))]
    {
      Bytes::try_copy_from_slice(s.as_bytes())
        .map(Self::new)
        .map_err(Into::into)
    }
  }

  /// Create a new immutable bytes object from a UTF-8 string, as `from_utf8` does.
  #[staticmethod]
  #[pyo3(name = "from_str")]
  fn py_from_str(s: &str) -> PyResult<Self> {
    Self::py_from_utf8(s)
  }

  /// Return the contents as a Python `bytes` object.
  fn __bytes__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, RawPyBytes>> {
    self.inner.py_bytes(py)
  }

  /// Return `True` when any bytes remain readable.
  fn __bool__(&self) -> bool {
    !self.inner.is_empty()
  }

  #[allow(non_upper_case_globals)]
  const __hash__: Option<Py<PyAny>> = None;

  /// Return the number of remaining readable bytes.
  fn __len__(&self) -> usize {
    self.inner.len()
  }

  /// Check membership of a byte or bytes-like object.
  fn __contains__(&self, item: &Bound<'_, PyAny>) -> PyResult<bool> {
    self.inner.py_contains(item)
  }

  /// Support indexing and slicing of the bytes.
  fn __getitem__(&self, index: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    self.inner.py_getitem(index)
  }

  /// Iterate over the readable bytes.
  fn __iter__(slf: PyRef<'_, Self>) -> PyResult<Py<ByteIter>> {
    Py::new(
      slf.py(),
      ByteIter {
        inner: slf.inner.clone(),
      },
    )
  }

  /// Perform rich comparisons (`==`, `<`, etc.) with other byte sequences.
  fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: CompareOp) -> PyResult<Py<PyAny>> {
    self.inner.py_richcmp(other, op)
  }

  /// Return the same total representation as `str(bytes(self))`.
  fn __str__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyString>> {
    py_raw_str(self.inner.as_slice(), py)
  }

  /// Return a representation that names the class, as `Bytes(b"...")`.
  fn __repr__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyString>> {
    py_bytes_repr(py, "Bytes", self.inner.as_slice())
  }

  /// Support `copy.copy`, returning a shallow copy.
  #[pyo3(name = "__copy__")]
  fn py_copy(&self) -> Self {
    self.clone()
  }

  /// Support `copy.deepcopy`, returning a new `Bytes` clone.
  #[pyo3(name = "__deepcopy__")]
  fn py_deepcopy(&self, _memo: &Bound<'_, PyAny>) -> Self {
    self.clone()
  }

  /// Support pickling via `pickle.dumps` / `pickle.loads`.
  ///
  /// Returns a `(constructor, args)` tuple so that
  /// `pickle.loads(pickle.dumps(b))` reconstructs the object.
  fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, (Py<RawPyBytes>,))> {
    let cls = py.get_type::<Self>();
    let from_bytes = cls.getattr("from_bytes")?;
    let data = py_new_bytes(py, self.inner.as_slice())?;
    Ok((from_bytes.unbind(), (data.unbind(),)))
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
      Ok(BufferBacking::Shared(this.inner.clone()))
    };
    // SAFETY: `view` is forwarded directly from Python's `bf_getbuffer` slot.
    unsafe { fill_readonly_pybuffer(slf.py(), view, flags, backing) }
  }

  /// Return the buffer contents as Python bytes.
  ///
  /// This returns a view of the remaining readable data in the buffer
  /// (from the current cursor position to the end).
  ///
  /// Returns:
  ///     bytes: The buffer contents as a bytes object.
  #[pyo3(name = "as_bytes")]
  fn py_as_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, RawPyBytes>> {
    self.inner.py_bytes(py)
  }

  /// Convert the buffer contents to a UTF-8 string.
  ///
  /// This validates that all bytes in the buffer (from the current cursor
  /// position to the end) are valid UTF-8 and returns a string.
  ///
  /// Returns:
  ///     str: The buffer contents as a UTF-8 string.
  ///
  /// Raises:
  ///     UnicodeDecodeError: If the buffer contains invalid UTF-8.
  #[pyo3(name = "decode_utf8")]
  fn py_decode_utf8<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyString>> {
    self.inner.py_to_string(py)
  }

  /// Check if the bytes are using inline storage.
  ///
  /// Short byte sequences (up to 30 bytes on 64-bit targets and 14 on 32-bit ones) are stored inline.
  /// Longer ones are stored on the heap.
  ///
  /// Returns:
  ///     bool: True if the bytes are stored inline, False if on the heap.
  ///
  /// Example:
  ///     >>> small = Bytes.from_bytes(b"small")
  ///     >>> small.is_inline()
  ///     True
  ///     >>> large = Bytes.from_bytes(b"x" * 100)
  ///     >>> large.is_inline()
  ///     False
  #[pyo3(name = "is_inline")]
  fn py_is_inline(&self) -> bool {
    self.inner.layout.is_inline()
  }

  /// Check if the bytes are using heap storage.
  ///
  /// Byte sequences longer than the inline capacity are stored on the heap.
  /// This is the opposite of `is_inline()`.
  ///
  /// Returns:
  ///     bool: True if the bytes are on the heap, False if inline.
  ///
  /// Example:
  ///     >>> large = Bytes.from_bytes(b"x" * 100)
  ///     >>> large.is_heap()
  ///     True
  #[pyo3(name = "is_heap")]
  fn py_is_heap(&self) -> bool {
    !self.inner.layout.is_inline()
  }

  /// Check whether this object alone holds its storage, so that it could become mutable
  /// without copying. Inline storage is always unique.
  ///
  /// Returns:
  ///     bool: True if no other object shares the storage.
  #[pyo3(name = "is_unique")]
  fn py_is_unique(&self) -> bool {
    self.inner.is_unique()
  }

  /// Return the number of remaining readable bytes, as `len(b)` does.
  #[pyo3(name = "len")]
  fn py_len(&self) -> usize {
    self.inner.len()
  }

  /// Return `True` when no bytes remain readable.
  #[pyo3(name = "is_empty")]
  fn py_is_empty(&self) -> bool {
    self.inner.is_empty()
  }

  /// Returns the number of bytes remaining to be read from the buffer.
  ///
  /// Returns:
  ///     int: Number of bytes available for reading.
  #[pyo3(name = "remaining")]
  fn py_remaining(&self) -> usize {
    self.inner.remaining()
  }

  /// Return `True` when any bytes remain readable.
  #[pyo3(name = "has_remaining")]
  fn py_has_remaining(&self) -> bool {
    self.inner.has_remaining()
  }

  /// Clear the buffer, removing all data.
  #[pyo3(name = "clear")]
  fn py_clear(&mut self) {
    self.inner.clear();
  }

  /// Truncate the buffer to the specified length.
  ///
  /// If the new length is greater than the current length, this has no effect.
  ///
  /// Args:
  ///     len: The new length of the buffer.
  #[pyo3(name = "truncate")]
  fn py_truncate(&mut self, len: &Bound<'_, PyAny>) -> PyResult<()> {
    self.inner.truncate(py_offset(len, "len")?);
    Ok(())
  }

  /// Advance the read cursor by the specified number of bytes.
  ///
  /// Args:
  ///     cnt: Number of bytes to advance.
  ///
  /// Raises:
  ///     BufferError: If trying to advance beyond available data.
  #[pyo3(name = "advance")]
  fn py_advance(&mut self, cnt: &Bound<'_, PyAny>) -> PyResult<()> {
    self.inner.py_advance(py_offset(cnt, "cnt")?)
  }

  /// Split the buffer at the given position, returning the head.
  ///
  /// After this operation, `self` will contain bytes from `[at..]`,
  /// and the returned buffer will contain bytes from `[..at]`.
  ///
  /// Args:
  ///     at: The position at which to split the buffer.
  ///
  /// Returns:
  ///     Bytes: A new buffer containing bytes from `[..at]`.
  ///
  /// Raises:
  ///     IndexError: If `at` is greater than the buffer length.
  ///
  /// Example:
  ///     >>> buf = Bytes.from_bytes(b"hello world")
  ///     >>> head = buf.split_to(5)
  ///     >>> bytes(head)
  ///     b'hello'
  ///     >>> bytes(buf)
  ///     b' world'
  #[pyo3(name = "split_to")]
  fn py_split_to(&mut self, py: Python<'_>, at: &Bound<'_, PyAny>) -> PyResult<Py<Self>> {
    let at = py_offset(at, "at")?;
    py_result(py, || self.inner.py_split_to(at).map(Self::new))
  }

  /// Split the buffer at the given position, returning the tail.
  ///
  /// After this operation, `self` will contain bytes from `[..at]`,
  /// and the returned buffer will contain bytes from `[at..]`.
  ///
  /// Args:
  ///     at: The position at which to split the buffer.
  ///
  /// Returns:
  ///     Bytes: A new buffer containing bytes from `[at..]`.
  ///
  /// Raises:
  ///     IndexError: If `at` is greater than the buffer length.
  ///
  /// Example:
  ///     >>> buf = Bytes.from_bytes(b"hello world")
  ///     >>> tail = buf.split_off(6)
  ///     >>> bytes(buf)
  ///     b'hello '
  ///     >>> bytes(tail)
  ///     b'world'
  #[pyo3(name = "split_off")]
  fn py_split_off(&mut self, py: Python<'_>, at: &Bound<'_, PyAny>) -> PyResult<Py<Self>> {
    let at = py_offset(at, "at")?;
    py_result(py, || self.inner.py_split_off(at).map(Self::new))
  }

  /// Get a slice of the buffer as a new Bytes.
  ///
  /// The result shares the storage of a heap-backed buffer, and an empty range or an
  /// inline buffer is copied.
  ///
  /// Args:
  ///     start: The start position (inclusive).
  ///     end: The end position (exclusive).
  ///
  /// Returns:
  ///     Bytes: A new buffer containing the specified range.
  ///
  /// Raises:
  ///     ValueError: If `start` exceeds `end`.
  ///     IndexError: If either endpoint is out of bounds.
  ///
  /// Example:
  ///     >>> buf = Bytes.from_bytes(b"hello world")
  ///     >>> slice = buf.slice(0, 5)
  ///     >>> bytes(slice)
  ///     b'hello'
  #[pyo3(name = "slice")]
  fn py_slice(&self, start: &Bound<'_, PyAny>, end: &Bound<'_, PyAny>) -> PyResult<Self> {
    let (start, end) = py_byte_range(self.inner.len(), start, end)?;
    self.inner.py_slice(start, end).map(Self::new)
  }

  /// Take the next `len` bytes as a new `Bytes` and advance past them.
  ///
  /// A frame past the inline capacity shares this object's storage; a shorter one is copied.
  ///
  /// Args:
  ///     len: The number of bytes to take.
  ///
  /// Raises:
  ///     BufferError: If fewer than `len` bytes remain.
  #[pyo3(name = "copy_to_bytes")]
  fn py_copy_to_bytes(&mut self, py: Python<'_>, len: &Bound<'_, PyAny>) -> PyResult<Py<Self>> {
    let len = py_offset(len, "len")?;
    py_result(py, || {
      self
        .inner
        .try_copy_to_bytes(len)
        .map(Self::new)
        .map_err(Into::into)
    })
  }

  /// Return an independent mutable copy of the currently visible bytes.
  #[pyo3(name = "to_mutable")]
  fn py_to_mutable(&self) -> PyResult<PyBytesMut> {
    BytesMut::try_copy_from_slice(self.inner.as_slice())
      .map(PyBytesMut::new)
      .map_err(Into::into)
  }

  /// Read an unsigned 8-bit integer from the buffer.
  ///
  /// The current position is advanced by 1 byte.
  ///
  /// Raises:
  ///     BufferError: If there is not enough remaining data in the buffer.
  #[pyo3(name = "get_u8")]
  fn py_get_u8(&mut self) -> PyResult<u8> {
    self.inner.py_get_u8()
  }

  /// Read a signed 8-bit integer from the buffer.
  ///
  /// The current position is advanced by 1 byte.
  ///
  /// Raises:
  ///     BufferError: If there is not enough remaining data in the buffer.
  #[pyo3(name = "get_i8")]
  fn py_get_i8(&mut self) -> PyResult<i8> {
    self.inner.py_get_i8()
  }

  /// Read an unsigned 16-bit integer in big-endian byte order.
  ///
  /// The current position is advanced by 2 bytes.
  ///
  /// Raises:
  ///     BufferError: If there is not enough remaining data in the buffer.
  #[pyo3(name = "get_u16")]
  fn py_get_u16(&mut self) -> PyResult<u16> {
    self.inner.py_get_u16()
  }

  /// Read an unsigned 16-bit integer in little-endian byte order.
  ///
  /// The current position is advanced by 2 bytes.
  ///
  /// Raises:
  ///     BufferError: If there is not enough remaining data in the buffer.
  #[pyo3(name = "get_u16_le")]
  fn py_get_u16_le(&mut self) -> PyResult<u16> {
    self.inner.py_get_u16_le()
  }

  /// Read a signed 16-bit integer in big-endian byte order.
  ///
  /// The current position is advanced by 2 bytes.
  ///
  /// Raises:
  ///     BufferError: If there is not enough remaining data in the buffer.
  #[pyo3(name = "get_i16")]
  fn py_get_i16(&mut self) -> PyResult<i16> {
    self.inner.py_get_i16()
  }

  /// Read a signed 16-bit integer in little-endian byte order.
  ///
  /// The current position is advanced by 2 bytes.
  ///
  /// Raises:
  ///     BufferError: If there is not enough remaining data in the buffer.
  #[pyo3(name = "get_i16_le")]
  fn py_get_i16_le(&mut self) -> PyResult<i16> {
    self.inner.py_get_i16_le()
  }

  /// Read an unsigned 32-bit integer in big-endian byte order.
  ///
  /// The current position is advanced by 4 bytes.
  ///
  /// Raises:
  ///     BufferError: If there is not enough remaining data in the buffer.
  #[pyo3(name = "get_u32")]
  fn py_get_u32(&mut self) -> PyResult<u32> {
    self.inner.py_get_u32()
  }

  /// Read an unsigned 32-bit integer in little-endian byte order.
  ///
  /// The current position is advanced by 4 bytes.
  ///
  /// Raises:
  ///     BufferError: If there is not enough remaining data in the buffer.
  #[pyo3(name = "get_u32_le")]
  fn py_get_u32_le(&mut self) -> PyResult<u32> {
    self.inner.py_get_u32_le()
  }

  /// Read a signed 32-bit integer in big-endian byte order.
  ///
  /// The current position is advanced by 4 bytes.
  ///
  /// Raises:
  ///     BufferError: If there is not enough remaining data in the buffer.
  #[pyo3(name = "get_i32")]
  fn py_get_i32(&mut self) -> PyResult<i32> {
    self.inner.py_get_i32()
  }

  /// Read a signed 32-bit integer in little-endian byte order.
  ///
  /// The current position is advanced by 4 bytes.
  ///
  /// Raises:
  ///     BufferError: If there is not enough remaining data in the buffer.
  #[pyo3(name = "get_i32_le")]
  fn py_get_i32_le(&mut self) -> PyResult<i32> {
    self.inner.py_get_i32_le()
  }

  /// Read a 32-bit floating point number in big-endian byte order.
  ///
  /// The current position is advanced by 4 bytes.
  ///
  /// Raises:
  ///     BufferError: If there is not enough remaining data in the buffer.
  #[pyo3(name = "get_f32")]
  fn py_get_f32(&mut self) -> PyResult<f32> {
    self.inner.py_get_f32()
  }

  /// Read a 32-bit floating point number in little-endian byte order.
  ///
  /// The current position is advanced by 4 bytes.
  ///
  /// Raises:
  ///     BufferError: If there is not enough remaining data in the buffer.
  #[pyo3(name = "get_f32_le")]
  fn py_get_f32_le(&mut self) -> PyResult<f32> {
    self.inner.py_get_f32_le()
  }

  /// Read an unsigned 64-bit integer in big-endian byte order.
  ///
  /// The current position is advanced by 8 bytes.
  ///
  /// Raises:
  ///     BufferError: If there is not enough remaining data in the buffer.
  #[pyo3(name = "get_u64")]
  fn py_get_u64(&mut self) -> PyResult<u64> {
    self.inner.py_get_u64()
  }

  /// Read an unsigned 64-bit integer in little-endian byte order.
  ///
  /// The current position is advanced by 8 bytes.
  ///
  /// Raises:
  ///     BufferError: If there is not enough remaining data in the buffer.
  #[pyo3(name = "get_u64_le")]
  fn py_get_u64_le(&mut self) -> PyResult<u64> {
    self.inner.py_get_u64_le()
  }

  /// Read a signed 64-bit integer in big-endian byte order.
  ///
  /// The current position is advanced by 8 bytes.
  ///
  /// Raises:
  ///     BufferError: If there is not enough remaining data in the buffer.
  #[pyo3(name = "get_i64")]
  fn py_get_i64(&mut self) -> PyResult<i64> {
    self.inner.py_get_i64()
  }

  /// Read a signed 64-bit integer in little-endian byte order.
  ///
  /// The current position is advanced by 8 bytes.
  ///
  /// Raises:
  ///     BufferError: If there is not enough remaining data in the buffer.
  #[pyo3(name = "get_i64_le")]
  fn py_get_i64_le(&mut self) -> PyResult<i64> {
    self.inner.py_get_i64_le()
  }

  /// Read a 64-bit floating point number in big-endian byte order.
  ///
  /// The current position is advanced by 8 bytes.
  ///
  /// Raises:
  ///     BufferError: If there is not enough remaining data in the buffer.
  #[pyo3(name = "get_f64")]
  fn py_get_f64(&mut self) -> PyResult<f64> {
    self.inner.py_get_f64()
  }

  /// Read a 64-bit floating point number in little-endian byte order.
  ///
  /// The current position is advanced by 8 bytes.
  ///
  /// Raises:
  ///     BufferError: If there is not enough remaining data in the buffer.
  #[pyo3(name = "get_f64_le")]
  fn py_get_f64_le(&mut self) -> PyResult<f64> {
    self.inner.py_get_f64_le()
  }

  /// Read an unsigned 128-bit integer in big-endian byte order.
  ///
  /// The current position is advanced by 16 bytes.
  ///
  /// Raises:
  ///     BufferError: If there is not enough remaining data in the buffer.
  #[pyo3(name = "get_u128")]
  fn py_get_u128(&mut self) -> PyResult<u128> {
    self.inner.py_get_u128()
  }

  /// Read an unsigned 128-bit integer in little-endian byte order.
  ///
  /// The current position is advanced by 16 bytes.
  ///
  /// Raises:
  ///     BufferError: If there is not enough remaining data in the buffer.
  #[pyo3(name = "get_u128_le")]
  fn py_get_u128_le(&mut self) -> PyResult<u128> {
    self.inner.py_get_u128_le()
  }

  /// Read a signed 128-bit integer in big-endian byte order.
  ///
  /// The current position is advanced by 16 bytes.
  ///
  /// Raises:
  ///     BufferError: If there is not enough remaining data in the buffer.
  #[pyo3(name = "get_i128")]
  fn py_get_i128(&mut self) -> PyResult<i128> {
    self.inner.py_get_i128()
  }

  /// Read a signed 128-bit integer in little-endian byte order.
  ///
  /// The current position is advanced by 16 bytes.
  ///
  /// Raises:
  ///     BufferError: If there is not enough remaining data in the buffer.
  #[pyo3(name = "get_i128_le")]
  fn py_get_i128_le(&mut self) -> PyResult<i128> {
    self.inner.py_get_i128_le()
  }

  /// Read an unsigned n-byte integer in big-endian byte order.
  ///
  /// The current position is advanced by nbytes.
  ///
  /// Args:
  ///     nbytes: Number of bytes to read (0-8).
  ///
  /// Raises:
  ///     BufferError: If there is not enough remaining data in the buffer.
  #[pyo3(name = "get_uint")]
  fn py_get_uint(&mut self, nbytes: &Bound<'_, PyAny>) -> PyResult<u64> {
    self.inner.py_get_uint_object(nbytes)
  }

  /// Read an unsigned n-byte integer in little-endian byte order.
  ///
  /// The current position is advanced by nbytes.
  ///
  /// Args:
  ///     nbytes: Number of bytes to read (0-8).
  ///
  /// Raises:
  ///     BufferError: If there is not enough remaining data in the buffer.
  #[pyo3(name = "get_uint_le")]
  fn py_get_uint_le(&mut self, nbytes: &Bound<'_, PyAny>) -> PyResult<u64> {
    self.inner.py_get_uint_le_object(nbytes)
  }

  /// Read a signed n-byte integer in big-endian byte order.
  ///
  /// The current position is advanced by nbytes.
  ///
  /// Args:
  ///     nbytes: Number of bytes to read (0-8).
  ///
  /// Raises:
  ///     BufferError: If there is not enough remaining data in the buffer.
  #[pyo3(name = "get_int")]
  fn py_get_int(&mut self, nbytes: &Bound<'_, PyAny>) -> PyResult<i64> {
    self.inner.py_get_int_object(nbytes)
  }

  /// Read a signed n-byte integer in little-endian byte order.
  ///
  /// The current position is advanced by nbytes.
  ///
  /// Args:
  ///     nbytes: Number of bytes to read (0-8).
  ///
  /// Raises:
  ///     BufferError: If there is not enough remaining data in the buffer.
  #[pyo3(name = "get_int_le")]
  fn py_get_int_le(&mut self, nbytes: &Bound<'_, PyAny>) -> PyResult<i64> {
    self.inner.py_get_int_le_object(nbytes)
  }
}
