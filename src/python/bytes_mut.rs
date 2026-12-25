use core::ops::{Deref, DerefMut};
use std::vec::Vec as StdVec;

use pyo3::{
  basic::CompareOp,
  exceptions::PyMemoryError,
  prelude::*,
  types::{PyAny, PyBytes as RawPyBytes, PyString},
};

use super::{
  PyBufExt, PyBufMutExt, PySharedBytes, conversions::extract_vec_mut_u8, py_byte_range,
  py_bytes_repr, py_new_bytes, py_offset, py_raw_str, py_readable_buffer_snapshot_bounded,
  py_result,
};
use crate::{
  Buf, BufMut, Bytes, BytesMut, ConversionErrorKind, InvalidIntegerLength, TryPutError,
  TryReserveError,
};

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

/// BytesMut
///
/// Growable mutable byte buffer, the Python class of `packvec::BytesMut`. It keeps short contents
/// inline and grows onto the heap, and offers Python indexing and slice assignment, the `Buf`
/// getters, the `BufMut` putters, and `freeze` into an immutable `Bytes`. It exports no buffer:
/// `bytes(buf)` copies its contents.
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

  fn reserve_put(&mut self, cnt: usize) -> PyResult<()> {
    let available = BufMut::remaining_mut(&self.inner);
    if cnt > available {
      return Err(
        TryPutError {
          requested: cnt,
          available,
        }
        .into(),
      );
    }
    self.inner.try_reserve(cnt).map_err(Into::into)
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
  /// Create a new mutable buffer, empty or from a bytes-like object.
  ///
  /// Args:
  ///     data: An optional bytes-like object, taken as `from_bytes` takes it.
  #[new]
  #[pyo3(signature = (data = None))]
  fn py_new(data: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
    match data {
      None => Ok(Self::new(BytesMut::new())),
      Some(obj) => Self::py_from_bytes(obj),
    }
  }

  /// Create a new empty buffer with pre-allocated capacity.
  ///
  /// Pre-allocates space for at least `capacity` bytes, but the buffer starts empty
  /// (length 0). This is useful when you know how much data you'll be writing and
  /// want to avoid multiple reallocations.
  ///
  /// Args:
  ///     capacity: Minimum number of bytes to pre-allocate.
  ///
  /// Returns:
  ///     BytesMut: An empty buffer with the specified capacity.
  ///
  /// Raises:
  ///     MemoryError: If the requested allocation cannot be satisfied.
  ///
  /// Example:
  ///     >>> buf = BytesMut.with_capacity(100)
  ///     >>> len(buf)
  ///     0
  ///     >>> buf.capacity()
  ///     100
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
    BytesMut::try_with_capacity(capacity)
      .map(Self::new)
      .map_err(Into::into)
  }

  /// Create a new buffer filled with zeros.
  ///
  /// Creates a buffer of the specified length, with all bytes initialized to zero.
  /// This is more efficient than manually creating a buffer and filling it with zeros.
  ///
  /// Args:
  ///     len: The number of zero bytes to allocate.
  ///
  /// Returns:
  ///     BytesMut: A buffer containing `len` zero bytes.
  ///
  /// Raises:
  ///     MemoryError: If the requested allocation cannot be satisfied.
  ///
  /// Example:
  ///     >>> buf = BytesMut.zeroed(5)
  ///     >>> bytes(buf)
  ///     b'\x00\x00\x00\x00\x00'
  ///     >>> len(buf)
  ///     5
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
    BytesMut::try_zeroed(len).map(Self::new).map_err(Into::into)
  }

  /// Create a new buffer by copying from a bytes-like object.
  ///
  /// Args:
  ///     data: A bytes-like object (bytes, bytearray, etc.) to copy from.
  ///
  /// Returns:
  ///     BytesMut: A new mutable buffer containing a copy of the data.
  ///
  /// Raises:
  ///     MemoryError: If the requested allocation cannot be satisfied.
  ///
  /// Example:
  ///     >>> buf = BytesMut.from_bytes(b"Hello")
  ///     >>> bytes(buf)
  ///     b'Hello'
  #[staticmethod]
  #[pyo3(name = "from_bytes")]
  fn py_from_bytes(data: &Bound<'_, PyAny>) -> PyResult<Self> {
    extract_vec_mut_u8(data).map(Self::new)
  }

  /// Create a new buffer from a UTF-8 string.
  ///
  /// Encodes the string as UTF-8 bytes and creates a mutable buffer containing them.
  ///
  /// Args:
  ///     s: A string to encode as UTF-8.
  ///
  /// Returns:
  ///     BytesMut: A new buffer containing the UTF-8 encoded string.
  ///
  /// Raises:
  ///     MemoryError: If the requested allocation cannot be satisfied.
  ///
  /// Example:
  ///     >>> buf = BytesMut.from_utf8("Hello")
  ///     >>> bytes(buf)
  ///     b'Hello'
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
    BytesMut::try_copy_from_slice(s.as_bytes())
      .map(Self::new)
      .map_err(Into::into)
  }

  /// Create a new mutable buffer from a UTF-8 string, as `from_utf8` does.
  #[staticmethod]
  #[pyo3(name = "from_str")]
  fn py_from_str(s: &str) -> PyResult<Self> {
    Self::py_from_utf8(s)
  }

  /// Return the mutable bytes as a Python `bytes` object.
  fn __bytes__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, RawPyBytes>> {
    self.inner.py_bytes(py)
  }

  /// Return `True` when any readable bytes remain.
  fn __bool__(&self) -> bool {
    !self.inner.is_empty()
  }

  #[allow(non_upper_case_globals)]
  const __hash__: Option<Py<PyAny>> = None;

  /// Return the number of readable bytes.
  fn __len__(&self) -> usize {
    self.inner.len()
  }

  /// Check membership of a byte or bytes-like object.
  fn __contains__(&self, item: &Bound<'_, PyAny>) -> PyResult<bool> {
    self.inner.py_contains(item)
  }

  /// Support indexing and slicing of the buffer contents.
  fn __getitem__(&self, index: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    self.inner.py_getitem(index)
  }

  /// Assign to individual items or slices.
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
    let is_self = value.is(&self_object);
    slf.inner.py_setitem(index, value, is_self)
  }

  /// Iterate over the readable bytes.
  fn __iter__(slf: PyRef<'_, Self>) -> PyResult<Py<ByteMutIter>> {
    let slice = slf.inner.as_slice();
    let mut data = StdVec::new();
    data
      .try_reserve_exact(slice.len())
      .map_err(|_| PyMemoryError::new_err("allocation failed"))?;
    data.extend_from_slice(slice);
    Py::new(slf.py(), ByteMutIter { data, index: 0 })
  }

  /// Perform rich comparisons (`==`, `<`, etc.) with other byte sequences.
  fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: CompareOp) -> PyResult<Py<PyAny>> {
    self.inner.py_richcmp(other, op)
  }

  /// Return the same total representation as `str(bytes(self))`.
  fn __str__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyString>> {
    py_raw_str(self.inner.as_slice(), py)
  }

  /// Return a representation that names the class, as `BytesMut(b"...")`.
  fn __repr__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyString>> {
    py_bytes_repr(py, "BytesMut", self.inner.as_slice())
  }

  /// Support `copy.copy`, returning a shallow copy.
  ///
  /// Raises:
  ///     MemoryError: If the requested allocation cannot be satisfied.
  #[pyo3(name = "__copy__")]
  fn py_copy(&self) -> PyResult<Self> {
    let slice = self.inner.as_slice();
    BytesMut::try_copy_from_slice(slice)
      .map(Self::new)
      .map_err(Into::into)
  }

  /// Support `copy.deepcopy`, returning a new `BytesMut` clone.
  ///
  /// Raises:
  ///     MemoryError: If the requested allocation cannot be satisfied.
  #[pyo3(name = "__deepcopy__")]
  fn py_deepcopy(&self, _memo: &Bound<'_, PyAny>) -> PyResult<Self> {
    self.py_copy()
  }

  /// Support pickling via `pickle.dumps` / `pickle.loads`.
  fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, (Py<RawPyBytes>,))> {
    let cls = py.get_type::<Self>();
    let from_bytes = cls.getattr("from_bytes")?;
    let data = py_new_bytes(py, self.inner.as_slice())?;
    Ok((from_bytes.unbind(), (data.unbind(),)))
  }

  /// Return the buffer as a Python `bytes` object.
  #[pyo3(name = "as_bytes")]
  fn py_as_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, RawPyBytes>> {
    self.inner.py_bytes(py)
  }

  /// Interpret the bytes as UTF-8, returning a Python `str`.
  #[pyo3(name = "decode_utf8")]
  fn py_decode_utf8<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyString>> {
    self.inner.py_to_string(py)
  }

  /// Check if the buffer is using inline storage.
  ///
  /// Short buffers (up to 30 bytes on 64-bit targets and 14 on 32-bit ones) are stored inline.
  /// Longer ones are moved to the heap.
  ///
  /// Returns:
  ///     bool: True if the buffer is stored inline, False if on the heap.
  ///
  /// Example:
  ///     >>> small = BytesMut.from_bytes(b"small")
  ///     >>> small.is_inline()
  ///     True
  ///     >>> large = BytesMut.from_bytes(b"x" * 100)
  ///     >>> large.is_inline()
  ///     False
  #[pyo3(name = "is_inline")]
  fn py_is_inline(&self) -> bool {
    self.inner.is_inline()
  }

  /// Check if the buffer is using heap storage.
  ///
  /// Buffers longer than the inline capacity are stored on the heap.
  /// This is the opposite of `is_inline()`.
  ///
  /// Returns:
  ///     bool: True if the buffer is on the heap, False if inline.
  ///
  /// Example:
  ///     >>> large = BytesMut.from_bytes(b"x" * 100)
  ///     >>> large.is_heap()
  ///     True
  #[pyo3(name = "is_heap")]
  fn py_is_heap(&self) -> bool {
    !self.inner.is_inline()
  }

  /// Return the number of readable bytes.
  #[pyo3(name = "len")]
  fn py_len(&self) -> usize {
    self.inner.len()
  }

  /// Return `True` when no bytes remain readable.
  #[pyo3(name = "is_empty")]
  fn py_is_empty(&self) -> bool {
    self.inner.is_empty()
  }

  /// Return the total capacity without reallocating.
  #[pyo3(name = "capacity")]
  fn py_capacity(&self) -> usize {
    self.inner.capacity()
  }

  /// Returns the number of bytes remaining to be read from the buffer.
  ///
  /// Returns:
  ///     int: Number of bytes available for reading.
  #[pyo3(name = "remaining")]
  fn py_remaining(&self) -> usize {
    self.inner.remaining()
  }

  /// Return the number of bytes available for writing.
  #[pyo3(name = "remaining_mut")]
  fn py_remaining_mut(&self) -> usize {
    BufMut::remaining_mut(&self.inner)
  }

  /// Return `True` when any bytes remain readable.
  #[pyo3(name = "has_remaining")]
  fn py_has_remaining(&self) -> bool {
    self.inner.has_remaining()
  }

  /// Clear the buffer while retaining capacity.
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

  /// Reserve capacity for at least `additional` more bytes.
  ///
  /// Ensures the buffer can hold at least `additional` more bytes beyond its
  /// current length without reallocating. The actual capacity reserved may be
  /// larger to avoid frequent reallocations.
  ///
  /// This method may attempt to reclaim unused space from previous operations
  /// before allocating new memory, making it efficient for reused buffers.
  ///
  /// Args:
  ///     additional: Minimum number of additional bytes to reserve.
  ///
  /// Raises:
  ///     MemoryError: If the requested allocation cannot be satisfied.
  ///
  /// Example:
  ///     >>> buf = BytesMut.from_bytes(b"Hello")
  ///     >>> buf.reserve(100)
  ///     >>> buf.capacity() >= 105  # At least current len + additional
  ///     True
  #[pyo3(name = "reserve")]
  fn py_reserve(&mut self, additional: usize) -> PyResult<()> {
    self.inner.try_reserve(additional).map_err(Into::into)
  }

  /// Try to make room for `additional` bytes without allocating, by reusing the space before
  /// the cursor.
  ///
  /// Args:
  ///     additional: The number of bytes to make room for.
  ///
  /// Returns:
  ///     bool: True if the room is available afterwards.
  #[pyo3(name = "try_reclaim")]
  fn py_try_reclaim(&mut self, additional: usize) -> bool {
    self.inner.try_reclaim(additional)
  }

  /// Resize the buffer to the specified length, filling with `value` if expanding.
  ///
  /// Args:
  ///     new_len: The new length of the buffer.
  ///     value: The byte that fills the new slots.
  ///
  /// Raises:
  ///     MemoryError: If the requested allocation cannot be satisfied.
  #[pyo3(name = "resize")]
  fn py_resize(&mut self, new_len: usize, value: u8) -> PyResult<()> {
    self.inner.try_resize(new_len, value).map_err(Into::into)
  }

  /// Append a copy of the byte range `[start, end)` of this buffer.
  ///
  /// Args:
  ///     start: The start position (inclusive).
  ///     end: The end position (exclusive).
  ///
  /// Raises:
  ///     ValueError: If `start` exceeds `end`.
  ///     IndexError: If either endpoint is out of bounds.
  ///     MemoryError: If the requested allocation cannot be satisfied.
  #[pyo3(name = "extend_from_within")]
  fn py_extend_from_within(
    &mut self,
    start: &Bound<'_, PyAny>,
    end: &Bound<'_, PyAny>,
  ) -> PyResult<()> {
    let (start, end) = py_byte_range(self.inner.len(), start, end)?;
    self
      .inner
      .try_extend_from_within(start..end)
      .map_err(Into::into)
  }

  /// Split off and return the first `at` bytes as a new buffer.
  ///
  /// After this operation, `self` will contain the remaining bytes starting from
  /// index `at`, and the returned buffer will contain bytes `[0:at)`.
  ///
  /// This is similar to doing `head, self = self[:at], self[at:]` but more efficient.
  /// For large buffers, this can be a zero-copy operation.
  ///
  /// Args:
  ///     at: The split index. Must be <= len(self).
  ///
  /// Returns:
  ///     BytesMut: A new buffer containing the first `at` bytes.
  ///
  /// Raises:
  ///     IndexError: If `at` is greater than the buffer length.
  ///
  /// Example:
  ///     >>> buf = BytesMut.from_bytes(b"Hello, World!")
  ///     >>> head = buf.split_to(7)
  ///     >>> bytes(head)
  ///     b'Hello, '
  ///     >>> bytes(buf)
  ///     b'World!'
  #[pyo3(name = "split_to")]
  fn py_split_to(&mut self, py: Python<'_>, at: &Bound<'_, PyAny>) -> PyResult<Py<Self>> {
    let at = py_offset(at, "at")?;
    py_result(py, || {
      self
        .inner
        .try_split_to(at)
        .map(Self::new)
        .map_err(Into::into)
    })
  }

  /// Split off and return bytes from index `at` onwards as a new buffer.
  ///
  /// After this operation, `self` will contain bytes `[0:at)`, and the returned
  /// buffer will contain the remaining bytes from index `at` onwards.
  ///
  /// This is similar to doing `self, tail = self[:at], self[at:]` but more efficient.
  /// For large buffers, this can be a zero-copy operation.
  ///
  /// Args:
  ///     at: The split index. Must be <= capacity(self).
  ///
  /// Returns:
  ///     BytesMut: A new buffer containing bytes from index `at` onwards.
  ///
  /// Raises:
  ///     IndexError: If `at` is greater than the buffer capacity.
  ///
  /// Example:
  ///     >>> buf = BytesMut.from_bytes(b"Hello, World!")
  ///     >>> tail = buf.split_off(7)
  ///     >>> bytes(buf)
  ///     b'Hello, '
  ///     >>> bytes(tail)
  ///     b'World!'
  #[pyo3(name = "split_off")]
  fn py_split_off(&mut self, py: Python<'_>, at: &Bound<'_, PyAny>) -> PyResult<Py<Self>> {
    let at = py_offset(at, "at")?;
    py_result(py, || {
      self
        .inner
        .try_split_off(at)
        .map(Self::new)
        .map_err(Into::into)
    })
  }

  /// Return an independent mutable copy of the byte range `[start, end)`.
  #[pyo3(name = "slice")]
  fn py_slice(&self, start: &Bound<'_, PyAny>, end: &Bound<'_, PyAny>) -> PyResult<Self> {
    let (start, end) = py_byte_range(self.inner.len(), start, end)?;
    self.inner.py_slice(start, end).map(Self::new)
  }

  /// Take all bytes from the buffer, leaving it empty.
  ///
  /// Returns all bytes from the buffer in a new `BytesMut`, leaving `self` empty
  /// but retaining its capacity for future writes. This is equivalent to calling
  /// `split_to(len(self))`.
  ///
  /// This is useful when you want to move data out of a buffer while keeping the
  /// buffer itself around for reuse.
  ///
  /// Returns:
  ///     BytesMut: A new buffer containing all bytes that were in `self`.
  ///
  /// Example:
  ///     >>> buf = BytesMut.from_bytes(b"Hello!")
  ///     >>> cap = buf.capacity()
  ///     >>> data = buf.split()
  ///     >>> bytes(data)
  ///     b'Hello!'
  ///     >>> len(buf)
  ///     0
  ///     >>> buf.capacity() >= cap  # Capacity is retained
  ///     True
  #[pyo3(name = "split")]
  fn py_split(&mut self, py: Python<'_>) -> PyResult<Py<Self>> {
    py_result(py, || Ok(Self::new(self.inner.split())))
  }

  /// Merge another buffer back into this one.
  ///
  /// Python uses non-consuming snapshot semantics: the call-entry contents of
  /// `other` are appended, while `other` remains valid and unchanged. The
  /// binding snapshots `other` before delegating to the consuming Rust API, so
  /// this operation does not retain Rust's zero-copy contiguous-heap fast path.
  /// Passing this same Python object as `other` is rejected with `RuntimeError`
  /// by Python's mutable-borrow rules.
  ///
  /// Args:
  ///     other: The buffer to merge into this one.
  ///
  /// Returns:
  ///     None: `other` remains valid and unchanged.
  ///
  /// Example:
  ///     >>> buf = BytesMut.from_bytes(b"Hello, World!")
  ///     >>> tail = buf.split_off(7)
  ///     >>> bytes(buf)
  ///     b'Hello, '
  ///     >>> bytes(tail)
  ///     b'World!'
  ///     >>> result = buf.unsplit(tail)
  ///     >>> result is None
  ///     True
  ///     >>> bytes(buf)
  ///     b'Hello, World!'
  ///     >>> bytes(tail)
  ///     b'World!'
  #[pyo3(name = "unsplit")]
  fn py_unsplit(&mut self, other: PyRef<'_, Self>) -> PyResult<()> {
    let other_slice = other.inner.as_slice();
    self
      .inner
      .try_extend_from_slice(other_slice)
      .map_err(Into::into)
  }

  /// Convert this buffer into an immutable `Bytes`, leaving this buffer empty.
  ///
  /// Heap storage moves without copying where shared ownership is available, and is copied
  /// otherwise.
  ///
  /// Returns:
  ///     Bytes: The frozen contents.
  ///
  /// Raises:
  ///     BufferError: If the contents cannot be frozen or copied into a `Bytes`.
  ///     MemoryError: If the requested allocation cannot be satisfied.
  ///
  /// The buffer is then left as it was.
  #[pyo3(name = "freeze")]
  fn py_freeze(&mut self, py: Python<'_>) -> PyResult<Py<PySharedBytes>> {
    py_result(py, || {
      let taken = core::mem::take(&mut self.inner);
      match taken.try_freeze() {
        Ok(frozen) => Ok(PySharedBytes::new(frozen)),
        // The copy below would ask for more than what was just refused.
        Err(error) if error.kind() == ConversionErrorKind::AllocError => {
          self.inner = error.into_value();
          Err(TryReserveError::AllocError.into())
        }
        Err(error) => {
          let unfrozen = error.into_value();
          match Bytes::try_copy_from_slice(unfrozen.as_slice()) {
            Ok(copied) => Ok(PySharedBytes::new(copied)),
            Err(err) => {
              self.inner = unfrozen;
              Err(err.into())
            }
          }
        }
      }
    })
  }

  /// Take the next `len` bytes as a new `Bytes` and advance past them.
  ///
  /// Args:
  ///     len: The number of bytes to take.
  ///
  /// Raises:
  ///     BufferError: If fewer than `len` bytes remain.
  #[pyo3(name = "copy_to_bytes")]
  fn py_copy_to_bytes(
    &mut self,
    py: Python<'_>,
    len: &Bound<'_, PyAny>,
  ) -> PyResult<Py<PySharedBytes>> {
    let len = py_offset(len, "len")?;
    py_result(py, || {
      self
        .inner
        .try_copy_to_bytes(len)
        .map(PySharedBytes::new)
        .map_err(Into::into)
    })
  }

  // ── Buf getters ────────────────────────────────────────────────────────────

  /// Read an unsigned 8-bit integer and advance by one byte.
  #[pyo3(name = "get_u8")]
  fn py_get_u8(&mut self) -> PyResult<u8> {
    self.inner.py_get_u8()
  }

  /// Read a signed 8-bit integer and advance by one byte.
  #[pyo3(name = "get_i8")]
  fn py_get_i8(&mut self) -> PyResult<i8> {
    self.inner.py_get_i8()
  }

  /// Read an unsigned 16-bit integer in big-endian order.
  #[pyo3(name = "get_u16")]
  fn py_get_u16(&mut self) -> PyResult<u16> {
    self.inner.py_get_u16()
  }

  /// Read an unsigned 16-bit integer in little-endian order.
  #[pyo3(name = "get_u16_le")]
  fn py_get_u16_le(&mut self) -> PyResult<u16> {
    self.inner.py_get_u16_le()
  }

  /// Read a signed 16-bit integer in big-endian order.
  #[pyo3(name = "get_i16")]
  fn py_get_i16(&mut self) -> PyResult<i16> {
    self.inner.py_get_i16()
  }

  /// Read a signed 16-bit integer in little-endian order.
  #[pyo3(name = "get_i16_le")]
  fn py_get_i16_le(&mut self) -> PyResult<i16> {
    self.inner.py_get_i16_le()
  }

  /// Read an unsigned 32-bit integer in big-endian order.
  #[pyo3(name = "get_u32")]
  fn py_get_u32(&mut self) -> PyResult<u32> {
    self.inner.py_get_u32()
  }

  /// Read an unsigned 32-bit integer in little-endian order.
  #[pyo3(name = "get_u32_le")]
  fn py_get_u32_le(&mut self) -> PyResult<u32> {
    self.inner.py_get_u32_le()
  }

  /// Read a signed 32-bit integer in big-endian order.
  #[pyo3(name = "get_i32")]
  fn py_get_i32(&mut self) -> PyResult<i32> {
    self.inner.py_get_i32()
  }

  /// Read a signed 32-bit integer in little-endian order.
  #[pyo3(name = "get_i32_le")]
  fn py_get_i32_le(&mut self) -> PyResult<i32> {
    self.inner.py_get_i32_le()
  }

  /// Read a 32-bit float in big-endian order.
  #[pyo3(name = "get_f32")]
  fn py_get_f32(&mut self) -> PyResult<f32> {
    self.inner.py_get_f32()
  }

  /// Read a 32-bit float in little-endian order.
  #[pyo3(name = "get_f32_le")]
  fn py_get_f32_le(&mut self) -> PyResult<f32> {
    self.inner.py_get_f32_le()
  }

  /// Read an unsigned 64-bit integer in big-endian order.
  #[pyo3(name = "get_u64")]
  fn py_get_u64(&mut self) -> PyResult<u64> {
    self.inner.py_get_u64()
  }

  /// Read an unsigned 64-bit integer in little-endian order.
  #[pyo3(name = "get_u64_le")]
  fn py_get_u64_le(&mut self) -> PyResult<u64> {
    self.inner.py_get_u64_le()
  }

  /// Read a signed 64-bit integer in big-endian order.
  #[pyo3(name = "get_i64")]
  fn py_get_i64(&mut self) -> PyResult<i64> {
    self.inner.py_get_i64()
  }

  /// Read a signed 64-bit integer in little-endian order.
  #[pyo3(name = "get_i64_le")]
  fn py_get_i64_le(&mut self) -> PyResult<i64> {
    self.inner.py_get_i64_le()
  }

  /// Read a 64-bit float in big-endian order.
  #[pyo3(name = "get_f64")]
  fn py_get_f64(&mut self) -> PyResult<f64> {
    self.inner.py_get_f64()
  }

  /// Read a 64-bit float in little-endian order.
  #[pyo3(name = "get_f64_le")]
  fn py_get_f64_le(&mut self) -> PyResult<f64> {
    self.inner.py_get_f64_le()
  }

  /// Read an unsigned 128-bit integer in big-endian order.
  #[pyo3(name = "get_u128")]
  fn py_get_u128(&mut self) -> PyResult<u128> {
    self.inner.py_get_u128()
  }

  /// Read an unsigned 128-bit integer in little-endian order.
  #[pyo3(name = "get_u128_le")]
  fn py_get_u128_le(&mut self) -> PyResult<u128> {
    self.inner.py_get_u128_le()
  }

  /// Read a signed 128-bit integer in big-endian order.
  #[pyo3(name = "get_i128")]
  fn py_get_i128(&mut self) -> PyResult<i128> {
    self.inner.py_get_i128()
  }

  /// Read a signed 128-bit integer in little-endian order.
  #[pyo3(name = "get_i128_le")]
  fn py_get_i128_le(&mut self) -> PyResult<i128> {
    self.inner.py_get_i128_le()
  }

  /// Read an unsigned integer spanning `nbytes` in big-endian order.
  #[pyo3(name = "get_uint")]
  fn py_get_uint(&mut self, nbytes: &Bound<'_, PyAny>) -> PyResult<u64> {
    self.inner.py_get_uint_object(nbytes)
  }

  /// Read an unsigned integer spanning `nbytes` in little-endian order.
  #[pyo3(name = "get_uint_le")]
  fn py_get_uint_le(&mut self, nbytes: &Bound<'_, PyAny>) -> PyResult<u64> {
    self.inner.py_get_uint_le_object(nbytes)
  }

  /// Read a signed integer spanning `nbytes` in big-endian order.
  #[pyo3(name = "get_int")]
  fn py_get_int(&mut self, nbytes: &Bound<'_, PyAny>) -> PyResult<i64> {
    self.inner.py_get_int_object(nbytes)
  }

  /// Read a signed integer spanning `nbytes` in little-endian order.
  #[pyo3(name = "get_int_le")]
  fn py_get_int_le(&mut self, nbytes: &Bound<'_, PyAny>) -> PyResult<i64> {
    self.inner.py_get_int_le_object(nbytes)
  }

  // ── BufMut putters ─────────────────────────────────────────────────────────

  /// Write a bytes-like object to the buffer.
  ///
  /// Args:
  ///    src: The bytes-like object to write.
  ///
  /// Raises:
  ///    MemoryError: If the requested allocation cannot be satisfied.
  #[pyo3(name = "put_slice")]
  fn py_put_slice(&mut self, src: &Bound<'_, PyAny>) -> PyResult<()> {
    // A `bytes` object is immutable, so it cannot be this buffer, and it is appended in place.
    if let Ok(py_bytes) = src.cast::<RawPyBytes>() {
      return self
        .inner
        .try_extend_from_slice(py_bytes.as_bytes())
        .map_err(Into::into);
    }
    let max_add = self.max_additional();
    let snapshot = py_readable_buffer_snapshot_bounded(src, max_add)?;
    self
      .inner
      .try_extend_from_slice(&snapshot)
      .map_err(Into::into)
  }

  /// Append a bytes-like object to the buffer, as `put_slice` does.
  #[pyo3(name = "extend_from_slice")]
  fn py_extend_from_slice(&mut self, src: &Bound<'_, PyAny>) -> PyResult<()> {
    self.py_put_slice(src)
  }

  /// Write a byte value to the buffer multiple times.
  ///
  /// Args:
  ///    val: The byte value to write.
  ///    cnt: Number of times to write the byte.
  ///
  /// Raises:
  ///    MemoryError: If the requested allocation cannot be satisfied.
  #[pyo3(name = "put_bytes")]
  fn py_put_bytes(&mut self, val: u8, cnt: usize) -> PyResult<()> {
    self.reserve_put(cnt)?;
    self.inner.put_bytes(val, cnt);
    Ok(())
  }

  /// Write an unsigned 8-bit integer to the buffer.
  ///
  /// Args:
  ///     value: The value to write.
  #[pyo3(name = "put_u8")]
  fn py_put_u8(&mut self, value: u8) -> PyResult<()> {
    self.reserve_put(1)?;
    self.inner.put_u8(value);
    Ok(())
  }

  /// Write a signed 8-bit integer to the buffer.
  ///
  /// Args:
  ///     value: The value to write.
  #[pyo3(name = "put_i8")]
  fn py_put_i8(&mut self, value: i8) -> PyResult<()> {
    self.reserve_put(1)?;
    self.inner.put_i8(value);
    Ok(())
  }

  /// Write an unsigned 16-bit integer in big-endian order.
  ///
  /// Args:
  ///     value: The value to write.
  #[pyo3(name = "put_u16")]
  fn py_put_u16(&mut self, value: u16) -> PyResult<()> {
    self.reserve_put(2)?;
    self.inner.put_u16(value);
    Ok(())
  }

  /// Write an unsigned 16-bit integer in little-endian order.
  ///
  /// Args:
  ///     value: The value to write.
  #[pyo3(name = "put_u16_le")]
  fn py_put_u16_le(&mut self, value: u16) -> PyResult<()> {
    self.reserve_put(2)?;
    self.inner.put_u16_le(value);
    Ok(())
  }

  /// Write a signed 16-bit integer in big-endian order.
  ///
  /// Args:
  ///     value: The value to write.
  #[pyo3(name = "put_i16")]
  fn py_put_i16(&mut self, value: i16) -> PyResult<()> {
    self.reserve_put(2)?;
    self.inner.put_i16(value);
    Ok(())
  }

  /// Write a signed 16-bit integer in little-endian order.
  ///
  /// Args:
  ///     value: The value to write.
  #[pyo3(name = "put_i16_le")]
  fn py_put_i16_le(&mut self, value: i16) -> PyResult<()> {
    self.reserve_put(2)?;
    self.inner.put_i16_le(value);
    Ok(())
  }

  /// Write an unsigned 32-bit integer in big-endian order.
  ///
  /// Args:
  ///     value: The value to write.
  #[pyo3(name = "put_u32")]
  fn py_put_u32(&mut self, value: u32) -> PyResult<()> {
    self.reserve_put(4)?;
    self.inner.put_u32(value);
    Ok(())
  }

  /// Write an unsigned 32-bit integer in little-endian order.
  ///
  /// Args:
  ///     value: The value to write.
  #[pyo3(name = "put_u32_le")]
  fn py_put_u32_le(&mut self, value: u32) -> PyResult<()> {
    self.reserve_put(4)?;
    self.inner.put_u32_le(value);
    Ok(())
  }

  /// Write a signed 32-bit integer in big-endian order.
  ///
  /// Args:
  ///     value: The value to write.
  #[pyo3(name = "put_i32")]
  fn py_put_i32(&mut self, value: i32) -> PyResult<()> {
    self.reserve_put(4)?;
    self.inner.put_i32(value);
    Ok(())
  }

  /// Write a signed 32-bit integer in little-endian order.
  ///
  /// Args:
  ///     value: The value to write.
  #[pyo3(name = "put_i32_le")]
  fn py_put_i32_le(&mut self, value: i32) -> PyResult<()> {
    self.reserve_put(4)?;
    self.inner.put_i32_le(value);
    Ok(())
  }

  /// Write a 32-bit floating point number in big-endian byte order.
  ///
  /// Args:
  ///     value: The value to write.
  #[pyo3(name = "put_f32")]
  fn py_put_f32(&mut self, value: f32) -> PyResult<()> {
    self.reserve_put(4)?;
    self.inner.put_f32(value);
    Ok(())
  }

  /// Write a 32-bit floating point number in little-endian byte order.
  ///
  /// Args:
  ///     value: The value to write.
  #[pyo3(name = "put_f32_le")]
  fn py_put_f32_le(&mut self, value: f32) -> PyResult<()> {
    self.reserve_put(4)?;
    self.inner.put_f32_le(value);
    Ok(())
  }

  /// Write a 64-bit floating point number in big-endian byte order.
  ///
  /// Args:
  ///     value: The value to write.
  #[pyo3(name = "put_u64")]
  fn py_put_u64(&mut self, value: u64) -> PyResult<()> {
    self.reserve_put(8)?;
    self.inner.put_u64(value);
    Ok(())
  }

  /// Write a 64-bit floating point number in little-endian byte order.
  ///
  /// Args:
  ///     value: The value to write.
  #[pyo3(name = "put_u64_le")]
  fn py_put_u64_le(&mut self, value: u64) -> PyResult<()> {
    self.reserve_put(8)?;
    self.inner.put_u64_le(value);
    Ok(())
  }

  /// Write a signed 64-bit integer in big-endian order.
  ///
  /// Args:
  ///     value: The value to write.
  #[pyo3(name = "put_i64")]
  fn py_put_i64(&mut self, value: i64) -> PyResult<()> {
    self.reserve_put(8)?;
    self.inner.put_i64(value);
    Ok(())
  }

  /// Write a signed 64-bit integer in little-endian order.
  ///
  /// Args:
  ///     value: The value to write.
  #[pyo3(name = "put_i64_le")]
  fn py_put_i64_le(&mut self, value: i64) -> PyResult<()> {
    self.reserve_put(8)?;
    self.inner.put_i64_le(value);
    Ok(())
  }

  /// Write a 64-bit float in big-endian order.
  ///
  /// Args:
  ///     value: The value to write.
  #[pyo3(name = "put_f64")]
  fn py_put_f64(&mut self, value: f64) -> PyResult<()> {
    self.reserve_put(8)?;
    self.inner.put_f64(value);
    Ok(())
  }

  /// Write a 64-bit float in little-endian order.
  ///
  /// Args:
  ///     value: The value to write.
  #[pyo3(name = "put_f64_le")]
  fn py_put_f64_le(&mut self, value: f64) -> PyResult<()> {
    self.reserve_put(8)?;
    self.inner.put_f64_le(value);
    Ok(())
  }

  /// Write an unsigned 128-bit integer in big-endian order.
  ///
  /// Args:
  ///     value: The value to write.
  #[pyo3(name = "put_u128")]
  fn py_put_u128(&mut self, value: u128) -> PyResult<()> {
    self.reserve_put(16)?;
    self.inner.put_u128(value);
    Ok(())
  }

  /// Write an unsigned 128-bit integer in little-endian order.
  ///
  /// Args:
  ///     value: The value to write.
  #[pyo3(name = "put_u128_le")]
  fn py_put_u128_le(&mut self, value: u128) -> PyResult<()> {
    self.reserve_put(16)?;
    self.inner.put_u128_le(value);
    Ok(())
  }

  /// Write a signed 128-bit integer in big-endian order.
  ///
  /// Args:
  ///     value: The value to write.
  #[pyo3(name = "put_i128")]
  fn py_put_i128(&mut self, value: i128) -> PyResult<()> {
    self.reserve_put(16)?;
    self.inner.put_i128(value);
    Ok(())
  }

  /// Write a signed 128-bit integer in little-endian order.
  ///
  /// Args:
  ///     value: The value to write.
  #[pyo3(name = "put_i128_le")]
  fn py_put_i128_le(&mut self, value: i128) -> PyResult<()> {
    self.reserve_put(16)?;
    self.inner.put_i128_le(value);
    Ok(())
  }

  /// Write an unsigned n-byte integer in big-endian byte order.
  ///
  /// Args:
  ///     value: The value to write.
  ///     nbytes: Number of bytes to write (<= 8).
  #[pyo3(name = "put_uint")]
  fn py_put_uint(&mut self, value: u64, nbytes: usize) -> PyResult<()> {
    if nbytes > 8 {
      return Err(InvalidIntegerLength(nbytes).into());
    }
    self.reserve_put(nbytes)?;
    self.inner.put_uint(value, nbytes);
    Ok(())
  }

  /// Write an unsigned n-byte integer in little-endian byte order.
  ///
  /// Args:
  ///     value: The value to write.
  ///     nbytes: Number of bytes to write (<= 8).
  #[pyo3(name = "put_uint_le")]
  fn py_put_uint_le(&mut self, value: u64, nbytes: usize) -> PyResult<()> {
    if nbytes > 8 {
      return Err(InvalidIntegerLength(nbytes).into());
    }
    self.reserve_put(nbytes)?;
    self.inner.put_uint_le(value, nbytes);
    Ok(())
  }

  /// Write a signed n-byte integer in big-endian byte order.
  ///
  /// Args:
  ///     value: The value to write.
  ///     nbytes: Number of bytes to write (<= 8).
  #[pyo3(name = "put_int")]
  fn py_put_int(&mut self, value: i64, nbytes: usize) -> PyResult<()> {
    if nbytes > 8 {
      return Err(InvalidIntegerLength(nbytes).into());
    }
    self.reserve_put(nbytes)?;
    self.inner.put_int(value, nbytes);
    Ok(())
  }

  /// Write a signed n-byte integer in little-endian byte order.
  ///
  /// Args:
  ///     value: The value to write.
  ///     nbytes: Number of bytes to write (<= 8).
  #[pyo3(name = "put_int_le")]
  fn py_put_int_le(&mut self, value: i64, nbytes: usize) -> PyResult<()> {
    if nbytes > 8 {
      return Err(InvalidIntegerLength(nbytes).into());
    }
    self.reserve_put(nbytes)?;
    self.inner.put_int_le(value, nbytes);
    Ok(())
  }
}
