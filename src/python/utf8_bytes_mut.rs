use core::ops::{Deref, DerefMut};
use std::{format, string::String};

use pyo3::{
  basic::CompareOp,
  exceptions::{PyMemoryError, PyUnicodeDecodeError, PyValueError},
  prelude::*,
  types::{PyAny, PyBytes as RawPyBytes, PyString},
};

use super::{
  PyBytesMut, PySharedUtf8Bytes, char_offset_to_byte,
  conversions::{extract_utf8_vec_mut, extract_vec_mut_u8},
  py_char_offset, py_char_range, py_integer_width, py_new_bytes, py_new_str, py_offset,
  py_readable_buffer_snapshot_bounded, py_result, py_str_contains, py_str_getitem, py_str_repr,
  py_str_richcmp, read_utf8_buf, read_utf8_buf_width, validate_utf8_advance,
};
use crate::{
  Buf, BytesMut, ConversionErrorKind, TryPutError, TryReserveError, Utf8Bytes, Utf8BytesMut,
};

#[derive(Debug)]
#[pyclass]
struct Utf8MutIter {
  data: String,
  offset: usize,
}

#[pymethods]
impl Utf8MutIter {
  fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
    slf
  }

  fn __next__<'py>(mut slf: PyRefMut<'py, Self>) -> PyResult<Option<Bound<'py, PyString>>> {
    let Some(ch) = slf.data.get(slf.offset..).and_then(|s| s.chars().next()) else {
      return Ok(None);
    };
    let mut buf = [0u8; 4];
    let py_ch = py_new_str(slf.py(), ch.encode_utf8(&mut buf))?;
    slf.offset += ch.len_utf8();
    Ok(Some(py_ch))
  }
}

/// Utf8BytesMut
///
/// Growable mutable UTF-8 string, the Python class of `packvec::Utf8BytesMut`. It offers
/// character-indexed editing (`push`, `push_str`, `insert_chars`, `insert_str_chars`,
/// `replace_range_chars`, `pop`, `truncate_chars`, `split_to_chars`, `split_off_chars`),
/// boundary-checked byte reads, and `freeze` into an immutable `Utf8Bytes` without copying heap
/// storage. It exports no buffer: `bytes(buf)` copies its UTF-8 bytes.
#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
#[pyclass(name = "Utf8BytesMut", from_py_object)]
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct PyUtf8BytesMut {
  inner: Utf8BytesMut,
}

impl PyUtf8BytesMut {
  /// Wraps a Rust [`Utf8BytesMut`] buffer for exposure as a Python `Utf8BytesMut` object.
  #[inline]
  pub const fn new(inner: Utf8BytesMut) -> Self {
    Self { inner }
  }

  /// Unwraps this Python wrapper into the underlying [`Utf8BytesMut`] buffer.
  #[inline]
  pub fn into_inner(self) -> Utf8BytesMut {
    self.inner
  }

  /// Borrows the underlying [`Utf8BytesMut`] buffer.
  #[inline]
  pub const fn as_inner(&self) -> &Utf8BytesMut {
    &self.inner
  }

  /// Mutably borrows the underlying [`Utf8BytesMut`] buffer.
  #[inline]
  pub fn as_inner_mut(&mut self) -> &mut Utf8BytesMut {
    &mut self.inner
  }

  /// Returns the visible contents as a string slice.
  #[inline]
  pub fn as_str(&self) -> &str {
    self.inner.as_str()
  }

  /// Returns the visible contents as a mutable string slice.
  #[inline]
  pub fn as_mut_str(&mut self) -> &mut str {
    self.inner.as_mut_str()
  }

  /// Returns the visible contents as a byte slice.
  #[inline]
  pub fn as_bytes(&self) -> &[u8] {
    self.inner.as_bytes()
  }
}

impl From<Utf8BytesMut> for PyUtf8BytesMut {
  #[inline]
  fn from(inner: Utf8BytesMut) -> Self {
    Self { inner }
  }
}

impl From<PyUtf8BytesMut> for Utf8BytesMut {
  #[inline]
  fn from(wrapper: PyUtf8BytesMut) -> Self {
    wrapper.inner
  }
}

impl AsRef<str> for PyUtf8BytesMut {
  #[inline]
  fn as_ref(&self) -> &str {
    self.inner.as_str()
  }
}

impl AsMut<str> for PyUtf8BytesMut {
  #[inline]
  fn as_mut(&mut self) -> &mut str {
    self.inner.as_mut_str()
  }
}

impl AsRef<[u8]> for PyUtf8BytesMut {
  #[inline]
  fn as_ref(&self) -> &[u8] {
    self.inner.as_bytes()
  }
}

impl AsRef<Utf8BytesMut> for PyUtf8BytesMut {
  #[inline]
  fn as_ref(&self) -> &Utf8BytesMut {
    &self.inner
  }
}

impl AsMut<Utf8BytesMut> for PyUtf8BytesMut {
  #[inline]
  fn as_mut(&mut self) -> &mut Utf8BytesMut {
    &mut self.inner
  }
}

impl Deref for PyUtf8BytesMut {
  type Target = Utf8BytesMut;

  #[inline]
  fn deref(&self) -> &Self::Target {
    &self.inner
  }
}

impl DerefMut for PyUtf8BytesMut {
  #[inline]
  fn deref_mut(&mut self) -> &mut Self::Target {
    &mut self.inner
  }
}

#[pymethods]
impl PyUtf8BytesMut {
  /// Create a new mutable UTF-8 string, empty or from a `str`.
  ///
  /// Args:
  ///     data: An optional `str`, or a `Utf8Bytes` or `Utf8BytesMut` object.
  #[new]
  #[pyo3(signature = (data = None))]
  fn py_new(data: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
    match data {
      None => Ok(Self::new(Utf8BytesMut::new())),
      Some(obj) => extract_utf8_vec_mut(obj).map(Self::new),
    }
  }

  /// Create from a string with pre-allocated capacity.
  ///
  /// Args:
  ///     capacity: The capacity to pre-allocate.
  ///
  /// Returns:
  ///     Utf8BytesMut: A new mutable UTF-8 buffer.
  ///
  /// Raises:
  ///     MemoryError: If the requested allocation cannot be satisfied.
  #[staticmethod]
  #[pyo3(name = "with_capacity")]
  fn py_with_capacity(capacity: usize) -> PyResult<Self> {
    if capacity > Utf8BytesMut::INLINE_CAPACITY && !BytesMut::GROWS {
      return Err(
        TryReserveError::Bounded(TryPutError {
          requested: capacity,
          available: Utf8BytesMut::INLINE_CAPACITY,
        })
        .into(),
      );
    }
    Utf8BytesMut::try_with_capacity(capacity)
      .map(Self::new)
      .map_err(Into::into)
  }

  /// Create from a string.
  ///
  /// Args:
  ///     s: A string to create the buffer from.
  ///
  /// Returns:
  ///     Utf8BytesMut: A new mutable UTF-8 buffer.
  ///
  /// Raises:
  ///     MemoryError: If the requested allocation cannot be satisfied.
  #[staticmethod]
  #[pyo3(name = "from_str")]
  fn py_from_str(s: &Bound<'_, PyString>) -> PyResult<Self> {
    extract_utf8_vec_mut(s.as_any()).map(Self::new)
  }

  /// Create a new mutable UTF-8 string from a bytes-like object that holds valid UTF-8.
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
    let raw = extract_vec_mut_u8(data)?;
    Utf8BytesMut::from_utf8(raw)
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
      let mut out = Utf8BytesMut::try_with_capacity(out_len)?;
      crate::utf8::write_lossy_utf8(raw, |piece| out.push_str(piece));
      debug_assert_eq!(out.len(), out_len);
      Ok(Self::new(out))
    };

    let max_len = if BytesMut::GROWS {
      isize::MAX as usize
    } else {
      Utf8BytesMut::INLINE_CAPACITY
    };
    if let Ok(raw_bytes) = data.cast::<RawPyBytes>() {
      let slice = raw_bytes.as_bytes();
      if slice.len() > max_len {
        return Err(
          TryReserveError::Bounded(TryPutError {
            requested: slice.len(),
            available: max_len,
          })
          .into(),
        );
      }
      if let Ok(valid) = crate::utf8::validate_utf8(slice) {
        return Utf8BytesMut::try_copy_from_str(valid)
          .map(Self::new)
          .map_err(Into::into);
      }
      return decode_lossy(slice);
    }
    let snapshot = py_readable_buffer_snapshot_bounded(data, max_len)?;
    if snapshot.len() <= Utf8BytesMut::INLINE_CAPACITY {
      if let Ok(valid) = crate::utf8::validate_utf8(&snapshot) {
        return Utf8BytesMut::try_copy_from_str(valid)
          .map(Self::new)
          .map_err(Into::into);
      }
      return decode_lossy(&snapshot);
    }
    #[cfg(any(feature = "std", feature = "alloc"))]
    let snapshot = if BytesMut::GROWS {
      match Utf8BytesMut::try_from(snapshot) {
        Ok(utf8) => return Ok(Self::new(utf8)),
        Err(err) => err.into_bytes(),
      }
    } else {
      snapshot
    };
    decode_lossy(&snapshot)
  }

  /// Return the contents as a Python string.
  fn __str__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyString>> {
    py_new_str(py, self.inner.as_str())
  }

  /// Return a representation that names the class, as `Utf8BytesMut("...")`.
  fn __repr__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyString>> {
    py_str_repr(py, "Utf8BytesMut", self.inner.as_str())
  }

  /// Return the number of Unicode scalar values.
  fn __len__(&self) -> usize {
    self.inner.as_str().chars().count()
  }

  /// Return whether the buffer is non-empty.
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

  /// Iterate over the characters of the buffer.
  fn __iter__(slf: PyRef<'_, Self>) -> PyResult<Py<Utf8MutIter>> {
    let s = slf.inner.as_str();
    let mut data = String::new();
    data
      .try_reserve_exact(s.len())
      .map_err(|_| PyMemoryError::new_err("allocation failed"))?;
    data.push_str(s);
    Py::new(slf.py(), Utf8MutIter { data, offset: 0 })
  }

  /// Return the UTF-8 bytes as a Python `bytes` object.
  fn __bytes__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, RawPyBytes>> {
    py_new_bytes(py, self.inner.as_bytes())
  }

  /// Support copy.copy.
  ///
  /// Raises:
  ///     MemoryError: If the requested allocation cannot be satisfied.
  #[pyo3(name = "__copy__")]
  fn py_copy(&self) -> PyResult<Self> {
    let s = self.inner.as_str();
    Utf8BytesMut::try_copy_from_str(s)
      .map(Self::new)
      .map_err(Into::into)
  }

  /// Support copy.deepcopy.
  ///
  /// Raises:
  ///     MemoryError: If the requested allocation cannot be satisfied.
  #[pyo3(name = "__deepcopy__")]
  fn py_deepcopy(&self, _memo: &Bound<'_, PyAny>) -> PyResult<Self> {
    self.py_copy()
  }

  /// Support pickling via `pickle.dumps` / `pickle.loads`.
  fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, (Py<PyString>,))> {
    let cls = py.get_type::<Self>();
    let from_str = cls.getattr("from_str")?;
    let data = py_new_str(py, self.inner.as_str())?;
    Ok((from_str.unbind(), (data.unbind(),)))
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

  /// Move the contents into a raw `BytesMut` object, leaving this string empty.
  #[pyo3(name = "into_bytes")]
  fn py_into_bytes(&mut self, py: Python<'_>) -> PyResult<Py<PyBytesMut>> {
    py_result(py, || {
      Ok(PyBytesMut::new(
        core::mem::take(&mut self.inner).into_bytes(),
      ))
    })
  }

  /// Append a character.
  ///
  /// Args:
  ///     ch: The character to append.
  #[pyo3(name = "push")]
  fn py_push(&mut self, ch: char) -> PyResult<()> {
    self.inner.try_push(ch).map_err(Into::into)
  }

  /// Append a string.
  ///
  /// Args:
  ///     s: The string to append.
  ///
  /// Raises:
  ///     MemoryError: If the requested allocation cannot be satisfied.
  #[pyo3(name = "push_str")]
  fn py_push_str(&mut self, s: &str) -> PyResult<()> {
    self.inner.try_push_str(s).map_err(Into::into)
  }

  /// Insert one Unicode scalar value at a character offset.
  #[pyo3(name = "insert_chars")]
  fn py_insert_chars(&mut self, index: &Bound<'_, PyAny>, ch: char) -> PyResult<()> {
    let byte_idx = py_char_offset(self.inner.as_str(), index, "index")?;
    self.inner.try_insert(byte_idx, ch).map_err(Into::into)
  }

  /// Insert a string at a character offset.
  #[pyo3(name = "insert_str_chars")]
  fn py_insert_str_chars(&mut self, index: &Bound<'_, PyAny>, s: &str) -> PyResult<()> {
    let byte_idx = py_char_offset(self.inner.as_str(), index, "index")?;
    self.inner.try_insert_str(byte_idx, s).map_err(Into::into)
  }

  /// Replace the character range `[start, end)` with a string.
  #[pyo3(name = "replace_range_chars")]
  fn py_replace_range_chars(
    &mut self,
    start: &Bound<'_, PyAny>,
    end: &Bound<'_, PyAny>,
    replacement: &str,
  ) -> PyResult<()> {
    let (start_byte, end_byte) = py_char_range(self.inner.as_str(), start, end)?;
    self
      .inner
      .try_replace_range(start_byte..end_byte, replacement)
      .map_err(Into::into)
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

  /// Clear the buffer.
  #[pyo3(name = "clear")]
  fn py_clear(&mut self) {
    self.inner.clear();
  }

  /// Truncate to `new_len` Unicode scalar values (characters).
  ///
  /// A length at or beyond the current character count leaves the buffer
  /// unchanged.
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
  ///     Utf8BytesMut: The content before the split point.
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
  ///     Utf8BytesMut: The content after the split point.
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

  /// Return an independent mutable copy of the Unicode scalar range `[start, end)`.
  #[pyo3(name = "slice_chars")]
  fn py_slice_chars(&self, start: &Bound<'_, PyAny>, end: &Bound<'_, PyAny>) -> PyResult<Self> {
    let (start, end) = py_char_range(self.inner.as_str(), start, end)?;
    let sub = &self.inner.as_str()[start..end];
    Utf8BytesMut::try_copy_from_str(sub)
      .map(Self::new)
      .map_err(Into::into)
  }

  /// Split and return all bytes.
  ///
  /// Returns:
  ///     Utf8BytesMut: All the bytes from the buffer.
  #[pyo3(name = "split")]
  fn py_split(&mut self, py: Python<'_>) -> PyResult<Py<Self>> {
    py_result(py, || Ok(Self::new(self.inner.split())))
  }

  /// Merge another buffer back into this one.
  ///
  /// Python uses non-consuming snapshot semantics: the call-entry contents of
  /// `other` are appended, while `other` remains valid and unchanged. This is
  /// intentionally distinct from the consuming Rust method.
  /// Passing this same Python object as `other` is rejected with `RuntimeError`
  /// by Python's mutable-borrow rules.
  ///
  /// Args:
  ///     other: The buffer to merge.
  ///
  /// Returns:
  ///     None: `other` remains valid and unchanged.
  #[pyo3(name = "unsplit")]
  fn py_unsplit(&mut self, other: PyRef<'_, Self>) -> PyResult<()> {
    let other_str = other.inner.as_str();
    self.inner.try_push_str(other_str).map_err(Into::into)
  }

  /// Convert this string into an immutable `Utf8Bytes`, leaving this string empty.
  ///
  /// Heap storage moves without copying where shared ownership is available, and is copied
  /// otherwise.
  ///
  /// Returns:
  ///     Utf8Bytes: The frozen contents.
  ///
  /// Raises:
  ///     BufferError: If the contents cannot be frozen or copied.
  ///     MemoryError: If the requested allocation cannot be satisfied.
  ///
  /// The string is then left as it was.
  #[pyo3(name = "freeze")]
  fn py_freeze(&mut self, py: Python<'_>) -> PyResult<Py<PySharedUtf8Bytes>> {
    py_result(py, || {
      let taken = core::mem::take(&mut self.inner);
      match taken.try_freeze() {
        Ok(frozen) => Ok(PySharedUtf8Bytes::new(frozen)),
        // The copy below would ask for more than what was just refused.
        Err(error) if error.kind() == ConversionErrorKind::AllocError => {
          self.inner = error.into_value();
          Err(TryReserveError::AllocError.into())
        }
        Err(error) => {
          let unfrozen = error.into_value();
          match Utf8Bytes::try_copy_from_str(unfrozen.as_str()) {
            Ok(copied) => Ok(PySharedUtf8Bytes::new(copied)),
            Err(err) => {
              self.inner = unfrozen;
              Err(err.into())
            }
          }
        }
      }
    })
  }

  /// Reserve capacity.
  ///
  /// Args:
  ///     additional: Additional capacity to reserve.
  ///
  /// Raises:
  ///     MemoryError: If the requested allocation cannot be satisfied.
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

  /// Return the capacity.
  #[pyo3(name = "capacity")]
  fn py_capacity(&self) -> usize {
    self.inner.capacity()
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
    self.inner.as_inner().is_inline()
  }

  /// Return whether the bytes are stored on the heap.
  #[pyo3(name = "is_heap")]
  fn py_is_heap(&self) -> bool {
    !self.inner.as_inner().is_inline()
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

  // ── UTF-8 boundary-checked Buf getters ─────────────────────────────────────

  /// Read an unsigned 8-bit integer from the underlying bytes.
  ///
  /// Advances the read cursor by 1 byte.
  ///
  /// Returns:
  ///     int: The decoded value.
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
  /// Advances the read cursor by 1 byte.
  ///
  /// Returns:
  ///     int: The decoded value.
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
  /// Advances the read cursor by 2 bytes.
  ///
  /// Returns:
  ///     int: The decoded value.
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
  /// Advances the read cursor by 2 bytes.
  ///
  /// Returns:
  ///     int: The decoded value.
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
  /// Advances the read cursor by 2 bytes.
  ///
  /// Returns:
  ///     int: The decoded value.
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
  /// Advances the read cursor by 2 bytes.
  ///
  /// Returns:
  ///     int: The decoded value.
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
  /// Advances the read cursor by 4 bytes.
  ///
  /// Returns:
  ///     int: The decoded value.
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
  /// Advances the read cursor by 4 bytes.
  ///
  /// Returns:
  ///     int: The decoded value.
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
  /// Advances the read cursor by 4 bytes.
  ///
  /// Returns:
  ///     int: The decoded value.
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
  /// Advances the read cursor by 4 bytes.
  ///
  /// Returns:
  ///     int: The decoded value.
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
  /// Advances the read cursor by 4 bytes.
  ///
  /// Returns:
  ///     float: The decoded value.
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
  /// Advances the read cursor by 4 bytes.
  ///
  /// Returns:
  ///     float: The decoded value.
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
  /// Advances the read cursor by 8 bytes.
  ///
  /// Returns:
  ///     int: The decoded value.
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
  /// Advances the read cursor by 8 bytes.
  ///
  /// Returns:
  ///     int: The decoded value.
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
  /// Advances the read cursor by 8 bytes.
  ///
  /// Returns:
  ///     int: The decoded value.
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
  /// Advances the read cursor by 8 bytes.
  ///
  /// Returns:
  ///     int: The decoded value.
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
  /// Advances the read cursor by 8 bytes.
  ///
  /// Returns:
  ///     float: The decoded value.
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
  /// Advances the read cursor by 8 bytes.
  ///
  /// Returns:
  ///     float: The decoded value.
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
  /// Advances the read cursor by 16 bytes.
  ///
  /// Returns:
  ///     int: The decoded value.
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
  /// Advances the read cursor by 16 bytes.
  ///
  /// Returns:
  ///     int: The decoded value.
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
  /// Advances the read cursor by 16 bytes.
  ///
  /// Returns:
  ///     int: The decoded value.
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
  /// Advances the read cursor by 16 bytes.
  ///
  /// Returns:
  ///     int: The decoded value.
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
  /// Advances the read cursor by `nbytes` bytes.
  ///
  /// Args:
  ///     nbytes: Number of bytes to read (0-8).
  ///
  /// Returns:
  ///     int: The decoded value.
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
  /// Advances the read cursor by `nbytes` bytes.
  ///
  /// Args:
  ///     nbytes: Number of bytes to read (0-8).
  ///
  /// Returns:
  ///     int: The decoded value.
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
  /// Advances the read cursor by `nbytes` bytes.
  ///
  /// Args:
  ///     nbytes: Number of bytes to read (0-8).
  ///
  /// Returns:
  ///     int: The decoded value.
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
  /// Advances the read cursor by `nbytes` bytes.
  ///
  /// Args:
  ///     nbytes: Number of bytes to read (0-8).
  ///
  /// Returns:
  ///     int: The decoded value.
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
