//! Python bindings and PyO3 conversions for [`Bytes`], [`BytesMut`],
//! [`Utf8Bytes`](crate::Utf8Bytes), and [`Utf8BytesMut`](crate::Utf8BytesMut).
//!
//! Enabling the `pyo3` feature provides:
//!
//! - Direct `FromPyObject` and `IntoPyObject` implementations on [`Vec<u8, S>`](crate::Vec),
//!   [`VecMut<u8, S>`](crate::VecMut), [`Utf8Vec<S>`](crate::Utf8Vec), and
//!   [`Utf8VecMut<S>`](crate::Utf8VecMut) across all handle budgets `S`, including zero-copy
//!   adoption of Python `bytes` and `str` objects through `from_owner` when shared ownership is
//!   available.
//! - Rust `From` and `TryFrom` conversions with PyO3's `Bound<'_, PyBytes>`,
//!   `Bound<'_, PyByteArray>`, and `Bound<'_, PyString>`.
//! - `From<Error> for PyErr` conversions for `packvec`'s fallible error types.
//! - Python extension-module wrapper classes ([`PyBytes`], [`PyBytesMut`], [`PyUtf8Bytes`],
//!   [`PyUtf8BytesMut`]) and [`register_classes`] for exposing them in downstream Python modules.

// `pyo3` links the standard library on every supported host target.
#[cfg(not(feature = "std"))]
extern crate std;

mod bytes;
mod bytes_mut;
mod conversions;
mod utf8_bytes;
mod utf8_bytes_mut;

use core::{cmp::Ordering, ffi::c_int};
use std::{format, string::String, string::ToString, vec::Vec as StdVec};

use pyo3::{
  basic::CompareOp,
  buffer::PyUntypedBuffer,
  exceptions::{
    PyBufferError, PyIndexError, PyMemoryError, PyOverflowError, PyTypeError, PyUnicodeDecodeError,
    PyValueError,
  },
  ffi,
  prelude::*,
  types::{
    PyAny, PyByteArray, PyBytes as RawPyBytes, PyInt, PyMemoryView, PyModule, PyRange, PySlice,
    PyString, slice::PySliceIndices,
  },
};

pub use self::{
  bytes::PyBytes, bytes_mut::PyBytesMut, utf8_bytes::PyUtf8Bytes, utf8_bytes_mut::PyUtf8BytesMut,
};
use crate::{
  Buf, BufMut, ByteEditError, Bytes, BytesMut, FromBytesError, FromUtf8Error, InvalidCharBoundary,
  InvalidIntegerLength, LengthMismatch, OutOfBounds, RangeOutOfBounds, TryCopyToBytesError,
  TryGetError, TryGetIntegerError, TryPutError, TryPutIntegerCheckedError, TryPutIntegerError,
  TryReserveError, Utf8EditError, Utf8FormatError, Utf8IndexError,
};

/// Registers the `Bytes`, `BytesMut`, `Utf8Bytes`, and `Utf8BytesMut` Python classes on `m`.
///
/// `module_name` is assigned to each class's `__module__` attribute so that `repr()` and
/// `pickle` resolve the user-facing Python import path.
#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
pub fn register_classes(m: &Bound<'_, PyModule>, module_name: &str) -> PyResult<()> {
  m.add_class::<PyBytes>()?;
  m.getattr("Bytes")?.setattr("__module__", module_name)?;

  m.add_class::<PyBytesMut>()?;
  m.getattr("BytesMut")?.setattr("__module__", module_name)?;

  m.add_class::<PyUtf8Bytes>()?;
  m.getattr("Utf8Bytes")?.setattr("__module__", module_name)?;

  m.add_class::<PyUtf8BytesMut>()?;
  m.getattr("Utf8BytesMut")?
    .setattr("__module__", module_name)?;

  Ok(())
}

/// Preflights a Rust-side allocation of `additional` bytes so huge or hostile caller-supplied
/// sizes raise Python's `MemoryError` instead of aborting in an infallible allocation path.
pub(crate) fn py_check_alloc(additional: usize) -> PyResult<()> {
  if additional == 0 {
    return Ok(());
  }
  let mut probe: StdVec<u8> = StdVec::new();
  probe
    .try_reserve_exact(additional)
    .map_err(|_| PyMemoryError::new_err("allocation failed"))
}

/// Copies a 1D C-contiguous Python byte buffer (`u8` or `i8` elements) into a newly allocated
/// `std::vec::Vec<u8>`, enforcing `max_len` and preflighting `MemoryError` before allocating.
///
/// Never forms a `&[u8]` reference over Python-owned buffer memory.
pub(crate) fn py_readable_buffer_snapshot_bounded(
  value: &Bound<'_, PyAny>,
  max_len: usize,
) -> PyResult<StdVec<u8>> {
  if let Ok(py_bytes) = value.cast::<RawPyBytes>() {
    let slice = py_bytes.as_bytes();
    if slice.len() > max_len {
      return Err(
        TryPutError {
          requested: slice.len(),
          available: max_len,
        }
        .into(),
      );
    }
    if slice.is_empty() {
      return Ok(StdVec::new());
    }
    py_check_alloc(slice.len())?;
    let mut snapshot = StdVec::new();
    snapshot
      .try_reserve_exact(slice.len())
      .map_err(|_| PyMemoryError::new_err("allocation failed"))?;
    snapshot.extend_from_slice(slice);
    return Ok(snapshot);
  }

  let py = value.py();
  let untyped = match PyUntypedBuffer::get(value) {
    Ok(buffer) => buffer,
    Err(err) if err.is_instance_of::<PyTypeError>(py) => return Err(err),
    Err(_) => {
      return Err(PyBufferError::new_err(
        "expected a readable 1D C-contiguous byte buffer",
      ));
    }
  };

  if untyped.dimensions() != 1 || !untyped.is_c_contiguous() {
    return Err(PyBufferError::new_err(
      "expected a readable 1D C-contiguous byte buffer",
    ));
  }

  if let Ok(typed_u8) = untyped.as_typed::<u8>() {
    let item_count = typed_u8.item_count();
    if item_count > max_len {
      return Err(
        TryPutError {
          requested: item_count,
          available: max_len,
        }
        .into(),
      );
    }
    if item_count == 0 {
      return Ok(StdVec::new());
    }
    py_check_alloc(item_count)?;
    let mut snapshot = StdVec::new();
    snapshot
      .try_reserve_exact(item_count)
      .map_err(|_| PyMemoryError::new_err("allocation failed"))?;
    snapshot.resize(item_count, 0);
    typed_u8.copy_to_slice(py, &mut snapshot)?;
    return Ok(snapshot);
  }

  if let Ok(typed_i8) = untyped.as_typed::<i8>() {
    let item_count = typed_i8.item_count();
    if item_count > max_len {
      return Err(
        TryPutError {
          requested: item_count,
          available: max_len,
        }
        .into(),
      );
    }
    if item_count == 0 {
      return Ok(StdVec::new());
    }
    py_check_alloc(item_count)?;
    let mut signed = StdVec::new();
    signed
      .try_reserve_exact(item_count)
      .map_err(|_| PyMemoryError::new_err("allocation failed"))?;
    signed.resize(item_count, 0);
    typed_i8.copy_to_slice(py, &mut signed)?;
    return Ok(signed.into_iter().map(|byte| byte as u8).collect());
  }

  Err(PyBufferError::new_err(
    "expected a readable 1D C-contiguous byte buffer",
  ))
}

pub(crate) fn py_readable_buffer_snapshot(value: &Bound<'_, PyAny>) -> PyResult<StdVec<u8>> {
  py_readable_buffer_snapshot_bounded(value, isize::MAX as usize)
}

/// Immutable byte storage pinned inside a [`BufferOwner`] for the lifetime of an exported
/// PEP 3118 `Py_buffer`.
pub(crate) enum BufferBacking {
  Shared(Bytes),
  #[cfg(not(packvec_atomic))]
  Owned(StdVec<u8>),
}

impl BufferBacking {
  fn as_slice(&self) -> &[u8] {
    match self {
      Self::Shared(bytes) => bytes.as_slice(),
      #[cfg(not(packvec_atomic))]
      Self::Owned(vec) => vec.as_slice(),
    }
  }
}

/// Frozen heap owner that pins immutable byte storage for the lifetime of an exported
/// PEP 3118 `Py_buffer`.
#[pyclass(frozen)]
struct BufferOwner(BufferBacking);

/// Populates a read-only PEP 3118 `Py_buffer` backed by `backing` pinned inside a frozen Python
/// heap object.
///
/// # Safety
///
/// `view` must be either null or a valid, writable pointer to an uninitialized `ffi::Py_buffer`
/// supplied by Python's buffer protocol slot.
pub(crate) unsafe fn fill_readonly_pybuffer(
  py: Python<'_>,
  view: *mut ffi::Py_buffer,
  backing: BufferBacking,
  flags: c_int,
) -> PyResult<()> {
  if view.is_null() {
    return Err(PyBufferError::new_err("Py_buffer pointer is null"));
  }
  let len = ffi::Py_ssize_t::try_from(backing.as_slice().len())
    .map_err(|_| PyBufferError::new_err("buffer length exceeds Py_ssize_t::MAX"))?;
  let owner = Py::new(py, BufferOwner(backing))?;
  let slice_ptr = owner.get().0.as_slice().as_ptr();
  // SAFETY:
  // - `py` proves the current thread is attached to the Python interpreter.
  // - `view` was checked non-null above and satisfies the caller's `Py_buffer` contract.
  // - `owner` is a `#[pyclass(frozen)]` object allocated on the Python heap, so `owner.get().0`
  //   is never moved or mutably aliased while `owner`'s Python reference count remains positive;
  //   external `Bytes`, inline `Bytes`, and heap `StdVec<u8>` payloads all keep a stable, aligned
  //   `slice_ptr` for `len` bytes across the entire lifetime of `owner`.
  // - `readonly` is `1`: on success (`rc == 0`), `PyBuffer_FillInfo` increments `owner`'s
  //   reference count and stores it in `(*view).obj` until `PyBuffer_Release`; on failure
  //   (`rc < 0`, e.g. `PyBUF_WRITABLE`), `PyBuffer_FillInfo` sets `BufferError` without retaining
  //   `owner`, which then drops cleanly at scope exit.
  let rc = unsafe {
    ffi::PyBuffer_FillInfo(
      view,
      owner.as_ptr(),
      slice_ptr.cast_mut().cast(),
      len,
      1,
      flags,
    )
  };
  if rc < 0 {
    return Err(PyErr::fetch(py));
  }
  Ok(())
}

/// Snapshots `slice` into a pinned [`BufferBacking`] for read-only PEP 3118 export on mutable
/// wrapper classes (`BytesMut` and `Utf8BytesMut`) so later mutations or reallocations never
/// dangle or alias an open `memoryview`.
pub(crate) fn snapshot_bytes_for_pybuffer(slice: &[u8]) -> PyResult<BufferBacking> {
  if slice.is_empty() {
    return Ok(BufferBacking::Shared(Bytes::new()));
  }
  if slice.len() <= Bytes::INLINE_CAPACITY {
    return Bytes::try_copy_from_slice(slice)
      .map(BufferBacking::Shared)
      .map_err(Into::into);
  }
  py_check_alloc(slice.len())?;
  let mut owned = StdVec::new();
  owned
    .try_reserve_exact(slice.len())
    .map_err(|_| PyMemoryError::new_err("allocation failed"))?;
  owned.extend_from_slice(slice);
  #[cfg(packvec_atomic)]
  {
    Ok(BufferBacking::Shared(Bytes::from(owned)))
  }
  #[cfg(not(packvec_atomic))]
  {
    Ok(BufferBacking::Owned(owned))
  }
}

/// Verifies that consuming `cnt` bytes from a UTF-8 wrapper preserves its character-boundary
/// invariant.
pub(crate) fn validate_utf8_advance(value: &str, cnt: usize) -> PyResult<()> {
  if cnt > value.len() {
    return Err(PyBufferError::new_err(format!(
      "cannot advance past remaining: {} > {}",
      cnt,
      value.len()
    )));
  }
  if !value.is_char_boundary(cnt) {
    return Err(PyValueError::new_err(format!(
      "cannot advance to byte {}: not a UTF-8 character boundary",
      cnt
    )));
  }
  Ok(())
}

macro_rules! read_utf8_buf {
  ($this:ident, $width:literal, $method:ident) => {{
    validate_utf8_advance($this.inner.as_str(), $width)?;
    let value = {
      let mut slice = &$this.inner.as_bytes()[..$width];
      Buf::$method(&mut slice)
    };
    $this.inner.advance($width);
    Ok(value)
  }};
}

macro_rules! read_utf8_buf_width {
  ($this:ident, $nbytes:ident, $method:ident) => {{
    let width = py_integer_width($nbytes)?;
    validate_utf8_advance($this.inner.as_str(), width)?;
    let value = {
      let mut slice = &$this.inner.as_bytes()[..width];
      Buf::$method(&mut slice, width)
    };
    $this.inner.advance(width);
    Ok(value)
  }};
}

pub(crate) use {read_utf8_buf, read_utf8_buf_width};

/// Converts a Unicode scalar-value offset into a UTF-8 byte offset within `s`, returning
/// `Some(s.len())` when `char_offset` equals the scalar count and `None` past the end.
pub(crate) fn char_offset_to_byte(s: &str, char_offset: usize) -> Option<usize> {
  if char_offset == 0 {
    return Some(0);
  }
  s.char_indices()
    .nth(char_offset - 1)
    .map(|(byte_idx, ch)| byte_idx + ch.len_utf8())
}

/// Mirrors `str(bytes(value))` for raw byte wrappers.
pub(crate) fn py_raw_str(value: &[u8], py: Python<'_>) -> PyResult<String> {
  Ok(String::from(RawPyBytes::new(py, value).str()?.to_str()?))
}

fn richcmp_ordering_to_bool(ordering: Ordering, op: CompareOp) -> bool {
  match op {
    CompareOp::Lt => ordering == Ordering::Less,
    CompareOp::Le => ordering != Ordering::Greater,
    CompareOp::Eq => ordering == Ordering::Equal,
    CompareOp::Ne => ordering != Ordering::Equal,
    CompareOp::Gt => ordering == Ordering::Greater,
    CompareOp::Ge => ordering != Ordering::Less,
  }
}

pub(crate) enum NormalizedSubscript {
  Index(usize),
  Slice(PySliceIndices),
}

pub(crate) fn normalized_slice_positions(indices: &PySliceIndices) -> PyResult<StdVec<usize>> {
  py_check_alloc(
    indices
      .slicelength
      .saturating_mul(core::mem::size_of::<usize>()),
  )?;
  let mut positions = StdVec::with_capacity(indices.slicelength);
  let mut position = indices.start;
  let mut remaining = indices.slicelength;

  while remaining != 0 {
    positions.push(normalized_slice_position(position)?);
    remaining -= 1;
    if remaining != 0 {
      position = position
        .checked_add(indices.step)
        .ok_or_else(|| PyIndexError::new_err("slice index out of range"))?;
    }
  }

  Ok(positions)
}

fn normalized_slice_position(position: isize) -> PyResult<usize> {
  usize::try_from(position).map_err(|_| PyIndexError::new_err("slice index out of range"))
}

fn py_index_int<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyInt>> {
  if let Ok(int_val) = value.cast::<PyInt>() {
    return Ok(int_val.clone());
  }

  Ok(
    value
      .py()
      .get_type::<PyRange>()
      .call1((value,))?
      .getattr("stop")?
      .cast_into::<PyInt>()?,
  )
}

pub(crate) fn py_offset(value: &Bound<'_, PyAny>, name: &str) -> PyResult<usize> {
  let offset = py_index_int(value)?.extract::<i128>()?;
  if offset < 0 {
    return Err(PyIndexError::new_err(format!("{name} must be nonnegative")));
  }
  usize::try_from(offset).map_err(|_| PyOverflowError::new_err(format!("{name} is too large")))
}

pub(crate) fn py_char_offset(
  value: &str,
  offset: &Bound<'_, PyAny>,
  name: &str,
) -> PyResult<usize> {
  let offset = py_offset(offset, name)?;
  char_offset_to_byte(value, offset)
    .ok_or_else(|| PyIndexError::new_err(format!("{name} out of range")))
}

pub(crate) fn py_char_range(
  value: &str,
  start: &Bound<'_, PyAny>,
  end: &Bound<'_, PyAny>,
) -> PyResult<(usize, usize)> {
  let start_offset = py_offset(start, "start")?;
  let end_offset = py_offset(end, "end")?;
  if start_offset > end_offset {
    return Err(PyValueError::new_err("start must not exceed end"));
  }
  let start = char_offset_to_byte(value, start_offset)
    .ok_or_else(|| PyIndexError::new_err("start out of range"))?;
  let end = char_offset_to_byte(value, end_offset)
    .ok_or_else(|| PyIndexError::new_err("end out of range"))?;
  Ok((start, end))
}

pub(crate) fn py_byte_range(
  len: usize,
  start: &Bound<'_, PyAny>,
  end: &Bound<'_, PyAny>,
) -> PyResult<(usize, usize)> {
  let start = py_offset(start, "start")?;
  let end = py_offset(end, "end")?;
  if start > end {
    return Err(PyValueError::new_err("start must not exceed end"));
  }
  if end > len {
    return Err(PyIndexError::new_err("slice range out of bounds"));
  }
  Ok((start, end))
}

pub(crate) fn normalize_subscript(
  index: &Bound<'_, PyAny>,
  logical_len: usize,
  index_error: &'static str,
) -> PyResult<NormalizedSubscript> {
  let py = index.py();
  let logical_len = isize::try_from(logical_len).map_err(|_| PyIndexError::new_err(index_error))?;

  if let Ok(slice) = index.cast::<PySlice>() {
    return slice.indices(logical_len).map(NormalizedSubscript::Slice);
  }

  let index = py_index_int(index)?.extract::<isize>().map_err(|err| {
    if err.is_instance_of::<PyOverflowError>(py) {
      PyIndexError::new_err(index_error)
    } else {
      err
    }
  })?;
  let normalized = if index < 0 {
    logical_len.checked_add(index)
  } else {
    Some(index)
  };
  match normalized.filter(|idx| (0..logical_len).contains(idx)) {
    Some(idx) => Ok(NormalizedSubscript::Index(idx as usize)),
    None => Err(PyIndexError::new_err(index_error)),
  }
}

pub(crate) fn py_bytes_getitem(data: &[u8], index: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
  let py = index.py();
  match normalize_subscript(index, data.len(), "buffer index out of range")? {
    NormalizedSubscript::Index(idx) => Ok(data[idx].into_pyobject(py)?.into_any().unbind()),
    NormalizedSubscript::Slice(indices) => {
      if indices.slicelength == 0 {
        return Ok(RawPyBytes::new(py, &[]).into());
      }
      if indices.step == 1 {
        let start = normalized_slice_position(indices.start)?;
        let stop = normalized_slice_position(indices.stop)?;
        return Ok(RawPyBytes::new(py, &data[start..stop]).into());
      }
      py_check_alloc(indices.slicelength)?;
      let mut result = StdVec::with_capacity(indices.slicelength);
      for position in normalized_slice_positions(&indices)? {
        result.push(data[position]);
      }
      Ok(RawPyBytes::new(py, &result).into())
    }
  }
}

pub(crate) fn py_str_getitem(value: &str, index: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
  let py = index.py();
  let char_len = value.chars().count();
  match normalize_subscript(index, char_len, "string index out of range")? {
    NormalizedSubscript::Index(idx) => {
      let ch = value
        .chars()
        .nth(idx)
        .ok_or_else(|| PyIndexError::new_err("string index out of range"))?;
      let mut buf = [0u8; 4];
      Ok(PyString::new(py, ch.encode_utf8(&mut buf)).into())
    }
    NormalizedSubscript::Slice(indices) if indices.step == 1 => {
      if indices.slicelength == 0 {
        return Ok(PyString::new(py, "").into());
      }
      let start = char_offset_to_byte(value, normalized_slice_position(indices.start)?)
        .ok_or_else(|| PyIndexError::new_err("string index out of range"))?;
      let stop = char_offset_to_byte(value, normalized_slice_position(indices.stop)?)
        .ok_or_else(|| PyIndexError::new_err("string index out of range"))?;
      Ok(PyString::new(py, &value[start..stop]).into())
    }
    NormalizedSubscript::Slice(indices) => {
      py_check_alloc(
        char_len
          .saturating_mul(core::mem::size_of::<char>())
          .saturating_add(indices.slicelength.saturating_mul(4)),
      )?;
      let chars: StdVec<char> = value.chars().collect();
      let mut result = String::with_capacity(indices.slicelength);
      for position in normalized_slice_positions(&indices)? {
        let ch = chars
          .get(position)
          .ok_or_else(|| PyIndexError::new_err("string index out of range"))?;
        result.push(*ch);
      }
      Ok(PyString::new(py, &result).into())
    }
  }
}

pub(crate) fn py_bytes_richcmp(
  value: &[u8],
  other: &Bound<'_, PyAny>,
  op: CompareOp,
) -> PyResult<Py<PyAny>> {
  if let Ok(other_ref) = other.extract::<PyRef<'_, PyBytes>>() {
    return Ok(
      richcmp_ordering_to_bool(value.cmp(other_ref.as_ref()), op)
        .into_pyobject(other.py())?
        .to_owned()
        .into_any()
        .unbind(),
    );
  }
  if let Ok(other_ref) = other.extract::<PyRef<'_, PyBytesMut>>() {
    return Ok(
      richcmp_ordering_to_bool(value.cmp(other_ref.as_ref()), op)
        .into_pyobject(other.py())?
        .to_owned()
        .into_any()
        .unbind(),
    );
  }

  let surrogate = RawPyBytes::new(other.py(), value);
  let method = match op {
    CompareOp::Lt => "__lt__",
    CompareOp::Le => "__le__",
    CompareOp::Eq => "__eq__",
    CompareOp::Ne => "__ne__",
    CompareOp::Gt => "__gt__",
    CompareOp::Ge => "__ge__",
  };

  if other.is_exact_instance_of::<PyByteArray>() || other.is_exact_instance_of::<PyMemoryView>() {
    return Ok(surrogate.rich_compare(other, op)?.unbind());
  }

  Ok(surrogate.call_method1(method, (other,))?.unbind())
}

pub(crate) fn py_str_richcmp(
  value: &str,
  other: &Bound<'_, PyAny>,
  op: CompareOp,
) -> PyResult<Py<PyAny>> {
  if let Ok(other_ref) = other.extract::<PyRef<'_, PyUtf8Bytes>>() {
    return Ok(
      richcmp_ordering_to_bool(value.cmp(other_ref.as_str()), op)
        .into_pyobject(other.py())?
        .to_owned()
        .into_any()
        .unbind(),
    );
  }
  if let Ok(other_ref) = other.extract::<PyRef<'_, PyUtf8BytesMut>>() {
    return Ok(
      richcmp_ordering_to_bool(value.cmp(other_ref.as_str()), op)
        .into_pyobject(other.py())?
        .to_owned()
        .into_any()
        .unbind(),
    );
  }

  let method = match op {
    CompareOp::Lt => "__lt__",
    CompareOp::Le => "__le__",
    CompareOp::Eq => "__eq__",
    CompareOp::Ne => "__ne__",
    CompareOp::Gt => "__gt__",
    CompareOp::Ge => "__ge__",
  };
  Ok(
    PyString::new(other.py(), value)
      .call_method1(method, (other,))?
      .unbind(),
  )
}

pub(crate) fn py_bytes_contains(value: &[u8], item: &Bound<'_, PyAny>) -> PyResult<bool> {
  RawPyBytes::new(item.py(), value).contains(item)
}

pub(crate) fn py_str_contains(value: &str, item: &Bound<'_, PyAny>) -> PyResult<bool> {
  PyString::new(item.py(), value).contains(item)
}

pub(crate) fn py_integer_width(value: &Bound<'_, PyAny>) -> PyResult<usize> {
  let width = py_index_int(value)?.extract::<i128>()?;
  if (0..=8).contains(&width) {
    Ok(width as usize)
  } else {
    Err(PyValueError::new_err("nbytes must be in the range 0..=8"))
  }
}

fn py_assignment_byte(value: &Bound<'_, PyAny>) -> PyResult<u8> {
  py_index_int(value)?.extract::<u8>()
}

fn py_slice_assignment_bytes(value: &Bound<'_, PyAny>) -> PyResult<StdVec<u8>> {
  let py = value.py();
  let bytes = PyByteArray::new(py, &[]);
  bytes.call_method1("__setitem__", (PySlice::full(py), value))?;
  let len = bytes.len();
  py_check_alloc(len)?;
  Ok(bytes.to_vec())
}

pub(crate) trait PyBufCommon: Sized {
  fn py_try_split_to(&mut self, at: usize) -> Result<Self, OutOfBounds>;
  fn py_try_split_off(&mut self, at: usize) -> Result<Self, OutOfBounds>;
  fn py_try_slice(&self, start: usize, end: usize) -> PyResult<Self>;
  fn py_try_advance(&mut self, cnt: usize) -> Result<(), OutOfBounds>;
}

impl PyBufCommon for Bytes {
  #[inline]
  fn py_try_split_to(&mut self, at: usize) -> Result<Self, OutOfBounds> {
    self.try_split_to(at)
  }

  #[inline]
  fn py_try_split_off(&mut self, at: usize) -> Result<Self, OutOfBounds> {
    self.try_split_off(at)
  }

  #[inline]
  fn py_try_slice(&self, start: usize, end: usize) -> PyResult<Self> {
    self.try_slice(start..end).map_err(Into::into)
  }

  #[inline]
  fn py_try_advance(&mut self, cnt: usize) -> Result<(), OutOfBounds> {
    self.try_advance(cnt)
  }
}

impl PyBufCommon for BytesMut {
  #[inline]
  fn py_try_split_to(&mut self, at: usize) -> Result<Self, OutOfBounds> {
    self.try_split_to(at)
  }

  #[inline]
  fn py_try_split_off(&mut self, at: usize) -> Result<Self, OutOfBounds> {
    self.try_split_off(at)
  }

  #[inline]
  fn py_try_slice(&self, start: usize, end: usize) -> PyResult<Self> {
    let len = self.len();
    if start > end || end > len {
      return Err(RangeOutOfBounds::new(start, end, len).into());
    }
    let sub = &self.as_slice()[start..end];
    py_check_alloc(sub.len())?;
    Self::try_copy_from_slice(sub).map_err(Into::into)
  }

  #[inline]
  fn py_try_advance(&mut self, cnt: usize) -> Result<(), OutOfBounds> {
    self.try_advance(cnt)
  }
}

pub(crate) trait PyBufExt: Buf + AsRef<[u8]> + PyBufCommon + Sized {
  fn py_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, RawPyBytes> {
    RawPyBytes::new(py, self.as_ref())
  }

  fn py_to_string<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyString>> {
    crate::utf8::validate_utf8(self.as_ref())
      .map(|s| PyString::new(py, s))
      .map_err(|err| PyUnicodeDecodeError::new_err_from_utf8(py, self.as_ref(), err))
  }

  fn py_contains(&self, item: &Bound<'_, PyAny>) -> PyResult<bool> {
    py_bytes_contains(self.as_ref(), item)
  }

  fn py_getitem(&self, index: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    py_bytes_getitem(self.as_ref(), index)
  }

  fn py_richcmp(&self, other: &Bound<'_, PyAny>, op: CompareOp) -> PyResult<Py<PyAny>> {
    py_bytes_richcmp(self.as_ref(), other, op)
  }

  fn py_get_u8(&mut self) -> PyResult<u8> {
    self.try_get_u8().map_err(Into::into)
  }

  fn py_get_i8(&mut self) -> PyResult<i8> {
    self.try_get_i8().map_err(Into::into)
  }

  fn py_get_u16(&mut self) -> PyResult<u16> {
    self.try_get_u16().map_err(Into::into)
  }

  fn py_get_u16_le(&mut self) -> PyResult<u16> {
    self.try_get_u16_le().map_err(Into::into)
  }

  fn py_get_i16(&mut self) -> PyResult<i16> {
    self.try_get_i16().map_err(Into::into)
  }

  fn py_get_i16_le(&mut self) -> PyResult<i16> {
    self.try_get_i16_le().map_err(Into::into)
  }

  fn py_get_u32(&mut self) -> PyResult<u32> {
    self.try_get_u32().map_err(Into::into)
  }

  fn py_get_u32_le(&mut self) -> PyResult<u32> {
    self.try_get_u32_le().map_err(Into::into)
  }

  fn py_get_i32(&mut self) -> PyResult<i32> {
    self.try_get_i32().map_err(Into::into)
  }

  fn py_get_i32_le(&mut self) -> PyResult<i32> {
    self.try_get_i32_le().map_err(Into::into)
  }

  fn py_get_f32(&mut self) -> PyResult<f32> {
    self.try_get_f32().map_err(Into::into)
  }

  fn py_get_f32_le(&mut self) -> PyResult<f32> {
    self.try_get_f32_le().map_err(Into::into)
  }

  fn py_get_u64(&mut self) -> PyResult<u64> {
    self.try_get_u64().map_err(Into::into)
  }

  fn py_get_u64_le(&mut self) -> PyResult<u64> {
    self.try_get_u64_le().map_err(Into::into)
  }

  fn py_get_i64(&mut self) -> PyResult<i64> {
    self.try_get_i64().map_err(Into::into)
  }

  fn py_get_i64_le(&mut self) -> PyResult<i64> {
    self.try_get_i64_le().map_err(Into::into)
  }

  fn py_get_f64(&mut self) -> PyResult<f64> {
    self.try_get_f64().map_err(Into::into)
  }

  fn py_get_f64_le(&mut self) -> PyResult<f64> {
    self.try_get_f64_le().map_err(Into::into)
  }

  fn py_get_u128(&mut self) -> PyResult<u128> {
    self.try_get_u128().map_err(Into::into)
  }

  fn py_get_u128_le(&mut self) -> PyResult<u128> {
    self.try_get_u128_le().map_err(Into::into)
  }

  fn py_get_i128(&mut self) -> PyResult<i128> {
    self.try_get_i128().map_err(Into::into)
  }

  fn py_get_i128_le(&mut self) -> PyResult<i128> {
    self.try_get_i128_le().map_err(Into::into)
  }

  fn py_get_uint_object(&mut self, nbytes: &Bound<'_, PyAny>) -> PyResult<u64> {
    self
      .try_get_uint(py_integer_width(nbytes)?)
      .map_err(Into::into)
  }

  fn py_get_uint_le_object(&mut self, nbytes: &Bound<'_, PyAny>) -> PyResult<u64> {
    self
      .try_get_uint_le(py_integer_width(nbytes)?)
      .map_err(Into::into)
  }

  fn py_get_int_object(&mut self, nbytes: &Bound<'_, PyAny>) -> PyResult<i64> {
    self
      .try_get_int(py_integer_width(nbytes)?)
      .map_err(Into::into)
  }

  fn py_get_int_le_object(&mut self, nbytes: &Bound<'_, PyAny>) -> PyResult<i64> {
    self
      .try_get_int_le(py_integer_width(nbytes)?)
      .map_err(Into::into)
  }

  fn py_split_to(&mut self, at: usize) -> PyResult<Self> {
    self.py_try_split_to(at).map_err(Into::into)
  }

  fn py_split_off(&mut self, at: usize) -> PyResult<Self> {
    self.py_try_split_off(at).map_err(Into::into)
  }

  fn py_slice(&self, start: usize, end: usize) -> PyResult<Self> {
    if start > end {
      return Err(PyValueError::new_err("start must not exceed end"));
    }
    self.py_try_slice(start, end)
  }

  fn py_advance(&mut self, cnt: usize) -> PyResult<()> {
    self.py_try_advance(cnt).map_err(|error| {
      PyBufferError::new_err(format!(
        "cannot advance {} bytes, only {} bytes available",
        error.requested, error.available
      ))
    })
  }
}

impl<T> PyBufExt for T where T: Buf + AsRef<[u8]> + PyBufCommon {}

pub(crate) trait PyBufMutExt: PyBufExt + AsMut<[u8]> + BufMut {
  fn py_setitem(
    &mut self,
    index: &Bound<'_, PyAny>,
    value: &Bound<'_, PyAny>,
    self_assignment: Option<StdVec<u8>>,
  ) -> PyResult<()> {
    let normalized = normalize_subscript(index, self.as_ref().len(), "buffer index out of range")?;

    match normalized {
      NormalizedSubscript::Index(idx) => {
        let byte = py_assignment_byte(value)?;
        self.as_mut()[idx] = byte;
        Ok(())
      }
      NormalizedSubscript::Slice(indices) => {
        let bytes = match self_assignment {
          Some(bytes) => bytes,
          None => py_slice_assignment_bytes(value)?,
        };

        if indices.step == 1 {
          let start = normalized_slice_position(indices.start)?;
          let len = indices.slicelength;
          if bytes.len() != len {
            return Err(PyValueError::new_err(format!(
              "attempt to assign bytes of size {} to slice of size {}",
              bytes.len(),
              len
            )));
          }
          self.as_mut()[start..start + len].copy_from_slice(&bytes);
          return Ok(());
        }

        let positions = normalized_slice_positions(&indices)?;
        if bytes.len() != positions.len() {
          return Err(PyValueError::new_err(format!(
            "attempt to assign bytes of size {} to slice of size {}",
            bytes.len(),
            positions.len()
          )));
        }

        let data = self.as_mut();
        for (position, byte) in positions.into_iter().zip(bytes) {
          data[position] = byte;
        }
        Ok(())
      }
    }
  }
}

impl<T> PyBufMutExt for T where T: PyBufExt + AsMut<[u8]> + BufMut {}

// ── From<Error> for PyErr conversions ────────────────────────────────────────

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl From<OutOfBounds> for PyErr {
  fn from(err: OutOfBounds) -> PyErr {
    PyIndexError::new_err(err.to_string())
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl From<RangeOutOfBounds> for PyErr {
  fn from(err: RangeOutOfBounds) -> PyErr {
    if err.start > err.end {
      PyValueError::new_err("start must not exceed end")
    } else {
      PyIndexError::new_err(err.to_string())
    }
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl From<LengthMismatch> for PyErr {
  fn from(err: LengthMismatch) -> PyErr {
    PyValueError::new_err(err.to_string())
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl From<TryPutError> for PyErr {
  fn from(err: TryPutError) -> PyErr {
    PyBufferError::new_err(format!(
      "cannot put {} bytes, only {} bytes available",
      err.requested, err.available
    ))
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl From<TryReserveError> for PyErr {
  fn from(err: TryReserveError) -> PyErr {
    match err {
      TryReserveError::CapacityOverflow | TryReserveError::AllocError => {
        PyMemoryError::new_err(err.to_string())
      }
      TryReserveError::Bounded(bounded) => bounded.into(),
    }
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl From<ByteEditError> for PyErr {
  fn from(err: ByteEditError) -> PyErr {
    match err {
      ByteEditError::Range(range) => range.into(),
      ByteEditError::Capacity(capacity) => capacity.into(),
    }
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl From<TryGetError> for PyErr {
  fn from(err: TryGetError) -> PyErr {
    PyBufferError::new_err(format!(
      "cannot get {} bytes, only {} bytes available",
      err.requested, err.available
    ))
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl From<InvalidIntegerLength> for PyErr {
  fn from(err: InvalidIntegerLength) -> PyErr {
    PyValueError::new_err(err.to_string())
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl From<TryGetIntegerError> for PyErr {
  fn from(err: TryGetIntegerError) -> PyErr {
    match err {
      TryGetIntegerError::NotEnoughBytes(not_enough) => not_enough.into(),
      TryGetIntegerError::InvalidLength(invalid) => invalid.into(),
    }
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl From<TryPutIntegerError> for PyErr {
  fn from(err: TryPutIntegerError) -> PyErr {
    match err {
      TryPutIntegerError::NotEnoughSpace(not_enough) => not_enough.into(),
      TryPutIntegerError::InvalidLength(invalid) => invalid.into(),
    }
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl From<TryPutIntegerCheckedError> for PyErr {
  fn from(err: TryPutIntegerCheckedError) -> PyErr {
    match err {
      TryPutIntegerCheckedError::InvalidLength(invalid) => invalid.into(),
      TryPutIntegerCheckedError::OutOfRange { .. } => PyOverflowError::new_err(err.to_string()),
      TryPutIntegerCheckedError::NotEnoughSpace(not_enough) => not_enough.into(),
    }
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl From<TryCopyToBytesError> for PyErr {
  fn from(err: TryCopyToBytesError) -> PyErr {
    match err {
      TryCopyToBytesError::NotEnoughBytes(not_enough) => not_enough.into(),
      TryCopyToBytesError::Capacity(capacity) => capacity.into(),
    }
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl From<InvalidCharBoundary> for PyErr {
  fn from(err: InvalidCharBoundary) -> PyErr {
    PyValueError::new_err(err.to_string())
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl From<Utf8IndexError> for PyErr {
  fn from(err: Utf8IndexError) -> PyErr {
    match err {
      Utf8IndexError::InvalidCharBoundary(boundary) => boundary.into(),
      Utf8IndexError::IndexOutOfBounds(oob) => oob.into(),
      Utf8IndexError::RangeOutOfBounds(range) => range.into(),
    }
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl From<Utf8EditError> for PyErr {
  fn from(err: Utf8EditError) -> PyErr {
    match err {
      Utf8EditError::Index(index) => index.into(),
      Utf8EditError::Capacity(capacity) => capacity.into(),
    }
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl From<Utf8FormatError> for PyErr {
  fn from(err: Utf8FormatError) -> PyErr {
    match err {
      Utf8FormatError::Capacity(capacity) => capacity.into(),
      Utf8FormatError::Formatter(fmt_err) => PyValueError::new_err(fmt_err.to_string()),
    }
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl<B: AsRef<[u8]>> From<FromUtf8Error<B>> for PyErr {
  fn from(err: FromUtf8Error<B>) -> PyErr {
    Python::try_attach(|py| {
      PyUnicodeDecodeError::new_err_from_utf8(py, err.as_bytes(), err.utf8_error())
    })
    .unwrap_or_else(|| PyValueError::new_err(err.to_string()))
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl From<FromBytesError> for PyErr {
  fn from(err: FromBytesError) -> PyErr {
    match err {
      FromBytesError::InvalidUtf8(utf8_err) => {
        PyValueError::new_err(format!("invalid UTF-8: {utf8_err}"))
      }
      FromBytesError::Capacity(capacity) => capacity.into(),
    }
  }
}
