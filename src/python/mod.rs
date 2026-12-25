//! Python bindings and PyO3 conversions for [`Bytes`], [`BytesMut`],
//! [`Utf8Bytes`](crate::Utf8Bytes), and [`Utf8BytesMut`](crate::Utf8BytesMut).
//!
//! Enabling the `pyo3` feature, with `std`, provides:
//!
//! - Direct `FromPyObject` and `IntoPyObject` implementations on [`Vec<u8, S>`](crate::Vec),
//!   [`VecMut<u8, S>`](crate::VecMut), [`Utf8Vec<S>`](crate::Utf8Vec), and
//!   [`Utf8VecMut<S>`](crate::Utf8VecMut) across all handle budgets `S`. A Python `bytes` or `str`
//!   that fits a handle inline is copied inline. A longer exact built-in `bytes` or `str` is
//!   adopted without copying through `from_owner` when shared ownership is available; subclasses
//!   and builds without shared ownership copy instead.
//! - Rust `From` and `TryFrom` conversions with PyO3's `Bound<'_, PyBytes>`,
//!   `Bound<'_, PyByteArray>`, and `Bound<'_, PyString>`. Without shared ownership there is no
//!   `From<Bound<'_, PyBytes>>` for [`Bytes`]: `obj.extract::<Bytes>()` copies a `bytes` object
//!   that fits inline and refuses a longer one.
//! - `From<Error> for PyErr` conversions for `packvec`'s fallible error types.
//! - Python extension-module wrapper classes ([`PySharedBytes`], [`PyBytesMut`],
//!   [`PySharedUtf8Bytes`], [`PyUtf8BytesMut`]) and [`register_classes`] for exposing them in
//!   downstream Python modules.
//!
//! # Python references
//!
//! A handle that adopts a Python `bytes` or `str` holds a reference to that object, which lives
//! until the last clone or subrange of the handle is dropped. A drop on a thread that is not
//! attached to the interpreter releases the reference only when a thread next attaches through
//! PyO3, and a binary built with `--cfg pyo3_disable_reference_pool` aborts on such a drop, as it
//! does for any `Py<T>`.
//!
//! # Departures from smol-bytes
//!
//! The classes follow smol-bytes' Python binding, apart from these:
//!
//! - `Bytes` and `Utf8Bytes` export a read-only buffer without copying: `memoryview(x).obj` is a
//!   private object that keeps the handle's storage alive, where smol-bytes exports a `bytes` copy.
//!   `Utf8Bytes` is a bytes-like object too. `BytesMut` and `Utf8BytesMut` export no buffer, as in
//!   smol-bytes: `bytes(buf)` copies one.
//! - `BytesMut` freezes with one strategy, `freeze`, where smol-bytes has `freeze_shared` and
//!   `freeze_compact`, and `Bytes` has no `make_heap` or `try_make_inline`.
//! - A `Bytes` or `Utf8Bytes` object longer than the inline capacity is shared, not copied, when
//!   it is taken as a [`Bytes`] or [`Utf8Bytes`](crate::Utf8Bytes): by `Bytes(b)`,
//!   `Bytes.from_bytes(b)`, `Utf8Bytes(u)`, or a Rust function's argument. The handle is the
//!   object's own, so it adds no owner however often a value crosses. A handle of any other budget
//!   copies, as smol-bytes does.
//! - Additions: on `Bytes`, `from_str`, `len`, `is_empty`, `has_remaining`, `is_unique` and
//!   `copy_to_bytes`; on `BytesMut`, `extend_from_slice`, `extend_from_within` and
//!   `try_reclaim`; on the UTF-8 classes, `from_bytes`, `into_bytes`, `as_str`, `as_bytes`, `clear`
//!   and `truncate_bytes`.

mod bytes;
mod bytes_mut;
mod conversions;
mod utf8_bytes;
mod utf8_bytes_mut;

use core::{cmp::Ordering, ffi::c_int};
use std::{format, string::String, string::ToString, vec::Vec as StdVec};

use pyo3::{
  basic::CompareOp,
  buffer::{PyBuffer, PyUntypedBuffer},
  exceptions::{
    PyBufferError, PyIndexError, PyMemoryError, PyOverflowError, PyTypeError, PyUnicodeDecodeError,
    PyValueError,
  },
  ffi,
  prelude::*,
  sync::PyOnceLock,
  types::{
    PyAny, PyByteArray, PyBytes as RawPyBytes, PyInt, PyMemoryView, PyModule, PyRange, PySlice,
    PyString, slice::PySliceIndices,
  },
};

pub use self::{
  bytes::PySharedBytes, bytes_mut::PyBytesMut, utf8_bytes::PySharedUtf8Bytes,
  utf8_bytes_mut::PyUtf8BytesMut,
};
use crate::{
  Buf, BufMut, ByteEditError, Bytes, BytesMut, FromBytesError, FromUtf8Error, IntegerOutOfRange,
  InvalidCharBoundary, InvalidIntegerLength, LengthMismatch, OutOfBounds, RangeOutOfBounds,
  TryCopyToBytesError, TryGetError, TryGetIntegerError, TryPutError, TryPutIntegerCheckedError,
  TryPutIntegerError, TryReserveError, Utf8EditError, Utf8FormatError, Utf8IndexError,
};

/// Registers the `Bytes`, `BytesMut`, `Utf8Bytes`, and `Utf8BytesMut` Python classes on `m`.
///
/// The first registration that adds all four classes and sets all four `__module__` attributes
/// names their canonical module: `module_name` becomes their `__module__`, the import path that
/// `repr()` and `pickle` use. A registration that fails names nothing and sets back the
/// `__module__` attributes it changed, so a later registration names the module. Once it is
/// named, a registration adds the classes to its own module as aliases and keeps it, so a pickle
/// does not depend on which module registered last.
#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
pub fn register_classes(m: &Bound<'_, PyModule>, module_name: &str) -> PyResult<()> {
  m.add_class::<PySharedBytes>()?;
  m.add_class::<PyBytesMut>()?;
  m.add_class::<PySharedUtf8Bytes>()?;
  m.add_class::<PyUtf8BytesMut>()?;
  // Chosen once for the process, under a lock that a free-threaded interpreter needs too, and kept
  // only once all four classes carry it: CPython can refuse a `__module__` assignment.
  static CANONICAL_MODULE: PyOnceLock<String> = PyOnceLock::new();
  let py = m.py();
  CANONICAL_MODULE.get_or_try_init(py, || {
    let classes = [
      py.get_type::<PySharedBytes>(),
      py.get_type::<PyBytesMut>(),
      py.get_type::<PySharedUtf8Bytes>(),
      py.get_type::<PyUtf8BytesMut>(),
    ];
    let mut previous = StdVec::with_capacity(classes.len());
    for class in &classes {
      let set = class
        .getattr("__module__")
        .and_then(|module| class.setattr("__module__", module_name).map(|()| module));
      match set {
        Ok(module) => previous.push(module),
        Err(err) => {
          // A class whose module CPython refuses to set back keeps this one until a later
          // registration sets all four.
          for (class, module) in classes.iter().zip(previous) {
            let _ = class.setattr("__module__", module);
          }
          return Err(err);
        }
      }
    }
    Ok(module_name.to_string())
  })?;
  Ok(())
}

// A copy of `slice`, refused past `max_len` and reporting a refused allocation as `MemoryError`.
pub(super) fn bounded_copy(slice: &[u8], max_len: usize) -> PyResult<StdVec<u8>> {
  if slice.len() > max_len {
    return Err(
      TryPutError {
        requested: slice.len(),
        available: max_len,
      }
      .into(),
    );
  }
  let mut copy = StdVec::new();
  copy
    .try_reserve_exact(slice.len())
    .map_err(|_| PyMemoryError::new_err("allocation failed"))?;
  copy.extend_from_slice(slice);
  Ok(copy)
}

// A copy of `s`, refused past `max_len` bytes and reporting a refused allocation as `MemoryError`.
#[cfg(packvec_atomic)]
pub(super) fn bounded_copy_str(s: &str, max_len: usize) -> PyResult<String> {
  if s.len() > max_len {
    return Err(
      TryPutError {
        requested: s.len(),
        available: max_len,
      }
      .into(),
    );
  }
  let mut copy = String::new();
  copy
    .try_reserve_exact(s.len())
    .map_err(|_| PyMemoryError::new_err("allocation failed"))?;
  copy.push_str(s);
  Ok(copy)
}

/// Copies a Python `bytes`, a `BytesMut` or `Utf8BytesMut` object, or a 1D C-contiguous buffer of
/// one-byte elements (format `b`, `B` or `c`, under any byte order) into a newly allocated
/// `std::vec::Vec<u8>`, enforcing `max_len` and reporting a refused allocation as `MemoryError`.
///
/// It reads an immutable `bytes` object and the two mutable classes, which export no buffer, in
/// place. Every other object is copied through the buffer protocol while its export is held, and
/// no `&[u8]` reference is formed over the exported memory.
pub(crate) fn py_readable_buffer_snapshot_bounded(
  value: &Bound<'_, PyAny>,
  max_len: usize,
) -> PyResult<StdVec<u8>> {
  if let Ok(py_bytes) = value.cast::<RawPyBytes>() {
    return bounded_copy(py_bytes.as_bytes(), max_len);
  }
  if let Ok(wrapper) = value.cast::<PyBytesMut>() {
    return bounded_copy(wrapper.try_borrow()?.as_slice(), max_len);
  }
  if let Ok(wrapper) = value.cast::<PyUtf8BytesMut>() {
    return bounded_copy(wrapper.try_borrow()?.as_str().as_bytes(), max_len);
  }

  let py = value.py();
  // One export, held by a memoryview, serves both the checks and the copy.
  let view = match PyMemoryView::from(value) {
    Ok(view) => view,
    // An exporter's refusal of the request reads as one uniform error. Any other error, a
    // `MemoryError` or a busy borrow's `RuntimeError` among them, keeps its own type.
    Err(err)
      if err.is_instance_of::<PyBufferError>(py) || err.is_instance_of::<PyValueError>(py) =>
    {
      return Err(PyBufferError::new_err(
        "expected a readable 1D C-contiguous byte buffer",
      ));
    }
    Err(err) => return Err(err),
  };
  let result = py_byte_view_snapshot(&view, max_len);
  let _ = view.call_method0("release");
  result
}

// A copy of the bytes of a 1D C-contiguous view of one-byte elements, at most `max_len` of them.
fn py_byte_view_snapshot(view: &Bound<'_, PyMemoryView>, max_len: usize) -> PyResult<StdVec<u8>> {
  let py = view.py();
  let untyped = PyUntypedBuffer::get(view.as_any())?;
  if untyped.dimensions() != 1
    || !untyped.is_c_contiguous()
    || untyped.item_size() != 1
    || !is_byte_format(untyped.format().to_bytes())
  {
    return Err(PyBufferError::new_err(
      "expected a readable 1D C-contiguous byte buffer",
    ));
  }
  let item_count = untyped.item_count();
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
  let mut snapshot = StdVec::new();
  snapshot
    .try_reserve_exact(item_count)
    .map_err(|_| PyMemoryError::new_err("allocation failed"))?;
  snapshot.resize(item_count, 0);
  if let Ok(bytes) = untyped.as_typed::<u8>() {
    bytes.copy_to_slice(py, &mut snapshot)?;
    return Ok(snapshot);
  }
  drop(untyped);
  // pyo3 types a byte only under a byte order it matches, where a byte has none: `b`, `c`, and
  // the `<` or `!` that ctypes writes. A `B` view of the same export reads every such byte.
  let bytes_view = view.call_method1("cast", ("B",))?;
  let copied =
    PyBuffer::<u8>::get(&bytes_view).and_then(|bytes| bytes.copy_to_slice(py, &mut snapshot));
  let _ = bytes_view.call_method0("release");
  copied.map(|()| snapshot)
}

// A format of one-byte elements, `b`, `B` or `c`, under any byte-order prefix.
fn is_byte_format(format: &[u8]) -> bool {
  matches!(
    format,
    [b'b' | b'B' | b'c'] | [b'@' | b'=' | b'<' | b'>' | b'!', b'b' | b'B' | b'c']
  )
}

/// Immutable byte storage pinned inside a [`BufferOwner`] for the lifetime of an exported
/// PEP 3118 `Py_buffer`.
pub(crate) enum BufferBacking {
  Shared(Bytes),
}

impl BufferBacking {
  fn as_slice(&self) -> &[u8] {
    match self {
      Self::Shared(bytes) => bytes.as_slice(),
    }
  }
}

/// Frozen heap owner that pins immutable byte storage for the lifetime of an exported
/// PEP 3118 `Py_buffer`.
#[pyclass(frozen)]
struct BufferOwner(BufferBacking);

/// Populates a read-only PEP 3118 `Py_buffer` backed by the storage that `backing` returns, pinned
/// inside a frozen Python heap object. This is the whole body of a `__getbuffer__` slot.
///
/// CPython requires a failing `bf_getbuffer` to leave `view->obj` null. So `view->obj` is cleared
/// before anything here can fail, `backing` included, and only `PyBuffer_FillInfo`'s success sets
/// it again.
///
/// # Safety
///
/// `view` must be either null or a valid, writable pointer to an uninitialized `ffi::Py_buffer`
/// supplied by Python's buffer protocol slot.
pub(crate) unsafe fn fill_readonly_pybuffer(
  py: Python<'_>,
  view: *mut ffi::Py_buffer,
  flags: c_int,
  backing: impl FnOnce() -> PyResult<BufferBacking>,
) -> PyResult<()> {
  if view.is_null() {
    return Err(PyBufferError::new_err("Py_buffer pointer is null"));
  }
  // SAFETY: The caller's: a non-null `view` is valid for writes of a `Py_buffer`. `obj` is a raw
  // pointer, so the write neither reads nor drops what the consumer left there, initialized or
  // not, and it touches no other field.
  unsafe { (&raw mut (*view).obj).write(core::ptr::null_mut()) };
  let backing = backing()?;
  let len = ffi::Py_ssize_t::try_from(backing.as_slice().len())
    .map_err(|_| PyBufferError::new_err("buffer length exceeds Py_ssize_t::MAX"))?;
  let owner = Py::new(py, BufferOwner(backing))?;
  let slice_ptr = owner.get().0.as_slice().as_ptr();
  // SAFETY:
  // - `py` proves the current thread is attached to the Python interpreter.
  // - `view` was checked non-null above and satisfies the caller's `Py_buffer` contract.
  // - `owner` is a `#[pyclass(frozen)]` object allocated on the Python heap, so `owner.get().0`
  //   is never moved or mutably aliased while `owner`'s Python reference count remains positive;
  //   external and inline `Bytes` payloads both keep a stable, aligned `slice_ptr` for `len` bytes
  //   across the entire lifetime of `owner`.
  // - `readonly` is `1`: on success (`rc == 0`), `PyBuffer_FillInfo` increments `owner`'s
  //   reference count and stores it in `(*view).obj` until `PyBuffer_Release`; on failure
  //   (`rc < 0`, e.g. `PyBUF_WRITABLE`), `PyBuffer_FillInfo` sets `BufferError` without retaining
  //   `owner`, which then drops cleanly at scope exit, and without writing the view, so
  //   `(*view).obj` stays the null written above.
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

/// Allocates a Python `bytes` object fallibly, propagating `MemoryError` on refusal.
pub(crate) fn py_new_bytes<'py>(py: Python<'py>, value: &[u8]) -> PyResult<Bound<'py, RawPyBytes>> {
  RawPyBytes::new_with(py, value.len(), |buf| {
    buf.copy_from_slice(value);
    Ok(())
  })
}

/// Allocates a Python `str` object fallibly from valid UTF-8, propagating `MemoryError` on refusal.
pub(crate) fn py_new_str<'py>(py: Python<'py>, value: &str) -> PyResult<Bound<'py, PyString>> {
  PyString::from_bytes(py, value.as_bytes())
}

/// The object a consuming method returns, allocated before `take` changes the receiver: when
/// Python refuses the allocation with `MemoryError`, the receiver is as it was.
pub(crate) fn py_result<T>(py: Python<'_>, take: impl FnOnce() -> PyResult<T>) -> PyResult<Py<T>>
where
  T: pyo3::PyClass<Frozen = pyo3::pyclass::boolean_struct::False>
    + Default
    + Into<PyClassInitializer<T>>,
{
  let result = Py::new(py, T::default())?;
  let value = take()?;
  *result.borrow_mut(py) = value;
  Ok(result)
}

/// Mirrors `str(bytes(value))` for raw byte wrappers without copying CPython's formatted `str`
/// back through a Rust `String`.
pub(crate) fn py_raw_str<'py>(value: &[u8], py: Python<'py>) -> PyResult<Bound<'py, PyString>> {
  py_new_bytes(py, value)?.str()
}

/// The `repr` of a byte class: its Python name around its bytes in smol-bytes' `b"..."` form, the
/// `Debug` form of `bytes::Bytes`, as in `Bytes(b"hi\n")`.
pub(crate) fn py_bytes_repr<'py>(
  py: Python<'py>,
  name: &str,
  value: &[u8],
) -> PyResult<Bound<'py, PyString>> {
  use core::fmt::Write;

  let mut out_len = name
    .len()
    .checked_add(5)
    .ok_or_else(|| PyMemoryError::new_err("allocation failed"))?;
  for &byte in value {
    let piece = match byte {
      b'\n' | b'\r' | b'\t' | b'\\' | b'"' | b'\0' => 2,
      0x20..0x7f => 1,
      _ => 4,
    };
    out_len = out_len
      .checked_add(piece)
      .ok_or_else(|| PyMemoryError::new_err("allocation failed"))?;
  }
  let mut repr = String::new();
  repr
    .try_reserve_exact(out_len)
    .map_err(|_| PyMemoryError::new_err("allocation failed"))?;
  repr.push_str(name);
  repr.push_str("(b\"");
  for &byte in value {
    match byte {
      b'\n' => repr.push_str("\\n"),
      b'\r' => repr.push_str("\\r"),
      b'\t' => repr.push_str("\\t"),
      b'\\' | b'"' => {
        repr.push('\\');
        repr.push(char::from(byte));
      }
      b'\0' => repr.push_str("\\0"),
      0x20..0x7f => repr.push(char::from(byte)),
      _ => {
        let _ = write!(repr, "\\x{byte:02x}");
      }
    }
  }
  repr.push_str("\")");
  debug_assert_eq!(repr.len(), out_len);
  py_new_str(py, &repr)
}

/// The `repr` of a UTF-8 class: its Python name around the `Debug` form of its string, as in
/// `Utf8Bytes("hi")`.
pub(crate) fn py_str_repr<'py>(
  py: Python<'py>,
  name: &str,
  value: &str,
) -> PyResult<Bound<'py, PyString>> {
  use core::fmt::Write;

  struct FmtLen(Option<usize>);

  impl Write for FmtLen {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
      self.0 = self.0.and_then(|len| len.checked_add(s.len()));
      if self.0.is_some() {
        Ok(())
      } else {
        Err(core::fmt::Error)
      }
    }
  }

  let mut counter = FmtLen(Some(0));
  if write!(counter, "{name}({value:?})").is_err() {
    return Err(PyMemoryError::new_err("allocation failed"));
  }
  let out_len = counter
    .0
    .ok_or_else(|| PyMemoryError::new_err("allocation failed"))?;
  let mut repr = String::new();
  repr
    .try_reserve_exact(out_len)
    .map_err(|_| PyMemoryError::new_err("allocation failed"))?;
  write!(repr, "{name}({value:?})").expect("formatting into exact pre-sized String succeeds");
  debug_assert_eq!(repr.len(), out_len);
  py_new_str(py, &repr)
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
        return Ok(py_new_bytes(py, &[])?.into());
      }
      if indices.step == 1 {
        let start = normalized_slice_position(indices.start)?;
        let stop = normalized_slice_position(indices.stop)?;
        return Ok(py_new_bytes(py, &data[start..stop])?.into());
      }
      let len = indices.slicelength;
      let mut position = indices.start;
      let mut remaining = len;
      let out = RawPyBytes::new_with(py, len, |buf| {
        for slot in buf.iter_mut() {
          let idx = normalized_slice_position(position)?;
          *slot = *data
            .get(idx)
            .ok_or_else(|| PyIndexError::new_err("buffer index out of range"))?;
          remaining -= 1;
          if remaining != 0 {
            position = position
              .checked_add(indices.step)
              .ok_or_else(|| PyIndexError::new_err("slice index out of range"))?;
          }
        }
        Ok(())
      })?;
      Ok(out.into())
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
      Ok(py_new_str(py, ch.encode_utf8(&mut buf))?.into())
    }
    NormalizedSubscript::Slice(indices) => {
      if indices.slicelength == 0 {
        return Ok(py_new_str(py, "")?.into());
      }
      if indices.step == 1 {
        let start = char_offset_to_byte(value, normalized_slice_position(indices.start)?)
          .ok_or_else(|| PyIndexError::new_err("string index out of range"))?;
        let stop = char_offset_to_byte(value, normalized_slice_position(indices.stop)?)
          .ok_or_else(|| PyIndexError::new_err("string index out of range"))?;
        return Ok(py_new_str(py, &value[start..stop])?.into());
      }
      let start = normalized_slice_position(indices.start)?;
      if start >= char_len {
        return Err(PyIndexError::new_err("string index out of range"));
      }
      let count = indices.slicelength;
      let mut out_bytes = 0_usize;
      if indices.step > 0 {
        let step = usize::try_from(indices.step)
          .map_err(|_| PyIndexError::new_err("slice step out of range"))?;
        let mut seen = 0_usize;
        for ch in value.chars().skip(start).step_by(step).take(count) {
          seen += 1;
          out_bytes = out_bytes
            .checked_add(ch.len_utf8())
            .ok_or_else(|| PyMemoryError::new_err("allocation failed"))?;
        }
        if seen != count {
          return Err(PyIndexError::new_err("string index out of range"));
        }
        let mut result = String::new();
        result
          .try_reserve_exact(out_bytes)
          .map_err(|_| PyMemoryError::new_err("allocation failed"))?;
        for ch in value.chars().skip(start).step_by(step).take(count) {
          result.push(ch);
        }
        debug_assert_eq!(result.len(), out_bytes);
        Ok(py_new_str(py, &result)?.into())
      } else {
        let step = indices.step.unsigned_abs();
        if step == 0 {
          return Err(PyValueError::new_err("slice step cannot be zero"));
        }
        let rev_skip = (char_len - 1) - start;
        let mut seen = 0_usize;
        for ch in value.chars().rev().skip(rev_skip).step_by(step).take(count) {
          seen += 1;
          out_bytes = out_bytes
            .checked_add(ch.len_utf8())
            .ok_or_else(|| PyMemoryError::new_err("allocation failed"))?;
        }
        if seen != count {
          return Err(PyIndexError::new_err("string index out of range"));
        }
        let mut result = String::new();
        result
          .try_reserve_exact(out_bytes)
          .map_err(|_| PyMemoryError::new_err("allocation failed"))?;
        for ch in value.chars().rev().skip(rev_skip).step_by(step).take(count) {
          result.push(ch);
        }
        debug_assert_eq!(result.len(), out_bytes);
        Ok(py_new_str(py, &result)?.into())
      }
    }
  }
}

pub(crate) fn py_bytes_richcmp(
  value: &[u8],
  other: &Bound<'_, PyAny>,
  op: CompareOp,
) -> PyResult<Py<PyAny>> {
  if let Ok(other_ref) = other.extract::<PyRef<'_, PySharedBytes>>() {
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

  let surrogate = py_new_bytes(other.py(), value)?;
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
  if let Ok(other_ref) = other.extract::<PyRef<'_, PySharedUtf8Bytes>>() {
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
    py_new_str(other.py(), value)?
      .call_method1(method, (other,))?
      .unbind(),
  )
}

pub(crate) fn py_bytes_contains(value: &[u8], item: &Bound<'_, PyAny>) -> PyResult<bool> {
  py_new_bytes(item.py(), value)?.contains(item)
}

pub(crate) fn py_str_contains(value: &str, item: &Bound<'_, PyAny>) -> PyResult<bool> {
  py_new_str(item.py(), value)?.contains(item)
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

fn py_slice_assignment_bytes(
  value: &Bound<'_, PyAny>,
  expected_len: usize,
) -> PyResult<StdVec<u8>> {
  fn copy_exact_slice(slice: &[u8], expected_len: usize) -> PyResult<StdVec<u8>> {
    if slice.len() != expected_len {
      return Err(PyValueError::new_err(format!(
        "attempt to assign bytes of size {} to slice of size {}",
        slice.len(),
        expected_len
      )));
    }
    if expected_len == 0 {
      return Ok(StdVec::new());
    }
    let mut out = StdVec::new();
    out
      .try_reserve_exact(expected_len)
      .map_err(|_| PyMemoryError::new_err("allocation failed"))?;
    out.extend_from_slice(slice);
    Ok(out)
  }

  let py = value.py();
  if value.is_instance_of::<PyString>() {
    return Err(PyTypeError::new_err(
      "can assign only bytes, buffers, or iterables of ints in range(0, 256)",
    ));
  }
  if let Ok(bytes) = value.cast::<RawPyBytes>() {
    return copy_exact_slice(bytes.as_bytes(), expected_len);
  }
  if let Ok(wrapper) = value.cast::<PySharedBytes>() {
    return copy_exact_slice(wrapper.try_borrow()?.as_slice(), expected_len);
  }
  if let Ok(wrapper) = value.cast::<PyBytesMut>() {
    return copy_exact_slice(wrapper.try_borrow()?.as_slice(), expected_len);
  }
  if let Ok(wrapper) = value.cast::<PySharedUtf8Bytes>() {
    return copy_exact_slice(wrapper.try_borrow()?.as_str().as_bytes(), expected_len);
  }
  if let Ok(wrapper) = value.cast::<PyUtf8BytesMut>() {
    return copy_exact_slice(wrapper.try_borrow()?.as_str().as_bytes(), expected_len);
  }

  match PyMemoryView::from(value) {
    Ok(view) => {
      let result = (|| -> PyResult<StdVec<u8>> {
        let untyped = PyUntypedBuffer::get(view.as_any())?;
        let byte_len = untyped.len_bytes();
        if byte_len != expected_len {
          return Err(PyValueError::new_err(format!(
            "attempt to assign bytes of size {byte_len} to slice of size {expected_len}"
          )));
        }
        if expected_len == 0 {
          return Ok(StdVec::new());
        }
        if untyped.dimensions() == 1 && untyped.is_c_contiguous() {
          if let Ok(typed_u8) = untyped.as_typed::<u8>() {
            let mut out = StdVec::new();
            out
              .try_reserve_exact(expected_len)
              .map_err(|_| PyMemoryError::new_err("allocation failed"))?;
            out.resize(expected_len, 0);
            typed_u8.copy_to_slice(py, &mut out)?;
            return Ok(out);
          }
          if let Ok(typed_i8) = untyped.as_typed::<i8>() {
            let mut signed = StdVec::new();
            signed
              .try_reserve_exact(expected_len)
              .map_err(|_| PyMemoryError::new_err("allocation failed"))?;
            signed.resize(expected_len, 0);
            typed_i8.copy_to_slice(py, &mut signed)?;
            return Ok(signed.into_iter().map(|b| b as u8).collect());
          }
        }
        drop(untyped);
        let raw = view.call_method0("tobytes")?;
        let py_bytes = raw.cast::<RawPyBytes>()?;
        copy_exact_slice(py_bytes.as_bytes(), expected_len)
      })();
      let _ = view.call_method0("release");
      result
    }
    Err(err) if !err.is_instance_of::<PyTypeError>(py) => Err(err),
    Err(_) => {
      let mut iter = value.try_iter()?;
      let mut out = StdVec::new();
      for _ in 0..expected_len {
        let Some(item) = iter.next() else {
          return Err(PyValueError::new_err(format!(
            "attempt to assign sequence of size {} to slice of size {}",
            out.len(),
            expected_len
          )));
        };
        let byte = py_assignment_byte(&item?)?;
        if out.len() == out.capacity() {
          let next_cap = out.capacity().saturating_mul(2).max(16).min(expected_len);
          out
            .try_reserve_exact(next_cap - out.len())
            .map_err(|_| PyMemoryError::new_err("allocation failed"))?;
        }
        out.push(byte);
      }
      if let Some(extra) = iter.next() {
        let _ = py_assignment_byte(&extra?)?;
        return Err(PyValueError::new_err(format!(
          "attempt to assign sequence of size > {expected_len} to slice of size {expected_len}"
        )));
      }
      Ok(out)
    }
  }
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
    Self::try_copy_from_slice(sub).map_err(Into::into)
  }

  #[inline]
  fn py_try_advance(&mut self, cnt: usize) -> Result<(), OutOfBounds> {
    self.try_advance(cnt)
  }
}

pub(crate) trait PyBufExt: Buf + AsRef<[u8]> + PyBufCommon + Sized {
  fn py_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, RawPyBytes>> {
    py_new_bytes(py, self.as_ref())
  }

  fn py_to_string<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyString>> {
    match crate::utf8::validate_utf8(self.as_ref()) {
      Ok(s) => py_new_str(py, s),
      Err(err) => Err(PyUnicodeDecodeError::new_err_from_utf8(
        py,
        self.as_ref(),
        err,
      )),
    }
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
    is_self: bool,
  ) -> PyResult<()> {
    let normalized = normalize_subscript(index, self.as_ref().len(), "buffer index out of range")?;

    match normalized {
      NormalizedSubscript::Index(idx) => {
        let byte = py_assignment_byte(value)?;
        self.as_mut()[idx] = byte;
        Ok(())
      }
      NormalizedSubscript::Slice(indices) => {
        if is_self {
          let current_len = self.as_ref().len();
          if current_len != indices.slicelength {
            return Err(PyValueError::new_err(format!(
              "attempt to assign bytes of size {current_len} to slice of size {}",
              indices.slicelength
            )));
          }
          if indices.slicelength == 0 {
            return Ok(());
          }
          if indices.step == 1 {
            let start = normalized_slice_position(indices.start)?;
            if start == 0 && indices.slicelength == current_len {
              return Ok(());
            }
          }
        }

        let bytes = if is_self {
          let slice = self.as_ref();
          let mut copy = StdVec::new();
          copy
            .try_reserve_exact(slice.len())
            .map_err(|_| PyMemoryError::new_err("allocation failed"))?;
          copy.extend_from_slice(slice);
          copy
        } else {
          py_slice_assignment_bytes(value, indices.slicelength)?
        };

        if bytes.len() != indices.slicelength {
          return Err(PyValueError::new_err(format!(
            "attempt to assign bytes of size {} to slice of size {}",
            bytes.len(),
            indices.slicelength
          )));
        }
        if indices.slicelength == 0 {
          return Ok(());
        }
        if indices.step == 1 {
          let start = normalized_slice_position(indices.start)?;
          let len = indices.slicelength;
          self.as_mut()[start..start + len].copy_from_slice(&bytes);
          return Ok(());
        }

        let data = self.as_mut();
        let data_len = data.len();
        let mut check_pos = indices.start;
        let mut remaining = indices.slicelength;
        while remaining != 0 {
          let idx = normalized_slice_position(check_pos)?;
          if idx >= data_len {
            return Err(PyIndexError::new_err("buffer index out of range"));
          }
          remaining -= 1;
          if remaining != 0 {
            check_pos = check_pos
              .checked_add(indices.step)
              .ok_or_else(|| PyIndexError::new_err("slice index out of range"))?;
          }
        }

        let mut position = indices.start;
        let mut remaining = indices.slicelength;
        for byte in bytes {
          data[position as usize] = byte;
          remaining -= 1;
          if remaining != 0 {
            position += indices.step;
          }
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
impl From<IntegerOutOfRange> for PyErr {
  fn from(err: IntegerOutOfRange) -> PyErr {
    PyOverflowError::new_err(err.to_string())
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl From<TryPutIntegerCheckedError> for PyErr {
  fn from(err: TryPutIntegerCheckedError) -> PyErr {
    match err {
      TryPutIntegerCheckedError::InvalidLength(invalid) => invalid.into(),
      TryPutIntegerCheckedError::OutOfRange(out_of_range) => out_of_range.into(),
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

/// Builds a `UnicodeDecodeError` lazily, as the other conversions build theirs: the error touches
/// no interpreter state until it is raised, so it can be made on a thread that is not attached.
/// Its arguments are those of `PyUnicodeDecodeError::new_utf8`.
#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl<B: AsRef<[u8]>> From<FromUtf8Error<B>> for PyErr {
  fn from(err: FromUtf8Error<B>) -> PyErr {
    let utf8_err = err.utf8_error();
    let bytes = err.as_bytes();
    let start = utf8_err.valid_up_to();
    let end = utf8_err.error_len().map_or(bytes.len(), |len| start + len);
    let mut owned = StdVec::new();
    if owned.try_reserve_exact(bytes.len()).is_err() {
      return PyMemoryError::new_err("allocation failed");
    }
    owned.extend_from_slice(bytes);
    PyUnicodeDecodeError::new_err(("utf-8", owned, start, end, "invalid utf-8"))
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
