use core::convert::Infallible;

use pyo3::{
  Borrowed, Bound, FromPyObject, IntoPyObject, PyAny, PyErr, PyResult, Python,
  exceptions::{PyTypeError, PyUnicodeDecodeError},
  types::{PyByteArray, PyBytes as RawPyBytes, PyBytesMethods, PyString, PyStringMethods},
};
#[cfg(packvec_atomic)]
use pyo3::{
  pybacked::{PyBackedBytes, PyBackedStr},
  types::PyAnyMethods,
};

use super::{
  PySharedBytes, PySharedUtf8Bytes, PyUtf8BytesMut, py_readable_buffer_snapshot_bounded,
};
#[cfg(packvec_atomic)]
use crate::{Bytes, FromUtf8Error, Utf8Bytes};
use crate::{
  InlineSize, TryPutError, TryReserveError, Utf8Vec, Utf8VecMut, Vec, VecMut, WritableSize,
};

/// Extracts a [`Vec<u8, S>`] from any Python `bytes`, `bytearray`, [`PySharedBytes`], or 1D
/// C-contiguous byte buffer. A value that fits inline is copied inline. A longer exact built-in
/// Python `bytes` is adopted without copying via `from_owner` on three-or-more-word handles when
/// shared ownership is enabled, while a `bytes` subclass is copied so it cannot form an
/// untraversed reference cycle. A longer [`PySharedBytes`] gives its own handle at the default
/// budget, sharing its storage, and a copy at any other.
pub(crate) fn extract_vec_u8<S: InlineSize>(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u8, S>> {
  if let Ok(py_bytes) = obj.cast::<RawPyBytes>() {
    let slice = py_bytes.as_bytes();
    // A short value is copied inline, as the crate copies a short frame: it allocates no owner and
    // keeps no Python object alive.
    if let Some(inline) = Vec::<u8, S>::try_from_slice(slice) {
      return Ok(inline);
    }
    #[cfg(packvec_atomic)]
    {
      // Only an exact built-in `bytes` is adopted: a subclass can store its wrapper in an
      // attribute across an untraversed Rust owner and create an uncollectable cycle.
      if py_bytes.is_exact_instance_of::<RawPyBytes>() {
        let backed = PyBackedBytes::from(py_bytes.clone());
        if let Ok(vec) = Vec::<u8, S>::try_from_owner(backed) {
          return Ok(vec);
        }
      }
      let limit = Vec::<u8, S>::copy_limit();
      let copy = super::bounded_copy(slice, limit)?;
      return Vec::<u8, S>::try_from_vec(copy).map_err(|error| {
        TryPutError {
          requested: error.unfit().len(),
          available: limit,
        }
        .into()
      });
    }
    #[cfg(not(packvec_atomic))]
    {
      return Vec::<u8, S>::try_copy_from_slice(slice).map_err(Into::into);
    }
  }

  if let Ok(wrapper) = obj.cast::<PySharedBytes>() {
    let guard = wrapper.try_borrow()?;
    let inner = guard.as_inner();
    if inner.is_empty() {
      return Ok(Vec::new());
    }
    if inner.len() <= Vec::<u8, S>::INLINE_CAPACITY {
      return Vec::<u8, S>::try_copy_from_slice(inner.as_slice()).map_err(Into::into);
    }
    // The default budget takes the wrapper's own handle, which shares its storage and adds no
    // owner, so a handle that crosses into Python and back any number of times nests nothing.
    let mut shared = Vec::<u8, S>::new();
    if let Some(slot) = S::as_default_vec(&mut shared) {
      *slot = inner.clone();
      return Ok(shared);
    }
    // Any other budget copies: wrapping the handle as an owner would nest one per crossing.
    let limit = Vec::<u8, S>::copy_limit();
    #[cfg(packvec_atomic)]
    {
      let copy = super::bounded_copy(inner.as_slice(), limit)?;
      return Vec::<u8, S>::try_from_vec(copy).map_err(|error| {
        TryPutError {
          requested: error.unfit().len(),
          available: limit,
        }
        .into()
      });
    }
    #[cfg(not(packvec_atomic))]
    {
      return Err(
        TryPutError {
          requested: inner.len(),
          available: limit,
        }
        .into(),
      );
    }
  }

  let limit = Vec::<u8, S>::copy_limit();
  let snapshot = py_readable_buffer_snapshot_bounded(obj, limit)?;
  if snapshot.is_empty() {
    return Ok(Vec::new());
  }
  if snapshot.len() <= Vec::<u8, S>::INLINE_CAPACITY {
    return Vec::<u8, S>::try_copy_from_slice(&snapshot).map_err(Into::into);
  }
  #[cfg(packvec_atomic)]
  {
    Vec::<u8, S>::try_from_vec(snapshot).map_err(|error| {
      TryPutError {
        requested: error.unfit().len(),
        available: limit,
      }
      .into()
    })
  }
  #[cfg(not(packvec_atomic))]
  {
    Vec::<u8, S>::try_copy_from_slice(&snapshot).map_err(Into::into)
  }
}

/// Extracts a [`VecMut<u8, S>`] by copying from any Python `bytes`, `bytearray`, or 1D
/// C-contiguous byte buffer with `MemoryError` preflight and bounded-budget checks.
pub(crate) fn extract_vec_mut_u8<S: WritableSize<u8>>(
  obj: &Bound<'_, PyAny>,
) -> PyResult<VecMut<u8, S>> {
  let max_len = if VecMut::<u8, S>::GROWS {
    isize::MAX as usize
  } else {
    VecMut::<u8, S>::INLINE_CAPACITY
  };

  if let Ok(py_bytes) = obj.cast::<RawPyBytes>() {
    let slice = py_bytes.as_bytes();
    if slice.len() > max_len {
      return Err(
        TryReserveError::Bounded(TryPutError {
          requested: slice.len(),
          available: max_len,
        })
        .into(),
      );
    }
    return VecMut::<u8, S>::try_copy_from_slice(slice).map_err(Into::into);
  }

  let snapshot = py_readable_buffer_snapshot_bounded(obj, max_len)?;
  if snapshot.is_empty() {
    return Ok(VecMut::new());
  }
  #[cfg(any(feature = "std", feature = "alloc"))]
  if VecMut::<u8, S>::GROWS && snapshot.len() > VecMut::<u8, S>::INLINE_CAPACITY {
    return VecMut::<u8, S>::try_from_vec(snapshot).map_err(|error| {
      TryReserveError::Bounded(TryPutError {
        requested: error.unfit().len(),
        available: max_len,
      })
      .into()
    });
  }
  VecMut::<u8, S>::try_copy_from_slice(&snapshot).map_err(Into::into)
}

/// Extracts a [`Utf8Vec<S>`] from a Python `str`, [`PySharedUtf8Bytes`], or [`PyUtf8BytesMut`]. A
/// string that fits inline is copied inline. A longer exact built-in Python `str` is adopted
/// without copying via `from_owner(PyBackedStr)` on three-or-more-word handles when shared
/// ownership is enabled, while a `str` subclass is copied. A longer [`PySharedUtf8Bytes`] gives
/// its own handle at the default budget, sharing its storage, and a copy at any other.
pub(crate) fn extract_utf8_vec<S: InlineSize>(obj: &Bound<'_, PyAny>) -> PyResult<Utf8Vec<S>> {
  if let Ok(py_str) = obj.cast::<PyString>() {
    let s = py_str.to_str()?;
    // A short string is copied inline, as for `bytes`.
    if let Some(inline) = Utf8Vec::<S>::try_from_str(s) {
      return Ok(inline);
    }
    #[cfg(packvec_atomic)]
    {
      if py_str.is_exact_instance_of::<PyString>() {
        let backed = PyBackedStr::try_from(py_str.clone())?;
        if let Ok(utf8) = Utf8Vec::<S>::try_from_owner(backed) {
          return Ok(utf8);
        }
      }
      let limit = Utf8Vec::<S>::copy_limit();
      let copy = super::bounded_copy_str(s, limit)?;
      return Utf8Vec::<S>::try_from_string(copy).map_err(|left| {
        TryPutError {
          requested: left.len(),
          available: limit,
        }
        .into()
      });
    }
    #[cfg(not(packvec_atomic))]
    {
      return Utf8Vec::<S>::try_copy_from_str(s).map_err(Into::into);
    }
  }

  if let Ok(wrapper) = obj.cast::<PySharedUtf8Bytes>() {
    let guard = wrapper.try_borrow()?;
    let inner = guard.as_inner();
    if inner.is_empty() {
      return Ok(Utf8Vec::new());
    }
    if inner.len() <= Utf8Vec::<S>::INLINE_CAPACITY {
      return Utf8Vec::<S>::try_copy_from_str(inner.as_str()).map_err(Into::into);
    }
    // As for `Bytes`: the default budget shares the wrapper's own handle, and any other copies.
    if let Some(shared) = Utf8Vec::<S>::share_default(inner) {
      return Ok(shared);
    }
    let limit = Utf8Vec::<S>::copy_limit();
    #[cfg(packvec_atomic)]
    {
      let copy = super::bounded_copy_str(inner.as_str(), limit)?;
      return Utf8Vec::<S>::try_from_string(copy).map_err(|left| {
        TryPutError {
          requested: left.len(),
          available: limit,
        }
        .into()
      });
    }
    #[cfg(not(packvec_atomic))]
    {
      return Err(
        TryPutError {
          requested: inner.len(),
          available: limit,
        }
        .into(),
      );
    }
  }

  if let Ok(wrapper) = obj.cast::<PyUtf8BytesMut>() {
    let guard = wrapper.try_borrow()?;
    let s = guard.as_str();
    if let Some(inline) = Utf8Vec::<S>::try_from_str(s) {
      return Ok(inline);
    }
    let limit = Utf8Vec::<S>::copy_limit();
    #[cfg(packvec_atomic)]
    {
      let copy = super::bounded_copy_str(s, limit)?;
      return Utf8Vec::<S>::try_from_string(copy).map_err(|left| {
        TryPutError {
          requested: left.len(),
          available: limit,
        }
        .into()
      });
    }
    #[cfg(not(packvec_atomic))]
    {
      return Err(
        TryPutError {
          requested: s.len(),
          available: limit,
        }
        .into(),
      );
    }
  }

  Err(PyTypeError::new_err("expected str"))
}

/// Extracts a [`Utf8VecMut<S>`] by copying from a Python `str`, [`PySharedUtf8Bytes`], or
/// [`PyUtf8BytesMut`].
pub(crate) fn extract_utf8_vec_mut<S: WritableSize<u8>>(
  obj: &Bound<'_, PyAny>,
) -> PyResult<Utf8VecMut<S>> {
  let max_len = if VecMut::<u8, S>::GROWS {
    isize::MAX as usize
  } else {
    Utf8VecMut::<S>::INLINE_CAPACITY
  };

  let copy_checked = |s: &str| -> PyResult<Utf8VecMut<S>> {
    if s.len() > max_len {
      return Err(
        TryReserveError::Bounded(TryPutError {
          requested: s.len(),
          available: max_len,
        })
        .into(),
      );
    }
    Utf8VecMut::<S>::try_copy_from_str(s).map_err(Into::into)
  };

  if let Ok(py_str) = obj.cast::<PyString>() {
    return copy_checked(py_str.to_str()?);
  }
  if let Ok(wrapper) = obj.cast::<PySharedUtf8Bytes>() {
    let guard = wrapper.try_borrow()?;
    return copy_checked(guard.as_str());
  }
  if let Ok(wrapper) = obj.cast::<PyUtf8BytesMut>() {
    let guard = wrapper.try_borrow()?;
    return copy_checked(guard.as_str());
  }

  Err(PyTypeError::new_err("expected str"))
}

// ── PyO3 FromPyObject & IntoPyObject ─────────────────────────────────────────

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl<S: InlineSize> FromPyObject<'_, '_> for Vec<u8, S> {
  type Error = PyErr;

  fn extract(obj: Borrowed<'_, '_, PyAny>) -> Result<Self, Self::Error> {
    extract_vec_u8(&obj)
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl<'py, S: InlineSize> IntoPyObject<'py> for Vec<u8, S> {
  type Target = RawPyBytes;
  type Output = Bound<'py, Self::Target>;
  type Error = Infallible;

  #[inline]
  fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
    Ok(RawPyBytes::new(py, self.as_slice()))
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl<'py, S: InlineSize> IntoPyObject<'py> for &Vec<u8, S> {
  type Target = RawPyBytes;
  type Output = Bound<'py, Self::Target>;
  type Error = Infallible;

  #[inline]
  fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
    Ok(RawPyBytes::new(py, self.as_slice()))
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl<S: WritableSize<u8>> FromPyObject<'_, '_> for VecMut<u8, S> {
  type Error = PyErr;

  fn extract(obj: Borrowed<'_, '_, PyAny>) -> Result<Self, Self::Error> {
    extract_vec_mut_u8(&obj)
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl<'py, S: InlineSize> IntoPyObject<'py> for VecMut<u8, S> {
  type Target = PyByteArray;
  type Output = Bound<'py, Self::Target>;
  type Error = Infallible;

  #[inline]
  fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
    Ok(PyByteArray::new(py, self.as_slice()))
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl<'py, S: InlineSize> IntoPyObject<'py> for &VecMut<u8, S> {
  type Target = PyByteArray;
  type Output = Bound<'py, Self::Target>;
  type Error = Infallible;

  #[inline]
  fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
    Ok(PyByteArray::new(py, self.as_slice()))
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl<S: InlineSize> FromPyObject<'_, '_> for Utf8Vec<S> {
  type Error = PyErr;

  fn extract(obj: Borrowed<'_, '_, PyAny>) -> Result<Self, Self::Error> {
    extract_utf8_vec(&obj)
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl<'py, S: InlineSize> IntoPyObject<'py> for Utf8Vec<S> {
  type Target = PyString;
  type Output = Bound<'py, Self::Target>;
  type Error = Infallible;

  #[inline]
  fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
    Ok(PyString::new(py, self.as_str()))
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl<'py, S: InlineSize> IntoPyObject<'py> for &Utf8Vec<S> {
  type Target = PyString;
  type Output = Bound<'py, Self::Target>;
  type Error = Infallible;

  #[inline]
  fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
    Ok(PyString::new(py, self.as_str()))
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl<S: WritableSize<u8>> FromPyObject<'_, '_> for Utf8VecMut<S> {
  type Error = PyErr;

  fn extract(obj: Borrowed<'_, '_, PyAny>) -> Result<Self, Self::Error> {
    extract_utf8_vec_mut(&obj)
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl<'py, S: InlineSize> IntoPyObject<'py> for Utf8VecMut<S> {
  type Target = PyString;
  type Output = Bound<'py, Self::Target>;
  type Error = Infallible;

  #[inline]
  fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
    Ok(PyString::new(py, self.as_str()))
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl<'py, S: InlineSize> IntoPyObject<'py> for &Utf8VecMut<S> {
  type Target = PyString;
  type Output = Bound<'py, Self::Target>;
  type Error = Infallible;

  #[inline]
  fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
    Ok(PyString::new(py, self.as_str()))
  }
}

// ── Explicit Rust From / TryFrom with PyO3 Bound types ───────────────────────

/// Converts a Python `bytes` object into [`Bytes`].
///
/// A value that fits inline is copied inline, as the crate copies a short frame, and keeps no
/// Python object alive. A longer exact built-in `bytes` is adopted without copying through
/// [`Bytes::from_owner`](crate::Vec::from_owner): the handle holds a reference to the object until
/// its last clone or subrange is dropped. A `bytes` subclass is copied so it cannot form an
/// untraversed reference cycle. Without shared ownership there is no such conversion:
/// `obj.extract::<Bytes>()` copies a value that fits inline and refuses a longer one.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "pyo3", packvec_atomic))))]
impl From<Bound<'_, RawPyBytes>> for Bytes {
  #[inline]
  fn from(py_bytes: Bound<'_, RawPyBytes>) -> Self {
    let slice = py_bytes.as_bytes();
    if let Some(inline) = Self::try_from_slice(slice) {
      return inline;
    }
    if py_bytes.is_exact_instance_of::<RawPyBytes>() {
      Self::from_owner(PyBackedBytes::from(py_bytes))
    } else {
      Self::copy_from_slice(slice)
    }
  }
}

/// Converts a Python `bytes` object into [`Bytes`], as `From<Bound<'_, PyBytes>>` does.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "pyo3", packvec_atomic))))]
impl From<&Bound<'_, RawPyBytes>> for Bytes {
  #[inline]
  fn from(py_bytes: &Bound<'_, RawPyBytes>) -> Self {
    let slice = py_bytes.as_bytes();
    if let Some(inline) = Self::try_from_slice(slice) {
      return inline;
    }
    if py_bytes.is_exact_instance_of::<RawPyBytes>() {
      Self::from_owner(PyBackedBytes::from(py_bytes.clone()))
    } else {
      Self::copy_from_slice(slice)
    }
  }
}

/// Validates a Python `bytes` object as UTF-8 and converts it as `From<Bound<'_, PyBytes>>` for
/// [`Bytes`] does: copied inline where it fits, adopted for a longer exact `bytes`, and copied for
/// a `bytes` subclass.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "pyo3", packvec_atomic))))]
impl TryFrom<Bound<'_, RawPyBytes>> for Utf8Bytes {
  type Error = FromUtf8Error<Bytes>;

  #[inline]
  fn try_from(py_bytes: Bound<'_, RawPyBytes>) -> Result<Self, Self::Error> {
    Self::from_utf8(Bytes::from(py_bytes))
  }
}

/// Validates a Python `bytes` object as UTF-8 and converts it as `TryFrom<Bound<'_, PyBytes>>`
/// does.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "pyo3", packvec_atomic))))]
impl TryFrom<&Bound<'_, RawPyBytes>> for Utf8Bytes {
  type Error = FromUtf8Error<Bytes>;

  #[inline]
  fn try_from(py_bytes: &Bound<'_, RawPyBytes>) -> Result<Self, Self::Error> {
    Self::from_utf8(Bytes::from(py_bytes))
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl<S: InlineSize> TryFrom<&Bound<'_, PyByteArray>> for Vec<u8, S> {
  type Error = PyErr;

  #[inline]
  fn try_from(py_bytearray: &Bound<'_, PyByteArray>) -> Result<Self, Self::Error> {
    extract_vec_u8(py_bytearray.as_any())
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl<S: WritableSize<u8>> TryFrom<&Bound<'_, PyByteArray>> for VecMut<u8, S> {
  type Error = PyErr;

  #[inline]
  fn try_from(py_bytearray: &Bound<'_, PyByteArray>) -> Result<Self, Self::Error> {
    extract_vec_mut_u8(py_bytearray.as_any())
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl<S: WritableSize<u8>> TryFrom<&Bound<'_, RawPyBytes>> for VecMut<u8, S> {
  type Error = PyErr;

  #[inline]
  fn try_from(py_bytes: &Bound<'_, RawPyBytes>) -> Result<Self, Self::Error> {
    extract_vec_mut_u8(py_bytes.as_any())
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl<S: InlineSize> TryFrom<&Bound<'_, PyByteArray>> for Utf8Vec<S> {
  type Error = PyErr;

  fn try_from(py_bytearray: &Bound<'_, PyByteArray>) -> Result<Self, Self::Error> {
    let py = py_bytearray.py();
    let raw = extract_vec_u8::<S>(py_bytearray.as_any())?;
    Utf8Vec::from_utf8(raw)
      .map_err(|err| PyUnicodeDecodeError::new_err_from_utf8(py, err.as_bytes(), err.utf8_error()))
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl<S: WritableSize<u8>> TryFrom<&Bound<'_, PyByteArray>> for Utf8VecMut<S> {
  type Error = PyErr;

  fn try_from(py_bytearray: &Bound<'_, PyByteArray>) -> Result<Self, Self::Error> {
    let py = py_bytearray.py();
    let raw = extract_vec_mut_u8::<S>(py_bytearray.as_any())?;
    Utf8VecMut::from_utf8(raw)
      .map_err(|err| PyUnicodeDecodeError::new_err_from_utf8(py, err.as_bytes(), err.utf8_error()))
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl<S: WritableSize<u8>> TryFrom<&Bound<'_, RawPyBytes>> for Utf8VecMut<S> {
  type Error = PyErr;

  fn try_from(py_bytes: &Bound<'_, RawPyBytes>) -> Result<Self, Self::Error> {
    let py = py_bytes.py();
    let slice = py_bytes.as_bytes();
    let max_len = if VecMut::<u8, S>::GROWS {
      isize::MAX as usize
    } else {
      Utf8VecMut::<S>::INLINE_CAPACITY
    };
    if slice.len() > max_len {
      return Err(
        TryReserveError::Bounded(TryPutError {
          requested: slice.len(),
          available: max_len,
        })
        .into(),
      );
    }
    let text = crate::utf8::validate_utf8(slice)
      .map_err(|err| PyUnicodeDecodeError::new_err_from_utf8(py, slice, err))?;
    Utf8VecMut::try_copy_from_str(text).map_err(Into::into)
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl<S: InlineSize> TryFrom<&Bound<'_, PyString>> for Utf8Vec<S> {
  type Error = PyErr;

  #[inline]
  fn try_from(py_str: &Bound<'_, PyString>) -> Result<Self, Self::Error> {
    extract_utf8_vec(py_str.as_any())
  }
}

#[cfg_attr(docsrs, doc(cfg(feature = "pyo3")))]
impl<S: WritableSize<u8>> TryFrom<&Bound<'_, PyString>> for Utf8VecMut<S> {
  type Error = PyErr;

  #[inline]
  fn try_from(py_str: &Bound<'_, PyString>) -> Result<Self, Self::Error> {
    extract_utf8_vec_mut(py_str.as_any())
  }
}
