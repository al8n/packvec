use core::convert::Infallible;

#[cfg(packvec_atomic)]
use pyo3::pybacked::{PyBackedBytes, PyBackedStr};
use pyo3::{
  Borrowed, Bound, FromPyObject, IntoPyObject, PyAny, PyErr, PyResult, Python,
  exceptions::{PyTypeError, PyUnicodeDecodeError},
  types::{
    PyAnyMethods, PyByteArray, PyBytes as RawPyBytes, PyBytesMethods, PyString, PyStringMethods,
  },
};

use super::{
  PyBytes, PyUtf8Bytes, PyUtf8BytesMut, py_check_alloc, py_readable_buffer_snapshot_bounded,
};
#[cfg(packvec_atomic)]
use crate::{Bytes, FromUtf8Error, Utf8Bytes};
use crate::{
  InlineSize, TryPutError, TryReserveError, Utf8Vec, Utf8VecMut, Vec, VecMut, WritableSize,
};

/// Extracts a [`Vec<u8, S>`] from any Python `bytes`, `bytearray`, [`PyBytes`], or 1D
/// C-contiguous byte buffer, adopting `PyBytes` zero-copy via `from_owner` on three-or-more-word
/// handles when shared ownership is enabled.
pub(crate) fn extract_vec_u8<S: InlineSize>(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u8, S>> {
  if let Ok(py_bytes) = obj.cast::<RawPyBytes>() {
    let slice = py_bytes.as_bytes();
    if slice.is_empty() {
      return Ok(Vec::new());
    }
    #[cfg(packvec_atomic)]
    {
      let backed = PyBackedBytes::from(py_bytes.to_owned());
      return match Vec::<u8, S>::try_from_owner(backed) {
        Ok(vec) => Ok(vec),
        Err(backed) => {
          if backed.len() > Vec::<u8, S>::copy_limit() {
            return Err(
              TryPutError {
                requested: backed.len(),
                available: Vec::<u8, S>::copy_limit(),
              }
              .into(),
            );
          }
          py_check_alloc(backed.len())?;
          Vec::<u8, S>::try_copy_from_slice(&backed).map_err(Into::into)
        }
      };
    }
    #[cfg(not(packvec_atomic))]
    {
      return Vec::<u8, S>::try_copy_from_slice(slice).map_err(Into::into);
    }
  }

  if let Ok(wrapper) = obj.cast::<PyBytes>() {
    let guard = wrapper.try_borrow()?;
    let inner = guard.as_inner();
    if inner.is_empty() {
      return Ok(Vec::new());
    }
    if inner.len() <= Vec::<u8, S>::INLINE_CAPACITY {
      return Vec::<u8, S>::try_copy_from_slice(inner.as_slice()).map_err(Into::into);
    }
    #[cfg(packvec_atomic)]
    {
      return match Vec::<u8, S>::try_from_owner(inner.clone()) {
        Ok(vec) => Ok(vec),
        Err(owned) => {
          if owned.len() > Vec::<u8, S>::copy_limit() {
            return Err(
              TryPutError {
                requested: owned.len(),
                available: Vec::<u8, S>::copy_limit(),
              }
              .into(),
            );
          }
          py_check_alloc(owned.len())?;
          Vec::<u8, S>::try_copy_from_slice(owned.as_slice()).map_err(Into::into)
        }
      };
    }
    #[cfg(not(packvec_atomic))]
    {
      return Vec::<u8, S>::try_copy_from_slice(inner.as_slice()).map_err(Into::into);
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
    Vec::<u8, S>::try_from_vec(snapshot).map_err(|left| {
      TryPutError {
        requested: left.len(),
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
    py_check_alloc(slice.len())?;
    return VecMut::<u8, S>::try_copy_from_slice(slice).map_err(Into::into);
  }

  let snapshot = py_readable_buffer_snapshot_bounded(obj, max_len)?;
  if snapshot.is_empty() {
    return Ok(VecMut::new());
  }
  #[cfg(any(feature = "std", feature = "alloc"))]
  if VecMut::<u8, S>::GROWS && snapshot.len() > VecMut::<u8, S>::INLINE_CAPACITY {
    return VecMut::<u8, S>::try_from_vec(snapshot).map_err(|left| {
      TryReserveError::Bounded(TryPutError {
        requested: left.len(),
        available: max_len,
      })
      .into()
    });
  }
  VecMut::<u8, S>::try_copy_from_slice(&snapshot).map_err(Into::into)
}

/// Extracts a [`Utf8Vec<S>`] from a Python `str`, [`PyUtf8Bytes`], or [`PyUtf8BytesMut`],
/// adopting `PyString` zero-copy via `from_owner(PyBackedStr)` on three-or-more-word handles when
/// shared ownership is enabled.
pub(crate) fn extract_utf8_vec<S: InlineSize>(obj: &Bound<'_, PyAny>) -> PyResult<Utf8Vec<S>> {
  if let Ok(py_str) = obj.cast::<PyString>() {
    let s = py_str.to_str()?;
    if s.is_empty() {
      return Ok(Utf8Vec::new());
    }
    #[cfg(packvec_atomic)]
    {
      let backed = PyBackedStr::try_from(py_str.to_owned())?;
      return match Utf8Vec::<S>::try_from_owner(backed) {
        Ok(utf8) => Ok(utf8),
        Err(backed) => {
          let limit = Vec::<u8, S>::copy_limit();
          if backed.len() > limit {
            return Err(
              TryPutError {
                requested: backed.len(),
                available: limit,
              }
              .into(),
            );
          }
          py_check_alloc(backed.len())?;
          Utf8Vec::<S>::try_copy_from_str(&backed).map_err(Into::into)
        }
      };
    }
    #[cfg(not(packvec_atomic))]
    {
      return Utf8Vec::<S>::try_copy_from_str(s).map_err(Into::into);
    }
  }

  if let Ok(wrapper) = obj.cast::<PyUtf8Bytes>() {
    let guard = wrapper.try_borrow()?;
    let inner = guard.as_inner();
    if inner.is_empty() {
      return Ok(Utf8Vec::new());
    }
    if inner.len() <= Utf8Vec::<S>::INLINE_CAPACITY {
      return Utf8Vec::<S>::try_copy_from_str(inner.as_str()).map_err(Into::into);
    }
    #[cfg(packvec_atomic)]
    {
      return match Utf8Vec::<S>::try_from_owner(inner.clone()) {
        Ok(utf8) => Ok(utf8),
        Err(owned) => {
          let limit = Utf8Vec::<S>::copy_limit();
          if owned.len() > limit {
            return Err(
              TryPutError {
                requested: owned.len(),
                available: limit,
              }
              .into(),
            );
          }
          py_check_alloc(owned.len())?;
          Utf8Vec::<S>::try_copy_from_str(owned.as_str()).map_err(Into::into)
        }
      };
    }
    #[cfg(not(packvec_atomic))]
    {
      return Utf8Vec::<S>::try_copy_from_str(inner.as_str()).map_err(Into::into);
    }
  }

  if let Ok(wrapper) = obj.cast::<PyUtf8BytesMut>() {
    let guard = wrapper.try_borrow()?;
    let s = guard.as_str();
    let limit = Utf8Vec::<S>::copy_limit();
    if s.len() > limit {
      return Err(
        TryPutError {
          requested: s.len(),
          available: limit,
        }
        .into(),
      );
    }
    py_check_alloc(s.len())?;
    return Utf8Vec::<S>::try_copy_from_str(s).map_err(Into::into);
  }

  Err(PyTypeError::new_err("expected str"))
}

/// Extracts a [`Utf8VecMut<S>`] by copying from a Python `str`, [`PyUtf8Bytes`], or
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
    py_check_alloc(s.len())?;
    Utf8VecMut::<S>::try_copy_from_str(s).map_err(Into::into)
  };

  if let Ok(py_str) = obj.cast::<PyString>() {
    return copy_checked(py_str.to_str()?);
  }
  if let Ok(wrapper) = obj.cast::<PyUtf8Bytes>() {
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

#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "pyo3", packvec_atomic))))]
impl From<Bound<'_, RawPyBytes>> for Bytes {
  #[inline]
  fn from(py_bytes: Bound<'_, RawPyBytes>) -> Self {
    if py_bytes.as_bytes().is_empty() {
      return Self::new();
    }
    Self::from_owner(PyBackedBytes::from(py_bytes))
  }
}

#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "pyo3", packvec_atomic))))]
impl From<&Bound<'_, RawPyBytes>> for Bytes {
  #[inline]
  fn from(py_bytes: &Bound<'_, RawPyBytes>) -> Self {
    Self::from(py_bytes.clone())
  }
}

#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "pyo3", packvec_atomic))))]
impl TryFrom<Bound<'_, RawPyBytes>> for Utf8Bytes {
  type Error = FromUtf8Error<Bytes>;

  #[inline]
  fn try_from(py_bytes: Bound<'_, RawPyBytes>) -> Result<Self, Self::Error> {
    Self::from_utf8(Bytes::from(py_bytes))
  }
}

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
    let text = core::str::from_utf8(slice)
      .map_err(|err| PyUnicodeDecodeError::new_err_from_utf8(py, slice, err))?;
    let max_len = if VecMut::<u8, S>::GROWS {
      isize::MAX as usize
    } else {
      Utf8VecMut::<S>::INLINE_CAPACITY
    };
    if text.len() > max_len {
      return Err(
        TryReserveError::Bounded(TryPutError {
          requested: text.len(),
          available: max_len,
        })
        .into(),
      );
    }
    py_check_alloc(text.len())?;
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
