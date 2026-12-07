use super::alloc::{string::String, vec::Vec};
use wasm_bindgen::prelude::*;

use crate::{Bytes, Utf8Bytes};

#[derive(Debug, Clone)]
enum ByteSource {
  Shared(Bytes),
  Owned(Vec<u8>),
}

impl ByteSource {
  #[inline]
  fn as_slice(&self) -> &[u8] {
    match self {
      Self::Shared(bytes) => bytes.as_slice(),
      Self::Owned(bytes) => bytes.as_slice(),
    }
  }
}

/// JavaScript-protocol iterator over bytes (`{ value: number, done: boolean }`).
///
/// Each call to [`ByteIterator::next`] returns `{ value: number, done: false }`
/// while bytes remain and `{ done: true }` once exhausted.
#[wasm_bindgen(js_name = "ByteIterator")]
#[derive(Debug, Clone)]
pub struct ByteIterator {
  source: ByteSource,
  index: usize,
}

impl ByteIterator {
  #[inline]
  pub(super) const fn from_bytes(bytes: Bytes) -> Self {
    Self {
      source: ByteSource::Shared(bytes),
      index: 0,
    }
  }

  #[inline]
  pub(super) const fn from_vec(bytes: Vec<u8>) -> Self {
    Self {
      source: ByteSource::Owned(bytes),
      index: 0,
    }
  }

  /// Returns the number of unconsumed bytes remaining in this iterator.
  #[inline]
  pub fn remaining(&self) -> usize {
    self.source.as_slice().len() - self.index
  }

  #[inline]
  pub(super) fn next_byte(&mut self) -> Option<u8> {
    let slice = self.source.as_slice();
    let &byte = slice.get(self.index)?;
    self.index += 1;
    Some(byte)
  }
}

#[wasm_bindgen(js_class = "ByteIterator")]
impl ByteIterator {
  /// Advances the iterator and returns `{ value, done }` per the JavaScript
  /// iterator protocol.
  #[allow(clippy::should_implement_trait)]
  pub fn next(&mut self) -> JsValue {
    let obj = js_sys::Object::new();
    if let Some(val) = self.next_byte() {
      let _ = js_sys::Reflect::set(&obj, &JsValue::from_str("value"), &JsValue::from(val));
      let _ = js_sys::Reflect::set(&obj, &JsValue::from_str("done"), &JsValue::FALSE);
    } else {
      let _ = js_sys::Reflect::set(&obj, &JsValue::from_str("done"), &JsValue::TRUE);
    }
    obj.into()
  }
}

#[derive(Debug, Clone)]
enum CharSource {
  Shared(Utf8Bytes),
  Owned(String),
}

impl CharSource {
  #[inline]
  fn as_str(&self) -> &str {
    match self {
      Self::Shared(text) => text.as_str(),
      Self::Owned(text) => text.as_str(),
    }
  }
}

/// JavaScript-protocol iterator over Unicode scalar values
/// (`{ value: string, done: boolean }`).
///
/// Each call to [`CharIterator::next`] returns `{ value: string, done: false }`
/// while characters remain and `{ done: true }` once exhausted, without
/// pre-allocating a `String` per character.
#[wasm_bindgen(js_name = "CharIterator")]
#[derive(Debug, Clone)]
pub struct CharIterator {
  source: CharSource,
  offset: usize,
}

impl CharIterator {
  #[inline]
  pub(super) const fn from_utf8_bytes(text: Utf8Bytes) -> Self {
    Self {
      source: CharSource::Shared(text),
      offset: 0,
    }
  }

  #[inline]
  pub(super) const fn from_string(text: String) -> Self {
    Self {
      source: CharSource::Owned(text),
      offset: 0,
    }
  }

  /// Returns the number of unconsumed UTF-8 bytes remaining in this iterator.
  #[inline]
  pub fn remaining_bytes(&self) -> usize {
    self.source.as_str().len() - self.offset
  }

  #[inline]
  pub(super) fn next_str(&mut self) -> Option<&str> {
    let rest = &self.source.as_str()[self.offset..];
    let ch = rest.chars().next()?;
    let width = ch.len_utf8();
    self.offset += width;
    Some(&rest[..width])
  }
}

#[wasm_bindgen(js_class = "CharIterator")]
impl CharIterator {
  /// Advances the iterator and returns `{ value, done }` per the JavaScript
  /// iterator protocol.
  #[allow(clippy::should_implement_trait)]
  pub fn next(&mut self) -> JsValue {
    let obj = js_sys::Object::new();
    if let Some(val) = self.next_str() {
      let _ = js_sys::Reflect::set(&obj, &JsValue::from_str("value"), &JsValue::from_str(val));
      let _ = js_sys::Reflect::set(&obj, &JsValue::from_str("done"), &JsValue::FALSE);
    } else {
      let _ = js_sys::Reflect::set(&obj, &JsValue::from_str("done"), &JsValue::TRUE);
    }
    obj.into()
  }
}
