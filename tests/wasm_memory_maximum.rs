//! This module's memory at its 4 GiB maximum, where it cannot grow: views of it convert although the
//! `u32` that `byteLength` arrives as reads its buffer as empty, and an `unsplit` whose copy cannot
//! be allocated keeps both buffers.
//!
//! A memory that reaches its maximum stays there for the rest of the instance, so this binary holds
//! one test.

#![cfg(feature = "wasm")]

#[cfg(all(target_arch = "wasm32", any(feature = "std", feature = "alloc")))]
#[wasm_bindgen_test::wasm_bindgen_test]
fn at_the_memory_maximum_views_convert_and_a_refused_unsplit_keeps_both_buffers() {
  use core::arch::wasm32::{memory_grow, memory_size};

  use js_sys::{ArrayBuffer, Uint8Array, WebAssembly::Memory};
  use packvec::{
    BytesMut, Utf8BytesMut,
    wasm::{WasmBytesMut, WasmUtf8BytesMut},
  };
  use wasm_bindgen::{JsCast, JsValue};

  const MAX_PAGES: usize = 1 << 16;
  const HALF: usize = 32 << 20;
  let len = BytesMut::INLINE_CAPACITY;
  let source: std::vec::Vec<u8> = (0..len)
    .map(|i| (i as u8).wrapping_mul(29) | 0x80)
    .collect();
  let mut receiver = WasmBytesMut::with_capacity(4 * len).unwrap();
  // Pairs that join only by copying one half after the other, into an allocation larger than the
  // cushion below.
  let marked = |first: u8, last: u8| {
    let mut bytes = BytesMut::zeroed(HALF);
    let slice = bytes.as_mut_slice();
    slice[0] = first;
    slice[HALF - 1] = last;
    bytes
  };
  let mut head = WasmBytesMut::from(marked(1, 2));
  let mut tail = WasmBytesMut::from(marked(3, 4));
  let mut text_head = WasmUtf8BytesMut::from(Utf8BytesMut::from_utf8(marked(b'a', b'b')).unwrap());
  let mut text_tail = WasmUtf8BytesMut::from(Utf8BytesMut::from_utf8(marked(b'c', b'd')).unwrap());
  // Room in the allocator for what runs once the memory cannot grow, and free handle slots for the
  // handles the conversions receive.
  drop(core::hint::black_box(std::vec![0_u8; 16 << 20]));
  drop(
    (0..64)
      .map(|_| JsValue::from_f64(0.0))
      .collect::<std::vec::Vec<_>>(),
  );
  assert_ne!(
    memory_grow::<0>(MAX_PAGES - memory_size::<0>()),
    usize::MAX,
    "the engine refused to grow the memory to 4 GiB"
  );
  let memory = wasm_bindgen::memory().unchecked_into::<Memory>();
  assert_eq!(
    memory.buffer().unchecked_ref::<ArrayBuffer>().byte_length(),
    0
  );
  let view = Uint8Array::new_with_byte_offset_and_length(
    &memory.buffer(),
    u32::try_from(source.as_ptr() as usize).unwrap(),
    u32::try_from(len).unwrap(),
  );

  let imported = BytesMut::try_from_uint8_array(&view).unwrap();
  assert_eq!(imported.as_slice(), source.as_slice());
  receiver.put_slice_wasm(&view).unwrap();
  assert_eq!(receiver.as_slice(), source.as_slice());

  assert!(head.unsplit(&mut tail).is_err());
  assert!(text_head.unsplit(&mut text_tail).is_err());
  let ends = |bytes: &[u8]| (bytes.len(), bytes[0], bytes[bytes.len() - 1]);
  assert_eq!(ends(head.as_slice()), (HALF, 1, 2));
  assert_eq!(ends(tail.as_slice()), (HALF, 3, 4));
  assert_eq!(ends(text_head.as_str().as_bytes()), (HALF, b'a', b'b'));
  assert_eq!(ends(text_tail.as_str().as_bytes()), (HALF, b'c', b'd'));
}
