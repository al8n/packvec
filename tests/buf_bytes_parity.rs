//! `Buf` and `BufMut` on the byte handles of every budget against `bytes` 1.12: one script of reads
//! and writes on the same input gives the same frames, counts and refusals. Where both crates
//! document that a frame shares its handle's storage, both share it here.

#![cfg(packvec_atomic)]

use packvec::{AssocInlineSize, InlineSize};
use std::panic::{AssertUnwindSafe, catch_unwind};

// A machine word: the budgets whose class depends on the target's width are written in words.
const WORD: usize = size_of::<usize>();

// The script's input, counting from zero.
static INPUT: [u8; 100] = {
  let mut values = [0; 100];
  let mut i = 0;
  while i < values.len() {
    values[i] = i as u8;
    i += 1;
  }
  values
};

// A byte handle of either crate, through that crate's own `Buf` and `BufMut`.
trait Handle {
  // The next `len` bytes as a frame of the handle's crate: its bytes, and where they lie.
  fn frame(&mut self, len: usize) -> (Vec<u8>, *const u8);
  fn left(&self) -> usize;
  fn skip(&mut self, cnt: usize);
  fn start(&self) -> *const u8;
  // The rest, put into a new empty buffer of the handle's crate.
  fn put_rest(&mut self) -> Vec<u8>;
}

impl<S: InlineSize> Handle for packvec::Vec<u8, S> {
  fn frame(&mut self, len: usize) -> (Vec<u8>, *const u8) {
    let frame = packvec::Buf::copy_to_bytes(self, len);
    (frame.to_vec(), frame.as_ptr())
  }

  fn left(&self) -> usize {
    packvec::Buf::remaining(self)
  }

  fn skip(&mut self, cnt: usize) {
    packvec::Buf::advance(self, cnt)
  }

  fn start(&self) -> *const u8 {
    packvec::Buf::chunk(self).as_ptr()
  }

  fn put_rest(&mut self) -> Vec<u8> {
    let mut buffer = packvec::BytesMut::new();
    packvec::BufMut::put(&mut buffer, self);
    buffer.to_vec()
  }
}

impl<S: InlineSize> Handle for packvec::VecMut<u8, S> {
  fn frame(&mut self, len: usize) -> (Vec<u8>, *const u8) {
    let frame = packvec::Buf::copy_to_bytes(self, len);
    (frame.to_vec(), frame.as_ptr())
  }

  fn left(&self) -> usize {
    packvec::Buf::remaining(self)
  }

  fn skip(&mut self, cnt: usize) {
    packvec::Buf::advance(self, cnt)
  }

  fn start(&self) -> *const u8 {
    packvec::Buf::chunk(self).as_ptr()
  }

  fn put_rest(&mut self) -> Vec<u8> {
    let mut buffer = packvec::BytesMut::new();
    packvec::BufMut::put(&mut buffer, self);
    buffer.to_vec()
  }
}

impl Handle for bytes::Bytes {
  fn frame(&mut self, len: usize) -> (Vec<u8>, *const u8) {
    let frame = bytes::Buf::copy_to_bytes(self, len);
    (frame.to_vec(), frame.as_ptr())
  }

  fn left(&self) -> usize {
    bytes::Buf::remaining(self)
  }

  fn skip(&mut self, cnt: usize) {
    bytes::Buf::advance(self, cnt)
  }

  fn start(&self) -> *const u8 {
    bytes::Buf::chunk(self).as_ptr()
  }

  fn put_rest(&mut self) -> Vec<u8> {
    let mut buffer = bytes::BytesMut::new();
    bytes::BufMut::put(&mut buffer, self);
    buffer.to_vec()
  }
}

impl Handle for bytes::BytesMut {
  fn frame(&mut self, len: usize) -> (Vec<u8>, *const u8) {
    let frame = bytes::Buf::copy_to_bytes(self, len);
    (frame.to_vec(), frame.as_ptr())
  }

  fn left(&self) -> usize {
    bytes::Buf::remaining(self)
  }

  fn skip(&mut self, cnt: usize) {
    bytes::Buf::advance(self, cnt)
  }

  fn start(&self) -> *const u8 {
    bytes::Buf::chunk(self).as_ptr()
  }

  fn put_rest(&mut self) -> Vec<u8> {
    let mut buffer = bytes::BytesMut::new();
    bytes::BufMut::put(&mut buffer, self);
    buffer.to_vec()
  }
}

// What one step of the script gave.
#[derive(Debug, PartialEq)]
enum Seen {
  // A frame's bytes, whether it lies where the handle's bytes began, and the count left.
  Frame(Vec<u8>, bool, usize),
  // A refused frame, and the count left.
  Refused(usize),
  // An advance, and the count left.
  Left(usize),
  // The rest of another handle, put into a new buffer, and the count it left.
  Put(Vec<u8>, usize),
}

// The script: an empty frame, a one-byte frame, an advance, a 40-byte frame, a frame past the end,
// which is refused, and the rest as a frame; then a `put` of the rest of `fresh` after an advance.
// A frame's place is kept only where `shares` says that both crates split it off their storage.
fn script<H: Handle>(mut handle: H, mut fresh: H, shares: bool) -> Vec<Seen> {
  let mut seen = Vec::new();
  for len in [0, 1] {
    let start = handle.start();
    let (bytes, ptr) = handle.frame(len);
    let place = shares && len != 0 && ptr == start;
    seen.push(Seen::Frame(bytes, place, handle.left()));
  }
  handle.skip(2);
  seen.push(Seen::Left(handle.left()));
  let start = handle.start();
  let (bytes, ptr) = handle.frame(40);
  seen.push(Seen::Frame(bytes, shares && ptr == start, handle.left()));
  let refused = catch_unwind(AssertUnwindSafe(|| handle.frame(1000)));
  assert!(refused.is_err());
  seen.push(Seen::Refused(handle.left()));
  let rest = handle.left();
  let start = handle.start();
  let (bytes, ptr) = handle.frame(rest);
  seen.push(Seen::Frame(bytes, shares && ptr == start, handle.left()));
  fresh.skip(7);
  seen.push(Seen::Put(fresh.put_rest(), fresh.left()));
  seen
}

// A byte `Vec` of every budget gives `bytes::Bytes`'s frames, counts and refusals, over a heap
// window and over a static one, and splits every nonempty frame off its storage as `bytes` does.
#[test]
fn vector_frames_match_bytes_at_every_budget() {
  fn heap<const N: usize>()
  where
    [u8; N]: AssocInlineSize,
  {
    let control = script(
      bytes::Bytes::from(INPUT.to_vec()),
      bytes::Bytes::from(INPUT.to_vec()),
      true,
    );
    let seen = script(
      packvec::BytesN::<N>::try_from_vec(INPUT.to_vec()).unwrap(),
      packvec::BytesN::<N>::try_from_vec(INPUT.to_vec()).unwrap(),
      true,
    );
    assert_eq!(seen, control);
  }

  fn fixed<const N: usize>()
  where
    [u8; N]: AssocInlineSize,
  {
    let control = script(
      bytes::Bytes::from_static(&INPUT),
      bytes::Bytes::from_static(&INPUT),
      true,
    );
    let seen = script(
      packvec::BytesN::<N>::try_from_static(&INPUT).unwrap(),
      packvec::BytesN::<N>::try_from_static(&INPUT).unwrap(),
      true,
    );
    assert_eq!(seen, control);
  }

  heap::<{ 4 * WORD }>();
  heap::<0>();
  heap::<{ 2 * WORD }>();
  heap::<{ 3 * WORD }>();
  heap::<40>();
  heap::<136>();
  fixed::<{ 4 * WORD }>();
  fixed::<0>();
  fixed::<{ 3 * WORD }>();
  fixed::<40>();
  fixed::<136>();
}

// A byte `VecMut` of every budget gives `bytes::BytesMut`'s frames, counts and refusals. A frame's
// place is not compared: a `VecMut` copies a frame that fits a `Bytes` inline, and every frame at
// the two-word budget, where `bytes` splits every frame off.
#[test]
fn buffer_frames_match_bytes_at_every_budget() {
  fn check<const N: usize>()
  where
    [u8; N]: AssocInlineSize,
  {
    let control = script(
      bytes::BytesMut::from(&INPUT[..]),
      bytes::BytesMut::from(&INPUT[..]),
      false,
    );
    let seen = script(
      packvec::BytesMutN::<N>::try_from_vec(INPUT.to_vec()).unwrap(),
      packvec::BytesMutN::<N>::try_from_vec(INPUT.to_vec()).unwrap(),
      false,
    );
    assert_eq!(seen, control);
  }

  check::<{ 4 * WORD }>();
  check::<0>();
  check::<{ 2 * WORD }>();
  check::<{ 3 * WORD }>();
  check::<40>();
  check::<136>();
}
