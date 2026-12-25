//! The adapters `Chain`, `Take`, `Limit`, `IntoIter`, `Reader` and `Writer`: the tests of
//! `bytes` 1.12.2 (`tests/test_chain.rs`, `test_take.rs`, `test_limit.rs`, `test_iter.rs`,
//! `test_reader.rs` and `test_writer.rs`) with the imports changed, and the twins beside them.

use packvec::{
  Buf, BufMut, Bytes, OutOfBounds, TryCopyToBytesError, TryGetError,
  buf::{IntoIter, Limit},
};
#[cfg(feature = "std")]
use std::io::IoSlice;
use std::panic::{AssertUnwindSafe, catch_unwind};

// The message of the panic that `operation` raises.
fn panic_message(operation: impl FnOnce()) -> String {
  let payload = catch_unwind(AssertUnwindSafe(operation)).expect_err("the operation panics");
  match payload.downcast::<&str>() {
    Ok(message) => (*message).to_owned(),
    Err(payload) => *payload.downcast::<String>().expect("a text panic payload"),
  }
}

#[test]
fn collect_two_bufs() {
  let a = Bytes::from(&b"hello"[..]);
  let b = Bytes::from(&b"world"[..]);

  let res = a.chain(b).copy_to_bytes(10);
  assert_eq!(res, &b"helloworld"[..]);
}

#[test]
fn writing_chained() {
  let mut a = [0u8; 64];
  let mut b = [0u8; 64];

  {
    let mut buf = (&mut a[..]).chain_mut(&mut b[..]);

    for i in 0u8..128 {
      buf.put_u8(i);
    }
  }

  for (i, (&a, &b)) in a.iter().zip(b.iter()).enumerate() {
    let expect = i as u8;
    assert_eq!(expect, a);
    assert_eq!(expect + 64, b);
  }
}

#[test]
fn iterating_two_bufs() {
  let a = Bytes::from(&b"hello"[..]);
  let b = Bytes::from(&b"world"[..]);

  let res: Vec<u8> = a.chain(b).into_iter().collect();
  assert_eq!(res, &b"helloworld"[..]);
}

#[cfg(feature = "std")]
#[test]
fn vectored_read() {
  let a = Bytes::from(&b"hello"[..]);
  let b = Bytes::from(&b"world"[..]);

  let mut buf = a.chain(b);

  {
    let mut iovecs = [IoSlice::new(&[]); 4];

    assert_eq!(2, buf.chunks_vectored(&mut iovecs));
    assert_eq!(iovecs[0][..], b"hello"[..]);
    assert_eq!(iovecs[1][..], b"world"[..]);
    assert_eq!(iovecs[2][..], b""[..]);
    assert_eq!(iovecs[3][..], b""[..]);
  }

  buf.advance(2);

  {
    let mut iovecs = [IoSlice::new(&[]); 4];

    assert_eq!(2, buf.chunks_vectored(&mut iovecs));
    assert_eq!(iovecs[0][..], b"llo"[..]);
    assert_eq!(iovecs[1][..], b"world"[..]);
    assert_eq!(iovecs[2][..], b""[..]);
    assert_eq!(iovecs[3][..], b""[..]);
  }

  buf.advance(3);

  {
    let mut iovecs = [IoSlice::new(&[]); 4];

    assert_eq!(1, buf.chunks_vectored(&mut iovecs));
    assert_eq!(iovecs[0][..], b"world"[..]);
    assert_eq!(iovecs[1][..], b""[..]);
    assert_eq!(iovecs[2][..], b""[..]);
    assert_eq!(iovecs[3][..], b""[..]);
  }

  buf.advance(3);

  {
    let mut iovecs = [IoSlice::new(&[]); 4];

    assert_eq!(1, buf.chunks_vectored(&mut iovecs));
    assert_eq!(iovecs[0][..], b"ld"[..]);
    assert_eq!(iovecs[1][..], b""[..]);
    assert_eq!(iovecs[2][..], b""[..]);
    assert_eq!(iovecs[3][..], b""[..]);
  }
}

/// A `Buf` which only ever exposes a single byte per chunk, so that the
/// default `chunks_vectored` does not cover all of its remaining bytes.
#[cfg(feature = "std")]
struct PartialBuf {
  data: &'static [u8],
  pos: usize,
}

#[cfg(feature = "std")]
impl PartialBuf {
  fn new(data: &'static [u8]) -> Self {
    PartialBuf { data, pos: 0 }
  }
}

#[cfg(feature = "std")]
impl Buf for PartialBuf {
  fn remaining(&self) -> usize {
    self.data.len() - self.pos
  }

  fn chunk(&self) -> &[u8] {
    &self.data[self.pos..(self.pos + 1).min(self.data.len())]
  }

  fn advance(&mut self, cnt: usize) {
    assert!(cnt <= self.remaining());
    self.pos += cnt;
  }
}

/// Collects the bytes exposed by a single `chunks_vectored` call
/// with `N` slots.
#[cfg(feature = "std")]
fn vectored_bytes<const N: usize>(buf: &impl Buf) -> Vec<u8> {
  let mut iovecs = [IoSlice::new(&[]); N];
  let n = buf.chunks_vectored(&mut iovecs);
  iovecs[..n].iter().flat_map(|s| s.iter().copied()).collect()
}

#[cfg(feature = "std")]
#[test]
fn vectored_read_partial_first_buf() {
  let mut buf = PartialBuf::new(b"hello").chain(&b"world"[..]);
  let mut out = Vec::new();

  while buf.has_remaining() {
    let bytes = vectored_bytes::<2>(&buf);
    assert!(!bytes.is_empty());
    assert!(b"helloworld"[out.len()..].starts_with(&bytes));

    buf.advance(bytes.len());
    out.extend_from_slice(&bytes);
  }

  assert_eq!(out, b"helloworld");
}

#[cfg(feature = "std")]
#[test]
fn vectored_read_empty_dst() {
  let buf = (&b"hello"[..]).chain(&b"world"[..]);
  assert_eq!(0, buf.chunks_vectored(&mut []));
}

#[cfg(feature = "std")]
#[test]
fn vectored_read_short_dst() {
  let buf = (&b"hello"[..]).chain(&b"world"[..]);
  let mut iovecs = [IoSlice::new(&[])];

  assert_eq!(1, buf.chunks_vectored(&mut iovecs));
  assert_eq!(iovecs[0][..], b"hello"[..]);
}

#[cfg(feature = "std")]
#[test]
fn vectored_read_empty_first_buf() {
  let buf = (&b""[..]).chain(&b"world"[..]);
  let mut iovecs = [IoSlice::new(&[]); 2];

  assert_eq!(1, buf.chunks_vectored(&mut iovecs));
  assert_eq!(iovecs[0][..], b"world"[..]);
}

#[cfg(feature = "std")]
#[test]
fn vectored_read_empty_second_buf() {
  let buf = (&b"hello"[..]).chain(&b""[..]);
  let mut iovecs = [IoSlice::new(&[]); 2];

  assert_eq!(1, buf.chunks_vectored(&mut iovecs));
  assert_eq!(iovecs[0][..], b"hello"[..]);
}

#[cfg(feature = "std")]
#[test]
fn vectored_read_nested() {
  let buf = (&b"he"[..]).chain(&b"llo"[..]).chain(&b"world"[..]);
  let mut iovecs = [IoSlice::new(&[]); 4];

  assert_eq!(3, buf.chunks_vectored(&mut iovecs));
  assert_eq!(iovecs[0][..], b"he"[..]);
  assert_eq!(iovecs[1][..], b"llo"[..]);
  assert_eq!(iovecs[2][..], b"world"[..]);
}

#[cfg(feature = "std")]
#[test]
fn vectored_read_nested_partial() {
  // Left-nested, the inner chain's second buf is partial.
  let buf = (&b"ab"[..]).chain(PartialBuf::new(b"cd")).chain(&b"ef"[..]);
  assert_eq!(vectored_bytes::<4>(&buf), b"abc");

  // Right-nested, the inner chain's first buf is partial.
  let buf = (&b"ab"[..]).chain(PartialBuf::new(b"cd").chain(&b"ef"[..]));
  assert_eq!(vectored_bytes::<4>(&buf), b"abc");
}

#[cfg(feature = "std")]
#[test]
fn vectored_read_take() {
  let buf = (&b"ab"[..]).chain((&b"cd"[..]).chain(&b"ef"[..]));
  assert_eq!(vectored_bytes::<4>(&buf.take(5)), b"abcde");

  let buf = (&b"ab"[..]).chain(PartialBuf::new(b"cd").chain(&b"ef"[..]));
  assert_eq!(vectored_bytes::<4>(&buf.take(5)), b"abc");
}

// A buffer that counts the calls of its `remaining` and `chunk`.
struct Counted<'a> {
  data: &'static [u8],
  calls: &'a std::cell::Cell<usize>,
}

impl Buf for Counted<'_> {
  fn remaining(&self) -> usize {
    self.calls.set(self.calls.get() + 1);
    self.data.len()
  }

  fn chunk(&self) -> &[u8] {
    self.calls.set(self.calls.get() + 1);
    self.data
  }

  fn advance(&mut self, cnt: usize) {
    self.data = &self.data[cnt..];
  }
}

// A copy across both buffers of a chain drains each on its own, as `bytes` does, so the first
// buffer is asked as often however long the second is: it is not asked again while the second
// is read.
#[test]
fn chain_copies_across_its_buffers_one_at_a_time() {
  let queries = |len: usize, twin: bool| {
    let calls = std::cell::Cell::new(0);
    let mut chain = Counted {
      data: b"abc",
      calls: &calls,
    }
    .chain(Hiccup {
      data: b"defghijklmn",
      pos: 0,
      stall: false,
    });
    let copy = if twin {
      chain.try_copy_to_bytes(3 + len).unwrap()
    } else {
      chain.copy_to_bytes(3 + len)
    };
    let count = calls.get();
    assert_eq!(copy, b"abcdefghijklmn"[..3 + len]);
    assert_eq!(chain.last_ref().remaining(), 11 - len);
    count
  };
  for twin in [false, true] {
    assert_eq!(queries(2, twin), queries(11, twin));
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn chain_growing_buffer() {
  let mut buff = [b' '; 10];
  let mut vec = b"wassup".to_vec();

  let mut chained = (&mut buff[..]).chain_mut(&mut vec).chain_mut(Vec::new()); // Required for potential overflow because remaining_mut for Vec is isize::MAX - vec.len(), but for chain_mut is usize::MAX

  chained.put_slice(b"hey there123123");

  assert_eq!(&buff, b"hey there1");
  assert_eq!(&vec, b"wassup23123");
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn chain_overflow_remaining_mut() {
  let mut chained = Vec::<u8>::new().chain_mut(Vec::new()).chain_mut(Vec::new());

  assert_eq!(chained.remaining_mut(), usize::MAX);
  chained.put_slice(&[0; 256]);
  assert_eq!(chained.remaining_mut(), usize::MAX);
}

// `bytes`' `chain_get_bytes`, on shared windows longer than the inline capacity of `Bytes`, so
// that a copy within one part splits it without allocating.
#[cfg(packvec_atomic)]
#[test]
fn chain_get_bytes() {
  let mut ab = Bytes::from(
    [b'a'; 40]
      .iter()
      .chain(&[b'b'; 40])
      .copied()
      .collect::<Vec<_>>(),
  );
  let mut cd = Bytes::from(
    [b'c'; 40]
      .iter()
      .chain(&[b'd'; 40])
      .copied()
      .collect::<Vec<_>>(),
  );
  let ab_ptr = ab.as_ptr();
  let cd_ptr = cd.as_ptr();
  let mut chain = (&mut ab).chain(&mut cd);
  let a = chain.copy_to_bytes(1);
  let bc = chain.copy_to_bytes(80);
  let d = chain.copy_to_bytes(1);

  assert_eq!(a, b"a"[..]);
  assert_eq!(&bc[..39], [b'a'; 39]);
  assert_eq!(&bc[39..79], [b'b'; 40]);
  assert_eq!(bc[79], b'c');
  assert_eq!(d, b"c"[..]);

  // assert `get_bytes` did not allocate
  assert_eq!(ab_ptr, a.as_ptr());
  // assert `get_bytes` did not allocate
  assert_eq!(cd_ptr.wrapping_offset(1), d.as_ptr());
}

// A copy across both parts is checked against the room of a `Bytes` before any byte moves.
#[test]
fn chain_copy_to_bytes_twin_errs_where_the_form_panics() {
  let mut chain = (&b"hello"[..]).chain(&b"world"[..]);
  assert_eq!(
    chain.try_copy_to_bytes(11).unwrap_err(),
    TryCopyToBytesError::NotEnoughBytes(TryGetError {
      requested: 11,
      available: 10,
    })
  );
  assert_eq!(chain.remaining(), 10);
  assert_eq!(
    panic_message(|| {
      let _ = chain.copy_to_bytes(11);
    }),
    "`len` greater than remaining"
  );
  let mut chain = (&b"hello"[..]).chain(&b"world"[..]);
  assert_eq!(chain.try_copy_to_bytes(7).unwrap(), b"hellowo"[..]);
  assert_eq!(chain.try_copy_to_bytes(3).unwrap(), b"rld"[..]);

  let long = [b'x'; 40];
  let mut chain = (&long[..]).chain(&long[..]);
  let result = chain.try_copy_to_bytes(41);
  if cfg!(packvec_atomic) {
    assert_eq!(result.unwrap(), [b'x'; 41][..]);
  } else {
    let error = result.unwrap_err();
    assert!(matches!(error, TryCopyToBytesError::Capacity(_)));
    assert_eq!(chain.remaining(), 80);
    let message = panic_message(|| {
      let _ = chain.copy_to_bytes(41);
    });
    assert!(message.starts_with("copy out of bounds"));
    assert_eq!(chain.remaining(), 80);
  }
}

#[test]
fn long_take() {
  // Tests that get a take with a size greater than the buffer length will not
  // overrun the buffer. Regression test for bytes #138.
  let buf = b"hello world".take(100);
  assert_eq!(11, buf.remaining());
  assert_eq!(b"hello world", buf.chunk());
}

// `bytes`' `take_copy_to_bytes`, on a shared window longer than the inline capacity of `Bytes`.
#[cfg(packvec_atomic)]
#[test]
fn take_copy_to_bytes() {
  let mut abcd = Bytes::from(b"abcd".repeat(10));
  let abcd_ptr = abcd.as_ptr();
  let mut take = (&mut abcd).take(2);
  let a = take.copy_to_bytes(1);
  assert_eq!(a, b"a"[..]);
  // assert `to_bytes` did not allocate
  assert_eq!(abcd_ptr, a.as_ptr());
  assert_eq!(&abcd[..3], b"bcd");
  assert_eq!(abcd.len(), 39);
}

#[test]
#[should_panic]
fn take_copy_to_bytes_panics() {
  let abcd = Bytes::try_copy_from_slice(b"abcd").unwrap();
  abcd.take(2).copy_to_bytes(3);
}

#[test]
fn take_copy_to_bytes_twin_errs_where_the_form_panics() {
  let mut take = Bytes::try_copy_from_slice(b"abcd").unwrap().take(2);
  assert_eq!(
    take.try_copy_to_bytes(3).unwrap_err(),
    TryCopyToBytesError::NotEnoughBytes(TryGetError {
      requested: 3,
      available: 2,
    })
  );
  assert_eq!(take.limit(), 2);
  assert_eq!(take.get_ref().len(), 4);
  assert_eq!(
    panic_message(|| {
      let _ = take.copy_to_bytes(3);
    }),
    "`len` greater than remaining"
  );
  assert_eq!(take.try_copy_to_bytes(2).unwrap(), b"ab"[..]);
  assert_eq!(take.limit(), 0);
  assert_eq!(take.into_inner(), b"cd"[..]);
}

#[test]
#[should_panic = "cnt <= self.limit"]
fn take_advance_past_the_limit_panics() {
  let mut take = (&b"hello world"[..]).take(2);
  take.advance(3);
}

#[cfg(feature = "std")]
#[test]
fn take_chunks_vectored() {
  fn chain() -> impl Buf {
    Bytes::from_static(&[1, 2, 3]).chain(Bytes::from_static(&[4, 5, 6]))
  }

  {
    let mut dst = [IoSlice::new(&[]); 2];
    let take = chain().take(0);
    assert_eq!(take.chunks_vectored(&mut dst), 0);
  }

  {
    let mut dst = [IoSlice::new(&[]); 2];
    let take = chain().take(1);
    assert_eq!(take.chunks_vectored(&mut dst), 1);
    assert_eq!(&*dst[0], &[1]);
  }

  {
    let mut dst = [IoSlice::new(&[]); 2];
    let take = chain().take(3);
    assert_eq!(take.chunks_vectored(&mut dst), 1);
    assert_eq!(&*dst[0], &[1, 2, 3]);
  }

  {
    let mut dst = [IoSlice::new(&[]); 2];
    let take = chain().take(4);
    assert_eq!(take.chunks_vectored(&mut dst), 2);
    assert_eq!(&*dst[0], &[1, 2, 3]);
    assert_eq!(&*dst[1], &[4]);
  }

  {
    let mut dst = [IoSlice::new(&[]); 2];
    let take = chain().take(6);
    assert_eq!(take.chunks_vectored(&mut dst), 2);
    assert_eq!(&*dst[0], &[1, 2, 3]);
    assert_eq!(&*dst[1], &[4, 5, 6]);
  }

  {
    let mut dst = [IoSlice::new(&[]); 2];
    let take = chain().take(7);
    assert_eq!(take.chunks_vectored(&mut dst), 2);
    assert_eq!(&*dst[0], &[1, 2, 3]);
    assert_eq!(&*dst[1], &[4, 5, 6]);
  }
}

// The slices that `Take::chunks_vectored` returns outlive the array it gathers them in: they
// borrow the heap buffers the adapter holds, which are read after the array is gone.
#[cfg(all(feature = "std", packvec_atomic))]
#[test]
fn take_chunks_vectored_borrows_the_buffers() {
  let first = Bytes::from(b"hello ".to_vec());
  let second = Bytes::from(b"world".to_vec());
  let take = first.clone().chain(second.clone()).take(8);
  let mut dst = [IoSlice::new(&[]); 4];
  let n = take.chunks_vectored(&mut dst);
  assert_eq!(n, 2);
  let joined: Vec<u8> = dst[..n]
    .iter()
    .flat_map(|slice| slice.iter().copied())
    .collect();
  assert_eq!(joined, b"hello wo");
  assert_eq!(dst[1].as_ptr(), second.as_ptr());
}

// A buffer of `data` that yields one byte per chunk, and an empty chunk at position 1 while
// `stall` is set, against its contract.
struct Hiccup {
  data: &'static [u8],
  pos: usize,
  stall: bool,
}

impl Buf for Hiccup {
  fn remaining(&self) -> usize {
    self.data.len() - self.pos
  }

  fn chunk(&self) -> &[u8] {
    if self.stall && self.pos == 1 {
      &[]
    } else {
      &self.data[self.pos..usize::min(self.pos + 1, self.data.len())]
    }
  }

  fn advance(&mut self, cnt: usize) {
    assert!(cnt <= self.remaining(), "advance past the end");
    self.pos += cnt;
  }
}

// `Take`'s copy twin refuses past its count with the counts, where the form panics with the
// text of `bytes`, and leaves the limit. Otherwise both forms are the inner buffer's: the twin
// returns the inner twin's error, here from a copy that a buffer breaking its contract stops,
// and the form panics with it.
#[test]
fn take_copy_twin_errs_where_the_form_panics() {
  let mut take = (&b"abcde"[..]).take(3);
  assert_eq!(
    take.try_copy_to_bytes(4),
    Err(TryCopyToBytesError::NotEnoughBytes(TryGetError {
      requested: 4,
      available: 3,
    }))
  );
  assert_eq!(
    panic_message(|| {
      take.copy_to_bytes(4);
    }),
    "`len` greater than remaining"
  );
  assert_eq!(take.limit(), 3);
  assert_eq!(take.try_copy_to_bytes(3).unwrap(), b"abc"[..]);
  assert_eq!(take.limit(), 0);

  let stalled = TryCopyToBytesError::NotEnoughBytes(TryGetError {
    requested: 2,
    available: 4,
  });
  let hiccup = || {
    Hiccup {
      data: b"abcde",
      pos: 0,
      stall: true,
    }
    .take(3)
  };
  assert_eq!(hiccup().try_copy_to_bytes(3), Err(stalled));
  assert_eq!(
    panic_message(|| {
      hiccup().copy_to_bytes(3);
    }),
    "advance out of bounds: the len is 4 but advancing by 2"
  );
}

// A buffer that stops at its end when an advance passes it, as `Buf::advance` allows.
struct Clamping {
  data: &'static [u8],
  pos: usize,
}

impl Buf for Clamping {
  fn remaining(&self) -> usize {
    self.data.len() - self.pos
  }

  fn chunk(&self) -> &[u8] {
    &self.data[self.pos..]
  }

  fn advance(&mut self, cnt: usize) {
    self.pos += usize::min(cnt, self.remaining());
  }
}

// An advance within the limit but past the inner count and chunk is charged what the inner
// buffer had, which is what a buffer that clamps the advance takes. The twin refuses that
// advance and leaves the limit, as the default `try_advance` refuses wherever `advance` may
// panic. An advance past the limit panics, as in `bytes`.
#[test]
fn take_charges_a_clamping_buffer_what_it_took() {
  let mut take = Clamping {
    data: b"abc",
    pos: 0,
  }
  .take(5);
  take.advance(1);
  assert_eq!(take.limit(), 4);
  assert_eq!(take.try_advance(4), Err(OutOfBounds::new(4, 2)));
  assert_eq!(take.limit(), 4);
  assert_eq!(take.get_ref().remaining(), 2);
  take.advance(4);
  assert_eq!(take.limit(), 2);
  assert!(!take.get_ref().has_remaining());
  assert_eq!(
    panic_message(|| take.advance(3)),
    "assertion failed: cnt <= self.limit"
  );
}

// Reads `buf` through `chunk` and `advance` until its chunk is empty, as a reader that trusts
// the chunk does.
fn read_chunks(buf: &mut impl Buf) -> Vec<u8> {
  let mut read = Vec::new();
  loop {
    let chunk = buf.chunk();
    if chunk.is_empty() {
      return read;
    }
    read.extend_from_slice(chunk);
    let n = chunk.len();
    buf.advance(n);
  }
}

// A buffer of `data` whose count is half of what its chunk shows, against its contract.
struct Halved {
  data: &'static [u8],
  pos: usize,
}

impl Buf for Halved {
  fn remaining(&self) -> usize {
    (self.data.len() - self.pos) / 2
  }

  fn chunk(&self) -> &[u8] {
    &self.data[self.pos..]
  }

  fn advance(&mut self, cnt: usize) {
    assert!(cnt <= self.data.len() - self.pos, "advance past the chunk");
    self.pos += cnt;
  }
}

// An advance through bytes that the chunk showed is charged in full, even past the inner count,
// so a reader that trusts the chunk of a buffer whose chunk is longer than its count stops at
// the limit.
#[test]
fn take_charges_an_advance_through_its_chunk_in_full() {
  let mut take = Halved {
    data: b"abcdefgh",
    pos: 0,
  }
  .take(6);
  assert_eq!(read_chunks(&mut take), b"abcdef");
  assert_eq!(take.limit(), 0);
  assert_eq!(take.into_inner().pos, 6);
}

#[test]
fn long_limit() {
  let buf = &mut [0u8; 10];
  let limit = buf.limit(100);
  assert_eq!(10, limit.remaining_mut());
  assert_eq!(&[0u8; 10], &limit.get_ref()[..]);
}

#[test]
fn limit_get_mut() {
  let buf = &mut [0u8; 128];
  let mut limit = buf.limit(10);
  assert_eq!(10, limit.remaining_mut());
  assert_eq!(&mut [0u8; 128], &limit.get_mut()[..]);
}

#[test]
fn limit_set_limit() {
  let buf = &mut [0u8; 128];
  let mut limit = buf.limit(10);
  assert_eq!(10, Limit::limit(&limit));
  limit.set_limit(5);
  assert_eq!(5, Limit::limit(&limit));
}

#[test]
fn limit_chunk_mut() {
  let buf = &mut [0u8; 20];
  let mut limit = buf.limit(10);
  assert_eq!(10, limit.chunk_mut().len());

  let buf = &mut [0u8; 10];
  let mut limit = buf.limit(20);
  assert_eq!(10, limit.chunk_mut().len());
}

// An exhausted `Limit` takes no byte, so it does not ask its buffer for a chunk, which a full
// vector would grow to give.
#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn an_exhausted_limit_does_not_grow_its_buffer() {
  let mut vec = vec![0_u8; 4];
  vec.shrink_to_fit();
  let capacity = vec.capacity();
  assert_eq!(vec.len(), capacity);

  let mut limit = vec.limit(0);
  assert_eq!(limit.remaining_mut(), 0);
  assert_eq!(limit.chunk_mut().len(), 0);
  assert_eq!(limit.into_inner().capacity(), capacity);
}

#[test]
#[should_panic = "advance out of bounds"]
fn limit_advance_mut_panic_1() {
  let buf = &mut [0u8; 10];
  let mut limit = buf.limit(100);
  // SAFETY: The call panics on its bound before it exposes a byte.
  unsafe {
    limit.advance_mut(50);
  }
}

#[test]
#[should_panic = "cnt <= self.limit"]
fn limit_advance_mut_panic_2() {
  let buf = &mut [0u8; 100];
  let mut limit = buf.limit(10);
  // SAFETY: The call panics on its bound before it exposes a byte.
  unsafe {
    limit.advance_mut(50);
  }
}

#[test]
fn limit_advance_mut() {
  let buf = &mut [0u8; 100];
  let mut limit = buf.limit(10);
  // SAFETY: The buffer is initialized.
  unsafe {
    limit.advance_mut(5);
  }
  assert_eq!(5, limit.remaining_mut());
  assert_eq!(5, limit.chunk_mut().len());
}

#[test]
fn limit_into_inner() {
  let mut buf_arr = *b"hello world";
  let buf: &mut [u8] = &mut buf_arr;
  let mut limit = buf.limit(4);
  let mut dst = [0u8; 9];

  // SAFETY: The buffer is initialized.
  unsafe {
    limit.advance_mut(2);
  }

  let buf: &[u8] = limit.into_inner();
  (&mut dst[..]).put(buf);
  assert_eq!(dst, b"llo world"[..]);
}

// A limited buffer writes its chunk into the inner buffer's first bytes, and its twins refuse a
// write past the limit.
#[test]
fn limit_twins_err_past_the_limit() {
  let mut inner = [0u8; 8];
  let mut limit = (&mut inner[..]).limit(3);
  assert_eq!(
    limit.try_put_u32(0x0102_0304),
    Err(packvec::TryPutError {
      requested: 4,
      available: 3,
    })
  );
  limit.chunk_mut()[..2].copy_from_slice(b"ab");
  // SAFETY: The first two bytes of the chunk were just initialized.
  unsafe { limit.advance_mut(2) };
  assert_eq!(limit.try_put_u8(b'c'), Ok(()));
  assert_eq!(limit.remaining_mut(), 0);
  assert_eq!(limit.chunk_mut().len(), 0);
  assert_eq!(&inner[..4], b"abc\0");
}

#[test]
fn iter_len() {
  let buf = Bytes::from_static(b"hello world");
  let iter = IntoIter::new(buf);

  assert_eq!(iter.size_hint(), (11, Some(11)));
  assert_eq!(iter.len(), 11);
}

#[test]
fn empty_iter_len() {
  let buf = Bytes::new();
  let iter = IntoIter::new(buf);

  assert_eq!(iter.size_hint(), (0, Some(0)));
  assert_eq!(iter.len(), 0);
}

#[test]
fn iter_accessors() {
  let mut iter = IntoIter::new(&b"abc"[..]);
  assert_eq!(iter.next(), Some(b'a'));
  assert_eq!(iter.get_ref(), &&b"bc"[..]);
  iter.get_mut().advance(1);
  assert_eq!(iter.next(), Some(b'c'));
  assert_eq!(iter.next(), None);
  assert!(iter.into_inner().is_empty());
}

// A buffer of ones, read from a one-byte chunk: long enough to saturate a `Chain` without holding
// its bytes.
struct Ones(usize);

impl Buf for Ones {
  fn remaining(&self) -> usize {
    self.0
  }

  fn chunk(&self) -> &[u8] {
    if self.0 == 0 { &[] } else { &[1] }
  }

  fn advance(&mut self, cnt: usize) {
    assert!(cnt <= self.0, "advance past the end");
    self.0 -= cnt;
  }
}

#[test]
fn a_saturated_chain_iterates_without_an_upper_bound() {
  let half = usize::MAX / 2 + 1;
  let mut iter = Ones(half).chain(Ones(half)).into_iter();
  assert_eq!(iter.get_ref().remaining(), usize::MAX);
  assert_eq!(iter.size_hint(), (usize::MAX, None));
  assert_eq!(iter.next(), Some(1));
  // `usize::MAX` bytes are left, a count that a saturated one looks the same as.
  assert_eq!(iter.size_hint(), (usize::MAX, None));
  assert_eq!(iter.next(), Some(1));
  assert_eq!(iter.size_hint(), (usize::MAX - 1, Some(usize::MAX - 1)));

  let iter = (&b"ab"[..]).chain(&b"c"[..]).into_iter();
  assert_eq!(iter.size_hint(), (3, Some(3)));
}

#[test]
fn iterators_over_exact_buffers_know_their_length() {
  let mut bytes = Bytes::from_static(b"abc");
  assert_eq!(IntoIter::new(&b"abcd"[..]).len(), 4);
  assert_eq!(IntoIter::new((&b"abcdef"[..]).take(4)).len(), 4);
  assert_eq!(IntoIter::new(&mut bytes).len(), 3);
  assert_eq!(bytes.into_iter().len(), 3);

  let mut buffer = packvec::BytesMut::new();
  buffer.put_slice(b"ab");
  assert_eq!(buffer.into_iter().len(), 2);

  #[cfg(any(feature = "std", feature = "alloc"))]
  {
    assert_eq!(IntoIter::new(Box::new(&b"ab"[..])).len(), 2);
    let deque = std::collections::VecDeque::from([1_u8, 2]);
    assert_eq!(IntoIter::new(deque).len(), 2);
  }
  #[cfg(feature = "std")]
  assert_eq!(IntoIter::new(std::io::Cursor::new(b"abc")).len(), 3);
}

#[cfg(feature = "std")]
mod reader {
  use packvec::Buf;
  use std::io::{BufRead, Read};

  #[test]
  fn read() {
    let buf1 = &b"hello "[..];
    let buf2 = &b"world"[..];
    let buf = Buf::chain(buf1, buf2); // Disambiguate with Read::chain
    let mut buffer = Vec::new();
    buf.reader().read_to_end(&mut buffer).unwrap();
    assert_eq!(b"hello world", &buffer[..]);
  }

  #[test]
  fn buf_read() {
    let buf1 = &b"hell"[..];
    let buf2 = &b"o\nworld"[..];
    let mut reader = Buf::chain(buf1, buf2).reader();
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    assert_eq!("hello\n", &line);
    line.clear();
    reader.read_line(&mut line).unwrap();
    assert_eq!("world", &line);
  }

  #[test]
  fn get_mut() {
    let buf = &b"hello world"[..];
    let mut reader = buf.reader();
    let buf_mut = reader.get_mut();
    assert_eq!(11, buf_mut.remaining());
    assert_eq!(b"hello world", buf_mut);
  }
}

#[cfg(feature = "std")]
mod writer {
  use packvec::{BufMut, BytesMut, buf::UninitSlice};
  use std::io::{self, Write};

  // A buffer that reports one byte of room at a time, less than it takes, as `remaining_mut`
  // may.
  struct OneAtATime<'a>(&'a mut [u8]);

  // SAFETY: The chunk is the first byte of the slice while it has one, which the buffer owns and
  // lends out exclusively, so it is empty exactly when `remaining_mut` is zero. `advance_mut`
  // checks `cnt` against the chunk, and then moves the slice past its first `cnt` bytes.
  unsafe impl BufMut for OneAtATime<'_> {
    fn remaining_mut(&self) -> usize {
      usize::min(self.0.len(), 1)
    }

    unsafe fn advance_mut(&mut self, cnt: usize) {
      assert!(cnt <= self.remaining_mut(), "advance past the chunk");
      let rest = core::mem::take(&mut self.0);
      self.0 = &mut rest[cnt..];
    }

    fn chunk_mut(&mut self) -> &mut UninitSlice {
      let len = usize::min(self.0.len(), 1);
      UninitSlice::new(&mut self.0[..len])
    }
  }

  // `write_all` calls `write` until every byte is written, so a buffer that reports one byte of
  // room at a time takes a whole record, and `WriteZero` comes only when it is full.
  #[test]
  fn write_all_takes_room_one_byte_at_a_time() {
    let mut dst = [0; 4];
    let mut writer = OneAtATime(&mut dst[..]).writer();
    writer.write_all(b"ab").unwrap();
    writer.write_all(b"cd").unwrap();
    let err = writer.write_all(b"e").unwrap_err();
    assert_eq!(io::ErrorKind::WriteZero, err.kind());
    assert_eq!(&dst, b"abcd");
  }

  #[test]
  fn write() {
    let mut writer = vec![].writer();
    assert_eq!(5, writer.write(b"hello").unwrap());
    assert_eq!(6, writer.write(b" world").unwrap());
    writer.flush().unwrap();
    assert_eq!(b"hello world", &writer.into_inner()[..]);
  }

  #[test]
  fn write_partial() {
    let mut dst = [0; 8];
    let mut writer = (&mut dst[..]).writer();
    assert_eq!(5, writer.write(b"hello").unwrap());
    assert_eq!(3, writer.write(b" world").unwrap());
    assert_eq!(0, writer.write(b"!").unwrap());
    assert_eq!(b"hello wo", &dst);
  }

  #[test]
  fn write_all() {
    let mut writer = BytesMut::new().writer();
    writer.write_all(b"hello").unwrap();
    writer.write_all(b"").unwrap();
    writer.write_all(b" world").unwrap();
    assert_eq!(b"hello world", &writer.into_inner()[..]);
  }

  #[test]
  fn write_all_exact_fit() {
    let mut dst = [0; 5];
    let mut writer = (&mut dst[..]).writer();
    writer.write_all(b"hello").unwrap();
    assert_eq!(0, writer.get_ref().remaining_mut());
    assert_eq!(b"hello", &dst);
  }

  #[test]
  fn write_all_write_zero() {
    let mut dst = [0; 8];
    let mut writer = (&mut dst[..]).writer();
    writer.write_all(b"hello").unwrap();

    // Writes what still fits before failing, like the default impl.
    let err = writer.write_all(b" world").unwrap_err();
    assert_eq!(io::ErrorKind::WriteZero, err.kind());
    assert_eq!(0, writer.get_ref().remaining_mut());
    assert_eq!(b"hello wo", &dst);
  }

  #[test]
  fn write_all_limit() {
    let mut writer = BytesMut::new().limit(8).writer();
    writer.write_all(b"hello").unwrap();

    let err = writer.write_all(b" world").unwrap_err();
    assert_eq!(io::ErrorKind::WriteZero, err.kind());
    assert_eq!(b"hello wo", &writer.into_inner().into_inner()[..]);

    let mut writer = BytesMut::new().limit(0).writer();
    writer.write_all(b"").unwrap();
    assert!(writer.write_all(b"a").is_err());
  }
}
