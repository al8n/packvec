//! `BufMut` and `UninitSlice`: the tests of `bytes` 1.12.2 (`tests/test_buf_mut.rs`) with the
//! imports changed, then the contract of `BufMut` on `VecMut`, the `try_*` twins against the
//! panicking forms, and the surface of `UninitSlice`.

use core::mem::MaybeUninit;
#[cfg(any(feature = "std", feature = "alloc"))]
use packvec::BytesMut;
#[cfg(packvec_atomic)]
use packvec::{AssocInlineSize, BytesN, WritableSize};
use packvec::{
  Buf, BufMut, BytesMutN, InlineSize, InvalidIntegerLength, TryPutError, TryPutIntegerCheckedError,
  TryPutIntegerError, VecMut, buf::UninitSlice,
};
use std::panic::{AssertUnwindSafe, catch_unwind};

// The message of the panic that `operation` raises.
fn panic_message(operation: impl FnOnce()) -> String {
  let payload = catch_unwind(AssertUnwindSafe(operation)).expect_err("the operation panics");
  match payload.downcast::<&str>() {
    Ok(message) => (*message).to_owned(),
    Err(payload) => *payload.downcast::<String>().expect("a text panic payload"),
  }
}

// The one-word budget: a buffer that never grows, with every feature set.
type Tiny = BytesMutN<{ size_of::<usize>() }>;

// A machine word: the budgets whose class depends on the target's width are written in words.
#[cfg(packvec_atomic)]
const WORD: usize = size_of::<usize>();

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn test_vec_as_mut_buf() {
  let mut buf = Vec::with_capacity(64);

  assert_eq!(buf.remaining_mut(), isize::MAX as usize);

  assert!(buf.chunk_mut().len() >= 64);

  buf.put(&b"zomg"[..]);

  assert_eq!(&buf, b"zomg");

  assert_eq!(buf.remaining_mut(), isize::MAX as usize - 4);
  assert_eq!(buf.capacity(), 64);

  for _ in 0..16 {
    buf.put(&b"zomg"[..]);
  }

  assert_eq!(buf.len(), 68);
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn test_vec_put_bytes() {
  let mut buf = vec![17_u8];
  buf.put_bytes(19, 2);
  assert_eq!([17, 19, 19], &buf[..]);
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn test_put_u8() {
  let mut buf = Vec::with_capacity(8);
  buf.put_u8(33);
  assert_eq!(b"\x21", &buf[..]);
}

#[test]
fn test_put_i8_negative() {
  #[cfg(any(feature = "std", feature = "alloc"))]
  {
    let mut vec = Vec::new();
    vec.put_i8(-1);
    vec.put_i8(i8::MIN);
    assert_eq!(b"\xff\x80", &vec[..]);
  }

  let mut buf = BytesMutN::<24>::new();
  buf.put_i8(-1);
  buf.put_i8(i8::MIN);
  assert_eq!(b"\xff\x80", &buf[..]);
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn test_put_u8_grow_from_empty() {
  let expected: Vec<u8> = (0..=255).collect();

  let mut vec = Vec::new();
  let mut buf = BytesMut::new();
  assert_eq!(buf.capacity(), BytesMut::INLINE_CAPACITY);
  for &n in &expected {
    vec.put_u8(n);
    buf.put_u8(n);
  }
  assert_eq!(expected, vec);
  assert_eq!(buf, expected);
}

// The front half has no spare capacity after `split_to`, so writing to it must make room rather
// than clobber the back half. A buffer that can grow reclaims or reallocates.
#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn test_bytes_mut_put_u8_after_split() {
  let mut back = BytesMut::from(&b"abcdef"[..]);
  let mut front = back.split_to(3);
  assert_eq!(front.capacity(), 3);
  front.put_u8(b'X');
  back.put_u8(b'Y');
  assert_eq!(b"abcX", &front[..]);
  assert_eq!(b"defY", &back[..]);

  // `split` leaves the spare capacity with the now-empty original, so these write in place. An
  // empty inline window has no address of its own, so the pointer is read once it holds a byte.
  let mut buf = BytesMut::with_capacity(8);
  buf.put_slice(b"abc");
  let front = buf.split();
  assert!(buf.capacity() > 0);
  buf.put_u8(b'Z');
  let ptr = buf.as_ptr();
  buf.put_u8(b'W');
  assert_eq!(ptr, buf.as_ptr());
  assert_eq!(b"abc", &front[..]);
  assert_eq!(b"ZW", &buf[..]);
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn test_put_u16() {
  let mut buf = Vec::with_capacity(8);
  buf.put_u16(8532);
  assert_eq!(b"\x21\x54", &buf[..]);

  buf.clear();
  buf.put_u16_le(8532);
  assert_eq!(b"\x54\x21", &buf[..]);
}

#[test]
fn test_put_int() {
  let mut buf = BytesMutN::<24>::with_capacity(8);
  buf.put_int(0x1020304050607080, 3);
  assert_eq!(b"\x60\x70\x80", &buf[..]);
}

#[test]
#[should_panic]
fn test_put_int_nbytes_overflow() {
  let mut buf = BytesMutN::<24>::with_capacity(8);
  buf.put_int(0x1020304050607080, 9);
}

#[test]
fn test_put_int_le() {
  let mut buf = BytesMutN::<24>::with_capacity(8);
  buf.put_int_le(0x1020304050607080, 3);
  assert_eq!(b"\x80\x70\x60", &buf[..]);
}

#[test]
#[should_panic]
fn test_put_int_le_nbytes_overflow() {
  let mut buf = BytesMutN::<24>::with_capacity(8);
  buf.put_int_le(0x1020304050607080, 9);
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
#[should_panic(expected = "advance out of bounds: the len is 8 but advancing by 12")]
fn test_vec_advance_mut() {
  // Verify fix for bytes #354
  let mut buf = Vec::with_capacity(8);
  // SAFETY: The call panics on its bound before it exposes a byte.
  unsafe {
    buf.advance_mut(12);
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn test_clone() {
  use core::fmt::Write;

  let mut buf = BytesMut::with_capacity(100);
  buf.write_str("this is a test").unwrap();
  let buf2 = buf.clone();

  buf.write_str(" of our emergency broadcast system").unwrap();
  assert!(buf != buf2);
}

fn do_test_slice_small<T: ?Sized>(make: impl Fn(&mut [u8]) -> &mut T)
where
  for<'r> &'r mut T: BufMut,
{
  let mut buf = [b'X'; 8];

  let mut slice = make(&mut buf[..]);
  slice.put_bytes(b'A', 2);
  slice.put_u8(b'B');
  slice.put_slice(b"BCC");
  assert_eq!(2, slice.remaining_mut());
  assert_eq!(b"AABBCCXX", &buf[..]);

  let mut slice = make(&mut buf[..]);
  slice.put_u32(0x61626364);
  assert_eq!(4, slice.remaining_mut());
  assert_eq!(b"abcdCCXX", &buf[..]);

  let mut slice = make(&mut buf[..]);
  slice.put_u32_le(0x30313233);
  assert_eq!(4, slice.remaining_mut());
  assert_eq!(b"3210CCXX", &buf[..]);
}

fn do_test_slice_large<T: ?Sized>(make: impl Fn(&mut [u8]) -> &mut T)
where
  for<'r> &'r mut T: BufMut,
{
  const LEN: usize = if cfg!(miri) { 24 } else { 100 };
  const FILL: [u8; LEN] = [b'Y'; LEN];

  let test = |fill: &dyn Fn(&mut &mut T, usize)| {
    for buf_len in 0..LEN {
      let mut buf = [b'X'; LEN];
      for fill_len in 0..=buf_len {
        let mut slice = make(&mut buf[..buf_len]);
        fill(&mut slice, fill_len);
        assert_eq!(buf_len - fill_len, slice.remaining_mut());
        let (head, tail) = buf.split_at(fill_len);
        assert_eq!(&FILL[..fill_len], head);
        assert!(tail.iter().all(|b| *b == b'X'));
      }
    }
  };

  test(&|slice, fill_len| slice.put_slice(&FILL[..fill_len]));
  test(&|slice, fill_len| slice.put_bytes(FILL[0], fill_len));
}

fn do_test_slice_put_slice_panics<T: ?Sized>(make: impl Fn(&mut [u8]) -> &mut T)
where
  for<'r> &'r mut T: BufMut,
{
  let mut buf = [b'X'; 4];
  let mut slice = make(&mut buf[..]);
  slice.put_slice(b"12345");
}

fn do_test_slice_put_bytes_panics<T: ?Sized>(make: impl Fn(&mut [u8]) -> &mut T)
where
  for<'r> &'r mut T: BufMut,
{
  let mut buf = [b'X'; 4];
  let mut slice = make(&mut buf[..]);
  slice.put_bytes(b'1', 5);
}

#[test]
fn test_slice_buf_mut_small() {
  do_test_slice_small(|x| x);
}

#[test]
fn test_slice_buf_mut_large() {
  do_test_slice_large(|x| x);
}

#[test]
#[should_panic]
fn test_slice_buf_mut_put_slice_overflow() {
  do_test_slice_put_slice_panics(|x| x);
}

#[test]
#[should_panic]
fn test_slice_buf_mut_put_bytes_overflow() {
  do_test_slice_put_bytes_panics(|x| x);
}

fn make_maybe_uninit_slice(slice: &mut [u8]) -> &mut [MaybeUninit<u8>] {
  // SAFETY: [u8] has the same layout as [MaybeUninit<u8>], and the `BufMut` impl writes only
  // initialized bytes through it.
  unsafe { &mut *(slice as *mut [u8] as *mut [MaybeUninit<u8>]) }
}

#[test]
fn test_maybe_uninit_buf_mut_small() {
  do_test_slice_small(make_maybe_uninit_slice);
}

#[test]
fn test_maybe_uninit_buf_mut_large() {
  do_test_slice_large(make_maybe_uninit_slice);
}

#[test]
#[should_panic]
fn test_maybe_uninit_buf_mut_put_slice_overflow() {
  do_test_slice_put_slice_panics(make_maybe_uninit_slice);
}

#[test]
#[should_panic]
fn test_maybe_uninit_buf_mut_put_bytes_overflow() {
  do_test_slice_put_bytes_panics(make_maybe_uninit_slice);
}

#[allow(unused_allocation)] // This is intentional.
#[test]
fn test_deref_bufmut_forwards() {
  struct Special;

  // SAFETY: Only the specialized methods are called; the required ones never return.
  unsafe impl BufMut for Special {
    fn remaining_mut(&self) -> usize {
      unreachable!("remaining_mut");
    }

    fn chunk_mut(&mut self) -> &mut UninitSlice {
      unreachable!("chunk_mut");
    }

    unsafe fn advance_mut(&mut self, _: usize) {
      unreachable!("advance");
    }

    fn put_u8(&mut self, _: u8) {
      // specialized!
    }

    fn try_put_u8(&mut self, _: u8) -> Result<(), TryPutError> {
      // specialized!
      Ok(())
    }
  }

  // these should all use the specialized method
  Special.put_u8(b'x');
  (&mut Special as &mut dyn BufMut).put_u8(b'x');
  assert_eq!((&mut Special as &mut dyn BufMut).try_put_u8(b'x'), Ok(()));
  #[cfg(any(feature = "std", feature = "alloc"))]
  {
    (Box::new(Special) as Box<dyn BufMut>).put_u8(b'x');
    Box::new(Special).put_u8(b'x');
    assert_eq!(Box::new(Special).try_put_u8(b'x'), Ok(()));
  }
}

/// Test if with zero capacity BytesMut does not infinitely recurse in put from Buf
#[test]
fn test_bytes_mut_reuse() {
  let mut buf = BytesMutN::<0>::empty();
  buf.put(&[] as &[u8]);
  let mut buf = BytesMutN::<24>::new();
  buf.put(&[1u8, 2, 3] as &[u8]);
  assert_eq!(buf, [1, 2, 3]);
}

/// Test `BytesMut::put` reuses allocation of `Bytes`.
///
/// The frame here is longer than the inline capacity of a `BytesMut`, which copies a shorter
/// one inline instead, where `bytes` takes a frame of one byte.
#[cfg(packvec_atomic)]
#[test]
fn bytes_mut_put_bytes_specialization() {
  let mut vec: Vec<u8> = Vec::with_capacity(1234);
  vec.resize(BytesMut::INLINE_CAPACITY + 1, 10);
  let capacity = vec.capacity();
  assert!(capacity >= 1234);

  // Make `Bytes` backed by `Vec`.
  let bytes = packvec::Bytes::from(vec);
  let mut bytes_mut = BytesMut::new();
  bytes_mut.put(bytes);

  // Check contents is correct.
  assert_eq!(bytes_mut.len(), BytesMut::INLINE_CAPACITY + 1);
  assert!(bytes_mut.iter().all(|&byte| byte == 10));
  // If allocation is reused, capacity should be equal to original vec capacity.
  assert_eq!(bytes_mut.capacity(), capacity);

  // A frame that fits inline is copied there.
  let mut vec: Vec<u8> = Vec::with_capacity(1234);
  vec.push(10);
  let mut bytes_mut = BytesMut::new();
  bytes_mut.put(packvec::Bytes::from(vec));
  assert_eq!(&[10], bytes_mut.as_slice());
  assert_eq!(bytes_mut.capacity(), BytesMut::INLINE_CAPACITY);
}

// `put` takes the storage of a frame only when the buffer is empty and inline, and the frame is
// longer than its inline capacity and can be handed over: a `Bytes` that owns its window alone,
// or a heap-backed `BytesMut`, directly or through `Take`, `&mut` or `Box`. A shared or static
// frame, a buffer with elements, and a source that cannot hand its storage over copy the bytes.
// `put_takes_over_frames_from_and_into_every_budget` covers the other budgets.
#[cfg(packvec_atomic)]
#[test]
fn put_takes_over_the_storage_that_a_source_can_hand_over() {
  static BODY: [u8; 100] = [7; 100];

  let mut source = BytesMut::with_capacity(200);
  source.put_slice(&BODY);
  let ptr = source.as_ptr();
  let mut buffer = BytesMut::new();
  buffer.put(&mut source);
  assert_eq!(buffer.as_ptr(), ptr);
  assert_eq!(buffer.as_slice(), &BODY[..]);
  assert!(source.is_empty());
  assert_eq!(source.capacity(), 100);

  let mut source = BytesMut::with_capacity(200);
  source.put_slice(&BODY);
  let ptr = source.as_ptr();
  let mut buffer = BytesMut::new();
  buffer.put(Box::new(source).take(60));
  assert_eq!(buffer.as_ptr(), ptr);
  assert_eq!(buffer.as_slice(), &BODY[..60]);

  let frame = packvec::Bytes::from(BODY.to_vec());
  let ptr = frame.as_ptr();
  let mut buffer = BytesMut::new();
  buffer.put(frame.take(100));
  assert_eq!(buffer.as_ptr(), ptr);

  // Part of a frame would share its storage with the rest, so it is copied.
  let frame = packvec::Bytes::from(BODY.to_vec());
  let ptr = frame.as_ptr();
  let mut buffer = BytesMut::new();
  buffer.put(frame.take(60));
  assert_ne!(buffer.as_ptr(), ptr);
  assert_eq!(buffer.as_slice(), &BODY[..60]);

  let mut buffer = BytesMut::new();
  buffer.put(&BODY[..]);
  assert_ne!(buffer.as_ptr(), BODY.as_ptr());
  assert_eq!(buffer.as_slice(), &BODY[..]);
}

// A shared or static frame, a buffer with elements and a two-word buffer copy the bytes.
#[cfg(packvec_atomic)]
#[test]
fn put_copies_a_frame_it_cannot_adopt() {
  static BODY: [u8; 100] = [7; 100];

  let frame = packvec::Bytes::from(BODY.to_vec());
  let mut buffer = BytesMut::new();
  buffer.put(frame.clone());
  assert_eq!(buffer.as_slice(), &BODY[..]);
  assert_ne!(buffer.as_ptr(), frame.as_ptr());

  let ptr = frame.as_ptr();
  let mut buffer = BytesMut::new();
  buffer.put(frame);
  assert_eq!(buffer.as_ptr(), ptr);
  assert_eq!(buffer.as_slice(), &BODY[..]);

  let mut buffer = BytesMut::new();
  buffer.put(packvec::Bytes::from_static(&BODY));
  assert_eq!(buffer.as_slice(), &BODY[..]);
  assert_ne!(buffer.as_ptr(), BODY.as_ptr());

  let mut buffer = BytesMut::new();
  buffer.put_u8(1);
  buffer.put(packvec::Bytes::from(BODY.to_vec()));
  assert_eq!(buffer.len(), 101);
  assert_eq!(buffer[0], 1);
  assert_eq!(&buffer[1..], &BODY[..]);

  let frame = packvec::Bytes::from(BODY.to_vec());
  let ptr = frame.as_ptr();
  let mut buffer = BytesMutN::<{ 2 * WORD }>::new();
  buffer.put(frame);
  assert_eq!(buffer.as_slice(), &BODY[..]);
  assert_ne!(buffer.as_ptr(), ptr);
}

// The frames of the hand-over tests: longer than any buffer below holds inline.
#[cfg(packvec_atomic)]
const FRAME_LEN: usize = 200;

// A counting frame of `FRAME_LEN` bytes, in an exact-capacity vector or with room for as many
// again.
#[cfg(packvec_atomic)]
fn counting_frame(spare: bool) -> Vec<u8> {
  let mut values = Vec::with_capacity(if spare { 2 * FRAME_LEN } else { FRAME_LEN });
  values.extend((0..FRAME_LEN).map(|i| i as u8));
  values
}

// Whether an empty inline buffer at `budget` takes a frame over, with shared ownership, and a heap
// buffer at `budget` hands one over: the default budget and every budget of three words or more,
// the zero budget included, and never a buffer of one or two words.
#[cfg(packvec_atomic)]
fn shares_frames(budget: usize) -> bool {
  budget == 0 || budget >= 3 * WORD
}

// Puts `source` into a new buffer at budget `D`, checks the frame's bytes there, and returns
// whether the buffer took the frame's storage over, which starts at `ptr`.
#[cfg(packvec_atomic)]
fn put_frame<const D: usize, T: Buf>(source: T, ptr: *const u8) -> bool
where
  [u8; D]: AssocInlineSize,
  <[u8; D] as AssocInlineSize>::Size: WritableSize<u8>,
{
  let mut buffer = BytesMutN::<D>::new();
  buffer.put(source);
  assert!(buffer.iter().copied().eq((0..FRAME_LEN).map(|i| i as u8)));
  buffer.as_ptr() == ptr
}

// `put` of the frame of `make`'s source into a new buffer at budget `D`, directly and through
// `take`, `&mut`, `Box` and `&mut dyn Buf`: each way takes the storage over exactly when
// `expected`, and leaves the source empty.
#[cfg(packvec_atomic)]
fn put_each_way<const D: usize, B: Buf + Default>(make: impl Fn() -> (B, *const u8), expected: bool)
where
  [u8; D]: AssocInlineSize,
  <[u8; D] as AssocInlineSize>::Size: WritableSize<u8>,
{
  for way in 0..5 {
    let (mut source, ptr) = make();
    let taken = match way {
      0 => put_frame::<D, _>(core::mem::take(&mut source), ptr),
      1 => put_frame::<D, _>(Buf::take(&mut source, FRAME_LEN), ptr),
      2 => put_frame::<D, _>(&mut source, ptr),
      3 => put_frame::<D, _>(Box::new(&mut source), ptr),
      _ => put_frame::<D, _>(&mut source as &mut dyn Buf, ptr),
    };
    assert_eq!(taken, expected, "way {way}");
    assert_eq!(source.remaining(), 0);
  }
}

// With shared ownership, `put` takes the storage of a frame over from a byte `Vec` of any budget
// that owns its window alone, and from a heap byte `VecMut` of the default budget or of three
// words or more, into an empty inline buffer of the default budget or of three words or more. A
// two-word buffer copies, as a source and as a destination, and a one-word buffer holds no such
// frame at all.
#[cfg(packvec_atomic)]
#[test]
fn put_takes_over_frames_from_and_into_every_budget() {
  fn vector<const N: usize, const D: usize>()
  where
    [u8; N]: AssocInlineSize,
    [u8; D]: AssocInlineSize,
    <[u8; D] as AssocInlineSize>::Size: WritableSize<u8>,
  {
    put_each_way::<D, _>(
      || {
        let values = counting_frame(false);
        let ptr = values.as_ptr();
        (BytesN::<N>::try_from_vec(values).unwrap(), ptr)
      },
      shares_frames(D),
    );
  }

  fn buffer<const N: usize, const D: usize>()
  where
    [u8; N]: AssocInlineSize,
    <[u8; N] as AssocInlineSize>::Size: WritableSize<u8>,
    [u8; D]: AssocInlineSize,
    <[u8; D] as AssocInlineSize>::Size: WritableSize<u8>,
  {
    put_each_way::<D, _>(
      || {
        let values = counting_frame(true);
        let ptr = values.as_ptr();
        (BytesMutN::<N>::try_from_vec(values).unwrap(), ptr)
      },
      shares_frames(N) && shares_frames(D),
    );
  }

  macro_rules! into_each {
    ($source:ident, $n:tt) => {{
      $source::<$n, { 4 * WORD }>();
      $source::<$n, { 2 * WORD }>();
      $source::<$n, { 3 * WORD }>();
      $source::<$n, 0>();
      $source::<$n, 40>();
      $source::<$n, 136>();
    }};
  }

  into_each!(vector, { 4 * WORD });
  into_each!(vector, { 2 * WORD });
  into_each!(vector, { 3 * WORD });
  into_each!(vector, 0);
  into_each!(vector, 40);
  into_each!(buffer, { 4 * WORD });
  into_each!(buffer, { 2 * WORD });
  into_each!(buffer, { 3 * WORD });
  into_each!(buffer, 0);
  into_each!(buffer, 40);

  let mut frame = packvec::Bytes::from(counting_frame(false));
  assert!(Tiny::new().try_put(&mut frame).is_err());
  assert_eq!(frame.len(), FRAME_LEN);
  let mut frame = BytesMut::from(&counting_frame(false)[..]);
  assert!(Tiny::new().try_put(&mut frame).is_err());
  assert_eq!(frame.len(), FRAME_LEN);
}

// The default budget's own inline `Bytes` hands its window over to a buffer that holds less inline
// than it does, and the buffer copies the frame's bytes from the carrier.
#[cfg(packvec_atomic)]
#[test]
fn put_copies_an_inline_frame_through_the_carrier() {
  fn check<const D: usize>()
  where
    [u8; D]: AssocInlineSize,
    <[u8; D] as AssocInlineSize>::Size: WritableSize<u8>,
  {
    let bytes: Vec<u8> = (0..packvec::Bytes::INLINE_CAPACITY)
      .map(|i| i as u8)
      .collect();
    let mut source = packvec::Bytes::try_inline_from_slice(&bytes).unwrap();
    let mut buffer = BytesMutN::<D>::new();
    assert!(BytesMutN::<D>::INLINE_CAPACITY < bytes.len());
    buffer.put(&mut source);
    assert_eq!(buffer.as_slice(), &bytes[..]);
    assert!(source.is_empty());
  }
  check::<0>();
  check::<{ 3 * WORD }>();
}

// A source of `len` bytes counting from zero whose hook does with the carrier what `hand` says, as
// a foreign `__move_into` can. It counts the hook's calls, and keeps where the frame it handed
// over lies.
#[cfg(packvec_atomic)]
struct Rogue {
  bytes: Vec<u8>,
  read: usize,
  hand: Hand,
  calls: usize,
  handed: *const u8,
}

#[cfg(packvec_atomic)]
impl Rogue {
  fn new(len: usize, hand: Hand) -> Self {
    Self {
      bytes: (0..len).map(|i| i as u8).collect(),
      read: 0,
      hand,
      calls: 0,
      handed: core::ptr::null(),
    }
  }
}

// The carrier a hook fills: a buffer whose storage is inline, or a heap buffer on a vector of its
// own.
#[cfg(packvec_atomic)]
#[derive(Clone, Copy, Debug)]
enum Form {
  Inline,
  Heap,
}

// What a hook does, one variant for each row of the outcomes that `put` checks (`take_frame` in
// src/buf/handle.rs).
#[cfg(packvec_atomic)]
#[derive(Clone, Copy, Debug)]
enum Hand {
  // Row 1: returns `true` with the frame in that form, and advances past it, as the hook's
  // contract says.
  Exact(Form),
  // Row 2: returns `true` with the frame and one more byte, or the frame but its last byte, and
  // advances past the frame; or returns `true` with the frame on the heap and does not advance.
  Longer(Form),
  Shorter(Form),
  Stuck,
  // Row 3: returns `false`, after writing the frame into the carrier where `write` is set.
  Decline { write: bool },
  // Row 4: returns `false` after advancing one byte, and after writing the carrier where `write`
  // is set.
  DeclineAfterAdvance { write: bool },
  // Row 5: panics, after writing the carrier and advancing one byte where those are set.
  Panic { write: bool, advance: bool },
}

// `bytes` in a carrier of `form`.
#[cfg(packvec_atomic)]
fn carrier(bytes: &[u8], form: Form) -> BytesMut {
  match form {
    Form::Inline => BytesMut::try_inline_from_slice(bytes).unwrap(),
    Form::Heap => BytesMut::try_from_vec(bytes.to_vec()).unwrap(),
  }
}

#[cfg(packvec_atomic)]
impl Buf for Rogue {
  fn remaining(&self) -> usize {
    self.bytes.len() - self.read
  }

  fn chunk(&self) -> &[u8] {
    &self.bytes[self.read..]
  }

  fn advance(&mut self, cnt: usize) {
    assert!(cnt <= self.remaining());
    self.read += cnt;
  }

  fn __move_into(&mut self, dst: &mut BytesMut, len: usize) -> bool {
    self.calls += 1;
    let frame = &self.bytes[self.read..self.read + len];
    let handed = match self.hand {
      Hand::Exact(form) => carrier(frame, form),
      Hand::Longer(form) => carrier(&[frame, &[0xff_u8][..]].concat(), form),
      Hand::Shorter(form) => carrier(&frame[..len - 1], form),
      Hand::Stuck => {
        *dst = carrier(frame, Form::Heap);
        return true;
      }
      Hand::Decline { write } => {
        if write {
          *dst = carrier(frame, Form::Heap);
        }
        return false;
      }
      Hand::DeclineAfterAdvance { write } => {
        if write {
          *dst = carrier(frame, Form::Heap);
        }
        self.read += 1;
        return false;
      }
      Hand::Panic { write, advance } => {
        if write {
          *dst = carrier(frame, Form::Heap);
        }
        if advance {
          self.read += 1;
        }
        panic!("the hook panics");
      }
    };
    self.handed = handed.as_ptr();
    *dst = handed;
    self.read += len;
    true
  }
}

// Whether an empty buffer of `D` bytes asks a source's hook for a frame of `len` bytes: with
// shared ownership, at the default budget or three words or more, for a frame longer than it
// holds inline. A buffer that does not ask copies from the source, whatever its hook would do.
#[cfg(packvec_atomic)]
fn asks<const D: usize>(len: usize) -> bool
where
  [u8; D]: AssocInlineSize,
  <[u8; D] as AssocInlineSize>::Size: WritableSize<u8>,
{
  shares_frames(D) && len > BytesMutN::<D>::INLINE_CAPACITY
}

// Runs `check` into the default budget, the two-word one, and the budgets that take frames over.
#[cfg(packvec_atomic)]
macro_rules! into_every_destination {
  ($check:ident) => {{
    $check::<{ 4 * WORD }>();
    $check::<{ 2 * WORD }>();
    $check::<0>();
    $check::<{ 3 * WORD }>();
    $check::<40>();
  }};
}

// `try_put` of a source of `len` bytes whose hook breaks its contract as `hand` says: a buffer
// that asks the hook returns an error, before any byte is copied, and is left empty with the room
// it had, and `put` panics; a buffer that does not ask copies the source. Returns the source.
#[cfg(packvec_atomic)]
fn refused_or_copied<const D: usize>(len: usize, hand: Hand) -> Rogue
where
  [u8; D]: AssocInlineSize,
  <[u8; D] as AssocInlineSize>::Size: WritableSize<u8>,
{
  let asked = asks::<D>(len);
  let mut source = Rogue::new(len, hand);
  let mut buffer = BytesMutN::<D>::new();
  let room = buffer.capacity();
  let put = buffer.try_put(&mut source);
  assert_eq!(source.calls, usize::from(asked), "{hand:?} {len}");
  if asked {
    assert!(put.is_err(), "{hand:?} {len}");
    assert!(buffer.is_empty());
    assert_eq!(buffer.capacity(), room);
    let mut buffer = BytesMutN::<D>::new();
    let caught = catch_unwind(AssertUnwindSafe(|| buffer.put(Rogue::new(len, hand))));
    assert!(caught.is_err());
  } else {
    put.unwrap();
    assert!(buffer.iter().copied().eq((0..len).map(|i| i as u8)));
  }
  source
}

// Row 1: a hook that keeps its contract hands a short or a long frame over, in an inline or a heap
// carrier. A buffer that asks takes a heap carrier over as it is and copies an inline one.
#[cfg(packvec_atomic)]
#[test]
fn put_takes_a_frame_of_the_requested_length_from_a_hook() {
  fn check<const D: usize>()
  where
    [u8; D]: AssocInlineSize,
    <[u8; D] as AssocInlineSize>::Size: WritableSize<u8>,
  {
    let short = BytesMut::INLINE_CAPACITY - 1;
    for (len, form) in [
      (short, Form::Inline),
      (short, Form::Heap),
      (FRAME_LEN, Form::Heap),
    ] {
      let asked = asks::<D>(len);
      let mut source = Rogue::new(len, Hand::Exact(form));
      let mut buffer = BytesMutN::<D>::new();
      buffer.try_put(&mut source).unwrap();
      assert!(
        buffer.iter().copied().eq((0..len).map(|i| i as u8)),
        "{form:?} {len}"
      );
      assert_eq!(source.remaining(), 0);
      assert_eq!(source.calls, usize::from(asked));
      if asked && matches!(form, Form::Heap) {
        assert_eq!(buffer.as_ptr(), source.handed);
      }
    }
  }
  into_every_destination!(check);
}

// Row 2: a hook that returns `true` with another length, in either carrier, or without its count
// falling, is refused: the carrier is dropped with the frame, and nothing is copied from a source
// that has given bytes away.
#[cfg(packvec_atomic)]
#[test]
fn put_refuses_a_hook_that_hands_over_another_length() {
  fn check<const D: usize>()
  where
    [u8; D]: AssocInlineSize,
    <[u8; D] as AssocInlineSize>::Size: WritableSize<u8>,
  {
    let short = BytesMut::INLINE_CAPACITY - 1;
    for (len, hand) in [
      (short, Hand::Longer(Form::Inline)),
      (short, Hand::Shorter(Form::Inline)),
      (short, Hand::Longer(Form::Heap)),
      (short, Hand::Shorter(Form::Heap)),
      (short, Hand::Stuck),
      (FRAME_LEN, Hand::Longer(Form::Heap)),
      (FRAME_LEN, Hand::Shorter(Form::Heap)),
      (FRAME_LEN, Hand::Stuck),
    ] {
      refused_or_copied::<D>(len, hand);
    }
  }
  into_every_destination!(check);
}

// Row 3: a hook that returns `false` and leaves its source as it was, after writing the carrier or
// not, has the frame copied once.
#[cfg(packvec_atomic)]
#[test]
fn put_copies_from_a_hook_that_declines() {
  fn check<const D: usize>()
  where
    [u8; D]: AssocInlineSize,
    <[u8; D] as AssocInlineSize>::Size: WritableSize<u8>,
  {
    for write in [false, true] {
      let mut source = Rogue::new(FRAME_LEN, Hand::Decline { write });
      let mut buffer = BytesMutN::<D>::new();
      buffer.try_put(&mut source).unwrap();
      assert_eq!(source.calls, usize::from(asks::<D>(FRAME_LEN)));
      assert_eq!(source.remaining(), 0);
      assert!(buffer.iter().copied().eq((0..FRAME_LEN).map(|i| i as u8)));
    }
  }
  into_every_destination!(check);
}

// Row 4: a hook that returns `false` after moving its source, after writing the carrier or not, is
// refused at once: the source keeps the bytes the hook left it.
#[cfg(packvec_atomic)]
#[test]
fn put_refuses_a_hook_that_declines_after_moving_its_source() {
  fn check<const D: usize>()
  where
    [u8; D]: AssocInlineSize,
    <[u8; D] as AssocInlineSize>::Size: WritableSize<u8>,
  {
    for write in [false, true] {
      let source = refused_or_copied::<D>(FRAME_LEN, Hand::DeclineAfterAdvance { write });
      if asks::<D>(FRAME_LEN) {
        assert_eq!(source.remaining(), FRAME_LEN - 1);
      }
    }
  }
  into_every_destination!(check);
}

// Row 5: a hook that panics, after writing the carrier, moving its source, both or neither, leaves a
// buffer that asks empty, with the room it had, and working. The unwind drops the carrier once, and
// Miri checks that nothing it held leaks or is released twice.
#[cfg(packvec_atomic)]
#[test]
fn put_leaves_the_buffer_as_it_was_when_a_hook_panics() {
  fn check<const D: usize>()
  where
    [u8; D]: AssocInlineSize,
    <[u8; D] as AssocInlineSize>::Size: WritableSize<u8>,
  {
    for (write, advance) in [(false, false), (true, false), (false, true), (true, true)] {
      let asked = asks::<D>(FRAME_LEN);
      let mut source = Rogue::new(FRAME_LEN, Hand::Panic { write, advance });
      let mut buffer = BytesMutN::<D>::new();
      let room = buffer.capacity();
      let caught = catch_unwind(AssertUnwindSafe(|| buffer.try_put(&mut source)));
      assert_eq!(source.calls, usize::from(asked));
      if asked {
        assert!(caught.is_err());
        assert!(buffer.is_empty());
        assert_eq!(buffer.capacity(), room);
        buffer.put_slice(b"still a buffer");
        assert_eq!(buffer.as_slice(), b"still a buffer");
      } else {
        caught.unwrap().unwrap();
        assert!(buffer.iter().copied().eq((0..FRAME_LEN).map(|i| i as u8)));
      }
    }
  }
  into_every_destination!(check);
}

// A two-word source copies its frames into every destination, so that its `freeze` keeps working
// after `put` took a frame from it, part of it or all of it.
#[cfg(packvec_atomic)]
#[test]
fn a_two_word_source_freezes_after_put() {
  let mut source = BytesMutN::<{ 2 * WORD }>::try_from_vec(counting_frame(true)).unwrap();
  let ptr = source.as_ptr();
  let mut buffer = BytesMut::new();
  buffer.put(Buf::take(&mut source, 100));
  assert_ne!(buffer.as_ptr(), ptr);
  assert_eq!(source.len(), FRAME_LEN - 100);
  let frozen = source.try_freeze().ok().unwrap();
  assert_eq!(frozen.as_ptr(), ptr.wrapping_add(100));

  let mut source = BytesMutN::<{ 2 * WORD }>::try_from_vec(counting_frame(true)).unwrap();
  let mut buffer = BytesMutN::<{ 3 * WORD }>::new();
  buffer.put(&mut source);
  assert!(source.is_empty());
  assert!(source.try_freeze().is_ok());
}

// A two-word destination copies every frame, so that its `freeze` keeps working after `put`.
#[cfg(packvec_atomic)]
#[test]
fn a_two_word_destination_freezes_after_put() {
  let frame = packvec::Bytes::from(counting_frame(false));
  let ptr = frame.as_ptr();
  let mut buffer = BytesMutN::<{ 2 * WORD }>::new();
  buffer.put(frame);
  assert_ne!(buffer.as_ptr(), ptr);
  let frozen = buffer.try_freeze().ok().unwrap();
  assert!(frozen.iter().copied().eq((0..FRAME_LEN).map(|i| i as u8)));

  let mut source = BytesMut::from(&counting_frame(false)[..]);
  let mut buffer = BytesMutN::<{ 2 * WORD }>::new();
  buffer.put(&mut source);
  assert!(source.is_empty());
  assert!(buffer.try_freeze().is_ok());
}

// A hand-over at another budget makes the default budget's allocations: the one box of a
// vector's thaw, and the box for the rest and the allocation's shared owner of a buffer's split.
#[cfg(all(feature = "std", packvec_atomic))]
#[test]
fn put_hand_over_allocates_what_the_default_allocates() {
  fn vector<const N: usize, const D: usize>() -> u64
  where
    [u8; N]: AssocInlineSize,
    [u8; D]: AssocInlineSize,
    <[u8; D] as AssocInlineSize>::Size: WritableSize<u8>,
  {
    let values = counting_frame(false);
    let ptr = values.as_ptr();
    let source = BytesN::<N>::try_from_vec(values).unwrap();
    let mut buffer = BytesMutN::<D>::new();
    let count = allocation_counter::measure(|| buffer.put(source)).count_total;
    assert_eq!(buffer.as_ptr(), ptr);
    count
  }

  fn buffer<const N: usize, const D: usize>() -> u64
  where
    [u8; N]: AssocInlineSize,
    [u8; D]: AssocInlineSize,
    <[u8; D] as AssocInlineSize>::Size: WritableSize<u8>,
  {
    let values = counting_frame(true);
    let ptr = values.as_ptr();
    let mut source = BytesMutN::<N>::try_from_vec(values).unwrap();
    let mut destination = BytesMutN::<D>::new();
    let count = allocation_counter::measure(|| destination.put(&mut source)).count_total;
    assert_eq!(destination.as_ptr(), ptr);
    count
  }

  let default = vector::<{ 4 * WORD }, { 4 * WORD }>();
  assert_eq!(default, 1);
  assert_eq!(vector::<{ 2 * WORD }, { 4 * WORD }>(), default);
  assert_eq!(vector::<{ 3 * WORD }, { 4 * WORD }>(), default);
  assert_eq!(vector::<40, 0>(), default);
  assert_eq!(vector::<{ 4 * WORD }, { 3 * WORD }>(), default);
  assert_eq!(vector::<0, 136>(), default);
  let default = buffer::<{ 4 * WORD }, { 4 * WORD }>();
  assert_eq!(default, 2);
  assert_eq!(buffer::<{ 3 * WORD }, { 4 * WORD }>(), default);
  assert_eq!(buffer::<40, 0>(), default);
  assert_eq!(buffer::<{ 4 * WORD }, 136>(), default);
}

// A downstream buffer whose `copy_to_bytes` is the fallback of `bytes` 1.12.2: a `BytesMut`
// with room for the copy, filled through `put` from `take(len)` and frozen. With `fresh`, the
// `BytesMut` starts empty instead, a fallback on which `bytes` itself calls back without end.
// A `put` that called a source's `copy_to_bytes` would call either one back.
struct Fallback {
  bytes: packvec::Bytes,
  fresh: bool,
}

impl Buf for Fallback {
  fn remaining(&self) -> usize {
    self.bytes.remaining()
  }

  fn chunk(&self) -> &[u8] {
    self.bytes.chunk()
  }

  fn advance(&mut self, cnt: usize) {
    Buf::advance(&mut self.bytes, cnt);
  }

  fn copy_to_bytes(&mut self, len: usize) -> packvec::Bytes {
    let mut ret = if self.fresh {
      packvec::BytesMut::new()
    } else {
      packvec::BytesMut::with_capacity(len)
    };
    ret.put(self.take(len));
    ret.freeze()
  }
}

#[test]
fn put_never_calls_back_into_a_source() {
  for fresh in [false, true] {
    // A one-byte read, whose buffer is inline and empty.
    let mut source = Fallback {
      bytes: packvec::Bytes::from_static(b"abc"),
      fresh,
    };
    assert_eq!(source.copy_to_bytes(1), b"a"[..]);
    assert_eq!(source.remaining(), 2);
    let mut buffer = packvec::BytesMut::new();
    buffer.put(source);
    assert_eq!(buffer, *b"bc");

    // A large read, longer than an inline buffer holds.
    #[cfg(packvec_atomic)]
    {
      static BODY: [u8; 100] = [9; 100];
      let mut source = Fallback {
        bytes: packvec::Bytes::from_static(&BODY),
        fresh,
      };
      assert_eq!(source.copy_to_bytes(60), BODY[..60]);
      let mut buffer = packvec::BytesMut::new();
      buffer.put(source);
      assert_eq!(buffer.as_slice(), &BODY[60..]);
      let mut buffer = packvec::BytesMut::new();
      buffer.put(Fallback {
        bytes: packvec::Bytes::from_static(&BODY),
        fresh,
      });
      assert_eq!(buffer.as_slice(), &BODY[..]);
    }
  }
}

// A heap window split from a buffer keeps its storage when `put` fills it, so that the halves
// still join in place.
#[cfg(packvec_atomic)]
#[test]
fn put_into_a_split_tail_keeps_its_window() {
  for (capacity, frame) in [(64, 1), (64, 4), (100, 35)] {
    let mut left = BytesMut::with_capacity(capacity);
    left.put_bytes(b'l', 60);
    let mut tail = left.split_off(60);
    assert!(tail.is_empty());
    assert_eq!(tail.capacity(), capacity - 60);
    tail.put(packvec::Bytes::from(vec![b't'; frame]));
    assert_eq!(tail.len(), frame);
    assert!(left.try_unsplit(tail).is_ok());
    assert_eq!(left.len(), 60 + frame);
    assert!(left[..60].iter().all(|&byte| byte == b'l'));
    assert!(left[60..].iter().all(|&byte| byte == b't'));
  }
}

// The default budget's `put`: an empty buffer takes a unique `Bytes` over with the one box of its
// thaw, and the frame of a heap `BytesMut` with the box for the rest and the allocation's shared
// owner.
#[cfg(all(feature = "std", packvec_atomic))]
#[test]
fn default_put_takes_frames_over_with_their_allocations() {
  static BODY: [u8; 100] = [7; 100];

  let frame = packvec::Bytes::from(BODY.to_vec());
  let ptr = frame.as_ptr();
  let mut buffer = BytesMut::new();
  let thawed = allocation_counter::measure(|| buffer.put(frame));
  assert_eq!(thawed.count_total, 1);
  assert_eq!(buffer.as_ptr(), ptr);
  assert_eq!(buffer.as_slice(), &BODY[..]);

  let mut source = BytesMut::from(&BODY[..]);
  let ptr = source.as_ptr();
  let mut buffer = BytesMut::new();
  let split = allocation_counter::measure(|| buffer.put(&mut source));
  assert_eq!(split.count_total, 2);
  assert_eq!(buffer.as_ptr(), ptr);
  assert_eq!(buffer.as_slice(), &BODY[..]);
  assert!(source.is_empty());
}

// `try_advance_mut` refuses where `advance_mut` panics, before it exposes a byte, and otherwise
// exposes the bytes written through the chunk, as `advance_mut` does.
#[test]
fn try_advance_mut_refuses_where_advance_mut_panics() {
  let sevens = [7_u8; 64];

  let mut dst = [0_u8; 4];
  let mut slice = &mut dst[..];
  slice.chunk_mut()[..3].copy_from_slice(b"abc");
  // SAFETY: Every byte of a `&mut [u8]` is initialized, and a call that passes the chunk is
  // refused before it exposes a byte.
  unsafe {
    assert_eq!(
      slice.try_advance_mut(5),
      Err(TryPutError {
        requested: 5,
        available: 4,
      })
    );
    assert_eq!(slice.try_advance_mut(3), Ok(()));
    let forwarded: &mut dyn BufMut = &mut slice;
    assert_eq!(
      forwarded.try_advance_mut(2),
      Err(TryPutError {
        requested: 2,
        available: 1,
      })
    );
  }
  assert_eq!(slice.remaining_mut(), 1);
  assert_eq!(&dst[..3], b"abc");

  // A buffer whose chunk is its spare capacity refuses past the chunk, which is shorter than
  // `remaining_mut` where the buffer grows.
  let mut buffer = BytesMutN::<24>::new();
  let chunk = buffer.chunk_mut();
  let len = chunk.len();
  chunk.copy_from_slice(&sevens[..len]);
  // SAFETY: The whole chunk was just written, and a refused call exposes no byte.
  unsafe {
    assert_eq!(
      buffer.try_advance_mut(len + 1),
      Err(TryPutError {
        requested: len + 1,
        available: len,
      })
    );
    assert_eq!(buffer.try_advance_mut(len), Ok(()));
  }
  assert_eq!(buffer, sevens[..len]);

  #[cfg(any(feature = "std", feature = "alloc"))]
  {
    let mut std_vec: Vec<u8> = Vec::with_capacity(8);
    let chunk = std_vec.chunk_mut();
    let len = chunk.len();
    chunk.copy_from_slice(&sevens[..len]);
    // SAFETY: As above.
    unsafe {
      assert_eq!(
        std_vec.try_advance_mut(len + 1),
        Err(TryPutError {
          requested: len + 1,
          available: len,
        })
      );
      assert_eq!(std_vec.try_advance_mut(len), Ok(()));
    }
    assert_eq!(std_vec, sevens[..len]);
  }

  let mut dst = [0_u8; 8];
  let mut limit = (&mut dst[..]).limit(3);
  limit.chunk_mut().copy_from_slice(b"xyz");
  // SAFETY: Every byte of a `&mut [u8]` is initialized, and a call that passes the chunk is
  // refused before it exposes a byte.
  unsafe {
    assert_eq!(
      limit.try_advance_mut(4),
      Err(TryPutError {
        requested: 4,
        available: 3,
      })
    );
    assert_eq!(limit.try_advance_mut(3), Ok(()));
    assert_eq!(
      limit.try_advance_mut(1),
      Err(TryPutError {
        requested: 1,
        available: 0,
      })
    );
  }
  assert_eq!(limit.remaining_mut(), 0);
  assert_eq!(&dst[..3], b"xyz");

  let mut first = [0_u8; 2];
  let mut last = [0_u8; 3];
  let mut chain = (&mut first[..]).chain_mut(&mut last[..]);
  // SAFETY: Every byte of a `&mut [u8]` is initialized, and a call that passes the chunk is
  // refused before it exposes a byte.
  unsafe {
    assert_eq!(
      chain.try_advance_mut(6),
      Err(TryPutError {
        requested: 6,
        available: 5,
      })
    );
    assert_eq!(chain.try_advance_mut(1), Ok(()));
    // Across both parts: the last byte of the first, and two of the last.
    assert_eq!(chain.try_advance_mut(3), Ok(()));
    assert_eq!(
      chain.try_advance_mut(2),
      Err(TryPutError {
        requested: 2,
        available: 1,
      })
    );
    assert_eq!(chain.try_advance_mut(1), Ok(()));
  }
  assert_eq!(chain.remaining_mut(), 0);
}

// A source of ones, read from a one-byte chunk: long enough to saturate a `Chain` without
// holding its bytes.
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

// A buffer with room for `room` bytes that keeps none of them: its chunk is a scratch array
// that each write overwrites.
struct Sink {
  room: usize,
  scratch: [u8; 8],
}

// SAFETY: The chunk is the scratch array cut to `room`, which the sink owns and lends out
// exclusively, so it is empty exactly when `remaining_mut` is zero. `advance_mut` checks `cnt`
// against the chunk, and nothing reads the bytes it exposes.
unsafe impl BufMut for Sink {
  fn remaining_mut(&self) -> usize {
    self.room
  }

  unsafe fn advance_mut(&mut self, cnt: usize) {
    assert!(
      cnt <= usize::min(self.room, self.scratch.len()),
      "advance past the chunk"
    );
    self.room -= cnt;
  }

  fn chunk_mut(&mut self) -> &mut UninitSlice {
    let len = usize::min(self.room, self.scratch.len());
    UninitSlice::new(&mut self.scratch[..len])
  }
}

// A source that reports bytes its chunk does not hold, against its contract.
struct Stuck;

impl Buf for Stuck {
  fn remaining(&self) -> usize {
    3
  }

  fn chunk(&self) -> &[u8] {
    &[]
  }

  fn advance(&mut self, cnt: usize) {
    assert_eq!(cnt, 0, "advance past the end");
  }
}

// A source whose count saturates at `usize::MAX` is refused before any byte moves, even by a
// buffer that reports exactly `usize::MAX` bytes of room, where the copy would never end.
#[test]
fn put_refuses_a_saturated_source_before_it_writes() {
  let half = usize::MAX / 2 + 1;
  let saturated = || Ones(half).chain(Ones(half));
  assert_eq!(saturated().remaining(), usize::MAX);

  let mut sink = Sink {
    room: usize::MAX,
    scratch: [0; 8],
  };
  assert_eq!(
    sink.try_put(saturated()),
    Err(TryPutError {
      requested: usize::MAX,
      available: usize::MAX,
    })
  );
  assert_eq!(
    panic_message(|| sink.put(saturated())),
    format!(
      "advance out of bounds: the len is {} but advancing by {}",
      usize::MAX,
      usize::MAX
    )
  );
  assert_eq!(sink.room, usize::MAX);

  assert_eq!(sink.try_put(Ones(20)), Ok(()));
  sink.put(Ones(20));
  assert_eq!(sink.room, usize::MAX - 40);
}

// A copy that stops making progress, which a source that keeps its contract never makes, ends:
// `put` panics with the text of `bytes`, and its twin returns the error.
#[test]
fn put_stops_where_the_copy_makes_no_progress() {
  let mut dst = [0_u8; 8];
  assert_eq!(
    (&mut dst[..]).try_put(Stuck),
    Err(TryPutError {
      requested: 3,
      available: 8,
    })
  );
  assert_eq!(
    panic_message(|| (&mut dst[..]).put(Stuck)),
    "advance out of bounds: the len is 8 but advancing by 3"
  );

  let mut buffer = BytesMutN::<24>::new();
  let available = buffer.remaining_mut();
  assert_eq!(
    buffer.try_put(Stuck),
    Err(TryPutError {
      requested: 3,
      available,
    })
  );
  assert_eq!(
    panic_message(|| buffer.put(Stuck)),
    format!("advance out of bounds: the len is {available} but advancing by 3")
  );
  assert!(buffer.is_empty());

  #[cfg(any(feature = "std", feature = "alloc"))]
  {
    let mut vec: Vec<u8> = Vec::new();
    let available = vec.remaining_mut();
    assert_eq!(
      vec.try_put(Stuck),
      Err(TryPutError {
        requested: 3,
        available,
      })
    );
    assert_eq!(
      panic_message(|| vec.put(Stuck)),
      format!("advance out of bounds: the len is {available} but advancing by 3")
    );
    assert!(vec.is_empty());
  }
}

// A source that reports one byte and gives it again after every advance, against its contract.
struct Stall;

impl Buf for Stall {
  fn remaining(&self) -> usize {
    1
  }

  fn chunk(&self) -> &[u8] {
    b"x"
  }

  fn advance(&mut self, _cnt: usize) {}
}

// The copy takes no more than the source's first count, and stops where the count does not fall
// by exactly the bytes it took: a stalled source ends `try_put` with the error after its one
// byte, before another append, and `put` panics there. Without the check a buffer that grows
// would append the byte until the allocation failed, and one that cannot grow would panic in
// `try_put`.
fn check_stall<S: InlineSize>(mut buffer: VecMut<u8, S>) {
  let room = buffer.remaining_mut();
  assert_eq!(
    buffer.try_put(Stall),
    Err(TryPutError {
      requested: 1,
      available: room - 1,
    })
  );
  assert_eq!(buffer, *b"x");
  buffer.clear();
  assert_eq!(
    panic_message(|| buffer.put(Stall)),
    format!(
      "advance out of bounds: the len is {} but advancing by 1",
      room - 1
    )
  );
  assert_eq!(buffer, *b"x");
}

#[test]
fn put_stops_on_a_stalled_source() {
  // The default copy.
  let mut dst = [0_u8; 4];
  let mut slice = &mut dst[..];
  assert_eq!(
    slice.try_put(Stall),
    Err(TryPutError {
      requested: 1,
      available: 3,
    })
  );
  assert_eq!(slice.remaining_mut(), 3);
  assert_eq!(dst[0], b'x');
  let mut dst = [0_u8; 4];
  assert_eq!(
    panic_message(|| (&mut dst[..]).put(Stall)),
    "advance out of bounds: the len is 3 but advancing by 1"
  );

  // The buffers' own copy: growable with an allocator, bounded without one, and bounded at one
  // word in every build.
  check_stall(BytesMutN::<24>::new());
  check_stall(Tiny::new());

  #[cfg(any(feature = "std", feature = "alloc"))]
  {
    check_stall(BytesMut::new());

    let mut vec: Vec<u8> = Vec::new();
    let room = isize::MAX as usize;
    assert_eq!(
      vec.try_put(Stall),
      Err(TryPutError {
        requested: 1,
        available: room - 1,
      })
    );
    assert_eq!(vec, b"x");
    let mut vec: Vec<u8> = Vec::new();
    assert_eq!(
      panic_message(|| vec.put(Stall)),
      format!(
        "advance out of bounds: the len is {} but advancing by 1",
        room - 1
      )
    );
  }
}

// A source that reports a thousand bytes and yields an empty chunk, against its contract.
#[cfg(any(feature = "std", feature = "alloc"))]
struct Silent;

#[cfg(any(feature = "std", feature = "alloc"))]
impl Buf for Silent {
  fn remaining(&self) -> usize {
    1000
  }

  fn chunk(&self) -> &[u8] {
    &[]
  }

  fn advance(&mut self, cnt: usize) {
    assert_eq!(cnt, 0, "advance past the chunk");
  }
}

// An empty first chunk while the source reports bytes is refused before anything grows: the
// growable buffers' own copies check it before they reserve the count, which `bytes` would
// reserve, and the default copy before `chunk_mut`.
#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn put_refuses_an_empty_first_chunk_before_it_reserves() {
  let refused = Err(TryPutError {
    requested: 1000,
    available: isize::MAX as usize,
  });

  let mut vec: Vec<u8> = Vec::new();
  assert_eq!(vec.try_put(Silent), refused);
  assert_eq!(vec.capacity(), 0);

  let mut by_ref = &mut vec;
  assert_eq!(BufMut::try_put(&mut by_ref, Silent), refused);
  assert_eq!(vec.capacity(), 0);

  let mut buffer = BytesMut::new();
  assert_eq!(buffer.try_put(Silent), refused);
  assert_eq!(buffer.capacity(), BytesMut::INLINE_CAPACITY);
}

// Writes three bytes into `buffer` through one of the writes, and returns them.
fn write_three<S: InlineSize>(buffer: &mut VecMut<u8, S>, write: usize) -> [u8; 3] {
  match write {
    0 => {
      buffer.put_slice(b"123");
      *b"123"
    }
    1 => {
      buffer.put_bytes(b'#', 3);
      *b"###"
    }
    2 => {
      buffer.put_u8(b'4');
      buffer.put_i8(0x35);
      buffer.put_u8(b'6');
      *b"456"
    }
    _ => {
      buffer.put(&b"789"[..]);
      *b"789"
    }
  }
}

// A buffer that cannot grow reports the bytes its inline storage holds less its length, which
// counts the room that reading freed before its cursor. `chunk_mut` is the room after the
// elements, and moves them to the front when that is full; the writes move them where it falls
// short. A write past the reported room panics, and its twin refuses it and writes nothing.
fn check_bounded<S: InlineSize>(mut buffer: VecMut<u8, S>) {
  let storage = buffer.capacity();
  assert!(storage >= 3, "the check needs three bytes of room");
  assert_eq!(buffer.remaining_mut(), storage);
  assert_eq!(buffer.chunk_mut().len(), storage);

  buffer.put_slice(b"ab");
  assert_eq!(buffer.remaining_mut(), storage - 2);
  assert_eq!(buffer.chunk_mut().len(), storage - 2);

  // The byte read off the front counts, and the chunk is still the room after the elements.
  buffer.advance(1);
  assert_eq!(buffer.remaining_mut(), storage - 1);
  assert_eq!(buffer.chunk_mut().len(), storage - 2);

  // With the room after the elements filled, the chunk moves them to the front and is the byte
  // that reading freed.
  buffer.put_bytes(b'x', storage - 2);
  assert_eq!(buffer.capacity(), buffer.len());
  assert_eq!(buffer.remaining_mut(), 1);
  assert_eq!(buffer.chunk_mut().len(), 1);
  assert_eq!(buffer.capacity(), storage);
  assert_eq!(buffer[0], b'b');
  assert!(buffer[1..].iter().all(|&byte| byte == b'x'));

  buffer.chunk_mut().copy_from_slice(b"y");
  // SAFETY: The byte of the chunk was just written.
  unsafe { buffer.advance_mut(1) };
  assert_eq!(buffer.len(), storage);
  assert_eq!(buffer[storage - 1], b'y');
  assert_eq!(buffer.remaining_mut(), 0);
  assert!(!buffer.has_remaining_mut());
  assert_eq!(buffer.chunk_mut().len(), 0);

  let before = buffer.clone();
  assert_eq!(
    buffer.try_put_u8(b'y'),
    Err(TryPutError {
      requested: 1,
      available: 0,
    })
  );
  assert_eq!(
    buffer.try_put_slice(b"yz"),
    Err(TryPutError {
      requested: 2,
      available: 0,
    })
  );
  assert_eq!(
    buffer.try_put_bytes(b'y', 1),
    Err(TryPutError {
      requested: 1,
      available: 0,
    })
  );
  assert_eq!(
    buffer.try_put(&b"y"[..]),
    Err(TryPutError {
      requested: 1,
      available: 0,
    })
  );
  assert_eq!(buffer, before);
  assert_eq!(
    panic_message(|| buffer.put_u8(b'y')),
    "advance out of bounds: the len is 0 but advancing by 1"
  );
  assert_eq!(
    panic_message(|| buffer.put_slice(b"yz")),
    "advance out of bounds: the len is 0 but advancing by 2"
  );
  assert_eq!(
    panic_message(|| buffer.put_bytes(b'y', 3)),
    "advance out of bounds: the len is 0 but advancing by 3"
  );
  assert_eq!(
    panic_message(|| buffer.put(&b"y"[..])),
    "advance out of bounds: the len is 0 but advancing by 1"
  );
  assert_eq!(buffer, before);
  assert_eq!(
    // SAFETY: The call panics on its bound before it exposes a byte.
    panic_message(|| unsafe { buffer.advance_mut(1) }),
    "advance out of bounds: the len is 0 but advancing by 1"
  );
  assert_eq!(buffer, before);

  // Each write takes the room that reading frees where the room after the elements is full.
  for write in 0..4 {
    buffer.advance(3);
    assert_eq!(buffer.capacity(), buffer.len());
    assert_eq!(buffer.remaining_mut(), 3);
    let kept = buffer.as_slice().to_vec();
    let written = write_three(&mut buffer, write);
    assert_eq!(&buffer[..storage - 3], &kept[..]);
    assert_eq!(&buffer[storage - 3..], &written[..]);
    assert_eq!(buffer.remaining_mut(), 0);
  }

  // So do the twins.
  buffer.advance(2);
  assert_eq!(buffer.try_put_slice(b"st"), Ok(()));
  buffer.advance(1);
  assert_eq!(buffer.try_put_u8(b'u'), Ok(()));
  assert_eq!(&buffer[storage - 3..], b"stu");
  assert_eq!(buffer.remaining_mut(), 0);
}

// The halves of a split buffer that cannot grow each have inline storage of their own, and each
// counts and reclaims the room before its elements that the split leaves: `split_off` aligns
// the first half to the end of its storage, and both halves of `split_to` keep a gap before
// their elements.
fn check_bounded_split<S: InlineSize>(make: impl Fn() -> VecMut<u8, S>) {
  let source: Vec<u8> = (0..=u8::MAX).collect();

  let mut left = make();
  let storage = left.capacity();
  assert!(storage >= 3, "the check needs three bytes of room");
  left.put_slice(&source[..storage]);
  let mut right = left.split_off(2);
  assert_eq!(left, source[..2]);
  assert_eq!(right, source[2..storage]);
  assert_eq!(left.capacity(), left.len());
  assert_eq!(right.capacity(), right.len());
  assert_eq!(left.remaining_mut(), storage - 2);
  assert_eq!(right.remaining_mut(), 2);

  assert_eq!(right.chunk_mut().len(), 2);
  right.put_slice(b"RS");
  assert_eq!(&right[..storage - 2], &source[2..storage]);
  assert_eq!(&right[storage - 2..], b"RS");

  let fill = &source[100..100 + storage - 2];
  left.put_slice(fill);
  assert_eq!(&left[..2], &source[..2]);
  assert_eq!(&left[2..], fill);
  assert_eq!(left.remaining_mut(), 0);
  assert_eq!(&right[storage - 2..], b"RS");

  let mut back = make();
  back.put_slice(&source[..storage]);
  let mut front = back.split_to(3);
  assert_eq!(front, source[..3]);
  assert_eq!(back, source[3..storage]);
  assert_eq!(front.remaining_mut(), storage - 3);
  assert_eq!(back.remaining_mut(), 3);

  let chunk = back.chunk_mut();
  assert_eq!(chunk.len(), 3);
  chunk.copy_from_slice(b"xyz");
  // SAFETY: The three bytes of the chunk were just written.
  unsafe { back.advance_mut(3) };
  assert_eq!(&back[..storage - 3], &source[3..storage]);
  assert_eq!(&back[storage - 3..], b"xyz");

  front.put_bytes(b'f', storage - 3);
  assert_eq!(&front[..3], &source[..3]);
  assert!(front[3..].iter().all(|&byte| byte == b'f'));
  assert_eq!(
    front.try_put_u8(0),
    Err(TryPutError {
      requested: 1,
      available: 0,
    })
  );
}

#[test]
fn a_buffer_that_cannot_grow_counts_the_room_that_reading_freed() {
  check_bounded(Tiny::new());
  check_bounded_split(Tiny::new);
  // Without an allocator every budget is bounded by its inline storage.
  #[cfg(not(any(feature = "std", feature = "alloc")))]
  {
    check_bounded(BytesMutN::<24>::new());
    check_bounded(packvec::BytesMut::new());
    check_bounded_split(BytesMutN::<24>::new);
    check_bounded_split(packvec::BytesMut::new);
  }
}

// The spare capacity, written whole through `chunk_mut` and exposed with `advance_mut`, becomes
// the buffer's elements, and `advance_mut(0)` changes nothing.
fn check_chunk_is_the_spare_capacity<S: InlineSize>(mut buffer: VecMut<u8, S>) {
  let len = buffer.len();
  let spare = buffer.capacity() - len;
  let before = buffer.clone();
  // SAFETY: Advancing by zero exposes no byte.
  unsafe { buffer.advance_mut(0) };
  assert_eq!(buffer, before);

  let chunk = buffer.chunk_mut();
  if spare != 0 {
    assert_eq!(chunk.len(), spare);
  }
  let spare = chunk.len();
  let pattern: Vec<u8> = (0..spare).map(|index| index as u8 ^ 0x5a).collect();
  chunk.copy_from_slice(&pattern);
  // SAFETY: The whole chunk was just initialized.
  unsafe { buffer.advance_mut(spare) };
  assert_eq!(buffer.len(), len + spare);
  assert_eq!(&buffer[..len], &before[..]);
  assert_eq!(&buffer[len..], &pattern[..]);
}

#[test]
fn chunk_mut_is_the_spare_capacity() {
  let mut tiny = Tiny::new();
  tiny.put_u8(1);
  check_chunk_is_the_spare_capacity(tiny);
  let mut inline = BytesMutN::<24>::new();
  inline.put_slice(b"abcd");
  inline.advance(2);
  check_chunk_is_the_spare_capacity(inline);
  #[cfg(any(feature = "std", feature = "alloc"))]
  {
    let mut heap = BytesMut::with_capacity(64);
    heap.put_slice(b"hello");
    heap.advance(1);
    check_chunk_is_the_spare_capacity(heap);
    let heap = BytesMutN::<0>::from(Vec::with_capacity(40));
    check_chunk_is_the_spare_capacity(heap);
  }
}

// A buffer that can grow reports `isize::MAX - len`, and `chunk_mut` grows a full buffer, keeping
// its elements, so that the chunk is empty only where nothing remains.
#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn a_buffer_that_can_grow_reports_isize_max_less_its_length() {
  let mut buffer = BytesMut::new();
  assert_eq!(buffer.remaining_mut(), isize::MAX as usize);
  buffer.put_slice(b"hello");
  assert_eq!(buffer.remaining_mut(), isize::MAX as usize - 5);
  buffer.advance(2);
  assert_eq!(buffer.remaining_mut(), isize::MAX as usize - 3);

  let spare = buffer.capacity() - buffer.len();
  buffer.put_bytes(b'.', spare);
  assert_eq!(buffer.capacity(), buffer.len());
  let len = buffer.len();
  let chunk = buffer.chunk_mut();
  assert!(chunk.len() >= 64);
  chunk[..3].copy_from_slice(b"xyz");
  // SAFETY: The first three bytes of the chunk were just initialized.
  unsafe { buffer.advance_mut(3) };
  assert_eq!(buffer.len(), len + 3);
  assert_eq!(&buffer[..3], b"llo");
  assert_eq!(&buffer[len..], b"xyz");
  assert_eq!(buffer.remaining_mut(), isize::MAX as usize - (len + 3));

  // `advance_mut` past the spare capacity panics before it changes anything.
  let spare = buffer.capacity() - buffer.len();
  let before = buffer.clone();
  // SAFETY: The call panics on its bound before it exposes a byte.
  let message = panic_message(|| unsafe { buffer.advance_mut(spare + 1) });
  assert_eq!(
    message,
    format!(
      "advance out of bounds: the len is {spare} but advancing by {}",
      spare + 1
    )
  );
  assert_eq!(buffer, before);

  // A zero-budget buffer starts with no room and grows on the first chunk.
  let mut zero = BytesMutN::<0>::empty();
  assert_eq!(zero.capacity(), 0);
  assert_eq!(zero.remaining_mut(), isize::MAX as usize);
  assert!(zero.chunk_mut().len() >= 64);
  zero.put((&b"ab"[..]).chain(&b"cd"[..]));
  zero.put_bytes(b'e', 100);
  assert_eq!(zero.len(), 104);
  assert_eq!(&zero[..5], b"abcde");
}

// Two windows split from one heap allocation write their spare capacity apart: each chunk is its
// own window's, and writing one leaves the other's elements as they were.
#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn split_windows_write_their_spare_capacity_apart() {
  let mut left = BytesMut::with_capacity(64);
  left.put_slice(b"0123456789");
  let capacity = left.capacity();
  let mut right = left.split_off(32);
  assert_eq!(left.capacity(), 32);
  assert_eq!(right.capacity(), capacity - 32);

  right.put_slice(b"right");
  let left_spare = left.chunk_mut().len();
  assert_eq!(left_spare, 22);
  left.chunk_mut().copy_from_slice(&[b'L'; 22]);
  // SAFETY: The whole chunk was just initialized.
  unsafe { left.advance_mut(22) };
  let right_spare = right.chunk_mut().len();
  right.put_bytes(b'R', right_spare);

  assert_eq!(&left[..10], b"0123456789");
  assert!(left[10..].iter().all(|&byte| byte == b'L'));
  assert_eq!(left.remaining_mut(), isize::MAX as usize - 32);
  assert_eq!(&right[..5], b"right");
  assert!(right[5..].iter().all(|&byte| byte == b'R'));
  assert_eq!(right.len(), capacity - 32);

  // Each window now grows on its own.
  left.put_u8(b'+');
  right.put_u8(b'+');
  assert_eq!(left.len(), 33);
  assert_eq!(left[32], b'+');
  assert_eq!(right[capacity - 32], b'+');
  assert_eq!(&right[..5], b"right");
}

#[test]
fn buf_mut_is_dyn_compatible() {
  let mut buffer = BytesMutN::<24>::new();
  {
    let buf: &mut dyn BufMut = &mut buffer;
    buf.put_u16(0x0102);
    assert_eq!(buf.try_put_u16_le(0x0403), Ok(()));
    buf.put_slice(b"\x05");
  }
  assert_eq!(buffer, *b"\x01\x02\x03\x04\x05");
  assert_eq!(buffer.get_u8(), 1);
}

// Each fixed-width putter and its twin on `&mut [u8]` of every room through 17: the twin writes
// what the putter writes, or refuses with the numbers of the putter's panic and writes nothing.
#[test]
fn putter_twins_err_exactly_where_the_putters_panic() {
  let rooms: &[usize] = if cfg!(miri) {
    &[0, 3, 8, 17]
  } else {
    &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
  };
  for &room in rooms {
    macro_rules! pair {
      ($put:ident, $try_put:ident, $value:expr, $size:expr) => {{
        let size: usize = $size;
        let mut expected = [0u8; 17];
        let mut got = [0u8; 17];
        let mut panicking = &mut expected[..room];
        let mut fallible = &mut got[..room];
        if room >= size {
          panicking.$put($value);
          assert_eq!(fallible.$try_put($value), Ok(()));
          assert_eq!(fallible.remaining_mut(), room - size);
          assert_eq!(got, expected);
        } else {
          assert_eq!(
            fallible.$try_put($value),
            Err(TryPutError {
              requested: size,
              available: room,
            })
          );
          assert_eq!(fallible.remaining_mut(), room);
          let message = panic_message(|| panicking.$put($value));
          assert_eq!(
            message,
            format!("advance out of bounds: the len is {room} but advancing by {size}")
          );
          assert_eq!(got, [0; 17]);
        }
      }};
    }
    pair!(put_u8, try_put_u8, 0xa1, 1);
    pair!(put_i8, try_put_i8, -2, 1);
    pair!(put_u16, try_put_u16, 0xa1b2, 2);
    pair!(put_u16_le, try_put_u16_le, 0xa1b2, 2);
    pair!(put_u16_ne, try_put_u16_ne, 0xa1b2, 2);
    pair!(put_i16, try_put_i16, -2, 2);
    pair!(put_i16_le, try_put_i16_le, -2, 2);
    pair!(put_i16_ne, try_put_i16_ne, -2, 2);
    pair!(put_u32, try_put_u32, 0xa1b2_c3d4, 4);
    pair!(put_u32_le, try_put_u32_le, 0xa1b2_c3d4, 4);
    pair!(put_u32_ne, try_put_u32_ne, 0xa1b2_c3d4, 4);
    pair!(put_i32, try_put_i32, -2, 4);
    pair!(put_i32_le, try_put_i32_le, -2, 4);
    pair!(put_i32_ne, try_put_i32_ne, -2, 4);
    pair!(put_u64, try_put_u64, 0xa1b2_c3d4_e5f6_0718, 8);
    pair!(put_u64_le, try_put_u64_le, 0xa1b2_c3d4_e5f6_0718, 8);
    pair!(put_u64_ne, try_put_u64_ne, 0xa1b2_c3d4_e5f6_0718, 8);
    pair!(put_i64, try_put_i64, -2, 8);
    pair!(put_i64_le, try_put_i64_le, -2, 8);
    pair!(put_i64_ne, try_put_i64_ne, -2, 8);
    pair!(put_u128, try_put_u128, u128::MAX / 3, 16);
    pair!(put_u128_le, try_put_u128_le, u128::MAX / 3, 16);
    pair!(put_u128_ne, try_put_u128_ne, u128::MAX / 3, 16);
    pair!(put_i128, try_put_i128, -2, 16);
    pair!(put_i128_le, try_put_i128_le, -2, 16);
    pair!(put_i128_ne, try_put_i128_ne, -2, 16);
    pair!(put_f32, try_put_f32, 1.5, 4);
    pair!(put_f32_le, try_put_f32_le, 1.5, 4);
    pair!(put_f32_ne, try_put_f32_ne, 1.5, 4);
    pair!(put_f64, try_put_f64, -2.5, 8);
    pair!(put_f64_le, try_put_f64_le, -2.5, 8);
    pair!(put_f64_ne, try_put_f64_ne, -2.5, 8);
    pair!(put_slice, try_put_slice, b"abcde", 5);
    pair!(put, try_put, &b"abcde"[..], 5);
  }
}

#[test]
fn put_bytes_twin_errs_exactly_where_put_bytes_panics() {
  for room in 0..=4 {
    for cnt in 0..=5 {
      let mut expected = [0u8; 4];
      let mut got = [0u8; 4];
      let mut panicking = &mut expected[..room];
      let mut fallible = &mut got[..room];
      if cnt <= room {
        panicking.put_bytes(b'z', cnt);
        assert_eq!(fallible.try_put_bytes(b'z', cnt), Ok(()));
        assert_eq!(got, expected);
      } else {
        assert_eq!(
          fallible.try_put_bytes(b'z', cnt),
          Err(TryPutError {
            requested: cnt,
            available: room,
          })
        );
        let message = panic_message(|| panicking.put_bytes(b'z', cnt));
        assert_eq!(
          message,
          format!("advance out of bounds: the len is {room} but advancing by {cnt}")
        );
        assert_eq!(got, [0; 4]);
      }
    }
  }
}

// The variable-width putters and their twins: a byte count past 8 is an `InvalidLength` error,
// checked before the room, and too little room a `NotEnoughSpace` one, each where the putter
// panics.
#[test]
fn variable_width_putter_twins() {
  let counts: &[usize] = if cfg!(miri) {
    &[0, 3, 8, 9]
  } else {
    &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
  };
  for &room in counts {
    for &nbytes in counts {
      macro_rules! pair {
        ($put:ident, $try_put:ident, $value:expr) => {{
          let mut expected = [0u8; 9];
          let mut got = [0u8; 9];
          let mut panicking = &mut expected[..room];
          let mut fallible = &mut got[..room];
          if nbytes > 8 {
            assert_eq!(
              fallible.$try_put($value, nbytes),
              Err(TryPutIntegerError::InvalidLength(InvalidIntegerLength(
                nbytes
              )))
            );
            let message = panic_message(|| panicking.$put($value, nbytes));
            assert_eq!(
              message,
              format!("size too large: the integer type can fit 8 bytes, but nbytes is {nbytes}")
            );
            assert_eq!(got, [0; 9]);
          } else if room < nbytes {
            assert_eq!(
              fallible.$try_put($value, nbytes),
              Err(TryPutIntegerError::NotEnoughSpace(TryPutError {
                requested: nbytes,
                available: room,
              }))
            );
            let message = panic_message(|| panicking.$put($value, nbytes));
            assert_eq!(
              message,
              format!("advance out of bounds: the len is {room} but advancing by {nbytes}")
            );
            assert_eq!(got, [0; 9]);
          } else {
            panicking.$put($value, nbytes);
            assert_eq!(fallible.$try_put($value, nbytes), Ok(()));
            assert_eq!(got, expected);
          }
        }};
      }
      pair!(put_uint, try_put_uint, 0x0102_0304_0506_0708);
      pair!(put_uint_le, try_put_uint_le, 0x0102_0304_0506_0708);
      pair!(put_uint_ne, try_put_uint_ne, 0x0102_0304_0506_0708);
      pair!(put_int, try_put_int, -0x0102_0304_0506_0708);
      pair!(put_int_le, try_put_int_le, -0x0102_0304_0506_0708);
      pair!(put_int_ne, try_put_int_ne, -0x0102_0304_0506_0708);
    }
  }
}

#[test]
fn checked_putters_refuse_values_the_width_cannot_hold() {
  let mut dst = [0u8; 9];
  let mut buf = &mut dst[..];
  assert_eq!(
    buf.try_put_uint_checked(0x1_0000, 2),
    Err(TryPutIntegerCheckedError::OutOfRange {
      value: 0x1_0000,
      min: 0,
      max: 0xffff,
      nbytes: 2,
    })
  );
  assert_eq!(
    buf.try_put_int_checked(-129, 1),
    Err(TryPutIntegerCheckedError::OutOfRange {
      value: -129,
      min: -128,
      max: 127,
      nbytes: 1,
    })
  );
  assert_eq!(
    buf.try_put_int_checked_le(128, 1),
    Err(TryPutIntegerCheckedError::OutOfRange {
      value: 128,
      min: -128,
      max: 127,
      nbytes: 1,
    })
  );
  assert_eq!(
    buf.try_put_uint_checked_ne(1, 0),
    Err(TryPutIntegerCheckedError::OutOfRange {
      value: 1,
      min: 0,
      max: 0,
      nbytes: 0,
    })
  );
  assert_eq!(
    buf.try_put_uint_checked(1, 9),
    Err(TryPutIntegerCheckedError::InvalidLength(
      InvalidIntegerLength(9)
    ))
  );
  assert_eq!(buf.remaining_mut(), 9);

  assert_eq!(buf.try_put_int_checked(-128, 1), Ok(()));
  assert_eq!(buf.try_put_uint_checked_le(0xffff, 2), Ok(()));
  assert_eq!(buf.try_put_int_checked_ne(0, 0), Ok(()));
  assert_eq!(
    buf.try_put_uint_checked(u64::MAX, 8),
    Err(TryPutIntegerCheckedError::NotEnoughSpace(TryPutError {
      requested: 8,
      available: 6,
    }))
  );
  assert_eq!(
    buf.try_put_int_checked(i64::MIN, 6),
    Err(TryPutIntegerCheckedError::OutOfRange {
      value: i128::from(i64::MIN),
      min: -(1 << 47),
      max: (1 << 47) - 1,
      nbytes: 6,
    })
  );
  assert_eq!(buf.try_put_uint_checked(0x0102_0304_0506, 6), Ok(()));
  assert_eq!(buf.remaining_mut(), 0);
  assert_eq!(dst, [0x80, 0xff, 0xff, 1, 2, 3, 4, 5, 6]);

  let mut dst = [0u8; 8];
  assert_eq!((&mut dst[..]).try_put_int_checked(i64::MIN, 8), Ok(()));
  assert_eq!(dst, i64::MIN.to_be_bytes());
  assert_eq!((&mut dst[..]).try_put_uint_checked_le(u64::MAX, 8), Ok(()));
  assert_eq!(dst, [0xff; 8]);
}
