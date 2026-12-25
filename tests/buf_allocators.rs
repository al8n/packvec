//! `Buf`, `BufMut` and the conversions of `bytes` for handles over a caller's allocator: what a frame
//! costs, and that no block of another allocator reaches the default one.
#![cfg(any(feature = "std", feature = "alloc"))]

mod support;

use packvec::{Buf, BufMut, BytesMut, DefaultSize, LocalVec, TryPutError, buf::Limit};
use std::alloc::System;
use support::{Book, Bump, Ledger};

static DATA: [u8; 9000] = {
  let mut data = [0; 9000];
  let mut i = 0;
  while i < data.len() {
    data[i] = (i % 251) as u8;
    i += 1;
  }
  data
};

fn buffer<A: packvec::Allocator>(len: usize, alloc: A) -> BytesMut<A> {
  BytesMut::try_copy_from_slice_in(&DATA[..len], alloc).unwrap()
}

// ---- what a frame costs ----

#[cfg(all(
  feature = "std",
  packvec_atomic,
  not(miri),
  target_pointer_width = "64"
))]
mod costs {
  use super::*;
  use packvec::{Allocator, Bytes, BytesMutN, Global};
  use std::sync::Arc;

  /// Whether the frame lies where the source had it, and what was asked for.
  struct Run {
    free: bool,
    default: u64,
    default_bytes: u64,
    own: usize,
  }

  fn run<F>(
    book: &Arc<Book>,
    base: *const u8,
    call: impl FnOnce() -> F,
    start: impl FnOnce(&F) -> *const u8,
  ) -> Run {
    let before = book.requests();
    let mut frame = None;
    let asked = allocation_counter::measure(|| frame = Some(call()));
    let frame = frame.expect("the call ran");
    Run {
      free: start(&frame) == base,
      default: asked.count_total,
      default_bytes: asked.bytes_total,
      own: book.requests() - before,
    }
  }

  fn take(source: &mut impl Buf, len: usize, twin: bool) -> Bytes {
    if twin {
      source.try_copy_to_bytes(len).unwrap()
    } else {
      source.copy_to_bytes(len)
    }
  }

  fn put<A: Allocator>(mut buffer: BytesMut<A>, source: impl Buf, twin: bool) -> BytesMut<A> {
    if twin {
      buffer.try_put(source).unwrap();
    } else {
      buffer.put(source);
    }
    buffer
  }

  const ROWS: usize = if cfg!(feature = "bytes") { 9 } else { 7 };

  // A frame of `len` bytes by the row's call. `alloc` is the column's.
  fn row<A: Allocator + Clone + Send + Sync + 'static>(
    index: usize,
    len: usize,
    twin: bool,
    book: &Arc<Book>,
    alloc: A,
  ) -> Run {
    let total = 2 * len + 100;
    let start = |frame: &Bytes| frame.as_ptr();
    match index {
      0 => {
        let mut source = Bytes::copy_from_slice_in(&DATA[..total], alloc);
        let _peer = source.clone();
        let base = source.as_ptr();
        run(book, base, || take(&mut source, len, twin), start)
      }
      1 => {
        let mut source = Bytes::from_static_in(&DATA[..total], alloc);
        run(book, DATA.as_ptr(), || take(&mut source, len, twin), start)
      }
      2 => {
        let mut source = buffer(total + 100, alloc);
        let _rest = source.split_off(total);
        let base = source.as_ptr();
        run(book, base, || take(&mut source, len, twin), start)
      }
      3 => {
        let mut source = BytesMutN::<16, _>::try_copy_from_slice_in(&DATA[..total], alloc).unwrap();
        let base = source.as_ptr();
        run(book, base, || take(&mut source, len, twin), start)
      }
      4 => {
        let owner = DATA[..total].to_vec();
        let mut source = LocalVec::<u8, DefaultSize, _>::from_owner_in(owner, alloc);
        let base = source.as_slice().as_ptr();
        run(book, base, || take(&mut source, len, twin), start)
      }
      5 => {
        let source = Bytes::copy_from_slice_in(&DATA[..len], alloc);
        let base = source.as_ptr();
        let into = BytesMut::new();
        run(
          book,
          base,
          || put(into, source, twin),
          |frame| frame.as_ptr(),
        )
      }
      6 => {
        let source = Bytes::copy_from_slice_in(&DATA[..len], Global);
        let base = source.as_ptr();
        let into = BytesMut::new_in(alloc);
        run(
          book,
          base,
          || put(into, source, twin),
          |frame| frame.as_ptr(),
        )
      }
      #[cfg(feature = "bytes")]
      7 => {
        let mut source = Bytes::copy_from_slice_in(&DATA[..total], alloc);
        let _peer = source.clone();
        let base = source.as_ptr();
        run(
          book,
          base,
          || bytes::Buf::copy_to_bytes(&mut source, len),
          |frame| frame.as_ptr(),
        )
      }
      #[cfg(feature = "bytes")]
      8 => {
        let source = Bytes::copy_from_slice_in(&DATA[..len.max(100)], alloc);
        let _peer = source.clone();
        let base = source.as_ptr();
        run(
          book,
          base,
          || bytes::Bytes::from(source),
          |frame| frame.as_ptr(),
        )
      }
      other => panic!("no row {other}"),
    }
  }

  fn check<A: Allocator + Clone + Send + Sync + 'static>(
    expected: &[(bool, u64, usize); 9],
    book: &Arc<Book>,
    alloc: impl Fn() -> A,
  ) {
    for (index, &(free, default, own)) in expected.iter().enumerate().take(ROWS) {
      for twin in [false, true] {
        let long = row(index, 4000, twin, book, alloc());
        assert_eq!(
          (long.free, long.default, long.own),
          (free, default, own),
          "row {index}, twin {twin}"
        );
        let short = row(index, 40, twin, book, alloc());
        assert_eq!(short.free, free, "row {index}, twin {twin}");
        let more = long.default_bytes - short.default_bytes;
        match index {
          _ if free || own != 0 => assert_eq!(more, 0, "row {index}"),
          // A buffer that grows asks for more than it needs.
          5 | 6 => assert!(more > 3900, "row {index}: {more}"),
          _ => assert_eq!(more, 3960, "row {index}"),
        }
        if index < 7 {
          let tiny = row(index, 4, twin, book, alloc());
          assert_eq!((tiny.default, tiny.own), (0, 0), "row {index}");
        }
      }
    }
    book.check();
  }

  #[test]
  fn each_frame_costs_what_the_docs_say() {
    // Whether the frame lies where it lay, the requests to the default allocator, and those to the
    // column's own.
    const DEFAULT: [(bool, u64, usize); 9] = [
      (true, 0, 0),
      (true, 0, 0),
      (true, 2, 0),
      (false, 1, 0),
      (false, 1, 0),
      (true, 1, 0),
      (true, 1, 0),
      (true, 1, 0),
      (true, 1, 0),
    ];
    const OTHER: [(bool, u64, usize); 9] = [
      (false, 1, 0),
      (true, 0, 0),
      (false, 1, 0),
      (false, 1, 0),
      (false, 1, 0),
      (false, 2, 0),
      (false, 0, 2),
      (false, 1, 0),
      (true, 1, 0),
    ];
    let book = Book::new();
    check(&DEFAULT, &book, || Global);
    check(&OTHER, &book, || book.ledger());
  }
}

// ---- no block leaves its arena ----

#[cfg(packvec_atomic)]
#[test]
fn a_frame_outlives_its_arena() {
  use packvec::{Bytes, BytesMutN};
  for len in [4, 60, 300] {
    let frames = {
      let arena = Bump::new();
      let mut handle = Bytes::copy_from_slice_in(&DATA[..400], &arena);
      let peer = handle.clone();
      let mut wide = buffer(400, &arena);
      let mut narrow = BytesMutN::<{ 2 * size_of::<usize>() }, _>::new_in(&arena);
      narrow.extend_from_slice(&DATA[..400]);
      let mut local =
        LocalVec::<u8, DefaultSize, _>::try_from_vec(narrow.clone().into_vec()).unwrap();
      let frames = [
        handle.copy_to_bytes(len),
        handle.try_copy_to_bytes(100).unwrap(),
        wide.copy_to_bytes(len),
        wide.try_copy_to_bytes(100).unwrap(),
        narrow.copy_to_bytes(len),
        narrow.try_copy_to_bytes(100).unwrap(),
        local.copy_to_bytes(len),
        local.try_copy_to_bytes(100).unwrap(),
      ];
      assert_eq!(handle.as_slice(), &DATA[len + 100..400]);
      assert_eq!(wide.as_slice(), &DATA[len + 100..400]);
      assert_eq!(narrow.as_slice(), &DATA[len + 100..400]);
      drop((handle, peer, wide, narrow, local));
      assert_eq!(arena.live_blocks(), 0);
      frames
    };
    for pair in frames.chunks(2) {
      assert_eq!(pair[0].as_slice(), &DATA[..len]);
      assert_eq!(pair[1].as_slice(), &DATA[len..len + 100]);
    }
  }
}

#[cfg(packvec_atomic)]
#[test]
fn put_between_two_arenas_of_one_type_copies() {
  let long = Bump::new();
  let mut buffers = [BytesMut::new_in(&long), BytesMut::new_in(&long)];
  {
    let short = Bump::new();
    let handle = packvec::Bytes::copy_from_slice_in(&DATA[..100], &short);
    let source = buffer(100, &short);
    let places = [handle.as_ptr(), source.as_ptr()];
    buffers[0].put(handle);
    buffers[1].try_put(source).unwrap();
    for (buffer, place) in buffers.iter().zip(places) {
      assert_ne!(buffer.as_ptr(), place);
    }
    assert_eq!(short.live_blocks(), 0);
  }
  for buffer in &buffers {
    assert_eq!(buffer.as_slice(), &DATA[..100]);
  }
}

// ---- every method ----

// Reads every kind of value out of a buffer, beside the same reads of a slice of its bytes.
fn read_all<B: Buf>(make: impl Fn() -> B, bytes: &[u8]) {
  fn reads(buf: &mut dyn Buf, mut slice: &[u8]) {
    let slice: &mut dyn Buf = &mut slice;
    assert_eq!(buf.remaining(), slice.remaining());
    assert_eq!(buf.get_u8(), slice.get_u8());
    assert_eq!(buf.get_u16(), slice.get_u16());
    assert_eq!(buf.get_i32_le(), slice.get_i32_le());
    assert_eq!(buf.try_get_u64(), slice.try_get_u64());
    assert_eq!(buf.get_uint(3), slice.get_uint(3));
    assert_eq!(buf.get_f64().to_bits(), slice.get_f64().to_bits());
    let (mut left, mut right) = ([0; 5], [0; 5]);
    buf.copy_to_slice(&mut left);
    slice.copy_to_slice(&mut right);
    assert_eq!(left, right);
    buf.advance(1);
    slice.advance(1);
    assert_eq!(buf.chunk(), slice.chunk());
    let rest = buf.remaining();
    assert!(buf.try_advance(rest + 1).is_err());
  }
  reads(&mut make(), bytes);
  reads(&mut &mut make(), bytes);
  let mut boxed: Box<dyn Buf + '_, _> = Box::new_in(make(), System);
  reads(&mut boxed, bytes);
  reads(&mut *boxed, &bytes[32..]);

  assert_eq!(make().take(7).remaining(), 7);
  assert!(packvec::buf::IntoIter::new(make().take(7)).eq(bytes[..7].iter().copied()));
  let mut chain = make().chain(&b"end"[..]);
  chain.advance(bytes.len() - 1);
  assert_eq!(
    chain.get_u16(),
    u16::from_be_bytes([bytes[bytes.len() - 1], b'e'])
  );
  #[cfg(feature = "std")]
  {
    let mut found = [0; 9];
    std::io::Read::read_exact(&mut make().reader(), &mut found).unwrap();
    assert_eq!(found, bytes[..9]);
  }
}

fn write_all(out: &mut dyn BufMut) {
  out.put_u8(1);
  out.put_i8(-2);
  out.put_u16(3);
  out.put_u32_le(4);
  out.put_i64(-5);
  out.put_f32(6.5);
  out.put_uint(7, 3);
  out.put_slice(b"slice");
  out.put_bytes(b'x', 40);
  out.try_put_slice(b"twin").unwrap();
  out.try_put_u16(8).unwrap();
}

#[test]
fn every_reader_and_writer_works_over_an_arena() {
  let mut expected = Vec::new();
  for _ in 0..3 {
    write_all(&mut expected);
  }
  expected.extend(b"limited");
  #[cfg(feature = "std")]
  expected.extend(b"written");

  let arena = Bump::new();
  let all = || {
    #[cfg(packvec_atomic)]
    {
      let source = packvec::Bytes::copy_from_slice_in(&DATA[..64], &arena);
      read_all(|| source.clone(), &DATA[..64]);
      assert!(source.clone().into_iter().eq(DATA[..64].iter().copied()));
    }
    let source = buffer(64, &arena);
    read_all(|| source.clone(), &DATA[..64]);
    assert_eq!(source.clone().into_iter().len(), 64);
    let local = LocalVec::<u8, DefaultSize, _>::try_from_vec(source.clone().into_vec()).unwrap();
    read_all(|| local.clone(), &DATA[..64]);

    let mut out = BytesMut::new_in(&arena);
    write_all(&mut out);
    write_all(&mut &mut out);
    let mut boxed: Box<dyn BufMut + '_, _> = Box::new_in(&mut out, System);
    write_all(&mut boxed);
    drop(boxed);
    (&mut out).limit(7).put_slice(b"limited");
    #[cfg(feature = "std")]
    std::io::Write::write_all(&mut (&mut out).writer(), b"written").unwrap();
    assert_eq!(out, expected);
  };
  #[cfg(all(feature = "std", not(miri)))]
  assert_eq!(allocation_counter::measure(all).count_total, 0);
  #[cfg(not(all(feature = "std", not(miri))))]
  all();
  assert_eq!(arena.live_blocks(), 0);
}

// ---- refused memory ----

type Limited<'a> = Limit<&'a mut BytesMut<Ledger>>;

#[test]
fn what_was_reserved_is_written_without_asking() {
  // Each writes a hundred bytes.
  const WRITES: [fn(&mut Limited<'_>); 7] = [
    |out| out.put_slice(&DATA[..100]),
    |out| out.put_bytes(7, 100),
    |out| (0..100).for_each(|n| out.put_u8(n)),
    |out| {
      (0..12).for_each(|n| out.put_u64(n));
      out.put_u32(1);
    },
    |out| out.put(&DATA[..100]),
    |out| out.try_put(&mut &DATA[..100]).unwrap(),
    |out| {
      while out.has_remaining_mut() {
        let chunk = out.chunk_mut();
        let len = chunk.len();
        chunk.copy_from_slice(&DATA[..len]);
        // SAFETY: The chunk's bytes were just written.
        unsafe { out.advance_mut(len) };
      }
    },
  ];
  for write in WRITES {
    let book = Book::new();
    let mut buffer = BytesMut::new_in(book.ledger());
    buffer.try_reserve(100).unwrap();
    let asked = book.requests();
    book.refuse(Some(0));
    let mut out = (&mut buffer).limit(100);
    write(&mut out);
    assert_eq!(
      out.try_put_u8(1),
      Err(TryPutError {
        requested: 1,
        available: 0
      })
    );
    assert_eq!((buffer.len(), book.requests()), (100, asked));
    drop(buffer);
    book.check();
  }
}

#[cfg(all(feature = "std", not(miri), not(target_arch = "wasm32")))]
#[test]
fn a_refused_write_ends_the_process() {
  const NAME: &str = "PACKVEC_REFUSED_WRITE";
  const WRITES: [fn(&mut BytesMut<Ledger>); 4] = [
    |buffer| buffer.put_slice(&DATA[..100]),
    |buffer| {
      let _ = buffer.try_put_slice(&DATA[..100]);
    },
    |buffer| buffer.put(&DATA[..100]),
    |buffer| {
      buffer.put_bytes(0, buffer.capacity() - buffer.len());
      let _ = buffer.chunk_mut();
    },
  ];
  if let Ok(write) = std::env::var(NAME) {
    let book = Book::new();
    let mut buffer = BytesMut::new_in(book.ledger());
    book.refuse(Some(0));
    WRITES[write.parse::<usize>().unwrap()](&mut buffer);
    // The write came back, which the parent reports.
    std::process::exit(0);
  }
  for write in 0..WRITES.len() {
    let child = std::process::Command::new(std::env::current_exe().unwrap())
      .args(["--exact", "a_refused_write_ends_the_process", "--nocapture"])
      .env(NAME, write.to_string())
      .output()
      .unwrap();
    let said = String::from_utf8_lossy(&child.stderr);
    assert!(!child.status.success(), "write {write} came back");
    assert!(
      said.contains("memory allocation of"),
      "write {write}: {said}"
    );
  }
}

// ---- `bytes` ----

#[cfg(all(feature = "bytes", packvec_atomic, not(target_arch = "wasm32")))]
#[test]
fn an_arenas_handle_becomes_a_bytes_and_goes_to_another_thread() {
  use packvec::{Bytes, Utf8Bytes, Utf8BytesMut};
  const TEXT: &str = "a string that is longer than every handle holds inline, by a good margin";
  // The place of the text, and the `bytes::Bytes` that the handle over it became.
  type Convert = fn(Ledger) -> (*const u8, bytes::Bytes);
  const FROM: [Convert; 4] = [
    |alloc| {
      let handle = Bytes::copy_from_slice_in(TEXT.as_bytes(), alloc);
      (handle.as_ptr(), handle.into())
    },
    |alloc| {
      let buffer = BytesMut::try_copy_from_slice_in(TEXT.as_bytes(), alloc).unwrap();
      (buffer.as_ptr(), buffer.into())
    },
    |alloc| {
      let handle = Utf8Bytes::copy_from_str_in(TEXT, alloc);
      (handle.as_str().as_ptr(), handle.into())
    },
    |alloc| {
      let buffer = Utf8BytesMut::try_copy_from_str_in(TEXT, alloc).unwrap();
      (buffer.as_str().as_ptr(), buffer.into())
    },
  ];
  for from in FROM {
    let book = Book::new();
    let (place, shared) = from(book.ledger());
    assert_eq!((shared.as_ptr(), &shared[..]), (place, TEXT.as_bytes()));
    assert!(book.live_blocks() > 0);
    std::thread::scope(|scope| {
      for start in 0..3 {
        let part = shared.slice(start..);
        scope.spawn(move || assert_eq!(part, TEXT.as_bytes()[start..]));
      }
      drop(shared);
    });
    book.check();
  }
  // Too short for a block, so there is nothing for the `bytes::Bytes` to own.
  let book = Book::new();
  let short = bytes::Bytes::from(Bytes::copy_from_slice_in(b"short", book.ledger()));
  assert_eq!(&short[..], b"short");
  book.check();
}
