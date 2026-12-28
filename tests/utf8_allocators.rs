//! The string handles over a caller's allocator. `tests/allocators.rs` has the byte handles that they
//! wrap.
#![cfg(packvec_atomic)]

mod support;

use packvec::{
  BufMut, Bytes, BytesMut, ConversionErrorKind, TryReserveError, Utf8Bytes, Utf8BytesMut,
};
use support::{Book, Bump, Ledger, Token};

/// Longer than every handle holds inline, with characters of one to four bytes.
static LONG: &str = "zero one zwei drei vier fünf sechs sieben 八 neun zehn elf zwölf 🦀 the end";

#[test]
fn each_constructor_uses_the_allocator_it_is_given() {
  const HANDLES: [fn(&str, Ledger) -> Utf8Bytes<Ledger>; 3] = [
    Utf8Bytes::copy_from_str_in,
    |text, alloc| Utf8Bytes::try_copy_from_str_in(text, alloc).unwrap(),
    |text, alloc| {
      Utf8BytesMut::try_copy_from_str_in(text, alloc)
        .unwrap()
        .freeze()
    },
  ];
  const BUFFERS: [fn(&str, Ledger) -> Utf8BytesMut<Ledger>; 4] = [
    |text, alloc| {
      let mut buffer = Utf8BytesMut::new_in(alloc);
      buffer.push_str(text);
      buffer
    },
    |text, alloc| {
      let mut buffer = Utf8BytesMut::with_capacity_in(100, alloc);
      buffer.push_str(text);
      buffer
    },
    |text, alloc| {
      let mut buffer = Utf8BytesMut::try_with_capacity_in(100, alloc).unwrap();
      buffer.push_str(text);
      buffer
    },
    |text, alloc| Utf8BytesMut::try_copy_from_str_in(text, alloc).unwrap(),
  ];
  for text in ["", "é", LONG] {
    for make in HANDLES {
      let book = Book::new();
      let alloc = book.ledger();
      let id = alloc.id();
      let handle = make(text, alloc);
      assert_eq!(handle.as_str(), text);
      // A short string has no block, and has dropped the allocator.
      let kept = (text.len() > 40).then_some(id);
      assert_eq!(handle.allocator().map(Ledger::id), kept);
      drop(handle);
      book.check();
    }
    for make in BUFFERS {
      let book = Book::new();
      let alloc = book.ledger();
      let id = alloc.id();
      let buffer = make(text, alloc);
      assert_eq!((buffer.as_str(), buffer.allocator().id()), (text, id));
      drop(buffer);
      book.check();
    }
  }

  let book = Book::new();
  let empty = Utf8Bytes::new_in(book.ledger());
  let fixed = Utf8Bytes::from_static_in(LONG, book.ledger());
  let same = Utf8Bytes::try_from_static_in(LONG, book.ledger()).unwrap();
  assert!(empty.is_empty());
  for handle in [&empty, &fixed, &same] {
    assert!(handle.allocator().is_none());
  }
  assert_eq!(fixed.as_str().as_ptr(), LONG.as_ptr());
  assert_eq!((fixed.as_str(), same.as_str()), (LONG, LONG));
  book.check();

  let alloc = book.ledger();
  let id = alloc.id();
  let owned = Utf8Bytes::from_owner_in(LONG, alloc);
  assert_eq!(owned.as_str().as_ptr(), LONG.as_ptr());
  assert_eq!(owned.slice(5..8).as_str(), "one");
  assert_eq!(owned.allocator().map(Ledger::id), Some(id));
  assert_eq!(book.requests(), 1);
  drop(owned);
  book.check();
}

#[cfg(all(feature = "std", not(miri)))]
#[test]
fn a_string_never_touches_the_default_allocator() {
  let book = Book::new();
  let requests = allocation_counter::measure(|| {
    let mut buffer = Utf8BytesMut::try_copy_from_str_in(LONG, book.ledger()).unwrap();
    buffer.insert(0, 'ß');
    buffer.push_str(LONG);
    let part = buffer.slice(..60);
    let rest = buffer.split_off(LONG.len() + 2);
    let frozen = rest.freeze();
    assert_eq!(frozen.as_str(), LONG);
    let copy = Utf8Bytes::copy_from_str_in(&part, book.ledger());
    drop(copy.into_mut_in(book.ledger()));
  });
  assert_eq!(requests.count_total, 0);
  book.check();
}

#[test]
fn a_string_goes_through_its_life_in_an_arena() {
  let arena = Bump::new();
  let mut text = Utf8BytesMut::new_in(&arena);
  let mut model = String::new();
  macro_rules! both {
    ($($edit:tt)*) => {
      text.$($edit)*;
      model.$($edit)*;
      assert_eq!(text.as_str(), model);
    };
  }
  both!(push_str("aé"));
  assert_eq!(arena.live_blocks(), 0);
  both!(push_str(LONG));
  both!(insert(1, '🦀'));
  both!(insert_str(0, "two "));
  both!(replace_range(0..3, "drei"));
  both!(extend(['x', 'ü']));
  both!(retain(|ch| ch != 'e'));
  let removed: Vec<char> = text.drain(..2).collect();
  assert_eq!(removed, model.drain(..2).collect::<Vec<_>>());
  assert_eq!(text.as_str(), model);

  let at = model.find("si").unwrap();
  let (rest, rest_model) = (text.split_off(at), model.split_off(at));
  assert_eq!((text.as_str(), rest.as_str()), (&*model, &*rest_model));

  let frozen = text.freeze();
  assert_eq!(frozen.as_str(), model);
  let slice = frozen.slice(..model.len() - 1);
  // The slice still reads the block, so this is a copy.
  let mut thawed = frozen.into_mut_in(&arena);
  thawed.push('!');
  assert_eq!(slice.as_str(), &model[..model.len() - 1]);
  assert_eq!(thawed.as_str(), model + "!");
  // Alone, a handle gives its block back as a buffer.
  let base = rest.as_str().as_ptr();
  let rest = rest.freeze().try_into_mut_in(&arena).unwrap();
  assert_eq!(
    (rest.as_str().as_ptr(), rest.as_str()),
    (base, &*rest_model)
  );
  drop((slice, thawed, rest));
  assert_eq!(arena.live_blocks(), 0);
}

#[test]
fn a_buffer_without_a_clonable_allocator_still_edits() {
  // `Token` is not `Clone`.
  let mut text = Utf8BytesMut::new_in(Token::new());
  text.push('a');
  text.push_str(LONG);
  text.try_push('b').unwrap();
  text.try_push_str("cd").unwrap();
  assert_eq!(text.pop(), Some('d'));
  text.truncate(9);
  text.try_truncate(8).unwrap();
  text.insert(0, 'ß');
  text.retain(|ch| ch != 'z');
  assert_eq!(text.as_str(), "ßaero on");
  text.advance(2);
  text.unsplit(Utf8BytesMut::try_copy_from_str_in("!", Token::new()).unwrap());
  assert_eq!(text.drain(..1).collect::<String>(), "a");
  assert_eq!(text, *"ero on!");
  let mut other = Utf8BytesMut::try_copy_from_str_in(LONG, Token::new()).unwrap();
  other.clear();
  assert!(other.is_empty());
  assert_eq!(text.freeze().as_str(), "ero on!");
}

#[test]
fn a_slice_of_a_buffer_is_made_by_a_clone() {
  let book = Book::new();
  let buffer = Utf8BytesMut::try_copy_from_str_in(LONG, book.ledger()).unwrap();
  let part = buffer.slice(5..);
  assert_eq!(part.as_str(), &LONG[5..]);
  assert_ne!(part.allocator().id(), buffer.allocator().id());
  assert_eq!(
    book.maker(part.as_str().as_ptr()),
    Some(part.allocator().id())
  );
  drop((buffer, part));
  book.check();
}

#[test]
fn two_allocators_compare() {
  let arena = Bump::new();
  let ours = Utf8Bytes::copy_from_str_in(LONG, &arena);
  let theirs = Utf8Bytes::from(LONG);
  let buffer = Utf8BytesMut::try_copy_from_str_in(LONG, Token::new()).unwrap();
  assert_eq!(ours, theirs);
  assert_eq!(theirs, ours);
  assert_eq!(ours, buffer);
  assert_eq!(buffer, theirs);
  assert_eq!(ours, *LONG);
  assert_eq!(ours.partial_cmp(&theirs), Some(std::cmp::Ordering::Equal));
}

#[test]
fn refused_memory_leaves_the_text() {
  let book = Book::new();
  let refuse = || book.refuse(Some(0));

  for n in 0..2 {
    book.refuse(Some(n));
    let refused = Utf8BytesMut::try_with_capacity_in(100, book.ledger());
    assert_eq!(refused.unwrap_err(), TryReserveError::AllocError);
    book.refuse(Some(n));
    let refused = Utf8BytesMut::try_copy_from_str_in(LONG, book.ledger());
    assert_eq!(refused.unwrap_err(), TryReserveError::AllocError);
    book.check();
  }
  refuse();
  let refused = Utf8Bytes::try_copy_from_str_in(LONG, book.ledger());
  assert_eq!(refused.unwrap_err(), TryReserveError::AllocError);
  refuse();
  let error = Utf8Bytes::try_from_owner_in(LONG, book.ledger()).unwrap_err();
  assert_eq!(error.kind(), ConversionErrorKind::AllocError);
  assert_eq!(error.into_value(), LONG);
  book.check();

  // An exact buffer, so that each edit has to grow it.
  book.refuse(None);
  let mut text = Utf8BytesMut::try_copy_from_str_in(LONG, book.ledger()).unwrap();
  let base = text.as_str().as_ptr();
  assert_eq!(text.capacity(), LONG.len());
  refuse();
  assert!(text.try_reserve(1).is_err());
  refuse();
  assert!(text.try_push('x').is_err());
  refuse();
  assert!(text.try_push_str(LONG).is_err());
  refuse();
  assert!(text.try_insert_str(5, LONG).is_err());
  refuse();
  assert!(text.try_replace_range(0..1, LONG).is_err());
  assert_eq!((text.as_str(), text.as_str().as_ptr()), (LONG, base));

  refuse();
  let error = text.try_freeze().unwrap_err();
  assert_eq!(error.kind(), ConversionErrorKind::AllocError);
  let text = error.into_value();
  assert_eq!((text.as_str(), text.as_str().as_ptr()), (LONG, base));
  let handle = text.try_freeze().unwrap();
  refuse();
  let error = handle.try_into_mut_in(book.ledger()).unwrap_err();
  assert_eq!(error.kind(), ConversionErrorKind::AllocError);
  let handle = error.into_value();
  assert_eq!((handle.as_str(), handle.as_str().as_ptr()), (LONG, base));

  let peer = handle.clone();
  let error = handle.try_into_mut_in(book.ledger()).unwrap_err();
  assert_eq!(error.kind(), ConversionErrorKind::Shared);
  drop((error, peer));
  book.check();
}

#[test]
fn an_invalid_string_gives_its_handle_back() {
  let book = Book::new();
  let mut bad = LONG.as_bytes().to_vec();
  bad.push(0xff);

  let bytes = Bytes::copy_from_slice_in(&bad, book.ledger());
  let base = bytes.as_ptr();
  let error = Utf8Bytes::from_utf8(bytes).unwrap_err();
  assert_eq!(error.utf8_error().valid_up_to(), LONG.len());
  let mut bytes = error.into_bytes();
  assert_eq!((bytes.as_ptr(), bytes.as_slice()), (base, &*bad));
  bytes.truncate(LONG.len());
  let text = Utf8Bytes::try_from(bytes).unwrap();
  assert_eq!((text.as_str(), text.as_str().as_ptr()), (LONG, base));

  let buffer = BytesMut::try_copy_from_slice_in(&bad, book.ledger()).unwrap();
  let base = buffer.as_ptr();
  let buffer = Utf8BytesMut::from_utf8(buffer).unwrap_err().into_bytes();
  assert_eq!((buffer.as_ptr(), buffer.as_slice()), (base, &*bad));
  drop((text, buffer));
  book.check();
}

#[test]
fn a_std_vector_in_an_arena_takes_puts() {
  let arena = Bump::new();
  let mut values = Vec::<u8, _>::new_in(&arena);
  values.put_u16(0x6162);
  values.put_slice(b"cd");
  values.put(Bytes::from_static(b"efgh"));
  values.put_bytes(b'i', 60);
  assert_eq!(arena.live_blocks(), 1);
  let base = values.as_ptr();
  let bytes = Bytes::from(values);
  assert_eq!((bytes.as_ptr(), bytes.len()), (base, 68));
  assert_eq!(&bytes[..9], b"abcdefghi");
  drop(bytes);
  assert_eq!(arena.live_blocks(), 0);
}
