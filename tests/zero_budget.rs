//! The promise of the budget `U0`: a handle holds no element in itself, whatever is done with it, and
//! the elements stay where they are while handles over them are cloned, sliced, split and frozen.
//!
//! `tests/allocators.rs` runs every short sequence of operations over this budget too, and checks the
//! first half of the promise after each step.
#![cfg(packvec_atomic)]

use packvec::{Buf, BufMut, Utf8Vec, Utf8VecMut, Vec as Handle, VecMut, typenum::U0};
use std::sync::Arc;

type Shared = Handle<u8, U0>;
type Buffer = VecMut<u8, U0>;
type Text = Utf8Vec<U0>;
type TextBuffer = Utf8VecMut<U0>;

/// Lengths that the default budget holds inline, and one that it does not.
const LENGTHS: [usize; 5] = [1, 2, 3, 14, 100];

fn bytes(len: usize) -> Vec<u8> {
  (0..len).map(|i| b'a' + (i % 26) as u8).collect()
}

/// What each handle shows, and where.
trait View {
  fn shown(&self) -> &[u8];

  /// The address of the elements. None of them lies in the handle.
  #[track_caller]
  fn at(&self) -> *const u8 {
    let (elements, own) = (self.shown(), std::ptr::from_ref(self).addr());
    let own = own..own + size_of_val(self);
    assert!(elements.is_empty() || !own.contains(&elements.as_ptr().addr()));
    elements.as_ptr()
  }
}

impl View for Shared {
  fn shown(&self) -> &[u8] {
    self.as_slice()
  }
}
impl View for Buffer {
  fn shown(&self) -> &[u8] {
    self.as_slice()
  }
}
impl View for Text {
  fn shown(&self) -> &[u8] {
    self.as_bytes()
  }
}
impl View for TextBuffer {
  fn shown(&self) -> &[u8] {
    self.as_bytes()
  }
}

/// `handle` shows `len` elements at `base`, if it shows any.
#[track_caller]
fn stays(handle: &impl View, base: *const u8, len: usize) {
  assert_eq!(handle.shown().len(), len);
  assert!(handle.at() == base || len == 0);
}

#[test]
fn an_immutable_handle_holds_nothing_and_moves_nothing() {
  assert_eq!((Shared::INLINE_CAPACITY, Text::INLINE_CAPACITY), (0, 0));

  fn walk(handle: Shared) {
    let (base, len) = (handle.at(), handle.len());
    let (mid, end) = (len / 2, base.wrapping_add(len));
    let half = base.wrapping_add(mid);

    let clone = handle.clone();
    stays(&clone, base, len);
    let mut target = Shared::new();
    target.clone_from(&handle);
    stays(&target, base, len);
    stays(&handle.slice(mid..), half, len - mid);
    stays(&handle.try_slice(..mid).unwrap(), base, mid);
    stays(&handle.slice_ref(&handle[mid..]), half, len - mid);
    stays(&handle.try_slice_ref(&handle[..mid]).unwrap(), base, mid);

    let mut front = clone.clone();
    stays(&front.split_off(mid), half, len - mid);
    stays(&front, base, mid);
    let mut front = clone.clone();
    stays(&front.try_split_off(mid).unwrap(), half, len - mid);
    stays(&front, base, mid);
    let mut back = clone.clone();
    stays(&back.split_to(mid), base, mid);
    stays(&back, half, len - mid);
    let mut back = clone.clone();
    stays(&back.try_split_to(mid).unwrap(), base, mid);
    stays(&back, half, len - mid);

    let mut rest = clone.clone();
    rest.advance(mid);
    stays(&rest, half, len - mid);
    rest.try_advance(len - mid - 1).unwrap();
    stays(&rest, end.wrapping_sub(1), 1);
    let mut read = clone.clone();
    read.get_u8();
    stays(&read, base.wrapping_add(1), len - 1);
    let mut start = clone.clone();
    start.truncate(1);
    stays(&start, base, 1);
    start.clear();
    stays(&start, base, 0);

    // The handle moves, and the elements do not.
    let moved = Box::new(clone);
    stays(&*moved, base, len);
    stays(&handle, base, len);
  }

  for len in LENGTHS {
    let values = bytes(len);
    let mut roomy = Vec::with_capacity(len + 64);
    roomy.extend_from_slice(&values);
    walk(Shared::try_from_vec(values.clone()).unwrap());
    walk(Shared::try_from_vec(roomy.clone()).unwrap());
    walk(Shared::try_from_shared_vec(values.clone()).unwrap());
    walk(Shared::try_from_boxed_slice(values.clone().into()).unwrap());
    walk(Shared::try_from_arc(Arc::from(&*values)).unwrap());
    walk(Shared::from(values.clone()));
    walk(Shared::copy_from_slice(&values));
    walk(Shared::try_copy_from_slice(&values).unwrap());
    walk(Shared::copy_from_slice_in(&values, packvec::Global));
    walk(values.iter().copied().collect());
    walk(Shared::try_from_owner(values.clone()).ok().unwrap());
    // An owner that holds the elements in itself lies in a block of its own.
    walk(Shared::try_from_owner([7u8; 5]).ok().unwrap());
    walk(Shared::try_from_static(b"static").unwrap());
    walk(Buffer::from(roomy).freeze());

    // A handle that is alone turns into a buffer, and back, where the elements are.
    let handle = Shared::from(values.clone());
    let base = handle.at();
    let buffer = handle.try_into_mut().unwrap();
    stays(&buffer, base, len);
    let buffer = buffer.freeze().into_mut();
    stays(&buffer, base, len);
    let handle = buffer.try_freeze_shared().unwrap();
    stays(&handle, base, len);
    let vector = handle.try_into_vec().unwrap();
    assert_eq!(vector.as_ptr(), base);
  }
}

#[test]
fn a_buffer_holds_nothing_and_moves_nothing_that_has_room() {
  assert_eq!(
    (Buffer::INLINE_CAPACITY, TextBuffer::INLINE_CAPACITY),
    (0, 0)
  );

  for len in LENGTHS {
    let values = bytes(len);
    let fresh = || {
      let mut buffer = Buffer::with_capacity(len + 200);
      buffer.extend_from_slice(&values);
      let base = buffer.at();
      (buffer, base)
    };
    let mid = len / 2;

    let (mut front, base) = fresh();
    let back = front.split_off(mid);
    stays(&front, base, mid);
    stays(&back, base.wrapping_add(mid), len - mid);
    // Neighbours join where they lie.
    front.unsplit(back);
    stays(&front, base, len);
    let back = front.try_split_off(mid).unwrap();
    front.try_unsplit(back).ok().unwrap();
    stays(&front, base, len);
    let front_half = front.split_to(mid);
    stays(&front_half, base, mid);
    stays(&front, base.wrapping_add(mid), len - mid);
    let one = front.try_split_to(1).unwrap();
    stays(&one, base.wrapping_add(mid), 1);
    // The parts freeze while the others live.
    stays(&front_half.freeze(), base, mid);
    stays(&one.try_freeze().unwrap(), base.wrapping_add(mid), 1);
    let rest = front.split();
    stays(&rest, base.wrapping_add(mid + 1), len - mid - 1);
    assert!(front.is_empty());

    // Writes that have room, and reads.
    let (mut buffer, base) = fresh();
    let mut length = len;
    macro_rules! writes {
      ($($count:expr => $write:expr;)+) => {$(
        $write;
        length += $count;
        stays(&buffer, base, length);
      )+};
    }
    writes! {
      0 => buffer.reserve(100);
      0 => buffer.try_reserve(100).unwrap();
      2 => buffer.extend_from_slice(b"xy");
      2 => buffer.try_extend_from_slice(b"xy").unwrap();
      1 => buffer.extend(*b"z");
      1 => buffer.try_extend(*b"z").unwrap();
      1 => buffer.extend_from_within(..1);
      1 => buffer.try_extend_from_within(..1).unwrap();
      3 => buffer.put_slice(b"put");
      4 => buffer.put_u32(7);
      1 => buffer.try_write_fmt(format_args!("{}", 7)).unwrap();
      5 => buffer.resize(length + 5, 0);
      5 => buffer.try_resize(length + 5, 0).unwrap();
    }
    buffer.as_mut_slice()[0] = b'!';
    buffer.advance(1);
    stays(&buffer, base.wrapping_add(1), length - 1);
    buffer.try_advance(1).unwrap();
    stays(&buffer, base.wrapping_add(2), length - 2);
    buffer.truncate(3);
    stays(&buffer, base.wrapping_add(2), 3);

    // A copy lies elsewhere, and not in its handle.
    let copy = buffer.clone();
    assert_ne!(copy.at(), buffer.at());
    let mut target = Buffer::empty();
    target.clone_from(&buffer);
    assert_ne!(target.at(), buffer.at());
    // More than there is room for moves the elements, and not into the handle.
    buffer.resize(5000, 0);
    buffer.at();
    buffer.clear();
    buffer.put_u8(1);
    buffer.at();
    Buffer::zeroed(len).at();
    Buffer::try_copy_from_slice(&values).unwrap().at();
    values.iter().copied().collect::<Buffer>().at();
    Buffer::try_from_vec(values.clone()).unwrap().at();

    // A frame is a handle of the default budget. That of a handle lies where it lay, and a short one
    // of a buffer is a copy.
    let (buffer, base) = fresh();
    let mut handle = buffer.freeze();
    assert_eq!(handle.copy_to_bytes(1).as_slice().as_ptr(), base);
    let (mut buffer, base) = fresh();
    assert_ne!(buffer.copy_to_bytes(1).as_slice().as_ptr(), base);
  }
}

#[test]
fn a_string_holds_nothing_and_moves_nothing() {
  for len in LENGTHS {
    let string = String::from_utf8(bytes(len)).unwrap();
    let mid = len / 2;

    let text = Text::copy_from_str(&string);
    let base = text.at();
    let half = base.wrapping_add(mid);
    stays(&text.clone(), base, len);
    stays(&text.slice(mid..), half, len - mid);
    stays(&text.try_slice(..mid).unwrap(), base, mid);
    stays(&text.slice_ref(&text.as_str()[mid..]), half, len - mid);
    let mut front = text.clone();
    stays(&front.split_off(mid), half, len - mid);
    stays(&front, base, mid);
    let mut back = text.clone();
    stays(&back.split_to(mid), base, mid);
    stays(&back, half, len - mid);
    let mut rest = text.clone();
    rest.advance(mid);
    stays(&rest, half, len - mid);
    rest.truncate(1);
    stays(&rest, half, 1);
    rest.pop();
    stays(&rest, half, 0);
    drop((front, back, rest));

    let mut buffer = text.try_into_mut().ok().unwrap();
    stays(&buffer, base, len);
    let back = buffer.split_off(mid);
    stays(&back, half, len - mid);
    buffer.unsplit(back);
    stays(&buffer, base, len);
    let front = buffer.split_to(mid);
    stays(&front, base, mid);
    stays(&buffer.freeze(), half, len - mid);
    stays(&front.try_freeze().unwrap(), base, mid);

    let mut buffer = TextBuffer::with_capacity(len + 100);
    buffer.push_str(&string);
    let base = buffer.at();
    buffer.push('x');
    buffer.insert(0, 'y');
    buffer.insert_str(1, "zz");
    buffer.replace_range(0..1, "ab");
    buffer.remove(0);
    buffer.retain(|letter| letter != 'x');
    buffer.extend_from_within(..1);
    assert_eq!(buffer.at(), base);
    drop(buffer.drain(..1));
    buffer.at();
    buffer.slice(..1).at();
    Text::try_from_owner(string.clone()).unwrap().at();
    Text::try_from_static("static").unwrap().at();
    string.parse::<Text>().unwrap().at();
  }
}
