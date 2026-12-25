//! The `vitrina` integration: `Viewable`, `ViewableMut`, `ConstViewableMut`, and
//! `ConstOptionViewableMut` across every vector, slice, and UTF-8 handle, and `Layer` and `Nested`
//! on the vector handles.

#![cfg(feature = "vitrina")]

use packvec::{
  Bytes, BytesMut, BytesMutN, BytesN, ThinVec, Utf8Bytes, Utf8BytesMut, Utf8BytesMutN, Utf8BytesN,
  Vec as PackVec, VecMut, VecMutN, VecN,
};
#[cfg(any(feature = "std", feature = "alloc"))]
use packvec::{LocalThinVec, LocalVec, LocalVecN};
use vitrina::{ConstOptionViewableMut, ConstViewableMut, Nested, Viewable, ViewableMut, layer};

const WORD: usize = size_of::<usize>();

macro_rules! cview_mut {
  ($t:ty, $v:expr) => {
    <<$t as ConstViewableMut>::ViewerMut>::view_mut(&<$t as ConstViewableMut>::VIEWER_MUT, $v)
  };
}

macro_rules! cview_ref_mut {
  ($t:ty, $v:expr) => {
    <<$t as ConstViewableMut>::ViewerMut>::view_ref_mut(&<$t as ConstViewableMut>::VIEWER_MUT, $v)
  };
}

fn assert_const_mut<T: Viewable + ViewableMut + ConstViewableMut + ConstOptionViewableMut>() {}
fn assert_runtime<T: Viewable + ViewableMut>() {}

const fn bytes_view_mut(value: &mut Bytes) -> &mut Bytes {
  cview_mut!(Bytes, value)
}

const fn bytes_view_ref_mut(value: &mut Bytes) -> &mut Bytes {
  cview_ref_mut!(Bytes, value)
}

const fn maybe_bytes_view_mut(value: &mut Option<Bytes>) -> Option<&mut Bytes> {
  cview_mut!(Option<Bytes>, value)
}

const fn maybe_bytes_view_ref_mut(value: &mut Option<Bytes>) -> Option<&mut Bytes> {
  cview_ref_mut!(Option<Bytes>, value)
}

const fn utf8_view_mut(value: &mut Utf8Bytes) -> &mut Utf8Bytes {
  cview_mut!(Utf8Bytes, value)
}

const fn maybe_utf8_view_mut(value: &mut Option<Utf8Bytes>) -> Option<&mut Utf8Bytes> {
  cview_mut!(Option<Utf8Bytes>, value)
}

const fn thin_view_mut(value: &mut ThinVec<u16>) -> &mut ThinVec<u16> {
  cview_mut!(ThinVec<u16>, value)
}

const fn maybe_thin_view_mut(value: &mut Option<ThinVec<u16>>) -> Option<&mut ThinVec<u16>> {
  cview_mut!(Option<ThinVec<u16>>, value)
}

#[cfg(any(feature = "std", feature = "alloc"))]
const fn local_vec_view_mut(value: &mut LocalVec<u8>) -> &mut LocalVec<u8> {
  cview_mut!(LocalVec<u8>, value)
}

#[cfg(any(feature = "std", feature = "alloc"))]
const fn maybe_local_vec_view_mut(value: &mut Option<LocalVec<u8>>) -> Option<&mut LocalVec<u8>> {
  cview_mut!(Option<LocalVec<u8>>, value)
}

#[cfg(any(feature = "std", feature = "alloc"))]
const fn local_thin_view_mut(value: &mut LocalThinVec<u16>) -> &mut LocalThinVec<u16> {
  cview_mut!(LocalThinVec<u16>, value)
}

#[cfg(any(feature = "std", feature = "alloc"))]
const fn maybe_local_thin_view_mut(
  value: &mut Option<LocalThinVec<u16>>,
) -> Option<&mut LocalThinVec<u16>> {
  cview_mut!(Option<LocalThinVec<u16>>, value)
}

#[test]
fn trait_bounds_cover_all_handles_and_budgets() {
  assert_const_mut::<Bytes>();
  assert_const_mut::<BytesN<0>>();
  assert_const_mut::<BytesN<WORD>>();
  assert_const_mut::<BytesN<64>>();
  assert_const_mut::<PackVec<u32>>();
  assert_const_mut::<VecN<u32, 64>>();
  assert_const_mut::<ThinVec<u8>>();
  assert_const_mut::<Utf8Bytes>();
  assert_const_mut::<Utf8BytesN<0>>();
  assert_const_mut::<Utf8BytesN<WORD>>();
  assert_const_mut::<Utf8BytesN<64>>();

  assert_runtime::<BytesMut>();
  assert_runtime::<BytesMutN<0>>();
  assert_runtime::<BytesMutN<WORD>>();
  assert_runtime::<BytesMutN<64>>();
  assert_runtime::<VecMut<u32>>();
  assert_runtime::<VecMutN<u32, 64>>();
  assert_runtime::<Utf8BytesMut>();
  assert_runtime::<Utf8BytesMutN<0>>();
  assert_runtime::<Utf8BytesMutN<WORD>>();
  assert_runtime::<Utf8BytesMutN<64>>();

  #[cfg(any(feature = "std", feature = "alloc"))]
  {
    assert_const_mut::<LocalVec<u8>>();
    assert_const_mut::<LocalVecN<u32, 64>>();
    assert_const_mut::<LocalThinVec<u8>>();
  }
}

#[test]
fn vec_and_bytes_views() {
  let mut bytes = Bytes::from_static(b"hello");
  let view: &[u8] = bytes.view();
  assert_eq!(view, b"hello");
  assert_eq!(bytes.view_ref().as_slice(), b"hello");
  bytes_view_mut(&mut bytes).advance(1);
  assert_eq!(bytes.view(), b"ello");
  bytes_view_ref_mut(&mut bytes).advance(1);
  assert_eq!(bytes.view(), b"llo");
  bytes.view_mut().advance(1);
  assert_eq!(bytes.view(), b"lo");
  bytes.view_ref_mut().advance(1);
  assert_eq!(bytes.view(), b"o");

  let mut maybe = Some(bytes);
  assert_eq!(maybe.view(), Some(&b"o"[..]));
  assert_eq!(maybe.view_ref().map(Bytes::as_slice), Some(&b"o"[..]));
  assert_eq!(maybe_bytes_view_mut(&mut maybe).map(|b| b.len()), Some(1));
  assert_eq!(
    maybe_bytes_view_ref_mut(&mut maybe).map(|b| b.len()),
    Some(1)
  );
  let mut none: Option<Bytes> = None;
  assert_eq!(none.view(), None);
  assert!(maybe_bytes_view_mut(&mut none).is_none());

  let mut inline = VecN::<u16, 64>::try_inline_from_slice(&[10, 20, 30]).unwrap();
  assert_eq!(inline.view(), &[10, 20, 30]);
  inline.view_mut().advance(1);
  assert_eq!(inline.view(), &[20, 30]);

  let empty_u0 = BytesN::<0>::empty();
  assert_eq!(empty_u0.view(), b"");
}

#[test]
fn vec_mut_and_bytes_mut_views() {
  let mut buf = BytesMut::try_inline_from_slice(b"ab").unwrap();
  assert_eq!(buf.view(), b"ab");
  assert_eq!(buf.view_ref().as_slice(), b"ab");
  let slice: &mut [u8] = buf.view_mut();
  slice[0] = b'x';
  assert_eq!(buf.as_slice(), b"xb");
  buf.view_ref_mut().advance(1);
  assert_eq!(buf.view(), b"b");

  let mut maybe = Some(buf);
  assert_eq!(maybe.view(), Some(&b"b"[..]));
  maybe.view_mut().unwrap()[0] = b'z';
  assert_eq!(maybe.view(), Some(&b"z"[..]));
  let mut none: Option<BytesMut> = None;
  assert_eq!(none.view(), None);
  assert!(none.view_mut().is_none());

  let mut typed = VecMutN::<u32, 64>::try_inline_from_slice(&[1, 2, 3]).unwrap();
  typed.view_mut()[1] = 99;
  assert_eq!(typed.view(), &[1, 99, 3]);
}

#[test]
fn utf8_vec_and_utf8_bytes_views() {
  let mut text = Utf8Bytes::from_static("BTC-USD");
  let view: &str = text.view();
  assert_eq!(view, "BTC-USD");
  assert_eq!(text.view_ref().as_str(), "BTC-USD");
  utf8_view_mut(&mut text).truncate(3);
  assert_eq!(text.view(), "BTC");
  text.view_ref_mut().clear();
  assert_eq!(text.view(), "");

  let mut maybe = Some(Utf8Bytes::try_inline_from_str("ETH").unwrap());
  assert_eq!(maybe.view(), Some("ETH"));
  assert_eq!(maybe_utf8_view_mut(&mut maybe).map(|s| s.len()), Some(3));
  let mut none: Option<Utf8Bytes> = None;
  assert_eq!(none.view(), None);
  assert!(maybe_utf8_view_mut(&mut none).is_none());

  let inline = Utf8BytesN::<WORD>::try_inline_from_str("ok").unwrap();
  assert_eq!(inline.view(), "ok");
}

#[test]
fn utf8_vec_mut_views() {
  let mut text = Utf8BytesMut::try_inline_from_str("abc").unwrap();
  assert_eq!(text.view(), "abc");
  assert_eq!(text.view_ref().as_str(), "abc");
  let mutable: &mut str = text.view_mut();
  mutable.make_ascii_uppercase();
  assert_eq!(text.view(), "ABC");
  text.view_ref_mut().truncate(2);
  assert_eq!(text.view(), "AB");

  let mut maybe = Some(text);
  assert_eq!(maybe.view(), Some("AB"));
  maybe.view_mut().unwrap().make_ascii_lowercase();
  assert_eq!(maybe.view(), Some("ab"));
  let mut none: Option<Utf8BytesMut> = None;
  assert_eq!(none.view(), None);
  assert!(none.view_mut().is_none());
}

#[test]
fn thin_vec_empty_views() {
  let mut empty = ThinVec::<u16>::empty();
  let view: &[u16] = empty.view();
  assert!(view.is_empty());
  assert!(empty.view_ref().is_empty());
  assert!(thin_view_mut(&mut empty).is_empty());
  assert!(empty.view_ref_mut().is_empty());

  let mut maybe = Some(empty);
  assert_eq!(maybe.view(), Some(&[] as &[u16]));
  assert!(maybe_thin_view_mut(&mut maybe).is_some());
  let mut none: Option<ThinVec<u16>> = None;
  assert_eq!(none.view(), None);
  assert!(maybe_thin_view_mut(&mut none).is_none());
}

#[cfg(packvec_atomic)]
#[test]
fn shared_heap_handles_views() {
  let long_text = "a shared heap utf8 string well past the inline capacity threshold";
  let utf8 = Utf8Bytes::copy_from_str(long_text);
  assert_eq!(utf8.view(), long_text);

  let mut thin = ThinVec::from([10_u16, 20, 30]);
  assert_eq!(thin.view(), &[10, 20, 30]);
  assert_eq!(thin.view_ref().len(), 3);
  let taken = thin_view_mut(&mut thin).take();
  assert_eq!(taken.view(), &[10, 20, 30]);
  assert!(thin.view().is_empty());

  let mut maybe_thin = Some(taken);
  assert_eq!(maybe_thin.view(), Some(&[10_u16, 20, 30][..]));
  assert_eq!(
    maybe_thin_view_mut(&mut maybe_thin).map(|t| t.len()),
    Some(3)
  );
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn local_and_heap_mut_views() {
  use std::rc::Rc;

  let mut local = LocalVec::from_rc(Rc::from(&b"local"[..]));
  assert_eq!(local.view(), b"local");
  assert_eq!(local.view_ref().as_slice(), b"local");
  local_vec_view_mut(&mut local).advance(2);
  assert_eq!(local.view(), b"cal");

  let mut maybe_local = Some(local);
  assert_eq!(maybe_local.view(), Some(&b"cal"[..]));
  assert_eq!(
    maybe_local_vec_view_mut(&mut maybe_local).map(|v| v.len()),
    Some(3)
  );

  let mut local_thin = LocalThinVec::from([7_u16, 8, 9]);
  assert_eq!(local_thin.view(), &[7, 8, 9]);
  assert_eq!(local_thin.view_ref().len(), 3);
  let taken = local_thin_view_mut(&mut local_thin).take();
  assert_eq!(taken.view(), &[7, 8, 9]);
  assert!(local_thin.view().is_empty());

  let mut maybe_local_thin = Some(taken);
  assert_eq!(maybe_local_thin.view(), Some(&[7_u16, 8, 9][..]));
  assert_eq!(
    maybe_local_thin_view_mut(&mut maybe_local_thin).map(|t| t.len()),
    Some(3)
  );

  let long = "x".repeat(128);
  let mut heap_utf8 = Utf8BytesMut::from(long);
  heap_utf8.view_mut().make_ascii_uppercase();
  assert_eq!(heap_utf8.view(), "X".repeat(128).as_str());

  let mut heap_vec = VecMut::<u8>::from(&[1_u8; 128][..]);
  heap_vec.view_mut()[0] = 42;
  assert_eq!(heap_vec.view()[0], 42);
  assert_eq!(heap_vec.view().len(), 128);

  let mut non_copy = VecMutN::<String, 0>::from(vec!["one".to_owned(), "two".to_owned()]);
  non_copy.view_mut()[0].push('!');
  assert_eq!(non_copy.view(), &["one!".to_owned(), "two".to_owned()]);
}

fn list_of<I, L: Nested<Kind = layer::List, Inside = I>>() {}

#[test]
fn vector_handles_are_lists_of_their_elements() {
  list_of::<u8, Bytes>();
  list_of::<u8, BytesN<0>>();
  list_of::<u32, VecN<u32, 64>>();
  list_of::<String, VecN<String, 0>>();
  list_of::<u8, BytesMut>();
  list_of::<String, VecMutN<String, 0>>();
  list_of::<u16, ThinVec<u16>>();

  #[cfg(any(feature = "std", feature = "alloc"))]
  {
    list_of::<u8, LocalVec<u8>>();
    list_of::<u16, LocalThinVec<u16>>();
  }
}

/// Calls `$check` with each kind of handle that can hold `1, 2, 3, 4` in this tier, and with the
/// elements of its window: all but the first, save for the thin handles, which have no `advance`.
macro_rules! each_window {
  ($check:ident) => {{
    let mut inline = VecN::<u32, 64>::try_inline_from_slice(&[1, 2, 3, 4]).unwrap();
    inline.advance(1);
    assert_eq!(inline.as_slice(), [2, 3, 4]);
    $check(&inline, inline.as_slice());

    let mut fixed = PackVec::<u32>::from_static(&[1, 2, 3, 4]);
    fixed.advance(1);
    assert_eq!(fixed.as_slice(), [2, 3, 4]);
    $check(&fixed, fixed.as_slice());

    let mut buffer = VecMutN::<u32, 64>::try_inline_from_slice(&[1, 2, 3, 4]).unwrap();
    buffer.advance(1);
    assert_eq!(buffer.as_slice(), [2, 3, 4]);
    $check(&buffer, buffer.as_slice());

    #[cfg(any(feature = "std", feature = "alloc"))]
    {
      let mut heap_buffer = VecMutN::<u32, 0>::from(vec![1, 2, 3, 4]);
      heap_buffer.advance(1);
      assert_eq!(heap_buffer.as_slice(), [2, 3, 4]);
      $check(&heap_buffer, heap_buffer.as_slice());

      let mut local = LocalVec::from_rc(std::rc::Rc::from(&[1_u32, 2, 3, 4][..]));
      local.advance(1);
      assert_eq!(local.as_slice(), [2, 3, 4]);
      $check(&local, local.as_slice());

      let local_thin = LocalThinVec::from([1_u32, 2, 3, 4]);
      assert_eq!(local_thin.as_slice(), [1, 2, 3, 4]);
      $check(&local_thin, local_thin.as_slice());
    }

    #[cfg(packvec_atomic)]
    {
      let mut shared = PackVec::<u32>::from(vec![1, 2, 3, 4]);
      shared.advance(1);
      assert_eq!(shared.as_slice(), [2, 3, 4]);
      $check(&shared, shared.as_slice());

      let thin = ThinVec::from([1_u32, 2, 3, 4]);
      assert_eq!(thin.as_slice(), [1, 2, 3, 4]);
      $check(&thin, thin.as_slice());
    }
  }};
}

fn walks_the_window<L: Nested<Inside = u32>>(handle: &L, window: &[u32]) {
  let mut seen = Vec::new();
  let stopped = Nested::visit(handle, &mut |&item| {
    seen.push(item);
    false
  });
  assert!(!stopped);
  assert_eq!(seen, window);
}

#[test]
fn visit_walks_the_window_front_to_back() {
  each_window!(walks_the_window);
}

fn stops_at_three<L: Nested<Inside = u32>>(handle: &L, window: &[u32]) {
  let mut seen = Vec::new();
  let stopped = Nested::visit(handle, &mut |&item| {
    seen.push(item);
    item == 3
  });
  assert!(stopped);
  let three = window.iter().position(|&item| item == 3).unwrap();
  assert_eq!(seen, &window[..=three]);
}

#[test]
fn visit_stops_at_the_first_true() {
  each_window!(stops_at_three);
}

fn lends_the_window<L: Nested<Inside = u32>>(handle: &L, window: &[u32]) {
  let mut seen = Vec::new();
  Nested::visit(handle, &mut |item| {
    seen.push(item);
    false
  });
  assert_eq!(seen.len(), window.len());
  for (lent, element) in seen.into_iter().zip(window) {
    assert!(std::ptr::eq(lent, element));
  }
}

#[test]
fn visit_lends_the_elements_themselves() {
  each_window!(lends_the_window);
}

fn visits_nothing<L: Nested>(handle: &L) {
  let stopped = Nested::visit(handle, &mut |_| panic!("an empty handle has no element"));
  assert!(!stopped);
}

#[test]
fn an_empty_handle_visits_nothing() {
  visits_nothing(&Bytes::new());
  visits_nothing(&BytesMut::new());
  visits_nothing(&ThinVec::<u8>::empty());

  #[cfg(any(feature = "std", feature = "alloc"))]
  {
    let mut local = LocalVec::from_rc(std::rc::Rc::from(&b"local"[..]));
    local.truncate(0);
    visits_nothing(&local);
  }
}
