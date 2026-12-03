//! `UninitSlice`: the tests of `bytes` 1.12.2 (`tests/test_buf_mut.rs`) that cover it, and the
//! rest of its surface: its constructors, conversions, writes, range indexing and panics.

use core::{hint::black_box, mem::MaybeUninit, ops::Bound};
use packvec::{LengthMismatch, OutOfBounds, RangeOutOfBounds, buf::UninitSlice};
use std::panic::{AssertUnwindSafe, catch_unwind};

#[test]
#[should_panic]
fn write_byte_panics_if_out_of_bounds() {
  let mut data = *b"bar";

  // SAFETY: `data` is three bytes, owned here, and outlives the slice.
  let slice = unsafe { UninitSlice::from_raw_parts_mut(data.as_mut_ptr(), 3) };
  slice.write_byte(4, b'f');
}

#[test]
#[should_panic]
fn copy_from_slice_panics_if_different_length_1() {
  let mut data = *b"bar";

  // SAFETY: `data` is three bytes, owned here, and outlives the slice.
  let slice = unsafe { UninitSlice::from_raw_parts_mut(data.as_mut_ptr(), 3) };
  slice.copy_from_slice(b"a");
}

#[test]
#[should_panic]
fn copy_from_slice_panics_if_different_length_2() {
  let mut data = *b"bar";

  // SAFETY: `data` is three bytes, owned here, and outlives the slice.
  let slice = unsafe { UninitSlice::from_raw_parts_mut(data.as_mut_ptr(), 3) };
  slice.copy_from_slice(b"abcd");
}

#[test]
fn uninit_slice_surface() {
  let mut data = [0u8; 8];
  {
    let slice = UninitSlice::new(&mut data[..]);
    assert_eq!(slice.len(), 8);
    slice.write_byte(0, b'a');
    slice[1..3].copy_from_slice(b"bc");
    slice[3..=3].copy_from_slice(b"d");
    slice[..=4][4..].copy_from_slice(b"e");
    slice[5..][..1].copy_from_slice(b"f");
    slice[..][6..].copy_from_slice(b"gh");
    assert_eq!(slice[..2].len(), 2);
    assert_eq!(slice[2..].len(), 6);
    assert_eq!(slice[..].len(), 8);
    assert_eq!(slice[1..=2].len(), 2);
    assert_eq!(slice[..=0].len(), 1);
    assert_eq!(format!("{slice:?}"), "UninitSlice[...]");
  }
  assert_eq!(&data, b"abcdefgh");

  {
    let slice = UninitSlice::new(&mut data[..]);
    // SAFETY: The pointer is valid for eight bytes, and an initialized byte is written.
    unsafe { slice.as_mut_ptr().add(7).write(b'H') };
    // SAFETY: Only initialized bytes are written through the view.
    let view = unsafe { slice.as_uninit_slice_mut() };
    view[0] = MaybeUninit::new(b'A');
  }
  assert_eq!(&data, b"AbcdefgH");

  let mut uninit = [MaybeUninit::<u8>::uninit(); 4];
  {
    let slice: &mut UninitSlice = (&mut uninit[..]).into();
    slice.copy_from_slice(b"wxyz");
  }
  // SAFETY: Every byte was written above.
  let written = uninit.map(|byte| unsafe { byte.assume_init() });
  assert_eq!(&written, b"wxyz");

  let mut vector = Vec::<u8>::with_capacity(16);
  {
    let spare: &mut UninitSlice = vector.spare_capacity_mut().into();
    spare[..2].copy_from_slice(b"ok");
  }
  // SAFETY: The first two slots of the spare capacity were just initialized.
  unsafe { vector.set_len(2) };
  assert_eq!(vector, b"ok");

  let mut data = *b"raw";
  // SAFETY: `data` is three bytes, owned here, and outlives the slice.
  let slice = unsafe { UninitSlice::from_raw_parts_mut(data.as_mut_ptr(), data.len()) };
  slice.copy_from_slice(b"RAW");
  let slice: &mut UninitSlice = (&mut data[..]).into();
  assert_eq!(slice.len(), 3);
  assert_eq!(&data, b"RAW");
}

#[test]
fn uninit_slice_index_panics_out_of_bounds() {
  let mut data = [0u8; 3];
  let slice = UninitSlice::new(&mut data[..]);
  for operation in [
    &(|slice: &mut UninitSlice| {
      let _ = &slice[..4];
    }) as &dyn Fn(&mut UninitSlice),
    &|slice: &mut UninitSlice| {
      // A reversed range, from values the compiler cannot see.
      let _ = &mut slice[black_box(2)..black_box(1)];
    },
    &|slice: &mut UninitSlice| {
      let _ = &slice[4..];
    },
    &|slice: &mut UninitSlice| {
      let _ = &slice[..=3];
    },
    &|slice: &mut UninitSlice| slice.write_byte(3, 0),
  ] {
    assert!(catch_unwind(AssertUnwindSafe(|| operation(slice))).is_err());
  }
}

// Each twin refuses the inputs on which its method or index panics, and writes nothing then.
#[test]
fn uninit_slice_twins_refuse_where_the_methods_panic() {
  let mut data = *b"abc";
  let slice = UninitSlice::new(&mut data[..]);

  for index in [3, 4, usize::MAX] {
    assert_eq!(
      slice.try_write_byte(index, b'x'),
      Err(OutOfBounds::new(index, 3))
    );
    assert!(catch_unwind(AssertUnwindSafe(|| slice.write_byte(index, b'x'))).is_err());
  }
  assert_eq!(slice.try_write_byte(2, b'C'), Ok(()));

  for src in [&b"ab"[..], &b"abcd"[..], &b""[..]] {
    assert_eq!(
      slice.try_copy_from_slice(src),
      Err(LengthMismatch {
        expected: 3,
        found: src.len(),
      })
    );
    assert!(catch_unwind(AssertUnwindSafe(|| slice.copy_from_slice(src))).is_err());
  }

  assert_eq!(slice.try_index(..).map(UninitSlice::len), Ok(3));
  assert_eq!(slice.try_index(1..=2).map(UninitSlice::len), Ok(2));
  assert_eq!(slice.try_index(3..).map(UninitSlice::len), Ok(0));
  assert_eq!(
    slice.try_index(..4).map(UninitSlice::len),
    Err(RangeOutOfBounds::new(0, 4, 3))
  );
  assert_eq!(
    slice.try_index(4..).map(UninitSlice::len),
    Err(RangeOutOfBounds::new(4, 3, 3))
  );
  assert_eq!(
    slice.try_index(..=3).map(UninitSlice::len),
    Err(RangeOutOfBounds::new(0, 4, 3))
  );
  assert_eq!(
    slice
      .try_index(black_box(2)..black_box(1))
      .map(UninitSlice::len),
    Err(RangeOutOfBounds::new(2, 1, 3))
  );
  assert_eq!(
    slice.try_index(..=usize::MAX).map(UninitSlice::len),
    Err(RangeOutOfBounds::new(0, usize::MAX, 3))
  );

  slice.try_index_mut(..2).unwrap().copy_from_slice(b"AB");
  assert_eq!(
    slice.try_index_mut(1..4).map(|part| part.len()),
    Err(RangeOutOfBounds::new(1, 4, 3))
  );
  assert_eq!(
    slice
      .try_index((Bound::Excluded(0), Bound::Included(2)))
      .map(UninitSlice::len),
    Ok(2)
  );

  // An exhausted inclusive range indexes the empty range after its end, as slice indexing does.
  // Ending at the length, it is refused. Its bounds read differently across releases of the
  // standard library, so only the length the error reports is fixed.
  let mut exhausted = 3..=3;
  assert_eq!(exhausted.next(), Some(3));
  assert!(
    catch_unwind(AssertUnwindSafe(|| {
      let _ = &slice[exhausted.clone()];
    }))
    .is_err()
  );
  let refused = slice.try_index(exhausted.clone()).map(UninitSlice::len);
  assert_eq!(refused.map_err(|error| error.available), Err(3));
  let refused = slice.try_index_mut(exhausted).map(|part| part.len());
  assert_eq!(refused.map_err(|error| error.available), Err(3));
  let mut exhausted = 1..=1;
  assert_eq!(exhausted.next(), Some(1));
  assert_eq!(slice[exhausted.clone()].len(), 0);
  assert_eq!(slice.try_index(exhausted).map(UninitSlice::len), Ok(0));
  assert_eq!(&data, b"ABC");
}
