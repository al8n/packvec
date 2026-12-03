use super::*;

#[test]
fn a_standard_vector_reserves_exactly_where_doubling_passes_the_bound() {
  // The bound of a 32-bit target, checked on every target: a full vector of 2^30 bytes has
  // 2^30 - 1 bytes of `remaining_mut` left, and doubling it would ask for 2^31.
  let max = i32::MAX as usize;
  assert!(doubling_passes(1 << 30, max));
  assert!(!doubling_passes((1 << 30) - 1, max));

  // The bound of this target.
  let max = isize::MAX as usize;
  assert!(doubling_passes(max / 2 + 1, max));
  assert!(!doubling_passes(max / 2, max));
}

// A finite count falls by exactly the bytes taken. A count of `usize::MAX` can be a saturated
// one, which may stay there or fall by no more than the bytes taken; the first finite count is
// held to the exact fall.
#[test]
fn a_count_falls_by_the_bytes_taken() {
  assert!(fell_by(10, 7, 3));
  assert!(!fell_by(10, 8, 3));
  assert!(!fell_by(10, 6, 3));
  assert!(!fell_by(10, 11, 3));
  assert!(!fell_by(2, 0, 3));

  let max = usize::MAX;
  assert!(fell_by(max, max, 1));
  assert!(fell_by(max, max - 1, 1));
  assert!(fell_by(max, max - 3, 3));
  assert!(!fell_by(max, max - 2, 1));
  assert!(!fell_by(max - 1, max - 1, 1));
  assert!(fell_by(max - 1, max - 2, 1));
}

// The splitting of the vectored writes, on a bound of three bytes in place of the `u32::MAX` of
// Windows: a first chunk of seven bytes and a second of three.
#[cfg(feature = "std")]
#[test]
fn chunks_go_out_in_slices_that_one_io_slice_holds() {
  let empty: &[u8] = &[];
  let chunks: [&[u8]; 2] = [b"abcdefg", b"hij"];
  let mut dst = [IoSlice::new(empty); 5];

  assert_eq!(io_slices(&chunks, &mut dst, 3), 4);
  let parts: [&[u8]; 4] = [b"abc", b"def", b"g", b"hij"];
  for (slice, part) in dst.iter().zip(parts) {
    assert_eq!(&**slice, part);
  }

  // Where `dst` runs out inside the first chunk, no byte of the second goes out.
  for len in 0..=3 {
    assert_eq!(io_slices(&chunks, &mut dst[..len], 3), len);
  }
  assert_eq!(&*dst[2], b"g");

  // A bound past the lengths keeps each chunk whole, and an empty chunk writes nothing.
  assert_eq!(io_slices(&chunks, &mut dst, usize::MAX), 2);
  assert_eq!(&*dst[0], b"abcdefg");
  assert_eq!(io_slices(&[empty, &b"x"[..]], &mut dst, 3), 1);
  assert_eq!(&*dst[0], b"x");
  assert_eq!(io_slices(&[empty, empty], &mut dst, 3), 0);
}
