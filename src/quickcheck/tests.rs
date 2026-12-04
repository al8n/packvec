use super::span;

#[test]
fn the_bound_scales_the_size_by_the_budget() {
  // The default size reaches twice the inline capacity, or the size itself where that is more.
  assert_eq!(span(100, 30, isize::MAX as usize), 100);
  assert_eq!(span(100, 8188, isize::MAX as usize), 16_378);
  // A smaller size makes a smaller bound, which is at least one.
  assert_eq!(span(1, 8188, isize::MAX as usize), 163);
  assert_eq!(span(1, 30, isize::MAX as usize), 1);
  assert_eq!(span(0, 8188, isize::MAX as usize), 1);
  // A handle that holds its inline bytes alone takes any length up to them.
  assert_eq!(span(100, 7, 7), 8);
  assert_eq!(span(usize::MAX, 7, 7), 8);
}

#[test]
fn the_bound_reaches_past_a_32_bit_product() {
  // 500,000 times 16,378 overflows 32 bits; the bound over 100 does not, and is the same on every
  // target.
  assert_eq!(span(500_000, 8188, i32::MAX as usize), 81_890_000);
  // The bound stops at the handle's limit, plus one.
  assert_eq!(
    span(usize::MAX, 8188, i32::MAX as usize),
    i32::MAX as usize + 1
  );
  assert_eq!(
    span(usize::MAX, 8188, isize::MAX as usize),
    isize::MAX as usize + 1
  );
}
