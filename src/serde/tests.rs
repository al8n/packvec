use super::*;
use serde_core::de::value::{Error as ValueError, SeqDeserializer};
use std::string::ToString;

// A sequence of `len` numbers whose size hint is unknown: `Filter` reports no exact length.
fn unhinted(len: u64) -> SeqDeserializer<impl Iterator<Item = u64>, ValueError> {
  SeqDeserializer::new((0..len).filter(|_| true))
}

// Without a hint, std's smallest capacity for a `u64` is 4, and growth doubles to 8 and then
// stops at the limit, 10, where doubling would reach 16.
#[test]
fn thin_seq_growth_stops_at_the_limit() {
  let values = collect_thin_seq::<u64, _>(unhinted(10), 10).unwrap();
  assert_eq!(values, (0..10).collect::<StdVec<_>>());
  assert!(values.capacity() <= 10);
}

#[test]
fn thin_seq_refuses_the_element_past_the_limit() {
  let error = collect_thin_seq::<u64, _>(unhinted(11), 10).unwrap_err();
  assert_eq!(
    error.to_string(),
    TryReserveError::CapacityOverflow.to_string()
  );
}
