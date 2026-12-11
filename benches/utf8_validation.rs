//! Criterion benchmarks for UTF-8 validation through [`packvec::Utf8Bytes::from_utf8`] and
//! [`packvec::Utf8BytesMut::from_utf8`].
//!
//! Covers short inline (`16 B`, `30 B`), medium (`256 B`, `1 KiB`), and large (`64 KiB`) ASCII and
//! multibyte UTF-8 payloads. `Utf8Bytes::from_utf8` clones a pre-built `Bytes` handle (inline copy
//! for inline sizes, shared reference-count increment for heap sizes), and
//! `Utf8BytesMut::from_utf8` round-trips a pre-built `BytesMut` through `into_bytes()` so the timed
//! loop measures UTF-8 validation and handle wrapping rather than heap allocator churn.

use criterion::{Criterion, criterion_group, criterion_main};

#[cfg(packvec_atomic)]
mod bench_impl {
  use criterion::{BenchmarkGroup, BenchmarkId, Criterion, Throughput, measurement::WallTime};
  use packvec::{Bytes, BytesMut, Utf8Bytes, Utf8BytesMut};
  use std::{hint::black_box, vec::Vec as StdVec};

  const SIZES: [usize; 5] = [16, 30, 256, 1024, 65536];
  const MULTIBYTE_UNIT_13: &[u8; 13] = b"a\xc3\xa9\xe4\xb8\xad\xf0\x9f\xa6\x80\xc3\x9f-";

  fn make_ascii_payload(len: usize) -> StdVec<u8> {
    (0..len).map(|i| b'!' + ((i % 94) as u8)).collect()
  }

  fn make_multibyte_payload(len: usize) -> StdVec<u8> {
    let mut out = StdVec::with_capacity(len);
    while out.len() + MULTIBYTE_UNIT_13.len() <= len {
      out.extend_from_slice(MULTIBYTE_UNIT_13);
    }
    while out.len() < len {
      out.push(b'x');
    }
    out
  }

  fn register_kind(
    group: &mut BenchmarkGroup<'_, WallTime>,
    kind: &str,
    build: fn(usize) -> StdVec<u8>,
  ) {
    for size in SIZES {
      let raw_vec = build(size);
      assert_eq!(raw_vec.len(), size);
      let expected_str = core::str::from_utf8(&raw_vec).expect("benchmark payload is valid UTF-8");

      group.throughput(Throughput::Bytes(size as u64));

      let shared_bytes = Bytes::copy_from_slice(&raw_vec);
      let checked_ro = Utf8Bytes::from_utf8(shared_bytes.clone()).expect("valid Utf8Bytes");
      assert_eq!(checked_ro.as_str(), expected_str);
      drop(checked_ro);

      let ro_fn = format!("utf8_bytes_from_utf8/{kind}");
      group.bench_with_input(BenchmarkId::new(ro_fn, size), &shared_bytes, |b, source| {
        b.iter(|| {
          let input = black_box(source.clone());
          Utf8Bytes::from_utf8(input).expect("pre-validated benchmark payload")
        });
      });

      let prebuilt_mut = BytesMut::from(raw_vec.as_slice());
      let checked_rw = Utf8BytesMut::from_utf8(prebuilt_mut).expect("valid Utf8BytesMut");
      assert_eq!(checked_rw.as_str(), expected_str);
      let mut slot = Some(checked_rw.into_bytes());

      let rw_fn = format!("utf8_bytes_mut_from_utf8/{kind}");
      group.bench_function(BenchmarkId::new(rw_fn, size), |b| {
        b.iter(|| {
          let input = black_box(slot.take().expect("buffer restored every iteration"));
          let checked =
            black_box(Utf8BytesMut::from_utf8(input).expect("pre-validated benchmark payload"));
          slot = Some(checked.into_bytes());
        });
      });
      black_box(&slot);
    }
  }

  pub fn benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("utf8_validation");
    register_kind(&mut group, "ascii", make_ascii_payload);
    register_kind(&mut group, "multibyte", make_multibyte_payload);
    group.finish();
  }
}

fn benchmarks(c: &mut Criterion) {
  #[cfg(packvec_atomic)]
  bench_impl::benchmarks(c);
  #[cfg(not(packvec_atomic))]
  let _ = c;
}

criterion_group!(benches, benchmarks);
criterion_main!(benches);
