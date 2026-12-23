//! Timed cells for the thin handles: `ThinVec<u8>` (`thin`) and `LocalThinVec<u8>`
//! (`local_thin`).
//!
//! Ids are `thin/<op>/<label>/len_<n>`. What an operation makes is kept until after the time is
//! taken, so that no cell times a drop but `drop`. The vector that `from_vec` and `collect_vec`
//! consume, and the handle that `drop` drops, are made outside the time too.

use criterion::{Criterion, criterion_group, criterion_main};

#[cfg(packvec_atomic)]
mod handles {
  use criterion::{BatchSize, Bencher, BenchmarkGroup, Criterion, measurement::WallTime};
  use packvec::{LocalThinVec, ThinVec};
  use std::{
    hint::black_box,
    time::{Duration, Instant},
  };

  const BATCH_SIZE: usize = 64;
  // A counting sequence, so that half the bytes pass the filter.
  const CONTENTS: [u8; 64] = {
    let mut values = [0; 64];
    let mut i = 0;
    while i < values.len() {
      values[i] = i as u8;
      i += 1;
    }
    values
  };

  // Pins each timed result to a 32-byte boundary, as `storage.rs` does.
  #[repr(C, align(32))]
  struct Aligned<T>(#[allow(dead_code, reason = "held to be dropped later, and never read")] T);

  fn bench_operation<T>(b: &mut Bencher<'_>, mut operation: impl FnMut() -> T) {
    // Pre-touch the bounded output buffer before timing.
    let mut outputs = Vec::with_capacity(BATCH_SIZE);
    for _ in 0..BATCH_SIZE {
      outputs.push(Aligned(operation()));
    }
    black_box(&outputs);
    outputs.clear();

    b.iter_custom(|iterations| {
      let mut elapsed = Duration::ZERO;
      let mut remaining = iterations;
      while remaining != 0 {
        let count = remaining.min(BATCH_SIZE as u64) as usize;
        let start = Instant::now();
        for _ in 0..count {
          outputs.push(Aligned(operation()));
        }
        black_box(&outputs);
        elapsed += start.elapsed();
        outputs.clear();
        remaining -= count as u64;
      }
      elapsed
    });
  }

  trait Thin: Clone + From<Vec<u8>> + FromIterator<u8> {
    fn copy_of(values: &[u8]) -> Self;
  }

  impl Thin for ThinVec<u8> {
    fn copy_of(values: &[u8]) -> Self {
      Self::from_slice(values)
    }
  }

  impl Thin for LocalThinVec<u8> {
    fn copy_of(values: &[u8]) -> Self {
      Self::from_slice(values)
    }
  }

  fn rows<T: Thin>(group: &mut BenchmarkGroup<'_, WallTime>, label: &str) {
    for len in [7, 64] {
      group.bench_function(format!("from_slice/{label}/len_{len}"), |b| {
        bench_operation(b, || T::copy_of(black_box(&CONTENTS[..len])));
      });
    }
    group.bench_function(format!("from_vec/{label}/len_64"), |b| {
      b.iter_batched(
        || CONTENTS.to_vec(),
        |values| T::from(black_box(values)),
        BatchSize::SmallInput,
      );
    });
    group.bench_function(format!("collect_vec/{label}/len_64"), |b| {
      b.iter_batched(
        || CONTENTS.to_vec(),
        |values| {
          black_box(values)
            .into_iter()
            .map(|byte| byte ^ 1)
            .collect::<T>()
        },
        BatchSize::SmallInput,
      );
    });
    group.bench_function(format!("collect_filter/{label}/len_64"), |b| {
      bench_operation(b, || {
        black_box(&CONTENTS)
          .iter()
          .copied()
          .filter(|byte| byte & 1 == 0)
          .collect::<T>()
      });
    });
    let source = T::copy_of(&CONTENTS);
    group.bench_function(format!("clone/{label}/len_64"), |b| {
      bench_operation(b, || T::clone(black_box(&source)));
    });
    group.bench_function(format!("drop/{label}/len_64"), |b| {
      b.iter_batched(
        || T::copy_of(&CONTENTS),
        |handle| drop(black_box(handle)),
        BatchSize::SmallInput,
      );
    });
  }

  pub fn benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("thin");
    rows::<ThinVec<u8>>(&mut group, "thin");
    rows::<LocalThinVec<u8>>(&mut group, "local_thin");
    group.finish();
  }
}

fn benchmarks(c: &mut Criterion) {
  #[cfg(packvec_atomic)]
  handles::benchmarks(c);
  #[cfg(not(packvec_atomic))]
  let _ = c;
}

criterion_group!(benches, benchmarks);
criterion_main!(benches);
