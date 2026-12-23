use criterion::{Criterion, criterion_group, criterion_main};

#[cfg(packvec_atomic)]
mod ownership {
  use bytes::Bytes;
  use criterion::{
    BatchSize, Bencher, BenchmarkGroup, BenchmarkId, Criterion, measurement::WallTime,
  };
  use packvec::{
    AssocInlineSize, DefaultSize, InlineSize, LocalVec, Vec, VecMut, VecMutN, VecN, WritableSize,
    typenum::Unsigned,
  };
  use std::vec::Vec as StdVec;
  use std::{hint::black_box, mem::size_of, ops::Range, rc::Rc};

  // A timed result is written to a stack temporary or an output slot whose alignment would
  // otherwise be only the ABI's; on some cores its address modulo 32 selects the speed of the
  // timed loop. Wrapping each result pins it to a 32-byte boundary, for every handle alike.
  #[repr(C, align(32))]
  struct Aligned<T>(T);

  // Padded control uses the same input Option and handle-output stride.
  const STRIDE: usize = 128;
  const BATCH: BatchSize = BatchSize::NumIterations(64);
  const CONTENTS: [u8; 64] = {
    let mut values = [0; 64];
    let mut i = 0;
    while i < values.len() {
      values[i] = i as u8;
      i += 1;
    }
    values
  };

  fn input(len: usize) -> StdVec<u8> {
    let mut values = StdVec::with_capacity(len);
    values.extend_from_slice(&CONTENTS[..len]);
    values
  }

  trait Handle: Clone + Sized {
    fn from_vec(values: StdVec<u8>) -> Result<Self, StdVec<u8>>;
    fn as_bytes(&self) -> &[u8];
    fn is_unique(&self) -> bool;
    fn range(&self, range: Range<usize>) -> Self;
    fn into_vec(self) -> StdVec<u8>;
  }

  impl<S: InlineSize> Handle for Vec<u8, S> {
    fn from_vec(values: StdVec<u8>) -> Result<Self, StdVec<u8>> {
      Self::try_from_vec(values).map_err(packvec::ConversionError::into_value)
    }
    fn as_bytes(&self) -> &[u8] {
      self.as_slice()
    }
    fn is_unique(&self) -> bool {
      Self::is_unique(self)
    }
    fn range(&self, range: Range<usize>) -> Self {
      self.slice(range)
    }
    fn into_vec(self) -> StdVec<u8> {
      self.try_into_vec().expect("unique vector")
    }
  }

  impl Handle for Bytes {
    fn from_vec(values: StdVec<u8>) -> Result<Self, StdVec<u8>> {
      Ok(Self::from(values))
    }
    fn as_bytes(&self) -> &[u8] {
      self.as_ref()
    }
    fn is_unique(&self) -> bool {
      Self::is_unique(self)
    }
    fn range(&self, range: Range<usize>) -> Self {
      self.slice(range)
    }
    fn into_vec(self) -> StdVec<u8> {
      StdVec::from(self)
    }
  }

  // `N = 0`'s own constructor, `From<std::vec::Vec<T>>`, which reaches `adopt_wide_vec` as `try_from_vec`
  // does. The row keeps the name it had when the constructor was `TryFrom<std::vec::Vec<T>>`. `Bytes` has no
  // fallible or shared-vector constructor: its nearest equivalent is `Bytes::from(std::vec::Vec<u8>)`, the
  // same body as its `from_vec`.
  trait Adopt: Handle {
    fn try_from_vec(values: StdVec<u8>) -> Result<Self, StdVec<u8>>;
  }

  impl Adopt for Vec<u8, packvec::typenum::U0> {
    fn try_from_vec(values: StdVec<u8>) -> Result<Self, StdVec<u8>> {
      Ok(Self::from(values))
    }
  }

  impl Adopt for Bytes {
    fn try_from_vec(values: StdVec<u8>) -> Result<Self, StdVec<u8>> {
      Ok(Self::from(values))
    }
  }

  fn bench(
    group: &mut BenchmarkGroup<'_, WallTime>,
    operation: &str,
    label: &str,
    len: usize,
    routine: impl FnMut(&mut Bencher<'_>),
  ) {
    group.bench_function(
      BenchmarkId::new(format!("{operation}/{label}"), format!("len_{len}")),
      routine,
    );
  }

  fn cases<T: Handle, const PAD: usize>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    label: &str,
    len: usize,
  ) {
    let stride = if PAD == 0 { size_of::<T>() } else { STRIDE };
    assert_eq!(size_of::<(T, [u8; PAD])>(), stride);
    assert_eq!(size_of::<(Option<T>, [u8; PAD])>(), stride);
    let values = input(len);
    let pointer = values.as_ptr();
    assert_eq!(values.capacity(), len);
    let source = match T::from_vec(values) {
      Ok(source) => source,
      Err(values) => {
        assert_eq!(values, &CONTENTS[..len]);
        assert_eq!(values.as_ptr(), pointer);
        assert_eq!(values.capacity(), len);
        eprintln!("budgets: {label}/len_{len} unrepresentable; skipped");
        return;
      }
    };
    assert_eq!(source.as_bytes(), &CONTENTS[..len]);
    if len != 0 {
      assert!(source.is_unique());
    }
    let peer = source.clone();
    assert_eq!(peer.as_bytes(), &CONTENTS[..len]);
    let bounds = if len > 1 { 1..len - 1 } else { 0..len };
    let window = source.range(bounds.clone());
    assert_eq!(window.as_bytes(), &CONTENTS[bounds.clone()]);
    drop(window);

    // Separately check the unique consuming path and retained allocation when
    // construction adopted the std::vec::Vec; inline storage is equally valid here.
    let values = input(len);
    let pointer = values.as_ptr();
    let unique = T::from_vec(values).expect("preflight accepted this input");
    let adopted = len != 0 && unique.as_bytes().as_ptr() == pointer;
    if len != 0 {
      assert!(unique.is_unique());
    }
    let mut slot = (Some(unique), [0u8; PAD]);
    let values = T::into_vec(slot.0.take().expect("unique input"));
    assert_eq!(values, &CONTENTS[..len]);
    assert!(values.capacity() >= len);
    if adopted {
      assert_eq!(values.as_ptr(), pointer);
      assert_eq!(values.capacity(), len);
    }

    bench(group, "from_vec", label, len, |b| {
      b.iter_batched(
        || input(len),
        |values| {
          black_box(Aligned((
            T::from_vec(black_box(values)).expect("representable input"),
            [0u8; PAD],
          )))
        },
        BATCH,
      );
    });
    bench(group, "warmed_clone", label, len, |b| {
      b.iter_batched_ref(
        || &source,
        |source| black_box(Aligned((T::clone(black_box(*source)), [0u8; PAD]))),
        BATCH,
      );
    });
    bench(group, "range", label, len, |b| {
      b.iter_batched_ref(
        || &source,
        |source| {
          black_box(Aligned((
            T::range(
              black_box(*source),
              black_box(bounds.start)..black_box(bounds.end),
            ),
            [0u8; PAD],
          )))
        },
        BATCH,
      );
    });
    bench(group, "consume", label, len, |b| {
      b.iter_batched_ref(
        || {
          (
            Some(T::from_vec(input(len)).expect("representable input")),
            [0u8; PAD],
          )
        },
        |slot| {
          black_box(Aligned(T::into_vec(black_box(
            slot.0.take().expect("unique input"),
          ))))
        },
        BATCH,
      );
    });
    black_box(&peer);
  }

  fn adopt_cases<T: Adopt, const PAD: usize>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    label: &str,
    len: usize,
  ) {
    let stride = if PAD == 0 { size_of::<T>() } else { STRIDE };
    assert_eq!(size_of::<(T, [u8; PAD])>(), stride);
    assert_eq!(size_of::<(Option<T>, [u8; PAD])>(), stride);
    let source = match T::try_from_vec(input(len)) {
      Ok(source) => source,
      Err(values) => {
        assert_eq!(values, &CONTENTS[..len]);
        eprintln!("budgets: try_from_vec {label}/len_{len} unrepresentable; skipped");
        return;
      }
    };
    assert_eq!(source.as_bytes(), &CONTENTS[..len]);
    if len != 0 {
      assert!(source.is_unique());
    }
    drop(source);

    bench(group, "try_from_vec", label, len, |b| {
      b.iter_batched(
        || input(len),
        |values| {
          black_box(Aligned((
            T::try_from_vec(black_box(values)).expect("representable input"),
            [0u8; PAD],
          )))
        },
        BATCH,
      );
    });
  }

  // `N = 0` and `Bytes` are the same size, so one padding serves both.
  fn adoption<const PAD: usize>(group: &mut BenchmarkGroup<'_, WallTime>) {
    let label = format!("n_0_handle_{}", size_of::<VecN<u8, 0>>());
    for len in [0, 7, 64] {
      adopt_cases::<VecN<u8, 0>, PAD>(group, &label, len);
      adopt_cases::<Bytes, PAD>(group, "bytes", len);
    }
  }

  fn assert_layout<const N: usize>()
  where
    [u8; N]: AssocInlineSize,
  {
    let expected = if N == 0 { size_of::<Bytes>() } else { N };
    assert_eq!(size_of::<VecN<u8, N>>(), expected);
    assert_eq!(size_of::<Option<VecN<u8, N>>>(), expected);
  }

  fn budget<const N: usize, const PAD: usize>(group: &mut BenchmarkGroup<'_, WallTime>)
  where
    [u8; N]: AssocInlineSize,
  {
    let label = format!("n_{N}_handle_{}", size_of::<VecN<u8, N>>());
    for len in [7, 64] {
      cases::<VecN<u8, N>, PAD>(group, &label, len);
    }
    if N == 0 {
      cases::<VecN<u8, N>, PAD>(group, &label, 0);
    }
    if N == size_of::<usize>() {
      cases::<VecN<u8, N>, PAD>(group, &label, 3);
    }
  }

  // The `try_*` twins against their panicking forms.
  //
  // One pair of rows per twin, on its success path: the panicking form and then the twin, with the
  // same input. An id's operation is `{form}/{method}`, `{form}` being the name of the panicking
  // method, so that the summary prints the two rows of a pair in adjacent columns. A twin's result
  // is unwrapped with `expect`. A group times one handle type at the default budget, and every
  // input holds `TWIN_LEN` elements: a shared heap window for `Vec` and `LocalVec`, and for
  // `VecMut` a heap buffer with room for as many again, so that no append grows it.
  const TWIN_LEN: usize = 64;
  const TWIN_AT: usize = TWIN_LEN / 2;
  const TWIN_RANGE: Range<usize> = 1..TWIN_LEN - 1;
  static TWIN_BYTES: [u8; TWIN_LEN] = CONTENTS;

  fn twin_label<H>() -> String {
    format!(
      "n_{}_handle_{}",
      <DefaultSize as Unsigned>::USIZE,
      size_of::<H>()
    )
  }

  fn twin(
    group: &mut BenchmarkGroup<'_, WallTime>,
    form: &str,
    method: &str,
    label: &str,
    routine: impl FnMut(&mut Bencher<'_>),
  ) {
    bench(group, &format!("{form}/{method}"), label, TWIN_LEN, routine);
  }

  // The timed closure and every row's operation carry `#[inline(always)]`. Criterion calls the
  // routine from two sites, so without the pin the compiler inlines a closure or leaves it out
  // by its size, and a twin's closure, larger by its `expect` path, is left out before its
  // panicking form's is. A pair then differs by one call, which a 4 ns row shows as tens of
  // percent.
  //
  // Times `operation` on a borrowed source, as `range` does.
  fn on_source<T: ?Sized, O>(b: &mut Bencher<'_>, source: &T, mut operation: impl FnMut(&T) -> O) {
    b.iter_batched_ref(
      || source,
      #[inline(always)]
      |source| black_box(Aligned(operation(black_box(*source)))),
      BATCH,
    );
  }

  // Times `operation` on a fresh input from `setup`. The input, like the output, drops after the
  // timing, as in `consume`.
  fn on_input<I, O>(
    b: &mut Bencher<'_>,
    setup: impl FnMut() -> I,
    mut operation: impl FnMut(&mut I) -> O,
  ) {
    b.iter_batched_ref(
      setup,
      #[inline(always)]
      |input| black_box(Aligned(operation(black_box(input)))),
      BATCH,
    );
  }

  fn vector_twins(c: &mut Criterion) {
    let label = twin_label::<Vec<u8>>();
    let bytes: &[u8] = &TWIN_BYTES;
    let values = input(TWIN_LEN);
    let pointer = values.as_ptr();
    let source = Vec::<u8>::try_from_vec(values).expect("the default budget adopts a vector");
    assert_eq!(source.as_slice().as_ptr(), pointer);
    // The first clone shares the allocation, so that no row pays for it.
    let peer = source.clone();
    let subset = &source.as_slice()[TWIN_RANGE];
    let mut group = c.benchmark_group("budgets_twins_vector");
    twin(&mut group, "advance", "advance", &label, |b| {
      on_input(
        b,
        || source.clone(),
        #[inline(always)]
        |handle| handle.advance(black_box(TWIN_AT)),
      );
    });
    twin(&mut group, "advance", "try_advance", &label, |b| {
      on_input(
        b,
        || source.clone(),
        #[inline(always)]
        |handle| handle.try_advance(black_box(TWIN_AT)).expect("in bounds"),
      );
    });
    twin(
      &mut group,
      "copy_from_slice",
      "copy_from_slice",
      &label,
      |b| {
        on_source(
          b,
          bytes,
          #[inline(always)]
          |values| Vec::<u8>::copy_from_slice(values),
        );
      },
    );
    twin(
      &mut group,
      "copy_from_slice",
      "try_copy_from_slice",
      &label,
      |b| {
        on_source(
          b,
          bytes,
          #[inline(always)]
          |values| Vec::<u8>::try_copy_from_slice(values).expect("shared storage holds the bytes"),
        );
      },
    );
    twin(&mut group, "slice", "slice", &label, |b| {
      on_source(
        b,
        &source,
        #[inline(always)]
        |source| source.slice(black_box(TWIN_RANGE.start)..black_box(TWIN_RANGE.end)),
      );
    });
    twin(&mut group, "slice", "try_slice", &label, |b| {
      on_source(
        b,
        &source,
        #[inline(always)]
        |source| {
          source
            .try_slice(black_box(TWIN_RANGE.start)..black_box(TWIN_RANGE.end))
            .expect("in bounds")
        },
      );
    });
    twin(&mut group, "slice_ref", "slice_ref", &label, |b| {
      on_source(
        b,
        &source,
        #[inline(always)]
        |source| source.slice_ref(black_box(subset)),
      );
    });
    twin(&mut group, "slice_ref", "try_slice_ref", &label, |b| {
      on_source(
        b,
        &source,
        #[inline(always)]
        |source| {
          source
            .try_slice_ref(black_box(subset))
            .expect("inside the source")
        },
      );
    });
    twin(&mut group, "split_off", "split_off", &label, |b| {
      on_input(
        b,
        || source.clone(),
        #[inline(always)]
        |handle| handle.split_off(black_box(TWIN_AT)),
      );
    });
    twin(&mut group, "split_off", "try_split_off", &label, |b| {
      on_input(
        b,
        || source.clone(),
        #[inline(always)]
        |handle| handle.try_split_off(black_box(TWIN_AT)).expect("in bounds"),
      );
    });
    twin(&mut group, "split_to", "split_to", &label, |b| {
      on_input(
        b,
        || source.clone(),
        #[inline(always)]
        |handle| handle.split_to(black_box(TWIN_AT)),
      );
    });
    twin(&mut group, "split_to", "try_split_to", &label, |b| {
      on_input(
        b,
        || source.clone(),
        #[inline(always)]
        |handle| handle.try_split_to(black_box(TWIN_AT)).expect("in bounds"),
      );
    });
    group.finish();
    black_box(&peer);
  }

  // A heap buffer of `TWIN_LEN` bytes with room for as many again.
  fn twin_buffer() -> VecMut<u8> {
    let mut values = StdVec::with_capacity(2 * TWIN_LEN);
    values.extend_from_slice(&TWIN_BYTES);
    VecMut::<u8>::try_from_vec(values).expect("the default budget adopts a vector")
  }

  // `twin_buffer` with the range to copy beside it. The bounds come from the batch, not from two
  // `black_box` slots in the timed closure. Two adjacent slots are reloaded as one pair, and an
  // Apple core stalls on a pair that straddles a 16-byte boundary behind its two stores, which
  // made the two forms differ by where the compiler happened to put the slots.
  fn twin_range_buffer() -> (VecMut<u8>, Range<usize>) {
    (twin_buffer(), black_box(0..TWIN_LEN))
  }

  fn vector_mut_twins(c: &mut Criterion) {
    let label = twin_label::<VecMut<u8>>();
    let bytes: &[u8] = &TWIN_BYTES;
    let buffer = twin_buffer();
    assert_eq!(buffer.as_slice(), bytes);
    assert!(buffer.capacity() >= 2 * TWIN_LEN);
    drop(buffer);
    let mut group = c.benchmark_group("budgets_twins_vector_mut");
    twin(&mut group, "advance", "advance", &label, |b| {
      on_input(
        b,
        twin_buffer,
        #[inline(always)]
        |buffer| buffer.advance(black_box(TWIN_AT)),
      );
    });
    twin(&mut group, "advance", "try_advance", &label, |b| {
      on_input(
        b,
        twin_buffer,
        #[inline(always)]
        |buffer| buffer.try_advance(black_box(TWIN_AT)).expect("in bounds"),
      );
    });
    twin(&mut group, "extend", "extend", &label, |b| {
      on_input(
        b,
        twin_buffer,
        #[inline(always)]
        |buffer| buffer.extend(black_box(bytes).iter().copied()),
      );
    });
    twin(&mut group, "extend", "try_extend", &label, |b| {
      on_input(
        b,
        twin_buffer,
        #[inline(always)]
        |buffer| {
          buffer
            .try_extend(black_box(bytes).iter().copied())
            .expect("room for the bytes")
        },
      );
    });
    twin(
      &mut group,
      "extend_from_slice",
      "extend_from_slice",
      &label,
      |b| {
        on_input(
          b,
          twin_buffer,
          #[inline(always)]
          |buffer| buffer.extend_from_slice(black_box(bytes)),
        );
      },
    );
    twin(
      &mut group,
      "extend_from_slice",
      "try_extend_from_slice",
      &label,
      |b| {
        on_input(
          b,
          twin_buffer,
          #[inline(always)]
          |buffer| {
            buffer
              .try_extend_from_slice(black_box(bytes))
              .expect("room for the bytes")
          },
        );
      },
    );
    twin(
      &mut group,
      "extend_from_within",
      "extend_from_within",
      &label,
      |b| {
        on_input(
          b,
          twin_range_buffer,
          #[inline(always)]
          |(buffer, range)| buffer.extend_from_within(range.clone()),
        );
      },
    );
    twin(
      &mut group,
      "extend_from_within",
      "try_extend_from_within",
      &label,
      |b| {
        on_input(
          b,
          twin_range_buffer,
          #[inline(always)]
          |(buffer, range)| {
            buffer
              .try_extend_from_within(range.clone())
              .expect("room for the bytes")
          },
        );
      },
    );
    twin(&mut group, "reserve", "reserve", &label, |b| {
      on_input(
        b,
        twin_buffer,
        #[inline(always)]
        |buffer| buffer.reserve(black_box(TWIN_LEN)),
      );
    });
    twin(&mut group, "reserve", "try_reserve", &label, |b| {
      on_input(
        b,
        twin_buffer,
        #[inline(always)]
        |buffer| {
          buffer
            .try_reserve(black_box(TWIN_LEN))
            .expect("room for the bytes")
        },
      );
    });
    twin(&mut group, "resize", "resize", &label, |b| {
      on_input(
        b,
        twin_buffer,
        #[inline(always)]
        |buffer| buffer.resize(black_box(2 * TWIN_LEN), black_box(7)),
      );
    });
    twin(&mut group, "resize", "try_resize", &label, |b| {
      on_input(
        b,
        twin_buffer,
        #[inline(always)]
        |buffer| {
          buffer
            .try_resize(black_box(2 * TWIN_LEN), black_box(7))
            .expect("room for the bytes")
        },
      );
    });
    twin(&mut group, "split_off", "split_off", &label, |b| {
      on_input(
        b,
        twin_buffer,
        #[inline(always)]
        |buffer| buffer.split_off(black_box(TWIN_AT)),
      );
    });
    twin(&mut group, "split_off", "try_split_off", &label, |b| {
      on_input(
        b,
        twin_buffer,
        #[inline(always)]
        |buffer| buffer.try_split_off(black_box(TWIN_AT)).expect("in bounds"),
      );
    });
    twin(&mut group, "split_to", "split_to", &label, |b| {
      on_input(
        b,
        twin_buffer,
        #[inline(always)]
        |buffer| buffer.split_to(black_box(TWIN_AT)),
      );
    });
    twin(&mut group, "split_to", "try_split_to", &label, |b| {
      on_input(
        b,
        twin_buffer,
        #[inline(always)]
        |buffer| buffer.try_split_to(black_box(TWIN_AT)).expect("in bounds"),
      );
    });
    twin(&mut group, "with_capacity", "with_capacity", &label, |b| {
      on_input(
        b,
        || (),
        #[inline(always)]
        |_| VecMut::<u8>::with_capacity(black_box(TWIN_LEN)),
      );
    });
    twin(
      &mut group,
      "with_capacity",
      "try_with_capacity",
      &label,
      |b| {
        on_input(
          b,
          || (),
          #[inline(always)]
          |_| VecMut::<u8>::try_with_capacity(black_box(TWIN_LEN)).expect("allocates"),
        );
      },
    );
    twin(&mut group, "zeroed", "zeroed", &label, |b| {
      on_input(
        b,
        || (),
        #[inline(always)]
        |_| VecMut::<u8>::zeroed(black_box(TWIN_LEN)),
      );
    });
    twin(&mut group, "zeroed", "try_zeroed", &label, |b| {
      on_input(
        b,
        || (),
        #[inline(always)]
        |_| VecMut::<u8>::try_zeroed(black_box(TWIN_LEN)).expect("allocates"),
      );
    });
    group.finish();
  }

  fn local_vector_twins(c: &mut Criterion) {
    let label = twin_label::<LocalVec<u8>>();
    let source = LocalVec::<u8>::from_rc(Rc::from(&TWIN_BYTES[..]));
    assert_eq!(source.as_slice(), &TWIN_BYTES[..]);
    let mut group = c.benchmark_group("budgets_twins_local_vector");
    twin(&mut group, "advance", "advance", &label, |b| {
      on_input(
        b,
        || source.clone(),
        #[inline(always)]
        |handle| handle.advance(black_box(TWIN_AT)),
      );
    });
    twin(&mut group, "advance", "try_advance", &label, |b| {
      on_input(
        b,
        || source.clone(),
        #[inline(always)]
        |handle| handle.try_advance(black_box(TWIN_AT)).expect("in bounds"),
      );
    });
    twin(&mut group, "slice", "slice", &label, |b| {
      on_source(
        b,
        &source,
        #[inline(always)]
        |source| source.slice(black_box(TWIN_RANGE.start)..black_box(TWIN_RANGE.end)),
      );
    });
    twin(&mut group, "slice", "try_slice", &label, |b| {
      on_source(
        b,
        &source,
        #[inline(always)]
        |source| {
          source
            .try_slice(black_box(TWIN_RANGE.start)..black_box(TWIN_RANGE.end))
            .expect("in bounds")
        },
      );
    });
    group.finish();
  }

  // `Buf` on the default budget's `Bytes` against `bytes::Bytes`, the parity rows of a parser's
  // hot path: a loop of `get_u32` that reads the whole handle, one `advance` by half of it, and
  // one `chunk`. Each side builds its handle with `copy_from_slice`, which holds the bytes inline
  // where they fit, and copies it in the setup. The control label is `bytes`, as in `cases`. The
  // loops are functions that carry `#[inline(always)]`, as the twins' closures do.
  fn buf_rows(c: &mut Criterion) {
    let label = twin_label::<Vec<u8>>();
    let mut group = c.benchmark_group("budgets_buf");
    for len in [7, 64] {
      let source = Vec::<u8>::copy_from_slice(&CONTENTS[..len]);
      let control = Bytes::copy_from_slice(&CONTENTS[..len]);
      assert_eq!(source.as_slice(), &CONTENTS[..len]);
      assert_eq!(control.as_ref(), &CONTENTS[..len]);
      assert_eq!(
        get_u32_loop(&mut source.clone()),
        get_u32_loop_bytes(&mut control.clone())
      );
      bench(&mut group, "get_u32", &label, len, |b| {
        on_input(b, || source.clone(), get_u32_loop);
      });
      bench(&mut group, "get_u32", "bytes", len, |b| {
        on_input(b, || control.clone(), get_u32_loop_bytes);
      });
      bench(&mut group, "advance", &label, len, |b| {
        on_input(
          b,
          || source.clone(),
          #[inline(always)]
          |handle| packvec::Buf::advance(handle, black_box(len / 2)),
        );
      });
      bench(&mut group, "advance", "bytes", len, |b| {
        on_input(
          b,
          || control.clone(),
          #[inline(always)]
          |handle| bytes::Buf::advance(handle, black_box(len / 2)),
        );
      });
      bench(&mut group, "chunk", &label, len, |b| {
        on_source(
          b,
          &source,
          #[inline(always)]
          |source| {
            let chunk = packvec::Buf::chunk(source);
            (chunk.as_ptr(), chunk.len())
          },
        );
      });
      bench(&mut group, "chunk", "bytes", len, |b| {
        on_source(
          b,
          &control,
          #[inline(always)]
          |source| {
            let chunk = bytes::Buf::chunk(source);
            (chunk.as_ptr(), chunk.len())
          },
        );
      });
    }
    frame_rows(&mut group);
    group.finish();
  }

  // The frames of `VecMut` buffers: a little past the inline capacity of `Bytes`, and larger.
  const BUFFER_FRAMES: [usize; 4] = [31, 64, 256, 4096];

  // A counting sequence of `len` bytes, for inputs longer than `CONTENTS`.
  fn long_input(len: usize) -> StdVec<u8> {
    (0..len).map(|i| i as u8).collect()
  }

  // `copy_to_bytes` and `put` across budgets: the frames that a budget other than the default
  // splits, freezes or hands over. Every input is built in the setup, as in `consume`: a 64-byte
  // exact-capacity vector adopted as a heap window, a static window over the same 64 bytes, or a
  // heap buffer 16 bytes longer than its frame. The control label is `bytes`, as in `cases`.
  fn frame_rows(group: &mut BenchmarkGroup<'_, WallTime>) {
    for frame in [3, 40, 64] {
      bench(group, "copy_to_bytes", "bytes", frame, |b| {
        on_input(
          b,
          || Bytes::from(input(64)),
          #[inline(always)]
          |handle| bytes::Buf::copy_to_bytes(handle, black_box(frame)),
        );
      });
    }
    vector_frame_rows::<0>(group);
    vector_frame_rows::<16>(group);
    vector_frame_rows::<24>(group);
    vector_frame_rows::<32>(group);
    vector_frame_rows::<40>(group);
    vector_frame_rows::<136>(group);
    static_frame_rows::<0>(group);
    static_frame_rows::<24>(group);
    static_frame_rows::<32>(group);
    static_frame_rows::<40>(group);
    static_frame_rows::<136>(group);
    for frame in BUFFER_FRAMES {
      bench(group, "bytes_mut_copy_to_bytes", "bytes", frame, |b| {
        on_input(
          b,
          move || bytes::BytesMut::from(&long_input(frame + 16)[..]),
          #[inline(always)]
          |buffer| bytes::Buf::copy_to_bytes(buffer, black_box(frame)),
        );
      });
    }
    buffer_frame_rows::<0>(group);
    buffer_frame_rows::<16>(group);
    buffer_frame_rows::<24>(group);
    buffer_frame_rows::<32>(group);
    buffer_frame_rows::<40>(group);
    bench(group, "put_vector", "bytes", 64, |b| {
      on_input(
        b,
        || Bytes::from(input(64)),
        #[inline(always)]
        |source| {
          let mut buffer = bytes::BytesMut::new();
          bytes::BufMut::put(&mut buffer, source);
          buffer
        },
      );
    });
    put_vector_row::<32, 32>(group);
    put_vector_row::<40, 32>(group);
    put_vector_row::<32, 24>(group);
    put_vector_row::<0, 0>(group);
    put_vector_row::<32, 16>(group);
    put_vector_row::<32, 136>(group);
    put_vector_row::<32, 8192>(group);
    bench(group, "put_buffer", "bytes", 64, |b| {
      on_input(
        b,
        || bytes::BytesMut::from(&long_input(128)[..]),
        #[inline(always)]
        |source| {
          let mut buffer = bytes::BytesMut::new();
          bytes::BufMut::put(&mut buffer, bytes::Buf::take(source, 64));
          buffer
        },
      );
    });
    put_buffer_row::<32, 32>(group);
    put_buffer_row::<40, 40>(group);
    put_buffer_row::<16, 32>(group);
    put_buffer_row::<136, 32>(group);
    put_buffer_row::<8192, 32>(group);
  }

  fn budget_label<const N: usize>() -> String
  where
    [u8; N]: AssocInlineSize,
  {
    format!("n_{N}_handle_{}", size_of::<VecN<u8, N>>())
  }

  // `copy_to_bytes` of a frame of 3, 40 and 64 bytes from a 64-byte heap window.
  fn vector_frame_rows<const N: usize>(group: &mut BenchmarkGroup<'_, WallTime>)
  where
    [u8; N]: AssocInlineSize,
  {
    let label = budget_label::<N>();
    let source = VecN::<u8, N>::try_from_vec(input(64)).expect("a heap window");
    for frame in [3, 40, 64] {
      assert_eq!(
        packvec::Buf::copy_to_bytes(&mut source.clone(), frame),
        CONTENTS[..frame]
      );
      bench(group, "copy_to_bytes", &label, frame, |b| {
        on_input(
          b,
          || VecN::<u8, N>::try_from_vec(input(64)).expect("a heap window"),
          #[inline(always)]
          |handle| packvec::Buf::copy_to_bytes(handle, black_box(frame)),
        );
      });
    }
  }

  // `copy_to_bytes` of a frame of 3, 40 and 64 bytes from a static window of 64 bytes.
  fn static_frame_rows<const N: usize>(group: &mut BenchmarkGroup<'_, WallTime>)
  where
    [u8; N]: AssocInlineSize,
  {
    let label = budget_label::<N>();
    for frame in [3, 40, 64] {
      bench(group, "copy_to_bytes_static", &label, frame, |b| {
        on_input(
          b,
          || VecN::<u8, N>::try_from_static(&TWIN_BYTES).expect("a static window"),
          #[inline(always)]
          |handle| packvec::Buf::copy_to_bytes(handle, black_box(frame)),
        );
      });
    }
  }

  // `copy_to_bytes` of each of `BUFFER_FRAMES` from a heap buffer 16 bytes longer.
  fn buffer_frame_rows<const N: usize>(group: &mut BenchmarkGroup<'_, WallTime>)
  where
    [u8; N]: AssocInlineSize,
  {
    let label = budget_label::<N>();
    for frame in BUFFER_FRAMES {
      bench(group, "bytes_mut_copy_to_bytes", &label, frame, |b| {
        on_input(
          b,
          move || VecMutN::<u8, N>::try_from_vec(long_input(frame + 16)).expect("a heap window"),
          #[inline(always)]
          |buffer| packvec::Buf::copy_to_bytes(buffer, black_box(frame)),
        );
      });
    }
  }

  // `put` of a 64-byte heap window at budget `N` into a new buffer at budget `D`.
  fn put_vector_row<const N: usize, const D: usize>(group: &mut BenchmarkGroup<'_, WallTime>)
  where
    [u8; N]: AssocInlineSize,
    [u8; D]: AssocInlineSize,
    <[u8; D] as AssocInlineSize>::Size: WritableSize<u8>,
  {
    let label = format!("{}_into_{}", budget_label::<N>(), budget_label::<D>());
    bench(group, "put_vector", &label, 64, |b| {
      on_input(
        b,
        || VecN::<u8, N>::try_from_vec(input(64)).expect("a heap window"),
        #[inline(always)]
        |source| {
          let mut buffer = VecMutN::<u8, D>::new();
          packvec::BufMut::put(&mut buffer, source);
          buffer
        },
      );
    });
  }

  // `put` of the first 64 bytes of a 128-byte heap buffer at budget `N` into a new buffer at
  // budget `D`.
  fn put_buffer_row<const N: usize, const D: usize>(group: &mut BenchmarkGroup<'_, WallTime>)
  where
    [u8; N]: AssocInlineSize,
    [u8; D]: AssocInlineSize,
    <[u8; D] as AssocInlineSize>::Size: WritableSize<u8>,
  {
    let label = format!("{}_into_{}", budget_label::<N>(), budget_label::<D>());
    bench(group, "put_buffer", &label, 64, |b| {
      on_input(
        b,
        || VecMutN::<u8, N>::try_from_vec(long_input(128)).expect("a heap window"),
        #[inline(always)]
        |source| {
          let mut buffer = VecMutN::<u8, D>::new();
          packvec::BufMut::put(&mut buffer, packvec::Buf::take(source, 64));
          buffer
        },
      );
    });
  }

  // Reads every whole `u32` that `buf` holds, big-endian, and sums them.
  #[inline(always)]
  fn get_u32_loop(buf: &mut Vec<u8>) -> u32 {
    let mut sum = 0_u32;
    while packvec::Buf::remaining(buf) >= 4 {
      sum = sum.wrapping_add(packvec::Buf::get_u32(buf));
    }
    sum
  }

  // `get_u32_loop` on `bytes::Bytes`.
  #[inline(always)]
  fn get_u32_loop_bytes(buf: &mut Bytes) -> u32 {
    let mut sum = 0_u32;
    while bytes::Buf::remaining(buf) >= 4 {
      sum = sum.wrapping_add(bytes::Buf::get_u32(buf));
    }
    sum
  }

  pub fn benchmarks(c: &mut Criterion) {
    macro_rules! each_budget {
      ($action:ident $(, $arg:ident)?) => {
        $action!($($arg)?; 0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128);
        #[cfg(target_pointer_width = "32")]
        $action!($($arg)?; 4, 12, 20, 28, 36, 44, 52, 60, 68, 76, 84, 92, 100, 108, 116, 124);
      };
    }
    macro_rules! check_sizes {
      (; $($n:literal),+ $(,)?) => { $(assert_layout::<$n>();)+ };
    }
    macro_rules! register_sizes {
      ($group:ident; $($n:literal),+ $(,)?) => {
        $(budget::<$n, { STRIDE - size_of::<VecN<u8, $n>>() }>(&mut $group);)+
      };
    }
    macro_rules! register_native_sizes {
      ($group:ident; $($n:literal),+ $(,)?) => {
        $(budget::<$n, 0>(&mut $group);)+
      };
    }
    // Validate every physical layout before the first timing is started.
    each_budget!(check_sizes);
    let mut group = c.benchmark_group("budgets_padded_128");
    each_budget!(register_sizes, group);
    for len in [0, 3, 7, 64] {
      cases::<Bytes, { STRIDE - size_of::<Bytes>() }>(&mut group, "bytes", len);
    }
    adoption::<{ STRIDE - size_of::<Bytes>() }>(&mut group);
    group.finish();

    // Native stride exposes real array density instead of padding all handles.
    let mut group = c.benchmark_group("budgets_native_stride");
    each_budget!(register_native_sizes, group);
    for len in [0, 3, 7, 64] {
      cases::<Bytes, 0>(&mut group, "bytes", len);
    }
    adoption::<0>(&mut group);
    group.finish();

    vector_twins(c);
    vector_mut_twins(c);
    local_vector_twins(c);
    buf_rows(c);
  }
}

fn benchmarks(c: &mut Criterion) {
  #[cfg(packvec_atomic)]
  ownership::benchmarks(c);
  #[cfg(not(packvec_atomic))]
  let _ = c;
}

criterion_group!(benches, benchmarks);
criterion_main!(benches);
