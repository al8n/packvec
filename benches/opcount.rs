//! A deterministic driver for instruction and allocator counts. It is not a criterion bench.
//!
//! `opcount [--forget] <case> <k>` runs one case `k` times in a loop and exits 0. Run under
//! `valgrind --tool=callgrind` with two values of `k`, the difference of the two counts divided by
//! the difference of the two `k` is the cost of one iteration with the process's fixed cost
//! cancelled. `opcount <case>@setup <k>` runs the same loop with only the setup, so that it can be
//! subtracted too. `opcount --list` prints every case name.
//!
//! A case is `<label>-<op>-<len>`, or `<label>-<op>-<len>c<capacity>` when the input vector has
//! spare capacity. The labels use the handle types that `budgets.rs` calls `n_0_handle_32`,
//! `n_16_handle_16`, `n_24_handle_24` and `n_32_handle_32`, and `bytes::Bytes`. The operation
//! bodies are `budgets.rs`'s own, at its native stride (no padding), so that a count corresponds to
//! a criterion row. The setup is per iteration, inside the loop:
//!
//! - `from_vec`: the setup builds the input `std::vec::Vec`; the routine adopts or copies it.
//! - `try_from_vec`: as `from_vec`, through `N = 0`'s `From<std::vec::Vec<u8>>`, which reaches
//!   `adopt_wide_vec` as `from_vec` does. The case keeps the name it had when that constructor was
//!   `TryFrom<std::vec::Vec<u8>>`. `Bytes` has no fallible or shared-vector constructor, so its nearest
//!   equivalent is `Bytes::from(std::vec::Vec<u8>)`, the same body as its `from_vec`; the two `bytes` rows
//!   are a control for each other.
//! - `consume`: the setup builds the handle from a `std::vec::Vec`; the routine turns it back into a `std::vec::Vec`.
//! - `warmed_clone`, `range`: nothing per iteration; the source handle, already cloned once so that
//!   its owner exists, is built before the loop.
//! - `try_range`: as `range`, through `try_slice`, the twin of the `slice` that `range` calls. Each
//!   case compares with the `range` case of the same label and length. Its criterion row is
//!   `budgets_twins_vector`'s `slice/try_slice`, which runs at the default budget and 64 bytes only.
//!   `Bytes` has no twin, so its `try_range` is its `slice` again, and its two rows are a control
//!   for each other.
//! - `drop`: the setup builds the handle from a `std::vec::Vec`; the routine drops it. A never-shared
//!   handle's drop goes through `release_owner`, and no criterion row times it. Its `@setup` loop
//!   forgets the handle it built, so that the difference is the drop alone.
//! - `copy_to_bytes`: the setup builds the handle from an exact-capacity vector of a counting
//!   sequence; the routine takes its first half with `copy_to_bytes` and then the rest. The cases
//!   run at 64 and 4096 bytes: a routine that copies no byte counts the same at both.
//! - `put`: as `copy_to_bytes`, and the routine puts the whole handle into a new default-budget
//!   buffer, which takes its storage over where it can.
//!
//! The other labels name handles that `budgets.rs` does not count: `thin` and `local_thin`
//! (`ThinVec<u8>`, `LocalThinVec<u8>`), `mut_16` and `mut_32` (`VecMutN<u8, 16>`,
//! `VecMutN<u8, 32>`), `local` (`LocalVec<u8>`) and `utf8` (`Utf8Bytes`, `Utf8BytesMut`). The `n_*`
//! labels have more operations too. Here as above, a setup is per iteration. A source that a
//! routine only reads is made once, before the loop, and its `@setup` loop does no more than
//! `black_box`. A "heap buffer" is `with_capacity` and `extend_from_slice`, at a length past the
//! inline capacity.
//!
//! - `from_slice`, `copy_from_slice`, `from_vec`, `from_owner`, `from_rc`, `with_capacity`,
//!   `format`: the constructor of that name. The setup makes its input vector or `Rc`, where it
//!   takes one.
//! - `collect_vec`: a vector mapped through its own `into_iter`, which lets the handle keep the
//!   buffer. `collect_filter`: every other byte of a slice, so that no length is known.
//!   `collect_chars`: the `char`s of a string. `grow`: an empty buffer extended 64 bytes at a time.
//! - `clone`, `clone_inline`, `clone_rc`, `clone_owner`: a clone of the source, a heap, inline,
//!   `Rc`-backed or owner-backed one. `range`, on `local`, takes an owner-backed source.
//! - `first_share`: the first clone of a handle over an exact vector. `thaw` and `thaw_frozen`:
//!   `try_into_mut` of such a handle, never shared, and of a frozen buffer. `into_mut_shared`:
//!   `into_mut` of a clone of the source, which copies. `trim_into_vec`: `advance(1)` and then
//!   `try_into_vec` of a handle that was never shared, which moves the other elements to the front.
//! - `first_split`, `first_split_to`: `split_off` or `split_to` of a heap buffer. `next_split`,
//!   `next_split_to`: the same of the left half of a buffer already split once.
//! - `freeze`: a heap buffer, or a `Utf8BytesMut`. At `64c128` the buffer has spare capacity,
//!   which can hold what the block needs. `freeze_half`: the right half of a split buffer.
//! - `copy_to_bytes`, on a buffer: the setup makes a heap buffer; the routine takes its first half
//!   and then the rest. On `local` it does the same with a clone of an owner-backed source. `put`, on
//!   a buffer: the same setup, and the routine puts the whole of it into a new default-budget buffer.
//!   `put_slice` and `put_u8` write 64 bytes, at once or one by one, into a buffer with room for them.
//! - `grow_shared`: `reserve` on the left half of a split buffer whose right half is gone.
//!   `unsplit`, `into_vec`, `push_str`: the method of that name.
//!
//! Every iteration also drops what the routine produced, which criterion keeps out of its timing
//! and a count cannot. A `@setup` iteration drops what the setup produced. The difference of the
//! two is therefore the routine plus the output's drop less the setup product's drop.
//!
//! With `--forget` the same loops `mem::forget` what they would drop (the routine's output, and the
//! setup's product in a `@setup` loop), so that no drop is counted and the difference is the
//! routine alone. Handles and vectors leak, and a clone's reference count stays raised, which only
//! the loop's length sees. The `drop` op has no forgotten variant.
//!
//! Under `cargo bench -- --test`, or any first argument starting with `-` other than `--list` and
//! `--forget`, every case and every `@setup` case runs once, dropping and forgetting, as a smoke
//! check.

#[cfg(packvec_atomic)]
mod driver {
  use bytes::Bytes;
  use packvec::{
    InlineSize, LocalThinVec, LocalVec, ThinVec, Utf8Bytes, Utf8BytesMut, Vec, VecMut, VecN,
    WritableSize, format_utf8bytes, typenum,
  };
  use std::vec::Vec as StdVec;
  use std::{
    hint::black_box,
    ops::Range,
    panic::{AssertUnwindSafe, catch_unwind},
    process::ExitCode,
    rc::Rc,
  };

  const CONTENTS: [u8; 64] = {
    let mut values = [0; 64];
    let mut i = 0;
    while i < values.len() {
      values[i] = i as u8;
      i += 1;
    }
    values
  };

  // The text of the string rows.
  const TEXT: &str = "the quick brown fox jumps over the lazy dog, then naps till noon";
  const _: () = assert!(TEXT.len() == CONTENTS.len() && TEXT.is_ascii());

  const LABELS: [&str; 5] = ["bytes", "n_0", "n_16", "n_24", "n_32"];
  const OPS: [&str; 6] = [
    "from_vec",
    "consume",
    "warmed_clone",
    "range",
    "try_range",
    "drop",
  ];
  const LENS: [usize; 3] = [0, 7, 64];
  const FRAME_OPS: [&str; 2] = ["copy_to_bytes", "put"];
  const FRAME_LENS: [usize; 2] = [64, 4096];

  // Each table below is the operations of one kind of handle, with the length of each one's input.
  const THIN_LABELS: [&str; 2] = ["thin", "local_thin"];
  const THIN_CASES: [(&str, usize); 7] = [
    ("from_slice", 7),
    ("from_slice", 64),
    ("from_vec", 64),
    ("collect_vec", 64),
    ("collect_filter", 64),
    ("clone", 64),
    ("drop", 64),
  ];
  const MUT_LABELS: [&str; 2] = ["mut_16", "mut_32"];
  const MUT_CASES: [(&str, usize); 20] = [
    ("copy_to_bytes", 64),
    ("copy_to_bytes", 4096),
    ("put", 64),
    ("put", 4096),
    ("put_slice", 64),
    ("put_u8", 64),
    ("with_capacity", 64),
    ("grow", 4096),
    ("first_split", 64),
    ("first_split_to", 64),
    ("next_split", 64),
    ("next_split_to", 64),
    ("freeze", 64),
    ("grow_shared", 64),
    ("unsplit", 64),
    ("into_vec", 64),
    ("clone", 64),
    ("collect_vec", 64),
    ("collect_filter", 64),
    ("drop", 64),
  ];
  // For the `n_*` labels, beside `OPS`.
  const OWNED_CASES: [(&str, usize); 11] = [
    ("trim_into_vec", 64),
    ("copy_from_slice", 7),
    ("copy_from_slice", 64),
    ("from_owner", 64),
    ("clone_inline", 7),
    ("first_share", 64),
    ("thaw", 64),
    ("thaw_frozen", 64),
    ("into_mut_shared", 64),
    ("collect_vec", 64),
    ("collect_filter", 64),
  ];
  const LOCAL_CASES: [(&str, usize); 7] = [
    ("copy_to_bytes", 64),
    ("from_rc", 64),
    ("from_owner", 64),
    ("clone_rc", 64),
    ("clone_owner", 64),
    ("range", 64),
    ("drop", 64),
  ];
  const UTF8_CASES: [(&str, usize); 4] = [
    ("collect_chars", 64),
    ("format", 64),
    ("push_str", 64),
    ("freeze", 64),
  ];
  const USAGE: &str =
    "usage: opcount [--forget] <case> <k> | opcount [--forget] <case>@setup <k> | opcount --list";

  fn input(len: usize, capacity: usize) -> StdVec<u8> {
    let mut values = StdVec::with_capacity(capacity);
    values.extend_from_slice(&CONTENTS[..len]);
    values
  }

  // An exact-capacity counting sequence of `len` bytes, for the frame ops, whose lengths pass
  // `CONTENTS`.
  fn long_input(len: usize) -> StdVec<u8> {
    (0..len).map(|i| i as u8).collect()
  }

  trait Handle: Clone + Sized {
    type Frame;
    type Buffer;
    fn from_vec(values: StdVec<u8>) -> Result<Self, StdVec<u8>>;
    fn range(&self, range: Range<usize>) -> Self;
    fn try_range(&self, range: Range<usize>) -> Self;
    fn into_vec(self) -> StdVec<u8>;
    fn frame(&mut self, len: usize) -> Self::Frame;
    fn put_into_new(&mut self) -> Self::Buffer;
  }

  impl<S: InlineSize> Handle for Vec<u8, S> {
    type Frame = packvec::Bytes;
    type Buffer = packvec::BytesMut;
    fn from_vec(values: StdVec<u8>) -> Result<Self, StdVec<u8>> {
      Self::try_from_vec(values).map_err(packvec::ConversionError::into_value)
    }
    fn range(&self, range: Range<usize>) -> Self {
      self.slice(range)
    }
    fn try_range(&self, range: Range<usize>) -> Self {
      self.try_slice(range).expect("in bounds")
    }
    fn into_vec(self) -> StdVec<u8> {
      self.try_into_vec().expect("unique vector")
    }
    fn frame(&mut self, len: usize) -> packvec::Bytes {
      packvec::Buf::copy_to_bytes(self, len)
    }
    fn put_into_new(&mut self) -> packvec::BytesMut {
      let mut buffer = packvec::BytesMut::new();
      packvec::BufMut::put(&mut buffer, self);
      buffer
    }
  }

  impl Handle for Bytes {
    type Frame = Bytes;
    type Buffer = bytes::BytesMut;
    fn from_vec(values: StdVec<u8>) -> Result<Self, StdVec<u8>> {
      Ok(Self::from(values))
    }
    fn range(&self, range: Range<usize>) -> Self {
      self.slice(range)
    }
    // `Bytes` has no twin; `slice` is its nearest equivalent.
    fn try_range(&self, range: Range<usize>) -> Self {
      self.slice(range)
    }
    fn into_vec(self) -> StdVec<u8> {
      StdVec::from(self)
    }
    fn frame(&mut self, len: usize) -> Bytes {
      bytes::Buf::copy_to_bytes(self, len)
    }
    fn put_into_new(&mut self) -> bytes::BytesMut {
      let mut buffer = bytes::BytesMut::new();
      bytes::BufMut::put(&mut buffer, self);
      buffer
    }
  }

  /// The constructor of `N = 0`, which is `Bytes`' shape: `From<std::vec::Vec<T>>`.
  trait Adopt: Handle {
    fn try_from_vec(values: StdVec<u8>) -> Result<Self, StdVec<u8>>;
  }

  impl Adopt for Vec<u8, typenum::U0> {
    fn try_from_vec(values: StdVec<u8>) -> Result<Self, StdVec<u8>> {
      Ok(Self::from(values))
    }
  }

  impl Adopt for Bytes {
    fn try_from_vec(values: StdVec<u8>) -> Result<Self, StdVec<u8>> {
      Ok(Self::from(values))
    }
  }

  struct Case {
    label: &'static str,
    op: &'static str,
    len: usize,
    cap: usize,
  }

  impl Case {
    fn name(&self) -> String {
      if self.cap == self.len {
        format!("{}-{}-{}", self.label, self.op, self.len)
      } else {
        format!("{}-{}-{}c{}", self.label, self.op, self.len, self.cap)
      }
    }
  }

  // A case of each operation for `label`, from an input of exact capacity.
  fn add(cases: &mut StdVec<Case>, label: &'static str, ops: &[(&'static str, usize)]) {
    cases.extend(ops.iter().map(|&(op, len)| Case {
      label,
      op,
      len,
      cap: len,
    }));
  }

  fn cases() -> StdVec<Case> {
    let mut cases = StdVec::new();
    for label in LABELS {
      for op in OPS {
        for len in LENS {
          cases.push(Case {
            label,
            op,
            len,
            cap: len,
          });
        }
        if op == "from_vec" || op == "consume" {
          cases.push(Case {
            label,
            op,
            len: 64,
            cap: 128,
          });
        }
      }
      if label == "bytes" || label == "n_0" {
        for len in LENS {
          cases.push(Case {
            label,
            op: "try_from_vec",
            len,
            cap: len,
          });
        }
      }
      for op in FRAME_OPS {
        for len in FRAME_LENS {
          cases.push(Case {
            label,
            op,
            len,
            cap: len,
          });
        }
      }
    }
    for label in THIN_LABELS {
      add(&mut cases, label, &THIN_CASES);
    }
    for label in MUT_LABELS {
      add(&mut cases, label, &MUT_CASES);
    }
    // Two rows that one budget alone has. A two-word buffer freezes only a window that owns its
    // allocation alone, so it has no `freeze_half`.
    cases.push(Case {
      label: "mut_16",
      op: "freeze",
      len: 64,
      cap: 128,
    });
    add(&mut cases, "mut_32", &[("freeze_half", 64)]);
    for label in LABELS.into_iter().filter(|&label| label != "bytes") {
      for (op, len) in OWNED_CASES {
        // A two-word handle takes no owner, and a zero budget holds nothing inline.
        if !matches!(
          (label, op),
          ("n_16", "from_owner") | ("n_0", "clone_inline")
        ) {
          add(&mut cases, label, &[(op, len)]);
        }
      }
    }
    add(&mut cases, "local", &LOCAL_CASES);
    add(&mut cases, "utf8", &UTF8_CASES);
    cases
  }

  /// Drops what a loop produced, or leaks it so that no drop is counted.
  #[inline(always)]
  fn dispose<const FORGET: bool, V>(value: V) {
    if FORGET {
      std::mem::forget(value);
    } else {
      drop(value);
    }
  }

  // Each loop is a function of its own, so that every instantiation has a symbol to find in the
  // disassembly.

  #[inline(never)]
  fn run_from_vec<T: Handle, const FORGET: bool>(len: usize, cap: usize, setup_only: bool, k: u64) {
    for _ in 0..k {
      let values = input(len, cap);
      if setup_only {
        dispose::<FORGET, _>(black_box(values));
      } else {
        dispose::<FORGET, _>(black_box(
          T::from_vec(black_box(values)).expect("representable input"),
        ));
      }
    }
  }

  #[inline(never)]
  fn run_try_from_vec<T: Adopt, const FORGET: bool>(
    len: usize,
    cap: usize,
    setup_only: bool,
    k: u64,
  ) {
    for _ in 0..k {
      let values = input(len, cap);
      if setup_only {
        dispose::<FORGET, _>(black_box(values));
      } else {
        dispose::<FORGET, _>(black_box(
          T::try_from_vec(black_box(values)).expect("representable input"),
        ));
      }
    }
  }

  #[inline(never)]
  fn run_consume<T: Handle, const FORGET: bool>(len: usize, cap: usize, setup_only: bool, k: u64) {
    for _ in 0..k {
      let mut slot = black_box(Some(
        T::from_vec(input(len, cap)).expect("representable input"),
      ));
      if !setup_only {
        dispose::<FORGET, _>(black_box(T::into_vec(black_box(
          slot.take().expect("unique input"),
        ))));
      }
      // Empty after the routine; the handle itself in a `@setup` loop.
      dispose::<FORGET, _>(slot);
    }
  }

  #[inline(never)]
  fn run_warmed_clone<T: Handle, const FORGET: bool>(len: usize, setup_only: bool, k: u64) {
    let source = T::from_vec(input(len, len)).expect("representable input");
    let peer = source.clone();
    for _ in 0..k {
      if setup_only {
        let _ = black_box(&source);
      } else {
        dispose::<FORGET, _>(black_box(T::clone(black_box(&source))));
      }
    }
    let _ = black_box(&peer);
  }

  #[inline(never)]
  fn run_range<T: Handle, const FORGET: bool>(len: usize, setup_only: bool, k: u64) {
    let bounds = if len > 1 { 1..len - 1 } else { 0..len };
    let source = T::from_vec(input(len, len)).expect("representable input");
    let peer = source.clone();
    drop(T::range(&source, bounds.clone()));
    for _ in 0..k {
      if setup_only {
        let _ = black_box(&source);
      } else {
        dispose::<FORGET, _>(black_box(T::range(
          black_box(&source),
          black_box(bounds.start)..black_box(bounds.end),
        )));
      }
    }
    let _ = black_box(&peer);
  }

  #[inline(never)]
  fn run_try_range<T: Handle, const FORGET: bool>(len: usize, setup_only: bool, k: u64) {
    let bounds = if len > 1 { 1..len - 1 } else { 0..len };
    let source = T::from_vec(input(len, len)).expect("representable input");
    let peer = source.clone();
    drop(T::try_range(&source, bounds.clone()));
    for _ in 0..k {
      if setup_only {
        let _ = black_box(&source);
      } else {
        dispose::<FORGET, _>(black_box(T::try_range(
          black_box(&source),
          black_box(bounds.start)..black_box(bounds.end),
        )));
      }
    }
    let _ = black_box(&peer);
  }

  // The routine is the drop of a handle that was never shared. The `@setup` loop forgets the handle
  // it built, so that the difference is the drop alone.
  #[inline(never)]
  fn run_drop<T: Handle>(len: usize, cap: usize, setup_only: bool, k: u64) {
    for _ in 0..k {
      let handle = black_box(T::from_vec(input(len, cap)).expect("representable input"));
      if setup_only {
        std::mem::forget(handle);
      } else {
        drop(handle);
      }
    }
  }

  #[inline(never)]
  fn run_copy_to_bytes<T: Handle, const FORGET: bool>(len: usize, setup_only: bool, k: u64) {
    for _ in 0..k {
      let mut handle = black_box(T::from_vec(long_input(len)).expect("representable input"));
      if !setup_only {
        dispose::<FORGET, _>(black_box(handle.frame(black_box(len / 2))));
        dispose::<FORGET, _>(black_box(handle.frame(black_box(len - len / 2))));
      }
      // Empty after the routine; the handle itself in a `@setup` loop.
      dispose::<FORGET, _>(handle);
    }
  }

  #[inline(never)]
  fn run_put<T: Handle, const FORGET: bool>(len: usize, setup_only: bool, k: u64) {
    for _ in 0..k {
      let mut handle = black_box(T::from_vec(long_input(len)).expect("representable input"));
      if !setup_only {
        dispose::<FORGET, _>(black_box(handle.put_into_new()));
      }
      // Empty after the routine; the handle itself in a `@setup` loop.
      dispose::<FORGET, _>(handle);
    }
  }

  /// Returns false when the handle cannot represent the input.
  fn run<T: Handle, const FORGET: bool>(case: &Case, setup_only: bool, k: u64) -> bool {
    let values = if case.len <= CONTENTS.len() {
      input(case.len, case.cap)
    } else {
      long_input(case.len)
    };
    match T::from_vec(values) {
      Ok(handle) => drop(handle),
      Err(_) => return false,
    }
    match case.op {
      "from_vec" => run_from_vec::<T, FORGET>(case.len, case.cap, setup_only, k),
      "consume" => run_consume::<T, FORGET>(case.len, case.cap, setup_only, k),
      "warmed_clone" => run_warmed_clone::<T, FORGET>(case.len, setup_only, k),
      "range" => run_range::<T, FORGET>(case.len, setup_only, k),
      "try_range" => run_try_range::<T, FORGET>(case.len, setup_only, k),
      "drop" => run_drop::<T>(case.len, case.cap, setup_only, k),
      "copy_to_bytes" => run_copy_to_bytes::<T, FORGET>(case.len, setup_only, k),
      "put" => run_put::<T, FORGET>(case.len, setup_only, k),
      other => panic!("unknown operation {other}"),
    }
    true
  }

  fn adopt<T: Adopt, const FORGET: bool>(case: &Case, setup_only: bool, k: u64) -> bool {
    match T::try_from_vec(input(case.len, case.cap)) {
      Ok(handle) => drop(handle),
      Err(_) => return false,
    }
    run_try_from_vec::<T, FORGET>(case.len, case.cap, setup_only, k);
    true
  }

  // The loop of a row with nothing to set up: the routine reads what was made before the loop, if
  // anything.
  #[inline(never)]
  fn run_fresh<O, const FORGET: bool>(routine: impl Fn() -> O, setup_only: bool, k: u64) {
    for _ in 0..k {
      if setup_only {
        let _ = black_box(&routine);
      } else {
        dispose::<FORGET, _>(black_box(routine()));
      }
    }
  }

  // The loop of a row whose setup makes the routine's input in each iteration.
  #[inline(never)]
  fn run_made<I, O, const FORGET: bool>(
    setup: impl Fn() -> I,
    routine: impl Fn(I) -> O,
    setup_only: bool,
    k: u64,
  ) {
    for _ in 0..k {
      let input = black_box(setup());
      if setup_only {
        dispose::<FORGET, _>(input);
      } else {
        dispose::<FORGET, _>(black_box(routine(input)));
      }
    }
  }

  // The loop of a `drop` row that `run_drop` does not cover. As there, the `@setup` loop forgets
  // what the setup made.
  #[inline(never)]
  fn run_dropped<I>(setup: impl Fn() -> I, setup_only: bool, k: u64) {
    for _ in 0..k {
      let value = black_box(setup());
      if setup_only {
        std::mem::forget(value);
      } else {
        drop(value);
      }
    }
  }

  // The map keeps the item type, so the handle can take the vector's buffer.
  fn collect_vec<T: FromIterator<u8>, const FORGET: bool>(len: usize, setup_only: bool, k: u64) {
    run_made::<_, _, FORGET>(
      move || input(len, len),
      |values: StdVec<u8>| values.into_iter().map(|byte| byte ^ 1).collect::<T>(),
      setup_only,
      k,
    );
  }

  fn collect_filter<T: FromIterator<u8>, const FORGET: bool>(len: usize, setup_only: bool, k: u64) {
    run_fresh::<_, FORGET>(
      move || {
        black_box(&CONTENTS[..len])
          .iter()
          .copied()
          .filter(|byte| byte & 1 == 0)
          .collect::<T>()
      },
      setup_only,
      k,
    );
  }

  /// The two handles of one pointer.
  trait Thin: Clone + From<StdVec<u8>> + FromIterator<u8> {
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

  fn thin<T: Thin, const FORGET: bool>(case: &Case, setup_only: bool, k: u64) -> bool {
    let len = case.len;
    match case.op {
      "from_slice" => run_fresh::<_, FORGET>(
        move || T::copy_of(black_box(&CONTENTS[..len])),
        setup_only,
        k,
      ),
      "from_vec" => run_made::<_, _, FORGET>(
        move || input(len, len),
        |values: StdVec<u8>| T::from(black_box(values)),
        setup_only,
        k,
      ),
      "collect_vec" => collect_vec::<T, FORGET>(len, setup_only, k),
      "collect_filter" => collect_filter::<T, FORGET>(len, setup_only, k),
      "clone" => {
        let source = T::copy_of(&CONTENTS[..len]);
        run_fresh::<_, FORGET>(|| T::clone(black_box(&source)), setup_only, k);
      }
      "drop" => run_dropped(move || T::copy_of(&CONTENTS[..len]), setup_only, k),
      other => panic!("unknown operation {other}"),
    }
    true
  }

  // A buffer of `capacity` bytes that holds the first `len` of `CONTENTS`. Every length it is used
  // with is past the inline capacity, so it is a heap buffer.
  fn heap<S: WritableSize<u8>>(len: usize, capacity: usize) -> VecMut<u8, S> {
    let mut buffer = VecMut::<u8, S>::with_capacity(capacity);
    buffer.extend_from_slice(&CONTENTS[..len]);
    buffer
  }

  // A buffer that holds `contents` with no room to spare.
  fn heap_of<S: WritableSize<u8>>(contents: &[u8]) -> VecMut<u8, S> {
    let mut buffer = VecMut::<u8, S>::with_capacity(contents.len());
    buffer.extend_from_slice(contents);
    buffer
  }

  // A heap buffer of `len` bytes split at `at`: the part before it, and the part from it.
  fn split<S: WritableSize<u8>>(len: usize, at: usize) -> (VecMut<u8, S>, VecMut<u8, S>) {
    let mut left = heap::<S>(len, len);
    let right = left.split_off(at);
    (left, right)
  }

  fn mutable<S: WritableSize<u8>, const FORGET: bool>(
    case: &Case,
    setup_only: bool,
    k: u64,
  ) -> bool {
    let (len, cap) = (case.len, case.cap);
    let half = len / 2;
    match case.op {
      "with_capacity" => run_fresh::<_, FORGET>(
        move || VecMut::<u8, S>::with_capacity(black_box(len)),
        setup_only,
        k,
      ),
      "grow" => run_fresh::<_, FORGET>(
        move || {
          let mut buffer = VecMut::<u8, S>::new();
          while buffer.len() < len {
            buffer.extend_from_slice(black_box(&CONTENTS));
          }
          buffer
        },
        setup_only,
        k,
      ),
      "first_split" => run_made::<_, _, FORGET>(
        move || heap::<S>(len, len),
        move |mut buffer: VecMut<u8, S>| {
          let right = buffer.split_off(black_box(half));
          (buffer, right)
        },
        setup_only,
        k,
      ),
      "first_split_to" => run_made::<_, _, FORGET>(
        move || heap::<S>(len, len),
        move |mut buffer: VecMut<u8, S>| {
          let front = buffer.split_to(black_box(half));
          (front, buffer)
        },
        setup_only,
        k,
      ),
      "next_split" => run_made::<_, _, FORGET>(
        move || split::<S>(len, 3 * len / 4),
        move |(mut left, right): (VecMut<u8, S>, VecMut<u8, S>)| {
          let middle = left.split_off(black_box(len / 4));
          (left, middle, right)
        },
        setup_only,
        k,
      ),
      "next_split_to" => run_made::<_, _, FORGET>(
        move || split::<S>(len, 3 * len / 4),
        move |(mut left, right): (VecMut<u8, S>, VecMut<u8, S>)| {
          let front = left.split_to(black_box(len / 4));
          (front, left, right)
        },
        setup_only,
        k,
      ),
      "freeze" => run_made::<_, _, FORGET>(
        move || heap::<S>(len, cap),
        |buffer: VecMut<u8, S>| buffer.freeze(),
        setup_only,
        k,
      ),
      "freeze_half" => run_made::<_, _, FORGET>(
        move || split::<S>(len, half),
        |(left, right): (VecMut<u8, S>, VecMut<u8, S>)| (left, right.freeze()),
        setup_only,
        k,
      ),
      "copy_to_bytes" => {
        let contents = long_input(len);
        run_made::<_, _, FORGET>(
          || heap_of::<S>(&contents),
          move |mut buffer: VecMut<u8, S>| {
            let front = packvec::Buf::copy_to_bytes(&mut buffer, black_box(half));
            let rest = packvec::Buf::copy_to_bytes(&mut buffer, black_box(len - half));
            (front, rest, buffer)
          },
          setup_only,
          k,
        );
      }
      "put" => {
        let contents = long_input(len);
        run_made::<_, _, FORGET>(
          || heap_of::<S>(&contents),
          |mut source: VecMut<u8, S>| {
            let mut buffer = packvec::BytesMut::new();
            packvec::BufMut::put(&mut buffer, &mut source);
            (buffer, source)
          },
          setup_only,
          k,
        );
      }
      "put_slice" => run_made::<_, _, FORGET>(
        move || VecMut::<u8, S>::with_capacity(len),
        move |mut buffer: VecMut<u8, S>| {
          packvec::BufMut::put_slice(&mut buffer, black_box(&CONTENTS[..len]));
          buffer
        },
        setup_only,
        k,
      ),
      "put_u8" => run_made::<_, _, FORGET>(
        move || VecMut::<u8, S>::with_capacity(len),
        move |mut buffer: VecMut<u8, S>| {
          for &byte in black_box(&CONTENTS[..len]) {
            packvec::BufMut::put_u8(&mut buffer, byte);
          }
          buffer
        },
        setup_only,
        k,
      ),
      "grow_shared" => run_made::<_, _, FORGET>(
        // The right half is dropped here, in the setup.
        move || split::<S>(len, half).0,
        move |mut left: VecMut<u8, S>| {
          left.reserve(black_box(4 * len));
          left
        },
        setup_only,
        k,
      ),
      "unsplit" => run_made::<_, _, FORGET>(
        move || split::<S>(len, half),
        |(mut left, right): (VecMut<u8, S>, VecMut<u8, S>)| {
          left.unsplit(right);
          left
        },
        setup_only,
        k,
      ),
      "into_vec" => run_made::<_, _, FORGET>(
        move || heap::<S>(len, len),
        |buffer: VecMut<u8, S>| buffer.into_vec(),
        setup_only,
        k,
      ),
      "clone" => {
        let source = heap::<S>(len, len);
        run_fresh::<_, FORGET>(|| black_box(&source).clone(), setup_only, k);
      }
      "collect_vec" => collect_vec::<VecMut<u8, S>, FORGET>(len, setup_only, k),
      "collect_filter" => collect_filter::<VecMut<u8, S>, FORGET>(len, setup_only, k),
      "drop" => run_dropped(move || heap::<S>(len, len), setup_only, k),
      other => panic!("unknown operation {other}"),
    }
    true
  }

  /// Copies a borrowed slice into `Vec<u8, Self>`, using `copy_from_slice` on `SharedSize`
  /// budgets and `try_copy_from_slice` on two-word handles.
  trait CopySlice: InlineSize {
    fn copy_from(values: &[u8]) -> Vec<u8, Self>;
  }

  impl CopySlice for typenum::U0 {
    #[inline(always)]
    fn copy_from(values: &[u8]) -> Vec<u8, Self> {
      Vec::<u8, Self>::copy_from_slice(values)
    }
  }

  impl CopySlice for typenum::U16 {
    #[inline(always)]
    fn copy_from(values: &[u8]) -> Vec<u8, Self> {
      Vec::<u8, Self>::try_copy_from_slice(values).expect("representable input")
    }
  }

  impl CopySlice for typenum::U24 {
    #[inline(always)]
    fn copy_from(values: &[u8]) -> Vec<u8, Self> {
      Vec::<u8, Self>::copy_from_slice(values)
    }
  }

  impl CopySlice for typenum::U32 {
    #[inline(always)]
    fn copy_from(values: &[u8]) -> Vec<u8, Self> {
      Vec::<u8, Self>::copy_from_slice(values)
    }
  }

  /// The `n_*` rows of `OWNED_CASES`.
  fn owned<S: WritableSize<u8> + CopySlice, const FORGET: bool>(
    case: &Case,
    setup_only: bool,
    k: u64,
  ) -> bool {
    let len = case.len;
    // A handle over a vector of exact capacity, never shared.
    let fresh =
      move || <Vec<u8, S> as Handle>::from_vec(input(len, len)).expect("representable input");
    match case.op {
      "copy_from_slice" => run_fresh::<_, FORGET>(
        move || S::copy_from(black_box(&CONTENTS[..len])),
        setup_only,
        k,
      ),
      "from_owner" => run_made::<_, _, FORGET>(
        move || input(len, len),
        |values: StdVec<u8>| {
          Vec::<u8, S>::try_from_owner(values).expect("the handle takes an owner")
        },
        setup_only,
        k,
      ),
      "clone_inline" => {
        let source = Vec::<u8, S>::try_inline_from_slice(&CONTENTS[..len]).expect("inline input");
        run_fresh::<_, FORGET>(|| black_box(&source).clone(), setup_only, k);
      }
      "first_share" => run_made::<_, _, FORGET>(
        fresh,
        |handle: Vec<u8, S>| {
          let other = handle.clone();
          (handle, other)
        },
        setup_only,
        k,
      ),
      "thaw" => run_made::<_, _, FORGET>(
        fresh,
        |handle: Vec<u8, S>| handle.try_into_mut().expect("a handle alone"),
        setup_only,
        k,
      ),
      "thaw_frozen" => run_made::<_, _, FORGET>(
        move || heap::<S>(len, len).freeze(),
        |handle: Vec<u8, S>| handle.try_into_mut().expect("a handle alone"),
        setup_only,
        k,
      ),
      "trim_into_vec" => run_made::<_, _, FORGET>(
        fresh,
        |mut handle: Vec<u8, S>| {
          handle.advance(black_box(1));
          handle.try_into_vec().expect("a handle alone")
        },
        setup_only,
        k,
      ),
      "into_mut_shared" => {
        let source = fresh();
        let peer = source.clone();
        run_made::<_, _, FORGET>(
          || source.clone(),
          |handle: Vec<u8, S>| handle.into_mut(),
          setup_only,
          k,
        );
        let _ = black_box(&peer);
      }
      "collect_vec" => collect_vec::<Vec<u8, S>, FORGET>(len, setup_only, k),
      "collect_filter" => collect_filter::<Vec<u8, S>, FORGET>(len, setup_only, k),
      other => panic!("unknown operation {other}"),
    }
    true
  }

  fn local<const FORGET: bool>(case: &Case, setup_only: bool, k: u64) -> bool {
    let len = case.len;
    let rc: Rc<[u8]> = Rc::from(&CONTENTS[..len]);
    let owner_backed = move || LocalVec::<u8>::from_owner(input(len, len));
    match case.op {
      "from_rc" => run_made::<_, _, FORGET>(
        || Rc::clone(&rc),
        |values: Rc<[u8]>| LocalVec::from_rc(black_box(values)),
        setup_only,
        k,
      ),
      "from_owner" => run_made::<_, _, FORGET>(
        move || input(len, len),
        |values: StdVec<u8>| LocalVec::<u8>::from_owner(black_box(values)),
        setup_only,
        k,
      ),
      "clone_rc" => {
        let source = LocalVec::from_rc(Rc::clone(&rc));
        run_fresh::<_, FORGET>(|| black_box(&source).clone(), setup_only, k);
      }
      "clone_owner" => {
        let source = owner_backed();
        run_fresh::<_, FORGET>(|| black_box(&source).clone(), setup_only, k);
      }
      "range" => {
        let source = owner_backed();
        run_fresh::<_, FORGET>(
          || black_box(&source).slice(black_box(1)..black_box(len - 1)),
          setup_only,
          k,
        );
      }
      "copy_to_bytes" => {
        let source = owner_backed();
        run_made::<_, _, FORGET>(
          || source.clone(),
          move |mut handle: LocalVec<u8>| {
            let front = packvec::Buf::copy_to_bytes(&mut handle, black_box(len / 2));
            let rest = packvec::Buf::copy_to_bytes(&mut handle, black_box(len - len / 2));
            (front, rest, handle)
          },
          setup_only,
          k,
        );
      }
      "drop" => run_dropped(owner_backed, setup_only, k),
      other => panic!("unknown operation {other}"),
    }
    true
  }

  fn utf8<const FORGET: bool>(case: &Case, setup_only: bool, k: u64) -> bool {
    let len = case.len;
    let empty = move || Utf8BytesMut::with_capacity(len);
    let filled = move || {
      let mut string = empty();
      string.push_str(&TEXT[..len]);
      string
    };
    match case.op {
      "collect_chars" => run_fresh::<_, FORGET>(
        move || black_box(&TEXT[..len]).chars().collect::<Utf8Bytes>(),
        setup_only,
        k,
      ),
      "format" => run_fresh::<_, FORGET>(
        move || format_utf8bytes!("{}/{}", black_box(&TEXT[..len]), black_box(7)),
        setup_only,
        k,
      ),
      "push_str" => run_made::<_, _, FORGET>(
        empty,
        move |mut string: Utf8BytesMut| {
          string.push_str(black_box(&TEXT[..len]));
          string
        },
        setup_only,
        k,
      ),
      "freeze" => run_made::<_, _, FORGET>(
        filled,
        |string: Utf8BytesMut| string.freeze(),
        setup_only,
        k,
      ),
      other => panic!("unknown operation {other}"),
    }
    true
  }

  /// How a run disposes of what it produces, and which half of the iteration it runs.
  #[derive(Clone, Copy)]
  struct Mode {
    setup_only: bool,
    forget: bool,
  }

  fn run_case(case: &Case, mode: Mode, k: u64) -> bool {
    let setup_only = mode.setup_only;
    macro_rules! with_forget {
      ($function:ident $(, $handle:ty)?) => {
        if mode.forget {
          $function::<$($handle,)? true>(case, setup_only, k)
        } else {
          $function::<$($handle,)? false>(case, setup_only, k)
        }
      };
    }
    if case.op == "try_from_vec" {
      return match case.label {
        "bytes" => with_forget!(adopt, Bytes),
        "n_0" => with_forget!(adopt, VecN<u8, 0>),
        other => panic!("no try_from_vec case for {other}"),
      };
    }
    match case.label {
      "thin" => return with_forget!(thin, ThinVec<u8>),
      "local_thin" => return with_forget!(thin, LocalThinVec<u8>),
      "mut_16" => return with_forget!(mutable, typenum::U16),
      "mut_32" => return with_forget!(mutable, typenum::U32),
      "local" => return with_forget!(local),
      "utf8" => return with_forget!(utf8),
      _ => {}
    }
    if OWNED_CASES.iter().any(|&(op, _)| op == case.op) {
      return match case.label {
        "n_0" => with_forget!(owned, typenum::U0),
        "n_16" => with_forget!(owned, typenum::U16),
        "n_24" => with_forget!(owned, typenum::U24),
        "n_32" => with_forget!(owned, typenum::U32),
        other => panic!("no {} case for {other}", case.op),
      };
    }
    match case.label {
      "bytes" => with_forget!(run, Bytes),
      "n_0" => with_forget!(run, VecN<u8, 0>),
      "n_16" => with_forget!(run, VecN<u8, 16>),
      "n_24" => with_forget!(run, VecN<u8, 24>),
      "n_32" => with_forget!(run, VecN<u8, 32>),
      other => panic!("unknown label {other}"),
    }
  }

  fn usage(problem: &str) -> ExitCode {
    eprintln!("opcount: {problem}\n{USAGE}\ncases (each also as <case>@setup):");
    for case in cases() {
      println!("{}", case.name());
    }
    ExitCode::from(2)
  }

  fn smoke() -> ExitCode {
    let mut failed = 0usize;
    for case in cases() {
      for setup_only in [false, true] {
        for forget in [false, true] {
          let mode = Mode { setup_only, forget };
          match catch_unwind(AssertUnwindSafe(|| run_case(&case, mode, 1))) {
            Ok(true) => {}
            Ok(false) => eprintln!("opcount: {} unrepresentable; skipped", case.name()),
            Err(_) => {
              failed += 1;
              eprintln!("opcount: {} failed", case.name());
            }
          }
        }
      }
    }
    if failed == 0 {
      ExitCode::SUCCESS
    } else {
      ExitCode::FAILURE
    }
  }

  pub fn main() -> ExitCode {
    let mut args: StdVec<String> = std::env::args().skip(1).collect();
    let forget = args.first().map(String::as_str) == Some("--forget");
    if forget {
      args.remove(0);
    }
    if args.first().map(String::as_str) == Some("--list") {
      for case in cases() {
        println!("{}", case.name());
      }
      return ExitCode::SUCCESS;
    }
    if args.first().is_some_and(|arg| arg.starts_with('-')) {
      return smoke();
    }
    let [name, k] = args.as_slice() else {
      return usage("expected <case> <k>");
    };
    let Ok(k) = k.parse::<u64>() else {
      return usage("<k> is not a number");
    };
    let (name, setup_only) = match name.strip_suffix("@setup") {
      Some(base) => (base, true),
      None => (name.as_str(), false),
    };
    let cases = cases();
    let Some(case) = cases.iter().find(|case| case.name() == name) else {
      return usage(&format!("unknown case {name}"));
    };
    if forget && case.op == "drop" {
      return usage("the drop op has no --forget variant");
    }
    if run_case(case, Mode { setup_only, forget }, k) {
      ExitCode::SUCCESS
    } else {
      eprintln!("opcount: {name} is unrepresentable by this handle");
      ExitCode::from(3)
    }
  }
}

#[cfg(packvec_atomic)]
fn main() -> std::process::ExitCode {
  driver::main()
}

// Without shared ownership there is nothing to count; `cargo bench -- --test` still passes.
#[cfg(not(packvec_atomic))]
fn main() -> std::process::ExitCode {
  let smoke = std::env::args()
    .nth(1)
    .is_some_and(|arg| arg.starts_with('-'));
  eprintln!("opcount: shared ownership (packvec_atomic) is unavailable on this build");
  if smoke {
    std::process::ExitCode::SUCCESS
  } else {
    std::process::ExitCode::from(2)
  }
}
