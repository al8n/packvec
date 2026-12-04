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
  use packvec::{InlineSize, Vec, VecN, typenum};
  use std::vec::Vec as StdVec;
  use std::{
    hint::black_box,
    ops::Range,
    panic::{AssertUnwindSafe, catch_unwind},
    process::ExitCode,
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
      Self::try_from_vec(values)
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

  /// How a run disposes of what it produces, and which half of the iteration it runs.
  #[derive(Clone, Copy)]
  struct Mode {
    setup_only: bool,
    forget: bool,
  }

  fn run_case(case: &Case, mode: Mode, k: u64) -> bool {
    let setup_only = mode.setup_only;
    macro_rules! with_forget {
      ($function:ident, $handle:ty) => {
        if mode.forget {
          $function::<$handle, true>(case, setup_only, k)
        } else {
          $function::<$handle, false>(case, setup_only, k)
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
