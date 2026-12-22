#!/bin/bash
#
# Sanitizer legs. Nightly only (`-Z sanitizer`, and `-Zbuild-std` for memory and thread).
#
# Run by the `sanitizer` job in `.github/workflows/ci.yml`, one matrix cell per sanitizer:
#
#     ci/sanitizer.sh                                  # address (+ leak), on x86_64-unknown-linux-gnu
#     ci/sanitizer.sh x86_64-unknown-linux-gnu memory  # MSan on allocator test suites
#     ci/sanitizer.sh x86_64-unknown-linux-gnu thread  # TSan on unit and allocator test suites
#
# ## The target is an argument
#
# Which sanitizers exist is a property of the target, so the target belongs where the matrix can
# set it. To see what one supports:
#
#     rustc +nightly --print target-spec-json -Z unstable-options --target <t> | grep supported-sanitizers
#
# ## `pyo3` separation
#
# Host `libpython` is uninstrumented, so only the `--all-features` ASan leg (`detect_leaks=0` with
# `PYTHONMALLOC=malloc`) links `pyo3`. The LSan (`detect_leaks=1`), MSan, and TSan legs exclude
# `pyo3` so they run cleanly without false positives from CPython.
#
# ## `-Zbuild-std` is not optional for `thread` and `memory`
#
# The shipped `std` is uninstrumented. Without the flag these two legs fail with an ABI or
# interceptor mismatch that reads like a sanitizer report, so it is written down here instead of
# being rediscovered as a defect.
#
# `RUSTFLAGS` is replaced, not extended: these legs measure memory safety, and the workflow's
# `-Dwarnings` would only make a nightly lint a failure here.
set -eu

TARGET="${1:-x86_64-unknown-linux-gnu}"
SANITIZERS="${2:-address}"

PYO3_FREE_ALL="std,serde,borsh,bytes,vitrina,schemars,arbitrary,proptest,quickcheck,bytemuck,zerocopy,simdutf8,sqlx,async-graphql"
PURE_RUST_FEATURES="std,serde,borsh,bytes,vitrina,bytemuck,zerocopy,simdutf8"

for san in $SANITIZERS; do
  echo "=== sanitizer: ${san} on ${TARGET} ==="
  case "$san" in
    address)
      # CPython's default pymalloc probes arena pool headers outside malloc blocks; force libc
      # malloc so embedded Python tests in `tests/pyo3.rs` run cleanly under AddressSanitizer.
      ASAN_OPTIONS="detect_odr_violation=0 detect_leaks=0 allocator_may_return_null=1" \
        PYTHONMALLOC=malloc \
        RUSTFLAGS="-Z sanitizer=address" \
        cargo test --tests --target "$TARGET" --all-features

      echo "=== sanitizer: address+leak (pyo3-free) on ${TARGET} ==="
      ASAN_OPTIONS="detect_odr_violation=0 detect_leaks=1 allocator_may_return_null=1" \
        RUSTFLAGS="-Z sanitizer=address" \
        cargo test --tests --target "$TARGET" --no-default-features --features "$PYO3_FREE_ALL"
      ;;
    memory)
      msan_tests=()
      for t in thin_allocator allocator allocator_integrations; do
        if [ -f "tests/${t}.rs" ]; then
          msan_tests+=(--test "$t")
        fi
      done
      RUSTFLAGS="-Z sanitizer=memory" \
        cargo -Zbuild-std test --target "$TARGET" --no-default-features \
        --features "$PURE_RUST_FEATURES" "${msan_tests[@]}"
      ;;
    thread)
      tsan_tests=(--lib)
      for t in thin_allocator allocator; do
        if [ -f "tests/${t}.rs" ]; then
          tsan_tests+=(--test "$t")
        fi
      done
      RUSTFLAGS="-Z sanitizer=thread" \
        cargo -Zbuild-std test --target "$TARGET" --no-default-features \
        --features "$PURE_RUST_FEATURES" "${tsan_tests[@]}"
      ;;
    *)
      RUSTFLAGS="-Z sanitizer=${san}" \
        cargo test --tests --target "$TARGET" --all-features
      ;;
  esac
done
