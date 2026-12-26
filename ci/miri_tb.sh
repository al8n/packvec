#!/bin/bash
set -euo pipefail

# Miri under Tree Borrows, on one target.
#
# `ci/miri_sb.sh` is the Stacked Borrows counterpart. Tree Borrows splits `all-features` into
# `all-features-buf` (`tests/buf.rs`) and `all-features-rest` (`--lib`, every other integration
# test target read from `cargo metadata`, and `--doc`), because together they reached GitHub's
# 360-minute job ceiling.
#
# Usage: ci/miri_tb.sh <TARGET> <PASS>
#
# PASS is `all-features-buf`, `all-features-rest` or `no-default-features`, each run as its own
# matrix cell in `.github/workflows/miri-tb.yml`.

if [ -z "${1:-}" ]; then
  echo "Error: TARGET is not provided" >&2
  exit 1
fi

TARGET="$1"

case "${2:-}" in
  all-features-buf | all-features-rest | no-default-features) PASS="$2" ;;
  *)
    echo "Error: PASS is not all-features-buf, all-features-rest or no-default-features" >&2
    exit 1
    ;;
esac

# A C compiler and libc headers for the target. `cargo miri test` builds the dev-dependencies for
# TARGET, and a build script among them (criterion's `alloca` compiles C) needs both. Miri itself
# links nothing. The headers are named explicitly: `gcc-<arch>-linux-gnu` only Recommends its
# `libc6-dev-<arch>-cross`, so `--no-install-recommends` leaves out `bits/libc-header-start.h` and
# the build script fails with it. `cc` finds the compiler by its `<arch>-linux-gnu-gcc` name.
if [ "$(uname)" = "Linux" ]; then
  packages=()
  case "$TARGET" in
    aarch64-unknown-linux-gnu) packages=(gcc-aarch64-linux-gnu libc6-dev-arm64-cross) ;;
    i686-unknown-linux-gnu) packages=(gcc-multilib) ;;
    powerpc64-unknown-linux-gnu) packages=(gcc-powerpc64-linux-gnu libc6-dev-ppc64-cross) ;;
    s390x-unknown-linux-gnu) packages=(gcc-s390x-linux-gnu libc6-dev-s390x-cross) ;;
    riscv64gc-unknown-linux-gnu) packages=(gcc-riscv64-linux-gnu libc6-dev-riscv64-cross) ;;
  esac
  if [ "${#packages[@]}" -gt 0 ]; then
    sudo apt-get update
    sudo apt-get install -y --no-install-recommends "${packages[@]}"
  fi
fi

rustup toolchain install nightly --profile minimal --component miri --component rust-src
rustup override set nightly
cargo miri setup

# `-Zmiri-symbolic-alignment-check` holds this crate's pointers to the alignment their types
# promise, not to whatever the allocator happened to return. `memchr` aligns slice pointers by
# masking their addresses before word and SIMD loads, which the check reports as a false positive,
# so the tests keep `serde_json`'s reader, which calls it, out of Miri.
export MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-disable-isolation -Zmiri-symbolic-alignment-check -Zmiri-tree-borrows"

# Three passes, each its own matrix cell, covering the two ends of the feature range: everything on
# (split into `tests/buf.rs` and the remaining unit, integration and doc targets), then nothing on.
# The last is the core tier, where code gated on `not(feature = "std")` lives and `--all-features`
# never compiles it. Add a pass for any feature that gates `unsafe` code these do not cover
# together.
#
# No `--all-targets`: it would interpret the criterion benches, which are measurement code and not
# code under test. `all-features-rest` reads every non-`buf` integration test target from
# `cargo metadata` so a new test file cannot fall between the two `all-features` cells, and runs
# `--doc` in its own invocation because Cargo forbids combining `--doc` with `--lib` or `--test`.
#
# `pyo3` links and calls CPython FFI, which Miri cannot interpret or cross-link across targets, so
# the all-features passes enable every feature but `pyo3`.
case "$PASS" in
  all-features-buf)
    features=$(cargo metadata --no-deps --format-version 1 | jq -r '.packages[0].features | keys - ["default", "pyo3"] | join(",")')
    cargo miri test --target "$TARGET" --no-default-features --features "$features" --test buf
    ;;
  all-features-rest)
    metadata=$(cargo metadata --no-deps --format-version 1)
    features=$(jq -r '.packages[0].features | keys - ["default", "pyo3"] | join(",")' <<<"$metadata")
    rest_targets=$(jq -r '[.packages[0].targets[] | select(any(.kind[]; . == "test") and .name != "buf") | .name] | sort[]' <<<"$metadata")
    test_args=()
    while IFS= read -r name; do
      if [ -n "$name" ]; then
        test_args+=(--test "$name")
      fi
    done <<<"$rest_targets"
    if [ "${#test_args[@]}" -eq 0 ]; then
      echo "Error: cargo metadata returned no integration test targets other than buf" >&2
      exit 1
    fi
    cargo miri test --target "$TARGET" --no-default-features --features "$features" --lib "${test_args[@]}"
    cargo miri test --target "$TARGET" --no-default-features --features "$features" --doc
    ;;
  no-default-features)
    cargo miri test --target "$TARGET" --no-default-features
    # The `bytes` interop without shared ownership: the paths for that build, which the
    # all-features passes never compile.
    cargo miri test --target "$TARGET" --no-default-features --features bytes --test bytes_interop
    ;;
esac
