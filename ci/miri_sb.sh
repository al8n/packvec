#!/bin/bash
set -euo pipefail

# Miri under Stacked Borrows, on one target.
#
# This script and `ci/miri_tb.sh` are deliberate near-duplicates: they differ in `MIRIFLAGS` and in
# nothing else, and are two files so that each workflow runs exactly one aliasing model.
#
# Usage: ci/miri_sb.sh <TARGET> <PASS>
#
# PASS is one of the two `cargo miri test` invocations below, run alone. The workflow runs each as
# its own matrix cell, so that a target's Miri time is two jobs of about half, and not one job near
# GitHub's 360-minute ceiling.

if [ -z "${1:-}" ]; then
  echo "Error: TARGET is not provided" >&2
  exit 1
fi

TARGET="$1"

case "${2:-}" in
  all-features | no-default-features) PASS="$2" ;;
  *)
    echo "Error: PASS is not all-features or no-default-features" >&2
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
export MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-disable-isolation -Zmiri-symbolic-alignment-check"

# Two passes, each its own matrix cell, the two ends of the feature range: everything on, then
# nothing on. The second is the core tier, where code gated on `not(feature = "std")` lives and
# `--all-features` never compiles it. Add a pass for any feature that gates `unsafe` code these two
# do not cover together.
#
# No `--all-targets`: it would interpret the criterion benches, which are measurement code and not
# code under test. The default selection runs the unit tests, the integration tests and the
# doctests, and only builds the examples.
#
# `pyo3` links and calls CPython FFI, which Miri cannot interpret or cross-link across targets, so
# the all-features pass is every feature but `pyo3`.
case "$PASS" in
  all-features)
    features=$(cargo metadata --no-deps --format-version 1 | jq -r '.packages[0].features | keys - ["default", "pyo3"] | join(",")')
    python3 -I ci/miri_run.py --target "$TARGET" --no-default-features --features "$features" --all-tests --with-examples --with-doc
    ;;
  no-default-features)
    python3 -I ci/miri_run.py --target "$TARGET" --no-default-features --all-tests --with-examples --with-doc
    # The `bytes` interop without shared ownership: the paths for that build, which the
    # all-features pass never compiles.
    python3 -I ci/miri_run.py --target "$TARGET" --no-default-features --features bytes --tests bytes_interop --require-each
    ;;
esac
