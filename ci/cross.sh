#!/usr/bin/env bash
# Build `packvec` for a list of cross-compilation targets sequentially in one target directory.
#
# Usage: ci/cross.sh <target>...
#
# Continues after a failure, prints one status line per target, and exits non-zero at the end
# listing every target that failed.
set -uo pipefail

if [ "$#" -lt 1 ]; then
  echo "usage: $0 <target>..." >&2
  exit 2
fi

if [ "$(uname)" = "Linux" ]; then
  packages=()
  for target in "$@"; do
    case "$target" in
      aarch64-unknown-linux-gnu)
        packages+=(gcc-aarch64-linux-gnu libc6-dev-arm64-cross)
        ;;
      x86_64-pc-windows-gnu)
        packages+=(binutils-mingw-w64-x86-64)
        ;;
      i686-pc-windows-gnu)
        packages+=(binutils-mingw-w64-i686)
        ;;
    esac
  done
  if [ "${#packages[@]}" -gt 0 ]; then
    sudo apt-get update && sudo apt-get install -y --no-install-recommends "${packages[@]}" || exit 1
  fi
fi

metadata=$(cargo metadata --no-deps --format-version 1) || exit 1

failed=()
summary=()

for target in "$@"; do
  start_s="$(date +%s)"
  echo "::group::cross ${target}"
  case "$target" in
    wasm32-unknown-unknown)
      features=$(jq -r '.packages[0].features | keys - ["default", "pyo3", "quickcheck", "proptest"] | join(",")' <<<"$metadata")
      ;;
    wasm32-wasip1-threads)
      features=$(jq -r '.packages[0].features | keys - ["default", "pyo3", "wasm"] | join(",")' <<<"$metadata")
      ;;
    *)
      features=$(jq -r '.packages[0].features | keys - ["default", "pyo3"] | join(",")' <<<"$metadata")
      ;;
  esac

  if rustup target add "$target" && cargo build --no-default-features --features "$features" --target "$target"; then
    rc=0
  else
    rc=$?
  fi

  # The one 32-bit compile of the Python module. Under the limited API pyo3's build script
  # needs no interpreter of the target, and a check links nothing.
  if [ "$rc" -eq 0 ] && [ "$target" = "i686-unknown-linux-gnu" ]; then
    if ! cargo check --lib --features pyo3,pyo3/abi3-py311 --target i686-unknown-linux-gnu; then
      rc=$?
    fi
  fi
  echo "::endgroup::"

  elapsed=$(( $(date +%s) - start_s ))
  if [ "$rc" -eq 0 ]; then
    line="[ok]   ${target} (${elapsed}s)"
  else
    line="[FAIL] ${target} (${elapsed}s, exit ${rc})"
    failed+=("$target")
  fi
  echo "$line"
  summary+=("$line")
done

echo ""
echo "=== cross summary ==="
for line in "${summary[@]}"; do
  echo "  $line"
done

if [ "${#failed[@]}" -gt 0 ]; then
  echo "::error::cross failed for ${#failed[@]} target(s): ${failed[*]}"
  exit 1
fi
