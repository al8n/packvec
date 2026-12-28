# Changelog

All notable changes to this crate are documented here. The project follows semantic versioning;
before 1.0, a minor bump (0.x to 0.y) signals a breaking change.

New entries go under `## Unreleased`. A release renames that section to `## X.Y.Z (YYYY-MM-DD)` and
opens a new, empty `## Unreleased` above it. `ci/changelog.sh` checks this structure on every pull
request, and `release.yml` publishes the released section as the GitHub Release notes.

## Unreleased

## 0.3.0 (2026-12-29)

### What breaks

Adding zero-inline (`U0`) `From` and `TryFrom` conversions beside the default-budget ones makes
bare calls that left the budget parameter inferred fail with `E0283`. The default-budget aliases
(`Bytes`, `Utf8Bytes`, `BytesMut`, `Utf8BytesMut`) still compile without type annotations. Both
the default and `U0` heap- and `bytes`-backed conversions below require shared ownership (`alloc`
or `std` with pointer-width atomics or feature `extra-platforms`), and `LocalThinVec` conversion
requires `alloc` or `std`. Update bare generic calls to name the alias or budget:

- `Vec::from(&b"..."[..])` -> `packvec::Bytes::from(&b"..."[..])` or `packvec::BytesN::<0>::from(&b"..."[..])` (or `packvec::Vec::<T>::from(slice)` / `packvec::VecN::<T, 0>::from(slice)` for non-`u8` elements).
- `Vec::from("...")` -> `packvec::Bytes::from("...")` or `packvec::BytesN::<0>::from("...")`.
- `Vec::from(string)` (shared ownership) -> `packvec::Bytes::from(string)` or `packvec::BytesN::<0>::from(string)`.
- `Vec::from(bytes)` (feature `bytes` and shared ownership) -> `packvec::Bytes::from(bytes)` or `packvec::BytesN::<0>::from(bytes)`.
- `Utf8Vec::from("...")` -> `packvec::Utf8Bytes::from("...")` or `packvec::Utf8BytesN::<0>::from("...")`.
- `Vec::from(bytes_mut)` (feature `bytes` and shared ownership) -> `packvec::Bytes::from(bytes_mut)` or `packvec::BytesN::<0>::from(bytes_mut)`.
- `bytes::Bytes::from(VecMut::new())` (feature `bytes` and shared ownership) -> `bytes::Bytes::from(packvec::BytesMut::new())` or `bytes::Bytes::from(packvec::BytesMutN::<0>::new())`.
- `bytes::Bytes::from(Utf8VecMut::new())` (feature `bytes` and shared ownership) -> `bytes::Bytes::from(packvec::Utf8BytesMut::new())` or `bytes::Bytes::from(packvec::Utf8BytesMutN::<0>::new())`.
- `Utf8Vec::try_from(bytes)` (feature `bytes` and shared ownership) -> `packvec::Utf8Bytes::try_from(bytes)` or `packvec::Utf8BytesN::<0>::try_from(bytes)`.
- `Utf8Vec::try_from(bytes_mut)` (feature `bytes` and shared ownership) -> `packvec::Utf8Bytes::try_from(bytes_mut)` or `packvec::Utf8BytesN::<0>::try_from(bytes_mut)`.
- `Vec::from(thin)` (shared ownership) -> `packvec::Vec::<T>::from(thin)` / `packvec::Bytes::from(thin)` or `packvec::VecN::<T, 0>::from(thin)` / `packvec::BytesN::<0>::from(thin)`.
- `LocalVec::from(local_thin)` (`alloc` or `std`) -> `packvec::LocalVec::<T>::from(local_thin)` or `packvec::LocalVecN::<T, 0>::from(local_thin)`.
- Removed `Vec::from_slice`; use `Vec::copy_from_slice` (on `SharedSize` budgets) or `Vec::try_copy_from_slice`.
- Renamed inline-only `Vec::try_from_slice` / `VecMut::try_from_slice` to `try_inline_from_slice` and `Utf8Vec::try_from_str` / `Utf8VecMut::try_from_str` to `try_inline_from_str` (use `try_copy_from_slice` / `try_copy_from_str` when heap fallback is wanted; `ThinVec::try_from_slice` and `LocalThinVec::try_from_slice` keep their names).
- Bounded `Vec::copy_from_slice`, `Vec::copy_from_slice_in`, `Utf8Vec::copy_from_str`, and `Utf8Vec::copy_from_str_in` on `S: SharedSize`; smaller budgets (one or two words) and builds without shared ownership now use `try_copy_from_slice` / `try_copy_from_slice_in` / `try_copy_from_str` / `try_copy_from_str_in` (or `try_inline_from_slice` / `try_inline_from_str`).
- Removed `Utf8VecMut::copy_from_str` and `Utf8VecMut::copy_from_str_in`; use `Utf8VecMut::from(s)` on growable budgets or `Utf8VecMut::try_copy_from_str` / `Utf8VecMut::try_copy_from_str_in`.
- Removed `ThinVec::empty` and `LocalThinVec::empty`; use `ThinVec::new` and `LocalThinVec::new`.
- Renamed `ThinVec::try_unwrap_into_vec` and `LocalThinVec::try_unwrap_into_vec` to `try_into_vec`.
- Removed panicking `From<&Uint8Array>` and `From<Uint8Array>` for `Vec<u8, S>` and `VecMut<u8, S>` (feature `wasm`) and made `TryFrom<&Uint8Array>` / `TryFrom<Uint8Array>` (`Error = FromUint8ArrayError`) unconditional across all feature tiers; use `TryFrom::try_from` or `try_from_uint8_array`.
- Removed `core`-only `TryFrom<&[u8]>` and `TryFrom<&str>` on `VecMut<u8, S>` and `TryFrom<&str>` on `Utf8VecMut<S>` (which disappeared when enabling `alloc` or `std`); use `try_copy_from_slice` / `try_copy_from_str` or `try_inline_from_slice` / `try_inline_from_str` without an allocator.
- Made `From<VecMut<u8, S, A>> for Vec<u8, S, A>` and `From<Utf8VecMut<S, A>> for Utf8Vec<S, A>` strictly feature-additive on targets without pointer-width atomics: wider budgets (`>= 3` words and `U0`) no longer implement them in `core`-only builds unless `extra-platforms` is enabled; use `try_freeze` or `freeze`.
- Replaced the struct variant `TryPutIntegerCheckedError::OutOfRange { value, min, max, nbytes }` with the newtype variant `TryPutIntegerCheckedError::OutOfRange(IntegerOutOfRange)`; match `if let TryPutIntegerCheckedError::OutOfRange(err) = error` and read `err.value()`, `err.min()`, `err.max()`, and `err.nbytes()`.
- Encapsulated the fields of `OutOfBounds`, `RangeOutOfBounds`, `LengthMismatch`, `TryPutError`, and `InvalidIntegerLength` behind `const fn new(...)` constructors and `const fn` accessors (`requested()`, `available()`, `start()`, `end()`, `expected()`, `found()`, `nbytes()`); `TryGetError` keeps its public fields to match `bytes::TryGetError`.
- Marked every public error enum (`TryReserveError`, `ByteEditError`, `TryGetIntegerError`, `TryPutIntegerError`, `TryPutIntegerCheckedError`, `Utf8IndexError`, `Utf8EditError`, `Utf8FormatError`, `FromBytesError`, `wasm::InvalidUtf16Scalar`, `wasm::FromJsStringError`, `wasm::FromUint8ArrayError`, and `wasm::FromUint8ArrayUtf8Error`) `#[non_exhaustive]`; add a wildcard `_ => ...` arm to exhaustive `match` expressions.
- Replaced the `proptest::{BytesStrategy, BytesMutStrategy, LocalBytesStrategy, Utf8BytesStrategy, Utf8BytesMutStrategy}` type aliases (feature `proptest`, with `LocalBytesStrategy` / `LocalBytesValueTree` also requiring `alloc` or `std`) with opaque newtype structs and corresponding `*ValueTree` shrink-tree structs implementing `proptest::strategy::Strategy` and `ValueTree`; depend on the `Strategy` / `ValueTree` traits instead of `proptest::strategy::Map`.
- Bounded `proptest::local_bytes` and `proptest::arbitrary::Arbitrary for LocalVec<u8, S>` (feature `proptest` with `alloc` or `std`) on `S: SharedSize` instead of a private layout trait; generic callers can now bound on `SharedSize` (with `alloc` or `std` when shared ownership is unavailable, draw bytes with `proptest::collection::vec` and wrap via `LocalVec::try_from_rc`).
- Marked `PackedRepr` (feature `cower`) `#[doc(hidden)]`; it is an internal `cower::ToOwned::Storage` implementation detail, so use `cower::Cow<'_, T, Packed<S>>` / `cower::Cow<'_, T, PackedMut<S>>` and `into_repr` instead of naming `PackedRepr` directly.
- Changed `Vec::try_to_default_bytes` to return `Result<Bytes, TryReserveError>` instead of `Result<Bytes, TryCopyToBytesError>`, reporting `TryReserveError::AllocError` on refused copy allocations; match `TryReserveError::Bounded` / `CapacityOverflow` / `AllocError` instead of `TryCopyToBytesError::Capacity`.

### What is new

- `Vec`, `Utf8Vec` and `LocalVec` have `try_share(&mut self)`. It prepares the handle for
  allocation-free sharing or returns `AllocError` with the handle unchanged.
- `try_to_default_bytes` reports the refusal of a shared block that an adopted vector still needs.
- Added zero-inline (`typenum::U0`) counterparts for all 12 `DefaultSize`-only `From` / `TryFrom`
  conversions: unconditional `From<&'static [T]>` and `From<&'static str>` for `Vec<_, U0>` and
  `From<&'static str>` for `Utf8Vec<U0>`; `From<LocalThinVec<T>>` for `LocalVec<T, U0>` (`alloc`
  or `std`); and, requiring shared ownership (`alloc` or `std` with pointer-width atomics or
  feature `extra-platforms`, matching the default-budget impls), `From<String>` and
  `From<ThinVec<T>>` for `Vec<_, U0>`, plus with feature `bytes` and shared ownership
  `From<bytes::Bytes>` and `From<bytes::BytesMut>` for `Vec<u8, U0>`, `TryFrom<bytes::Bytes>`
  and `TryFrom<bytes::BytesMut>` for `Utf8Vec<U0>`, and `From<VecMut<u8, U0, A>>` and
  `From<Utf8VecMut<U0, A>>` for `bytes::Bytes`.
- Added `Vec::<T, S, A>::SHARED_HEADER_SPARE` (under shared ownership): the spare element capacity
  beyond `len` with which a `std::vec::Vec<T, A>` passed to `try_from_shared_vec` or `try_from_vec`
  places its shared header in-place without allocating then or on subsequent `clone`, `slice`,
  `split_off`, or `split_to` (`0` for zero-sized elements and one-word budgets).

## 0.2.1 (2026-12-28)

### What is new

- Exported `DefaultAlloc` and `const DEFAULT_ALLOC: DefaultAlloc` at the crate root across every
  build tier: `std::alloc::Global` when `std` or `alloc` is enabled, and a zero-sized unit struct
  that refuses every allocation request in `core`-only builds.
- Added `pub const fn blank()` on `Vec<T, S, A>` and `Utf8Vec<S, A>` for every budget `S` and
  allocator `A`, constructing an empty handle without requiring `A: Default` or an allocator value.
- With feature `bytes` and shared ownership, added `Vec::from_shared_bytes`,
  `Vec::from_shared_bytes_mut`, `Utf8Vec::try_from_shared_bytes`, and
  `Utf8Vec::try_from_shared_bytes_mut` for every `SharedSize` budget (`U0` included), adopting
  `bytes::Bytes` and `bytes::BytesMut` without copying while preserving zero-copy round-trips back
  to `bytes::Bytes`.
- Added `to_default_bytes` and `try_to_default_bytes` on `Vec<u8, S, A>`: the same bytes as a `Bytes`
  of the default allocator. A custom allocator is never asked for memory, and with the default one a
  static slice or a heap block is shared and not copied.

### What is fixed

- `Vec::try_from_shared_vec` and `Vec::try_from_boxed_slice` now return an empty handle holding no
  storage or allocator when given an unallocated empty input (`capacity == 0`), for every allocator
  including `Global`.

## 0.2.0 (2026-12-25)

Every handle takes a caller's `core::alloc::Allocator`. With the default one nothing is different but
what is listed first.

### What breaks

- The minimum supported Rust version is 1.100, for `core::alloc::Allocator`.
- Each handle has one more type parameter, the allocator `A`, last and `std::alloc::Global` by default.
  A signature that names a handle means the same as before. A generic impl or a type that spells out
  every parameter may have to name it.
- The `Err` of a conversion that gives its input back is a `ConversionError<V>`: the value as it was, and
  `kind()`, which says why. **`into_value()` gives what `Err` held.** This is
  `try_from_vec` of `Vec`, `VecMut` and the thin handles, `try_from_boxed_slice` of `Vec` and the thin
  handles, `Vec::try_from_shared_vec`, `TryFrom<Box<[T]>>` for `Vec`, and `try_freeze` and
  `try_freeze_shared` of `VecMut` and `Utf8VecMut`.
- `try_from_bytemuck_owner` and `try_from_zerocopy_owner` return the new `ByteOwnerErrorKind::AllocError`
  where refused memory ended the process.
- `TryCopyToBytesError` is `#[non_exhaustive]`. A `match` that names its two variants needs a `_` arm.
- With `vitrina`, the constants `VIEWER_MUT` need the type written out:
  `<Bytes as ConstViewableMut>::VIEWER_MUT`. A bare `Bytes::VIEWER_MUT` no longer infers.

### What is new

- **An allocator for every handle.** An immutable handle keeps it in the heap block, so its size does not
  change, and one that is inline, static or empty has none. A `VecMut` or `Utf8VecMut` holds it beside its
  `S` bytes. A block always goes back to the allocator that made it, also after a split. `allocator()`
  borrows it. Only `clone`, `slice` and the splits of a buffer ask for `A: Clone`. The crate root
  re-exports `Allocator`, `AllocError` and, with `alloc` or `std`, `Global`.
  - `Vec`, `Bytes` and their kin: `new_in`, `from_static_in`, `try_from_static_in`, `copy_from_slice_in`,
    `try_copy_from_slice_in`, `from_owner_in`, `try_from_owner_in`, `try_from_bytemuck_owner_in`,
    `try_from_zerocopy_owner_in`, `try_into_mut_in`, `into_mut_in`, `try_into_vec_in` and `into_vec_in`.
  - `VecMut` and its kin: `new_in`, `with_capacity_in`, `try_with_capacity_in`, `try_copy_from_slice_in`,
    `zeroed_in` and `try_zeroed_in`. `freeze` and its forms work over every allocator. Freezing an inline
    buffer drops the allocator.
  - `Utf8Vec` and `Utf8VecMut`: the same forms for strings, such as `copy_from_str_in`.
  - `LocalVec`: `from_owner_in`, `try_from_owner_in` and the two forms for byte owners.
  - `ThinVec` and `LocalThinVec`: `new_in`, `from_slice_in`, `from_exact_iter_in`, `from_iter_in` and the
    `try_` forms of the last three.
  - `From<std::vec::Vec<T, A>>` and `From<Box<[T], A>>`, and the `try_from_*` forms, keep the allocator of
    the vector or box.
- `ConversionErrorKind` has a kind for each reason: `Unrepresentable` where the target cannot hold the
  value, `Shared` where other handles share the storage, so that it can be tried again when they are gone,
  `ReadOnly` for a static slice, an `Arc` or a caller's owner, and `AllocError`. Its docs say which
  conversion can give which.
- The budget `U0` comes with a promise: a handle of it, immutable or mutable, never holds elements in
  itself, and heap elements stay where they are while an immutable handle is cloned or sliced, and while
  either is split or frozen.
- `LocalVec::try_from_vec` keeps a `std::vec::Vec<T, A>` without copying an element, also one over a
  borrowed arena, which no `'static` owner can hold.
- `try_unwrap_into_vec` of the thin handles moves the elements of a handle that is the only one into a
  vector, and `into_vec_in(alloc)` clones them into one from any allocator.
- `Buf` and `BufMut` for `Vec`, `VecMut`, `LocalVec`, `std::vec::Vec<u8, A>` and `Box<T, A>`, and
  `bytes::Buf` and `bytes::BufMut` for `Vec` and `VecMut`, take any allocator. `copy_to_bytes` returns a
  `Bytes` of the default allocator, so it copies a frame out of a heap block of any other, and `put` takes
  storage over only between two handles of the default one. The docs of each method name the way that
  copies nothing. A write that the allocator refuses ends the process, as `bytes` and std do, and
  `try_reserve` first avoids it.
- The conversions of `Vec`, `BytesMut`, `Utf8Vec` and `Utf8BytesMut` into `bytes::Bytes` take any allocator
  that is `Send`, `Sync` and `'static`, and copy no heap storage.
- What only reads a handle takes any allocator: the comparisons, `Serialize`, `BorshSerialize`, `vitrina`'s
  traits, and the conversions into `Uint8Array`, `JsString` and `JsValue`.
- In Python and JavaScript, memory that Rust's allocator refuses in a `freeze`, or in adopting a copy, is a
  `MemoryError` or a thrown error, where it ended the process.
- New feature `cower`: two policies of `cower::Cow`. `Packed<S>` owns the immutable handle,
  `Utf8Vec<S>` for `str` and `Vec<T, S>` for `[T]`, whose clones share. `PackedMut<S>` owns the
  mutable one, `Utf8VecMut<S>` and `VecMut<T, S>`, which `to_mut` edits in place. Their storage is
  `PackedRepr`. `into_owned` and `to_mut` exist only at the budgets that hold any length.
- With `vitrina`, `Vec`, `VecMut`, `ThinVec` and (with `alloc` or `std`) `LocalVec` and `LocalThinVec`
  implement `vitrina::Layer`, of the list kind, and `vitrina::Nested` over their elements, at every budget.
  The UTF-8 handles state no layer. The feature asks for `vitrina` 0.1.3.

## 0.1.2 (2026-12-17)

- Added `SharedSize`, a sealed marker trait for the budgets on which `copy_from_slice`,
  `try_copy_from_slice`, `from_slice`, `copy_from_str` and `try_copy_from_str` take shared storage
  past the inline capacity, so that none fails for lack of capacity. It covers `U0` and every budget
  of three machine words or more, where shared ownership is available, and no one- or two-word
  budget. Code generic over the budget bounds it by `SharedSize`, so that a small budget is a
  compile error and not a panic.

## 0.1.1 (2026-12-15)

- Optional `vitrina` feature (integrating with `vitrina` 0.1, compatible with
  `core`-only `no_std` builds and the crate's Rust 1.95 MSRV, and forwarding
  `alloc` and `std` weakly to `vitrina`):
  - Implements `vitrina::Viewable`, `vitrina::ViewableMut`,
    `vitrina::ConstViewableMut`, and `vitrina::ConstOptionViewableMut` for the
    immutable handles `Vec<T, S>`, `ThinVec<T>`, `Utf8Vec<S>`, and (with `alloc`
    or `std`) `LocalVec<T, S>` and `LocalThinVec<T>` across every budget,
    projecting to `&[T]` or `&str` on read and `&mut Self` on write.
  - Implements `vitrina::Viewable` and `vitrina::ViewableMut` for the mutable
    handles `VecMut<T, S>` and `Utf8VecMut<S>`, projecting to `&[T]` /
    `&mut [T]` and `&str` / `&mut str`.
- Satisfies Rust 1.100 clippy lints (`collapsible_if`, `manual_is_multiple_of`,
  and `chunks_exact_to_as_chunks`) under `-D warnings`.

## 0.1.0 (2026-12-11)

- Optional `simdutf8` feature (integrating with `simdutf8` 0.1.5, compatible
  with `core`-only `no_std` builds and the crate's Rust 1.85 MSRV, and forwarding
  `simdutf8/std` under `std` for runtime CPU feature detection on `x86` and
  `x86_64`):
  - Accelerates runtime byte-to-UTF-8 validation across `Utf8Vec::from_utf8`,
    `Utf8VecMut::from_utf8`, `TryFrom<&[u8]>`, `TryFrom<std::vec::Vec<u8>>`,
    `try_from_utf8_lossy` / `from_utf8_lossy`, and the `serde`, `borsh`,
    `arbitrary`, `bytes`, `pyo3`, and `wasm` byte-decoding paths (`AVX2` /
    `SSE4.2` on `x86` and `x86_64`, `NEON` on `aarch64`, and `simd128` on
    `wasm32` when enabled, with scalar fallback elsewhere and under Miri).
  - Preserves exact `core::str::Utf8Error` parity (`valid_up_to()`,
    `error_len()`, `Display`, and `Eq`) on malformed inputs through a cold
    `core::str::from_utf8` fallback without public API changes or additional
    `unsafe`.
- Optional `sqlx` (0.9, requiring Rust 1.94) and `async-graphql` (7.2, requiring
  Rust 1.89) features (while keeping the crate's 1.85 MSRV when neither is
  enabled):
  - `sqlx`: generic `Type<DB>`, `Encode<'_, DB>`, and `Decode<'r, DB>` across
    every `DB: Database` supporting borrowed byte and string slices for
    `Vec<u8, S>`, `VecMut<u8, S>`, `LocalVec<u8, S>` (with `alloc` or `std`,
    decoding on budgets of three machine words or more), `Utf8Vec<S>`, and
    `Utf8VecMut<S>`. Decoding borrows directly from the row so inline values
    allocate nothing on the heap and bounded budgets return `TryPutError`
    boxed in `BoxDynError` without panicking.
  - `async-graphql`: `ScalarType`, `InputType`, and `OutputType` across every
    budget for `Vec<u8, S>` and `VecMut<u8, S>` under the `Bytes` scalar
    (`Value::Binary`, with zero-copy `bytes::Bytes` adoption and static/heap
    sharing on shared external-capable handles, where an adopted `bytes::Bytes`
    goes out as a slice of itself, so repeated parsing and output nest no
    owner) and for `Utf8Vec<S>` and `Utf8VecMut<S>` under GraphQL's built-in
    `String` scalar (`Value::String`, never redeclared in SDL, copying short
    strings inline and moving longer `String` allocations into heap storage
    where supported).
- Optional `wasm` feature (integrating with `wasm-bindgen` and `js-sys`, building on wasm32 and
  host targets and refusing to build on wasm64, whose memory past 4 GiB a `u32` typed-array offset
  cannot address, forwarding `std` weakly without pulling `std` or `alloc` into core-only feature
  combinations):
  - Strict UTF-16 validation and single-scalar decoding (`wasm::validate_utf16`,
    `wasm::decode_utf16_scalar`, `wasm::js_string_to_string`, and `wasm::js_string_to_char`)
    returning `InvalidUtf16`, `InvalidUtf16Scalar`, and `FromJsStringError` on unpaired high or
    low surrogates instead of silently substituting `U+FFFD`.
  - Inherent and `From` / `TryFrom` conversions between `js_sys::Uint8Array`, `js_sys::JsString`,
    and `wasm_bindgen::JsValue` and `Vec<u8, S>`, `VecMut<u8, S>`, `Utf8Vec<S>`, `Utf8VecMut<S>`,
    `ThinVec<u8>`, `LocalVec<u8, S>`, and `LocalThinVec<u8>` across handle budgets, decoding short
    inputs directly into inline storage with zero Rust heap allocations.
  - Concrete `#[wasm_bindgen]` wrapper classes in `packvec::wasm` (`WasmBytes`, `WasmBytesMut`,
    `WasmUtf8Bytes`, `WasmUtf8BytesMut`, `ByteIterator`, and `CharIterator`) exposing
    `Bytes`, `BytesMut`, `Utf8Bytes`, and `Utf8BytesMut` to JavaScript with non-panicking
    `Result<_, JsError>` operations. `unsplit` borrows `other`, moves its contents and leaves it
    empty, and keeps both buffers on an error.
- Optional `pyo3` feature (integrating with `pyo3` 0.30, preserving the crate's
  Rust 1.85 MSRV, building with `std`, and turning on no ABI feature of `pyo3`,
  whose limited API needs `abi3-py311` or later here):
  - `FromPyObject` and `IntoPyObject` on `Vec<u8, S>`, `VecMut<u8, S>`,
    `Utf8Vec<S>`, and `Utf8VecMut<S>` across all handle budgets (converting
    between raw byte handles and Python `bytes` / `bytearray` / 1D C-contiguous
    byte buffers, and between UTF-8 handles and Python `str`), copying a value
    that fits inline and adopting a longer `PyBytes` or `PyString` via
    `from_owner` when shared ownership is enabled, sharing a longer `Bytes` or
    `Utf8Bytes` object's own handle at the default budget and copying it at any
    other, so a value that crosses back and forth nests no owner, UTF-8 and
    lone-surrogate validation, and a best-effort `MemoryError` preflight before
    allocations that would abort.
  - Rust `From` / `TryFrom` conversions with `Bound<'_, PyBytes>`,
    `Bound<'_, PyByteArray>`, and `Bound<'_, PyString>`, plus `From<Error> for
    PyErr` mappings for all fallible `packvec` error types.
  - `python::{PySharedBytes, PyBytesMut, PySharedUtf8Bytes, PyUtf8BytesMut}`
    and `register_classes` exposing Python `Bytes`, `BytesMut`, `Utf8Bytes`, and
    `Utf8BytesMut` classes with Python indexing, extended-step slice assignment,
    rich comparisons, `pickle`, `Buf` / `BufMut` reads and writes, and read-only
    PEP 3118 buffer-protocol (`memoryview`) exports on `Bytes` and `Utf8Bytes`.
    The first registration that sets all four classes' `__module__` names the
    module `pickle` uses for the process; a failed one names nothing and sets
    back what it changed.
- Optional `bytes` feature (integrating with `bytes` 1.12.2, the first release
  whose `try_get_int` sign-extends, forwarding `std` and `extra-platforms`
  without pulling them into core-only builds):
  - Direct `bytes::Buf` on `Vec<u8, S>` and `VecMut<u8, S>` (zero-copy
    `copy_to_bytes` across static and shared budgets), direct `bytes::BufMut`
    on `VecMut<u8, S>`, reverse `packvec::Buf` on `bytes::Bytes` and
    `bytes::BytesMut`, and reverse `packvec::BufMut` on `bytes::BytesMut`
    (with checked `try_advance_mut` and contract-enforcing `try_put`).
  - Bidirectional `From<bytes::TryGetError>` / `From<TryGetError>`,
    unconditional zero-copy static/shared `From<Vec<u8, S>>` /
    `From<Utf8Vec<S>> for bytes::Bytes`, and `From` / `TryFrom` conversions
    between `bytes::{Bytes, BytesMut}` and `Bytes`, `BytesMut`, `Utf8Bytes`, and
    `Utf8BytesMut` when shared ownership is enabled, which move heap storage
    without copying and copy a value that fits a `Bytes` inline, as a frame
    that `packvec::Buf::copy_to_bytes` takes from a `bytes` buffer is copied.
  - A `bytes::Bytes` that these conversions or `packvec::Buf::copy_to_bytes`
    adopted converts back as a slice of itself instead of nesting a second
    owner, so a value passed back and forth keeps a bounded depth, and its
    final drop does not recurse once per crossing.
  - Explicit `compat::{BytesBuf, PackvecBuf}` wrappers, `BytesBuf` over a
    buffer of the `bytes` crate and `PackvecBuf` over one of this crate,
    implementing the other crate's `Buf` and `BufMut` with full method
    forwarding and checked `nbytes > 8` handling on `try_get_uint*` /
    `try_get_int*`. They derive `Debug` and `Clone` only.
- UTF-8 validated string handles (`Utf8Vec`, `Utf8VecMut`, unparameterized
  default aliases `Utf8Bytes` and `Utf8BytesMut`, and numeric-budget aliases
  `Utf8BytesN<N>` and `Utf8BytesMutN<N>`), structurally backed by private
  `#[repr(transparent)]` inner `Vec<u8, S>` and `VecMut<u8, S>` fields that
  preserve `Option` niches and enforce UTF-8 validity across all safe
  constructors, mutators, and leak-safe `Utf8Drain` iteration (with
  `from_utf8_unchecked` as the sole unsafe entry point).
- Shared UTF-8 traits and helpers: sealed `Utf8Buf` and `Utf8BufMut`,
  unconditional `ToUtf8Bytes` (including fallible `try_to_utf8bytes` and
  `try_to_utf8bytes_n`), `StrExt` under `alloc`/`std` (with `try_*` twins),
  the `format_utf8bytes!` macro, and fallible all-or-nothing `try_write_fmt`
  on both `BytesMut` and `Utf8BytesMut` returning `Utf8FormatError`.
- The panicking UTF-8 forms (`insert`, `insert_str`, `replace_range`, the
  `Utf8BufMut` pushes, `to_utf8bytes`, `to_utf8bytes_n` and
  `format_utf8bytes!`) abort on a refused allocation, as the collections of std
  do, and `try_from_utf8_lossy` hands its input back when the replacement
  string does not fit.
- UTF-8 error types in `error` and re-exported at crate root:
  `InvalidCharBoundary`, `Utf8IndexError`, `Utf8EditError`, `Utf8FormatError`,
  `FromUtf8Error<B>`, and `FromBytesError`.
- Feature integrations for `Utf8Vec<S>` and `Utf8VecMut<S>`: `serde`
  (`Serialize`/`Deserialize` via string/UTF-8 visitors with invalid-UTF-8
  rejection and zero-copy string adoption), `borsh` (bounded precheck reads
  and UTF-8 validation), `schemars` (`JsonSchema` with `"type": "string"`
  and `"maxLength"`, an upper bound: JSON Schema counts characters where the
  handle counts bytes, so a string of multibyte characters within it can still
  be refused), `arbitrary`, `quickcheck` (with
  character-boundary shrinking for oversized static slices), and `proptest`
  (`utf8_bytes` and `utf8_bytes_mut` strategies plus `Arbitrary` impls).
- `Vec::slice` and `Vec::try_slice` return an empty vector that holds no storage
  for an empty range, as `bytes::Bytes::slice` does, so an empty view no longer
  keeps an owner such as a file mapping alive. An advanced window keeps it, as
  `bytes::Bytes::advance` does. `LocalVec::slice` and `LocalVec::try_slice` keep
  the owner for an empty range, a departure from `bytes`, which has no
  thread-local type and no original-`Rc` API: every `LocalVec` holds its owner,
  so `try_into_original_rc` gives the same answer at every length.
- Custom owner storage now extends to thread-local handles and typed byte-owner
  reinterpretation: `LocalVec::from_owner` and `LocalVec::try_from_owner` adopt
  arbitrary single-threaded `AsRef<[T]> + 'static` owners without requiring
  `Send` or `Sync`, alongside `LocalVec::try_into_original_rc`, which returns a
  custom-owner handle as `Err`, and zero-copy
  `From<LocalThinVec<T>> for LocalVec<T>`. Optional `bytemuck` and `zerocopy`
  features add `try_from_bytemuck_owner` and `try_from_zerocopy_owner` on both
  `Vec<T, S>` and `LocalVec<T, S>`, returning `ByteOwnerError<O>` and
  `ByteOwnerErrorKind`, which hand the owner back, on size, alignment, ZST, or
  budget failures (supporting both aligned primitives and `zerocopy::byteorder`
  unaligned types, tested alongside `memmap2` file mappings).
- `ThinVec<T>` and `LocalThinVec<T>` add single-word, reference-counted
  immutable slice handles (`size_of::<ThinVec<T>>() == size_of::<usize>()` and
  `size_of::<LocalThinVec<T>>() == size_of::<usize>()`, preserving `Option`
  niche optimization) with zero-allocation empty sentinels, `O(1)`
  `Clone`, support for non-`Copy`, zero-sized, and over-aligned elements,
  `try_*` constructors returning `TryReserveError` (`try_from_vec` and
  `try_from_boxed_slice` hand their input back instead, as the crate's other
  constructors of those names do), and generic `serde`
  (`Serialize`/`Deserialize` via `serde_core` with zero-allocation empty
  sequences and `Option` niche preservation). `ThinVec<T>` uses atomic
  reference counts and converts zero-copy into `Vec<T>`, while
  `LocalThinVec<T>` uses a non-atomic `Cell<usize>` reference count under
  `alloc` or `std` (without requiring pointer-width atomics).
- Default and zero-budget `Vec`, `VecMut`, and `LocalVec` handles and
  their `Option`s use four machine words, matching `bytes::Bytes` (16 bytes on
  32-bit targets and 32 bytes on 64-bit targets). Both default `Vec<u8>` and
  `VecMut<u8>` hold 30 inline bytes on 64-bit targets and 14 on 32-bit targets.
  The zero-budget inline capacity remains zero.
- `Bytes`, `BytesMut`, `BytesN` and `BytesMutN` name the byte handles, and
  `DefaultSize` names the default budget. `Bytes` and `BytesMut` have no budget
  parameter, so their constructors need no type annotation.
- `Vec` and `VecMut` implement `Deref` to a slice, `AsRef`, `Borrow`,
  `PartialEq`, `Eq`, `PartialOrd`, `Ord` and `Hash` by their elements, the same
  comparisons with slices, arrays and vectors, and for bytes with `str` and
  `String`, on either side, `Debug` as a slice prints, `LowerHex` and `UpperHex`
  for bytes, and `IntoIterator` by reference. `VecMut` adds `DerefMut`,
  `AsMut`, `BorrowMut`, `Default`, `Clone`, `Extend` and `FromIterator`, and
  `Vec` adds `FromIterator`. The conversions of `bytes` are added: from static
  slices and text without copying, from `String`, from `VecMut` into `std::vec::Vec`,
  from `VecMut<u8>` into `Vec<u8>` on the budgets whose `freeze` cannot
  fail, which leaves out the two-word budget, and from `&[u8]` and `&str` into
  `VecMut<u8>` with `alloc` or `std` on the budgets that can grow, which
  leaves out the one-word budget. Without either feature, `VecMut<u8>`
  implements `TryFrom<&[u8]>` and `TryFrom<&str>` instead, with `TryPutError`.
  `VecMut::try_copy_from_slice` copies a slice into a new buffer, growing it
  where it can, and returns an error where it cannot.
- `From<std::vec::Vec<T>>` replaces `TryFrom<std::vec::Vec<T>>` for `Vec<T, U0>`, and the default
  budget has it too. It adopts the vector as `try_from_vec` does, so an
  unallocated empty vector now gives an inline empty handle. A vector of
  zero-sized elements longer than `isize::MAX` panics; `try_from_shared_vec`
  returns it.
- The `error` module holds the errors of the `try_*` operations:
  `OutOfBounds`, `RangeOutOfBounds`, `TryPutError`, `TryReserveError` and
  `ByteEditError`. `try_split_to`, `try_split_off` and `try_slice_ref` return an
  error or `None` where `split_to`, `split_off` and `slice_ref` panic.
  `try_copy_from_slice` returns `Result<_, TryPutError>` instead of `Option`, and
  `from_slice` copies as `copy_from_slice` does.
- The twins of the operations that guard storage: `try_slice` on `Vec` and
  `LocalVec`, and `try_advance` on those and on `VecMut`;
  `VecMut::try_split_off`,
  `try_reserve`, `try_with_capacity`, `try_extend_from_slice`,
  `try_extend_from_within` and `try_zeroed`. Each returns an error where its
  panicking form panics, and leaves the elements unchanged when it does. The
  allocating twins also return `TryReserveError::AllocError` when the
  allocator refuses, where the panicking forms abort. `VecMut::try_resize`
  and `try_extend` are the twins of `resize` and `Extend`, and `VecMut<u8>`
  implements `fmt::Write`, which returns `fmt::Error` and appends nothing where
  `try_extend_from_slice` returns an error.
- The `buf` module adds `Buf` and `BufMut`, re-exported at the root: the traits
  of `bytes` 1.12, with the same methods, defaults, panics and safety contract,
  and with `UninitSlice` and the `Take`, `Chain`, `Limit` and `IntoIter`
  adapters, plus `Reader` and `Writer` with `std`. Each method that panics on
  its arguments has a `try_*` twin, from `try_advance` and `try_get_u8` to
  `try_copy_to_bytes`, from `try_advance_mut` and `try_put` to `try_put_f64_ne`,
  and `try_write_byte`, `try_copy_from_slice`, `try_index` and `try_index_mut`
  on `UninitSlice`. The `try_put_*_checked` writes refuse a value that the byte
  count cannot represent. The variable-width integer twins return
  `TryGetIntegerError`, with an error for a byte count past 8 where those of
  `bytes` panic. The default `copy_to_bytes` calls `try_copy_to_bytes`, and the
  default `put` calls `try_put`, each the one method to override. `put` refuses
  a source whose count is `usize::MAX`, which can be saturated. The copies that
  pull a source chunk by chunk stop where it breaks its contract, with an empty
  chunk or a count that does not fall by the bytes taken: the twins return the
  error and the forms panic. `Writer` keeps the default `write_all` of `Write`.
  `IntoIter` is an `ExactSizeIterator` only where the count of its buffer is
  exact, which that of a `Chain` is not. The new errors are `TryGetError`,
  `TryGetIntegerError`, `TryPutIntegerError`, `TryPutIntegerCheckedError`,
  `InvalidIntegerLength`, `TryCopyToBytesError` and `LengthMismatch`. `Buf` is
  implemented for `&[u8]`, for `Vec<u8>` from its cursor, for `VecMut<u8>` from
  its front and for `&mut T`, and with `alloc` or `std` for `Box<T>`,
  `VecDeque<u8>` and `LocalVec<u8>`, and with `std` for `std::io::Cursor`.
  `BufMut` is implemented for `&mut [u8]`, `&mut [MaybeUninit<u8>]`,
  `VecMut<u8>` and `&mut T`, and with `alloc` or `std` for `std::vec::Vec<u8>`
  and `Box<T>`. A `VecMut<u8>` that cannot grow counts the room that reading
  freed before its cursor, which its writes reclaim. `copy_to_bytes` returns a
  `Bytes` on the same storage at every budget: a `Vec<u8>` splits a static or
  heap window off as `split_to` does, so a long static frame needs no shared
  ownership, and copies only an inline window; with shared ownership a
  `VecMut<u8>` splits off and freezes a heap frame longer than a `Bytes` holds
  inline, except at the two-word budget, and copies every other frame; a
  `LocalVec<u8>` copies. With shared ownership `put` into an empty inline buffer
  of the default budget or of three words or more takes over, without copying,
  the storage of a frame longer than that buffer holds inline: the whole heap
  window of a `Vec<u8>` of any budget, where its `try_into_mut` would take the
  window without copying, or the front of a heap-backed `VecMut<u8>` of any
  budget but the two-word one. It never calls the source's `copy_to_bytes`.
  `Vec<u8>` and `VecMut<u8>` iterate over their bytes by value.
- The integrations, each a feature that turns on its dependency alone, for
  `Vec<u8, S>`, `VecMut<u8, S>` and `LocalVec<u8, S>` at every budget, as
  smol-bytes implements them: `serde`, `Serialize` and `Deserialize` through
  `serde_core`; `borsh`; `schemars`, `JsonSchema`; and `arbitrary`,
  `quickcheck` and `proptest`, whose `packvec::proptest` module adds `bytes`,
  `bytes_mut` and `local_bytes`, strategies at lengths in a range. Input past
  what a budget holds is a deserialization error, and the generators draw
  lengths on both sides of the inline capacity. A `LocalVec` holds an `Rc`
  only on three machine words or more, so the impls that make or describe one
  are on those budgets, and they refuse more bytes than an `Rc` holds. A
  refused allocation aborts, as the collections of std do. The `proptest`
  feature needs Rust 1.88 where the resolver takes proptest 1.12; at 1.85 an
  MSRV-aware resolver takes 1.11. `borsh` and `schemars` need a global
  allocator, and `schemars` pointer-width atomics.
  `LocalVec` implements `Debug`, as a slice prints.
