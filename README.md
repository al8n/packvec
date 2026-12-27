<div align="center">
<h1>packvec</h1>
</div>
<div align="center">

Compact vector handles with inline storage.

[<img alt="github" src="https://img.shields.io/badge/github-al8n/packvec-8da0cb?style=for-the-badge&logo=Github" height="22">][Github-url]
<img alt="LoC" src="https://img.shields.io/endpoint?url=https%3A%2F%2Fgist.githubusercontent.com%2Fal8n%2F327b2a8aef9003246e45c6e47fe63937%2Fraw%2Fpackvec" height="22">
[<img alt="Build" src="https://img.shields.io/github/actions/workflow/status/al8n/packvec/ci.yml?logo=Github-Actions&style=for-the-badge" height="22">][CI-url]
[<img alt="codecov" src="https://img.shields.io/codecov/c/gh/al8n/packvec?style=for-the-badge&logo=codecov" height="22">][codecov-url]

[<img alt="docs.rs" src="https://img.shields.io/badge/docs.rs-packvec-66c2a5?style=for-the-badge&labelColor=555555&logo=data:image/svg+xml;base64,PHN2ZyByb2xlPSJpbWciIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyIgdmlld0JveD0iMCAwIDUxMiA1MTIiPjxwYXRoIGZpbGw9IiNmNWY1ZjUiIGQ9Ik00ODguNiAyNTAuMkwzOTIgMjE0VjEwNS41YzAtMTUtOS4zLTI4LjQtMjMuNC0zMy43bC0xMDAtMzcuNWMtOC4xLTMuMS0xNy4xLTMuMS0yNS4zIDBsLTEwMCAzNy41Yy0xNC4xIDUuMy0yMy40IDE4LjctMjMuNCAzMy43VjIxNGwtOTYuNiAzNi4yQzkuMyAyNTUuNSAwIDI2OC45IDAgMjgzLjlWMzk0YzAgMTMuNiA3LjcgMjYuMSAxOS45IDMyLjJsMTAwIDUwYzEwLjEgNS4xIDIyLjEgNS4xIDMyLjIgMGwxMDMuOS01MiAxMDMuOSA1MmMxMC4xIDUuMSAyMi4xIDUuMSAzMi4yIDBsMTAwLTUwYzEyLjItNi4xIDE5LjktMTguNiAxOS45LTMyLjJWMjgzLjljMC0xNS05LjMtMjguNC0yMy40LTMzLjd6TTM1OCAyMTQuOGwtODUgMzEuOXYtNjguMmw4NS0zN3Y3My4zek0xNTQgMTA0LjFsMTAyLTM4LjIgMTAyIDM4LjJ2LjZsLTEwMiA0MS40LTEwMi00MS40di0uNnptODQgMjkxLjFsLTg1IDQyLjV2LTc5LjFsODUtMzguOHY3NS40em0wLTExMmwtMTAyIDQxLjQtMTAyLTQxLjR2LS42bDEwMi0zOC4yIDEwMiAzOC4ydi42em0yNDAgMTEybC04NSA0Mi41di03OS4xbDg1LTM4Ljh2NzUuNHptMC0xMTJsLTEwMiA0MS40LTEwMi00MS40di0uNmwxMDItMzguMiAxMDIgMzguMnYuNnoiPjwvcGF0aD48L3N2Zz4K" height="20">][doc-url]
[<img alt="crates.io" src="https://img.shields.io/crates/v/packvec?style=for-the-badge&logo=data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0iaXNvLTg4NTktMSI/Pg0KPCEtLSBHZW5lcmF0b3I6IEFkb2JlIElsbHVzdHJhdG9yIDE5LjAuMCwgU1ZHIEV4cG9ydCBQbHVnLUluIC4gU1ZHIFZlcnNpb246IDYuMDAgQnVpbGQgMCkgIC0tPg0KPHN2ZyB2ZXJzaW9uPSIxLjEiIGlkPSJMYXllcl8xIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHhtbG5zOnhsaW5rPSJodHRwOi8vd3d3LnczLm9yZy8xOTk5L3hsaW5rIiB4PSIwcHgiIHk9IjBweCINCgkgdmlld0JveD0iMCAwIDUxMiA1MTIiIHhtbDpzcGFjZT0icHJlc2VydmUiPg0KPGc+DQoJPGc+DQoJCTxwYXRoIGQ9Ik0yNTYsMEwzMS41MjgsMTEyLjIzNnYyODcuNTI4TDI1Niw1MTJsMjI0LjQ3Mi0xMTIuMjM2VjExMi4yMzZMMjU2LDB6IE0yMzQuMjc3LDQ1Mi41NjRMNzQuOTc0LDM3Mi45MTNWMTYwLjgxDQoJCQlsMTU5LjMwMyw3OS42NTFWNDUyLjU2NHogTTEwMS44MjYsMTI1LjY2MkwyNTYsNDguNTc2bDE1NC4xNzQsNzcuMDg3TDI1NiwyMDIuNzQ5TDEwMS44MjYsMTI1LjY2MnogTTQzNy4wMjYsMzcyLjkxMw0KCQkJbC0xNTkuMzAzLDc5LjY1MVYyNDAuNDYxbDE1OS4zMDMtNzkuNjUxVjM3Mi45MTN6IiBmaWxsPSIjRkZGIi8+DQoJPC9nPg0KPC9nPg0KPGc+DQo8L2c+DQo8Zz4NCjwvZz4NCjxnPg0KPC9nPg0KPGc+DQo8L2c+DQo8Zz4NCjwvZz4NCjxnPg0KPC9nPg0KPGc+DQo8L2c+DQo8Zz4NCjwvZz4NCjxnPg0KPC9nPg0KPGc+DQo8L2c+DQo8Zz4NCjwvZz4NCjxnPg0KPC9nPg0KPGc+DQo8L2c+DQo8Zz4NCjwvZz4NCjxnPg0KPC9nPg0KPC9zdmc+DQo=" height="22">][crates-url]
[<img alt="crates.io" src="https://img.shields.io/crates/d/packvec?color=critical&logo=data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBzdGFuZGFsb25lPSJubyI/PjwhRE9DVFlQRSBzdmcgUFVCTElDICItLy9XM0MvL0RURCBTVkcgMS4xLy9FTiIgImh0dHA6Ly93d3cudzMub3JnL0dyYXBoaWNzL1NWRy8xLjEvRFREL3N2ZzExLmR0ZCI+PHN2ZyB0PSIxNjQ1MTE3MzMyOTU5IiBjbGFzcz0iaWNvbiIgdmlld0JveD0iMCAwIDEwMjQgMTAyNCIgdmVyc2lvbj0iMS4xIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHAtaWQ9IjM0MjEiIGRhdGEtc3BtLWFuY2hvci1pZD0iYTMxM3guNzc4MTA2OS4wLmkzIiB3aWR0aD0iNDgiIGhlaWdodD0iNDgiIHhtbG5zOnhsaW5rPSJodHRwOi8vd3d3LnczLm9yZy8xOTk5L3hsaW5rIj48ZGVmcz48c3R5bGUgdHlwZT0idGV4dC9jc3MiPjwvc3R5bGU+PC9kZWZzPjxwYXRoIGQ9Ik00NjkuMzEyIDU3MC4yNHYtMjU2aDg1LjM3NnYyNTZoMTI4TDUxMiA3NTYuMjg4IDM0MS4zMTIgNTcwLjI0aDEyOHpNMTAyNCA2NDAuMTI4QzEwMjQgNzgyLjkxMiA5MTkuODcyIDg5NiA3ODcuNjQ4IDg5NmgtNTEyQzEyMy45MDQgODk2IDAgNzYxLjYgMCA1OTcuNTA0IDAgNDUxLjk2OCA5NC42NTYgMzMxLjUyIDIyNi40MzIgMzAyLjk3NiAyODQuMTYgMTk1LjQ1NiAzOTEuODA4IDEyOCA1MTIgMTI4YzE1Mi4zMiAwIDI4Mi4xMTIgMTA4LjQxNiAzMjMuMzkyIDI2MS4xMkM5NDEuODg4IDQxMy40NCAxMDI0IDUxOS4wNCAxMDI0IDY0MC4xOTJ6IG0tMjU5LjItMjA1LjMxMmMtMjQuNDQ4LTEyOS4wMjQtMTI4Ljg5Ni0yMjIuNzItMjUyLjgtMjIyLjcyLTk3LjI4IDAtMTgzLjA0IDU3LjM0NC0yMjQuNjQgMTQ3LjQ1NmwtOS4yOCAyMC4yMjQtMjAuOTI4IDIuOTQ0Yy0xMDMuMzYgMTQuNC0xNzguMzY4IDEwNC4zMi0xNzguMzY4IDIxNC43MiAwIDExNy45NTIgODguODMyIDIxNC40IDE5Ni45MjggMjE0LjRoNTEyYzg4LjMyIDAgMTU3LjUwNC03NS4xMzYgMTU3LjUwNC0xNzEuNzEyIDAtODguMDY0LTY1LjkyLTE2NC45MjgtMTQ0Ljk2LTE3MS43NzZsLTI5LjUwNC0yLjU2LTUuODg4LTMwLjk3NnoiIGZpbGw9IiNmZmZmZmYiIHAtaWQ9IjM0MjIiIGRhdGEtc3BtLWFuY2hvci1pZD0iYTMxM3guNzc4MTA2OS4wLmkwIiBjbGFzcz0iIj48L3BhdGg+PC9zdmc+&style=for-the-badge" height="22">][crates-url]
<img alt="license" src="https://img.shields.io/badge/License-Apache%202.0/MIT-blue.svg?style=for-the-badge&fontColor=white&logoColor=f5c076&logo=data:image/svg+xml;base64,PCFET0NUWVBFIHN2ZyBQVUJMSUMgIi0vL1czQy8vRFREIFNWRyAxLjEvL0VOIiAiaHR0cDovL3d3dy53My5vcmcvR3JhcGhpY3MvU1ZHLzEuMS9EVEQvc3ZnMTEuZHRkIj4KDTwhLS0gVXBsb2FkZWQgdG86IFNWRyBSZXBvLCB3d3cuc3ZncmVwby5jb20sIFRyYW5zZm9ybWVkIGJ5OiBTVkcgUmVwbyBNaXhlciBUb29scyAtLT4KPHN2ZyBmaWxsPSIjZmZmZmZmIiBoZWlnaHQ9IjgwMHB4IiB3aWR0aD0iODAwcHgiIHZlcnNpb249IjEuMSIgaWQ9IkNhcGFfMSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIiB4bWxuczp4bGluaz0iaHR0cDovL3d3dy53My5vcmcvMTk5OS94bGluayIgdmlld0JveD0iMCAwIDI3Ni43MTUgMjc2LjcxNSIgeG1sOnNwYWNlPSJwcmVzZXJ2ZSIgc3Ryb2tlPSIjZmZmZmZmIj4KDTxnIGlkPSJTVkdSZXBvX2JnQ2FycmllciIgc3Ryb2tlLXdpZHRoPSIwIi8+Cg08ZyBpZD0iU1ZHUmVwb190cmFjZXJDYXJyaWVyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiLz4KDTxnIGlkPSJTVkdSZXBvX2ljb25DYXJyaWVyIj4gPGc+IDxwYXRoIGQ9Ik0xMzguMzU3LDBDNjIuMDY2LDAsMCw2Mi4wNjYsMCwxMzguMzU3czYyLjA2NiwxMzguMzU3LDEzOC4zNTcsMTM4LjM1N3MxMzguMzU3LTYyLjA2NiwxMzguMzU3LTEzOC4zNTcgUzIxNC42NDgsMCwxMzguMzU3LDB6IE0xMzguMzU3LDI1OC43MTVDNzEuOTkyLDI1OC43MTUsMTgsMjA0LjcyMywxOCwxMzguMzU3UzcxLjk5MiwxOCwxMzguMzU3LDE4IHMxMjAuMzU3LDUzLjk5MiwxMjAuMzU3LDEyMC4zNTdTMjA0LjcyMywyNTguNzE1LDEzOC4zNTcsMjU4LjcxNXoiLz4gPHBhdGggZD0iTTE5NC43OTgsMTYwLjkwM2MtNC4xODgtMi42NzctOS43NTMtMS40NTQtMTIuNDMyLDIuNzMyYy04LjY5NCwxMy41OTMtMjMuNTAzLDIxLjcwOC0zOS42MTQsMjEuNzA4IGMtMjUuOTA4LDAtNDYuOTg1LTIxLjA3OC00Ni45ODUtNDYuOTg2czIxLjA3Ny00Ni45ODYsNDYuOTg1LTQ2Ljk4NmMxNS42MzMsMCwzMC4yLDcuNzQ3LDM4Ljk2OCwyMC43MjMgYzIuNzgyLDQuMTE3LDguMzc1LDUuMjAxLDEyLjQ5NiwyLjQxOGM0LjExOC0yLjc4Miw1LjIwMS04LjM3NywyLjQxOC0xMi40OTZjLTEyLjExOC0xNy45MzctMzIuMjYyLTI4LjY0NS01My44ODItMjguNjQ1IGMtMzUuODMzLDAtNjQuOTg1LDI5LjE1Mi02NC45ODUsNjQuOTg2czI5LjE1Miw2NC45ODYsNjQuOTg1LDY0Ljk4NmMyMi4yODEsMCw0Mi43NTktMTEuMjE4LDU0Ljc3OC0zMC4wMDkgQzIwMC4yMDgsMTY5LjE0NywxOTguOTg1LDE2My41ODIsMTk0Ljc5OCwxNjAuOTAzeiIvPiA8L2c+IDwvZz4KDTwvc3ZnPg==" height="22">

[<img alt="Discord" src="https://img.shields.io/discord/835936528140206122?style=for-the-badge&logo=discord&logoColor=white&label=Discord&color=7289da" height="22">][discord]

</div>

## Introduction

`packvec` provides `Vec<T, S>` and `VecMut<T, S>`: handles that own small
sequences of `Copy` elements inline, with no heap allocation. An immutable `Vec`
can also borrow static data or share owned data (a `std::vec::Vec`, `Box<[T]>`,
`Arc<[T]>`, or any `AsRef<[T]>` owner such as a memory map), and with `std` or
`alloc` a `VecMut` can hold a growable vector-backed window.

For a positive [`typenum`](https://docs.rs/typenum) size `S`, the handle is exactly `S` bytes, cursor
included, and so is its `Option`. A `VecMut` holds its allocator beside them, which takes no room
unless it has a size; a `Vec` leaves it in its heap block. The default is four machine words, the size
of `bytes::Bytes` (16 bytes on 32-bit targets, 32 on 64-bit). `U0` keeps that
size and disables inline elements. The inline operations need only `core`.

Every handle takes a caller's allocator as its last parameter, `A`. With the default one, `Global`,
nothing is different, and no code has to name it. [Allocators](#allocators) says what to know with
any other.

This is a good fit when most sequences are small and cloned or sliced often —
tokens, keys, field names, protocol headers — and allocation pressure matters.

## Install

```toml
[dependencies]
packvec = "0.2"
```

## Quick start

`VecN<T, N>` and `VecMutN<T, N>` name the handles by a numeric byte count.
`Bytes`, `BytesMut`, `BytesN<N>` and `BytesMutN<N>` are the `u8` aliases; the
two default ones take no parameter, so `Bytes::new()` needs no annotation.
Handles dereference to a slice, and compare, order and hash by their elements.

```rust
use packvec::{VecMut, VecMutN, typenum::U24};

let mut bytes: VecMut<u8, U24> = VecMutN::<u8, 24>::try_inline_from_slice(b"key=value").unwrap();
bytes.advance(4);
bytes.as_mut_slice().make_ascii_uppercase();
assert_eq!(bytes.as_slice(), b"VALUE");
```

```rust
use packvec::{Bytes, BytesMut};

let mut buffer = BytesMut::new();
buffer.extend_from_slice(b"hello");
let frozen: Bytes = buffer.freeze();
assert_eq!(frozen, *b"hello");
assert_eq!(&frozen[1..], b"ello");
assert_eq!(Bytes::from("hello"), frozen);
```

`Buf` and `BufMut` (root and `buf` module) are the traits of `bytes`, with a
`try_*` twin for each method that can panic. `Vec<u8>` reads from its cursor
and `VecMut<u8>` writes after its elements, over every allocator. `copy_to_bytes`
and `put` move storage without a copy only between handles of the default
allocator; `split_to`, `freeze` and `unsplit` do it over any.

```rust
use packvec::{Buf, BufMut, BytesMut};

let mut buffer = BytesMut::new();
buffer.put_u16(0x1234);
buffer.put_slice(b"body");
let mut frame = buffer.freeze();
assert_eq!(frame.get_u16(), 0x1234);
assert_eq!(frame.chunk(), b"body");
assert!(frame.try_get_u64().is_err());
assert_eq!(frame.remaining(), 4);
```

## Types

| Type | Storage | Mutable | Purpose |
| --- | --- | :---: | --- |
| `Vec<T, S, A>` / `VecN<T, N, A>` | Inline, static, or shared heap | No | Immutable shared view |
| `VecMut<T, S, A>` / `VecMutN<T, N, A>` | Inline, then a growable vector window | Yes | Mutable buffer |
| `Bytes<A>` / `BytesMut<A>` (`BytesN`, `BytesMutN`) | The `u8` aliases at the default budget | No / Yes | `bytes` look-alikes |
| `Utf8Vec<S, A>` / `Utf8VecMut<S, A>` | UTF-8 wrappers over the byte handles | No / Yes | `Utf8Bytes`, `Utf8BytesMut` (`Utf8BytesN`, `Utf8BytesMutN`) |
| `LocalVec<T, S, A>` / `LocalVecN<T, N, A>` | `Rc`, vector or single-threaded owner | No | Thread-local shared view (`alloc`/`std`) |
| `ThinVec<T, A>` / `LocalThinVec<T, A>` | One word, reference-counted | No | Thin shared slice |

`error` holds the errors of the `try_*` operations. Static constructors, `len`
and `is_empty` are `const`.

## Budgets

Positive budgets are multiples of 4 through 8192 on 32-bit targets and of 8
through 8192 on 64-bit targets; `MAX_HANDLE_BYTES` is the largest. An
unsupported size is a compile-time error, and `InlineSize` is sealed.

| Requested budget | Inline cursor bytes | Inline capacity for `u8` |
| --- | --- | --- |
| 0 (four-word handle) | — | 0 |
| 4 (32-bit only), 8 | 1 | 3, 7 |
| 12 (32-bit only) or 16 through 128 | 2 | 10 or 14 through 126 |
| 132 (32-bit only) or 136 through 8192 | 4 | 128 or 132 through 8188 |

`VecN<u8, 24>` holds 22 bytes and `VecN<u32, 24>` five elements;
`INLINE_CAPACITY` gives the limit for a type and budget, and `try_inline_from_slice`
returns `None` past it. Handles are word aligned, so an element needing more
alignment has zero inline capacity. A zero-sized element counts as one payload
byte. Generic code uses `S: InlineSize` (`S::USIZE`, `S::HANDLE_BYTES`),
`S: WritableSize<T>` for mutable constructors (positive sizes need `T: Copy`,
`U0` accepts any `T`), or `AssocInlineSize` to go from a `const N: usize` to its
type-level size.

A handle of budget `U0`, `Vec`, `Utf8Vec` and `VecMut` alike, never holds elements in itself, whatever
is done with it. With shared ownership, heap elements stay where they are under `clone` of an immutable
handle, `slice`, `split_off`, `split_to` and `freeze`. That is the budget for code that gives their
address away, such as a driver of `io_uring` or of a device.

`S: SharedSize` bounds `copy_from_slice`, `copy_from_slice_in`, `copy_from_str`, and
`copy_from_str_in` to the budgets on which copying never runs out of capacity: `U0` and every
budget of three words or more, where shared ownership is available. Smaller budgets and builds
without shared ownership use `try_copy_from_slice` / `try_copy_from_str` instead, so a budget
that cannot spill to shared storage is a compile error and not a panic.

```rust
use packvec::{VecN, MAX_HANDLE_BYTES};

#[repr(transparent)]
struct UserId(u16);

assert_eq!(MAX_HANDLE_BYTES, 8192);
assert_eq!(VecN::<u8, MAX_HANDLE_BYTES>::INLINE_CAPACITY, 8188);
assert_eq!(VecN::<UserId, MAX_HANDLE_BYTES>::INLINE_CAPACITY, 4094);
```

```compile_fail
use packvec::{InlineSize, typenum::U1};
fn supported<S: InlineSize>() {}
supported::<U1>();
```

```compile_fail
use core::mem::size_of;
use packvec::VecN;
let _ = VecN::<u8, { size_of::<usize>() / 2 }>::try_inline_from_slice(b"a");
```

```compile_fail
use core::mem::size_of;
use packvec::VecN;
let _ = VecN::<u8, { 2 * size_of::<usize>() + size_of::<usize>() / 2 }>::try_inline_from_slice(b"abc");
```

```compile_fail
use core::mem::size_of;
use packvec::VecMutN;
let _ = VecMutN::<u8, { 8192 + size_of::<usize>() }>::try_inline_from_slice(&[]);
```

```compile_fail
use packvec::InlineSize;
struct CustomSize;
impl InlineSize for CustomSize {}
```

## Cloning, slicing and shared storage

- Cloning an inline `Vec` copies the whole handle; cloning a static or
  heap-backed one copies a descriptor, never the elements. Each clone has its own
  cursor.
- `slice(range)` is a window relative to the current view: inline handles copy
  once, static and heap windows keep pointing into the original storage, and an
  empty range holds no storage, as in `bytes`. `slice_ref`, `split_off` and
  `split_to` partition the view; `try_slice_ref`, `try_split_off` and
  `try_split_to` return `None` or `OutOfBounds` instead of panicking.
- `Vec::from_static` borrows a `&'static [T]` (any `Sync` element, no `Clone`
  needed) with no allocation or reference count, using only `core`.
  `try_from_static` returns `None` below three words or past `isize::MAX`
  elements.
- `Vec::try_from_vec` adopts a `std::vec::Vec<T>` (`Copy + Send + Sync`) without
  copying: a handle of three words or more keeps the allocation, a two-word handle
  does so within a smaller length limit, and smaller handles copy what fits
  inline. An exact-capacity vector needs no extra allocation to adopt or to
  convert back; the first clone or range allocates a reference-counted owner.
  `try_from_shared_vec` always shares, for any `T: Send + Sync`.
- `try_from_boxed_slice` and `try_from_arc` (also `TryFrom`) adopt a `Box<[T]>` or
  an `Arc<[T]>`; a failed conversion returns the original owner, that of a vector or a box in a
  `ConversionError` that says why. `from_owner` and
  `try_from_owner` keep an `AsRef<[T]> + Send + 'static` owner such as
  `memmap2::Mmap` alive. With `bytemuck` or `zerocopy`, `try_from_bytemuck_owner`
  and `try_from_zerocopy_owner` reinterpret a byte owner and return a
  `ByteOwnerError` that hands it back.
- `LocalVec<T>` is the single-threaded form: it adopts an `Rc<[T]>`, a
  `std::vec::Vec<T>` or any `AsRef<[T]> + 'static` owner with no `Send` or `Sync` bound, needs only
  `alloc` or `std` (no atomics), and `try_into_original_rc` recovers the `Rc`.
- `is_unique` reports whether the window can become mutable without copying;
  `try_into_mut` returns the handle when it is shared, static or custom-owned;
  `into_mut` clones when needed; `try_into_vec` moves out without cloning.
- `Vec<T, U0>` has no inline capacity for any `T`; `VecN::<T, 0>::empty()` uses
  only `core`, and `Vec::blank()` / `Utf8Vec::blank()` construct `const` empty handles
  for any budget and allocator without requiring `A: Default`. With shared ownership,
  `From<std::vec::Vec<T>>` takes any `Send + Sync` element, including non-`Clone` ones;
  with `bytes`, `Vec::from_shared_bytes` / `from_shared_bytes_mut` and
  `Utf8Vec::try_from_shared_bytes` / `try_from_shared_bytes_mut` adopt `bytes::Bytes`
  and `bytes::BytesMut` without copying for every `SharedSize` budget, `U0` included.

```rust
use packvec::{Vec, VecN};

static HEADER: Vec<u8> = Vec::from_static(b"content-type");
let field = HEADER.slice(8..);
assert_eq!(field.as_slice(), b"type");
assert_eq!(field.as_slice().as_ptr(), HEADER.as_slice()[8..].as_ptr());
assert!(VecN::<u8, 8>::try_from_static(b"id").is_none());
```

```rust,ignore
use packvec::Vec;

let whole = Vec::<u8>::try_from_vec((0..32).collect()).unwrap();
let mut tail = whole.clone();
tail.advance(30);
assert_eq!(tail.as_slice(), &[30, 31]);
assert_eq!(whole.len(), 32);
```

```rust,ignore
extern crate alloc;
use alloc::rc::Rc;
use core::cell::Cell;
use packvec::LocalVec;

let values: Rc<[Cell<u8>]> = Rc::from([Cell::new(3), Cell::new(9)]);
let whole = LocalVec::<_>::from_rc(values.clone());
let tail = whole.slice(1..);
tail.as_slice()[0].set(12);
assert_eq!(values[1].get(), 12);
assert!(Rc::ptr_eq(&values, &tail.try_into_original_rc().ok().unwrap()));
```

## Mutable storage

`VecMut::new` starts empty with inline capacity (positive budgets, `Copy`
elements); `U0` accepts any element type and starts with none. `reserve` and
`with_capacity` spill a handle of two words or more to a vector-backed window with
`std` or `alloc`; a one-word handle, or any build without an allocator, stays
bounded by its inline capacity, and `try_inline_from_slice` never spills.
`From<std::vec::Vec<T>>` keeps the vector's allocation and spare capacity.

- `advance` skips a prefix in constant time. `split_off(at)` divides elements and
  capacity (`at <= capacity`), `split_to(at)` needs `at <= len`, and `split()`
  takes the initialized part. Heap splits become disjoint shared windows when
  shared ownership is available.
- `try_unsplit` rejoins adjacent shared windows without moving elements and
  returns the other window on failure; `unsplit` may move elements and grow.
- `try_freeze` turns a window into a `Vec` without copying and returns the
  original in a `ConversionError`; `freeze` panics instead. `try_freeze_shared` accepts any
  `Send + Sync` element at any budget. `into_vec` reuses a unique allocation.

```rust,ignore
use packvec::VecMutN;

let mut words = VecMutN::<String, 0>::from(vec!["one".into(), "two".into()]);
words.advance(1);
words.as_mut_slice()[0].push('!');
assert_eq!(words.as_slice(), &["two!"]);
```

## `ThinVec` and `LocalThinVec`

Single-word, immutable, reference-counted slices; `size_of` and `Option` are
one machine word. Unlike `thin_vec::ThinVec`, they never grow: elements are fixed
at construction and `clone` adds a reference. Empty handles use a sentinel with
no allocation or count write (`ThinVec::new()` works on `core` alone). A
non-empty handle keeps its count, length and elements in one allocation, for any
element type. `ThinVec` needs shared ownership; `LocalThinVec` needs only `alloc`
or `std` and uses a non-atomic count.

Two methods lead back into a `std::vec::Vec`. `try_into_vec` moves the elements of a handle that
is the only one into a new buffer from its own allocator. `into_vec_in(alloc)` clones them into a
buffer from `alloc`, an allocator of any type. Each is one allocation, since the elements share their
block with the count. An empty handle has no allocator to give, so `try_into_vec` returns it
unchanged: `into_vec_in` is the form for a handle that may be empty.

```rust,ignore
use packvec::ThinVec;

let empty = ThinVec::<String>::new();
assert!(empty.is_empty());
assert_eq!(empty.strong_count(), 0);

let values = ThinVec::from(["one".to_owned(), "two".to_owned()]);
let peer = values.clone();
assert_eq!(values.strong_count(), 2);
assert_eq!(peer.as_slice(), ["one", "two"]);
```

## Allocators

An allocator is a `core::alloc::Allocator`, which the crate re-exports with `AllocError`,
`DefaultAlloc` (`DEFAULT_ALLOC` for its constant value) and, with `alloc` or `std`, `Global`.
Without a heap, `DefaultAlloc` is a unit placeholder that refuses every request. Most often an
explicit allocator is a reference to an arena.

| Handle | Size, for any `A` | Where the allocator is |
| --- | --- | --- |
| `ThinVec`, `LocalThinVec` | one word | in the heap block |
| `Vec`, `Utf8Vec`, `LocalVec` | `S` bytes | in the heap block |
| `VecMut`, `Utf8VecMut` | `S` bytes and `A` | in the handle |

```rust,ignore
use packvec::{Buf, BufMut, Bytes, BytesMut};

// `arena` is any allocator: `&arena` is one too.
let mut buffer = BytesMut::new_in(&arena);
buffer.put_slice(&message);

// A frame in the arena, which `split_to` and `freeze` move and do not copy.
let mut head = buffer.split_to(64).freeze();
let name = head.slice(4..20);

// A frame that outlives the arena: a copy, in a `Bytes` of the default allocator.
let kept: Bytes = head.copy_to_bytes(40);
```

What to know with an allocator of your own:

- An immutable handle that is inline, static or empty has no block, and so no allocator: `allocator()`
  is an `Option`. A conversion of such a handle takes one, as `try_into_mut_in(alloc)` does.
- A `try_*_in` that fails drops the allocator it was given. Pass `&arena` to keep the arena.
- Freezing a short buffer, whose elements are inline, drops the arena that the buffer owns.
- `Vec::try_from_vec` keeps an exact-capacity vector without a block if its allocator has no size and
  no destructor. Its first clone, slice or split allocates one, and ends the process if that is
  refused. Call `try_share()` first to get an `AllocError` on refusal and keep the handle unchanged.
  After success, the handle and its clones, slices and splits need no further block.
  A handle that `copy_from_slice_in` or `from_owner_in` made has its block already, and so has
  one of three words or more that a buffer froze into.
- Splitting a buffer clones its allocator. The memory that the halves share stays with the original.
- An immutable handle over an allocator that is not both `Send` and `Sync` stays on its thread, and
  works there from `new_in` to `freeze` and back. A buffer goes where its allocator may go.
- `ThinVec::into_vec_in(alloc)` always clones into `alloc`. `Vec::into_vec_in(alloc)` takes the block
  of a handle that is alone, with its own allocator, and drops `alloc`.
- An allocator must not unwind, as its trait says; one that does may leak.

`Buf` and `BufMut` hand frames over as handles of the default allocator, which may free only its own
blocks. So the same call can be free with one allocator and a copy with another:

| Call | Default allocator | Any other |
| --- | --- | --- |
| `copy_to_bytes`, from a `'static` slice | no copy | no copy |
| `copy_to_bytes`, from a heap block | no copy, but for a short frame of a buffer and any of a two-word one | a copy |
| `put` of a long frame into an empty buffer | no copy, where the source can give its storage up | a copy |
| `bytes::Bytes::from(handle)`, from a heap block | no copy | no copy, for `A: Send + Sync + 'static` |

`split_to(len)` of a `Vec` copies no block with any allocator, nor does `split_to(len).freeze()` of a
buffer of three words or more with any that can be cloned. The docs of each method have the exact
terms.

What happens when memory is refused is in the return type of a `try_*` method:

| It returns | When memory is refused |
| --- | --- |
| `AllocError`, as `try_share` does on `Vec`, `Utf8Vec` and `LocalVec` | the handle keeps its contents and their address |
| `TryReserveError`, `ByteEditError`, `Utf8EditError`, `Utf8FormatError` or `ByteOwnerError`, as the `try_*_in` constructors do that copy or make room, `try_reserve`, and the `try_*` methods that add elements | the error says `AllocError` |
| `ConversionError`, as the conversions do that work for every allocator, such as `try_from_vec`, `try_freeze` and `try_into_mut_in` | the value comes back as it was, in an error of the kind `AllocError` |
| any other error, as `try_split_off` and `try_split_to` of a buffer do, `try_copy_from_slice` of a `Vec`, the plain conversions of the default allocator, and the `try_*` methods of `BufMut` | the process ends, as in `std`, and as in every method without `try_` |

`ConversionError::kind` tells the other reasons too: `Unrepresentable`, `Shared` by other handles, or
`ReadOnly` storage.

To write without that risk, ask first with `try_reserve(n)`: no write of up to `n` elements after it
asks for memory. `limit(n)` keeps code that is generic over `BufMut` within them. To split without it,
freeze the buffer once and split the handle: at three words or more its parts share one block and ask
for nothing.

## Features and MSRV

Three tiers. With no features the crate is `no_std` and `core`-only: inline and
static handles, `ThinVec::new()`. `alloc` and `std` are independent; each adds
vector-backed `VecMut`, `LocalVec` and `LocalThinVec`. Shared ownership
(adopting vectors, `Arc`s and owners, `ThinVec`, freezing heap windows) also
needs pointer-width atomics or `extra-platforms`. An integration turns on only its
own dependency, and the tiers forward to its `std`/`alloc` weakly.

| Feature | Description |
| --- | --- |
| `std` (default) | `std`-backed storage; forwards `std` to each enabled dependency |
| `alloc` | Vector-backed storage and `LocalVec` without `std` |
| `extra-platforms` | Implies `alloc`; shared ownership through `portable-atomic` on targets without native pointer-width CAS (forwards to `bytes`) |
| `serde` | `Serialize`/`Deserialize` through `serde_core` |
| `borsh` | Borsh support; links `alloc` |
| `schemars` | Schemars v1 schemas for the serde form; links `alloc`, needs atomics |
| `arbitrary` | `arbitrary` generators; links `std` |
| `quickcheck` | QuickCheck generators; links `std` |
| `proptest` | `proptest` generators and the `packvec::proptest` strategies; links `std` |
| `bytemuck` | `try_from_bytemuck_owner` constructors |
| `zerocopy` | `try_from_zerocopy_owner` constructors |
| `bytes` | `bytes::Buf`/`BufMut` and conversions with `bytes::Bytes`; links `alloc`, needs CAS or `extra-platforms` |
| `pyo3` | Python conversions and classes (with `std`); links `std` and CPython |
| `wasm` | `wasm-bindgen`/`js-sys` conversions and classes; links `alloc` |
| `sqlx` | `sqlx` `Type`/`Encode`/`Decode`; links `std` |
| `async-graphql` | GraphQL scalars; links `std` and `bytes` |
| `simdutf8` | SIMD UTF-8 validation; `std` adds runtime CPU detection |
| `vitrina` | `vitrina` `Viewable` and `ViewableMut` impls for every handle type, and `Layer` and `Nested` for the vector handles |
| `cower` | `cower::Cow` policies: `Packed` owns an immutable handle (cheap clones), `PackedMut` a mutable one (edits in place) |

With `extra-platforms`, `try_from_arc` takes `alloc::sync::Arc` where native
atomics exist and `portable_atomic_util::Arc` elsewhere. On a target without native
CAS the application must configure a `portable-atomic` backend, for example
`features = ["critical-section"]` plus a critical-section provider such as
`cortex-m`'s `critical-section-single-core` on a single-core part.

Rust 1.100 is the MSRV.

## Integrations

Byte handles (`Vec<u8, S>`, `VecMut<u8, S>`, `LocalVec<u8, S>`) support every
budget and follow smol-bytes. A `LocalVec` holds nothing inline, so one of one or
two words has no value to deserialize or generate, and no schema. A refused
allocation aborts, as in `std`, but in Python and JavaScript, where it is an error.

What only reads a handle works over every allocator: `Serialize`, `BorshSerialize`, `vitrina`'s traits,
`bytes::Buf` and `bytes::BufMut`, the conversions into `Uint8Array`, `JsString` and `JsValue`, and
those into `bytes::Bytes`. What makes a handle is on the default allocator: deserializing, generators,
schemas, `sqlx`, `async-graphql`, `cower` and the Python conversions.

- **`serde`**: a byte handle serializes as bytes (a sequence of numbers in JSON)
  and deserializes from bytes, a string or a sequence, refusing input past its
  budget. `ThinVec<T>` and `LocalThinVec<T>` serialize as `[T]`; `[]` allocates
  nothing, so `Option` tells `None` from `Some([])`.
- **`borsh`**: bytes read and written as a `[u8]`. **`schemars`**: the serde form
  as a JSON schema, with the limit of a bounded budget.
- **`arbitrary`, `quickcheck`, `proptest`**: lengths on both sides of the inline
  capacity, so inline and heap windows both occur. `quickcheck` and `proptest` seed
  from `getrandom`, which on `wasm32-unknown-unknown` needs a backend the
  application picks.
- **`bytemuck`, `zerocopy`**: typed owner constructors (see above), with
  `ByteOwnerError` and `ByteOwnerErrorKind`.
- **`bytes`**: `Vec<u8, S>` and `VecMut<u8, S>` implement `bytes::Buf`, and
  `VecMut<u8, S>` `bytes::BufMut`; `bytes::Bytes` and `BytesMut` implement
  `packvec::Buf`/`BufMut`; `TryGetError` converts both ways. The traits are there
  for every allocator. `copy_to_bytes` splits static and shared storage without
  copying, over the default allocator. `bytes::Bytes::from` a handle copies no
  heap storage over any allocator that is `Send`, `Sync` and `'static`. With shared
  ownership, `From`/`TryFrom` move between `bytes::{Bytes, BytesMut}` and `Bytes`,
  `BytesMut`, `Utf8Bytes`, `Utf8BytesMut`, and their zero-inline (`U0`) counterparts,
  and `Vec::from_shared_bytes`, `Vec::from_shared_bytes_mut`,
  `Utf8Vec::try_from_shared_bytes` and `Utf8Vec::try_from_shared_bytes_mut` provide
  the same zero-copy adoption for every `SharedSize` budget: heap storage moves
  without copying, a short value is copied where inline capacity allows. A round
  trip nests no owner. Without shared ownership use `Bytes::try_copy_from_slice`. `packvec::compat::{BytesBuf,
  PackvecBuf}` wrap third-party `Buf`/`BufMut` types; use UFCS when both traits are
  in scope.
- **`pyo3`** (0.30): `FromPyObject` and `IntoPyObject` for the byte and UTF-8
  handles (`bytes`, `bytearray`, byte buffers, `str`); a short value is copied
  inline, a longer one adopted without copying on handles of three words or more.
  Allocation failures raise `MemoryError`. No `pyo3` ABI feature is enabled: the
  extension module picks its own, with `abi3-py311` the floor of the limited API.
  `packvec::python` and `packvec::register_classes` expose `Bytes`, `BytesMut`,
  `Utf8Bytes` and `Utf8BytesMut` classes, with indexing, slice assignment,
  comparisons, `pickle`, and read-only `memoryview` exports on the immutable ones;
  its module docs list where they depart from smol-bytes. A handle that adopts a
  Python object holds a reference until its last clone drops; with
  `--cfg pyo3_disable_reference_pool`, a drop off an attached thread aborts.
- **`wasm`** (`wasm32` and host, not `wasm64`): strict UTF-16 validation
  (`validate_utf16`, `decode_utf16_scalar`, `js_string_to_string`,
  `js_string_to_char`) that rejects lone surrogates instead of substituting
  `U+FFFD`; `to_uint8_array`, `try_from_uint8_array`, `try_from_js_string` and
  `From`/`TryFrom` with `Uint8Array`, `JsString` and `JsValue`; and
  `#[wasm_bindgen]` classes `WasmBytes`, `WasmBytesMut`, `WasmUtf8Bytes`,
  `WasmUtf8BytesMut`, `ByteIterator` and `CharIterator`, whose operations return
  `Result<_, JsError>`.
- **`sqlx`** (0.9): `Type`, `Encode` and `Decode` over any `DB: Database` for the
  byte and UTF-8 handles. Decoding borrows from the row, so a column within
  `INLINE_CAPACITY` allocates nothing, and one past a bounded budget returns
  `TryPutError`. On PostgreSQL, byte handles need prepared statements (`query`,
  `query_as`, `query!`): `raw_sql` does not lend `BYTEA`.
- **`async-graphql`** (7.2): byte handles are the `Bytes` scalar
  (`Value::Binary`), adopting `bytes::Bytes` without copying; UTF-8 handles use the
  built-in `String` scalar and return `InputValueError` carrying `TryPutError`
  past a bounded budget.
- **`simdutf8`** (0.1.5): faster `Utf8Vec::from_utf8`, `Utf8VecMut::from_utf8`,
  `TryFrom<&[u8]>`, the `*_utf8_lossy` constructors and the byte-decoding paths of
  the other integrations (`AVX2`/`SSE4.2`, `NEON`, `simd128`; scalar elsewhere and
  under Miri). A malformed input falls back to `core::str::from_utf8`, so
  `Utf8Error` details are exact.
- **`vitrina`** (0.1.3): `Viewable` and `ViewableMut` (with `ConstViewableMut` and
  `ConstOptionViewableMut` on immutable handles) across every budget: `Vec<T, S>`,
  `ThinVec<T>`, `LocalVec<T, S>` and `LocalThinVec<T>` project to `&[T]` on read
  and `&mut Self` on write; `Utf8Vec<S>` projects to `&str` and `&mut Self`;
  `VecMut<T, S>` and `Utf8VecMut<S>` project to `&[T]` / `&mut [T]` and `&str` /
  `&mut str`. Compatible with `core`-only `no_std` builds; `alloc` and `std`
  forward weakly to `vitrina`. `Vec`, `VecMut`, `LocalVec`, `ThinVec` and
  `LocalThinVec` are `Layer`s of the list kind and `Nested` over their elements,
  and the UTF-8 handles state no layer.

## Development

Host checks for the feature tiers:

```bash
cargo test
cargo test --no-default-features
cargo test --no-default-features --features alloc
cargo test --no-default-features --features extra-platforms
```

## License

`packvec` is available under either the MIT license or the Apache License,
Version 2.0, at your option. See [LICENSE-MIT](LICENSE-MIT) and
[LICENSE-APACHE](LICENSE-APACHE).

Copyright (c) 2021 Al Liu.

[Github-url]: https://github.com/al8n/packvec/
[CI-url]: https://github.com/al8n/packvec/actions/workflows/ci.yml
[doc-url]: https://docs.rs/packvec
[crates-url]: https://crates.io/crates/packvec
[codecov-url]: https://app.codecov.io/gh/al8n/packvec/
[discord]: https://discord.gg/ujPyPY6ud9
