# packvec

`Vec<T, S>` and `VecMut<T, S>` own small sequences of `Copy` elements
inline. An immutable `Vec` can also borrow static data or share owned data.
With `std` or `alloc`, a `VecMut` can hold a growable vector-backed window.
For a positive typenum integer `S`, the handle occupies exactly `S` bytes,
including its cursor. `Vec<T>` and `VecMut<T>` default to four machine words,
the size of `bytes::Bytes`, which is 16 bytes on 32-bit targets and 32 on 64-bit targets.
`U0` uses the same size and disables inline elements. Wrapping either handle in
`Option` uses the same number of bytes.

`VecN<T, N>` and `VecMutN<T, N>` name the same types using a numeric byte count.
The inherent APIs draw on [`bytes::Bytes`](https://docs.rs/bytes/1.12.2/bytes/struct.Bytes.html)
and [`bytes::BytesMut`](https://docs.rs/bytes/1.12.2/bytes/struct.BytesMut.html),
while their generic element types and inline storage introduce the limits described below.

```rust
use packvec::{VecMut, VecMutN, typenum::U24};

let mut bytes: VecMut<u8, U24> = VecMutN::<u8, 24>::try_from_slice(b"key=value").unwrap();
bytes.advance(4);
bytes.as_mut_slice().make_ascii_uppercase();
assert_eq!(bytes.as_slice(), b"VALUE");
```

`Bytes` and `BytesMut` are `Vec<u8>` and `VecMut<u8>` at `DefaultSize`, and
`BytesN<N>` and `BytesMutN<N>` take a byte budget. The two default aliases have no
budget parameter, so `Bytes::new()` and `BytesMut::with_capacity(n)` need no type
annotation. Both handles dereference to a slice, compare, order and hash by their
elements, and print `Debug` as a slice does, a list of numbers for bytes. They
also implement most of the conversions and standard traits of `bytes::Bytes` and
`bytes::BytesMut`. The `error` module holds the errors of the `try_*` operations.

```rust
use packvec::{Bytes, BytesMut};

let mut buffer = BytesMut::new();
buffer.extend_from_slice(b"hello");
let frozen: Bytes = buffer.freeze();
assert_eq!(frozen, *b"hello");
assert_eq!(&frozen[1..], b"ello");
assert_eq!(Bytes::from("hello"), frozen);
```

`Buf` and `BufMut`, in the `buf` module and at the root, are the traits of
`bytes` for reading and writing bytes, with the same methods and a `try_*` twin
for each method that can panic. A `Vec<u8>` reads from its cursor, a
`LocalVec<u8>` from its window, and a `VecMut<u8>` writes after its elements,
growing where it can. `copy_to_bytes` splits a frame off static or shared
storage without copying it, at every budget, and returns it as a `Bytes`. A
`Vec<u8>` copies only an inline window. A `VecMut<u8>` also copies a frame that
fits a `Bytes` inline, and every frame at the two-word budget or without shared
ownership. A `LocalVec<u8>` always copies.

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

Positive budgets are multiples of 4 through 8192 on 32-bit targets,
and multiples of 8 through 8192 on 64-bit targets.
Advancing changes the cursor in constant time. Moving an inline handle moves
its elements. The inline constructors and operations are available with only `core`.

| Requested budget | Inline cursor bytes | Inline capacity for `u8` |
| --- | --- | --- |
| 0 (four-word handle) | — | 0 |
| 4 (32-bit only), 8 | 1 | 3, 7 |
| 12 (32-bit only) or 16 through 128 | 2 | 10 or 14 through 126 |
| 132 (32-bit only) or 136 through 8192 | 4 | 128 or 132 through 8188 |

For example, `VecN<u8, 24>` holds 22 bytes and `VecN<u32, 24>` holds five
elements. `INLINE_CAPACITY` gives the limit for a particular type and budget.
`try_from_slice` returns `None` if the input exceeds it. All handles have word
alignment. A nonzero-sized element that needs greater alignment has zero
inline capacity. Each zero-sized element counts as one inline payload byte,
including when it has greater alignment than the handle.
The same size and alignment rules apply to downstream types, including
`#[repr(transparent)]` wrappers.

Use `MAX_HANDLE_BYTES` for the largest supported total handle size.

```rust
use packvec::{VecN, MAX_HANDLE_BYTES};

#[repr(transparent)]
struct UserId(u16);

assert_eq!(MAX_HANDLE_BYTES, 8192);
assert_eq!(VecN::<u8, MAX_HANDLE_BYTES>::INLINE_CAPACITY, 8188);
assert_eq!(VecN::<UserId, MAX_HANDLE_BYTES>::INLINE_CAPACITY, 4094);
```

The layout is available for non-`Copy` types too. `try_from_slice` needs
`T: Copy` to copy elements from the borrowed slice.

Generic code can use `S: InlineSize` for either handle. `S::USIZE` gives
the requested budget. `S::HANDLE_BYTES` gives the actual handle size,
including for `U0`. `INLINE_CAPACITY` counts the elements that fit.
Generic mutable constructors can use `S: WritableSize<T>`: positive sizes require
`T: Copy`, while `U0` accepts any element type.

```rust
use packvec::{InlineSize, Vec, typenum::U24};

fn copy_inline<T: Copy, S: InlineSize>(values: &[T]) -> Option<Vec<T, S>> {
    assert_eq!(size_of::<Vec<T, S>>(), S::HANDLE_BYTES);
    Vec::try_from_slice(values)
}

let read = copy_inline::<_, U24>(b"small").unwrap();
assert_eq!(read.as_slice(), b"small");
```

Functions that take a `const N: usize` can use `AssocInlineSize` to look up its
corresponding type-level size. The numeric aliases cover every supported size,
including values without a named typenum constant.

```rust
use packvec::{AssocInlineSize, VecN};

fn copy_inline<T: Copy, const N: usize>(values: &[T]) -> Option<VecN<T, N>>
where
    [u8; N]: AssocInlineSize,
{
    VecN::<T, N>::try_from_slice(values)
}

assert_eq!(copy_inline::<_, 4104>(b"small").unwrap().as_slice(), b"small");
```

An unsupported size is a compile-time error.

```compile_fail
use packvec::{InlineSize, typenum::U1};
fn supported<S: InlineSize>() {}
supported::<U1>();
```

```compile_fail
use core::mem::size_of;
use packvec::VecN;
let _ = VecN::<u8, { size_of::<usize>() / 2 }>::try_from_slice(b"a");
```

```compile_fail
use core::mem::size_of;
use packvec::VecN;
let _ = VecN::<u8, { 2 * size_of::<usize>() + size_of::<usize>() / 2 }>::try_from_slice(b"abc");
```

```compile_fail
use core::mem::size_of;
use packvec::VecMutN;
let _ = VecMutN::<u8, { 8192 + size_of::<usize>() }>::try_from_slice(&[]);
```

The crate seals `InlineSize` so each supported size has a checked layout.

```compile_fail
use packvec::InlineSize;
struct CustomSize;
impl InlineSize for CustomSize {}
```

## Cloning, slicing, and shared storage

Cloning an inline `Vec` copies the entire handle, including its cursor.
`Vec::slice(range)` returns an independent window relative to the current
view. It copies an inline handle once. A static or heap-backed window keeps
pointing into the original storage, even if the range is short. An empty range
returns a new empty handle that holds no storage, as `bytes::Bytes::slice` does.
`slice_ref` accepts a borrowed subslice of the current view; any empty slice is
accepted. For zero-sized elements, addresses cannot encode the element offset
or reliably distinguish allocations, so a matching pointer and fitting length
select a prefix. `split_off` and `split_to` partition the view; an empty side
uses a new empty handle. `try_slice_ref`, `try_split_off` and `try_split_to`
return `None` or an `OutOfBounds` error where those methods panic, and leave the
handle unchanged. `truncate(0)` and `clear()` release this handle's
ownership.
`Vec::from_static` borrows a `&'static [T]` directly, even for short inputs.
Constructing, slicing, cloning, and dropping static handles use no allocations or reference counts.
Static storage works with just `core` on targets with or without atomics.
Elements can be any `Sync` type, including types with no `Clone` implementation.

```rust
use packvec::{Vec, VecN};

static HEADER: Vec<u8> = Vec::from_static(b"content-type");
let field = HEADER.slice(8..);
assert_eq!(field.as_slice(), b"type");
assert_eq!(field.as_slice().as_ptr(), HEADER.as_slice()[8..].as_ptr());
assert!(VecN::<u8, 8>::try_from_static(b"id").is_none());
```

Cloning a static or heap-backed value constructs a descriptor without copying
the elements. For a wide handle, reusing an existing destination with
`clone_from` can let the compiler replace just that descriptor. An ordinary
`clone` returns the whole handle, and subsequent moves can copy its full width.
The generated code depends on the compiler and the caller.

```rust
use packvec::VecN;

let source = VecN::<u8, 4096>::try_from_static(b"shared").unwrap();
let mut destination = VecN::<u8, 4096>::try_from_slice(&[]).unwrap();
destination.clone_from(&source);
assert_eq!(destination.as_slice().as_ptr(), source.as_slice().as_ptr());
```

`try_from_static` returns `None` when the handle occupies fewer than three
words or the slice contains more than `isize::MAX` elements. The default
`from_static` constructor panics on an oversized slice of zero-sized elements.
Static constructors, `len` and `is_empty` are const functions. With shared heap
ownership enabled, the handle contains an interior-mutable owner slot. Rust
allows a `static` handle to be initialized at compile time and read at runtime.
For a compile-time length, use the original static slice's length. In core-only
builds, a constant can also read the length from the static handle itself.

With `std` or `alloc` and shared ownership available,
`Vec::try_from_vec` takes a `std::vec::Vec<T>` of `Copy + Send + Sync` elements. A
handle of at least three machine words keeps the vector's allocation, even for
a short vector or an empty vector with spare capacity. On targets with suitable
pointer alignment, a two-word handle also keeps an allocated vector of non-zero-sized
elements up to `(1 << (usize::BITS / 2 - 1)) - 1` elements. This covers
2,147,483,647 elements on 64-bit targets and 32,767 on 32-bit targets. Smaller
handles can copy fitting elements inline. An empty vector without an allocation
and short vectors of zero-sized elements can also use inline storage.

For an exact-capacity vector, two-word adoption and unique conversion back
into a vector need no additional allocation. The first share or in-place
narrowing allocates a reference-counted owner. All subwindows share the
original data.

In a handle of at least three words on targets with suitable pointer alignment,
an exact-capacity vector of non-zero-sized elements needs no additional
allocation on adoption or drop.
The descriptor records skipped prefixes and truncated suffixes of up to
`(1 << ((usize::BITS - 2) / 2)) - 1` elements each. The first clone, shared
range, or larger window adjustment allocates a reference-counted owner.
Concurrent first clones can allocate competing owners and publish only one.

Adopting a vector with spare capacity initializes the owner immediately.
It uses aligned space beyond the initialized elements when the four-word owner
fits, and allocates a separate owner otherwise. Clones and ranges then need no
additional allocation. Shared zero-sized vectors and exact-capacity vectors on
targets with insufficient pointer alignment also use a separate owner.
Every shared range keeps an independent cursor. The final handle owns the
entire original vector allocation, including its spare capacity.

`try_from_shared_vec` always uses external storage, even for short inputs,
and accepts any `T: Send + Sync` within the handle's vector limits. Boxed
slices follow the same limits. `Vec::from_owner` and `try_from_owner`
keep an `AsRef<[T]> + Send + 'static` owner alive without copying its slice
(such as `memmap2::Mmap`);
their elements must be `Sync`, and its slice is projected once at its final
heap address. Under the `bytemuck` and `zerocopy` features, `Vec::try_from_bytemuck_owner`
and `Vec::try_from_zerocopy_owner` reinterpret an `AsRef<[u8]>` owner's bytes
without copying (including `zerocopy::byteorder` unaligned types). On a size,
alignment, ZST, or budget error they return a `ByteOwnerError` that hands the
owner back; after a size or alignment error the owner has been borrowed once
through `as_ref`, at a heap address, and moved back out. Shared ownership and its target requirements are described under
[Features and targets](#features-and-targets).

`Vec::try_from_boxed_slice` and `Vec::try_from_arc` adopt a `Box<[T]>`
or an already shared `Arc<[T]>` without copying the elements. Both accept
borrowed and non-`Clone` elements with `T: Send + Sync`. A box follows the
exact-capacity vector path, including allocation recovery through
`try_into_vec`. An Arc-backed window stays read-only. Adoption and ordinary
ranges reuse its existing reference count. A range whose hidden ends exceed
the descriptor's counts allocates a small owner that retains the original Arc.
`Vec` also implements `TryFrom` for both input types. A failed conversion
returns the original owner.

`LocalVec<T>` adopts an already shared `Rc<[T]>` or an arbitrary single-threaded
`AsRef<[T]> + 'static` owner (`LocalVec::from_owner` and `try_from_owner`) and
stays on the same thread, without requiring `Send` or `Sync` on either the
elements or the owner. It requires only `alloc` or `std`, including on targets
without pointer-width atomics. Under `bytemuck` or `zerocopy`,
`LocalVec::try_from_bytemuck_owner` and `LocalVec::try_from_zerocopy_owner`
reinterpret a single-threaded byte owner in place. Its default handle and its
`Option` occupy four machine words, the size of `bytes::Bytes`.
`LocalVecN<T, N>` selects a byte budget. Zero also uses four words. Adoption,
clones, and normally sized `Rc` ranges reuse the original Rc without allocating.
A range whose hidden prefix or suffix exceeds `(1 << (usize::BITS / 2 - 1)) - 1`
elements allocates a small owner for that view and its descendants.
`try_into_original_rc` returns the complete original `Rc<[T]>` allocation or
returns `Err(self)` for custom-owner handles. `From<LocalThinVec<T>>` keeps any
`LocalThinVec<T>`, empty or not, as the custom owner of a `LocalVec<T>`, without
copying its elements, so `try_into_original_rc` returns it as `Err` whatever its
length. For the same reason an empty `LocalVec` range keeps its owner, unlike an
empty `Vec` range: every `LocalVec` holds its owner, so `try_into_original_rc`
gives the same answer at every length. This departs from `bytes`, whose `slice`
returns an ownerless empty handle but which has no thread-local type and no
original-`Rc` API.

```rust
# #[cfg(any(feature = "std", feature = "alloc"))]
# {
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
# }
```

Static borrows, Arc slices, and custom owners require a handle of at least
three machine words and a length of at most `isize::MAX` elements.
If the elements need shared storage and the
handle or length cannot accommodate them, the constructor returns the original
vector in `Err`.
The default `Vec<u8>` keeps up to 14 bytes inline on 32-bit targets and 30
bytes on 64-bit targets.
`try_copy_from_slice` copies inline when possible and otherwise uses shared
storage when available, returning a `TryPutError` if the input cannot fit;
`copy_from_slice` and `from_slice` panic in that case. The sharing-enabled form
requires `T: Copy + Send + Sync`; without shared ownership it requires `T: Copy`.

```rust
# #[cfg(all(any(feature = "std", feature = "alloc"), any(target_has_atomic = "ptr", feature = "extra-platforms")))]
# {
use packvec::Vec;

let whole = Vec::<u8>::try_from_vec((0..32).collect()).unwrap();
let mut tail = whole.clone();
tail.advance(30);
assert_eq!(tail.as_slice(), &[30, 31]);
assert_eq!(whole.len(), 32);
# }
```

`Vec<T, U0>` and `VecN<T, 0>` have zero inline capacity for every `T`,
including zero-sized types. `VecN::<T, 0>::empty()` uses only `core` and
accepts any element type. `try_from_static` borrows a static slice of `Sync`
elements. With shared ownership available, `From<std::vec::Vec<T>>`
takes ownership of `Send + Sync` elements, including types that implement
neither `Copy` nor `Clone`, at this budget and at the default one. It retains an
empty vector's allocation when one exists. An empty vector without an allocation
yields an empty handle that owns nothing, as `Vec::new()` does. A vector of
zero-sized elements longer than `isize::MAX` panics; `try_from_shared_vec`
returns it instead. Clones and ranges keep the original vector's elements alive
until the last handle drops, even when its window is empty.

```rust
# #[cfg(all(any(feature = "std", feature = "alloc"), target_has_atomic = "ptr"))]
# {
use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use packvec::VecN;

let counters = VecN::<AtomicUsize, 0>::from(vec![AtomicUsize::new(0)]);
let peer = counters.clone();
peer.as_slice()[0].fetch_add(1, Relaxed);
assert_eq!(counters.as_slice()[0].load(Relaxed), 1);
# }
```

`is_unique` reports whether the current immutable window can become mutable
without copying. Concurrent clones can change that answer. `try_into_mut`
returns the original handle when a vector-backed window is shared or when
storage is static or supplied by a custom owner. Thawing an empty inline
vector, including `Vec::new()`, gives the mutable handle zero capacity.
Its first growth needs heap storage. With `alloc` or `std`, `into_mut` clones
the visible elements when needed. `try_into_vec` transfers movable elements
without cloning and returns the handle otherwise. `into_vec` can clone when
`T: Clone`. A uniquely owned vector allocation can be reused, while an
inline or disjoint window may need a new vector.

## Mutable storage

`VecMut<T, U0>` and `VecMutN<T, 0>` have zero inline capacity. Their
`empty()` constructor works with only `core`. With `alloc` or `std`,
`From<std::vec::Vec<T>>` accepts any element type, including thread-local types and
atomics, and preserves the vector's allocation and spare capacity. A vector
with no capacity needs no heap window; an empty vector with spare capacity keeps
that capacity. This storage also works on targets without pointer-width atomics.
For other sizes, `try_from_vec` can take any element type and returns the vector
unchanged if the handle cannot hold a heap window.

`as_mut_slice()` borrows the current window exclusively. `advance` skips a
prefix in constant time. Each window owns its elements, including any skipped
prefix, until they are reclaimed or that window is dropped.

`VecMut::new` starts empty with inline capacity for positive budgets and
`Copy` elements; `U0` accepts any element type and starts without inline space.
`reserve` and `with_capacity` may spill a handle of at least two machine words
to a vector-backed window with `std` or `alloc`. A one-word handle, or any
handle built without an allocator, remains bounded by its inline capacity.
`try_from_slice` only attempts inline storage; it does not spill.

Mutable `split_off(at)` divides both the current elements and capacity, and
accepts `at <= capacity`, including an index in spare capacity. `split_to(at)`
accepts `at <= len`, while `split()` takes the initialized part. Inline splits
move the suffix into a separate inline handle. Heap splits use disjoint shared
windows when shared ownership is available; otherwise the suffix moves to a new
allocation.
`try_unsplit` joins eligible adjacent shared heap windows without moving
elements, or returns the other window on failure. `unsplit` can instead move
elements and grow storage when an in-place join is unavailable.

`try_freeze` converts a mutable window into a `Vec` without copying elements
and returns the original on failure. `freeze` panics on the same failures.
Both methods take `S: WritableSize<T>`. Positive budgets require `T: Copy`,
and `U0` accepts any element type. When shared ownership is enabled, both
also require `T: Send + Sync`. Without shared ownership, only inline windows
can freeze.

With shared ownership, `try_freeze_shared` accepts any `Send + Sync` element
type for any budget. It preserves the allocation of a heap window and moves
the elements of a nonempty inline window into shared storage when three
words are available. A two-word heap window can also freeze a unique
allocation if it owns a contiguous initialized prefix from the allocation base
and the prefix fits the two-word vector limits. Its visible window can start
anywhere in that prefix and retains its address. Unsupported windows,
including those with live mutable siblings, are returned intact.
`VecMut::into_vec` reuses
a unique heap allocation where possible and otherwise moves its elements to a
new vector without requiring `Clone`.

```rust
# #[cfg(any(feature = "std", feature = "alloc"))]
# {
use packvec::VecMutN;

let mut words = VecMutN::<String, 0>::from(vec!["one".into(), "two".into()]);
words.advance(1);
words.as_mut_slice()[0].push('!');
assert_eq!(words.as_slice(), &["two!"]);
# }
```

```rust
# #[cfg(all(any(feature = "std", feature = "alloc"), any(target_has_atomic = "ptr", feature = "extra-platforms")))]
# {
use packvec::VecMut;

let mut first = VecMut::<u8>::with_capacity(32);
first.extend_from_slice(b"hello");
let second = first.split_off(3);
assert!(first.try_unsplit(second).is_ok());
let frozen = first.freeze();
let mut writable = frozen.try_into_mut().ok().unwrap();
writable.as_mut_slice()[0] = b'H';
assert_eq!(writable.into_vec().as_slice(), b"Hello");
# }
```

For a concrete budget, a `VecMut` containing references can be moved into a
type with shorter reference lifetimes. When the budget is still a generic
`S: InlineSize`, Rust can shorten the lifetime of a borrowed view returned by
`as_slice()`, but cannot prove the same conversion for the whole mutable handle.

## Thin immutable slices (`ThinVec<T>` and `LocalThinVec<T>`)

`ThinVec<T>` and `LocalThinVec<T>` are single-word, reference-counted immutable
slice handles with null-pointer niche optimization: `size_of` and `Option` size
are one machine word (`size_of::<usize>()`). Empty handles (`empty()`, `new()`,
`Default::default()`, and empty conversions) use a tagged sentinel with zero
heap allocations and zero reference-count writes; `ThinVec` empty handles work
with only `core`. Unlike `thin_vec::ThinVec`, which grows and has one owner, both
are immutable and shared: their elements are fixed when they are built, and
`clone` adds a reference to the same allocation.

With shared ownership (`alloc` or `std` on targets with pointer-width atomics, or
`extra-platforms`), non-empty `ThinVec<T>` handles store an atomic reference count,
length, and elements in a single heap allocation for any element type, including
non-`Copy`, zero-sized, and over-aligned elements. `LocalThinVec<T>` requires only
`alloc` or `std` (including on targets without pointer-width atomics) and uses a
non-atomic `Cell<usize>` reference count, so it stays on the same thread. With the
`serde` feature enabled, both `ThinVec<T>` and `LocalThinVec<T>` implement generic
`Serialize` and `Deserialize` (as sequences `[T]`), deserializing empty sequences
`[]` with zero allocations so `Option` cleanly distinguishes `None` from `Some([])`.

```rust
# #[cfg(all(any(feature = "std", feature = "alloc"), any(target_has_atomic = "ptr", feature = "extra-platforms")))]
# {
use packvec::ThinVec;

let empty = ThinVec::<String>::empty();
assert!(empty.is_empty());
assert_eq!(empty.strong_count(), 0);

let values = ThinVec::from(["one".to_owned(), "two".to_owned()]);
let peer = values.clone();
assert_eq!(values.strong_count(), 2);
assert_eq!(peer.as_slice(), ["one", "two"]);
# }
```

```rust
# #[cfg(any(feature = "std", feature = "alloc"))]
# {
use core::cell::Cell;
use packvec::LocalThinVec;

let cells = LocalThinVec::from([Cell::new(1u8), Cell::new(2u8)]);
let peer = cells.clone();
peer[1].set(9);
assert_eq!(cells[1].get(), 9);
assert_eq!(cells.strong_count(), 2);
# }
```

## Features and targets

The default `std` feature and the optional `alloc` feature support vector-backed
mutable storage and Rc-backed `LocalVec`. Without `extra-platforms`, targets
with native pointer-width
compare-and-swap also enable shared ownership. `std::vec::Vec`-backed storage uses a strong reference
count, and custom owners and frozen mutable windows use the allocation library's
`Arc`. With neither feature, inline and static operations use only `core`.

The `extra-platforms` feature enables `alloc` and selects
`portable-atomic` and [`portable-atomic-util`](https://docs.rs/portable-atomic-util/)
for internal thread-safe sharing, including on targets with native atomics.
`Vec::try_from_arc` accepts `alloc::sync::Arc` wherever native pointer-width
atomics are available and `portable_atomic_util::Arc` on portable-only
targets. On a target without native
compare-and-swap, the application must configure a working portable-atomic
backend. For example, a single-core Cortex-M application can provide a real
critical section with these downstream dependencies:

```toml
[dependencies]
packvec = { path = "../packvec", default-features = false, features = ["extra-platforms"] }
portable-atomic = { version = "1", default-features = false, features = ["critical-section"] }
cortex-m = { version = "0.7", features = ["critical-section-single-core"] }
```

This particular provider is suitable only when the application's target and
execution model satisfy its single-core requirements. Other applications should
choose a [critical-section implementation](https://docs.rs/critical-section/)
and [portable-atomic configuration](https://docs.rs/portable-atomic/#optional-featurescfgs)
appropriate to their platform. An allocator is also required for heap storage.

The integrations are features of their own, each of which turns on its dependency and nothing
else. For the byte handles, `Vec<u8, S>`, `VecMut<u8, S>` and `LocalVec<u8, S>`, they cover every
budget and follow smol-bytes; `serde` also implements generic `Serialize` and `Deserialize` for
`ThinVec<T>` and `LocalThinVec<T>`. `serde` implements `Serialize` and `Deserialize` through
`serde_core`: a byte handle serializes as its bytes, which a format without a byte type, such as JSON,
writes as a sequence of numbers, and deserializes from bytes, from a string or from a sequence,
refusing input past what its budget holds with the format's error, while `ThinVec<T>` and
`LocalThinVec<T>` serialize and deserialize generically as sequences `[T]` (deserializing `[]` with
zero allocations even without shared ownership on `ThinVec<T>`, and returning a deserializer error
for non-empty `ThinVec<T>` input when shared ownership is unavailable). `borsh` reads and writes the
bytes as borsh does a `[u8]`, and `schemars` states the serde form as a JSON schema, with the limit
of a budget that has one. `arbitrary`, `quickcheck` and `proptest` generate handles at lengths on
both sides of the inline capacity, so that inline and heap windows both occur, and `proptest` adds
the `packvec::proptest` module, with a strategy for each handle at lengths in a range. A `LocalVec`
holds nothing but an `Rc`, which only a handle of three machine words or more holds, so a
`LocalVec` of one or two words has no value to deserialize or generate, and no schema. A refused
allocation aborts, as the collections of std do. `arbitrary`, `quickcheck`, `proptest`, `pyo3`,
`sqlx` and `async-graphql` link the standard library whatever the tier (`pyo3` also links a host
CPython shared library), and `quickcheck` and `proptest` seed from `getrandom`, which on
wasm32-unknown-unknown needs a backend that the application selects. `borsh`, `schemars`, `bytes`
and `wasm` link `alloc` in every build, so a binary that uses them needs a global allocator,
whatever the tier; `schemars` implements its trait for `alloc::sync::Arc`, so it needs a target
with pointer-width atomics, which thumbv6m-none-eabi lacks. `bytes` needs compare-and-swap too, or
its own `extra-platforms` feature, which this crate's `extra-platforms` forwards to, as `std`
forwards to its `std`: without either it does not build on thumbv6m-none-eabi. `wasm` forwards
`std` to `wasm-bindgen` and `js-sys`, and `async-graphql` links `bytes` for `Value::Binary` without
turning on this crate's `bytes` feature. `bytemuck` and `zerocopy` need only
`core` (without `derive`), the tiers forward to their own (`alloc` to `bytemuck/extern_crate_alloc`
and `zerocopy/alloc`, `std` to `bytemuck/extern_crate_std` and `zerocopy/std`), and they enable
typed byte-owner constructors (`try_from_bytemuck_owner`, `try_from_zerocopy_owner`) returning
`ByteOwnerError` / `ByteOwnerErrorKind` when heap ownership is enabled. `simdutf8` uses only `core`
(`std` forwards `simdutf8/std` for runtime CPU feature detection on `x86` and `x86_64`). Under the
optional `bytes` feature:

- `Vec<u8, S>` and `VecMut<u8, S>` implement `bytes::Buf` (with `copy_to_bytes` splitting static
  and shared storage without copying), and `VecMut<u8, S>` implements `bytes::BufMut`.
- `bytes::Bytes` and `bytes::BytesMut` implement `packvec::Buf`, and `bytes::BytesMut` implements
  `packvec::BufMut`.
- `TryGetError` converts in both directions with `bytes::TryGetError`, and `Vec<u8, S>` and
  `Utf8Vec<S>` convert into `bytes::Bytes` without copying static or shared storage.
- When shared ownership is available (`std` or `alloc` with pointer-width CAS, or
  `extra-platforms`), `From` / `TryFrom` conversions move between `bytes::{Bytes, BytesMut}` and
  `Bytes`, `BytesMut`, `Utf8Bytes`, and `Utf8BytesMut`. Heap storage moves without copying in both
  directions. A short value is copied: one that fits a `Bytes` inline on the way in, as the
  crate's own `copy_to_bytes` copies a short frame, and an inline `BytesMut` on the way out, since
  `bytes::Bytes` has no inline form.
- A value passed back and forth nests no owner. A `bytes::Bytes` that these conversions or
  `packvec::Buf::copy_to_bytes` adopted goes back into `bytes`, whole or as any window of it, as a
  slice of itself. A round trip that starts from `bytes` therefore keeps one level, and one that
  starts from this crate at most two: its own storage under one `bytes::Bytes`. `from_owner`
  called directly on a `bytes::Bytes` wraps it as it wraps any other owner.
- Without shared ownership, a `bytes::Bytes` becomes a `Bytes` through
  `Bytes::try_copy_from_slice(&b)`, which copies it inline, and `packvec::Buf::try_copy_to_bytes`
  on a `bytes` buffer refuses a frame past the inline capacity.
- `packvec::compat::{BytesBuf, PackvecBuf}` wrap arbitrary third-party `Buf` / `BufMut`
  implementations: `BytesBuf` wraps a buffer of the `bytes` crate and `PackvecBuf` one of this
  crate. When both crates' `Buf` or `BufMut` traits are in scope, use UFCS (such as
  `bytes::Buf::copy_to_bytes(&mut buf, n)`) on types that implement both.

`pyo3` integrates with `pyo3` 0.30 (compatible with this crate's Rust 1.85 MSRV) when `std` is on
too, and links the standard library and a host CPython shared library when building binaries or
tests. It turns on no ABI feature of `pyo3`: the extension module picks its own, and under `pyo3`'s
limited API the floor is `abi3-py311`, below which `pyo3` has no buffer protocol.

- `Vec<u8, S>`, `VecMut<u8, S>`, `Utf8Vec<S>`, and `Utf8VecMut<S>` implement `FromPyObject` and
  `IntoPyObject` across all handle budgets (`bytes` / `bytearray` / 1D C-contiguous byte buffers for
  raw byte handles, `str` for UTF-8 handles). A Python `bytes` or `str` that fits inline is copied
  inline; a longer one is adopted without copying through `from_owner` on three-or-more-word
  handles when shared ownership is enabled. A longer `Bytes` or `Utf8Bytes` object gives its own
  handle at the default budget, sharing its storage, and a copy at any other budget, so a value
  that crosses into Python and back any number of times nests no owner. Caller-sized allocations
  that would abort are preflighted, a best-effort probe that raises Python's `MemoryError` for a
  size the allocator refuses, and the fallible paths report `MemoryError` themselves.
- A handle that adopts a Python object holds a reference to it until its last clone or subrange is
  dropped. A drop on a thread that is not attached to the interpreter releases the reference when a
  thread next attaches through `pyo3`, and a binary built with `--cfg pyo3_disable_reference_pool`
  aborts on such a drop.
- `From` and `TryFrom` conversions connect `Bound<'_, PyBytes>`, `Bound<'_, PyByteArray>`, and
  `Bound<'_, PyString>` with `Bytes`, `BytesMut`, `Utf8Bytes`, and `Utf8BytesMut`, and `packvec`'s
  fallible error types implement `From<...> for PyErr`. Without shared ownership,
  `obj.extract::<Bytes>()` copies a `bytes` object that fits inline and refuses a longer one.
- `packvec::python::{PySharedBytes, PyBytesMut, PySharedUtf8Bytes, PyUtf8BytesMut}` and
  `packvec::register_classes` expose Python extension-module classes (`Bytes`, `BytesMut`,
  `Utf8Bytes`, `Utf8BytesMut`) supporting Python indexing, extended-step slice assignment, rich
  comparisons, `pickle`, `Buf` / `BufMut` reads and writes, and, on `Bytes` and `Utf8Bytes`,
  read-only PEP 3118 `memoryview` exports that copy nothing. The module documentation of
  `packvec::python` lists where the classes depart from smol-bytes'.

Under the optional `wasm` feature (`wasm-bindgen` + `js-sys`, building on `wasm32` and host targets,
and refusing to build on `wasm64`, whose memory past 4 GiB a `u32` typed-array offset cannot
address):

- Strict UTF-16 validation (`packvec::wasm::validate_utf16`, `decode_utf16_scalar`,
  `js_string_to_string`, and `js_string_to_char`) rejects isolated UTF-16 high or low surrogates
  with `InvalidUtf16`, `InvalidUtf16Scalar`, and `FromJsStringError` instead of silently replacing
  them with `U+FFFD`.
- `Vec<u8, S>`, `VecMut<u8, S>`, `Utf8Vec<S>`, and `Utf8VecMut<S>` provide `to_uint8_array`,
  `try_from_uint8_array`, and `try_from_js_string` (plus `to_js_string` on `Utf8Vec<S>` and
  `Utf8VecMut<S>`), decoding short inputs directly into inline storage with zero Rust heap
  allocations, alongside `From` and `TryFrom` conversions with `js_sys::Uint8Array`,
  `js_sys::JsString`, and `wasm_bindgen::JsValue` (including outgoing `Uint8Array` and `JsValue`
  conversions for `ThinVec<u8>`, `LocalVec<u8, S>`, and `LocalThinVec<u8>`).
- `packvec::wasm` exports concrete `#[wasm_bindgen]` wrapper classes (`WasmBytes`, `WasmBytesMut`,
  `WasmUtf8Bytes`, `WasmUtf8BytesMut`, `ByteIterator`, and `CharIterator`) with non-panicking
  fallible `Result<_, JsError>` operations.

Under the optional `sqlx` feature (integrating with `sqlx` 0.9):

- `Vec<u8, S>`, `VecMut<u8, S>`, and (with `alloc` or `std`) `LocalVec<u8, S>` implement
  `sqlx::Type<DB>`, `sqlx::Encode<'_, DB>`, and (`LocalVec<u8, S>` on budgets of three machine
  words or more) `sqlx::Decode<'r, DB>` generically over `DB: sqlx::Database` by delegating to
  `[u8]` and `&[u8]`.
- `Utf8Vec<S>` and `Utf8VecMut<S>` implement `sqlx::Type<DB>`, `sqlx::Encode<'_, DB>`, and
  `sqlx::Decode<'r, DB>` generically over `DB: sqlx::Database` by delegating to `str` and `&str`.
- Decoding borrows directly from the row so columns fitting `INLINE_CAPACITY` allocate nothing on
  the heap, and columns exceeding a bounded budget's capacity return `TryPutError` boxed in
  `BoxDynError` without panicking. On PostgreSQL, decoding byte handles requires binary-format
  prepared statements (`query`, `query_as`, `query!`), because simple unprepared text-protocol
  queries (`raw_sql`) do not lend `&[u8]` for `BYTEA`.

Under the optional `async-graphql` feature (integrating with `async-graphql` 7.2):

- `Vec<u8, S>` and `VecMut<u8, S>` implement `ScalarType`, `InputType`, and `OutputType` under the
  `Bytes` scalar (`Value::Binary`), adopting and sharing static or reference-counted `bytes::Bytes`
  storage without copying on shared handles of three machine words or more. A `bytes::Bytes` that
  `parse` adopted goes out of `to_value` as a slice of itself, so a value parsed and output again
  and again nests no owner.
- `Utf8Vec<S>` and `Utf8VecMut<S>` implement `ScalarType`, `InputType`, and `OutputType` under
  GraphQL's built-in `String` scalar (`Value::String`, never redeclared in exported SDL), storing
  strings up to `INLINE_CAPACITY` inline and moving longer `String` buffers directly into heap
  storage where supported; inputs exceeding a bounded budget return an `InputValueError` carrying
  `TryPutError`.

Under the optional `simdutf8` feature (integrating with `simdutf8` 0.1.5, compatible with this
crate's Rust 1.85 MSRV and `no_std` `core`-only builds):

- Runtime byte-to-UTF-8 validation across `Utf8Vec::from_utf8`, `Utf8VecMut::from_utf8`,
  `TryFrom<&[u8]>`, `TryFrom<std::vec::Vec<u8>>`, `try_from_utf8_lossy` / `from_utf8_lossy`, and
  the `serde`, `borsh`, `arbitrary`, `bytes`, `pyo3`, and `wasm` byte-decoding paths uses
  SIMD-accelerated checking (`AVX2` / `SSE4.2` on `x86` and `x86_64`, `NEON` on `aarch64`, and
  `simd128` on `wasm32` when compiled with `+simd128`; `std` forwards `simdutf8/std` for runtime CPU
  feature detection on `x86` and `x86_64`, while `no_std` uses compile-time target features or
  scalar fallback).
- Malformed byte sequences fall back to a cold `core::str::from_utf8` check so `FromUtf8Error` and
  `FromBytesError` preserve byte-exact `core::str::Utf8Error` details (`valid_up_to()`,
  `error_len()`, `Display`, and `Eq`) with zero public API changes.

This crate's MSRV remains Rust 1.85. Enabling `async-graphql` requires Rust 1.89 (`async-graphql`
7.2's MSRV), and enabling `sqlx` requires Rust 1.94 (`sqlx` 0.9's MSRV). The `proptest` feature
needs Rust 1.88 under a resolution that ignores `rust-version`, which can take proptest 1.12;
proptest 1.11 builds at this crate's 1.85, and an MSRV-aware resolver takes it there.

Host checks can exercise the feature combinations with `cargo test`,
`cargo test --no-default-features`, `cargo test --no-default-features --features alloc`,
and `cargo test --no-default-features --features extra-platforms`.

Licensed under either [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE).

Copyright (c) 2021 Al Liu.
