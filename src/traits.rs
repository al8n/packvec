//! The standard traits of `bytes::Bytes` and `bytes::BytesMut`, for both handles.
//!
//! Comparison, ordering and hashing follow the visible elements, as `[T]` does.

#[cfg(not(any(feature = "std", feature = "alloc")))]
use crate::TryPutError;
use crate::{InlineSize, Vec, VecMut, WritableSize, layout::class};
use core::{
  alloc::Allocator,
  borrow::{Borrow, BorrowMut},
  cmp::Ordering,
  fmt,
  hash::{Hash, Hasher},
  ops::{Deref, DerefMut},
  slice,
};
#[cfg(any(feature = "std", feature = "alloc"))]
use std::{string::String, vec::Vec as StdVec};

impl<T, S: InlineSize, A: Allocator> Deref for Vec<T, S, A> {
  type Target = [T];

  #[inline]
  fn deref(&self) -> &[T] {
    self.as_slice()
  }
}

impl<T, S: InlineSize, A: Allocator> AsRef<[T]> for Vec<T, S, A> {
  #[inline]
  fn as_ref(&self) -> &[T] {
    self.as_slice()
  }
}

impl<T, S: InlineSize, A: Allocator> Borrow<[T]> for Vec<T, S, A> {
  #[inline]
  fn borrow(&self) -> &[T] {
    self.as_slice()
  }
}

impl<T, S: InlineSize, A: Allocator> Deref for VecMut<T, S, A> {
  type Target = [T];

  #[inline]
  fn deref(&self) -> &[T] {
    self.as_slice()
  }
}

impl<T, S: InlineSize, A: Allocator> DerefMut for VecMut<T, S, A> {
  #[inline]
  fn deref_mut(&mut self) -> &mut [T] {
    self.as_mut_slice()
  }
}

impl<T, S: InlineSize, A: Allocator> AsRef<[T]> for VecMut<T, S, A> {
  #[inline]
  fn as_ref(&self) -> &[T] {
    self.as_slice()
  }
}

impl<T, S: InlineSize, A: Allocator> AsMut<[T]> for VecMut<T, S, A> {
  #[inline]
  fn as_mut(&mut self) -> &mut [T] {
    self.as_mut_slice()
  }
}

impl<T, S: InlineSize, A: Allocator> Borrow<[T]> for VecMut<T, S, A> {
  #[inline]
  fn borrow(&self) -> &[T] {
    self.as_slice()
  }
}

impl<T, S: InlineSize, A: Allocator> BorrowMut<[T]> for VecMut<T, S, A> {
  #[inline]
  fn borrow_mut(&mut self) -> &mut [T] {
    self.as_mut_slice()
  }
}

// Both directions of `==` and `partial_cmp` between a handle and another sequence of its
// elements. `$view` turns `$value`, a reference to the other sequence, into a slice. `$a` names the
// allocator parameter of a handle that has one, in this macro and the next two.
macro_rules! compare_elements {
  ($(#[$attr:meta])* $handle:ident $(<$a:ident>)?, $other:ty, |$value:ident| $view:expr $(, const $n:ident)?) => {
    $(#[$attr])*
    impl<T: PartialEq, S: InlineSize $(, $a: Allocator)? $(, const $n: usize)?> PartialEq<$other> for $handle<T, S $(, $a)?> {
      #[inline]
      fn eq(&self, other: &$other) -> bool {
        let $value = other;
        self.as_slice() == $view
      }
    }

    $(#[$attr])*
    impl<T: PartialEq, S: InlineSize $(, $a: Allocator)? $(, const $n: usize)?> PartialEq<$handle<T, S $(, $a)?>> for $other {
      #[inline]
      fn eq(&self, other: &$handle<T, S $(, $a)?>) -> bool {
        let $value = self;
        $view == other.as_slice()
      }
    }

    $(#[$attr])*
    impl<T: PartialOrd, S: InlineSize $(, $a: Allocator)? $(, const $n: usize)?> PartialOrd<$other> for $handle<T, S $(, $a)?> {
      #[inline]
      fn partial_cmp(&self, other: &$other) -> Option<Ordering> {
        let $value = other;
        self.as_slice().partial_cmp($view)
      }
    }

    $(#[$attr])*
    impl<T: PartialOrd, S: InlineSize $(, $a: Allocator)? $(, const $n: usize)?> PartialOrd<$handle<T, S $(, $a)?>> for $other {
      #[inline]
      fn partial_cmp(&self, other: &$handle<T, S $(, $a)?>) -> Option<Ordering> {
        let $value = self;
        $view.partial_cmp(other.as_slice())
      }
    }
  };
}

// Both directions of `==` and `partial_cmp` between a byte handle and text, by its bytes.
macro_rules! compare_text {
  ($(#[$attr:meta])* $handle:ident $(<$a:ident>)?, $other:ty) => {
    $(#[$attr])*
    impl<S: InlineSize $(, $a: Allocator)?> PartialEq<$other> for $handle<u8, S $(, $a)?> {
      #[inline]
      fn eq(&self, other: &$other) -> bool {
        self.as_slice() == other.as_bytes()
      }
    }

    $(#[$attr])*
    impl<S: InlineSize $(, $a: Allocator)?> PartialEq<$handle<u8, S $(, $a)?>> for $other {
      #[inline]
      fn eq(&self, other: &$handle<u8, S $(, $a)?>) -> bool {
        self.as_bytes() == other.as_slice()
      }
    }

    $(#[$attr])*
    impl<S: InlineSize $(, $a: Allocator)?> PartialOrd<$other> for $handle<u8, S $(, $a)?> {
      #[inline]
      fn partial_cmp(&self, other: &$other) -> Option<Ordering> {
        self.as_slice().partial_cmp(other.as_bytes())
      }
    }

    $(#[$attr])*
    impl<S: InlineSize $(, $a: Allocator)?> PartialOrd<$handle<u8, S $(, $a)?>> for $other {
      #[inline]
      fn partial_cmp(&self, other: &$handle<u8, S $(, $a)?>) -> Option<Ordering> {
        self.as_bytes().partial_cmp(other.as_slice())
      }
    }
  };
}

// The traits that both handles implement the same way, through their visible elements.
macro_rules! element_traits {
  ($handle:ident $(<$a:ident, $b:ident>)?) => {
    impl<T: PartialEq, S: InlineSize $(, $a: Allocator, $b: Allocator)?>
      PartialEq<$handle<T, S $(, $b)?>> for $handle<T, S $(, $a)?>
    {
      #[inline]
      fn eq(&self, other: &$handle<T, S $(, $b)?>) -> bool {
        self.as_slice() == other.as_slice()
      }
    }

    impl<T: Eq, S: InlineSize $(, $a: Allocator)?> Eq for $handle<T, S $(, $a)?> {}

    impl<T: PartialOrd, S: InlineSize $(, $a: Allocator, $b: Allocator)?>
      PartialOrd<$handle<T, S $(, $b)?>> for $handle<T, S $(, $a)?>
    {
      #[inline]
      fn partial_cmp(&self, other: &$handle<T, S $(, $b)?>) -> Option<Ordering> {
        self.as_slice().partial_cmp(other.as_slice())
      }
    }

    impl<T: Ord, S: InlineSize $(, $a: Allocator)?> Ord for $handle<T, S $(, $a)?> {
      #[inline]
      fn cmp(&self, other: &Self) -> Ordering {
        self.as_slice().cmp(other.as_slice())
      }
    }

    impl<T: Hash, S: InlineSize $(, $a: Allocator)?> Hash for $handle<T, S $(, $a)?> {
      #[inline]
      fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state);
      }
    }

    compare_elements!($handle $(<$a>)?, [T], |value| value);
    compare_elements!($handle $(<$a>)?, &[T], |value| *value);
    compare_elements!($handle $(<$a>)?, [T; N], |value| value.as_slice(), const N);
    compare_elements!(
      #[cfg(any(feature = "std", feature = "alloc"))]
      $handle $(<$a>)?,
      StdVec<T>,
      |value| value.as_slice()
    );
    compare_text!($handle $(<$a>)?, str);
    compare_text!($handle $(<$a>)?, &str);
    compare_text!(
      #[cfg(any(feature = "std", feature = "alloc"))]
      $handle $(<$a>)?,
      String
    );

    impl<S: InlineSize $(, $a: Allocator)?> fmt::LowerHex for $handle<u8, S $(, $a)?> {
      fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in self.as_slice() {
          write!(f, "{byte:02x}")?;
        }
        Ok(())
      }
    }

    impl<S: InlineSize $(, $a: Allocator)?> fmt::UpperHex for $handle<u8, S $(, $a)?> {
      fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in self.as_slice() {
          write!(f, "{byte:02X}")?;
        }
        Ok(())
      }
    }
  };
}

element_traits!(Vec<A, B>);
element_traits!(VecMut<A, B>);

impl<T: PartialEq, S: InlineSize, A: Allocator, B: Allocator> PartialEq<VecMut<T, S, B>>
  for Vec<T, S, A>
{
  #[inline]
  fn eq(&self, other: &VecMut<T, S, B>) -> bool {
    self.as_slice() == other.as_slice()
  }
}

impl<T: PartialEq, S: InlineSize, A: Allocator, B: Allocator> PartialEq<Vec<T, S, B>>
  for VecMut<T, S, A>
{
  #[inline]
  fn eq(&self, other: &Vec<T, S, B>) -> bool {
    self.as_slice() == other.as_slice()
  }
}

impl<T: PartialOrd, S: InlineSize, A: Allocator, B: Allocator> PartialOrd<VecMut<T, S, B>>
  for Vec<T, S, A>
{
  #[inline]
  fn partial_cmp(&self, other: &VecMut<T, S, B>) -> Option<Ordering> {
    self.as_slice().partial_cmp(other.as_slice())
  }
}

impl<T: PartialOrd, S: InlineSize, A: Allocator, B: Allocator> PartialOrd<Vec<T, S, B>>
  for VecMut<T, S, A>
{
  #[inline]
  fn partial_cmp(&self, other: &Vec<T, S, B>) -> Option<Ordering> {
    self.as_slice().partial_cmp(other.as_slice())
  }
}

/// Formats the elements as a list, as `[T]` does.
///
/// For bytes that is a list of numbers, where `bytes::Bytes` prints `b"…"`. That text is one call
/// away through `Deref`, with `<[u8]>::escape_ascii`. Its escapes differ from those of `bytes`:
/// `\x00` where `bytes` prints `\0`, and `\'` where it prints `'`.
impl<T: fmt::Debug, S: InlineSize, A: Allocator> fmt::Debug for Vec<T, S, A> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Debug::fmt(self.as_slice(), f)
  }
}

/// Formats the elements as a list, as `[T]` does. The `Debug` of [`Vec`] says how to print
/// bytes as text.
impl<T: fmt::Debug, S: InlineSize, A: Allocator> fmt::Debug for VecMut<T, S, A> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Debug::fmt(self.as_slice(), f)
  }
}

/// Appends the bytes of each text where `try_extend_from_slice` would, and returns [`fmt::Error`]
/// where it returns an error.
///
/// A write never panics on capacity. A text past the room of a buffer that cannot grow returns the
/// error, as `bytes::BytesMut` does past its `remaining_mut`, and that call appends nothing.
/// `write!` makes one call per piece, so after an error the pieces before the failed one stay.
///
/// One departure from `bytes`: an allocation that the allocator refuses returns [`fmt::Error`]
/// here, where `bytes` aborts.
impl<S: InlineSize, A: Allocator> fmt::Write for VecMut<u8, S, A> {
  #[inline]
  fn write_str(&mut self, text: &str) -> fmt::Result {
    self
      .try_extend_from_slice(text.as_bytes())
      .map_err(|_| fmt::Error)
  }
}

impl<'a, T, S: InlineSize, A: Allocator> IntoIterator for &'a Vec<T, S, A> {
  type Item = &'a T;
  type IntoIter = slice::Iter<'a, T>;

  #[inline]
  fn into_iter(self) -> slice::Iter<'a, T> {
    self.as_slice().iter()
  }
}

impl<'a, T, S: InlineSize, A: Allocator> IntoIterator for &'a VecMut<T, S, A> {
  type Item = &'a T;
  type IntoIter = slice::Iter<'a, T>;

  #[inline]
  fn into_iter(self) -> slice::Iter<'a, T> {
    self.as_slice().iter()
  }
}

impl<'a, T, S: InlineSize, A: Allocator> IntoIterator for &'a mut VecMut<T, S, A> {
  type Item = &'a mut T;
  type IntoIter = slice::IterMut<'a, T>;

  #[inline]
  fn into_iter(self) -> slice::IterMut<'a, T> {
    self.as_mut_slice().iter_mut()
  }
}

/// Borrows the static slice without copying, as [`Vec::from_static`] does.
///
/// # Panics
///
/// Panics where `from_static` panics: for a slice of zero-sized elements longer than
/// `isize::MAX`, which the handle cannot describe, as the conversions of the standard library
/// panic on a capacity overflow. [`Vec::try_from_static`] returns the slice instead.
impl<T: Sync> From<&'static [T]> for Vec<T> {
  #[inline]
  #[track_caller]
  fn from(values: &'static [T]) -> Self {
    Self::from_static(values)
  }
}

/// Borrows the static slice without copying in a zero-inline handle.
///
/// # Panics
///
/// Panics for a slice of zero-sized elements longer than `isize::MAX`, as `From<&'static [T]>`
/// for [`Vec<T>`] does. [`Vec::try_from_static`] returns `None` instead.
impl<T: Sync> From<&'static [T]> for Vec<T, typenum::U0> {
  #[inline]
  #[track_caller]
  fn from(values: &'static [T]) -> Self {
    Self::try_from_static(values).expect("static slice length exceeds isize::MAX")
  }
}

/// Borrows the bytes of the static text without copying, as [`Vec::from_static`] does.
impl From<&'static str> for Vec<u8> {
  #[inline]
  fn from(text: &'static str) -> Self {
    Self::from_static(text.as_bytes())
  }
}

/// Borrows the bytes of the static text without copying in a zero-inline handle.
impl From<&'static str> for Vec<u8, typenum::U0> {
  #[inline]
  fn from(text: &'static str) -> Self {
    Self::from(text.as_bytes())
  }
}

/// Keeps the string's allocation, as the conversion from `std::vec::Vec<u8>` does.
#[cfg(packvec_atomic)]
impl From<String> for Vec<u8> {
  #[inline]
  fn from(text: String) -> Self {
    Self::from(text.into_bytes())
  }
}

/// Keeps the string's allocation in a zero-inline handle, or returns an empty handle for an
/// unallocated empty string, as `From<std::vec::Vec<u8>>` does.
#[cfg(packvec_atomic)]
#[cfg_attr(docsrs, doc(cfg(packvec_atomic)))]
impl From<String> for Vec<u8, typenum::U0> {
  #[inline]
  fn from(text: String) -> Self {
    Self::from(text.into_bytes())
  }
}

/// Freezes the buffer, as its `freeze` method does, on each budget whose `freeze` cannot fail.
///
/// Those are the one-word budget, whose buffer never leaves its inline storage, and the budgets of
/// three or more words, the default and zero budgets among them, wherever every heap window
/// freezes: with shared ownership, which native pointer-width atomics or `extra-platforms`
/// provide, and without `alloc` and `std`, where no buffer has a heap window. The two-word budget,
/// `BytesN<16>` on 64-bit targets, freezes a heap window only as a unique vector prefix, so it has
/// no such conversion, and nor have the wider budgets with `alloc` or `std` but without shared
/// ownership. On every budget `try_freeze` freezes the buffer, or returns one it cannot freeze.
/// Refused memory ends the process, as in `freeze`.
///
/// ```
/// use packvec::{BytesMutN, BytesN};
///
/// const FOUR_WORDS: usize = 4 * size_of::<usize>();
/// let frozen = BytesN::<FOUR_WORDS>::from(BytesMutN::<FOUR_WORDS>::new());
/// assert!(frozen.is_empty());
/// ```
///
/// ```compile_fail
/// use packvec::{BytesMutN, BytesN};
///
/// const TWO_WORDS: usize = 2 * size_of::<usize>();
/// let frozen = BytesN::<TWO_WORDS>::from(BytesMutN::<TWO_WORDS>::new());
/// ```
///
/// A heap window keeps its allocator, and an inline buffer drops it, as in [`VecMut::freeze`].
impl<S: WritableSize<u8> + class::InfallibleFreeze, A: Allocator> From<VecMut<u8, S, A>>
  for Vec<u8, S, A>
{
  #[inline]
  #[track_caller]
  fn from(buffer: VecMut<u8, S, A>) -> Self {
    buffer.freeze()
  }
}

/// Moves the elements into a vector, as the buffer's `into_vec` method does, with the allocator that
/// made its memory.
#[cfg(any(feature = "std", feature = "alloc"))]
impl<T, S: InlineSize, A: Allocator> From<VecMut<T, S, A>> for StdVec<T, A> {
  #[inline]
  fn from(buffer: VecMut<T, S, A>) -> Self {
    buffer.into_vec()
  }
}

/// Copies the bytes into a new buffer, inline when they fit and into a heap window otherwise.
///
/// With `alloc` or `std`, every budget whose buffer can grow has this conversion: all but the
/// one-word budget, which cannot hold a heap window. That budget has neither this conversion nor
/// `TryFrom<&[u8]>`, and `try_copy_from_slice` returns an error past its inline capacity. Without
/// `alloc` and `std` no buffer grows, and every budget has `TryFrom<&[u8]>` in place of this
/// conversion. Where the allocator refuses the memory, this conversion panics or aborts as the
/// conversions of `std::vec::Vec` do, and `try_copy_from_slice` returns the refusal.
///
/// ```
/// use packvec::BytesMutN;
///
/// const FOUR_WORDS: usize = 4 * size_of::<usize>();
/// let buffer = BytesMutN::<FOUR_WORDS>::from(&b"bytes"[..]);
/// assert_eq!(buffer, *b"bytes");
/// ```
///
/// ```compile_fail
/// use packvec::BytesMutN;
///
/// const ONE_WORD: usize = size_of::<usize>();
/// let buffer = BytesMutN::<ONE_WORD>::from(&b"bytes"[..]);
/// ```
#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: WritableSize<u8> + class::Growable> From<&[u8]> for VecMut<u8, S> {
  #[track_caller]
  fn from(bytes: &[u8]) -> Self {
    let mut buffer = Self::new();
    buffer.extend_from_slice(bytes);
    buffer
  }
}

/// Copies the bytes of the text into a new buffer, as the conversion from `&[u8]` does, on the
/// same budgets.
#[cfg(any(feature = "std", feature = "alloc"))]
impl<S: WritableSize<u8> + class::Growable> From<&str> for VecMut<u8, S> {
  #[inline]
  #[track_caller]
  fn from(text: &str) -> Self {
    Self::from(text.as_bytes())
  }
}

/// Copies the bytes into a new buffer's inline storage, as `try_copy_from_slice` does, or returns
/// a [`TryPutError`] when they exceed the inline capacity: its `requested` is their length and its
/// `available` the inline capacity.
///
/// Without `alloc` and `std` no buffer can grow, so every budget has this conversion in place of
/// `From<&[u8]>`, which only the budgets that can grow have, with either feature.
#[cfg(not(any(feature = "std", feature = "alloc")))]
impl<S: WritableSize<u8>> TryFrom<&[u8]> for VecMut<u8, S> {
  type Error = TryPutError;

  fn try_from(bytes: &[u8]) -> Result<Self, TryPutError> {
    // Without an allocator a new buffer has only its inline storage, and the
    // room there is the one error.
    Self::try_copy_from_slice(bytes).map_err(|_| TryPutError {
      requested: bytes.len(),
      available: Self::INLINE_CAPACITY,
    })
  }
}

/// Copies the bytes of the text into a new buffer, as the conversion from `&[u8]` does.
#[cfg(not(any(feature = "std", feature = "alloc")))]
#[allow(
  clippy::try_from_instead_of_from_str,
  reason = "the text is copied, and not parsed"
)]
impl<S: WritableSize<u8>> TryFrom<&str> for VecMut<u8, S> {
  type Error = TryPutError;

  #[inline]
  fn try_from(text: &str) -> Result<Self, TryPutError> {
    Self::try_from(text.as_bytes())
  }
}

/// Collects the elements into a [`VecMut`] and freezes it.
///
/// # Panics
///
/// Panics when the buffer cannot hold the elements, as its `extend` does, or cannot freeze them:
/// heap storage needs shared ownership, which targets without pointer-width atomics get only with
/// the `extra-platforms` feature. `try_extend` and `try_freeze` on a new buffer report either
/// failure instead.
impl<T: Send + Sync, S: WritableSize<T>> FromIterator<T> for Vec<T, S> {
  fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
    iter.into_iter().collect::<VecMut<T, S>>().freeze()
  }
}
