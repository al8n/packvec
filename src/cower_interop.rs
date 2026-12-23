//! A [`cower`] policy whose owned half is one of the immutable handles.

use core::{fmt, marker::PhantomData, ops::Deref};

use ::cower::{CowRepr, CowStorage, OwnedStorage, ToOwned};

use crate::{DefaultSize, InlineSize, Utf8Vec, Vec, layout::DEFAULT_ALLOC};

/// The [`cower`] policy that owns a `str` as a [`Utf8Vec<S>`](Utf8Vec) and a `[T]` as a
/// [`Vec<T, S>`](Vec), over the default allocator.
///
/// `S` is the budget of the owned handle, [`DefaultSize`] by default: an owned `str` is then a
/// [`Utf8Bytes`](crate::Utf8Bytes) and an owned `[u8]` a [`Bytes`](crate::Bytes). A clone of an
/// owned cow is a clone of the handle, which copies the inline bytes or adds to a reference count.
///
/// This is a type-level marker: no value of it exists. There is no policy for another allocator,
/// whose value a policy cannot carry, and none for `LocalVec`.
///
/// ```
/// use cower::Cow;
/// use packvec::Packed;
///
/// let text: Cow<'_, str, Packed> = Cow::borrowed("tea");
/// let bytes: Cow<'_, [u8], Packed> = Cow::borrowed(b"tea");
/// let list: Cow<'_, [u32], Packed> = Cow::borrowed(&[1, 2, 3]);
/// assert!(text.is_borrowed() && bytes.is_borrowed() && list.is_borrowed());
///
/// let owned: packvec::Utf8Bytes = text.into_owned();
/// assert_eq!(owned, "tea");
/// ```
///
/// # Promotion
///
/// `into_owned` and `to_mut` copy a borrow into the handle, inline where it fits and into one
/// shared buffer otherwise, so that no later clone asks for memory. A `'static` borrow is copied
/// too. The elements of a slice must be `Copy`, and with shared ownership `Send + Sync`.
///
/// Both panic where the handle cannot hold the copy, as [`Utf8Vec::copy_from_str`] does: past the
/// inline capacity in a build without shared ownership, and past a limit at a budget under three
/// words. Every budget that is a [`SharedSize`](crate::SharedSize) holds any length. Refused memory
/// ends the process. To get an error instead, pass the result of [`Utf8Vec::try_copy_from_str`] or
/// [`Vec::try_copy_from_slice`] to `Cow::owned`.
///
/// # Editing
///
/// The owned handle is immutable. `to_mut` returns `&mut Utf8Vec<S>` or `&mut Vec<T, S>`, which can
/// shorten the handle from either end but cannot write into it. To write, take the owned handle and turn it
/// into its mutable form: `try_into_mut` moves an inline or unshared one, and `into_mut`, with
/// `alloc` or `std`, copies a shared one.
///
/// ```
/// use cower::Cow;
/// use packvec::Packed;
///
/// let text: Cow<'_, str, Packed> = Cow::borrowed("tea");
/// let mut edited = text.into_owned().try_into_mut().expect("inline");
/// edited.push_str("pot");
/// let text: Cow<'_, str, Packed> = Cow::owned(edited.freeze());
/// assert_eq!(text, "teapot");
/// ```
#[cfg_attr(docsrs, doc(cfg(feature = "cower")))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Packed<S: InlineSize = DefaultSize>(PhantomData<S>);

/// The storage of a [`cower::Cow`] under the [`Packed`] policy: a [`CowRepr`] whose
/// promotion copies the borrow into the handle.
///
/// [`CowRepr`] promotes only through `From<&'a T>`, which the immutable handles have for `'static`
/// borrows alone, where it borrows and does not copy. Use `into_repr` to match the two variants.
#[cfg_attr(docsrs, doc(cfg(feature = "cower")))]
pub struct PackedRepr<'a, T: ?Sized + ToOwned<Packed<S>>, S: InlineSize = DefaultSize>(
  CowRepr<'a, T, Packed<S>>,
);

impl<S: InlineSize> ToOwned<Packed<S>> for str {
  type Owned = Utf8Vec<S>;
  type Storage<'a> = PackedRepr<'a, str, S>;
}

impl<T, S: InlineSize> ToOwned<Packed<S>> for [T] {
  type Owned = Vec<T, S>;
  type Storage<'a>
    = PackedRepr<'a, [T], S>
  where
    T: 'a;
}

impl<'a, T, S> CowStorage<'a, T, Packed<S>> for PackedRepr<'a, T, S>
where
  T: ?Sized + ToOwned<Packed<S>>,
  S: InlineSize,
{
  #[inline]
  fn borrowed(value: &'a T) -> Self {
    Self(CowRepr::Borrowed(value))
  }

  #[inline]
  fn owned(value: T::Owned) -> Self {
    Self(CowRepr::Owned(value))
  }

  #[inline]
  fn into_repr(self) -> CowRepr<'a, T, Packed<S>> {
    self.0
  }

  #[inline]
  fn as_borrowed(&self) -> Option<&'a T> {
    self.0.as_borrowed()
  }

  #[inline]
  fn as_owned(&self) -> Option<&T::Owned> {
    self.0.as_owned()
  }

  #[inline]
  fn as_owned_mut(&mut self) -> Option<&mut T::Owned> {
    self.0.as_owned_mut()
  }
}

// `OwnedStorage` for one borrowed type, whose copy into its handle is `$copy`.
macro_rules! owned_storage {
  ($(#[$cfg:meta])* [$($element:tt)*] $borrowed:ty, [$($bounds:tt)*], $copy:path) => {
    $(#[$cfg])*
    impl<'a, $($element)* S: InlineSize> OwnedStorage<'a, $borrowed, Packed<S>>
      for PackedRepr<'a, $borrowed, S>
    where
      $($bounds)*
    {
      #[inline]
      fn into_owned(self) -> <$borrowed as ToOwned<Packed<S>>>::Owned {
        match self.0 {
          CowRepr::Borrowed(value) => $copy(value, DEFAULT_ALLOC),
          CowRepr::Owned(value) => value,
        }
      }

      #[inline]
      fn to_mut(&mut self) -> &mut <$borrowed as ToOwned<Packed<S>>>::Owned {
        if let CowRepr::Borrowed(value) = self.0 {
          self.0 = CowRepr::Owned($copy(value, DEFAULT_ALLOC));
        }
        match &mut self.0 {
          CowRepr::Owned(value) => value,
          CowRepr::Borrowed(_) => unreachable!("the borrow was just replaced"),
        }
      }
    }
  };
}

owned_storage!([] str, [], Utf8Vec::copy_from_str_in);
owned_storage!(
  #[cfg(packvec_atomic)]
  [T,] [T], [T: Copy + Send + Sync,], Vec::copy_from_slice_in
);
owned_storage!(
  #[cfg(not(packvec_atomic))]
  [T,] [T], [T: Copy,], Vec::copy_from_slice_in
);

impl<T, S> Deref for PackedRepr<'_, T, S>
where
  T: ?Sized + ToOwned<Packed<S>>,
  S: InlineSize,
{
  type Target = T;

  #[inline]
  fn deref(&self) -> &T {
    &self.0
  }
}

impl<T, S> Clone for PackedRepr<'_, T, S>
where
  T: ?Sized + ToOwned<Packed<S>>,
  T::Owned: Clone,
  S: InlineSize,
{
  #[inline]
  fn clone(&self) -> Self {
    Self(self.0.clone())
  }

  #[inline]
  fn clone_from(&mut self, source: &Self) {
    self.0.clone_from(&source.0);
  }
}

impl<T, S> fmt::Debug for PackedRepr<'_, T, S>
where
  T: ?Sized + ToOwned<Packed<S>> + fmt::Debug,
  S: InlineSize,
{
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Debug::fmt(&self.0, f)
  }
}

impl<T, S> fmt::Display for PackedRepr<'_, T, S>
where
  T: ?Sized + ToOwned<Packed<S>> + fmt::Display,
  S: InlineSize,
{
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Display::fmt(&self.0, f)
  }
}
