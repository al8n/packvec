//! The [`cower`] policies over the handles: [`Packed`] owns the immutable ones, [`PackedMut`] the
//! mutable ones, and both keep their cows in [`PackedRepr`].

use core::{fmt, marker::PhantomData, ops::Deref};

use ::cower::{CowRepr, CowStorage, OwnedStorage, ToOwned};

use crate::{
  DefaultSize, InlineSize, Utf8Vec, Utf8VecMut, Vec, VecMut, WritableSize, layout::DEFAULT_ALLOC,
};

/// The [`cower`] policy that owns a `str` as a [`Utf8Vec<S>`](Utf8Vec) and a `[T]` as a
/// [`Vec<T, S>`](Vec), over the default allocator. This is the policy to start with.
///
/// `S` is the budget of the owned handle, [`DefaultSize`] by default: an owned `str` is then a
/// [`Utf8Bytes`](crate::Utf8Bytes) and an owned `[u8]` a [`Bytes`](crate::Bytes).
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
/// # Which policy
///
/// | | `Packed` | [`PackedMut`] |
/// | --- | --- | --- |
/// | An owned `str`, `[T]` | `Utf8Vec<S>`, `Vec<T, S>` | `Utf8VecMut<S>`, `VecMut<T, S>` |
/// | A clone of an inline value | Copies it | Copies it |
/// | A clone of a longer value | Adds to a count | Copies it into new memory |
/// | An edit | Takes the handle out, copying if shared | In place, through `to_mut` |
/// | Take it when | The cow is read and cloned | The owned value is edited |
///
/// # Promotion
///
/// `into_owned` and `to_mut` copy a borrow into the handle, inline where it fits and into one
/// shared buffer otherwise, so that no later clone asks for memory. A `'static` borrow is copied
/// too. The elements of a slice must be `Copy`, and with shared ownership `Send + Sync`.
///
/// Both panic where the handle cannot hold the copy, as [`Utf8Vec::copy_from_str`] does: past the
/// inline capacity in a build without shared ownership, and past a limit at a budget under three
/// words. Every budget that is a [`SharedSize`](crate::SharedSize) holds any length. Refused
/// memory ends the process. To get an error instead, pass the result of
/// [`Utf8Vec::try_copy_from_str`] or [`Vec::try_copy_from_slice`] to `Cow::owned`.
///
/// # Editing
///
/// The owned handle is immutable. `to_mut` returns `&mut Utf8Vec<S>` or `&mut Vec<T, S>`, which
/// can shorten the handle from either end but cannot write into it. A cow that is edited wants
/// [`PackedMut`]. For one edit, take the owned handle and turn it into its mutable form:
/// `try_into_mut` moves an inline or unshared one, and `into_mut`, with `alloc` or `std`, copies a
/// shared one.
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

/// The [`cower`] policy that owns a `str` as a [`Utf8VecMut<S>`](Utf8VecMut) and a `[T]` as a
/// [`VecMut<T, S>`](VecMut), over the default allocator, so that `to_mut` gives a value to write
/// into.
///
/// `S` is the budget of the owned handle, [`DefaultSize`] by default: an owned `str` is then a
/// [`Utf8BytesMut`](crate::Utf8BytesMut) and an owned `[u8]` a [`BytesMut`](crate::BytesMut).
/// [`Packed`] has the two policies side by side: its clones are cheaper.
///
/// This is a type-level marker: no value of it exists. There is no policy for another allocator,
/// whose value a policy cannot carry.
///
/// ```
/// use cower::Cow;
/// use packvec::PackedMut;
///
/// let mut text: Cow<'_, str, PackedMut> = Cow::borrowed("tea");
/// text.to_mut().push_str("pot");
/// assert_eq!(text, "teapot");
///
/// let mut bytes: Cow<'_, [u8], PackedMut> = Cow::borrowed(b"tea");
/// bytes.to_mut().as_mut_slice()[0] = b'p';
/// assert_eq!(bytes.as_ref(), b"pea");
/// ```
///
/// # Promotion
///
/// `into_owned` and `to_mut` copy a borrow into the handle, inline where it fits and onto the heap
/// otherwise. The copy on the heap has room for the borrow alone, so the first append to it grows
/// it. A clone of a value on the heap copies it into new memory. The elements of a slice must be
/// `Copy`.
///
/// Promotion panics where the handle cannot hold the copy: past the inline capacity without
/// `alloc` and `std`, and at a one-word budget, which holds no heap buffer. An edit that outgrows
/// such a handle panics too. Refused memory ends the process. To get an error instead, pass the
/// result of [`Utf8VecMut::try_copy_from_str`] or [`VecMut::try_copy_from_slice`] to
/// `Cow::owned`.
#[cfg_attr(docsrs, doc(cfg(feature = "cower")))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PackedMut<S: InlineSize = DefaultSize>(PhantomData<S>);

/// The storage of a [`cower::Cow`] under the [`Packed`] and [`PackedMut`] policies `P`: a
/// [`CowRepr`] whose promotion copies the borrow into the policy's handle.
///
/// [`CowRepr`] promotes only through `From<&'a T>`, which the handles do not have for every
/// borrowed type and build. Use `into_repr` to match the two variants.
#[cfg_attr(docsrs, doc(cfg(feature = "cower")))]
pub struct PackedRepr<'a, T: ?Sized + ToOwned<P>, P: ?Sized>(CowRepr<'a, T, P>);

impl<S: InlineSize> ToOwned<Packed<S>> for str {
  type Owned = Utf8Vec<S>;
  type Storage<'a> = PackedRepr<'a, str, Packed<S>>;
}

impl<T, S: InlineSize> ToOwned<Packed<S>> for [T] {
  type Owned = Vec<T, S>;
  type Storage<'a>
    = PackedRepr<'a, [T], Packed<S>>
  where
    T: 'a;
}

impl<S: InlineSize> ToOwned<PackedMut<S>> for str {
  type Owned = Utf8VecMut<S>;
  type Storage<'a> = PackedRepr<'a, str, PackedMut<S>>;
}

impl<T, S: InlineSize> ToOwned<PackedMut<S>> for [T] {
  type Owned = VecMut<T, S>;
  type Storage<'a>
    = PackedRepr<'a, [T], PackedMut<S>>
  where
    T: 'a;
}

impl<'a, T, P> CowStorage<'a, T, P> for PackedRepr<'a, T, P>
where
  T: ?Sized + ToOwned<P>,
  P: ?Sized,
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
  fn into_repr(self) -> CowRepr<'a, T, P> {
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

// `OwnedStorage` for one policy and borrowed type, whose copy into its handle is `$copy`.
macro_rules! owned_storage {
  (
    $(#[$cfg:meta])*
    $policy:ident, [$($element:tt)*] $borrowed:ty, [$($bounds:tt)*], $copy:path
  ) => {
    $(#[$cfg])*
    impl<'a, $($element)* S: InlineSize> OwnedStorage<'a, $borrowed, $policy<S>>
      for PackedRepr<'a, $borrowed, $policy<S>>
    where
      $($bounds)*
    {
      #[inline]
      fn into_owned(self) -> <$borrowed as ToOwned<$policy<S>>>::Owned {
        match self.0 {
          CowRepr::Borrowed(value) => $copy(value, DEFAULT_ALLOC),
          CowRepr::Owned(value) => value,
        }
      }

      #[inline]
      fn to_mut(&mut self) -> &mut <$borrowed as ToOwned<$policy<S>>>::Owned {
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

owned_storage!(Packed, [] str, [], Utf8Vec::copy_from_str_in);
owned_storage!(
  #[cfg(packvec_atomic)]
  Packed, [T,] [T], [T: Copy + Send + Sync,], Vec::copy_from_slice_in
);
owned_storage!(
  #[cfg(not(packvec_atomic))]
  Packed, [T,] [T], [T: Copy,], Vec::copy_from_slice_in
);
// Every budget is writable for `u8`, which code generic over the budget has to say.
owned_storage!(PackedMut, [] str, [S: WritableSize<u8>,], Utf8VecMut::copy_from_str_in);
owned_storage!(PackedMut, [T,] [T], [T: Copy,], VecMut::copy_in);

impl<T, P> Deref for PackedRepr<'_, T, P>
where
  T: ?Sized + ToOwned<P>,
  P: ?Sized,
{
  type Target = T;

  #[inline]
  fn deref(&self) -> &T {
    &self.0
  }
}

impl<T, P> Clone for PackedRepr<'_, T, P>
where
  T: ?Sized + ToOwned<P>,
  T::Owned: Clone,
  P: ?Sized,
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

impl<T, P> fmt::Debug for PackedRepr<'_, T, P>
where
  T: ?Sized + ToOwned<P> + fmt::Debug,
  P: ?Sized,
{
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Debug::fmt(&self.0, f)
  }
}

impl<T, P> fmt::Display for PackedRepr<'_, T, P>
where
  T: ?Sized + ToOwned<P> + fmt::Display,
  P: ?Sized,
{
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Display::fmt(&self.0, f)
  }
}
