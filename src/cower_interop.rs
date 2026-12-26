//! The [`cower`] policies over the handles: [`Packed`] owns the immutable ones, [`PackedMut`] the
//! mutable ones, and both keep their cows in [`PackedRepr`].

use core::{fmt, marker::PhantomData, ops::Deref};

use ::cower::{CowRepr, CowStorage, OwnedStorage, ToOwned};

use crate::{
  DefaultSize, InlineSize, SharedSize, Utf8Vec, Utf8VecMut, Vec, VecMut, layout::DEFAULT_ALLOC,
};
#[cfg(any(feature = "std", feature = "alloc"))]
use crate::{WritableSize, layout::class};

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
/// # #[cfg(all(any(feature = "std", feature = "alloc"), any(target_has_atomic = "ptr", feature = "extra-platforms")))]
/// # {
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
/// # }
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
/// | `into_owned`, `to_mut` | At a [`SharedSize`] budget | At a budget that grows: two words or more, with `alloc` or `std` |
/// | Take it when | The cow is read and cloned | The owned value is edited |
///
/// # Promotion
///
/// `into_owned` and `to_mut` copy a borrow into the handle, inline where it fits and into one
/// shared buffer otherwise, so that no later clone asks for memory. The elements of a slice must be
/// `Copy + Send + Sync`. Refused memory ends the process.
///
/// Both exist only where a handle holds any length: at a budget that is a [`SharedSize`], which is
/// `U0` or three words or more, in a build with shared ownership. Elsewhere a call does not
/// compile:
///
/// ```compile_fail
/// use cower::Cow;
/// use packvec::{Packed, typenum::U8};
///
/// let text: Cow<'_, str, Packed<U8>> = Cow::borrowed("a text longer than eight bytes");
/// let _ = text.into_owned();
/// ```
///
/// There the cow still borrows, clones, compares and takes an owned handle. `try_into_owned` and
/// `try_to_mut` do not serve, since the handles have no `TryFrom` for a borrow of any lifetime.
/// Copy the borrow yourself, by [`Utf8Vec::try_copy_from_str`] or [`Vec::try_copy_from_slice`],
/// which return an error where the handle cannot hold it:
///
/// ```
/// use cower::Cow;
/// use packvec::{AssocInlineSize, Packed, TryPutError, Utf8Vec};
///
/// type OneWord = <[u8; size_of::<usize>()] as AssocInlineSize>::Size;
/// fn own(text: &str) -> Result<Cow<'_, str, Packed<OneWord>>, TryPutError> {
///   Utf8Vec::try_copy_from_str(text).map(Cow::owned)
/// }
/// assert!(own("tea").unwrap().is_owned());
/// assert!(own("a text longer than one word").is_err());
/// ```
///
/// **`into_owned` copies a `'static` text too.** `cower::ToOwned::to_owned` of one goes through
/// `From<&'static str>` at the default budget, and borrows it instead.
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
/// # #[cfg(all(any(feature = "std", feature = "alloc"), any(target_has_atomic = "ptr", feature = "extra-platforms")))]
/// # {
/// use cower::Cow;
/// use packvec::Packed;
///
/// let text: Cow<'_, str, Packed> = Cow::borrowed("tea");
/// let mut edited = text.into_owned().try_into_mut().expect("inline");
/// edited.push_str("pot");
/// let text: Cow<'_, str, Packed> = Cow::owned(edited.freeze());
/// assert_eq!(text, "teapot");
/// # }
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
/// # #[cfg(any(feature = "std", feature = "alloc"))]
/// # {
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
/// # }
/// ```
///
/// # Promotion
///
/// `into_owned` and `to_mut` copy a borrow into the handle, inline where it fits and onto the heap
/// otherwise. The copy on the heap has room for the borrow alone, so the first append to it grows
/// it. A clone of a value on the heap copies it into new memory. The elements of a slice must be
/// `Copy`.
///
/// `into_owned` and `to_mut` exist only at a budget whose buffer can grow, as `From<&str>` for
/// [`Utf8VecMut`] does: two words or more, with `alloc` or `std`. Refused memory ends the process.
/// Elsewhere a call does not compile:
///
/// ```compile_fail
/// use cower::Cow;
/// use packvec::{AssocInlineSize, PackedMut};
///
/// type OneWord = <[u8; size_of::<usize>()] as AssocInlineSize>::Size;
/// let text: Cow<'_, str, PackedMut<OneWord>> = Cow::borrowed("a text longer than one word");
/// let _ = text.into_owned();
/// ```
///
/// Without `alloc` and `std`, and at a one-word budget with `alloc` or `std`, `into_owned` and
/// `to_mut` do not exist: copy the borrow by [`Utf8VecMut::try_copy_from_str`] or
/// `try_copy_from_slice` of [`VecMut`] (or [`Utf8VecMut::try_inline_from_str`] /
/// `try_inline_from_slice` of [`VecMut`] when only inline storage is wanted) and pass the result
/// to `Cow::owned`.
#[cfg_attr(docsrs, doc(cfg(feature = "cower")))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PackedMut<S: InlineSize = DefaultSize>(PhantomData<S>);

mod sealed {
  /// The policies of this crate, which alone may name `PackedRepr` as their storage.
  pub trait Policy {}
}

impl<S: InlineSize> sealed::Policy for Packed<S> {}
impl<S: InlineSize> sealed::Policy for PackedMut<S> {}

/// The storage of a [`cower::Cow`] under the [`Packed`] and [`PackedMut`] policies `P`: a
/// [`CowRepr`] whose promotion copies the borrow into the policy's handle.
///
/// [`CowRepr`] promotes only through `From<&'a T>`, which the handles do not have for every
/// borrowed type and build. Use `into_repr` to match the two variants. No other policy can use this
/// storage: the bound on `P` is sealed.
#[doc(hidden)]
#[cfg_attr(docsrs, doc(cfg(feature = "cower")))]
pub struct PackedRepr<'a, T: ?Sized + ToOwned<P>, P: sealed::Policy>(CowRepr<'a, T, P>);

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
  P: sealed::Policy,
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

// `OwnedStorage` for one policy and borrowed type, whose copy into its handle is `$copy`. The trait
// promises a conversion that cannot fail, so each row asks for the budgets at which the copy holds
// any length. To widen a bound later breaks nobody, and to narrow it does.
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

owned_storage!(Packed, [] str, [S: SharedSize,], Utf8Vec::copy_from_str_in);
// Without shared ownership no budget is a `SharedSize`, and the constructor has other bounds.
owned_storage!(
  #[cfg(packvec_atomic)]
  Packed, [T,] [T], [T: Copy + Send + Sync, S: SharedSize,], Vec::copy_from_slice_in
);
owned_storage!(
  #[cfg(any(feature = "std", feature = "alloc"))]
  PackedMut, [] str, [S: WritableSize<u8> + class::Growable,], Utf8VecMut::copy_in
);
owned_storage!(
  #[cfg(any(feature = "std", feature = "alloc"))]
  PackedMut, [T,] [T], [T: Copy, S: class::Growable,], VecMut::copy_in
);

impl<T, P> Deref for PackedRepr<'_, T, P>
where
  T: ?Sized + ToOwned<P>,
  P: sealed::Policy,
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
  P: sealed::Policy,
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
  P: sealed::Policy,
{
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Debug::fmt(&self.0, f)
  }
}

impl<T, P> fmt::Display for PackedRepr<'_, T, P>
where
  T: ?Sized + ToOwned<P> + fmt::Display,
  P: sealed::Policy,
{
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Display::fmt(&self.0, f)
  }
}
