//! `vitrina::Viewable` and `vitrina::ViewableMut` for the vector, slice, and UTF-8 handles.
//!
//! Immutable handles ([`Vec`], [`ThinVec`], [`Utf8Vec`], and under `alloc` or `std`, `LocalVec`
//! and `LocalThinVec`) project to `&[T]` or `&str` on read and `&mut Self` on write; their
//! mutable roles are `const` (`const_mut`) while their read accessors are runtime. Mutable handles
//! ([`VecMut`] and [`Utf8VecMut`]) project to `&[T]` / `&mut [T]` and `&str` / `&mut str` across
//! runtime roles.

use core::alloc::Allocator;

use crate::{InlineSize, ThinVec, Utf8Vec, Utf8VecMut, Vec, VecMut};

::vitrina::viewable! {
  const_mut impl [T, S: InlineSize] Vec<T, S> {
    view<'a>(vec) -> &'a [T] { vec.as_slice() }
    view_ref<'a>(vec) -> &'a Vec<T, S> { vec }
    view_mut<'a>(vec) -> &'a mut Vec<T, S> { vec }
    view_ref_mut<'a>(vec) -> &'a mut Vec<T, S> { vec }
  }
}

::vitrina::viewable! {
  runtime impl [T, S: InlineSize] VecMut<T, S> {
    view<'a>(vec) -> &'a [T] { vec.as_slice() }
    view_ref<'a>(vec) -> &'a VecMut<T, S> { vec }
    view_mut<'a>(vec) -> &'a mut [T] { vec.as_mut_slice() }
    view_ref_mut<'a>(vec) -> &'a mut VecMut<T, S> { vec }
  }
}

::vitrina::viewable! {
  const_mut impl [T, A: Allocator] ThinVec<T, A> {
    view<'a>(vec) -> &'a [T] { vec.as_slice() }
    view_ref<'a>(vec) -> &'a ThinVec<T, A> { vec }
    view_mut<'a>(vec) -> &'a mut ThinVec<T, A> { vec }
    view_ref_mut<'a>(vec) -> &'a mut ThinVec<T, A> { vec }
  }
}

::vitrina::viewable! {
  const_mut impl [S: InlineSize] Utf8Vec<S> {
    view<'a>(string) -> &'a str { string.as_str() }
    view_ref<'a>(string) -> &'a Utf8Vec<S> { string }
    view_mut<'a>(string) -> &'a mut Utf8Vec<S> { string }
    view_ref_mut<'a>(string) -> &'a mut Utf8Vec<S> { string }
  }
}

::vitrina::viewable! {
  runtime impl [S: InlineSize] Utf8VecMut<S> {
    view<'a>(string) -> &'a str { string.as_str() }
    view_ref<'a>(string) -> &'a Utf8VecMut<S> { string }
    view_mut<'a>(string) -> &'a mut str { string.as_mut_str() }
    view_ref_mut<'a>(string) -> &'a mut Utf8VecMut<S> { string }
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
mod local {
  use core::alloc::Allocator;

  use crate::{InlineSize, LocalThinVec, LocalVec};

  ::vitrina::viewable! {
    const_mut impl [T, S: InlineSize] LocalVec<T, S> {
      view<'a>(vec) -> &'a [T] { vec.as_slice() }
      view_ref<'a>(vec) -> &'a LocalVec<T, S> { vec }
      view_mut<'a>(vec) -> &'a mut LocalVec<T, S> { vec }
      view_ref_mut<'a>(vec) -> &'a mut LocalVec<T, S> { vec }
    }
  }

  ::vitrina::viewable! {
    const_mut impl [T, A: Allocator] LocalThinVec<T, A> {
      view<'a>(vec) -> &'a [T] { vec.as_slice() }
      view_ref<'a>(vec) -> &'a LocalThinVec<T, A> { vec }
      view_mut<'a>(vec) -> &'a mut LocalThinVec<T, A> { vec }
      view_ref_mut<'a>(vec) -> &'a mut LocalThinVec<T, A> { vec }
    }
  }
}
