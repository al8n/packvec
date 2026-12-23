//! `vitrina::Viewable` and `vitrina::ViewableMut` for the vector, slice, and UTF-8 handles.
//!
//! Immutable handles ([`Vec`], [`ThinVec`], [`Utf8Vec`], and under `alloc` or `std`, `LocalVec`
//! and `LocalThinVec`) project to `&[T]` or `&str` on read and `&mut Self` on write; their
//! mutable roles are `const` (`const_mut`) while their read accessors are runtime. Mutable handles
//! ([`VecMut`] and [`Utf8VecMut`]) project to `&[T]` / `&mut [T]` and `&str` / `&mut str` across
//! runtime roles.
//!
//! The five vector handles (`Vec`, `VecMut`, `LocalVec`, `ThinVec` and `LocalThinVec`) are also
//! `vitrina::Layer`s of the list kind, and `vitrina::Nested` over their elements. So `Bytes` is a
//! list of `u8`: code that treats bytes as one value asks whether a type is bytes before it peels a
//! layer. The UTF-8 handles state no layer.

use core::alloc::Allocator;

use crate::{InlineSize, ThinVec, Utf8Vec, Utf8VecMut, Vec, VecMut};

::vitrina::viewable! {
  const_mut impl [T, S: InlineSize, A: Allocator] Vec<T, S, A> {
    view<'a>(vec) -> &'a [T] { vec.as_slice() }
    view_ref<'a>(vec) -> &'a Vec<T, S, A> { vec }
    view_mut<'a>(vec) -> &'a mut Vec<T, S, A> { vec }
    view_ref_mut<'a>(vec) -> &'a mut Vec<T, S, A> { vec }
  }
}

::vitrina::viewable! {
  runtime impl [T, S: InlineSize, A: Allocator] VecMut<T, S, A> {
    view<'a>(vec) -> &'a [T] { vec.as_slice() }
    view_ref<'a>(vec) -> &'a VecMut<T, S, A> { vec }
    view_mut<'a>(vec) -> &'a mut [T] { vec.as_mut_slice() }
    view_ref_mut<'a>(vec) -> &'a mut VecMut<T, S, A> { vec }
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
  const_mut impl [S: InlineSize, A: Allocator] Utf8Vec<S, A> {
    view<'a>(string) -> &'a str { string.as_str() }
    view_ref<'a>(string) -> &'a Utf8Vec<S, A> { string }
    view_mut<'a>(string) -> &'a mut Utf8Vec<S, A> { string }
    view_ref_mut<'a>(string) -> &'a mut Utf8Vec<S, A> { string }
  }
}

::vitrina::viewable! {
  runtime impl [S: InlineSize, A: Allocator] Utf8VecMut<S, A> {
    view<'a>(string) -> &'a str { string.as_str() }
    view_ref<'a>(string) -> &'a Utf8VecMut<S, A> { string }
    view_mut<'a>(string) -> &'a mut str { string.as_mut_str() }
    view_ref_mut<'a>(string) -> &'a mut Utf8VecMut<S, A> { string }
  }
}

// One row for each handle of elements: the generics of its impls, and the type. The element is the
// row's `T`.
macro_rules! lists {
  ($([$($generics:tt)*] $handle:ty;)+) => {
    $(
      impl<$($generics)*> ::vitrina::Layer for $handle {
        type Kind = ::vitrina::layer::List;
      }

      impl<$($generics)*> ::vitrina::Nested for $handle {
        type Inside = T;

        fn visit<'a>(this: &'a Self, f: &mut dyn FnMut(&'a T) -> bool) -> bool {
          this.as_slice().iter().any(f)
        }
      }
    )+
  };
}

lists! {
  [T, S: InlineSize, A: Allocator] Vec<T, S, A>;
  [T, S: InlineSize, A: Allocator] VecMut<T, S, A>;
  [T, A: Allocator] ThinVec<T, A>;
}

#[cfg(any(feature = "std", feature = "alloc"))]
mod local {
  use core::alloc::Allocator;

  use crate::{InlineSize, LocalThinVec, LocalVec};

  ::vitrina::viewable! {
    const_mut impl [T, S: InlineSize, A: Allocator] LocalVec<T, S, A> {
      view<'a>(vec) -> &'a [T] { vec.as_slice() }
      view_ref<'a>(vec) -> &'a LocalVec<T, S, A> { vec }
      view_mut<'a>(vec) -> &'a mut LocalVec<T, S, A> { vec }
      view_ref_mut<'a>(vec) -> &'a mut LocalVec<T, S, A> { vec }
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

  lists! {
    [T, S: InlineSize, A: Allocator] LocalVec<T, S, A>;
    [T, A: Allocator] LocalThinVec<T, A>;
  }
}

/// A string is no layer. Only the twin compiles.
///
/// ```
/// fn is_layer<L: vitrina::Layer>() {}
/// is_layer::<packvec::Bytes>();
/// ```
///
/// ```compile_fail,E0277
/// fn is_layer<L: vitrina::Layer>() {}
/// is_layer::<packvec::Utf8Bytes>();
/// ```
#[cfg(doctest)]
mod must_not_compile {}
