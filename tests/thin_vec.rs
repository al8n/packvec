//! Public API tests for `ThinVec`.

use core::borrow::Borrow;
use core::mem::{align_of, size_of};
use packvec::{ThinVec, Vec, VecMut};

#[repr(align(64))]
#[derive(Debug, Clone, PartialEq, Eq)]
struct Aligned64(u8);

#[test]
fn layout_niche_and_empty_handles_work_in_every_tier() {
  assert_eq!(size_of::<ThinVec<u8>>(), size_of::<usize>());
  assert_eq!(size_of::<Option<ThinVec<u8>>>(), size_of::<usize>());
  assert_eq!(size_of::<ThinVec<()>>(), size_of::<usize>());
  assert_eq!(size_of::<Option<ThinVec<()>>>(), size_of::<usize>());
  assert_eq!(size_of::<ThinVec<Aligned64>>(), size_of::<usize>());
  assert_eq!(size_of::<Option<ThinVec<Aligned64>>>(), size_of::<usize>());
  assert_eq!(align_of::<ThinVec<u8>>(), align_of::<usize>());

  const EMPTY: ThinVec<u16> = ThinVec::empty();
  const NEW: ThinVec<u16> = ThinVec::new();
  assert!(EMPTY.is_empty());
  assert_eq!(EMPTY.len(), 0);
  assert_eq!(EMPTY.strong_count(), 0);
  assert!(ThinVec::ptr_eq(&EMPTY, &NEW));
  assert_eq!(&*EMPTY, &[] as &[u16]);
  assert_eq!(AsRef::<[u16]>::as_ref(&EMPTY), &[] as &[u16]);
  assert_eq!(Borrow::<[u16]>::borrow(&EMPTY), &[] as &[u16]);
  assert_eq!(&EMPTY[..0], &[] as &[u16]);
  assert_eq!(format!("{EMPTY:?}"), "[]");

  let mut taken = EMPTY.clone();
  let prev = taken.take();
  assert!(taken.is_empty());
  assert!(prev.is_empty());
  assert_eq!(prev, Vec::<u16>::new());
  assert_eq!(prev, VecMut::<u16>::new());
}

#[cfg(packvec_atomic)]
mod atomic {
  use super::*;
  use core::cmp::Ordering::{Equal, Greater, Less};
  use core::sync::atomic::{AtomicUsize, Ordering::SeqCst};
  use packvec::TryReserveError;
  use std::collections::{BTreeSet, HashSet};
  use std::sync::Arc;
  use std::vec::Vec as StdVec;

  #[derive(Debug)]
  struct DropCounter(Arc<AtomicUsize>);

  impl Drop for DropCounter {
    fn drop(&mut self) {
      self.0.fetch_add(1, SeqCst);
    }
  }

  #[test]
  fn collections_traits_and_comparisons_follow_slice_semantics() {
    let thin: ThinVec<u32> = [10, 20, 30].into_iter().collect();
    let from_slice = ThinVec::from(&[10u32, 20, 30][..]);
    let from_vec = ThinVec::from(std::vec![10u32, 20, 30]);
    let from_box = ThinVec::from(std::vec![10u32, 20, 30].into_boxed_slice());

    assert_eq!(thin, from_slice);
    assert_eq!(from_slice, from_vec);
    assert_eq!(from_vec, from_box);
    assert!(!ThinVec::ptr_eq(&thin, &from_slice));
    assert!(ThinVec::ptr_eq(&thin, &thin.clone()));

    let higher = ThinVec::from([10u32, 20, 31]);
    assert_eq!(thin.cmp(&higher), Less);
    assert_eq!(higher.partial_cmp(&[10u32, 20, 30][..]), Some(Greater));
    assert_eq!([10u32, 20, 30].partial_cmp(&thin), Some(Equal));

    let set: HashSet<ThinVec<u32>> = [thin.clone(), higher.clone()].into_iter().collect();
    assert!(set.contains(&[10u32, 20, 30][..]));
    assert!(set.contains(&[10u32, 20, 31][..]));

    let ordered: BTreeSet<ThinVec<u32>> = [higher, thin].into_iter().collect();
    assert_eq!(
      ordered.first().map(ThinVec::as_slice),
      Some(&[10, 20, 30][..])
    );
  }

  #[test]
  fn drop_counts_refcounts_zst_and_aligned_types_behave_properly() {
    let drops = Arc::new(AtomicUsize::new(0));
    let mut first = ThinVec::from_exact_iter((0..3).map(|_| DropCounter(Arc::clone(&drops))));
    let second = first.clone();
    assert_eq!(first.strong_count(), 2);

    let moved = first.take();
    assert!(first.is_empty());
    assert_eq!(first.strong_count(), 0);
    assert_eq!(moved.strong_count(), 2);
    assert_eq!(drops.load(SeqCst), 0);

    drop(second);
    assert_eq!(moved.strong_count(), 1);
    assert_eq!(drops.load(SeqCst), 0);
    drop(moved);
    assert_eq!(drops.load(SeqCst), 3);

    let aligned = ThinVec::from([Aligned64(7), Aligned64(9)]);
    assert_eq!(aligned.as_slice().as_ptr().addr() % 64, 0);
    assert_eq!(aligned, [Aligned64(7), Aligned64(9)]);

    let zst = ThinVec::from([(); 5]);
    assert_eq!(zst.len(), 5);
    assert_eq!(
      ThinVec::<()>::try_from_exact_iter(core::iter::repeat_n((), isize::MAX as usize + 1)),
      Err(TryReserveError::CapacityOverflow)
    );
  }

  #[test]
  fn try_from_constructors_cover_empty_and_non_empty_inputs() {
    let empty_vec: StdVec<u8> = StdVec::new();
    let empty = ThinVec::try_from_vec(empty_vec).unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.strong_count(), 0);

    let from_slice = ThinVec::try_from_slice(b"packvec").unwrap();
    assert_eq!(from_slice, *b"packvec");

    let from_iter = ThinVec::try_from_iter((0..10u8).filter(|v| v.is_multiple_of(2))).unwrap();
    assert_eq!(from_iter, [0, 2, 4, 6, 8]);

    let from_boxed =
      ThinVec::try_from_boxed_slice(std::vec![1u8, 2, 3].into_boxed_slice()).unwrap();
    assert_eq!(from_boxed, [1, 2, 3]);
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
mod local {
  use super::*;
  use core::cell::Cell;
  use core::cmp::Ordering::{Equal, Greater, Less};
  use packvec::{LocalThinVec, LocalVec, TryReserveError};
  use std::collections::{BTreeSet, HashSet};
  use std::rc::Rc;
  use std::vec::Vec as StdVec;

  #[derive(Debug)]
  struct LocalDrop<'a>(&'a Cell<usize>);

  impl Drop for LocalDrop<'_> {
    fn drop(&mut self) {
      self.0.set(self.0.get() + 1);
    }
  }

  #[test]
  fn local_thin_vec_layout_collections_and_comparisons() {
    assert_eq!(size_of::<LocalThinVec<u8>>(), size_of::<usize>());
    assert_eq!(size_of::<Option<LocalThinVec<u8>>>(), size_of::<usize>());
    assert_eq!(size_of::<LocalThinVec<Aligned64>>(), size_of::<usize>());
    assert_eq!(
      size_of::<Option<LocalThinVec<Aligned64>>>(),
      size_of::<usize>()
    );
    assert_eq!(align_of::<LocalThinVec<u8>>(), align_of::<usize>());

    const EMPTY: LocalThinVec<u16> = LocalThinVec::empty();
    const NEW: LocalThinVec<u16> = LocalThinVec::new();
    assert!(EMPTY.is_empty());
    assert_eq!(EMPTY.strong_count(), 0);
    assert!(LocalThinVec::ptr_eq(&EMPTY, &NEW));
    assert_eq!(&*EMPTY, &[] as &[u16]);
    assert_eq!(AsRef::<[u16]>::as_ref(&EMPTY), &[] as &[u16]);
    assert_eq!(Borrow::<[u16]>::borrow(&EMPTY), &[] as &[u16]);
    assert_eq!(format!("{EMPTY:?}"), "[]");

    let thin: LocalThinVec<u32> = [10, 20, 30].into_iter().collect();
    let from_slice = LocalThinVec::from(&[10u32, 20, 30][..]);
    let from_vec = LocalThinVec::try_from_vec(std::vec![10u32, 20, 30]).unwrap();
    let from_box =
      LocalThinVec::try_from_boxed_slice(std::vec![10u32, 20, 30].into_boxed_slice()).unwrap();
    assert_eq!(thin, from_slice);
    assert_eq!(from_slice, from_vec);
    assert_eq!(from_vec, from_box);

    let higher = LocalThinVec::from([10u32, 20, 31]);
    assert_eq!(thin.cmp(&higher), Less);
    assert_eq!(higher.partial_cmp(&[10u32, 20, 30][..]), Some(Greater));
    assert_eq!([10u32, 20, 30].partial_cmp(&thin), Some(Equal));

    let local_vec = LocalVec::from_rc(Rc::from([10u32, 20, 30]));
    assert!(thin == local_vec);
    assert!(local_vec == thin);
    assert_eq!(thin.partial_cmp(&local_vec), Some(Equal));
    assert_eq!(local_vec.partial_cmp(&thin), Some(Equal));

    let set: HashSet<LocalThinVec<u32>> = [thin.clone(), higher.clone()].into_iter().collect();
    assert!(set.contains(&[10u32, 20, 30][..]));
    let ordered: BTreeSet<LocalThinVec<u32>> = [higher, thin].into_iter().collect();
    assert_eq!(
      ordered.first().map(LocalThinVec::as_slice),
      Some(&[10, 20, 30][..])
    );

    let empty_vec: StdVec<u8> = StdVec::new();
    let empty = LocalThinVec::try_from_vec(empty_vec).unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.strong_count(), 0);
  }

  #[test]
  fn local_thin_vec_handles_borrowed_drops_zst_and_aligned_types() {
    let drops = Cell::new(0);
    let mut first = LocalThinVec::from_exact_iter((0..3).map(|_| LocalDrop(&drops)));
    let second = first.clone();
    assert_eq!(first.strong_count(), 2);
    let moved = first.take();
    assert!(first.is_empty());
    assert_eq!(moved.strong_count(), 2);
    assert_eq!(drops.get(), 0);
    drop(second);
    assert_eq!(moved.strong_count(), 1);
    drop(moved);
    assert_eq!(drops.get(), 3);

    let aligned = LocalThinVec::from([Aligned64(3), Aligned64(8)]);
    assert_eq!(aligned.as_slice().as_ptr().addr() % 64, 0);
    assert_eq!(aligned, [Aligned64(3), Aligned64(8)]);

    assert_eq!(
      LocalThinVec::<()>::try_from_exact_iter(core::iter::repeat_n((), isize::MAX as usize + 1)),
      Err(TryReserveError::CapacityOverflow)
    );

    // Zero-copy conversion into LocalVec: empty and non-empty alike become a custom owner.
    let empty_local: LocalVec<u32> = LocalThinVec::<u32>::empty().into();
    assert!(empty_local.is_empty());
    assert!(empty_local.try_into_original_rc().is_err());

    let shared_cell = Rc::new(Cell::new(11usize));
    let thin_cells = LocalThinVec::from([Rc::clone(&shared_cell), Rc::clone(&shared_cell)]);
    let original_ptr = thin_cells.as_slice().as_ptr();
    let local_from_thin: LocalVec<_> = thin_cells.into();
    assert_eq!(local_from_thin.as_slice().as_ptr(), original_ptr);
    let tail = local_from_thin.slice(1..);
    let local_from_thin = local_from_thin.try_into_original_rc().err().unwrap();
    tail.as_slice()[0].set(42);
    assert_eq!(shared_cell.get(), 42);
    drop(local_from_thin);
    assert_eq!(Rc::strong_count(&shared_cell), 3);
    drop(tail);
    assert_eq!(Rc::strong_count(&shared_cell), 1);
  }
}

/// `collect` goes through std's vector, which reuses the buffer of a mapped `vec::IntoIter`. The one
/// request is the thin block.
#[cfg(all(feature = "std", not(miri)))]
#[test]
fn collecting_a_vector_takes_its_buffer() {
  #[cfg(packvec_atomic)]
  {
    let values = vec![1u32; 64];
    let requests = allocation_counter::measure(|| {
      drop(values.into_iter().map(|x| x + 1).collect::<ThinVec<u32>>());
    });
    assert_eq!(requests.count_total, 1);
  }

  let values = vec![1u32; 64];
  let requests = allocation_counter::measure(|| {
    drop(
      values
        .into_iter()
        .map(|x| x + 1)
        .collect::<packvec::LocalThinVec<u32>>(),
    );
  });
  assert_eq!(requests.count_total, 1);
}

#[cfg(feature = "serde")]
mod serde_thin {
  #[cfg(any(feature = "std", feature = "alloc"))]
  use packvec::LocalThinVec;
  use packvec::ThinVec;
  #[cfg(any(not(packvec_atomic), feature = "std", feature = "alloc"))]
  use serde_test::assert_de_tokens_error;
  use serde_test::{Token, assert_de_tokens, assert_tokens};

  #[cfg(any(feature = "std", feature = "alloc"))]
  use core::fmt;
  #[cfg(any(feature = "std", feature = "alloc"))]
  use serde_core::{
    Deserialize, Deserializer, Serialize,
    de::{Error as DeError, IntoDeserializer, SeqAccess, Visitor},
  };

  // The serde_json calls below do not run under Miri: serde_json's reader reaches memchr, whose
  // SIMD loads and word-wise reverse search read through a pointer that
  // `-Zmiri-symbolic-alignment-check` takes to be unaligned, so Miri stops in a dependency's code
  // and not in this crate's. The serde_test tokens run under Miri and reach every impl that JSON
  // does.

  // Through JSON, the empty handle serializes as `[]` and both `[]` and `null` give back the shared
  // empty handle, which allocates nothing; under Miri the tokens of the same test, and the
  // hinted-length deserializers of `assert_full_thin_serde_suite`, cover those impls.
  #[test]
  fn thin_vec_empty_round_trips_across_all_tiers() {
    let empty = ThinVec::<u32>::empty();
    assert_tokens(&empty, &[Token::Seq { len: Some(0) }, Token::SeqEnd]);
    assert_de_tokens(&empty, &[Token::Seq { len: None }, Token::SeqEnd]);
    assert_tokens(&None::<ThinVec<u32>>, &[Token::None]);
    assert_tokens(
      &Some(ThinVec::<u32>::empty()),
      &[Token::Some, Token::Seq { len: Some(0) }, Token::SeqEnd],
    );

    #[cfg(not(miri))]
    {
      assert_eq!(serde_json::to_string(&empty).unwrap(), "[]");

      let decoded: ThinVec<u32> = serde_json::from_str("[]").unwrap();
      assert!(decoded.is_empty());
      assert_eq!(decoded.strong_count(), 0);
      assert!(ThinVec::ptr_eq(&decoded, &empty));

      assert_eq!(
        serde_json::from_str::<Option<ThinVec<u32>>>("null").unwrap(),
        None
      );
      let some_empty = serde_json::from_str::<Option<ThinVec<u32>>>("[]").unwrap();
      assert_eq!(some_empty, Some(ThinVec::empty()));
      assert_eq!(some_empty.as_ref().unwrap().strong_count(), 0);
    }

    #[cfg(not(packvec_atomic))]
    {
      assert_de_tokens_error::<ThinVec<u32>>(
        &[Token::Seq { len: Some(1) }, Token::U32(1), Token::SeqEnd],
        "non-empty ThinVec requires alloc or std with pointer-width atomics or extra-platforms",
      );
      #[cfg(not(miri))]
      {
        assert!(serde_json::from_str::<ThinVec<u32>>("[1]").is_err());
        assert!(serde_json::from_str::<ThinVec<std::string::String>>(r#"["x"]"#).is_err());
        assert!(serde_json::from_str::<Option<ThinVec<u32>>>("[1]").is_err());
      }
    }
  }

  // Through JSON alone, so it is out of the Miri runs. Under Miri the tokens of
  // `thin_vec_empty_round_trips_across_all_tiers` and the hinted-length deserializers of
  // `assert_full_thin_serde_suite` cover the empty handle's impls; the allocation count is not
  // something Miri measures.
  #[cfg(all(feature = "std", not(miri)))]
  fn assert_empty_serde_zero_alloc<H>(
    make_empty: fn() -> H,
    is_empty: fn(&H) -> bool,
    refs: fn(&H) -> usize,
    ptr_eq: fn(&H, &H) -> bool,
  ) where
    H: Serialize + for<'de> Deserialize<'de>,
  {
    let allocations = allocation_counter::measure(|| {
      let empty = make_empty();
      let mut scratch = [0u8; 8];
      let mut writer = &mut scratch[..];
      serde_json::to_writer(&mut writer, &empty).unwrap();
      assert_eq!(writer.len(), 6);

      let decoded: H = serde_json::from_str("[]").unwrap();
      assert!(is_empty(&decoded));
      assert_eq!(refs(&decoded), 0);
      assert!(ptr_eq(&decoded, &empty));

      let none: Option<H> = serde_json::from_str("null").unwrap();
      assert!(none.is_none());

      let some_empty: Option<H> = serde_json::from_str("[]").unwrap();
      let inner = some_empty.as_ref().unwrap();
      assert!(is_empty(inner));
      assert_eq!(refs(inner), 0);
      assert!(ptr_eq(inner, &empty));
    });
    assert_eq!(allocations.count_total, 0);
  }

  #[cfg(all(feature = "std", not(miri)))]
  #[test]
  fn empty_and_none_thin_vec_serde_do_not_allocate() {
    assert_empty_serde_zero_alloc(
      ThinVec::<u32>::empty,
      ThinVec::is_empty,
      ThinVec::strong_count,
      ThinVec::ptr_eq,
    );
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  #[derive(Debug)]
  struct DeErrorMsg(std::string::String);

  #[cfg(any(feature = "std", feature = "alloc"))]
  impl fmt::Display for DeErrorMsg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
      f.write_str(&self.0)
    }
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  impl core::error::Error for DeErrorMsg {}

  #[cfg(any(feature = "std", feature = "alloc"))]
  impl DeError for DeErrorMsg {
    fn custom<T: fmt::Display>(msg: T) -> Self {
      Self(std::format!("{msg}"))
    }
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  struct LargeArray([u32; 2048]);

  #[cfg(any(feature = "std", feature = "alloc"))]
  impl<'de> Deserialize<'de> for LargeArray {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
      struct ArrayVisitor;

      impl<'de> Visitor<'de> for ArrayVisitor {
        type Value = LargeArray;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
          f.write_str("a 2048-element u32 sequence")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
          let mut out = [0u32; 2048];
          for slot in &mut out {
            *slot = seq
              .next_element()?
              .ok_or_else(|| A::Error::custom("short array"))?;
          }
          Ok(LargeArray(out))
        }
      }

      deserializer.deserialize_seq(ArrayVisitor)
    }
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  struct RepeatLargeDeserializer(bool);

  #[cfg(any(feature = "std", feature = "alloc"))]
  impl<'de> Deserializer<'de> for RepeatLargeDeserializer {
    type Error = DeErrorMsg;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
      self.deserialize_seq(visitor)
    }

    fn deserialize_seq<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
      struct OuterSeq(bool);
      struct InnerArray;

      impl<'de> Deserializer<'de> for InnerArray {
        type Error = DeErrorMsg;

        fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
          self.deserialize_seq(visitor)
        }

        fn deserialize_seq<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
          struct FixedSeq(usize);

          impl<'de> SeqAccess<'de> for FixedSeq {
            type Error = DeErrorMsg;

            fn next_element_seed<T: serde_core::de::DeserializeSeed<'de>>(
              &mut self,
              seed: T,
            ) -> Result<Option<T::Value>, Self::Error> {
              if self.0 == 0 {
                return Ok(None);
              }
              self.0 -= 1;
              seed.deserialize(0xAB_u32.into_deserializer()).map(Some)
            }
          }

          visitor.visit_seq(FixedSeq(2048))
        }

        serde_core::forward_to_deserialize_any! {
          bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
          bytes byte_buf option unit unit_struct newtype_struct tuple
          tuple_struct map struct enum identifier ignored_any
        }
      }

      impl<'de> SeqAccess<'de> for OuterSeq {
        type Error = DeErrorMsg;

        fn next_element_seed<T: serde_core::de::DeserializeSeed<'de>>(
          &mut self,
          seed: T,
        ) -> Result<Option<T::Value>, Self::Error> {
          if !self.0 {
            return Ok(None);
          }
          self.0 = false;
          seed.deserialize(InnerArray).map(Some)
        }

        fn size_hint(&self) -> Option<usize> {
          Some(usize::MAX)
        }
      }

      visitor.visit_seq(OuterSeq(self.0))
    }

    serde_core::forward_to_deserialize_any! {
      bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
      bytes byte_buf option unit unit_struct newtype_struct tuple
      tuple_struct map struct enum identifier ignored_any
    }
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  struct BogusHintU32Deserializer<'a>(&'a [u32]);

  #[cfg(any(feature = "std", feature = "alloc"))]
  impl<'de> Deserializer<'de> for BogusHintU32Deserializer<'_> {
    type Error = DeErrorMsg;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
      self.deserialize_seq(visitor)
    }

    fn deserialize_seq<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
      struct BogusSeq<'a>(&'a [u32]);

      impl<'de> SeqAccess<'de> for BogusSeq<'_> {
        type Error = DeErrorMsg;

        fn next_element_seed<T: serde_core::de::DeserializeSeed<'de>>(
          &mut self,
          seed: T,
        ) -> Result<Option<T::Value>, Self::Error> {
          let Some((&first, rest)) = self.0.split_first() else {
            return Ok(None);
          };
          self.0 = rest;
          seed.deserialize(first.into_deserializer()).map(Some)
        }

        fn size_hint(&self) -> Option<usize> {
          Some(usize::MAX)
        }
      }

      visitor.visit_seq(BogusSeq(self.0))
    }

    serde_core::forward_to_deserialize_any! {
      bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
      bytes byte_buf option unit unit_struct newtype_struct tuple
      tuple_struct map struct enum identifier ignored_any
    }
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  trait ThinSerdeHandle<T>:
    Serialize + for<'de> Deserialize<'de> + PartialEq + fmt::Debug + core::ops::Deref<Target = [T]>
  {
    fn empty_handle() -> Self;
    fn from_slice_cloned(values: &[T]) -> Self
    where
      T: Clone;
    fn refs(&self) -> usize;
    fn same_ptr(a: &Self, b: &Self) -> bool;
  }

  #[cfg(packvec_atomic)]
  impl<T> ThinSerdeHandle<T> for ThinVec<T>
  where
    Self: Serialize + for<'de> Deserialize<'de>,
    T: PartialEq + fmt::Debug,
  {
    fn empty_handle() -> Self {
      ThinVec::empty()
    }
    fn from_slice_cloned(values: &[T]) -> Self
    where
      T: Clone,
    {
      ThinVec::from_slice(values)
    }
    fn refs(&self) -> usize {
      self.strong_count()
    }
    fn same_ptr(a: &Self, b: &Self) -> bool {
      ThinVec::ptr_eq(a, b)
    }
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  impl<T> ThinSerdeHandle<T> for LocalThinVec<T>
  where
    Self: Serialize + for<'de> Deserialize<'de>,
    T: PartialEq + fmt::Debug,
  {
    fn empty_handle() -> Self {
      LocalThinVec::empty()
    }
    fn from_slice_cloned(values: &[T]) -> Self
    where
      T: Clone,
    {
      LocalThinVec::from_slice(values)
    }
    fn refs(&self) -> usize {
      self.strong_count()
    }
    fn same_ptr(a: &Self, b: &Self) -> bool {
      LocalThinVec::ptr_eq(a, b)
    }
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  fn assert_full_thin_serde_suite<Hu32, Hstr, Hzst, Hlarge>()
  where
    Hu32: ThinSerdeHandle<u32>,
    Hstr: ThinSerdeHandle<std::string::String>,
    Hzst: ThinSerdeHandle<()>,
    Hlarge: for<'de> Deserialize<'de> + core::ops::Deref<Target = [LargeArray]>,
  {
    // Empty handle with explicit and unknown Seq length + JSON.
    let empty = Hu32::empty_handle();
    assert_tokens(&empty, &[Token::Seq { len: Some(0) }, Token::SeqEnd]);
    assert_de_tokens(&empty, &[Token::Seq { len: None }, Token::SeqEnd]);
    #[cfg(not(miri))]
    {
      assert_eq!(serde_json::to_string(&empty).unwrap(), "[]");
      let json_empty: Hu32 = serde_json::from_str("[]").unwrap();
      assert!(Hu32::same_ptr(&json_empty, &empty));
      assert_eq!(json_empty.refs(), 0);
    }

    // Single-element handle.
    let single = Hu32::from_slice_cloned(&[42]);
    assert_tokens(
      &single,
      &[Token::Seq { len: Some(1) }, Token::U32(42), Token::SeqEnd],
    );
    assert_de_tokens(
      &single,
      &[Token::Seq { len: None }, Token::U32(42), Token::SeqEnd],
    );
    #[cfg(not(miri))]
    {
      assert_eq!(serde_json::to_string(&single).unwrap(), "[42]");
      let json_single: Hu32 = serde_json::from_str("[42]").unwrap();
      assert_eq!(json_single, single);
      assert_eq!(json_single.refs(), 1);
    }

    // Multi-element handle.
    let multi = Hu32::from_slice_cloned(&[10, 20, 30]);
    assert_tokens(
      &multi,
      &[
        Token::Seq { len: Some(3) },
        Token::U32(10),
        Token::U32(20),
        Token::U32(30),
        Token::SeqEnd,
      ],
    );
    assert_de_tokens(
      &multi,
      &[
        Token::Seq { len: None },
        Token::U32(10),
        Token::U32(20),
        Token::U32(30),
        Token::SeqEnd,
      ],
    );
    #[cfg(not(miri))]
    {
      assert_eq!(serde_json::to_string(&multi).unwrap(), "[10,20,30]");
      assert_eq!(serde_json::from_str::<Hu32>("[10,20,30]").unwrap(), multi);
    }

    // Non-Copy heap elements (`String`).
    let strings = Hstr::from_slice_cloned(&["alpha".to_owned(), "beta".to_owned()]);
    assert_tokens(
      &strings,
      &[
        Token::Seq { len: Some(2) },
        Token::Str("alpha"),
        Token::Str("beta"),
        Token::SeqEnd,
      ],
    );
    #[cfg(not(miri))]
    {
      let json_strings = serde_json::to_string(&strings).unwrap();
      assert_eq!(json_strings, r#"["alpha","beta"]"#);
      let decoded_strings: Hstr = serde_json::from_str(&json_strings).unwrap();
      assert_eq!(decoded_strings, strings);
      assert_eq!(decoded_strings.refs(), 1);
    }

    // ZST elements (`()`).
    let zsts = Hzst::from_slice_cloned(&[(), (), ()]);
    assert_tokens(
      &zsts,
      &[
        Token::Seq { len: Some(3) },
        Token::Unit,
        Token::Unit,
        Token::Unit,
        Token::SeqEnd,
      ],
    );
    #[cfg(not(miri))]
    {
      assert_eq!(serde_json::to_string(&zsts).unwrap(), "[null,null,null]");
      let decoded_zsts: Hzst = serde_json::from_str("[null,null,null]").unwrap();
      assert_eq!(decoded_zsts.len(), 3);
      assert_eq!(decoded_zsts.refs(), 1);
    }

    // Option niche distinction: `null` -> None, `[]` -> Some(empty), `[1, 2]` -> Some([1, 2]).
    assert_tokens(&None::<Hu32>, &[Token::None]);
    assert_tokens(
      &Some(Hu32::empty_handle()),
      &[Token::Some, Token::Seq { len: Some(0) }, Token::SeqEnd],
    );
    assert_tokens(
      &Some(Hu32::from_slice_cloned(&[1, 2])),
      &[
        Token::Some,
        Token::Seq { len: Some(2) },
        Token::U32(1),
        Token::U32(2),
        Token::SeqEnd,
      ],
    );
    #[cfg(not(miri))]
    {
      let trio: (Option<Hu32>, Option<Hu32>, Option<Hu32>) = (
        None,
        Some(Hu32::empty_handle()),
        Some(Hu32::from_slice_cloned(&[1, 2])),
      );
      let wire = serde_json::to_string(&trio).unwrap();
      assert_eq!(wire, "[null,[],[1,2]]");
      let decoded_trio: (Option<Hu32>, Option<Hu32>, Option<Hu32>) =
        serde_json::from_str(&wire).unwrap();
      assert!(decoded_trio.0.is_none());
      let empty_opt = decoded_trio.1.as_ref().unwrap();
      assert!(Hu32::same_ptr(empty_opt, &empty));
      assert_eq!(empty_opt.refs(), 0);
      let non_empty_opt = decoded_trio.2.as_ref().unwrap();
      assert_eq!(&**non_empty_opt, &[1, 2]);
      assert_eq!(non_empty_opt.refs(), 1);
    }

    // Partial-element error cleanup (important under Miri to confirm no String leaks).
    assert_de_tokens_error::<Hstr>(
      &[
        Token::Seq { len: None },
        Token::Str("first"),
        Token::Str("second"),
        Token::U32(123),
      ],
      "invalid type: integer `123`, expected a string",
    );
    #[cfg(not(miri))]
    assert!(serde_json::from_str::<Hstr>(r#"["first","second",123]"#).is_err());

    // Untrusted `size_hint = Some(usize::MAX)` must not over-allocate or OOM.
    let hinted_empty = Hu32::deserialize(BogusHintU32Deserializer(&[])).unwrap();
    assert!(Hu32::same_ptr(&hinted_empty, &empty));
    assert_eq!(hinted_empty.refs(), 0);

    let hinted_two = Hu32::deserialize(BogusHintU32Deserializer(&[7, 9])).unwrap();
    assert_eq!(&*hinted_two, &[7, 9]);
    assert_eq!(hinted_two.refs(), 1);

    let hinted_large_empty = Hlarge::deserialize(RepeatLargeDeserializer(false)).unwrap();
    assert!(hinted_large_empty.is_empty());
    let hinted_large_one = Hlarge::deserialize(RepeatLargeDeserializer(true)).unwrap();
    assert_eq!(hinted_large_one.len(), 1);
    assert!(hinted_large_one[0].0.iter().all(|&v| v == 0xAB));
  }

  // A sequence without a length starts from the smallest reservation, 4 `u32`s, so every element
  // past the fourth runs the capped doubling of the collecting loop. serde_test alone, so that it
  // runs under Miri as well.
  #[cfg(any(feature = "std", feature = "alloc"))]
  fn assert_grows_past_the_first_reservation<H: ThinSerdeHandle<u32>>() {
    let values: std::vec::Vec<u32> = (0..20).collect();
    let mut tokens = std::vec![Token::Seq { len: None }];
    tokens.extend(values.iter().map(|&value| Token::U32(value)));
    tokens.push(Token::SeqEnd);
    assert_de_tokens(&H::from_slice_cloned(&values), &tokens);
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  #[test]
  fn an_unhinted_sequence_grows_past_the_first_reservation() {
    #[cfg(packvec_atomic)]
    assert_grows_past_the_first_reservation::<ThinVec<u32>>();
    assert_grows_past_the_first_reservation::<LocalThinVec<u32>>();
  }

  #[cfg(packvec_atomic)]
  #[test]
  fn thin_vec_serde_round_trips_and_handles_edge_cases() {
    assert_full_thin_serde_suite::<
      ThinVec<u32>,
      ThinVec<std::string::String>,
      ThinVec<()>,
      ThinVec<LargeArray>,
    >();
  }

  #[cfg(any(feature = "std", feature = "alloc"))]
  #[test]
  fn local_thin_vec_serde_round_trips_and_handles_edge_cases() {
    assert_full_thin_serde_suite::<
      LocalThinVec<u32>,
      LocalThinVec<std::string::String>,
      LocalThinVec<()>,
      LocalThinVec<LargeArray>,
    >();
  }

  #[cfg(all(feature = "std", not(miri)))]
  #[test]
  fn empty_and_none_local_thin_vec_serde_do_not_allocate() {
    assert_empty_serde_zero_alloc(
      LocalThinVec::<u32>::empty,
      LocalThinVec::is_empty,
      LocalThinVec::strong_count,
      LocalThinVec::ptr_eq,
    );
  }
}
