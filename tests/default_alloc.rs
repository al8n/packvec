//! `DefaultAlloc` and `DEFAULT_ALLOC` exist in every build tier and work in `const` contexts.

use core::alloc::Allocator;
use packvec::{DEFAULT_ALLOC, DefaultAlloc};

const ALLOC: DefaultAlloc = DEFAULT_ALLOC;

const fn make_default_alloc() -> DefaultAlloc {
  DEFAULT_ALLOC
}

fn accepts_allocator<A: Allocator>(_: A) {}

#[test]
fn default_alloc_constant_and_type_work_in_every_tier() {
  let from_const = ALLOC;
  let from_fn = make_default_alloc();
  accepts_allocator(from_const);
  accepts_allocator(from_fn);

  #[cfg(any(feature = "std", feature = "alloc"))]
  {
    assert_eq!(
      core::any::TypeId::of::<DefaultAlloc>(),
      core::any::TypeId::of::<packvec::Global>(),
    );
    let _: packvec::Global = from_const;
    let _: packvec::Global = from_fn;
  }

  #[cfg(not(any(feature = "std", feature = "alloc")))]
  {
    let _: DefaultAlloc = DefaultAlloc;
    let via_default: DefaultAlloc = Default::default();
    assert_eq!(from_const, from_fn);
    assert_eq!(from_const, via_default);
    let layout = core::alloc::Layout::new::<u8>();
    assert!(from_const.allocate(layout).is_err());
  }
}
