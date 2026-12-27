//! A refusal must leave the original owner live. After success every descendant shares it.

use packvec::{Bytes, Utf8Bytes};

#[cfg(any(feature = "std", feature = "alloc"))]
mod support;

#[test]
fn inline_static_and_empty_need_no_block_in_any_tier() {
  for mut handle in [
    Bytes::new(),
    Bytes::try_inline_from_slice(b"ab").unwrap(),
    Bytes::from_static(b"cd"),
  ] {
    let base = handle.as_slice().as_ptr();
    handle.try_share().unwrap();
    assert_eq!(handle.as_slice().as_ptr(), base);
    assert!(handle.allocator().is_none());
    assert_eq!(handle.clone().as_slice(), handle.as_slice());
  }
  Utf8Bytes::from_static("word").try_share().unwrap();
}

#[cfg(any(feature = "std", feature = "alloc"))]
mod heap {
  use super::support::Book;
  use packvec::{AllocError, DefaultSize, LocalVec};
  use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    ptr,
    rc::Rc,
  };

  thread_local! {
    static CALLS: Cell<usize> = const { Cell::new(0) };
    static REFUSE: Cell<Option<usize>> = const { Cell::new(None) };
  }

  #[global_allocator]
  static ALLOC: Refusing = Refusing;

  struct Refusing;

  // SAFETY: System serves all successful requests. The thread-local counters have constant
  // initializers, allocate nothing and are ignored during thread teardown.
  unsafe impl GlobalAlloc for Refusing {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
      let refused = CALLS.try_with(|calls| {
        let n = calls.get().wrapping_add(1);
        calls.set(n);
        REFUSE.try_with(|at| at.get() == Some(n)).unwrap_or(false)
      });
      if refused.unwrap_or(false) {
        return ptr::null_mut();
      }
      // SAFETY: The caller supplies a valid nonempty layout.
      unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
      // SAFETY: Every successful allocation came from System with this layout.
      unsafe { System.dealloc(block, layout) }
    }
  }

  fn no_requests(run: impl FnOnce()) {
    let before = CALLS.get();
    run();
    assert_eq!(CALLS.get(), before);
  }

  // There is at most one block to reserve. Refuse each request in turn until the first
  // success, checking the same handle after the refusal and after the retry.
  fn prepare<H>(handle: &mut H, share: fn(&mut H) -> Result<(), AllocError>, check: impl Fn(&H)) {
    for n in 1..=2 {
      let before = CALLS.get();
      REFUSE.set(Some(before + n));
      let result = share(handle);
      REFUSE.set(None);
      assert_eq!(CALLS.get() - before, 1);
      assert_eq!(result, if n == 1 { Err(AllocError) } else { Ok(()) });
      check(handle);
    }
    no_requests(|| share(handle).unwrap());
  }

  #[test]
  fn local_vectors_already_own_their_block() {
    let book = Book::new();
    let mut values = Vec::with_capacity_in(3, book.ledger());
    values.extend([1, 2, 3]);
    let base = values.as_ptr();
    let mut local = LocalVec::<_, DefaultSize, _>::try_from_vec(values).unwrap();
    let before = book.requests();
    book.refuse(Some(0));
    no_requests(|| {
      local.try_share().unwrap();
      assert_eq!(local.as_slice().as_ptr(), base);
      assert_eq!(local.clone().slice(1..).as_slice(), &[2, 3]);
    });
    assert_eq!(book.requests(), before);
    drop(local);
    book.check();
  }

  #[test]
  fn local_subranges_keep_the_original_rc_even_past_the_hidden_end_limit() {
    let limit = (1usize << (usize::BITS / 2 - 1)) - 1;
    let original: Rc<[()]> = Rc::from(vec![(); limit + 3]);
    let mut local = LocalVec::from_rc(original.clone());
    local.advance(2);
    prepare(&mut local, LocalVec::try_share, |handle| {
      assert_eq!(handle.as_slice().as_ptr(), original.as_ptr());
      assert_eq!(handle.len(), limit + 1);
      assert_eq!(Rc::strong_count(&original), 2);
      assert!(handle.allocator().is_none());
    });
    no_requests(|| {
      let mut peer = local.clone();
      let tail = peer.slice(limit..);
      peer.advance(limit);
      drop(local);
      for view in [tail, peer] {
        assert_eq!(view.len(), 1);
        let full = view.try_into_original_rc().unwrap();
        assert!(Rc::ptr_eq(&original, &full));
      }
    });
    assert_eq!(Rc::strong_count(&original), 1);
  }

  #[cfg(packvec_atomic)]
  mod shared {
    use super::{Book, DefaultSize, no_requests, prepare};
    use crate::support::{Bomb, Fuse, OwnedToken, TlsBump};
    use packvec::{
      AssocInlineSize, Bytes, BytesN, InlineSize, Utf8Bytes, Utf8Vec, Vec as Handle,
      typenum::{U0, U136},
    };

    const WORD: usize = size_of::<usize>();
    type Two = <[u8; 2 * WORD] as AssocInlineSize>::Size;
    type Three = <[u8; 3 * WORD] as AssocInlineSize>::Size;

    fn exact<S: InlineSize>(len: usize, trim: usize) {
      let fuse = Fuse::new(usize::MAX);
      let values: Vec<_> = (0..len).map(|_| Bomb(&fuse)).collect();
      assert_eq!(values.capacity(), len);
      let base = values.as_ptr();
      let mut handle = Handle::<_, S>::try_from_shared_vec(values).ok().unwrap();
      if trim != 0 {
        handle.advance(trim);
        handle.truncate(len - 2 * trim);
      }
      prepare(&mut handle, Handle::try_share, |h| {
        assert!(h.is_unique());
        assert_eq!(h.as_slice().as_ptr(), base.wrapping_add(trim));
        assert_eq!(h.len(), len - 2 * trim);
        assert_eq!(fuse.drops(), 0);
      });
      no_requests(|| {
        let mut range = handle.clone().slice(..);
        let mut right = range.split_off(range.len() / 2);
        let left = right.split_to(right.len().min(1));
        assert_eq!(
          left.as_slice().as_ptr(),
          base.wrapping_add(trim + range.len())
        );
        drop(handle);
        drop((right, range));
        assert_eq!(fuse.drops(), 0);
        drop(left);
      });
      assert_eq!(fuse.drops(), len);
    }

    #[test]
    fn exact_vectors_and_hidden_ends_survive_refusal_and_retry() {
      exact::<Two>(1, 0);
      exact::<Two>(7, 0);
      exact::<Three>(7, 0);
      exact::<Three>(7, 1);
      exact::<U0>(7, 0);
      exact::<DefaultSize>(1, 0);
      exact::<DefaultSize>(7, 1);
      exact::<U136>(7, 1);
    }

    #[test]
    fn utf8_shares_the_original_bytes_after_retry() {
      let data = "aé中z".to_owned().into_bytes();
      let base = data.as_ptr();
      let mut text = Utf8Bytes::from_utf8(Bytes::try_from_vec(data).unwrap()).unwrap();
      prepare(&mut text, Utf8Bytes::try_share, |h| {
        assert_eq!(h.as_str(), "aé中z");
        assert_eq!(h.as_bytes().as_ptr(), base);
      });
      no_requests(|| {
        let mut sub = text.clone().slice(1..);
        assert_eq!(sub.split_to(2).as_str(), "é");
        assert_eq!(sub.split_off(3).as_str(), "z");
        assert_eq!(sub.as_bytes().as_ptr(), base.wrapping_add(3));
        assert_eq!(sub.as_str(), "中");
      });
    }

    #[test]
    fn a_zero_sized_arena_handle_supplies_the_only_header_even_at_an_odd_address() {
      let mut data = Vec::with_capacity_in(5, TlsBump::new());
      data.extend_from_slice(b"abcde");
      let base = data.as_ptr();
      assert_eq!(base.addr() & 1, 1);
      let bytes = Handle::<_, Two, _>::try_from_vec(data).unwrap();
      let mut text = Utf8Vec::from_utf8(bytes).unwrap();
      let before = TlsBump::requests();
      no_requests(|| {
        text.try_share().unwrap();
        assert_eq!(TlsBump::requests(), before + 1);
        assert_eq!(text.as_bytes().as_ptr(), base);
        let mut peer = text.slice(1..).clone();
        peer.try_share().unwrap();
        assert_eq!(peer.split_to(1).as_str(), "b");
        assert_eq!(peer.split_off(1).as_str(), "de");
        drop((text, peer));
      });
      assert_eq!(TlsBump::requests(), before + 1);
      assert_eq!(TlsBump::live_blocks(), 0);
    }

    #[test]
    fn existing_headers_and_empty_handles_need_no_reservation() {
      let book = Book::new();
      let mut data = Vec::with_capacity_in(4, book.ledger());
      data.extend([0, 1, 2, 3]);
      let base = data.as_ptr();
      let mut sized = Handle::<_, DefaultSize, _>::try_from_vec(data).unwrap();
      let mut token = Vec::with_capacity_in(2, OwnedToken::new());
      token.extend([1, 2]);
      let mut owned = Handle::<_, Two, _>::try_from_vec(token).unwrap();
      let mut zst = Handle::<()>::try_from_shared_vec(vec![(); 4]).unwrap();
      let mut empty = BytesN::<0>::try_from_vec(Vec::new()).unwrap();
      let mut spare = Bytes::try_from_vec(Vec::with_capacity(64)).unwrap();
      let before = book.requests();
      book.refuse(Some(0));
      no_requests(|| {
        sized.try_share().unwrap();
        assert_eq!(sized.as_slice().as_ptr(), base);
        assert_eq!(sized.clone().split_off(1).as_slice(), &[1, 2, 3]);
        owned.try_share().unwrap();
        assert_eq!(owned.slice(1..).as_slice(), &[2]);
        zst.try_share().unwrap();
        assert_eq!(zst.clone().split_to(2).len(), 2);
        empty.try_share().unwrap();
        assert!(empty.clone().is_empty());
        spare.try_share().unwrap();
        assert!(spare.clone().is_empty());
      });
      assert_eq!(book.requests(), before);
      drop((sized, owned));
      assert_eq!(OwnedToken::live(), 0);
      book.check();
    }

    #[cfg(target_has_atomic = "ptr")]
    #[test]
    fn large_arc_subranges_share_one_metadata_block() {
      use std::sync::Arc;

      let limit = (1usize << ((usize::BITS - 3) / 2)) - 1;
      let original: Arc<[()]> = Arc::from(vec![(); limit + 4]);
      let mut window = Handle::<()>::try_from_arc(original.clone()).unwrap();
      window.truncate(limit + 2);
      prepare(&mut window, Handle::try_share, |h| {
        assert_eq!(h.as_slice().as_ptr(), original.as_ptr());
        assert_eq!(h.len(), limit + 2);
        assert_eq!(Arc::strong_count(&original), 2);
      });
      no_requests(|| {
        let mut peer = window.clone();
        assert_eq!(peer.split_off(1).len(), limit + 1);
        assert_eq!(window.slice(limit + 1..).len(), 1);
        drop(window);
        assert_eq!(Arc::strong_count(&original), 2);
      });
      assert_eq!(Arc::strong_count(&original), 1);
    }
  }
}
