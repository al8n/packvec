//! `put` without shared ownership: every frame is copied, whatever the source's hook would hand
//! over, at the default budget and at every other one. Such a build has `alloc` or `std` on a target
//! without native pointer-width atomics, and no `extra-platforms`. CI makes one on a runner that
//! has the atomics, with `--cfg packvec_no_atomic`, which turns shared ownership off in `build.rs`.

// A build that asked for no shared ownership and got it would run none of these tests.
#[cfg(all(packvec_no_atomic, packvec_atomic))]
compile_error!("`--cfg packvec_no_atomic` left shared ownership on");

#[cfg(all(any(feature = "std", feature = "alloc"), not(packvec_atomic)))]
mod without_shared_ownership {
  use packvec::{AssocInlineSize, Buf, BufMut, BytesMut, BytesMutN, WritableSize};

  // A machine word: the budgets whose class depends on the target's width are written in words.
  const WORD: usize = size_of::<usize>();

  // What a source's hook would do if `put` asked it: hand its whole buffer over, as the hook's
  // contract allows, decline before or after moving the source, or panic.
  #[derive(Clone, Copy, Debug)]
  enum Would {
    HandOver,
    Decline,
    DeclineAfterAdvance,
    Panic,
  }

  // A source over a heap buffer whose hook does what `would` says, and counts its calls.
  struct Handing {
    frame: BytesMut,
    would: Would,
    calls: usize,
  }

  impl Buf for Handing {
    fn remaining(&self) -> usize {
      self.frame.len()
    }

    fn chunk(&self) -> &[u8] {
      &self.frame
    }

    fn advance(&mut self, cnt: usize) {
      Buf::advance(&mut self.frame, cnt)
    }

    fn __move_into(&mut self, dst: &mut BytesMut, len: usize) -> bool {
      self.calls += 1;
      match self.would {
        Would::HandOver => {
          if len != self.frame.len() {
            return false;
          }
          *dst = core::mem::take(&mut self.frame);
          true
        }
        Would::Decline => false,
        Would::DeclineAfterAdvance => {
          Buf::advance(&mut self.frame, 1);
          false
        }
        Would::Panic => panic!("the hook panics"),
      }
    }
  }

  // An empty buffer of the default budget, the two-word one, or a budget that takes frames over
  // with shared ownership, copies the frame from the source's chunk, whatever the hook would do:
  // it never asks the hook, so no row of the hook's outcomes applies, and it holds none of the
  // source's allocation.
  #[test]
  fn put_copies_without_asking_the_hook() {
    fn check<const D: usize>()
    where
      [u8; D]: AssocInlineSize,
      <[u8; D] as AssocInlineSize>::Size: WritableSize<u8>,
    {
      for would in [
        Would::HandOver,
        Would::Decline,
        Would::DeclineAfterAdvance,
        Would::Panic,
      ] {
        let frame = BytesMut::try_from_vec((0..64).collect()).unwrap();
        let ptr = frame.as_ptr();
        let mut source = Handing {
          frame,
          would,
          calls: 0,
        };
        let mut buffer = BytesMutN::<D>::new();
        buffer.put(&mut source);
        assert_eq!(source.calls, 0, "{would:?}");
        assert_eq!(source.remaining(), 0);
        assert!(buffer.iter().copied().eq(0..64));
        assert_ne!(buffer.as_ptr(), ptr);
      }
    }
    check::<{ 4 * WORD }>();
    check::<{ 2 * WORD }>();
    check::<0>();
    check::<{ 3 * WORD }>();
    check::<40>();
  }

  // Without shared ownership a split moves the rest of a heap window into a new allocation, so a
  // heap-backed source hands no frame over: `put` copies each frame and advances the source in
  // place, and taking frames one at a time costs each frame's bytes once.
  #[test]
  fn put_copies_from_a_heap_buffer_without_shared_ownership() {
    let mut source = BytesMut::with_capacity(400);
    source.put_bytes(b's', 400);
    let ptr = source.as_ptr();
    let frame = BytesMut::INLINE_CAPACITY + 10;
    for taken in 1..=400 / frame {
      let mut buffer = BytesMut::new();
      buffer.put((&mut source).take(frame));
      assert_eq!(buffer.len(), frame);
      assert!(buffer.iter().all(|&byte| byte == b's'));
      assert_eq!(source.len(), 400 - taken * frame);
      assert_eq!(source.as_ptr(), ptr.wrapping_add(taken * frame));
    }
  }
}
