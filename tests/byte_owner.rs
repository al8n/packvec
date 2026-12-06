#![cfg(any(feature = "bytemuck", feature = "zerocopy"))]

use core::error::Error;
use packvec::ByteOwnerErrorKind;

#[test]
fn byte_owner_error_kind_implements_standard_traits_without_alloc() {
  let kinds = [
    ByteOwnerErrorKind::ZeroSizedType,
    ByteOwnerErrorKind::Misaligned,
    ByteOwnerErrorKind::LengthNotMultiple,
    ByteOwnerErrorKind::HandleTooSmall,
    ByteOwnerErrorKind::LengthOverflow,
  ];
  for (i, &kind) in kinds.iter().enumerate() {
    assert!(!format!("{kind:?}").is_empty());
    assert!(!kind.to_string().is_empty());
    assert!(kind.source().is_none());
    for (j, &other) in kinds.iter().enumerate() {
      assert_eq!(kind == other, i == j);
    }
  }
}

#[cfg(any(feature = "std", feature = "alloc"))]
mod with_alloc {
  #[cfg(packvec_atomic)]
  use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
  use core::{cell::Cell, error::Error, fmt, ptr};
  use packvec::{AssocInlineSize, ByteOwnerError, ByteOwnerErrorKind, LocalVec, LocalVecN};
  #[cfg(packvec_atomic)]
  use packvec::{Vec as PackVec, VecN as PackVecN};
  use std::rc::Rc;
  #[cfg(packvec_atomic)]
  use std::sync::Arc;

  const WORD: usize = size_of::<usize>();

  #[repr(C, align(8))]
  struct AlignedPacket {
    bytes: [u8; 32],
  }

  impl AlignedPacket {
    fn sample_u32() -> Self {
      let mut bytes = [0u8; 32];
      for (idx, chunk) in bytes.chunks_exact_mut(4).enumerate() {
        chunk.copy_from_slice(&(0x1020_3040u32 + idx as u32).to_ne_bytes());
      }
      Self { bytes }
    }

    fn sample_f32() -> Self {
      let mut bytes = [0u8; 32];
      for (idx, chunk) in bytes.chunks_exact_mut(4).enumerate() {
        let val = (idx as f32) * 1.25 - 3.5;
        chunk.copy_from_slice(&val.to_ne_bytes());
      }
      Self { bytes }
    }
  }

  #[cfg(packvec_atomic)]
  struct SendByteOwner {
    packet: AlignedPacket,
    offset: usize,
    len: usize,
    _not_sync: Cell<u8>,
    projected: AtomicBool,
    projected_addr: Arc<AtomicUsize>,
    dropped_addr: Arc<AtomicUsize>,
    drops: Arc<AtomicUsize>,
  }

  #[cfg(packvec_atomic)]
  impl SendByteOwner {
    fn new(
      packet: AlignedPacket,
      offset: usize,
      len: usize,
      projected_addr: &Arc<AtomicUsize>,
      dropped_addr: &Arc<AtomicUsize>,
      drops: &Arc<AtomicUsize>,
    ) -> Self {
      Self {
        packet,
        offset,
        len,
        _not_sync: Cell::new(0),
        projected: AtomicBool::new(false),
        projected_addr: Arc::clone(projected_addr),
        dropped_addr: Arc::clone(dropped_addr),
        drops: Arc::clone(drops),
      }
    }
  }

  #[cfg(packvec_atomic)]
  impl AsRef<[u8]> for SendByteOwner {
    fn as_ref(&self) -> &[u8] {
      assert!(!self.projected.swap(true, Ordering::SeqCst));
      self
        .projected_addr
        .store(ptr::from_ref(self).addr(), Ordering::SeqCst);
      &self.packet.bytes[self.offset..self.offset + self.len]
    }
  }

  #[cfg(packvec_atomic)]
  impl Drop for SendByteOwner {
    fn drop(&mut self) {
      self
        .dropped_addr
        .store(ptr::from_ref(self).addr(), Ordering::SeqCst);
      self.drops.fetch_add(1, Ordering::SeqCst);
    }
  }

  struct LocalByteOwner {
    packet: AlignedPacket,
    offset: usize,
    len: usize,
    projected: Cell<bool>,
    projected_addr: Rc<Cell<Option<usize>>>,
    dropped_addr: Rc<Cell<Option<usize>>>,
    drops: Rc<Cell<usize>>,
  }

  impl LocalByteOwner {
    fn new(
      packet: AlignedPacket,
      offset: usize,
      len: usize,
      projected_addr: &Rc<Cell<Option<usize>>>,
      dropped_addr: &Rc<Cell<Option<usize>>>,
      drops: &Rc<Cell<usize>>,
    ) -> Self {
      Self {
        packet,
        offset,
        len,
        projected: Cell::new(false),
        projected_addr: Rc::clone(projected_addr),
        dropped_addr: Rc::clone(dropped_addr),
        drops: Rc::clone(drops),
      }
    }
  }

  impl AsRef<[u8]> for LocalByteOwner {
    fn as_ref(&self) -> &[u8] {
      assert!(!self.projected.replace(true));
      self.projected_addr.set(Some(ptr::from_ref(self).addr()));
      &self.packet.bytes[self.offset..self.offset + self.len]
    }
  }

  impl Drop for LocalByteOwner {
    fn drop(&mut self) {
      self.dropped_addr.set(Some(ptr::from_ref(self).addr()));
      self.drops.set(self.drops.get() + 1);
    }
  }

  struct NonDebugLocalBytes {
    packet: AlignedPacket,
    len: usize,
  }

  impl AsRef<[u8]> for NonDebugLocalBytes {
    fn as_ref(&self) -> &[u8] {
      &self.packet.bytes[..self.len]
    }
  }

  #[allow(dead_code)]
  fn assert_error_traits<E: fmt::Debug + fmt::Display + Error>(err: &E) {
    assert!(!format!("{err:?}").is_empty());
    assert!(!err.to_string().is_empty());
  }

  #[test]
  fn byte_owner_error_supports_non_debug_owners_and_accessors() {
    let make = || NonDebugLocalBytes {
      packet: AlignedPacket::sample_u32(),
      len: 7,
    };

    #[cfg(feature = "bytemuck")]
    {
      let err: ByteOwnerError<NonDebugLocalBytes> =
        LocalVec::<u32>::try_from_bytemuck_owner(make())
          .err()
          .unwrap();
      assert_eq!(err.kind(), ByteOwnerErrorKind::LengthNotMultiple);
      assert_eq!(err.owner().as_ref().len(), 7);
      assert_error_traits(&err);
      assert_error_traits(&err.kind());
      assert!(err.source().is_none());
      let dbg = format!("{err:?}");
      assert!(dbg.contains("ByteOwnerError"));
      assert!(dbg.contains("LengthNotMultiple"));
      let owner = err.into_owner();
      assert_eq!(owner.as_ref().len(), 7);
    }

    #[cfg(feature = "zerocopy")]
    {
      let err: ByteOwnerError<NonDebugLocalBytes> =
        LocalVec::<u32>::try_from_zerocopy_owner(make())
          .err()
          .unwrap();
      assert_eq!(err.kind(), ByteOwnerErrorKind::LengthNotMultiple);
      assert_error_traits(&err);
      assert_eq!(err.into_owner().as_ref().len(), 7);
    }
  }

  #[cfg(feature = "bytemuck")]
  mod bytemuck_tests {
    use super::*;

    fn assert_local_bytemuck_budget<const BYTES: usize>()
    where
      [u8; BYTES]: AssocInlineSize,
    {
      let projected_addr = Rc::new(Cell::new(None));
      let dropped_addr = Rc::new(Cell::new(None));
      let drops = Rc::new(Cell::new(0));

      let owner = LocalByteOwner::new(
        AlignedPacket::sample_f32(),
        0,
        24,
        &projected_addr,
        &dropped_addr,
        &drops,
      );
      let vec = LocalVecN::<f32, BYTES>::try_from_bytemuck_owner(owner).unwrap();
      assert_eq!(vec.len(), 6);
      assert_eq!(vec.as_slice()[0], -3.5);
      assert_eq!(vec.as_slice()[5], 2.75);

      let mut sub = vec.slice(1..5);
      drop(vec);
      assert_eq!(drops.get(), 0);
      sub.advance(1);
      sub.truncate(2);
      assert_eq!(sub.as_slice(), &[-1.0, 0.25]);
      let sub = sub.try_into_original_rc().err().unwrap();
      drop(sub);
      assert_eq!(drops.get(), 1);
      assert_eq!(projected_addr.get(), dropped_addr.get());
    }

    #[test]
    fn local_vec_bytemuck_owner_across_budgets_and_error_cases() {
      assert_local_bytemuck_budget::<{ 3 * WORD }>();
      assert_local_bytemuck_budget::<0>();
      assert_local_bytemuck_budget::<40>();
      assert_local_bytemuck_budget::<8192>();

      // HandleTooSmall rejects before calling as_ref.
      let projected_addr = Rc::new(Cell::new(None));
      let dropped_addr = Rc::new(Cell::new(None));
      let drops = Rc::new(Cell::new(0));
      let err = LocalVecN::<u32, 8>::try_from_bytemuck_owner(LocalByteOwner::new(
        AlignedPacket::sample_u32(),
        0,
        16,
        &projected_addr,
        &dropped_addr,
        &drops,
      ))
      .err()
      .unwrap();
      assert_eq!(err.kind(), ByteOwnerErrorKind::HandleTooSmall);
      assert!(!err.owner().projected.get());
      drop(err);
      assert_eq!(drops.get(), 1);

      // ZeroSizedType rejects () without leaking the owner.
      let drops = Rc::new(Cell::new(0));
      let err = LocalVec::<()>::try_from_bytemuck_owner(LocalByteOwner::new(
        AlignedPacket::sample_u32(),
        0,
        16,
        &projected_addr,
        &dropped_addr,
        &drops,
      ))
      .err()
      .unwrap();
      assert_eq!(err.kind(), ByteOwnerErrorKind::ZeroSizedType);
      drop(err);
      assert_eq!(drops.get(), 1);

      // Misaligned non-empty and empty slices both report Misaligned.
      for len in [16usize, 0usize] {
        let projected_addr = Rc::new(Cell::new(None));
        let dropped_addr = Rc::new(Cell::new(None));
        let drops = Rc::new(Cell::new(0));
        let err = LocalVec::<u32>::try_from_bytemuck_owner(LocalByteOwner::new(
          AlignedPacket::sample_u32(),
          1,
          len,
          &projected_addr,
          &dropped_addr,
          &drops,
        ))
        .err()
        .unwrap();
        assert_eq!(err.kind(), ByteOwnerErrorKind::Misaligned);
        assert!(projected_addr.get().is_some());
        let recovered = err.into_owner();
        assert_eq!(drops.get(), 0);
        drop(recovered);
        assert_eq!(drops.get(), 1);
        assert!(dropped_addr.get().is_some());
      }

      #[cfg(target_pointer_width = "64")]
      {
        let two_word_small = LocalVecN::<u32, 16>::try_from_bytemuck_owner(LocalByteOwner::new(
          AlignedPacket::sample_u32(),
          0,
          16,
          &projected_addr,
          &dropped_addr,
          &drops,
        ))
        .err()
        .unwrap();
        assert_eq!(two_word_small.kind(), ByteOwnerErrorKind::HandleTooSmall);
        assert!(!two_word_small.owner().projected.get());
      }

      // LengthNotMultiple returns untouched owner when trailing bytes remain.
      let drops = Rc::new(Cell::new(0));
      let err = LocalVec::<u64>::try_from_bytemuck_owner(LocalByteOwner::new(
        AlignedPacket::sample_u32(),
        0,
        12,
        &projected_addr,
        &dropped_addr,
        &drops,
      ))
      .err()
      .unwrap();
      assert_eq!(err.kind(), ByteOwnerErrorKind::LengthNotMultiple);
      drop(err);
      assert_eq!(drops.get(), 1);

      // Aligned empty slice keeps the owner alive until the last handle drops.
      let drops = Rc::new(Cell::new(0));
      let empty = LocalVec::<u64>::try_from_bytemuck_owner(LocalByteOwner::new(
        AlignedPacket::sample_u32(),
        0,
        0,
        &projected_addr,
        &dropped_addr,
        &drops,
      ))
      .unwrap();
      assert!(empty.is_empty());
      let peer = empty.clone();
      drop(empty);
      assert_eq!(drops.get(), 0);
      drop(peer);
      assert_eq!(drops.get(), 1);
    }

    #[cfg(packvec_atomic)]
    #[test]
    fn shared_vec_bytemuck_owner_across_budgets_and_error_cases() {
      fn check_budget<const BYTES: usize>()
      where
        [u8; BYTES]: AssocInlineSize,
      {
        let projected_addr = Arc::new(AtomicUsize::new(0));
        let dropped_addr = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let vec = PackVecN::<u32, BYTES>::try_from_bytemuck_owner(SendByteOwner::new(
          AlignedPacket::sample_u32(),
          0,
          24,
          &projected_addr,
          &dropped_addr,
          &drops,
        ))
        .unwrap();
        assert!(!vec.is_unique());
        assert_eq!(vec.len(), 6);
        assert_eq!(vec.as_slice()[0], 0x1020_3040);
        assert_eq!(vec.as_slice()[5], 0x1020_3045);

        let sub = vec.slice(2..5);
        let mut cloned = sub.clone();
        cloned.advance(1);
        assert_eq!(cloned.as_slice(), &[0x1020_3043, 0x1020_3044]);
        assert!(vec.try_into_mut().is_err());
        assert_eq!(
          sub.clone().into_vec(),
          [0x1020_3042, 0x1020_3043, 0x1020_3044]
        );
        drop(sub);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        drop(cloned);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert_eq!(
          projected_addr.load(Ordering::SeqCst),
          dropped_addr.load(Ordering::SeqCst)
        );
      }

      check_budget::<{ 3 * WORD }>();
      check_budget::<0>();
      check_budget::<40>();
      check_budget::<8192>();

      let projected_addr = Arc::new(AtomicUsize::new(0));
      let dropped_addr = Arc::new(AtomicUsize::new(0));
      let drops = Arc::new(AtomicUsize::new(0));

      let small = PackVecN::<u32, 8>::try_from_bytemuck_owner(SendByteOwner::new(
        AlignedPacket::sample_u32(),
        0,
        16,
        &projected_addr,
        &dropped_addr,
        &drops,
      ))
      .err()
      .unwrap();
      assert_eq!(small.kind(), ByteOwnerErrorKind::HandleTooSmall);
      assert!(!small.owner().projected.load(Ordering::SeqCst));
      drop(small);

      let zst = PackVec::<()>::try_from_bytemuck_owner(SendByteOwner::new(
        AlignedPacket::sample_u32(),
        0,
        16,
        &projected_addr,
        &dropped_addr,
        &drops,
      ))
      .err()
      .unwrap();
      assert_eq!(zst.kind(), ByteOwnerErrorKind::ZeroSizedType);
      drop(zst);

      let misaligned = PackVec::<u32>::try_from_bytemuck_owner(SendByteOwner::new(
        AlignedPacket::sample_u32(),
        1,
        16,
        &projected_addr,
        &dropped_addr,
        &drops,
      ))
      .err()
      .unwrap();
      assert_eq!(misaligned.kind(), ByteOwnerErrorKind::Misaligned);
      drop(misaligned);

      let slop = PackVec::<u64>::try_from_bytemuck_owner(SendByteOwner::new(
        AlignedPacket::sample_u32(),
        0,
        12,
        &projected_addr,
        &dropped_addr,
        &drops,
      ))
      .err()
      .unwrap();
      assert_eq!(slop.kind(), ByteOwnerErrorKind::LengthNotMultiple);
      drop(slop);

      assert_eq!(drops.load(Ordering::SeqCst), 4);
    }
  }

  #[cfg(feature = "zerocopy")]
  mod zerocopy_tests {
    use super::*;
    use zerocopy::byteorder::{BE, F32, LE, U64};

    fn assert_local_zerocopy_budget<const BYTES: usize>()
    where
      [u8; BYTES]: AssocInlineSize,
    {
      let projected_addr = Rc::new(Cell::new(None));
      let dropped_addr = Rc::new(Cell::new(None));
      let drops = Rc::new(Cell::new(0));
      let owner = LocalByteOwner::new(
        AlignedPacket::sample_f32(),
        0,
        16,
        &projected_addr,
        &dropped_addr,
        &drops,
      );
      let native = LocalVecN::<f32, BYTES>::try_from_zerocopy_owner(owner).unwrap();
      assert_eq!(native.as_slice(), &[-3.5, -2.25, -1.0, 0.25]);
      drop(native);
      assert_eq!(drops.get(), 1);
      assert_eq!(projected_addr.get(), dropped_addr.get());
    }

    #[test]
    fn local_vec_zerocopy_owner_supports_aligned_unaligned_byteorder_and_rejects_zst() {
      assert_local_zerocopy_budget::<{ 3 * WORD }>();
      assert_local_zerocopy_budget::<0>();
      assert_local_zerocopy_budget::<40>();
      assert_local_zerocopy_budget::<8192>();

      let projected_addr = Rc::new(Cell::new(None));
      let dropped_addr = Rc::new(Cell::new(None));
      let drops = Rc::new(Cell::new(0));

      // Zero-sized types must compile and return ZeroSizedType at runtime.
      let zst = LocalVec::<()>::try_from_zerocopy_owner(LocalByteOwner::new(
        AlignedPacket::sample_u32(),
        0,
        8,
        &projected_addr,
        &dropped_addr,
        &drops,
      ))
      .err()
      .unwrap();
      assert_eq!(zst.kind(), ByteOwnerErrorKind::ZeroSizedType);
      drop(zst);
      assert_eq!(drops.get(), 1);

      // HandleTooSmall rejects before calling as_ref.
      let small = LocalVecN::<F32<LE>, 8>::try_from_zerocopy_owner(LocalByteOwner::new(
        AlignedPacket::sample_u32(),
        1,
        8,
        &Rc::new(Cell::new(None)),
        &Rc::new(Cell::new(None)),
        &drops,
      ))
      .err()
      .unwrap();
      assert_eq!(small.kind(), ByteOwnerErrorKind::HandleTooSmall);
      assert!(!small.owner().projected.get());
      drop(small);

      // Unaligned byte offsets succeed for zerocopy::byteorder unaligned types.
      let mut raw = [0u8; 25];
      raw[1..5].copy_from_slice(&1.5f32.to_le_bytes());
      raw[5..9].copy_from_slice(&(-7.25f32).to_le_bytes());
      let mut packet = AlignedPacket { bytes: [0u8; 32] };
      packet.bytes[..25].copy_from_slice(&raw);

      let owner = LocalByteOwner::new(packet, 1, 8, &projected_addr, &dropped_addr, &drops);
      let floats = LocalVec::<F32<LE>>::try_from_zerocopy_owner(owner).unwrap();
      assert_eq!(floats.len(), 2);
      assert_eq!(floats.as_slice()[0].get(), 1.5);
      assert_eq!(floats.as_slice()[1].get(), -7.25);
      let cloned = floats.clone();
      drop(floats);
      drop(cloned);
      assert_eq!(projected_addr.get(), dropped_addr.get());

      // Aligned native u64 failure modes: misaligned empty & length slop.
      let empty_bad_align = LocalVec::<u64>::try_from_zerocopy_owner(LocalByteOwner::new(
        AlignedPacket::sample_u32(),
        1,
        0,
        &projected_addr,
        &dropped_addr,
        &drops,
      ))
      .err()
      .unwrap();
      assert_eq!(empty_bad_align.kind(), ByteOwnerErrorKind::Misaligned);

      let bad_len = LocalVec::<U64<BE>>::try_from_zerocopy_owner(LocalByteOwner::new(
        AlignedPacket::sample_u32(),
        1,
        10,
        &projected_addr,
        &dropped_addr,
        &drops,
      ))
      .err()
      .unwrap();
      assert_eq!(bad_len.kind(), ByteOwnerErrorKind::LengthNotMultiple);
    }

    #[cfg(packvec_atomic)]
    #[test]
    fn shared_vec_zerocopy_owner_supports_primitives_and_byteorder_across_threads() {
      let projected_addr = Arc::new(AtomicUsize::new(0));
      let dropped_addr = Arc::new(AtomicUsize::new(0));
      let drops = Arc::new(AtomicUsize::new(0));

      // ZST check on Vec too.
      let zst = PackVec::<()>::try_from_zerocopy_owner(SendByteOwner::new(
        AlignedPacket::sample_u32(),
        0,
        16,
        &projected_addr,
        &dropped_addr,
        &drops,
      ))
      .err()
      .unwrap();
      assert_eq!(zst.kind(), ByteOwnerErrorKind::ZeroSizedType);
      drop(zst);
      assert_eq!(drops.load(Ordering::SeqCst), 1);

      let mut packet = AlignedPacket { bytes: [0u8; 32] };
      packet.bytes[1..9].copy_from_slice(&0x0102_0304_0506_0708u64.to_be_bytes());
      packet.bytes[9..17].copy_from_slice(&0x1122_3344_5566_7788u64.to_be_bytes());

      let words = PackVec::<U64<BE>>::try_from_zerocopy_owner(SendByteOwner::new(
        packet,
        1,
        16,
        &projected_addr,
        &dropped_addr,
        &drops,
      ))
      .unwrap();
      assert!(!words.is_unique());
      assert_eq!(words.len(), 2);
      assert_eq!(words.as_slice()[0].get(), 0x0102_0304_0506_0708);
      assert_eq!(words.as_slice()[1].get(), 0x1122_3344_5566_7788);

      #[cfg(feature = "std")]
      std::thread::scope(|scope| {
        let tail = words.slice(1..);
        let handle = scope.spawn(move || {
          assert_eq!(tail.as_slice()[0].get(), 0x1122_3344_5566_7788);
          drop(tail);
        });
        handle.join().unwrap();
      });

      drop(words);
      assert_eq!(drops.load(Ordering::SeqCst), 2);
      assert_eq!(
        projected_addr.load(Ordering::SeqCst),
        dropped_addr.load(Ordering::SeqCst)
      );

      // Wide native f32 slice + error cases.
      let native = PackVecN::<f32, 8192>::try_from_zerocopy_owner(SendByteOwner::new(
        AlignedPacket::sample_f32(),
        0,
        16,
        &projected_addr,
        &dropped_addr,
        &drops,
      ))
      .unwrap();
      assert_eq!(native.as_slice(), &[-3.5, -2.25, -1.0, 0.25]);
      drop(native);
      assert_eq!(drops.load(Ordering::SeqCst), 3);

      let misaligned = PackVecN::<f32, { 3 * WORD }>::try_from_zerocopy_owner(SendByteOwner::new(
        AlignedPacket::sample_f32(),
        1,
        8,
        &projected_addr,
        &dropped_addr,
        &drops,
      ))
      .err()
      .unwrap();
      assert_eq!(misaligned.kind(), ByteOwnerErrorKind::Misaligned);
    }
  }

  #[cfg(feature = "std")]
  #[test]
  fn byte_owner_unwinds_cleanly_on_panicking_projection_and_drop() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    struct PanicsAsRef {
      projected_addr: Rc<Cell<Option<usize>>>,
      dropped_addr: Rc<Cell<Option<usize>>>,
      drops: Rc<Cell<usize>>,
    }
    impl AsRef<[u8]> for PanicsAsRef {
      fn as_ref(&self) -> &[u8] {
        self.projected_addr.set(Some(ptr::from_ref(self).addr()));
        panic!("intentional byte owner projection panic");
      }
    }
    impl Drop for PanicsAsRef {
      fn drop(&mut self) {
        self.dropped_addr.set(Some(ptr::from_ref(self).addr()));
        self.drops.set(self.drops.get() + 1);
      }
    }

    struct PanicsOnDrop {
      packet: AlignedPacket,
      projected_addr: Rc<Cell<Option<usize>>>,
      dropped_addr: Rc<Cell<Option<usize>>>,
      drops: Rc<Cell<usize>>,
    }
    impl AsRef<[u8]> for PanicsOnDrop {
      fn as_ref(&self) -> &[u8] {
        self.projected_addr.set(Some(ptr::from_ref(self).addr()));
        &self.packet.bytes[..8]
      }
    }
    impl Drop for PanicsOnDrop {
      fn drop(&mut self) {
        self.dropped_addr.set(Some(ptr::from_ref(self).addr()));
        self.drops.set(self.drops.get() + 1);
        panic!("intentional byte owner drop panic");
      }
    }

    #[cfg(feature = "bytemuck")]
    {
      let projected_addr = Rc::new(Cell::new(None));
      let dropped_addr = Rc::new(Cell::new(None));
      let drops = Rc::new(Cell::new(0));
      let owner = PanicsAsRef {
        projected_addr: Rc::clone(&projected_addr),
        dropped_addr: Rc::clone(&dropped_addr),
        drops: Rc::clone(&drops),
      };
      assert!(
        catch_unwind(AssertUnwindSafe(|| {
          LocalVec::<u32>::try_from_bytemuck_owner(owner)
        }))
        .is_err()
      );
      assert_eq!(drops.get(), 1);
      assert_eq!(projected_addr.get(), dropped_addr.get());

      let projected_addr = Rc::new(Cell::new(None));
      let dropped_addr = Rc::new(Cell::new(None));
      let drops = Rc::new(Cell::new(0));
      let handle = LocalVec::<u32>::try_from_bytemuck_owner(PanicsOnDrop {
        packet: AlignedPacket::sample_u32(),
        projected_addr: Rc::clone(&projected_addr),
        dropped_addr: Rc::clone(&dropped_addr),
        drops: Rc::clone(&drops),
      })
      .unwrap();
      let sub = handle.slice(1..);
      drop(handle);
      assert_eq!(drops.get(), 0);
      assert!(catch_unwind(AssertUnwindSafe(move || drop(sub))).is_err());
      assert_eq!(drops.get(), 1);
      assert_eq!(projected_addr.get(), dropped_addr.get());
    }

    #[cfg(feature = "zerocopy")]
    {
      let projected_addr = Rc::new(Cell::new(None));
      let dropped_addr = Rc::new(Cell::new(None));
      let drops = Rc::new(Cell::new(0));
      let owner = PanicsAsRef {
        projected_addr: Rc::clone(&projected_addr),
        dropped_addr: Rc::clone(&dropped_addr),
        drops: Rc::clone(&drops),
      };
      assert!(
        catch_unwind(AssertUnwindSafe(|| {
          LocalVec::<u32>::try_from_zerocopy_owner(owner)
        }))
        .is_err()
      );
      assert_eq!(drops.get(), 1);
      assert_eq!(projected_addr.get(), dropped_addr.get());

      let projected_addr = Rc::new(Cell::new(None));
      let dropped_addr = Rc::new(Cell::new(None));
      let drops = Rc::new(Cell::new(0));
      let handle = LocalVec::<u32>::try_from_zerocopy_owner(PanicsOnDrop {
        packet: AlignedPacket::sample_u32(),
        projected_addr: Rc::clone(&projected_addr),
        dropped_addr: Rc::clone(&dropped_addr),
        drops: Rc::clone(&drops),
      })
      .unwrap();
      let sub = handle.slice(1..);
      drop(handle);
      assert_eq!(drops.get(), 0);
      assert!(catch_unwind(AssertUnwindSafe(move || drop(sub))).is_err());
      assert_eq!(drops.get(), 1);
      assert_eq!(projected_addr.get(), dropped_addr.get());
    }
  }
}
