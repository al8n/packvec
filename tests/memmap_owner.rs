#![cfg(all(feature = "std", any(unix, windows), not(miri)))]

use core::{
  cell::Cell,
  sync::atomic::{AtomicUsize, Ordering},
};
use memmap2::Mmap;
#[cfg(any(feature = "bytemuck", feature = "zerocopy"))]
use packvec::ByteOwnerErrorKind;
#[cfg(packvec_atomic)]
use packvec::Bytes;
use packvec::LocalVec;
#[cfg(all(packvec_atomic, any(feature = "bytemuck", feature = "zerocopy")))]
use packvec::Vec as PackVec;
#[cfg(packvec_atomic)]
use std::sync::Arc;
use std::{
  fs::{self, File, OpenOptions},
  io::Write,
  path::{Path, PathBuf},
  rc::Rc,
};

struct TempFile {
  path: PathBuf,
}

impl TempFile {
  fn new(name: &str, bytes: &[u8]) -> Self {
    static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let mut path = std::env::temp_dir();
    path.push(format!("packvec-{name}-{}-{id}.bin", std::process::id()));
    let mut file = OpenOptions::new()
      .create(true)
      .truncate(true)
      .read(true)
      .write(true)
      .open(&path)
      .expect("create temporary file for memmap2 owner test");
    file
      .write_all(bytes)
      .expect("write temporary payload for memmap2 owner test");
    file.flush().expect("flush temporary payload");
    Self { path }
  }

  fn map_readonly(&self) -> Mmap {
    let file = File::open(&self.path).expect("reopen temporary file");
    // SAFETY: Each test creates a dedicated temp file, does not resize or
    // modify it after mapping, and drops all handles before unlinking.
    unsafe { Mmap::map(&file) }.expect("map temporary file")
  }

  fn path(&self) -> &Path {
    &self.path
  }
}

impl Drop for TempFile {
  fn drop(&mut self) {
    let _ = fs::remove_file(&self.path);
  }
}

#[cfg(packvec_atomic)]
struct TrackedMmap {
  mmap: Mmap,
  drops: Arc<AtomicUsize>,
}

#[cfg(packvec_atomic)]
impl AsRef<[u8]> for TrackedMmap {
  fn as_ref(&self) -> &[u8] {
    &self.mmap
  }
}

#[cfg(packvec_atomic)]
impl Drop for TrackedMmap {
  fn drop(&mut self) {
    self.drops.fetch_add(1, Ordering::SeqCst);
  }
}

struct LocalMapped {
  mmap: Rc<Mmap>,
  drops: Rc<Cell<usize>>,
}

impl AsRef<[u8]> for LocalMapped {
  fn as_ref(&self) -> &[u8] {
    &self.mmap
  }
}

impl Drop for LocalMapped {
  fn drop(&mut self) {
    self.drops.set(self.drops.get() + 1);
  }
}

#[cfg(any(feature = "bytemuck", feature = "zerocopy"))]
struct OffsetMmap {
  mmap: Mmap,
  start: usize,
  end: usize,
}

#[cfg(any(feature = "bytemuck", feature = "zerocopy"))]
impl AsRef<[u8]> for OffsetMmap {
  fn as_ref(&self) -> &[u8] {
    &self.mmap[self.start..self.end]
  }
}

#[cfg(packvec_atomic)]
#[test]
fn bytes_from_owner_keeps_mmap_alive_across_slices_clones_and_threads() {
  let payload: Vec<u8> = (0..16_384).map(|i| (i % 251) as u8).collect();
  let temp = TempFile::new("bytes-direct", &payload);

  // Direct Mmap ownership.
  let direct = Bytes::from_owner(temp.map_readonly());
  assert!(!direct.is_unique());
  assert_eq!(direct.len(), payload.len());
  let head = direct.slice(..4096);
  let mut tail = direct.slice(4096..);
  let split = tail.split_off(8192);
  drop(direct);
  assert_eq!(head.as_slice(), &payload[..4096]);
  assert_eq!(tail.as_slice(), &payload[4096..12_288]);
  assert_eq!(split.as_slice(), &payload[12_288..]);
  drop((head, tail, split));

  // Tracked mapping lifetime across arbitrary drop orders and worker threads.
  let drops = Arc::new(AtomicUsize::new(0));
  let tracked = TrackedMmap {
    mmap: temp.map_readonly(),
    drops: Arc::clone(&drops),
  };
  let mapped_ptr = tracked.mmap.as_ptr();
  let owner = Bytes::from_owner(tracked);
  assert_eq!(owner.as_slice().as_ptr(), mapped_ptr);
  assert!(!owner.is_unique());

  let left = owner.slice(128..4224);
  let right = owner.slice(8192..16_000);
  // An empty range holds no storage, as `bytes::Bytes::slice` returns, so it keeps nothing alive.
  let empty = right.slice(right.len()..);
  assert!(empty.is_empty());
  // An advanced window keeps its owner, as `bytes::Bytes::advance` does.
  let mut drained = right.slice(..16);
  drained.advance(16);
  let owner = owner.try_into_mut().err().unwrap();
  drop(owner);
  assert_eq!(drops.load(Ordering::SeqCst), 0);

  let expected = payload.as_slice();
  std::thread::scope(|scope| {
    let t = scope.spawn(move || {
      assert_eq!(right.as_slice(), &expected[8192..16_000]);
      drop(right);
    });
    assert_eq!(left.as_slice(), &expected[128..4224]);
    drop(left);
    t.join().unwrap();
  });

  // Only the drained window remains, still keeping the mapping alive.
  assert_eq!(drops.load(Ordering::SeqCst), 0);
  assert_eq!(drained.len(), 0);
  drained.clear();
  assert_eq!(drops.load(Ordering::SeqCst), 1);
  drop((drained, empty));
  assert!(fs::remove_file(temp.path()).is_ok());
}

#[test]
fn local_vec_from_owner_keeps_rc_wrapped_mmap_alive_until_last_drop() {
  let payload: Vec<u8> = (0..12_288).map(|i| ((i * 7) % 253) as u8).collect();
  let temp = TempFile::new("local-rc", &payload);

  // Direct !Send owner wrapping Rc<Mmap>.
  let rc_mmap = Rc::new(temp.map_readonly());
  let weak_mmap = Rc::downgrade(&rc_mmap);
  let mapped_ptr = rc_mmap.as_ptr();
  let drops = Rc::new(Cell::new(0));

  let whole = LocalVec::from_owner(LocalMapped {
    mmap: rc_mmap,
    drops: Rc::clone(&drops),
  });
  assert_eq!(whole.as_slice().as_ptr(), mapped_ptr);
  assert_eq!(weak_mmap.strong_count(), 1);

  let mut middle = whole.slice(1000..9000);
  let tail = whole.slice(9000..);
  drop(whole);
  middle.advance(500);
  middle.truncate(1500);
  assert_eq!(middle.as_slice(), &payload[1500..3000]);
  assert_eq!(tail.as_slice(), &payload[9000..]);
  assert_eq!(drops.get(), 0);
  assert_eq!(weak_mmap.strong_count(), 1);

  let tail = tail.try_into_original_rc().err().unwrap();
  drop(middle);
  assert_eq!(drops.get(), 0);
  assert_eq!(weak_mmap.strong_count(), 1);
  drop(tail);
  assert_eq!(drops.get(), 1);
  assert!(weak_mmap.upgrade().is_none());

  // Direct Mmap ownership on LocalVec as well.
  let direct = LocalVec::from_owner(temp.map_readonly());
  assert_eq!(direct.as_slice(), &payload);
  drop(direct);
  assert!(fs::remove_file(temp.path()).is_ok());
}

#[cfg(feature = "bytemuck")]
mod bytemuck_mmap_tests {
  use super::*;

  #[test]
  fn mmap_typed_vec_and_local_vec_via_bytemuck() {
    let floats_expected: Vec<f32> = (0..1024).map(|i| (i as f32) * 0.5 - 100.25).collect();
    let mut f32_bytes = Vec::with_capacity(floats_expected.len() * 4);
    for &val in &floats_expected {
      f32_bytes.extend_from_slice(&val.to_ne_bytes());
    }
    let f32_temp = TempFile::new("bytemuck-f32", &f32_bytes);

    #[cfg(packvec_atomic)]
    {
      let mmap = f32_temp.map_readonly();
      let map_ptr = mmap.as_ptr();
      let shared = PackVec::<f32>::try_from_bytemuck_owner(mmap).unwrap();
      assert!(!shared.is_unique());
      assert_eq!(shared.as_slice().as_ptr().cast::<u8>(), map_ptr);
      assert_eq!(shared.as_slice(), &floats_expected);
      let slice = shared.slice(100..200);
      drop(shared);
      assert_eq!(slice.as_slice(), &floats_expected[100..200]);
      drop(slice);

      let bad_offset = PackVec::<f32>::try_from_bytemuck_owner(OffsetMmap {
        mmap: f32_temp.map_readonly(),
        start: 1,
        end: f32_bytes.len() - 3,
      })
      .err()
      .unwrap();
      assert_eq!(bad_offset.kind(), ByteOwnerErrorKind::Misaligned);
      drop(bad_offset);
    }

    let drops = Rc::new(Cell::new(0));
    let local = LocalVec::<f32>::try_from_bytemuck_owner(LocalMapped {
      mmap: Rc::new(f32_temp.map_readonly()),
      drops: Rc::clone(&drops),
    })
    .unwrap();
    assert_eq!(local.as_slice(), &floats_expected);
    drop(local);
    assert_eq!(drops.get(), 1);

    let local_bad_offset = LocalVec::<f32>::try_from_bytemuck_owner(OffsetMmap {
      mmap: f32_temp.map_readonly(),
      start: 1,
      end: f32_bytes.len() - 3,
    })
    .err()
    .unwrap();
    assert_eq!(local_bad_offset.kind(), ByteOwnerErrorKind::Misaligned);
    drop(local_bad_offset);
    assert!(fs::remove_file(f32_temp.path()).is_ok());

    let u64_expected: Vec<u64> = (0..512).map(|i| 0x0102_0304_0506_0000u64 + i).collect();
    let mut u64_bytes = Vec::with_capacity(u64_expected.len() * 8);
    for &val in &u64_expected {
      u64_bytes.extend_from_slice(&val.to_ne_bytes());
    }
    let u64_temp = TempFile::new("bytemuck-u64", &u64_bytes);

    #[cfg(packvec_atomic)]
    {
      let shared = PackVec::<u64>::try_from_bytemuck_owner(u64_temp.map_readonly()).unwrap();
      assert_eq!(shared.as_slice(), &u64_expected);
      drop(shared);
    }

    let local_u64 = LocalVec::<u64>::try_from_bytemuck_owner(LocalMapped {
      mmap: Rc::new(u64_temp.map_readonly()),
      drops: Rc::clone(&drops),
    })
    .unwrap();
    assert_eq!(local_u64.as_slice(), &u64_expected);
    drop(local_u64);
    assert_eq!(drops.get(), 2);
    assert!(fs::remove_file(u64_temp.path()).is_ok());
  }
}

#[cfg(feature = "zerocopy")]
mod zerocopy_mmap_tests {
  use super::*;
  use zerocopy::byteorder::{BE, F32, LE, U64};

  #[test]
  fn mmap_typed_vec_and_local_vec_via_zerocopy_and_byteorder() {
    let floats_expected: Vec<f32> = (0..512).map(|i| (i as f32) * 0.25 - 12.5).collect();
    let mut payload = Vec::with_capacity(1 + floats_expected.len() * 4);
    let mut aligned_f32 = Vec::with_capacity(floats_expected.len() * 4);
    payload.push(0xAA);
    for &val in &floats_expected {
      let le = val.to_le_bytes();
      payload.extend_from_slice(&le);
      aligned_f32.extend_from_slice(&val.to_ne_bytes());
    }
    let unaligned_temp = TempFile::new("zerocopy-f32-le", &payload);
    let aligned_temp = TempFile::new("zerocopy-f32-ne", &aligned_f32);

    #[cfg(packvec_atomic)]
    {
      // Page-aligned native f32.
      let native = PackVec::<f32>::try_from_zerocopy_owner(aligned_temp.map_readonly()).unwrap();
      assert_eq!(native.as_slice(), &floats_expected);
      drop(native);

      // Unaligned subslice with zerocopy::byteorder::F32<LE>.
      let unaligned = PackVec::<F32<LE>>::try_from_zerocopy_owner(OffsetMmap {
        mmap: unaligned_temp.map_readonly(),
        start: 1,
        end: payload.len(),
      })
      .unwrap();
      assert_eq!(unaligned.len(), floats_expected.len());
      for (got, &exp) in unaligned.as_slice().iter().zip(&floats_expected) {
        assert_eq!(got.get(), exp);
      }
      drop(unaligned);

      // Mismatched length in OffsetMmap preserves the owner untouched.
      let slop = PackVec::<F32<BE>>::try_from_zerocopy_owner(OffsetMmap {
        mmap: unaligned_temp.map_readonly(),
        start: 1,
        end: payload.len() - 1,
      })
      .err()
      .unwrap();
      assert_eq!(slop.kind(), ByteOwnerErrorKind::LengthNotMultiple);
      drop(slop);
    }

    let drops = Rc::new(Cell::new(0));
    let local_native = LocalVec::<f32>::try_from_zerocopy_owner(LocalMapped {
      mmap: Rc::new(aligned_temp.map_readonly()),
      drops: Rc::clone(&drops),
    })
    .unwrap();
    assert_eq!(local_native.as_slice(), &floats_expected);
    drop(local_native);
    assert!(fs::remove_file(aligned_temp.path()).is_ok());

    let local_le = LocalVec::<F32<LE>>::try_from_zerocopy_owner(OffsetMmap {
      mmap: unaligned_temp.map_readonly(),
      start: 1,
      end: payload.len(),
    })
    .unwrap();
    assert_eq!(local_le.len(), floats_expected.len());
    assert_eq!(local_le.as_slice()[0].get(), floats_expected[0]);
    drop(local_le);
    assert!(fs::remove_file(unaligned_temp.path()).is_ok());

    let u64_expected: Vec<u64> = (0u64..512)
      .map(|i| 0xFEDC_BA98_7654_3210u64 ^ i.wrapping_mul(0x0101_0101_0101_0101))
      .collect();
    let mut u64_le_bytes = Vec::with_capacity(u64_expected.len() * 8);
    let mut u64_be_bytes = Vec::with_capacity(u64_expected.len() * 8);
    for &val in &u64_expected {
      u64_le_bytes.extend_from_slice(&val.to_le_bytes());
      u64_be_bytes.extend_from_slice(&val.to_be_bytes());
    }
    let u64_le_temp = TempFile::new("zerocopy-u64-le", &u64_le_bytes);
    let u64_be_temp = TempFile::new("zerocopy-u64-be", &u64_be_bytes);

    #[cfg(packvec_atomic)]
    {
      let le_vec = PackVec::<U64<LE>>::try_from_zerocopy_owner(u64_le_temp.map_readonly()).unwrap();
      for (got, &exp) in le_vec.as_slice().iter().zip(&u64_expected) {
        assert_eq!(got.get(), exp);
      }
      let be_vec = PackVec::<U64<BE>>::try_from_zerocopy_owner(u64_be_temp.map_readonly()).unwrap();
      for (got, &exp) in be_vec.as_slice().iter().zip(&u64_expected) {
        assert_eq!(got.get(), exp);
      }
    }

    let local_u64 = LocalVec::<U64<LE>>::try_from_zerocopy_owner(LocalMapped {
      mmap: Rc::new(u64_le_temp.map_readonly()),
      drops: Rc::clone(&drops),
    })
    .unwrap();
    assert_eq!(local_u64.len(), u64_expected.len());
    assert_eq!(local_u64.as_slice()[0].get(), u64_expected[0]);
    drop(local_u64);

    let local_u64_be = LocalVec::<U64<BE>>::try_from_zerocopy_owner(LocalMapped {
      mmap: Rc::new(u64_be_temp.map_readonly()),
      drops: Rc::clone(&drops),
    })
    .unwrap();
    assert_eq!(local_u64_be.as_slice()[0].get(), u64_expected[0]);
    drop(local_u64_be);
    assert_eq!(drops.get(), 3);
    assert!(fs::remove_file(u64_le_temp.path()).is_ok());
    assert!(fs::remove_file(u64_be_temp.path()).is_ok());
  }
}
