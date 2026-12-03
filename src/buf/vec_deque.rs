use super::Buf;
use std::collections::VecDeque;
#[cfg(feature = "std")]
use std::io;

impl Buf for VecDeque<u8> {
  fn remaining(&self) -> usize {
    self.len()
  }

  fn chunk(&self) -> &[u8] {
    let (s1, s2) = self.as_slices();
    if s1.is_empty() { s2 } else { s1 }
  }

  // Each segment goes out in several slices where one `IoSlice` cannot hold it, and the second
  // only once the first has gone out whole.
  #[cfg(feature = "std")]
  fn chunks_vectored<'a>(&'a self, dst: &mut [io::IoSlice<'a>]) -> usize {
    if self.is_empty() || dst.is_empty() {
      return 0;
    }

    let (s1, s2) = self.as_slices();
    super::io_slices(&[s1, s2], dst, super::IO_SLICE_MAX)
  }

  fn advance(&mut self, cnt: usize) {
    self.drain(..cnt);
  }
}
