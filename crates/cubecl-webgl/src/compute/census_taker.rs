//! Finds the maximum of the numbers on a page.

use std::sync::Arc;

use super::{kernel_linker::LinkedShader, page_recycler::PageRecycler};
use crate::{
    compiler::{CENSUS_CLASS_COUNT, census_class_max},
    gl::{ALL_WORDS, GlError, Page, PageSize, TEXEL_BYTES, TEXEL_WORDS, TexelRange},
};

/// Finds a maximum by drawing one point per number into a texel for its size class, which the host
/// then reads back.
#[derive(Debug)]
pub struct CensusTaker {
    recycler: Arc<PageRecycler>,
}

/// Evenly spaced numbers on a page.
#[derive(Debug, Clone, Copy)]
pub struct Numbers {
    /// The page.
    pub page: Page,
    /// Texel of the first number.
    pub first_texel: u32,
    /// Distance between consecutive numbers, in texels.
    pub stride_texels: u32,
    /// Position of the number in its texel.
    pub lane: u32,
    /// How many numbers there are.
    pub count: u32,
}

impl CensusTaker {
    /// Creates a census taker that takes spare pages from `recycler`.
    pub fn new(recycler: Arc<PageRecycler>) -> Self {
        Self { recycler }
    }

    /// Returns an upper bound on `numbers` that is at most a quarter above their maximum, or `None`
    /// if all of them are zero. `census` is the program to use. Blocks until the numbers have been
    /// computed.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::OutOfMemory`] if there is no memory for the size classes, and
    /// [`GlError::Shader`] if the driver rejects `census`.
    pub fn take_greatest(
        &self,
        census: &LinkedShader,
        numbers: &Numbers,
    ) -> Result<Option<u64>, GlError> {
        let device = self.recycler.device();
        let size = PageSize::from_bytes(u64::from(CENSUS_CLASS_COUNT) * TEXEL_BYTES);
        let classes = self.recycler.take(size)?;
        let texels = TexelRange {
            start: 0,
            end: CENSUS_CLASS_COUNT,
        };
        device.fill_texels(&classes, texels, [0; TEXEL_WORDS as usize], ALL_WORDS);
        device.bind_sampled(0, &numbers.page);
        let words = [numbers.first_texel, numbers.stride_texels, numbers.lane, 0];
        census.program.bind(&words)?;
        device.draw_points(numbers.count, ALL_WORDS);
        let marks = device.read_texels(&classes, texels);
        self.recycler.recycle(classes);
        let (marks, _) = marks.as_chunks::<{ TEXEL_BYTES as usize }>();
        let class = marks.iter().rposition(|mark| *mark != [0; _]);
        Ok(class.map(|class| census_class_max(class as u32)))
    }
}
