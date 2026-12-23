//! Packs a log, so that each unit takes only the space its records need and there are no gaps.

use core::{iter::repeat_n, ops::Range};
use std::sync::Arc;

use super::{kernel_linker::LinkedShader, page_recycler::PageRecycler, page_storage::SharedPage};
use crate::{
    compiler::TALLY_ROWS,
    gl::{
        ALL_WORDS, GlDevice, GlError, Page, PageFormat, PageSize, TEXEL_BYTES, TEXEL_WORDS,
        TexelRange,
    },
    launch::{RecordBatch, TallyNode, TallyTree},
};

/// The number of units in the tally and of records in the batch, for each batch packed so far.
/// Tests use it to check that logs were packed.
#[cfg(test)]
static PACKED: std::sync::Mutex<Vec<(u32, u32)>> = std::sync::Mutex::new(Vec::new());

/// Tallies the number of records per unit, and packs logs accordingly.
#[derive(Debug)]
pub struct RecordPacker {
    recycler: Arc<PageRecycler>,
}

/// The number of records of each unit in a range, summed in a tree.
#[derive(Debug)]
pub struct Tally {
    /// Units covered by the tally.
    pub units: Range<u32>,
    /// Number of records per fragment of the log.
    pub records_per_fragment: u32,
    /// Position of each level of the tree in the pages.
    pub tree: TallyTree,
    /// Pages that hold the levels: one, or two if there is more than one level.
    pub pages: Vec<SharedPage>,
    /// Batches in which the records are logged.
    pub batches: Vec<RecordBatch>,
}

impl RecordPacker {
    /// Creates a packer that takes spare pages from `recycler`.
    pub fn new(recycler: Arc<PageRecycler>) -> Self {
        Self { recycler }
    }

    /// Allocates a tally for `units` and a log with `records_per_fragment`. Its counts and batches
    /// are not filled in.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::OutOfMemory`] if there is no memory for it.
    pub fn take_tally(
        &self,
        units: Range<u32>,
        records_per_fragment: u32,
    ) -> Result<Tally, GlError> {
        let tree = TallyTree::new(units.len() as u32);
        let pages = tree.page_texel_counts().map(|texel_count| {
            // The leaves of 2^20 units fill 512 rows, and the levels above them add a few more.
            // Rounding up to a power of two would almost double the page.
            let page = self
                .recycler
                .take(PageSize::close_for_texels(texel_count))?;
            Ok(SharedPage::new(page, self.recycler.clone()))
        });
        Ok(Tally {
            pages: pages.collect::<Result<_, GlError>>()?,
            units,
            records_per_fragment,
            tree,
            batches: Vec::new(),
        })
    }

    /// Sums the leaves of `tally` with the program `rise`, up to the first level that is small
    /// enough to read, and returns that level. Blocks until the result is available.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::Shader`] if the driver rejects `rise`.
    pub fn tally(&self, rise: &LinkedShader, tally: &Tally) -> Result<Vec<TallyNode>, GlError> {
        let read_level = tally.tree.read_level();
        self.rise(rise, tally, 1..read_level + 1)?;
        let page = tally.pages[read_level % 2].page();
        let bytes = self
            .device()
            .read_texels(&page, tally.tree.levels[read_level]);
        let (texels, _) = bytes.as_chunks::<{ TEXEL_BYTES as usize }>();
        let nodes = texels.iter().map(|texel| {
            let words: [u32; TEXEL_WORDS as usize] = bytemuck::pod_read_unaligned(texel);
            let [record_count, fragment_count, most, _] = words;
            TallyNode {
                record_count,
                fragment_count,
                most,
            }
        });
        Ok(nodes.collect())
    }

    /// Computes the levels that [`tally`](Self::tally) left out. The packing programs search the
    /// tree from its last level.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::Shader`] if the driver rejects `rise`.
    pub fn complete_tally(&self, rise: &LinkedShader, tally: &Tally) -> Result<(), GlError> {
        self.rise(
            rise,
            tally,
            tally.tree.read_level() + 1..tally.tree.levels.len(),
        )
    }

    /// Assigns a unit and its records to each fragment that `batch` needs, using the program
    /// `assign`. Returns a page with one texel per fragment.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::OutOfMemory`] if there is no memory for the page, and [`GlError::Shader`]
    /// if the driver rejects `assign`.
    pub fn assign_fragments(
        &self,
        assign: &LinkedShader,
        tally: &Tally,
        batch: &RecordBatch,
    ) -> Result<Page, GlError> {
        let shares = self.take_texels(batch.fragment_count)?;
        self.device().bind_targets(&[shares]);
        self.draw_by(assign, (tally, batch), &[], batch.fragment_count)?;
        Ok(shares)
    }

    /// Copies the records of `batch` from `logs` to new textures without gaps, using the program
    /// `pack`. The logs must have been written as specified by
    /// [`assign_fragments`](Self::assign_fragments).
    ///
    /// # Errors
    ///
    /// Returns [`GlError::OutOfMemory`] if there is no memory for the textures, and
    /// [`GlError::Shader`] if the driver rejects `pack`.
    pub fn pack(
        &self,
        pack: &LinkedShader,
        (tally, batch): (&Tally, &RecordBatch),
        logs: &[Page],
    ) -> Result<Vec<Page>, GlError> {
        let fragment_count = batch.record_count.div_ceil(tally.records_per_fragment);
        let packed = self.take_logs(logs.len(), fragment_count)?;
        self.device().bind_targets(&packed);
        self.draw_by(pack, (tally, batch), logs, fragment_count)?;
        log::debug!(
            "cubecl-webgl: {} records of {} units packed from {} fragments into {fragment_count}",
            batch.record_count,
            tally.units.len(),
            batch.fragment_count,
        );
        #[cfg(test)]
        PACKED
            .lock()
            .expect("no test should fail in here")
            .push((tally.units.len() as u32, batch.record_count));
        Ok(packed)
    }

    /// Takes the `texture_count` textures of a log with `fragment_count` fragments.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::OutOfMemory`] if there is no memory for them.
    pub fn take_logs(
        &self,
        texture_count: usize,
        fragment_count: u32,
    ) -> Result<Vec<Page>, GlError> {
        let size = PageSize::common_for_texels(fragment_count);
        self.recycler
            .take_all(repeat_n(size, texture_count), PageFormat::Words)
    }

    /// Returns the number of units in the tally and of records in the batch, for each batch packed
    /// so far on any device.
    #[cfg(test)]
    pub fn packed() -> Vec<(u32, u32)> {
        let packed = PACKED.lock().expect("no test should fail in here");
        packed.clone()
    }
}

impl RecordPacker {
    fn device(&self) -> &Arc<GlDevice> {
        self.recycler.device()
    }

    /// Takes a spare page with at least `texel_count` texels.
    fn take_texels(&self, texel_count: u32) -> Result<Page, GlError> {
        self.recycler.take(PageSize::common_for_texels(texel_count))
    }

    /// Computes the levels `levels` of `tally`, each from the one below.
    fn rise(
        &self,
        rise: &LinkedShader,
        tally: &Tally,
        levels: Range<usize>,
    ) -> Result<(), GlError> {
        for level in levels {
            let (below, made) = (tally.tree.levels[level - 1], tally.tree.levels[level]);
            self.device().bind_targets(&[tally.pages[level % 2].page()]);
            self.device()
                .bind_sampled(0, &tally.pages[(level - 1) % 2].page());
            let mut rows = [[0; 4]; TALLY_ROWS];
            rows[1] = [below.start, below.end - below.start, made.start, 0];
            rise.program.bind(rows.as_flattened())?;
            self.device().draw_texels(made, ALL_WORDS);
        }
        Ok(())
    }

    /// Draws the first `texel_count` texels of the bound targets with `shader`, which looks up the
    /// records of `batch` in `tally`. The pages `logs` are bound before those of the tally.
    fn draw_by(
        &self,
        shader: &LinkedShader,
        (tally, batch): (&Tally, &RecordBatch),
        logs: &[Page],
        texel_count: u32,
    ) -> Result<(), GlError> {
        // The programs always sample two pages, so a tally with a single page binds it twice.
        let pages = [tally.pages.first(), tally.pages.last()];
        let pages = pages.into_iter().flatten().map(SharedPage::page);
        for (unit, page) in (0..).zip(logs.iter().copied().chain(pages)) {
            self.device().bind_sampled(unit, &page);
        }
        let mut rows = [[0; 4]; TALLY_ROWS];
        rows[0] = [
            tally.records_per_fragment,
            tally.units.start,
            batch.first_record,
            batch.first_fragment,
        ];
        rows[1] = [
            tally.tree.levels.len() as u32 - 1,
            batch.first_record + batch.record_count,
            0,
            0,
        ];
        let starts = rows[2..].as_flattened_mut().iter_mut();
        for (word, level) in starts.zip(&tally.tree.levels) {
            *word = level.start;
        }
        shader.program.bind(rows.as_flattened())?;
        let texels = TexelRange {
            start: 0,
            end: texel_count,
        };
        self.device().draw_texels(texels, ALL_WORDS);
        Ok(())
    }
}
