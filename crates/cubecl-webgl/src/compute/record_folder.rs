//! Folds logged atomic operations into their words.

use core::{iter::repeat_n, ops::Range};
use std::sync::Arc;

use cubecl_server::server::ServerError;

use super::{
    atomic_drawer::{AtomicDrawer, AtomicPass, Level},
    atomic_executor::{AtomicExecutor, AtomicInput},
    page_recycler::PageRecycler,
    page_storage::SharedPage,
    stage_linker::StageLinker,
};
use crate::{
    compiler::{AtomicKind, AtomicShader, FoldKind, LogLayout, NODE_CHILDREN, fold_slot},
    gl::{
        BlendKind, GlDevice, GlError, Page, PageFormat, PageSize, TEXEL_BYTES, TEXEL_WORDS,
        TexelRange,
    },
    launch::{FoldPass, FoldRoute, LogPass, MAX_FOLDED_WORDS},
};

/// Maximum number of records that are turned into requests at once.
const MAX_ASKING_RECORDS: u32 = 1 << 20;

/// Folds records of atomic operations whose results are unused.
#[derive(Debug)]
pub struct RecordFolder {
    recycler: Arc<PageRecycler>,
    drawer: AtomicDrawer,
    atomics: Arc<AtomicExecutor>,
}

/// The records of a batch of units.
#[derive(Debug, Clone, Copy)]
pub struct Records<'a> {
    /// Textures of the log.
    pub logs: &'a [Page],
    /// Layout of the records in the textures.
    pub layout: LogLayout,
    /// Maximum number of records per unit.
    pub per_unit: u32,
    /// Number of fragments per unit.
    pub fragments_per_unit: u32,
    /// Total number of records, including unused ones.
    pub count: u32,
}

impl<'a> Records<'a> {
    /// Creates a view of the first `count` records in `logs`, which `pass` wrote or which were
    /// packed from its log.
    pub fn new(pass: &LogPass, logs: &'a [Page], count: u32) -> Self {
        Self {
            logs,
            layout: pass.layout,
            per_unit: pass.records_per_unit,
            fragments_per_unit: pass.fragments_per_unit,
            count,
        }
    }
}

/// The binding that records are folded into.
#[derive(Debug, Clone, Copy)]
pub struct FoldedWords {
    /// Page that holds the words.
    pub memory: Page,
    /// First texel of the binding in that page.
    pub first_texel: u32,
    /// Number of words in the binding.
    pub word_count: u32,
}

/// Input of a fold.
#[derive(Debug, Clone, Copy)]
struct Fold<'a> {
    kind: AtomicKind,
    records: &'a Records<'a>,
    /// Parameters that describe the records to the shaders.
    row: [u32; TEXEL_WORDS as usize],
    words: &'a FoldedWords,
}

impl RecordFolder {
    /// Creates a folder that takes spare pages from `recycler` and programs from `linker`. Records
    /// that can be neither blended nor combined in a tree are passed to `atomics` as requests.
    pub fn new(
        recycler: Arc<PageRecycler>,
        linker: Arc<StageLinker>,
        atomics: Arc<AtomicExecutor>,
    ) -> Self {
        Self {
            drawer: AtomicDrawer::new(recycler.clone(), linker),
            recycler,
            atomics,
        }
    }

    /// Applies the operations in `records` that belong to `pass` to `words`, in an unspecified
    /// order.
    ///
    /// # Errors
    ///
    /// Fails if there is no memory for a page or if the driver rejects a shader.
    pub fn fold(
        &self,
        pass: &FoldPass,
        records: &Records,
        words: &FoldedWords,
    ) -> Result<(), ServerError> {
        let kind = pass.target.kind;
        let can_blend = self.device().limits().can_blend_floats;
        let route = FoldRoute::new(kind, pass.word.is_some(), words.word_count, can_blend);
        log::debug!(
            "cubecl-webgl: {kind:?} of {} records on {} words as {route:?}",
            records.count,
            words.word_count,
        );
        let fold = Fold {
            kind,
            records,
            row: [
                records.per_unit,
                records.fragments_per_unit,
                fold_slot(pass.position),
                pass.word.unwrap_or(0),
            ],
            words,
        };
        match route {
            FoldRoute::Reduce => Ok(self.reduce(&fold)?),
            FoldRoute::Blend(blended) => Ok(self.blend_all(&fold, blended)?),
            FoldRoute::Ask => self.ask(&fold),
        }
    }
}

impl RecordFolder {
    fn device(&self) -> &Arc<GlDevice> {
        self.recycler.device()
    }

    /// Combines all operands in a tree and applies the result to the single word they are for.
    fn reduce(&self, fold: &Fold) -> Result<(), GlError> {
        let word = fold.row[3];
        if word >= fold.words.word_count {
            return Ok(());
        }
        let node_count = fold.records.count.div_ceil(NODE_CHILDREN);
        let page = self.drawer.take_texels(node_count)?;
        let pass = AtomicPass {
            targets: &[page],
            sampled: fold.records.logs,
            records: fold.row,
            ..AtomicPass::new(
                AtomicShader::Reduce(fold.kind, fold.records.layout),
                fold.records.count,
            )
        };
        self.drawer.draw_texels(&pass, node_count)?;
        let mut level = Level { page, node_count };
        while level.node_count > 1 {
            let above = self.drawer.draw_level(fold.kind, &level, [0; _])?;
            self.recycler.recycle(level.page);
            level = above;
        }
        let answer = self.drawer.take_texels(1)?;
        let (memory, first_texel) = (fold.words.memory, fold.words.first_texel);
        let pass = AtomicPass {
            targets: &[answer],
            sampled: &[level.page, memory],
            own: [first_texel, word, 0, 0],
            records: fold.row,
            ..AtomicPass::new(AtomicShader::Settle(fold.kind), 1)
        };
        self.drawer.draw_texels(&pass, 1)?;
        let lane = core::iter::once(word % TEXEL_WORDS);
        self.drawer
            .draw_answers(&answer, 1, (memory, first_texel), lane)?;
        for page in [level.page, answer] {
            self.recycler.recycle(page);
        }
        Ok(())
    }

    /// Converts the records to requests and runs them like atomic operations whose results are
    /// used, up to [`MAX_ASKING_RECORDS`] at a time.
    fn ask(&self, fold: &Fold) -> Result<(), ServerError> {
        let size_of = |count: u32| PageSize::from_bytes(u64::from(count) * TEXEL_BYTES);
        let size = size_of(fold.records.count.min(MAX_ASKING_RECORDS));
        let requests = SharedPage::new(self.recycler.take(size)?, self.recycler.clone());
        for first_record in (0..fold.records.count).step_by(MAX_ASKING_RECORDS as usize) {
            let count = MAX_ASKING_RECORDS.min(fold.records.count - first_record);
            let pass = AtomicPass {
                targets: &[requests.page()],
                sampled: fold.records.logs,
                own: [0, 0, 0, first_record],
                records: fold.row,
                ..AtomicPass::new(AtomicShader::Unpack(fold.records.layout), count)
            };
            self.drawer.draw_texels(&pass, count)?;
            let input = AtomicInput {
                requests: &requests,
                unit_count: count,
                memory: fold.words.memory,
                first_texel: fold.words.first_texel,
                word_count: fold.words.word_count,
                word: None,
            };
            self.atomics.execute(fold.kind, &input)?;
        }
        Ok(())
    }

    fn blend_all(&self, fold: &Fold, blended: FoldKind) -> Result<(), GlError> {
        let end = fold.words.word_count;
        for first_word in (0..end).step_by(MAX_FOLDED_WORDS as usize) {
            let window = first_word..end.min(first_word.saturating_add(MAX_FOLDED_WORDS));
            let step = blended.max_records();
            for first in (0..fold.records.count).step_by(step as usize) {
                let numbers = first..fold.records.count.min(first.saturating_add(step));
                match blended {
                    FoldKind::Digits | FoldKind::Floats => {
                        self.blend_sums(fold, blended, &window, &numbers, 0)?
                    }
                    FoldKind::Bits => {
                        self.blend_sums(fold, blended, &window, &numbers, 0)?;
                        self.blend_sums(fold, blended, &window, &numbers, 1)?
                    }
                    FoldKind::Halves => self.blend_halves(fold, &window, &numbers)?,
                }
            }
        }
        Ok(())
    }

    /// Sums the operands of the records in `numbers` for each word in `window`, and applies the
    /// sums. `part` selects which part of the operands is summed.
    fn blend_sums(
        &self,
        fold: &Fold,
        blended: FoldKind,
        window: &Range<u32>,
        numbers: &Range<u32>,
        part: u32,
    ) -> Result<(), GlError> {
        let targets = self.take_floats(blended.target_count(), window)?;
        self.blend(fold, (part, &targets, &[]), window, numbers, BlendKind::Sum)?;
        self.merge(fold, part, &targets, window)?;
        targets
            .into_iter()
            .for_each(|page| self.recycler.recycle(page));
        Ok(())
    }

    /// Finds the largest key among the records in `numbers` for each word in `window`, and applies
    /// it. The upper halves of the keys are compared first, then the lower halves.
    fn blend_halves(
        &self,
        fold: &Fold,
        window: &Range<u32>,
        numbers: &Range<u32>,
    ) -> Result<(), GlError> {
        let halves = self.take_floats(2, window)?;
        let (upper, lower) = halves.split_at(1);
        self.blend(fold, (0, upper, &[]), window, numbers, BlendKind::Max)?;
        self.blend(fold, (1, lower, upper), window, numbers, BlendKind::Max)?;
        self.merge(fold, 0, &halves, window)?;
        halves
            .into_iter()
            .for_each(|page| self.recycler.recycle(page));
        Ok(())
    }

    /// Takes `count` float pages with one texel per word in `window`.
    fn take_floats(&self, count: usize, window: &Range<u32>) -> Result<Vec<Page>, GlError> {
        let size = PageSize::from_bytes(window.len() as u64 * TEXEL_BYTES);
        self.recycler
            .take_all(repeat_n(size, count), PageFormat::Floats)
    }

    /// Blends one point for each record in `numbers` into `targets`. The point holds part `part` of
    /// the operand. The shader can also sample the pages `beside`.
    fn blend(
        &self,
        fold: &Fold,
        (part, targets, beside): (u32, &[Page], &[Page]),
        window: &Range<u32>,
        numbers: &Range<u32>,
        blend: BlendKind,
    ) -> Result<(), GlError> {
        let sampled = [fold.records.logs, beside].concat();
        let pass = AtomicPass {
            targets,
            sampled: &sampled,
            own: [0, window.start, window.len() as u32, numbers.start],
            records: fold.row,
            ..AtomicPass::new(
                AtomicShader::Fold(fold.kind, part, fold.records.layout),
                numbers.len() as u32,
            )
        };
        self.drawer.draw_blended(&pass, window.len() as u32, blend)
    }

    /// Applies part `part` of the blended values in `folded` to the words in `window`.
    fn merge(
        &self,
        fold: &Fold,
        part: u32,
        folded: &[Page],
        window: &Range<u32>,
    ) -> Result<(), GlError> {
        let (memory, first_texel) = (fold.words.memory, fold.words.first_texel);
        let merged = self.recycler.take(memory.size)?;
        let sampled = [&[memory], folded].concat();
        let pass = AtomicPass {
            targets: &[merged],
            sampled: &sampled,
            own: [first_texel, window.start, window.len() as u32, 0],
            records: fold.row,
            ..AtomicPass::new(AtomicShader::Merge(fold.kind, part), 0)
        };
        let texels = TexelRange {
            start: first_texel + window.start / TEXEL_WORDS,
            end: first_texel + window.end.div_ceil(TEXEL_WORDS),
        };
        self.drawer.draw_range(&pass, texels)?;
        self.device().copy_texels(&merged, &memory, texels);
        self.recycler.recycle(merged);
        Ok(())
    }
}
