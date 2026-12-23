//! Runs the passes of one stage of a launch.

use core::iter::repeat_n;
use std::sync::Arc;

use itertools::Itertools;

use cubecl_server::server::ServerError;

use super::{
    kernel_linker::LinkedShader,
    launch_task::BoundMemory,
    linked_stage::{CountShaders, LinkedPlan, LogShaders, PackShaders},
    page_recycler::PageRecycler,
    page_storage::SharedPage,
    record_folder::{FoldedWords, RecordFolder, Records},
    record_packer::{RecordPacker, Tally},
};
use crate::{
    compiler::{SCATTER_BINDINGS_ROW, SCATTER_ROWS, SharedTexture},
    gl::{
        ALL_WORDS, GlDevice, GlError, Page, PageFormat, PageSize, TEXEL_WORDS, TexelRange,
        WordMask, WordRange,
    },
    host::LaunchShape,
    launch::{CountPass, Counted, DirectPass, LogPass, MAX_DIGIT_COUNT, RecordBatch, RecordSpread},
};

/// Runs render passes.
#[derive(Debug)]
pub struct PassExecutor {
    recycler: Arc<PageRecycler>,
    packer: RecordPacker,
    folder: RecordFolder,
}

/// Input shared by all passes of a stage.
#[derive(Debug, Clone)]
pub struct PassInput<'a> {
    /// Bindings of the kernel.
    pub memory: &'a BoundMemory,
    /// Number of cubes along each axis, followed by the number of units to run.
    pub extents: [u32; 4],
    /// Parameters that follow those of the bindings: the cubes that run and the phase words.
    pub phase_rows: Vec<u32>,
}

impl<'a> PassInput<'a> {
    /// Creates the input for running the units of `shape`. If `is_phased`, the kernel was split and
    /// also gets the batch of cubes and the phase words.
    pub fn new(memory: &'a BoundMemory, shape: &LaunchShape, is_phased: bool) -> Self {
        let count = shape.cube_count;
        let (first, cubes) = (shape.batch.first, shape.batch.count);
        let rows = [first.x, first.y, first.z, 0, cubes.x, cubes.y, cubes.z, 0];
        let mut phase_rows = Vec::new();
        if is_phased {
            phase_rows.extend(rows.iter().chain(&shape.phase_words));
            phase_rows.resize(phase_rows.len().next_multiple_of(TEXEL_WORDS as usize), 0);
        }
        Self {
            memory,
            extents: [count.x, count.y, count.z, shape.unit_count() as u32],
            phase_rows,
        }
    }
}

/// Parameters of a pass, in addition to those shared by the stage.
#[derive(Debug, Clone, Copy, Default)]
struct PassRows<'a> {
    /// Parameters specific to the pass.
    own: [u32; TEXEL_WORDS as usize],
    /// Parameters that go after all others.
    last: &'a [[u32; TEXEL_WORDS as usize]],
    /// For a packed log, the page that assigns a unit and its records to each fragment.
    shares: Option<Page>,
}

/// A page that was rendered to instead of a binding's own page, because the stage still reads that
/// one.
#[derive(Debug)]
struct Replacement {
    binding: usize,
    page: Page,
    /// Texels of `page` that hold the new contents.
    rendered: TexelRange,
}

impl Replacement {
    /// Returns whether it is cheaper to copy the rendered texels back than to fill in all the
    /// others.
    fn is_copied_back(&self) -> bool {
        let rendered = self.rendered.end - self.rendered.start;
        rendered < self.page.size.texel_count() / 2
    }
}

/// Returns the size of the log textures for `pass`.
pub fn log_page_size(pass: &LogPass) -> PageSize {
    PageSize::common_for_texels(pass.units_per_batch * pass.fragments_per_unit)
}

impl PassExecutor {
    /// Creates an executor that takes spare pages from `recycler` and folds records with `folder`.
    pub fn new(recycler: Arc<PageRecycler>, folder: RecordFolder) -> Self {
        Self {
            packer: RecordPacker::new(recycler.clone()),
            recycler,
            folder,
        }
    }

    /// Runs the passes of `linked`. If the plan is based on a counting pass, `tallies` must be what
    /// [`count`](Self::count) returned.
    ///
    /// # Errors
    ///
    /// Fails if there is no memory for a page or if the driver rejects a shader.
    pub fn execute(
        &self,
        input: &PassInput,
        linked: &LinkedPlan,
        tallies: &[Tally],
    ) -> Result<(), ServerError> {
        let mut replacements = Vec::new();
        for (pass, shader) in linked.plan.direct.iter().zip(&linked.direct) {
            replacements.extend(self.execute_direct(input, pass, shader)?);
        }
        if let (Some(pass), Some(shaders)) = (&linked.plan.log, &linked.log) {
            self.execute_log(input, pass, shaders, tallies)?;
        }
        replacements
            .into_iter()
            .for_each(|replacement| self.put_in_place(input, replacement));
        Ok(())
    }

    /// Runs the counting pass `pass` and blocks until its result is available. The tallies are only
    /// returned if the log should be packed.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::OutOfMemory`] if there is no memory for the counts, and
    /// [`GlError::Shader`] if the driver rejects a shader.
    pub fn count(
        &self,
        input: &PassInput,
        pass: &CountPass,
        shaders: &CountShaders,
    ) -> Result<(Counted, Vec<Tally>), GlError> {
        let unit_count = input.extents[3];
        let records_per_fragment = pass.layout.records_per_fragment;
        let mut spread = RecordSpread::default();
        let mut tallies = Vec::new();
        let mut can_pack = true;
        for first_unit in (0..unit_count).step_by(pass.units_per_batch as usize) {
            let units = first_unit..unit_count.min(first_unit + pass.units_per_batch);
            let rows = PassRows {
                own: [units.start, records_per_fragment, 0, 0],
                ..PassRows::default()
            };
            let mut tally = self.packer.take_tally(units, records_per_fragment)?;
            self.device().bind_targets(&[tally.pages[0].page()]);
            self.bind_program(input, &shaders.count, &rows)?;
            self.device().draw_texels(tally.tree.levels[0], ALL_WORDS);
            let nodes = self.packer.tally(&shaders.rise, &tally)?;
            spread = spread.joined(tally.units.len() as u32, &nodes);
            let room = pass.packed_fragments_per_batch;
            match room.and_then(|room| RecordBatch::of_nodes(&nodes, room)) {
                Some(batches) => tally.batches = batches,
                None => can_pack = false,
            }
            tallies.push(tally);
            // Without packing, the tallies are dropped so that the next batch can reuse their
            // pages.
            tallies.retain(|_| can_pack);
        }
        let is_told = match can_pack {
            true => self.device().limits().packs_logs,
            false => Some(false),
        };
        let counted = spread.to_counted(pass.points_per_record, is_told);
        tallies.retain(|_| counted == Counted::Packed);
        Ok((counted, tallies))
    }
}

impl PassExecutor {
    fn device(&self) -> &Arc<GlDevice> {
        self.recycler.device()
    }

    fn execute_direct(
        &self,
        input: &PassInput,
        pass: &DirectPass,
        shader: &LinkedShader,
    ) -> Result<Vec<Replacement>, GlError> {
        let words = absolute(input, pass.targets[0], pass.words);
        let replacements = match pass.is_merged {
            true => self.replacements(input, pass, words)?,
            false => Vec::new(),
        };
        let targets: Vec<Page> = match pass.is_merged {
            true => replacements.iter().map(|new| new.page).collect(),
            false => pass.targets.iter().map(|at| page_of(input, *at)).collect(),
        };
        self.device().bind_targets(&targets);
        let rows = PassRows {
            own: pass_words(input, pass),
            last: &digit_rows(pass),
            shares: None,
        };
        self.bind_program(input, shader, &rows)?;
        for part in words.to_masked_texels() {
            self.device().draw_texels(part.texels, part.mask);
        }
        Ok(replacements)
    }

    /// Takes a spare page for each target of `pass`, and copies the texels to it that the pass
    /// doesn't fully overwrite. If the page will be copied back, only the rendered range is needed.
    fn replacements(
        &self,
        input: &PassInput,
        pass: &DirectPass,
        words: WordRange,
    ) -> Result<Vec<Replacement>, GlError> {
        let sizes = pass.targets.iter().map(|at| page_of(input, *at).size);
        let pages = self.recycler.take_all(sizes, PageFormat::Words)?;
        let new = |(binding, page): (&usize, Page)| {
            let old = page_of(input, *binding);
            let replacement = Replacement {
                binding: *binding,
                page,
                rendered: words.texels(),
            };
            let all = TexelRange {
                start: 0,
                end: old.size.texel_count(),
            };
            let kept = match replacement.is_copied_back() {
                true => replacement.rendered,
                false => all,
            };
            for texels in outside_of(words, kept) {
                self.device().copy_texels(&old, &replacement.page, texels);
            }
            replacement
        };
        Ok(pass.targets.iter().zip(pages).map(new).collect())
    }

    /// Moves the rendered contents to the binding, by copying them back or by swapping the pages.
    fn put_in_place(&self, input: &PassInput, replacement: Replacement) {
        let shared = &input.memory.resources[replacement.binding].page;
        let new = &replacement.page;
        match replacement.is_copied_back() {
            true => {
                self.device()
                    .copy_texels(new, &shared.page(), replacement.rendered);
                self.recycler.recycle(*new);
            }
            false => shared.replace(*new),
        }
    }

    fn execute_log(
        &self,
        input: &PassInput,
        pass: &LogPass,
        shaders: &LogShaders,
        tallies: &[Tally],
    ) -> Result<(), ServerError> {
        let batch_count = tallies
            .iter()
            .map(|tally| tally.batches.len())
            .sum::<usize>();
        let before = match pass.is_packed && batch_count <= 1 {
            true => None,
            false => self.before_changes(input, pass)?,
        };
        let loaded = PassInput {
            memory: before.as_ref().unwrap_or(input.memory),
            ..input.clone()
        };
        let inputs = [input, &loaded];
        match &shaders.packing {
            None => self.execute_even(inputs, pass, shaders),
            Some(packing) => {
                for tally in tallies {
                    self.packer.complete_tally(&packing.rise, tally)?;
                    for batch in &tally.batches {
                        self.execute_packed(inputs, pass, (shaders, packing), (tally, batch))?;
                    }
                }
                Ok(())
            }
        }
    }

    /// Runs all units with the same number of fragments per unit, and writes their records to
    /// memory. Loads read from `loaded`, and stores go to `input`.
    fn execute_even(
        &self,
        [input, loaded]: [&PassInput; 2],
        pass: &LogPass,
        shaders: &LogShaders,
    ) -> Result<(), ServerError> {
        let sizes = repeat_n(log_page_size(pass), pass.layout.texture_count());
        let logs = self.recycler.take_all(sizes, PageFormat::Words)?;
        let unit_count = input.extents[3];
        for first_unit in (0..unit_count).step_by(pass.units_per_batch as usize) {
            let units = pass.units_per_batch.min(unit_count - first_unit);
            let rows = PassRows {
                own: [first_unit, pass.fragments_per_unit, 0, 0],
                ..PassRows::default()
            };
            self.device().bind_targets(&logs);
            self.bind_program(loaded, &shaders.log, &rows)?;
            let texels = TexelRange {
                start: 0,
                end: units * pass.fragments_per_unit,
            };
            self.device().draw_texels(texels, ALL_WORDS);
            let records = Records::new(pass, &logs, units * pass.records_per_unit);
            self.put_records(input, pass, shaders, &records)?;
        }
        logs.into_iter().for_each(|log| self.recycler.recycle(log));
        Ok(())
    }

    /// Runs the units of `batch` with the number of fragments per unit that `tally` specifies, and
    /// writes their records to memory. Loads read from `loaded`, and stores go to `input`.
    fn execute_packed(
        &self,
        [input, loaded]: [&PassInput; 2],
        pass: &LogPass,
        (shaders, packing): (&LogShaders, &PackShaders),
        (tally, batch): (&Tally, &RecordBatch),
    ) -> Result<(), ServerError> {
        let shares = self
            .packer
            .assign_fragments(&packing.assign, tally, batch)?;
        let texture_count = pass.layout.texture_count();
        let logs = self.packer.take_logs(texture_count, batch.fragment_count)?;
        let rows = PassRows {
            shares: Some(shares),
            ..PassRows::default()
        };
        self.device().bind_targets(&logs);
        self.bind_program(loaded, &shaders.log, &rows)?;
        let texels = TexelRange {
            start: 0,
            end: batch.fragment_count,
        };
        self.device().draw_texels(texels, ALL_WORDS);
        let packed = self.packer.pack(&packing.pack, (tally, batch), &logs)?;
        let records = Records::new(pass, &packed, batch.record_count);
        self.put_records(input, pass, shaders, &records)?;
        let pages = logs.iter().chain(&packed).chain([&shares]);
        pages.for_each(|page| self.recycler.recycle(*page));
        Ok(())
    }

    /// Writes the stores in `records` to memory, then folds the atomic operations.
    fn put_records(
        &self,
        input: &PassInput,
        pass: &LogPass,
        shaders: &LogShaders,
        records: &Records,
    ) -> Result<(), ServerError> {
        // If two bindings share a word, the last store must win, so all stores to a page are drawn
        // together.
        let stored = pass.targets.bindings.iter();
        for page in stored.map(|at| page_of(input, *at)).unique() {
            self.scatter(input, pass, shaders, records, page)?;
        }
        for fold in &pass.folds {
            let slice = &input.memory.slices[fold.target.buffer];
            let words = FoldedWords {
                memory: page_of(input, fold.target.buffer),
                first_texel: slice.start_texel,
                word_count: slice.word_count,
            };
            self.folder.fold(fold, records, &words)?;
        }
        Ok(())
    }

    /// Returns the bindings of `input` with a copy of each page that `pass` writes but must load
    /// unchanged, or `None` if there are no such pages. The copies are recycled when the result is
    /// dropped.
    fn before_changes(
        &self,
        input: &PassInput,
        pass: &LogPass,
    ) -> Result<Option<BoundMemory>, GlError> {
        if pass.copied.is_empty() {
            return Ok(None);
        }
        let page_at = |binding: usize| input.memory.slices[binding].page;
        let pages = pass.copied.iter().unique_by(|at| page_at(**at));
        let copies = pages.map(|binding| Ok((page_at(*binding), self.copied(input, *binding)?)));
        let copies: Vec<(usize, Arc<SharedPage>)> = copies.collect::<Result<_, GlError>>()?;
        let mut before = input.memory.clone();
        for binding in &pass.copied {
            let mut copies = copies.iter();
            let copy = copies.find(|(page, _)| *page == page_at(*binding));
            let (_, copy) = copy.expect("every page should have its copy");
            before.resources[*binding].page = copy.clone();
        }
        Ok(Some(before))
    }

    /// Copies the page that contains `binding`.
    fn copied(&self, input: &PassInput, binding: usize) -> Result<Arc<SharedPage>, GlError> {
        let page = page_of(input, binding);
        let copy = self.recycler.take(page.size)?;
        let all = TexelRange {
            start: 0,
            end: page.size.texel_count(),
        };
        self.device().copy_texels(&page, &copy, all);
        Ok(Arc::new(SharedPage::new(copy, self.recycler.clone())))
    }

    /// Writes the stores in `records` that go to `page`.
    fn scatter(
        &self,
        input: &PassInput,
        pass: &LogPass,
        shaders: &LogShaders,
        records: &Records,
        page: Page,
    ) -> Result<(), GlError> {
        self.device().bind_targets(&[page]);
        for (unit, log) in (0..).zip(records.logs) {
            self.device().bind_sampled(unit, log);
        }
        let width = records.layout.width.word_count();
        let mut words = [[0; 4]; SCATTER_ROWS];
        words[1] = [records.per_unit, records.fragments_per_unit, 0, 0];
        for target in &pass.targets.bindings {
            let is_on_page = page_of(input, *target) == page;
            words[target + SCATTER_BINDINGS_ROW] = [
                input.memory.slices[*target].start_texel,
                u32::from(is_on_page),
                0,
                0,
            ];
        }
        for part in 0..TEXEL_WORDS / width {
            words[0] = [part, page.size.width_texels, page.size.height_texels, 0];
            shaders.scatter.program.bind(words.as_flattened())?;
            let mask: WordMask = core::array::from_fn(|word| word as u32 / width == part);
            self.device().draw_points(records.count, mask);
        }
        Ok(())
    }

    /// Binds `shader` with its textures and parameters.
    fn bind_program(
        &self,
        input: &PassInput,
        shader: &LinkedShader,
        rows: &PassRows,
    ) -> Result<(), GlError> {
        for (unit, sampled) in (0..).zip(&shader.samplers) {
            let page = match sampled {
                SharedTexture::Binding(binding) => page_of(input, *binding),
                SharedTexture::Log(_) => rows.shares.expect("a packed log should have shares"),
            };
            self.device().bind_sampled(unit, &page);
        }
        let bindings = input.memory.slices.iter();
        let bindings =
            bindings.flat_map(|slice| [slice.start_texel, slice.word_count, slice.page as u32, 0]);
        let words: Vec<u32> = [input.extents, rows.own]
            .into_iter()
            .flatten()
            .chain(bindings)
            .chain(input.phase_rows.iter().copied())
            .chain(rows.last.iter().flatten().copied())
            .collect();
        shader.program.bind(&words)
    }
}

fn page_of(input: &PassInput, binding: usize) -> Page {
    input.memory.resources[binding].page.page()
}

fn pass_words(input: &PassInput, pass: &DirectPass) -> [u32; 4] {
    [
        pass.slope_words,
        pass.low_word as u32,
        pass.high_word as u32,
        input.memory.slices[pass.targets[0]].start_texel,
    ]
}

/// Returns the parameters that let a shader compute which unit stores to a word. Empty if `pass`
/// has no digits.
fn digit_rows(pass: &DirectPass) -> Vec<[u32; 4]> {
    if pass.digits.is_empty() {
        return Vec::new();
    }
    let mut rows = vec![[pass.digits.len() as u32, 0, 0, 0]];
    let digits = pass.digits.iter();
    rows.extend(digits.map(|step| [step.stride_words, step.count, step.weight_units, 0]));
    rows.resize(1 + MAX_DIGIT_COUNT, [0; 4]);
    rows
}

/// Converts a word range of `binding` to a word range of its page.
fn absolute(input: &PassInput, binding: usize, words: WordRange) -> WordRange {
    let start = input.memory.slices[binding].start_texel * TEXEL_WORDS;
    WordRange {
        start: start + words.start,
        end: start + words.end,
    }
}

/// Returns the texels of `kept` that `words` doesn't fully cover.
fn outside_of(words: WordRange, kept: TexelRange) -> impl Iterator<Item = TexelRange> {
    let whole = TexelRange {
        start: words.start.div_ceil(TEXEL_WORDS),
        end: words.end / TEXEL_WORDS,
    };
    let sides = match whole.is_empty() {
        true => [
            kept,
            TexelRange {
                start: kept.end,
                end: kept.end,
            },
        ],
        false => [
            TexelRange {
                start: kept.start,
                end: whole.start,
            },
            TexelRange {
                start: whole.end,
                end: kept.end,
            },
        ],
    };
    sides.into_iter().filter(|texels| !texels.is_empty())
}
