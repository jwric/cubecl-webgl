//! Runs a launch: the steps of its kernel, for one batch of cubes at a time.

use std::sync::Arc;

use cubecl_server::server::ServerError;

use super::{
    atomic_executor::{AtomicExecutor, AtomicInput},
    census_taker::{CensusTaker, Numbers},
    kernel_linker::StageKey,
    launch_task::{BoundMemory, LaunchTask},
    linked_stage::LinkedStage,
    page_recycler::PageRecycler,
    page_storage::{PageSlice, SharedPage},
    pass_executor::{PassExecutor, PassInput},
    record_folder::RecordFolder,
    stage_linker::StageLinker,
};
use crate::{
    compiler::{
        AtomicStep, CountedSteps, HostCondition, LoopSteps, PhaseUpdate, Phases, Refusal, Step,
        WhileSteps,
    },
    gl::{ALL_WORDS, GlDevice, GlError, PageSize, TexelRange},
    host::{CubeBox, LaunchShape},
    launch::{BoundSlice, Counted},
};

/// Maximum size of the shared memory and saved unit state of a batch. A single cube may exceed it.
const MAX_BATCH_BYTES: u64 = 64 << 20;
/// Number of pieces a batch can run before it is considered endless.
const MAX_PIECE_RUNS: u32 = 1 << 16;
/// Number of times a batch can set phase words before it is considered endless.
const MAX_SETS: u32 = 1 << 20;
/// Maximum number of loop iterations between two checks for units that are still in the loop.
const MAX_CHUNK: u32 = 64;
const WORD_BYTES: u64 = 4;
const INFO_ROW_BYTES: usize = 16;

/// Runs launches.
#[derive(Debug)]
pub struct LaunchExecutor {
    recycler: Arc<PageRecycler>,
    linker: Arc<StageLinker>,
    passes: PassExecutor,
    atomics: Arc<AtomicExecutor>,
    census: CensusTaker,
}

/// The state of a batch while its steps run.
struct Batch<'a> {
    task: &'a LaunchTask,
    phases: &'a Phases,
    /// The kernel's bindings, followed by those for shared memory and unit state.
    memory: &'a BoundMemory,
    shape: LaunchShape,
    /// Number of pieces run so far.
    run_count: u32,
    /// Number of times phase words were set.
    set_count: u32,
    /// Number of readbacks to check whether a loop continues.
    look_count: u32,
}

impl LaunchExecutor {
    /// Creates an executor that takes spare pages from `recycler` and programs from `linker`.
    pub fn new(recycler: Arc<PageRecycler>, linker: Arc<StageLinker>) -> Self {
        let atomics = Arc::new(AtomicExecutor::new(recycler.clone(), linker.clone()));
        let folder = RecordFolder::new(recycler.clone(), linker.clone(), atomics.clone());
        Self {
            passes: PassExecutor::new(recycler.clone(), folder),
            atomics,
            census: CensusTaker::new(recycler.clone()),
            recycler,
            linker,
        }
    }

    /// Runs `task`.
    ///
    /// # Errors
    ///
    /// Fails if there is no memory for a page, if the launch turns out to need something the
    /// runtime doesn't support, if it runs too many passes, or if the driver rejects a shader or
    /// call.
    pub fn execute(&self, task: &LaunchTask) -> Result<(), ServerError> {
        if !task.info.is_empty() {
            self.device().bind_info(&task.info);
        }
        match &task.kernel.kernel().phases {
            None => self.execute_piece(task, 0, &task.shape, &task.memory)?,
            Some(phases) => self.execute_phases(task, phases)?,
        }
        Ok(self.device().check("a launch")?)
    }

    /// Starts linking the programs that a launch of `task` needs, as far as the host can predict
    /// them.
    pub fn start(&self, task: &LaunchTask) {
        // For a kernel with a single piece, this was done when the task was created.
        if let Some(phases) = &task.kernel.kernel().phases {
            self.start_pieces(task, phases, batches_of(task, phases)[0]);
        }
    }
}

impl LaunchExecutor {
    fn device(&self) -> &Arc<GlDevice> {
        self.recycler.device()
    }

    /// Runs the piece with index `piece` on the units of `shape`.
    fn execute_piece(
        &self,
        task: &LaunchTask,
        piece: usize,
        shape: &LaunchShape,
        memory: &BoundMemory,
    ) -> Result<(), ServerError> {
        let link = |counted| {
            let key = StageKey {
                piece,
                shape: task.kernel.kernel().pieces[piece].host.narrowed(shape),
                slices: memory.slices.clone(),
                counted,
                info_rows: task.info.len() / INFO_ROW_BYTES,
            };
            self.linker.link_stage(&task.kernel, key)
        };
        let mut stage = match &task.first_stage {
            Some(stage) => stage.clone(),
            None => link(Counted::default())?,
        };
        let input = PassInput::new(memory, shape, task.kernel.kernel().phases.is_some());
        let mut tallies = Vec::new();
        while let LinkedStage::Count(pass, shaders) = &*stage {
            let counted;
            (counted, tallies) = self.passes.count(&input, pass, shaders)?;
            stage = link(counted)?;
        }
        if let LinkedStage::Run(plan) = &*stage {
            self.passes.execute(&input, plan, &tallies)?;
        }
        Ok(())
    }

    fn execute_phases(&self, task: &LaunchTask, phases: &Phases) -> Result<(), ServerError> {
        let batches = batches_of(task, phases);
        // The first batch has the most cubes, so its memory fits all of them.
        let memory = self.kept_memory(task, phases, &batches[0])?;
        if task.kernel.is_new() {
            self.start_pieces(task, phases, batches[0]);
        }
        for batch in batches {
            let mut batch = Batch {
                task,
                phases,
                memory: &memory,
                shape: batch_shape(task, phases, batch),
                run_count: 0,
                set_count: 0,
                look_count: 0,
            };
            self.clear_shared(&batch);
            self.execute_steps(&mut batch, &phases.steps)?;
            log::debug!(
                "cubecl-webgl: {} ran {} pieces with {} looks on {:?}",
                task.kernel.kernel().name,
                batch.run_count,
                batch.look_count,
                batch.shape.batch,
            );
        }
        Ok(())
    }

    /// Starts linking the programs of all pieces for `batch`.
    fn start_pieces(&self, task: &LaunchTask, phases: &Phases, batch: CubeBox) {
        let shape = batch_shape(task, phases, batch);
        let mut slices = task.memory.slices.clone();
        slices.extend(kept_slices(task, phases, &batch));
        let info_rows = task.info.len() / INFO_ROW_BYTES;
        let runs = phases.to_first_runs(&shape);
        self.linker
            .start_pieces(&task.kernel, &runs, &slices, info_rows);
    }

    /// Returns the kernel's bindings, with new pages for the shared memory and unit state of
    /// `batch`.
    fn kept_memory(
        &self,
        task: &LaunchTask,
        phases: &Phases,
        batch: &CubeBox,
    ) -> Result<BoundMemory, GlError> {
        let mut memory = task.memory.clone();
        let kept = kept_slices(task, phases, batch);
        for slice in &kept {
            let page = SharedPage::new(self.recycler.take(slice.page_size)?, self.recycler.clone());
            memory.resources.push(PageSlice {
                page: Arc::new(page),
                offset_bytes: 0,
                size_bytes: u64::from(slice.word_count) * WORD_BYTES,
            });
        }
        memory.slices.extend(kept);
        Ok(memory)
    }

    /// Clears shared memory, which starts out as zero in WebGPU. A recycled page can contain
    /// anything.
    fn clear_shared(&self, batch: &Batch) {
        let words = batch.shape.batch.count.num_elems() * batch.phases.shared_words;
        if words == 0 {
            return;
        }
        let shared = &batch.memory.resources[batch.task.memory.slices.len()];
        let texels = PageSize::from_bytes(u64::from(words) * WORD_BYTES).texel_count();
        let texels = TexelRange {
            start: 0,
            end: texels,
        };
        self.device()
            .fill_texels(&shared.page.page(), texels, [0; 4], ALL_WORDS);
    }

    fn execute_steps(&self, batch: &mut Batch, steps: &[Step]) -> Result<(), ServerError> {
        for step in steps {
            match step {
                Step::Run(piece) => self.execute_run(batch, *piece)?,
                Step::Atomic(step) => self.execute_atomic(batch, step)?,
                Step::Counted(counted) => self.execute_counted(batch, counted)?,
                Step::While(repeated) => self.execute_while(batch, repeated)?,
                Step::Set(updates) => self.execute_sets(batch, updates)?,
                Step::Loop(repeated) => self.execute_loop(batch, repeated)?,
            }
        }
        Ok(())
    }

    fn execute_run(&self, batch: &mut Batch, piece: usize) -> Result<(), ServerError> {
        batch.run_count += 1;
        if batch.run_count > MAX_PIECE_RUNS {
            return Err(Refusal::EndlessLaunch {
                run_count: MAX_PIECE_RUNS,
            }
            .into());
        }
        self.execute_piece(batch.task, piece, &batch.shape, batch.memory)
    }

    fn execute_atomic(&self, batch: &Batch, step: &AtomicStep) -> Result<(), ServerError> {
        let own_count = batch.task.memory.slices.len();
        let requests = batch.phases.request_binding(own_count);
        let slice = &batch.memory.slices[step.buffer];
        let word = step.word.as_ref().map(|word| word.evaluate(&batch.shape));
        let input = AtomicInput {
            requests: &batch.memory.resources[requests].page,
            unit_count: batch.shape.unit_count() as u32,
            memory: batch.memory.resources[step.buffer].page.page(),
            first_texel: slice.start_texel,
            word_count: slice.word_count,
            // Out of bounds for every binding, like any index that doesn't fit in a `u32`.
            word: word.map(|word| u32::try_from(word).unwrap_or(u32::MAX - 1)),
        };
        self.atomics.execute(step.kind, &input)
    }

    fn execute_counted(
        &self,
        batch: &mut Batch,
        counted: &CountedSteps,
    ) -> Result<(), ServerError> {
        for value in counted.to_values(&batch.shape) {
            batch.shape.phase_words[counted.phase_word] = value;
            self.execute_steps(batch, &counted.steps)?;
        }
        Ok(())
    }

    fn execute_sets(&self, batch: &mut Batch, updates: &[PhaseUpdate]) -> Result<(), ServerError> {
        batch.set_count += 1;
        if batch.set_count > MAX_SETS {
            return Err(Refusal::EndlessLaunch {
                run_count: batch.run_count,
            }
            .into());
        }
        PhaseUpdate::set_all(updates, &mut batch.shape);
        Ok(())
    }

    fn execute_loop(&self, batch: &mut Batch, repeated: &LoopSteps) -> Result<(), ServerError> {
        if !HostCondition::all_hold(&repeated.conditions, &batch.shape) {
            return Ok(());
        }
        self.execute_steps(batch, &repeated.before)?;
        while batch.shape.phase_words[repeated.phase_word] != 0 {
            self.execute_steps(batch, &repeated.after)?;
            self.execute_steps(batch, &repeated.before)?;
        }
        Ok(())
    }

    fn execute_while(&self, batch: &mut Batch, repeated: &WhileSteps) -> Result<(), ServerError> {
        if !HostCondition::all_hold(&repeated.conditions, &batch.shape) {
            return Ok(());
        }
        // Units that have left the loop do nothing, so extra iterations are harmless. Checking
        // after every iteration only pays off while few have run, so the interval between checks
        // grows.
        let mut chunk = 1;
        let mut is_active = true;
        let mut iterations = 0;
        while is_active {
            for _ in 0..chunk {
                self.execute_steps(batch, &repeated.steps)?;
            }
            iterations += chunk;
            chunk = iterations.min(MAX_CHUNK);
            is_active = self.is_any_active(batch, repeated.state_word)?;
            batch.look_count += 1;
        }
        Ok(())
    }

    /// Returns whether the state word `word` is nonzero for any unit.
    fn is_any_active(&self, batch: &Batch, word: u32) -> Result<bool, ServerError> {
        let place = batch.phases.state.place(word);
        let planes = batch.phases.state.plane_count();
        let first_plane = batch.memory.resources.len() - planes as usize;
        let page = batch.memory.resources[first_plane + place.plane as usize]
            .page
            .page();
        let numbers = Numbers {
            page,
            first_texel: place.texel_word / 4,
            stride_texels: batch.phases.state.stride_words() / 4,
            lane: place.lane,
            count: batch.shape.unit_count() as u32,
        };
        let census = self.linker.link_census()?;
        let greatest = self.census.take_greatest(&census, &numbers)?;
        Ok(greatest.is_some())
    }
}

/// Returns the shape of `batch` before its first step.
fn batch_shape(task: &LaunchTask, phases: &Phases, batch: CubeBox) -> LaunchShape {
    LaunchShape {
        batch,
        phase_words: vec![0; phases.phase_word_count],
        ..task.shape.clone()
    }
}

/// Returns the bindings that a split kernel needs in addition to its own, for the units in `batch`:
/// shared memory, unit variables, atomic requests and saved state. Each has its own page.
fn kept_slices(task: &LaunchTask, phases: &Phases, batch: &CubeBox) -> Vec<BoundSlice> {
    let cubes = u64::from(batch.count.num_elems());
    let units = cubes * u64::from(task.shape.cube_dim.num_elems());
    let shared = cubes * u64::from(phases.shared_words);
    let own = units * u64::from(phases.unit_words);
    let requests = units * u64::from(phases.request_words);
    let kept = [shared, own, requests]
        .into_iter()
        .filter(|words| *words > 0);
    let plane = units * u64::from(phases.state.stride_words());
    let planes = (0..phases.state.plane_count()).map(|_| plane);
    let places = task.memory.slices.len()..;
    let slices = kept.chain(planes).zip(places);
    let slices = slices.map(|(words, page)| BoundSlice {
        page,
        page_size: PageSize::from_bytes(words * WORD_BYTES),
        start_texel: 0,
        word_count: words as u32,
    });
    slices.collect()
}

/// Splits the cubes of `task` into batches that keep at most [`MAX_BATCH_BYTES`]. No batch has more
/// cubes than the first.
fn batches_of(task: &LaunchTask, phases: &Phases) -> Vec<CubeBox> {
    let cube_words = kept_words_per_cube(&task.shape, phases);
    let max_cubes = (MAX_BATCH_BYTES / WORD_BYTES)
        .checked_div(cube_words)
        .unwrap_or(u32::MAX.into());
    CubeBox::split(task.shape.cube_count, max_cubes.max(1) as u32)
}

/// Returns the size of the shared memory of a cube and the state of its units, in words.
fn kept_words_per_cube(shape: &LaunchShape, phases: &Phases) -> u64 {
    let units = u64::from(shape.cube_dim.num_elems());
    let unit_words = phases.state.stride_words() * phases.state.plane_count();
    let unit_words = unit_words + phases.unit_words + phases.request_words;
    units * u64::from(unit_words) + u64::from(phases.shared_words)
}
