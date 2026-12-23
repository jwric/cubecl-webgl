//! Plans the next stage of a launch and links its programs.

use std::sync::Arc;

use cubecl_environment::{collections::HashMap, sync::Mutex};
use cubecl_server::{
    compiler::CompilationError,
    server::{LaunchError, ServerError},
};

use super::{
    kernel_linker::{KernelLinker, LinkedShader, StageKey},
    linked_stage::{CountShaders, LinkedPlan, LinkedStage, LogShaders, PackShaders},
    shader_writer::ShaderWriter,
};
use crate::{
    compiler::{
        AtomicShader, LogLayout, Refusal, ShaderRequest, ShaderSource, ShaderVariant, TallyShader,
        census_source, scatter_source,
    },
    gl::{GlDevice, GlError},
    host::LaunchShape,
    launch::{BoundSlice, Counted, LaunchPlanner, LaunchStage, PassRoom},
};

/// Links the stages of launches, and the programs that all kernels share.
#[derive(Debug)]
pub struct StageLinker {
    device: Arc<GlDevice>,
    /// Programs that write logged stores to memory, linked on first use.
    scatters: Mutex<HashMap<LogLayout, Option<Arc<LinkedShader>>>>,
    census: Mutex<Option<Arc<LinkedShader>>>,
    /// Programs for atomic operations, linked on first use.
    atomics: Mutex<HashMap<AtomicShader, Option<Arc<LinkedShader>>>>,
    /// Programs that compute and use tallies, linked on first use.
    tallies: Mutex<HashMap<TallyShader, Option<Arc<LinkedShader>>>>,
    writer: ShaderWriter,
}

impl StageLinker {
    /// Creates a linker for `device` without programs.
    pub fn new(device: Arc<GlDevice>) -> Self {
        Self {
            device,
            scatters: Mutex::new(HashMap::default()),
            census: Mutex::new(None),
            atomics: Mutex::new(HashMap::default()),
            tallies: Mutex::new(HashMap::default()),
            writer: ShaderWriter::from_environment(),
        }
    }

    /// Returns the next stage of a launch of `kernel` with `key`.
    ///
    /// # Errors
    ///
    /// Fails if the kernel needs something the runtime doesn't support, and returns the errors of
    /// [`GlProgram::start`](crate::gl::GlProgram::start).
    pub fn link_stage(
        &self,
        kernel: &KernelLinker,
        key: StageKey,
    ) -> Result<Arc<LinkedStage>, ServerError> {
        if let Some(stage) = kernel.linked_stage(&key) {
            return Ok(stage);
        }
        let piece = &kernel.kernel().pieces[key.piece];
        let limits = self.device.limits();
        let room = PassRoom {
            target_count: limits.target_count(),
            log_fragment_count: limits.log_fragment_count,
            texture_count: limits.max_fragment_texture_count as usize,
            packs_logs: limits.packs_logs,
        };
        let planner = LaunchPlanner::new(piece, room);
        let stage = planner.plan(&key.shape, &key.slices, key.counted)?;
        log::debug!(
            "cubecl-webgl: {} with {key:?} runs as {stage:?}",
            piece.name
        );
        let stage = Arc::new(self.link(kernel, &key, stage)?);
        kernel.link_stage(key, stage.clone());
        Ok(stage)
    }

    /// Starts linking the programs of `runs`, as far as they can be determined before the first
    /// piece runs. Otherwise each one would only be started, and waited for, when its piece runs.
    /// `runs` pairs the index of a piece of `kernel` with the shape it runs with, and `slices`
    /// holds the bindings.
    pub fn start_pieces(
        &self,
        kernel: &KernelLinker,
        runs: &[(usize, LaunchShape)],
        slices: &[BoundSlice],
        info_rows: usize,
    ) {
        for (index, shape) in runs {
            let piece = &kernel.kernel().pieces[*index];
            let key = StageKey {
                piece: *index,
                shape: piece.host.narrowed(shape),
                slices: slices.to_vec(),
                counted: Counted::default(),
                info_rows,
            };
            // If a piece can't be planned or linked, the error is reported when it runs.
            let _ = self.link_stage(kernel, key);
        }
    }

    /// Returns the program that finds the maximum of the numbers on a page.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`GlProgram::start`](crate::gl::GlProgram::start).
    pub fn link_census(&self) -> Result<Arc<LinkedShader>, GlError> {
        self.link_once(&mut self.census.lock(), "census", census_source)
    }

    /// Returns the program for `shader`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`GlProgram::start`](crate::gl::GlProgram::start).
    pub fn link_atomic(&self, shader: AtomicShader) -> Result<Arc<LinkedShader>, GlError> {
        let mut atomics = self.atomics.lock();
        let held = atomics.entry(shader).or_default();
        self.link_once(held, &format!("atomic {shader:?}"), || shader.to_source())
    }
}

impl StageLinker {
    fn link(
        &self,
        kernel: &KernelLinker,
        key: &StageKey,
        stage: LaunchStage,
    ) -> Result<LinkedStage, GlError> {
        let link = |variant: ShaderVariant| {
            let request = ShaderRequest {
                variant,
                info_rows: key.info_rows,
            };
            kernel.link(&self.device, key.piece, request)
        };
        let plan = match stage {
            LaunchStage::Run(plan) => plan,
            LaunchStage::Count(pass) => {
                let variant = ShaderVariant::Count {
                    targets: pass.targets.clone(),
                    width: pass.layout.width,
                };
                let shaders = CountShaders {
                    count: link(variant)?,
                    rise: self.link_tally(TallyShader::Rise)?,
                };
                return Ok(LinkedStage::Count(pass, shaders));
            }
        };
        let direct = plan.direct.iter().map(|pass| {
            let variant = ShaderVariant::Direct {
                targets: pass.targets.clone(),
                is_merged: pass.is_merged,
                is_told: !pass.digits.is_empty(),
            };
            link(variant)
        });
        let direct: Result<Vec<_>, GlError> = direct.collect();
        let log = plan.log.as_ref().map(|pass| {
            let variant = ShaderVariant::Log {
                targets: pass.targets.clone(),
                layout: pass.layout,
                is_packed: pass.is_packed,
            };
            let packing = pass.is_packed.then(|| self.link_packing(pass.layout));
            Ok(LogShaders {
                log: link(variant)?,
                scatter: self.link_scatter(pass.layout)?,
                packing: packing.transpose()?,
            })
        });
        Ok(LinkedStage::Run(LinkedPlan {
            direct: direct?,
            log: log.transpose()?,
            plan,
        }))
    }

    fn link_scatter(&self, layout: LogLayout) -> Result<Arc<LinkedShader>, GlError> {
        let mut scatters = self.scatters.lock();
        let held = scatters.entry(layout).or_default();
        self.link_once(held, &format!("scatter {layout:?}"), || {
            scatter_source(layout)
        })
    }

    fn link_packing(&self, layout: LogLayout) -> Result<PackShaders, GlError> {
        Ok(PackShaders {
            rise: self.link_tally(TallyShader::Rise)?,
            assign: self.link_tally(TallyShader::Assign)?,
            pack: self.link_tally(TallyShader::Pack(layout))?,
        })
    }

    fn link_tally(&self, shader: TallyShader) -> Result<Arc<LinkedShader>, GlError> {
        let mut tallies = self.tallies.lock();
        let held = tallies.entry(shader).or_default();
        self.link_once(held, &format!("tally {shader:?}"), || shader.to_source())
    }

    /// Returns the program in `held`. If it is empty, starts linking `source` and stores the
    /// program there. `name` is the name used when shaders are written to disk.
    fn link_once(
        &self,
        held: &mut Option<Arc<LinkedShader>>,
        name: &str,
        source: impl FnOnce() -> ShaderSource,
    ) -> Result<Arc<LinkedShader>, GlError> {
        if let Some(shader) = held {
            return Ok(shader.clone());
        }
        let source = source();
        self.writer.write_shared(name, &source);
        let shader = Arc::new(LinkedShader::from_source(&self.device, &source)?);
        *held = Some(shader.clone());
        Ok(shader)
    }
}

impl From<Refusal> for ServerError {
    fn from(refusal: Refusal) -> Self {
        ServerError::Launch(LaunchError::from(CompilationError::from(refusal)))
    }
}
