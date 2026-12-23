//! A compiled kernel and its linked programs.

use std::sync::Arc;

use cubecl_environment::{collections::HashMap, sync::Mutex};

use super::{linked_stage::LinkedStage, shader_writer::ShaderWriter};
use crate::{
    compiler::{PhasedKernel, ShaderRequest, ShaderSource, SharedTexture},
    gl::{GlDevice, GlError, GlProgram},
    host::{KeptOrder, LaunchShape},
    launch::{BoundSlice, Counted},
};

/// Maximum number of cached stages per kernel, and of cached orders. A full cache is cleared.
const MAX_STAGE_COUNT: usize = 256;

/// A program and the textures it samples.
#[derive(Debug)]
pub struct LinkedShader {
    /// The program.
    pub program: GlProgram,
    /// Texture for each texture unit, in order.
    pub samplers: Vec<SharedTexture>,
}

impl LinkedShader {
    /// Starts linking the program of `source`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`GlProgram::start`].
    pub fn from_source(device: &Arc<GlDevice>, source: &ShaderSource) -> Result<Self, GlError> {
        let names = source.samplers.iter().map(|(name, _)| name.clone());
        let units: Vec<(String, u32)> = names.zip(0..).collect();
        Ok(Self {
            program: GlProgram::start(device, &source.vertex, &source.fragment, units)?,
            samplers: source
                .samplers
                .iter()
                .map(|(_, sampled)| *sampled)
                .collect(),
        })
    }
}

/// Cache key of a [`LinkedStage`]: everything it depends on.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct StageKey {
    /// Index of the kernel's piece.
    pub piece: usize,
    /// Units that run, with only those parts of the launch that the host reads.
    pub shape: LaunchShape,
    /// Memory of each binding.
    pub slices: Vec<BoundSlice>,
    /// Result of the counting pass.
    pub counted: Counted,
    /// Size of the info block that the programs declare, in rows of four words.
    pub info_rows: usize,
}

/// Cache key of a [`KeptOrder`]: everything it depends on.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct OrderKey {
    /// Units of the launch, with only those parts of it that the host reads.
    pub shape: LaunchShape,
    /// Memory of each binding.
    pub slices: Vec<BoundSlice>,
}

/// Links the programs of one kernel when a launch first needs them, and caches them.
#[derive(Debug)]
pub struct KernelLinker {
    kernel: PhasedKernel,
    /// Programs by piece and request.
    linked: Mutex<HashMap<(usize, ShaderRequest), Arc<LinkedShader>>>,
    stages: Mutex<HashMap<StageKey, Arc<LinkedStage>>>,
    orders: Mutex<HashMap<OrderKey, KeptOrder>>,
    writer: ShaderWriter,
}

impl KernelLinker {
    /// Creates a linker for `kernel` with empty caches.
    pub fn new(kernel: PhasedKernel) -> Self {
        Self {
            kernel,
            linked: Mutex::new(HashMap::new()),
            stages: Mutex::new(HashMap::new()),
            orders: Mutex::new(HashMap::new()),
            writer: ShaderWriter::from_environment(),
        }
    }

    /// Returns the kernel.
    pub fn kernel(&self) -> &PhasedKernel {
        &self.kernel
    }

    /// Returns whether no program has been started yet.
    pub fn is_new(&self) -> bool {
        self.linked.lock().is_empty()
    }

    /// Returns the program that runs the piece with index `piece` as described by `request`. If it
    /// isn't cached, this starts linking it.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`GlProgram::start`].
    pub fn link(
        &self,
        device: &Arc<GlDevice>,
        piece: usize,
        request: ShaderRequest,
    ) -> Result<Arc<LinkedShader>, GlError> {
        let mut linked = self.linked.lock();
        let key = (piece, request);
        if let Some(shader) = linked.get(&key) {
            return Ok(shader.clone());
        }
        let source = self.kernel.pieces[piece].to_shader(&key.1);
        self.writer.write(&self.kernel, piece, &source);
        let shader = Arc::new(LinkedShader::from_source(device, &source)?);
        linked.insert(key, shader.clone());
        Ok(shader)
    }

    /// Drops all cached programs. Those needed by a queued launch are deleted once it has run.
    pub fn release_programs(&self) {
        self.stages.lock().clear();
        self.linked.lock().clear();
    }

    /// Returns the cached order for `key`.
    pub fn linked_order(&self, key: &OrderKey) -> Option<KeptOrder> {
        self.orders.lock().get(key).cloned()
    }

    /// Caches `order` for later launches with the same `key`.
    pub fn link_order(&self, key: OrderKey, order: KeptOrder) {
        let mut orders = self.orders.lock();
        if orders.len() == MAX_STAGE_COUNT {
            orders.clear();
        }
        orders.insert(key, order);
    }

    /// Returns the cached stage for `key`.
    pub fn linked_stage(&self, key: &StageKey) -> Option<Arc<LinkedStage>> {
        self.stages.lock().get(key).cloned()
    }

    /// Caches `stage` for later launches with the same `key`.
    pub fn link_stage(&self, key: StageKey, stage: Arc<LinkedStage>) {
        let mut stages = self.stages.lock();
        if stages.len() == MAX_STAGE_COUNT {
            stages.clear();
        }
        stages.insert(key, stage);
    }
}
