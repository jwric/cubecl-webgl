//! Compiles a kernel to GLSL, which can happen on any thread, and loads the result on the device's
//! thread.

use std::sync::Arc;

use cubecl_core::Compiler;
use cubecl_ir::DeviceProperties;
use cubecl_server::{
    compiler::{
        ArtifactCompiler, ArtifactId, CompilationError, CompilationRecording, DeviceLoader,
        DirectPreparation,
    },
    kernel::{CompiledKernel, CubeKernel, DebugInformation},
    logging::ServerLogger,
    server::LaunchError,
    validation::{validate_cube_dim, validate_shared_memory, validate_units},
};

use super::kernel_linker::KernelLinker;
use crate::{
    compiler::{GlslCompiler, PhasedKernel},
    host::KeptOrder,
};

/// Compiles kernels to GLSL.
#[derive(Debug)]
pub struct GlslArtifactCompiler {
    properties: Arc<DeviceProperties>,
}

impl GlslArtifactCompiler {
    /// Creates a compiler for a device with these `properties`.
    pub fn new(properties: Arc<DeviceProperties>) -> Self {
        Self { properties }
    }
}

impl ArtifactCompiler for GlslArtifactCompiler {
    type Variant = KeptOrder;
    type Lowered = CompiledKernel<GlslCompiler>;
    type Artifact = PhasedKernel;
    type Stored = ();

    fn compile_ir(
        &self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<KeptOrder>,
        recording: &mut CompilationRecording,
        logger: &ServerLogger,
    ) -> Result<Self::Lowered, LaunchError> {
        validate_cube_dim(&self.properties, &id.kernel)?;
        validate_units(&self.properties, &id.kernel)?;
        let mut compiler = GlslCompiler;
        let mut lowered = CompiledKernel::lower(kernel, recording, |definition| {
            CompiledKernel::compile(kernel, definition, &mut compiler, &id.variant)
        })?;
        let shared_bytes = lowered.repr.as_ref().map(|kernel| kernel.shared_bytes);
        validate_shared_memory(&self.properties, shared_bytes)?;
        lowered.debug_info = logger
            .compilation_source_activated()
            .then(|| DebugInformation::new(compiler.lang_tag(), id.kernel.clone()));
        logger.log_compilation(&lowered);
        Ok(lowered)
    }

    fn compile_artifact(
        &self,
        _id: &ArtifactId<KeptOrder>,
        lowered: Self::Lowered,
    ) -> Result<PhasedKernel, LaunchError> {
        let missing = || CompilationError::Generic {
            reason: "cubecl-webgl does not support kernels written in GLSL already".into(),
            backtrace: cubecl_environment::backtrace::BackTrace::capture(),
        };
        Ok(lowered.repr.ok_or_else(missing)?)
    }
}

/// Loads compiled kernels. Their programs are only linked at launch, because they depend on how the
/// kernel is run.
#[derive(Debug, Clone, Copy)]
pub struct GlslLoader;

impl DeviceLoader for GlslLoader {
    type Compiler = GlslArtifactCompiler;
    type Preparer = DirectPreparation<KeptOrder, PhasedKernel>;
    type Loaded = Arc<KernelLinker>;

    fn load(
        &mut self,
        _id: &ArtifactId<KeptOrder>,
        _prepared: (),
        artifact: &PhasedKernel,
    ) -> Result<Arc<KernelLinker>, CompilationError> {
        Ok(Arc::new(KernelLinker::new(artifact.clone())))
    }
}
