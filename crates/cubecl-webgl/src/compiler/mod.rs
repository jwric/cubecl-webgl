//! Compiles CubeCL kernels to GLSL ES 3.00.
//!
//! A kernel becomes one GLSL function that runs a unit. Loads and stores go through functions that
//! each [`ShaderVariant`] defines differently, so the same body works for every way of running it.

mod atomic_shader;
mod atomic_step;
mod barrier_finder;
mod glsl_compiler;
mod glsl_kernel;
mod glsl_type;
mod glsl_writer;
mod helpers;
mod host_recorder;
mod lower;
mod ops;
mod phased_kernel;
mod piece_splitter;
mod record_log;
mod refusal;
mod shader;
mod state_keeper;
mod store_grouper;
mod tally_shader;
mod words;

pub use atomic_shader::{
    ATOMIC_ROWS, AtomicShader, DIGIT_BITS, DIGIT_TEXELS, FoldKind, NODE_CHILDREN,
};
pub use atomic_step::{AtomicKind, AtomicStep, FoldTarget, REQUEST_ASKED, REQUEST_WORDS};
pub use glsl_compiler::GlslCompiler;
pub use glsl_kernel::GlslKernel;
#[cfg(test)]
pub use helpers::helper_sources;
pub use phased_kernel::{
    CountedSteps, HostCondition, LoopSteps, MAX_ADDED_BINDING_COUNT, PhaseUpdate, PhasedKernel,
    Phases, Step, WhileSteps,
};
pub use record_log::{LogLayout, RecordWidth};
pub use refusal::Refusal;
#[cfg(test)]
pub use shader::FULL_SCREEN;
pub use shader::{
    CENSUS_CLASS_COUNT, LogTargets, MAX_BINDING_COUNT, MAX_FOLD_COUNT, SCATTER_BINDINGS_ROW,
    SCATTER_ROWS, ShaderRequest, ShaderSource, ShaderVariant, SharedTexture, census_class,
    census_class_max, census_source, fold_slot, scatter_source,
};
pub use tally_shader::{TALLY_CHILDREN, TALLY_ROWS, TallyShader};
