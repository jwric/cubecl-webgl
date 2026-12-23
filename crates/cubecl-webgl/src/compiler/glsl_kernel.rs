//! The GLSL of a kernel, or of one piece of a split kernel.

use core::fmt;

use cubecl_ir::settings::Dim3;
use cubecl_server::kernel::BufferIOAttr;

use super::FoldTarget;
use crate::host::{AccessKind, HostProgram};

/// A kernel in GLSL ES 3.00, or one piece of a split kernel, with the accesses the host can
/// evaluate.
#[derive(Debug, Clone)]
pub struct GlslKernel {
    /// Name of the kernel.
    pub name: String,
    /// Units of a cube along each axis.
    pub cube_dim: Dim3,
    /// Visibility of each binding, by position.
    pub io: Vec<BufferIOAttr>,
    /// Declarations of the structs that the kernel's types need.
    pub declarations: String,
    /// Statements that run one unit.
    pub body: String,
    /// Index of the info word where the dynamic metadata starts.
    pub dynamic_meta_word: usize,
    /// Whether the kernel reads the info of the launch.
    pub reads_info: bool,
    /// Number of words the host sets before each phase, or `None` if the kernel isn't split.
    pub phase_word_count: Option<usize>,
    /// Whether the body contains barriers. Its loads must then not see stores that other units make
    /// after the barrier.
    pub waits_within: bool,
    /// Targets of the atomic operations whose results are unused, by position.
    pub folds: Vec<FoldTarget>,
    /// Loads, stores and folded atomic operations.
    pub host: HostProgram,
}

impl GlslKernel {
    /// Returns the bindings the kernel loads from, in order.
    pub fn loaded(&self) -> impl Iterator<Item = usize> {
        self.accessed(AccessKind::Load)
    }

    /// Returns the bindings the kernel stores to, in order.
    pub fn stored(&self) -> impl Iterator<Item = usize> {
        self.accessed(AccessKind::Store)
    }

    /// Returns the positions of the fold targets that the kernel updates, in order.
    pub fn folded(&self) -> impl Iterator<Item = usize> {
        (0..self.folds.len()).filter(|fold| {
            let mut accesses = self.host.accesses.iter();
            accesses.any(|access| access.kind == AccessKind::Fold(*fold))
        })
    }
}

impl GlslKernel {
    fn accessed(&self, kind: AccessKind) -> impl Iterator<Item = usize> {
        (0..self.io.len()).filter(move |binding| {
            let mut accesses = self.host.accesses.iter();
            accesses.any(|access| access.kind == kind && access.buffer == *binding)
        })
    }
}

impl fmt::Display for GlslKernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "// {}\n{}void kernel() {{\n{}}}\n",
            self.name, self.declarations, self.body
        )
    }
}
