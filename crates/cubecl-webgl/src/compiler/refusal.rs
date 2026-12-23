//! Errors for kernels this runtime can't run.

use cubecl_environment::backtrace::BackTrace;
use cubecl_server::compiler::CompilationError;
use thiserror::Error;

/// The reason a kernel or a launch isn't supported.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Error)]
pub enum Refusal {
    /// Barriers.
    #[error("barriers")]
    Barrier,
    /// Atomic operations and types.
    #[error("atomics ({0})")]
    Atomic(String),
    /// Plane operations.
    #[error("plane operations ({0})")]
    Plane(String),
    /// Cooperative matrices.
    #[error("cooperative matrices ({0})")]
    Matrix(String),
    /// Complex numbers.
    #[error("complex numbers ({0})")]
    Complex(String),
    /// A type that isn't made of 32-bit words, or that GLSL ES 3.00 doesn't have.
    #[error("the type {0}")]
    Type(String),
    /// A pointer that the compiler can't trace to its memory.
    #[error("pointers picked at run time ({0})")]
    Pointer(String),
    /// Any other operation.
    #[error("the operation {0}")]
    Operation(String),
    /// An array that has to be held in the shader and is too large for drivers to compile in time.
    #[error("an array of {word_count} words moved as one value")]
    LargeValue {
        /// Size of the array.
        word_count: usize,
    },
    /// Units that load their own stores in more ways than splitting the kernel could resolve.
    #[error("loads of a unit's own stores that {round_count} rounds of cuts leave out of order")]
    LoadAfterStore {
        /// Number of times the kernel was split again.
        round_count: usize,
    },
    /// More textures than a fragment shader can sample.
    #[error("{count} bindings loaded from at once")]
    TooManyTextures {
        /// Number of bindings.
        count: usize,
    },
    /// More stores by one unit than a pass can log.
    #[error("{store_count} stores by one unit")]
    TooManyStores {
        /// Upper bound on the stores of a unit.
        store_count: u64,
    },
    /// A binding that doesn't start at a texel boundary.
    #[error("a binding that starts {offset_bytes} bytes into its memory")]
    Misaligned {
        /// Offset of the binding.
        offset_bytes: u64,
    },
    /// A loop that exceeds the limit on passes.
    #[error("a loop with a barrier that goes on after {run_count} passes")]
    EndlessLaunch {
        /// Number of passes that ran.
        run_count: u32,
    },
    /// More units than a pass can number.
    #[error("a launch of {unit_count} units")]
    TooManyUnits {
        /// Number of units.
        unit_count: u64,
    },
    /// More shapes, strides and scalars than fit in a uniform block.
    #[error("{size_bytes} bytes of shapes, strides and scalars")]
    LongInfo {
        /// Size of the shapes, strides and scalars.
        size_bytes: usize,
    },
}

impl Refusal {
    /// Returns the refusal for the operation `name`, which has no GLSL implementation here.
    pub fn from_operation(name: &str) -> Self {
        let dialect = name.split('.').next().unwrap_or(name);
        let is_complex = name.starts_with("math.c_");
        match (dialect, is_complex) {
            ("atomic", _) => Self::Atomic(name.into()),
            ("plane", _) if name.starts_with("plane.atomic") => Self::Atomic(name.into()),
            ("barrier" | "sync", _) => Self::Barrier,
            ("plane", _) => Self::Plane(name.into()),
            ("matrix" | "ssa_matrix" | "tma", _) => Self::Matrix(name.into()),
            (_, true) => Self::Complex(name.into()),
            _ => Self::Operation(name.into()),
        }
    }
}

impl From<Refusal> for CompilationError {
    fn from(refusal: Refusal) -> Self {
        CompilationError::UnsupportedInstruction {
            reason: format!("cubecl-webgl does not support {refusal}"),
            backtrace: BackTrace::capture(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_operation_is_refused_by_its_feature() {
        let named = |name: &str| Refusal::from_operation(name);
        assert!(matches!(named("atomic.add"), Refusal::Atomic(_)));
        assert!(matches!(named("plane.sum"), Refusal::Plane(_)));
        let uniform = named("plane.atomic_uniform_load");
        assert!(matches!(uniform, Refusal::Atomic(_)));
        assert!(matches!(named("math.c_abs"), Refusal::Complex(_)));
        assert!(matches!(named("asm.inline"), Refusal::Operation(_)));
        assert_eq!(named("sync.barrier"), Refusal::Barrier);
    }

    #[test]
    fn a_refusal_names_the_runtime_and_the_feature() {
        let error = CompilationError::from(Refusal::Barrier).to_string();
        assert!(error.contains("cubecl-webgl does not support barriers"));
    }
}
