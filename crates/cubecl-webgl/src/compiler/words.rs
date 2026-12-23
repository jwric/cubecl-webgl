//! Conversions between values and the `uint` words of a buffer.

use super::glsl_type::GlslScalar;

impl GlslScalar {
    /// Returns an expression that converts `words`, with one `uint` per lane, to `lanes` scalars.
    pub fn to_value(self, lanes: usize, words: &str) -> String {
        match (self, lanes) {
            (Self::Float, _) => format!("uintBitsToFloat({words})"),
            (Self::Int, 1) => format!("int({words})"),
            (Self::Int, _) => format!("ivec{lanes}({words})"),
            (Self::Bool, 1) => format!("bool({words})"),
            (Self::Bool, _) => format!("bvec{lanes}({words})"),
            (Self::Uint, _) => words.into(),
        }
    }

    /// Returns an expression that converts `value`, with `lanes` scalars, to one `uint` per lane.
    pub fn to_words(self, lanes: usize, value: &str) -> String {
        match (self, lanes) {
            (Self::Float, _) => format!("floatBitsToUint({value})"),
            (Self::Uint, _) => value.into(),
            (_, 1) => format!("uint({value})"),
            _ => format!("uvec{lanes}({value})"),
        }
    }
}
