//! The types of a kernel in GLSL ES 3.00.

use core::result::Result;

use cubecl_ir::{
    interfaces::TypedExt,
    prelude::*,
    types::{
        ArrayType, AtomicType, RuntimeArrayType, StructType, VectorType,
        scalar::{Float32Type, FloatFlex32Type},
    },
};

use pliron::printable::Printable;

use super::Refusal;

const WORD_BYTES: usize = 4;

/// A scalar type of GLSL ES 3.00.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GlslScalar {
    Float,
    Int,
    Uint,
    /// Can't be stored in a buffer.
    Bool,
}

/// A member of a struct.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct StructMember {
    pub ty: GlslType,
    /// Offset from the start of the struct.
    pub word_offset: usize,
}

/// A scalar or vector inside a value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GlslLeaf {
    /// Suffix that selects the leaf, appended to the name of the value.
    pub path: String,
    /// Scalar type of the leaf.
    pub scalar: GlslScalar,
    /// Number of scalars in the leaf.
    pub lane_count: usize,
}

/// A type of a kernel and its layout in memory.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum GlslType {
    /// A single scalar.
    Scalar(GlslScalar),
    /// A vector of two to four scalars.
    Vector(GlslScalar, usize),
    /// A fixed-size array.
    Array {
        /// Type of each element.
        element: Box<GlslType>,
        /// Number of elements.
        length: usize,
        /// Distance between the starts of two elements.
        stride_words: usize,
    },
    /// A struct, with its members in order.
    Struct(Vec<StructMember>),
}

impl GlslScalar {
    /// Returns the name of the scalar type.
    pub fn as_glsl(&self) -> &'static str {
        match self {
            Self::Float => "float",
            Self::Int => "int",
            Self::Uint => "uint",
            Self::Bool => "bool",
        }
    }

    /// Returns the prefix of the vector types of this scalar.
    pub fn as_vector_prefix(&self) -> &'static str {
        match self {
            Self::Float => "vec",
            Self::Int => "ivec",
            Self::Uint => "uvec",
            Self::Bool => "bvec",
        }
    }

    /// Returns the literal for zero, or `false`.
    pub fn as_zero(&self) -> &'static str {
        match self {
            Self::Float => "0.0",
            Self::Int => "0",
            Self::Uint => "0u",
            Self::Bool => "false",
        }
    }

    /// Converts the scalar type `ty`.
    ///
    /// # Errors
    ///
    /// [`Refusal::Type`] if GLSL ES 3.00 has no equivalent.
    pub fn try_from_ir(ctx: &Context, ty: TypeHandle) -> Result<Self, Refusal> {
        let deref = ty.deref(ctx);
        let is_float = deref.is::<Float32Type>() || deref.is::<FloatFlex32Type>();
        let is_word = ty.is_int_of_width(ctx, 8 * WORD_BYTES) || ty.is_index(ctx);
        match (is_float, is_word, ty.is_bool(ctx)) {
            (true, _, _) => Ok(Self::Float),
            (_, true, _) if ty.is_signed_int(ctx) => Ok(Self::Int),
            (_, true, _) => Ok(Self::Uint),
            (_, _, true) => Ok(Self::Bool),
            _ => Err(Refusal::Type(ty.disp(ctx).to_string())),
        }
    }
}

impl GlslType {
    /// Converts the type `ty`.
    ///
    /// # Errors
    ///
    /// The [`Refusal`] of the first part that GLSL ES 3.00 or a buffer of 32-bit words can't
    /// represent.
    pub fn try_from_ir(ctx: &Context, ty: TypeHandle) -> Result<Self, Refusal> {
        let deref = ty.deref(ctx);
        if let Some(vector) = deref.downcast_ref::<VectorType>() {
            let scalar = GlslScalar::try_from_ir(ctx, vector.inner)?;
            return match vector.vectorization {
                1 => Ok(Self::Scalar(scalar)),
                lanes @ 2..=4 => Ok(Self::Vector(scalar, lanes)),
                _ => Err(Refusal::Type(ty.disp(ctx).to_string())),
            };
        }
        if let Some(array) = deref.downcast_ref::<ArrayType>() {
            return Self::array_from_ir(ctx, array.inner, array.length);
        }
        if let Some(array) = deref.downcast_ref::<RuntimeArrayType>() {
            // The length belongs to the binding, and nothing reads it from the type.
            return Self::array_from_ir(ctx, array.inner, 0);
        }
        if let Some(fields) = deref.downcast_ref::<StructType>() {
            let members = fields.fields.iter().map(|field| {
                Ok(StructMember {
                    ty: Self::try_from_ir(ctx, field.ty)?,
                    word_offset: field.offset as usize / WORD_BYTES,
                })
            });
            return Ok(Self::Struct(members.collect::<Result<_, Refusal>>()?));
        }
        if let Some(atomic) = deref.downcast_ref::<AtomicType>() {
            let scalar = GlslScalar::try_from_ir(ctx, atomic.inner);
            return scalar
                .map(Self::Scalar)
                .map_err(|_| Refusal::Atomic(ty.disp(ctx).to_string()));
        }
        GlslScalar::try_from_ir(ctx, ty).map(Self::Scalar)
    }

    /// Returns the scalar type of a scalar or vector, or `None` for other types.
    pub fn scalar(&self) -> Option<GlslScalar> {
        match self {
            Self::Scalar(scalar) | Self::Vector(scalar, _) => Some(*scalar),
            Self::Array { .. } | Self::Struct(_) => None,
        }
    }

    /// Returns the number of lanes of a vector, or 1 for other types.
    pub fn lanes(&self) -> usize {
        match self {
            Self::Vector(_, lanes) => *lanes,
            _ => 1,
        }
    }

    /// Returns the size of a value in words.
    pub fn word_count(&self) -> usize {
        match self {
            Self::Scalar(_) => 1,
            Self::Vector(_, lanes) => *lanes,
            Self::Array {
                length,
                stride_words,
                ..
            } => length * stride_words,
            Self::Struct(members) => {
                let ends = members
                    .iter()
                    .map(|member| member.word_offset + member.ty.word_count());
                ends.max().unwrap_or(0)
            }
        }
    }

    /// Returns the suffix that selects element `index` of an array.
    ///
    /// GLSL ES 3.00 has no arrays of arrays, so an array inside an array is wrapped in a struct.
    /// Other arrays are left unwrapped: NVIDIA's compiler may return an old value when an array
    /// inside a struct is read at a constant index after a store at a variable index.
    pub fn element_path(&self, index: &str) -> String {
        match self {
            Self::Array { element, .. } if element.is_array() => format!("[{index}].e"),
            _ => format!("[{index}]"),
        }
    }

    /// Returns whether the type is an array.
    pub fn is_array(&self) -> bool {
        matches!(self, Self::Array { .. })
    }

    /// Returns the scalars and vectors that make up a value, in order.
    pub fn leaves(&self) -> Vec<GlslLeaf> {
        let below = |path: String, ty: &Self| {
            let leaves = ty.leaves().into_iter();
            leaves.map(move |leaf| GlslLeaf {
                path: format!("{path}{}", leaf.path),
                ..leaf
            })
        };
        match self {
            Self::Scalar(scalar) | Self::Vector(scalar, _) => vec![GlslLeaf {
                path: String::new(),
                scalar: *scalar,
                lane_count: self.lanes(),
            }],
            Self::Array {
                element, length, ..
            } => (0..*length)
                .flat_map(|position| below(self.element_path(&position.to_string()), element))
                .collect(),
            Self::Struct(members) => {
                let members = members.iter().enumerate();
                members
                    .flat_map(|(position, member)| below(format!(".m{position}"), &member.ty))
                    .collect()
            }
        }
    }

    /// Returns whether the type contains a `bool`, which can't be stored in a buffer.
    pub fn holds_bool(&self) -> bool {
        match self {
            Self::Scalar(scalar) | Self::Vector(scalar, _) => *scalar == GlslScalar::Bool,
            Self::Array { element, .. } => element.holds_bool(),
            Self::Struct(members) => members.iter().any(|member| member.ty.holds_bool()),
        }
    }
}

impl GlslType {
    fn array_from_ir(ctx: &Context, inner: TypeHandle, length: usize) -> Result<Self, Refusal> {
        Ok(Self::Array {
            element: Box::new(Self::try_from_ir(ctx, inner)?),
            length,
            stride_words: inner
                .try_size(ctx)
                .unwrap_or(WORD_BYTES)
                .div_ceil(WORD_BYTES),
        })
    }
}
