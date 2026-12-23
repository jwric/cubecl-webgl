//! Atomic operations. If the result is used, the kernel is split at the operation, which runs once
//! every unit has made its request. Otherwise the operation is logged like a store and folded into
//! its word when the piece ends.

use cubecl_ir::prelude::*;

use crate::host::HostFormula;

/// Size of an atomic request in words: the operand, the expected value of a compare-exchange, the
/// word index and the state, which is [`REQUEST_ASKED`] if the unit makes a request. The operation
/// replaces the first with the old value of the word.
pub const REQUEST_WORDS: u32 = 4;

/// State of a request that hasn't been answered.
pub const REQUEST_ASKED: u32 = 2;

/// How an atomic operation computes the new value of a word.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AtomicKind {
    /// Wrapping sum of integers.
    Add,
    /// Sum of floats.
    AddFloat,
    /// Minimum of unsigned integers.
    MinUint,
    /// Minimum of signed integers.
    MinInt,
    /// Minimum of floats.
    MinFloat,
    /// Maximum of unsigned integers.
    MaxUint,
    /// Maximum of signed integers.
    MaxInt,
    /// Maximum of floats.
    MaxFloat,
    /// Bitwise AND.
    And,
    /// Bitwise OR.
    Or,
    /// Bitwise XOR.
    Xor,
    /// The operand.
    Exchange,
    /// The operand if the old value equals the expected one, and the old value otherwise.
    CompareExchange,
}

/// An atomic operation whose result is used. It runs between two pieces of a kernel.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AtomicStep {
    /// Operation to perform.
    pub kind: AtomicKind,
    /// Binding that holds the words.
    pub buffer: usize,
    /// The word all units use, if the host can compute it.
    pub word: Option<HostFormula>,
}

/// The target of atomic operations whose results are unused. Operations on a word commute, so they
/// can run in any order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FoldTarget {
    /// Binding that holds the words.
    pub buffer: usize,
    /// Operation to perform.
    pub kind: AtomicKind,
}

impl AtomicKind {
    /// Returns the name of the GLSL function that computes the new value from the old value, the
    /// operand and the expected value.
    pub fn as_glsl(&self) -> &'static str {
        match self {
            Self::Add => "atomic_add",
            Self::AddFloat => "atomic_add_float",
            Self::MinUint => "atomic_min_uint",
            Self::MinInt => "atomic_min_int",
            Self::MinFloat => "atomic_min_float",
            Self::MaxUint => "atomic_max_uint",
            Self::MaxInt => "atomic_max_int",
            Self::MaxFloat => "atomic_max_float",
            Self::And => "atomic_and",
            Self::Or => "atomic_or",
            Self::Xor => "atomic_xor",
            Self::Exchange => "atomic_exchange",
            Self::CompareExchange => "atomic_compare_exchange",
        }
    }
}

/// How an operation uses an atomic word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtomicEffect {
    /// Reads the word.
    Load,
    /// Writes the word.
    Store,
    /// Updates the word without using its old value. Operations of the same kind can run in any
    /// order.
    Fold,
    /// Reads and writes the word, with no operation of another unit in between.
    Update,
}

/// An operation on an atomic word.
#[derive(Debug, Clone, Copy)]
pub struct AtomicAccess {
    /// How the operation uses the word.
    pub effect: AtomicEffect,
    /// Pointer to the word.
    pub pointer: Value,
}

impl AtomicAccess {
    /// Returns the access made by `operation`, or `None` if it isn't atomic.
    pub fn try_from_operation(ctx: &Context, operation: Ptr<Operation>) -> Option<Self> {
        let name = operation.dyn_op(ctx).get_opid().to_string();
        let is_used = operation.results(ctx).iter().any(|it| it.is_used(ctx));
        let effect = match (name.strip_prefix("atomic.")?, is_used) {
            ("load", _) => AtomicEffect::Load,
            // An exchange with an unused result is a store.
            ("store", _) | ("exchange", false) => AtomicEffect::Store,
            ("compare_exchange_weak", _) | (_, true) => AtomicEffect::Update,
            (_, false) => AtomicEffect::Fold,
        };
        Some(Self {
            effect,
            pointer: *operation.operands(ctx).first()?,
        })
    }
}
