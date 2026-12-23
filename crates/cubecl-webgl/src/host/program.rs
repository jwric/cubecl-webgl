//! The part of a kernel that the host evaluates.

use cubecl_ir::Builtin;

use super::{LaunchShape, SiteId};

/// Index of an expression in [`HostProgram::exprs`].
pub type NodeId = usize;

/// Index of a loop in [`HostProgram::loops`].
pub type LoopId = usize;

/// The integers from `min` to `max`, both included.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IntRange {
    pub min: i128,
    pub max: i128,
}

impl IntRange {
    /// Wraps `value` to a 32-bit word, which is signed if the range includes negative numbers. A
    /// value in the range is unchanged.
    pub fn wrapped(&self, value: i128) -> i128 {
        match (self.min <= value && value <= self.max, self.min < 0) {
            (true, _) => value,
            (false, true) => (value as i32).into(),
            (false, false) => (value as u32).into(),
        }
    }

    pub const U32: Self = Self {
        min: 0,
        max: u32::MAX as i128,
    };
    pub const I32: Self = Self {
        min: i32::MIN as i128,
        max: i32::MAX as i128,
    };

    /// A boolean, with `true` as 1.
    pub const TRUTH: Self = Self { min: 0, max: 1 };

    /// Returns whether all of `other` lies in this range.
    pub fn contains(&self, other: &IntRange) -> bool {
        self.min <= other.min && other.max <= self.max
    }
}

/// How the host computes a value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum HostNode {
    Constant(i128),
    /// A CubeCL builtin, such as the unit's position.
    Builtin(Builtin),
    /// The info word at this index.
    InfoWord(usize),
    /// The word of dynamic metadata at `offset` plus the position stored in the info word
    /// `base_word`.
    DynamicMeta {
        /// Index of the info word that holds the base position.
        base_word: usize,
        /// Added to the base position.
        offset: NodeId,
    },
    /// Position of the unit among those that run.
    UnitIndex,
    /// Position of the unit's cube among those that run.
    CubeIndex,
    /// The word at this index of those that the host sets before each phase.
    PhaseWord(usize),
    /// The variable of a counted loop.
    LoopVariable(LoopId),
    Add(NodeId, NodeId),
    Sub(NodeId, NodeId),
    Mul(NodeId, NodeId),
    /// Quotient, rounded toward zero.
    Div(NodeId, NodeId),
    /// Remainder of [`Div`](Self::Div).
    Rem(NodeId, NodeId),
    Min(NodeId, NodeId),
    Max(NodeId, NodeId),
    ShiftLeft(NodeId, NodeId),
    /// Right shift, rounding down.
    ShiftRight(NodeId, NodeId),
    /// Bitwise and.
    And(NodeId, NodeId),
    /// One of two values, depending on a condition.
    Pick(Pick),
    /// Another expression, converted to the type of this one.
    Cast(NodeId),
    /// A value only known on the GPU, and the innermost loop it is computed in. It may change with
    /// every iteration of that loop.
    Unknown(Option<LoopId>),
}

/// A choice between two values.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Pick {
    /// Guards that all hold exactly where the condition is true.
    pub holds: Vec<Guard>,
    /// Guards that all hold exactly where the condition is false.
    pub fails: Vec<Guard>,
    /// Value where the condition is true.
    pub on_true: NodeId,
    /// Value where the condition is false.
    pub on_false: NodeId,
}

impl Pick {
    /// Returns whether the condition is only known on the GPU.
    pub fn is_opaque(&self) -> bool {
        let is_known = |guards: &[Guard]| !guards.contains(&Guard::Opaque);
        !is_known(&self.holds) && !is_known(&self.fails)
    }
}

impl HostNode {
    /// Returns the expressions the value is computed from.
    pub fn operands(&self) -> impl Iterator<Item = NodeId> {
        let compared = match self {
            Self::Pick(pick) => [&pick.holds[..], &pick.fails[..]],
            _ => [&[][..], &[][..]],
        };
        let compared = compared.into_iter().flatten().flat_map(Guard::operands);
        let operands = match self {
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::Div(a, b)
            | Self::Rem(a, b)
            | Self::Min(a, b)
            | Self::Max(a, b)
            | Self::ShiftLeft(a, b)
            | Self::ShiftRight(a, b)
            | Self::And(a, b) => [Some(*a), Some(*b)],
            Self::Pick(pick) => [Some(pick.on_true), Some(pick.on_false)],
            Self::Cast(a) | Self::DynamicMeta { offset: a, .. } => [Some(*a), None],
            Self::Constant(_)
            | Self::Builtin(_)
            | Self::InfoWord(_)
            | Self::UnitIndex
            | Self::CubeIndex
            | Self::PhaseWord(_)
            | Self::LoopVariable(_)
            | Self::Unknown(_) => [None, None],
        };
        operands.into_iter().flatten().chain(compared)
    }
}

/// An expression together with the range of its type.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HostExpr {
    pub node: HostNode,
    /// Range of the expression's type. Arithmetic that leaves it wraps.
    pub range: IntRange,
}

/// How often a loop runs its body.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum LoopCount {
    /// Once for each value of a variable that counts from `start` up to `end`.
    Counted {
        /// First value of the variable.
        start: NodeId,
        /// Exclusive upper bound of the variable.
        end: NodeId,
        /// Increment per iteration.
        step: NodeId,
    },
    /// Until a condition holds that is only known on the GPU.
    Unbounded,
}

/// A loop around an access.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HostLoop {
    /// Number of the loop's operation in the kernel.
    pub operation: u32,
    /// The innermost enclosing loop.
    pub parent: Option<LoopId>,
    /// How often the loop runs its body.
    pub count: LoopCount,
}

/// A condition that an access depends on.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Guard {
    /// `low + margin < high`.
    Less {
        low: NodeId,
        margin: i128,
        high: NodeId,
    },
    /// A condition only known on the GPU.
    Opaque,
}

impl Guard {
    /// Returns the expressions that the condition compares.
    pub fn operands(&self) -> impl Iterator<Item = NodeId> + use<> {
        let operands = match self {
            Self::Less { low, high, .. } => [Some(*low), Some(*high)],
            Self::Opaque => [None, None],
        };
        operands.into_iter().flatten()
    }

    /// Returns the condition with each of its expressions replaced by the one `to` maps it to.
    pub fn renumbered(&self, to: impl Fn(NodeId) -> NodeId) -> Self {
        match self {
            Self::Less { low, margin, high } => Self::Less {
                low: to(*low),
                margin: *margin,
                high: to(*high),
            },
            Self::Opaque => Self::Opaque,
        }
    }
}

/// What an access does to its buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AccessKind {
    Load,
    Store,
    /// An atomic operation whose result is unused, with the index of its `FoldTarget` in the
    /// kernel.
    Fold(usize),
}

/// Stores of one word each to adjacent words, which always execute together.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StoreGroup {
    /// Address of the first word.
    pub first: NodeId,
    /// Number of words, either 2 or 4.
    pub word_count: u32,
}

/// A place in a kernel that reads or writes a buffer.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AccessSite {
    pub id: SiteId,
    pub kind: AccessKind,
    /// Index of the buffer among the kernel's bindings.
    pub buffer: usize,
    /// First word accessed, relative to the start of the binding.
    pub word: NodeId,
    /// Number of words accessed.
    pub word_count: u32,
    /// Whether the first word is a multiple of `word_count` on every unit.
    pub is_aligned: bool,
    /// The group of stores that this one belongs to.
    pub group: Option<StoreGroup>,
    /// Conditions that must all hold for the access to run.
    pub guards: Vec<Guard>,
    /// Enclosing loops, outermost first.
    pub loops: Vec<LoopId>,
    /// The arm of each enclosing branch that contains the access, as (branch number, arm number).
    pub arms: Vec<(u32, u32)>,
}

/// The integer expressions, loops and buffer accesses of a kernel.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct HostProgram {
    /// Expressions used by the accesses, each after its operands.
    pub exprs: Vec<HostExpr>,
    /// Loops that contain an access.
    pub loops: Vec<HostLoop>,
    /// Buffer accesses, in the order of the kernel.
    pub accesses: Vec<AccessSite>,
}

impl HostProgram {
    /// Returns whether the expression `node` can change on a unit while it runs the given `loops`.
    pub fn varies_in(&self, node: NodeId, loops: &[LoopId]) -> bool {
        let mut varies: Vec<bool> = Vec::with_capacity(node + 1);
        for expr in &self.exprs[..=node] {
            let is_new = match &expr.node {
                HostNode::LoopVariable(id) => self.is_within(*id, loops),
                HostNode::Unknown(made_in) => made_in.is_some_and(|id| self.is_within(id, loops)),
                // The condition itself may change between iterations.
                HostNode::Pick(pick) => !loops.is_empty() && pick.is_opaque(),
                _ => false,
            };
            let mut operands = expr.node.operands();
            varies.push(is_new || operands.any(|operand| varies[operand]));
        }
        varies[node]
    }

    /// Returns whether the loop `id` is one of `loops` or nested in one of them.
    fn is_within(&self, id: LoopId, loops: &[LoopId]) -> bool {
        let mut around = core::iter::successors(Some(id), |id| self.loops[*id].parent);
        around.any(|id| loops.contains(&id))
    }

    /// Returns `shape` with zeros for the info and phase words that the program doesn't read.
    /// Launches that only differ in those words run the same way.
    pub fn narrowed(&self, shape: &LaunchShape) -> LaunchShape {
        let nodes = || self.exprs.iter().map(|expr| &expr.node);
        let reads_tables = nodes().any(|node| matches!(node, HostNode::DynamicMeta { .. }));
        let is_info_read = |word: usize| {
            reads_tables
                || nodes().any(|node| matches!(node, HostNode::InfoWord(at) if *at == word))
        };
        let is_phase_read = |word: usize| {
            nodes().any(|node| matches!(node, HostNode::PhaseWord(at) if *at == word))
        };
        LaunchShape {
            info_words: kept(&shape.info_words, is_info_read),
            phase_words: kept(&shape.phase_words, is_phase_read),
            ..shape.clone()
        }
    }
}

/// Returns `words` with zeros in the positions that don't satisfy `is_kept`.
fn kept(words: &[u32], is_kept: impl Fn(usize) -> bool) -> Vec<u32> {
    let numbered = words.iter().enumerate();
    numbered
        .map(|(place, word)| if is_kept(place) { *word } else { 0 })
        .collect()
}
