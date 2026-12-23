//! The kernels that the fuzz tests generate, as values.
//!
//! All numbers are `u32`. A kernel has six bindings: a table and an input that it only loads from,
//! a buffer that it updates in place, an output that it only stores to, counters for atomic
//! operations, and notes in which the units record what those operations return.

/// A binding of the kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Binding {
    /// Read-only scalars: a permutation of the units, followed by random numbers.
    Table,
    /// Read-only.
    Input,
    /// Loaded from and stored to. Each element belongs to one unit.
    InPlace,
    /// Never loaded from. If several units store to a word, the last one determines its value.
    Output,
    /// Scalars that any unit may access at any time with atomic operations.
    Counters,
    /// Scalars that record what the atomic operations of each unit returned. Never loaded from.
    Notes,
}

/// The bindings that are not used for atomic operations or notes.
pub const BINDINGS: [Binding; 4] = [
    Binding::Table,
    Binding::Input,
    Binding::InPlace,
    Binding::Output,
];

/// One of CubeCL's position constants, such as `ABSOLUTE_POS_X` for [`Self::AbsoluteX`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Position {
    Absolute,
    AbsoluteX,
    AbsoluteY,
    Unit,
    UnitX,
    UnitY,
    Cube,
    CubeX,
    CubeY,
}

/// An operation on two numbers. Addition, subtraction and multiplication wrap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryKind {
    Add,
    Sub,
    Mul,
    /// The divisor is never zero.
    Div,
    /// The divisor is never zero.
    Rem,
    Min,
    Max,
    And,
    Or,
    Xor,
    /// The shift is below 32.
    ShiftLeft,
    /// The shift is below 32.
    ShiftRight,
    SignedMin,
    SignedMax,
    /// The divisor is positive.
    SignedDiv,
    /// The divisor is positive.
    SignedRem,
}

/// A comparison of two numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComparisonKind {
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    Equal,
    NotEqual,
    SignedLess,
    SignedGreaterEqual,
}

/// An expression for a number.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Expr {
    Constant(u32),
    /// The scalar passed to the launch.
    Scalar,
    /// The number of elements in a binding.
    Length(Binding),
    /// The number of units per cube.
    CubeDim,
    Position(Position),
    /// The variable of the enclosing loop with this id.
    Loop(u32),
    Variable(u32),
    /// An element of the unit's private array. The index is taken modulo the array's length.
    Array(Box<Expr>),
    /// One lane of an element of a binding.
    Load {
        place: Box<Place>,
        /// Taken modulo the number of lanes.
        lane: u32,
    },
    /// An element of the cube's shared memory.
    Shared(Box<SharedPlace>),
    Binary(BinaryKind, Box<Expr>, Box<Expr>),
    /// The first number if the condition holds, otherwise the second one.
    Select(Box<Condition>, Box<Expr>, Box<Expr>),
}

/// A boolean expression.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Condition {
    Compare(ComparisonKind, Expr, Expr),
    And(Box<Condition>, Box<Condition>),
    Or(Box<Condition>, Box<Condition>),
    Not(Box<Condition>),
}

/// How elements are divided among `units` units that own `items` elements each.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Partition {
    /// `unit * items + item`.
    Block,
    /// `item * units + unit`.
    Interleaved,
    /// `(units - 1 - unit) * items + item`.
    Reversed,
    /// `table[unit] * items + item`.
    Permuted,
    /// `(x + width * (y + rows * z)) * items + item`, where `x`, `y` and `z` are the unit's
    /// position in the launch. The rows span cubes. Units past `width` own nothing.
    Rows {
        /// Number of units per row that own elements.
        width: u32,
    },
    /// `z + layers * (y + rows * x) + item * units`, with the axes in the opposite order of
    /// [`Self::Rows`].
    Columns,
}

/// The unit that owns an element.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Owner {
    /// This unit, by its absolute position.
    Me,
    /// This unit, with its position computed from those of its cube and of the unit in the cube.
    MeFromParts,
    /// The unit of this cube at this position, modulo the number of units per cube.
    Neighbour(Expr),
}

/// An element of a binding.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Place {
    /// One of the elements that a unit owns.
    Owned {
        binding: Binding,
        partition: Partition,
        owner: Owner,
        /// Index among the elements of the owner, less than [`Program::items`].
        item: Expr,
        /// Whether the element is accessed through a slice of the owner's elements.
        is_sliced: bool,
    },
    /// Any element, with an index that wraps around.
    Wrapped {
        binding: Binding,
        /// Taken modulo the length of the binding.
        index: Expr,
    },
    /// Any element, with an index that is clamped.
    Clamped {
        binding: Binding,
        /// The last element is used if this is out of bounds.
        index: Expr,
    },
}

/// An element of a cube's shared memory.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SharedPlace {
    /// One of the elements that this unit owns.
    Owned {
        /// How the elements are divided among the units of a cube. Never [`Partition::Permuted`].
        partition: Partition,
        /// Index among the elements of the unit, less than [`Program::shared_items`].
        item: Expr,
    },
    /// The element at this index modulo the length of the memory.
    Wrapped(Expr),
}

/// How a store is kept in bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BoundsKind {
    /// The element is always in bounds, so there is no check.
    Trusted,
    /// A condition skips the store if the element is out of bounds.
    Skipped,
    /// A store out of bounds goes to the last element instead.
    Clamped,
}

/// An atomic operation on a word. All except `Store` return the previous value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AtomicOp {
    Load,
    Store,
    Exchange,
    /// Sets the word if it contains the expected value.
    CompareExchange,
    Add,
    Sub,
    Min,
    Max,
    And,
    Or,
    Xor,
}

impl AtomicOp {
    /// Returns the new value of a word that contains `held`.
    pub fn apply(&self, held: u32, value: u32, compare: u32) -> u32 {
        match self {
            Self::Load => held,
            Self::Store | Self::Exchange => value,
            Self::CompareExchange if held == compare => value,
            Self::CompareExchange => held,
            Self::Add => held.wrapping_add(value),
            Self::Sub => held.wrapping_sub(value),
            Self::Min => held.min(value),
            Self::Max => held.max(value),
            Self::And => held & value,
            Self::Or => held | value,
            Self::Xor => held ^ value,
        }
    }

    /// Returns the kind of operation that this one always commutes with, or `None`. `Add` stands
    /// for both `Add` and `Sub`.
    pub fn family(&self) -> Option<Self> {
        match self {
            Self::Load | Self::Store | Self::Exchange | Self::CompareExchange => None,
            Self::Add | Self::Sub => Some(Self::Add),
            other => Some(*other),
        }
    }
}

/// The memory of an atomic operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AtomicMemory {
    /// The binding [`Binding::Counters`].
    Counters,
    /// The cube's shared memory.
    Shared,
}

/// An atomic operation with its operands.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AtomicStep {
    pub op: AtomicOp,
    pub memory: AtomicMemory,
    /// Taken modulo the number of words.
    pub index: Expr,
    pub value: Expr,
    /// The expected value of a compare-exchange.
    pub compare: Expr,
    /// Whether the unit records the returned value.
    pub is_noted: bool,
    /// The variable that the returned value is assigned to. Requires `is_noted`.
    pub variable: Option<u32>,
}

/// A statement of a kernel.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Statement {
    Atomic(AtomicStep),
    Assign {
        variable: u32,
        value: Expr,
    },
    /// Sets an element of the unit's private array. The index is taken modulo the array's length.
    SetArray {
        index: Expr,
        value: Expr,
    },
    /// Stores to an element. Lane `n` receives the value plus `n` times [`LANE_STEP`].
    Store {
        place: Place,
        value: Expr,
        bounds: BoundsKind,
    },
    /// Stores to consecutive elements in the same way as [`Store`](Self::Store), with a statement
    /// for each. Elements past the end of the binding are left out, which this runtime does by
    /// itself.
    StoreRow {
        /// The first element of the row.
        place: Place,
        /// Number of elements at the start of the row that are not stored.
        skipped: u32,
        /// The values of the elements after those.
        values: Vec<Expr>,
    },
    StoreShared {
        place: SharedPlace,
        value: Expr,
    },
    If {
        condition: Condition,
        then: Vec<Statement>,
        otherwise: Vec<Statement>,
    },
    /// Runs the body for each number from `start` to `end`, exclusive.
    For {
        /// The id that [`Expr::Loop`] refers to.
        id: u32,
        start: Expr,
        end: Expr,
        step: u32,
        body: Vec<Statement>,
    },
    /// Like [`For`](Self::For), but written as a `loop` with a break. The variable counts up from
    /// zero, and `end` is evaluated in each iteration.
    While {
        /// The id that [`Expr::Loop`] refers to.
        id: u32,
        end: Expr,
        body: Vec<Statement>,
    },
    Break,
    Continue,
    /// Ends the unit.
    Terminate,
    /// Waits for the other units of the cube and makes their stores visible.
    Barrier,
}

/// Difference between two consecutive lanes of a stored element.
pub const LANE_STEP: u32 = 0x0101_0101;

/// A kernel.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Program {
    /// Number of elements that each unit owns in a binding.
    pub items: u32,
    /// Number of elements that each unit owns in shared memory.
    pub shared_items: u32,
    /// Number of words for atomic operations in each cube's shared memory.
    pub shared_counters: u32,
    /// Maximum number of notes per unit.
    pub notes: u32,
    /// Number of variables, which start at zero.
    pub variable_count: u32,
    /// Length of the unit's private array, which starts with zeros.
    pub array_length: u32,
    /// Whether the kernel is launched with CubeCL's bounds checks.
    pub is_checked: bool,
    /// Number of units per cube.
    pub cube_units: u32,
    pub body: Vec<Statement>,
}

/// Returns `block` with each expression replaced by the result of `change`, innermost ones first.
pub fn with_numbers(block: &[Statement], change: &mut dyn FnMut(Expr) -> Expr) -> Vec<Statement> {
    let statements = block.iter().map(|statement| match statement.clone() {
        Statement::Atomic(step) => Statement::Atomic(AtomicStep {
            index: number(step.index, change),
            value: number(step.value, change),
            compare: number(step.compare, change),
            ..step
        }),
        Statement::Assign { variable, value } => Statement::Assign {
            variable,
            value: number(value, change),
        },
        Statement::SetArray { index, value } => Statement::SetArray {
            index: number(index, change),
            value: number(value, change),
        },
        Statement::Store {
            place: at,
            value,
            bounds,
        } => Statement::Store {
            place: place(at, change),
            value: number(value, change),
            bounds,
        },
        Statement::StoreRow {
            place: at,
            skipped,
            values,
        } => Statement::StoreRow {
            place: place(at, change),
            skipped,
            values: values.into_iter().map(|it| number(it, change)).collect(),
        },
        Statement::StoreShared { place, value } => Statement::StoreShared {
            place: shared_place(place, change),
            value: number(value, change),
        },
        Statement::If {
            condition: held,
            then,
            otherwise,
        } => Statement::If {
            condition: condition(held, change),
            then: with_numbers(&then, change),
            otherwise: with_numbers(&otherwise, change),
        },
        Statement::For {
            id,
            start,
            end,
            step,
            body,
        } => Statement::For {
            id,
            start: number(start, change),
            end: number(end, change),
            step,
            body: with_numbers(&body, change),
        },
        Statement::While { id, end, body } => Statement::While {
            id,
            end: number(end, change),
            body: with_numbers(&body, change),
        },
        still => still,
    });
    statements.collect()
}

/// Returns whether an expression in `block` loads from `binding`.
pub fn loads_from(block: &[Statement], binding: Binding) -> bool {
    let mut is_found = false;
    with_numbers(block, &mut |expr| {
        if let Expr::Load { place, .. } = &expr {
            is_found |= place.binding() == binding;
        }
        expr
    });
    is_found
}

impl Place {
    pub fn binding(&self) -> Binding {
        match self {
            Self::Owned { binding, .. }
            | Self::Wrapped { binding, .. }
            | Self::Clamped { binding, .. } => *binding,
        }
    }
}

fn boxed(expr: Expr, change: &mut dyn FnMut(Expr) -> Expr) -> Box<Expr> {
    Box::new(number(expr, change))
}

/// Returns `expr` with each expression inside it, and then itself, replaced by the result of
/// `change`.
pub fn number(expr: Expr, change: &mut dyn FnMut(Expr) -> Expr) -> Expr {
    let inside = match expr {
        Expr::Array(index) => Expr::Array(boxed(*index, change)),
        Expr::Load { place: at, lane } => Expr::Load {
            place: Box::new(place(*at, change)),
            lane,
        },
        Expr::Shared(at) => Expr::Shared(Box::new(shared_place(*at, change))),
        Expr::Binary(kind, a, b) => Expr::Binary(kind, boxed(*a, change), boxed(*b, change)),
        Expr::Select(held, a, b) => Expr::Select(
            Box::new(condition(*held, change)),
            boxed(*a, change),
            boxed(*b, change),
        ),
        leaf => leaf,
    };
    change(inside)
}

fn condition(held: Condition, change: &mut dyn FnMut(Expr) -> Expr) -> Condition {
    let mut inner = |held: Box<Condition>| Box::new(condition(*held, change));
    match held {
        Condition::And(a, b) => Condition::And(inner(a), inner(b)),
        Condition::Or(a, b) => Condition::Or(inner(a), inner(b)),
        Condition::Not(a) => Condition::Not(inner(a)),
        Condition::Compare(kind, a, b) => {
            Condition::Compare(kind, number(a, change), number(b, change))
        }
    }
}

fn place(at: Place, change: &mut dyn FnMut(Expr) -> Expr) -> Place {
    match at {
        Place::Owned {
            binding,
            partition,
            owner,
            item,
            is_sliced,
        } => Place::Owned {
            binding,
            partition,
            owner: match owner {
                Owner::Neighbour(place) => Owner::Neighbour(number(place, change)),
                me => me,
            },
            item: number(item, change),
            is_sliced,
        },
        Place::Wrapped { binding, index } => Place::Wrapped {
            binding,
            index: number(index, change),
        },
        Place::Clamped { binding, index } => Place::Clamped {
            binding,
            index: number(index, change),
        },
    }
}

fn shared_place(at: SharedPlace, change: &mut dyn FnMut(Expr) -> Expr) -> SharedPlace {
    match at {
        SharedPlace::Owned { partition, item } => SharedPlace::Owned {
            partition,
            item: number(item, change),
        },
        SharedPlace::Wrapped(index) => SharedPlace::Wrapped(number(index, change)),
    }
}
