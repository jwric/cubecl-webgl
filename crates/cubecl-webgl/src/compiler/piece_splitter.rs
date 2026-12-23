//! Decides where a kernel is split into pieces, and what each unit saves between them.

use std::collections::BTreeSet;

use cubecl_ir::{
    AddressSpace,
    dialect::{
        branch::{ReturnOp, UnreachableOp, WhileOp},
        memory::{DeclareVariableOp, IndexOp, StructFieldOp},
        plane::{AtomicUniformLoadOp, UniformLoadOp},
        synchronization::{SyncOp, SyncScope},
    },
    interfaces::{Deterministic, side_effects::MemoryEffectsOp},
    prelude::*,
};
use hashbrown::{HashMap, HashSet};
use itertools::Itertools;
use pliron::{basic_block::BasicBlock, builtin::ops::FuncOp, linked_list::ContainsLinkedList};

use super::{
    AtomicStep, MAX_FOLD_COUNT,
    atomic_step::{AtomicAccess, AtomicEffect},
    barrier_finder::BarrierFinder,
    glsl_type::{GlslScalar, GlslType},
    phased_kernel::{CountedSteps, HostCondition, LoopSteps, PhaseUpdate, Step, WhileSteps},
};
use crate::host::{HostFormula, IntRange, KeptOrder, OrderCut};

/// Index into the items that units save between pieces.
pub type ItemId = usize;

const TEXEL_WORDS: u32 = 4;
/// Upper bound on the operations that are run again to recompute a value instead of saving it.
const MAX_RECOMPUTED_OPS: usize = 24;
/// Upper bound on the total size of a unit's large shader variables. Drivers take seconds to
/// compile a program with more: 256 words take 0.2 s, and 2048 take up to 17 s.
pub const MAX_LOCAL_WORDS: u32 = 256;
/// Size from which a variable counts as large.
const MIN_LARGE_WORDS: u32 = 17;

/// Scope of a variable that is kept in a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryOwner {
    /// One copy per cube, shared by its units.
    Cube,
    /// One copy per unit.
    Unit,
}

/// Location of a variable that is kept in a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KeptPlace {
    /// Scope of the variable.
    pub owner: MemoryOwner,
    /// First word, relative to the start of the memory of its cube or unit.
    pub first_word: u32,
}

/// The splits of a kernel, and the variables that are kept in buffers.
#[derive(Debug, Clone, Default)]
pub struct CutSurvey {
    /// Number of each operation, in the order of the kernel.
    numbers: HashMap<Ptr<Operation>, u32>,
    /// Every operation, by number.
    operations: Vec<Ptr<Operation>>,
    /// Operations that split the kernel or contain one that does.
    cuts: HashSet<Ptr<Operation>>,
    /// Operations with a split right before them. The value is the last operation that has to come
    /// before the split.
    cuts_before: HashMap<Ptr<Operation>, u32>,
    /// Location of each variable that is kept in a buffer, by pointer.
    kept: HashMap<Value, KeptPlace>,
    /// Shared memory per cube, a whole number of texels.
    cube_words: u32,
    /// Buffer memory per unit, a whole number of texels.
    unit_words: u32,
    /// Total size of a unit's large shader variables.
    local_words: u32,
    /// Whether a unit can return anywhere other than at the end of the kernel.
    returns_early: bool,
    /// Atomic operations that are logged like stores.
    folds: HashSet<Ptr<Operation>>,
    /// Distinct targets of the logged atomic operations: the pointer to the variable or binding,
    /// and the name of the operation.
    fold_targets: HashSet<(Value, String)>,
    /// Whether an atomic operation runs between two pieces.
    asks: bool,
    /// Whether a barrier stays inside a piece.
    waits_within: bool,
}

/// Properties of the kernel that decide where it is split.
#[derive(Debug, Clone, Copy)]
struct CutKernel<'a> {
    /// Whether a cube has a single unit.
    is_alone: bool,
    /// Whether the kernel writes to atomic words.
    writes_atomics: bool,
    /// Barriers that need a split.
    barriers: &'a HashSet<Ptr<Operation>>,
}

impl CutSurvey {
    /// Surveys the kernel with body `block`, including the splits that `order` asks for. If
    /// `is_alone`, cubes have a single unit, so barriers need no split and shared memory is private
    /// to the unit.
    ///
    /// # Assumptions
    ///
    /// - `order` was computed for this kernel.
    pub fn new(ctx: &Context, block: Ptr<BasicBlock>, is_alone: bool, order: &KeptOrder) -> Self {
        let mut survey = Self::default();
        let barriers = match is_alone {
            true => HashSet::new(),
            false => BarrierFinder::new(ctx).find(block),
        };
        let kernel = CutKernel {
            is_alone,
            writes_atomics: writes_atomics(ctx, block),
            barriers: &barriers,
        };
        survey_block(ctx, block, kernel, &mut survey);
        for cut in &order.cuts {
            survey_order_cut(ctx, cut, &mut survey);
        }
        survey
    }

    /// Returns the number of `operation`.
    pub fn number_of(&self, operation: Ptr<Operation>) -> u32 {
        self.numbers.get(&operation).copied().unwrap_or_default()
    }

    /// Returns whether `operation` splits the kernel or contains an operation that does.
    pub fn is_cut(&self, operation: Ptr<Operation>) -> bool {
        self.cuts.contains(&operation)
    }

    /// Returns whether `operation` is an atomic operation that is logged like a store.
    pub fn is_folded(&self, operation: Ptr<Operation>) -> bool {
        self.folds.contains(&operation)
    }

    /// Returns whether a piece that starts at operation number `first` ends right before
    /// `operation`.
    pub fn is_cut_before(&self, operation: Ptr<Operation>, first: u32) -> bool {
        let cut = self.cuts_before.get(&operation);
        cut.is_some_and(|earlier| first <= *earlier)
    }

    /// Returns whether the kernel is split.
    pub fn has_cuts(&self) -> bool {
        !self.cuts.is_empty() || !self.cuts_before.is_empty()
    }

    /// Returns whether the kernel is split or keeps variables in buffers.
    pub fn is_phased(&self) -> bool {
        self.has_cuts() || self.cube_words > 0 || self.unit_words > 0
    }

    /// Returns whether an atomic operation runs between two pieces.
    pub fn has_requests(&self) -> bool {
        self.asks
    }

    /// Returns whether a barrier stays inside a piece.
    pub fn waits_within(&self) -> bool {
        self.waits_within
    }

    /// Returns whether the kernel is phased and has units that can return early.
    pub fn is_left_early(&self) -> bool {
        self.is_phased() && self.returns_early
    }

    /// Returns the location of the variable at `pointer`, or `None` if it isn't kept in a buffer.
    pub fn place_of(&self, pointer: &Value) -> Option<KeptPlace> {
        self.kept.get(pointer).copied()
    }

    /// Returns the buffer memory of each cube or unit, in words.
    pub fn words_of(&self, owner: MemoryOwner) -> u32 {
        match owner {
            MemoryOwner::Cube => self.cube_words,
            MemoryOwner::Unit => self.unit_words,
        }
    }
}

/// Surveys the operations of `block`, and returns whether one of them splits the kernel.
fn survey_block(
    ctx: &Context,
    block: Ptr<BasicBlock>,
    kernel: CutKernel<'_>,
    survey: &mut CutSurvey,
) -> bool {
    let operations: Vec<_> = block.deref(ctx).iter(ctx).collect();
    let mut holds_cut = false;
    for operation in operations {
        holds_cut |= survey_operation(ctx, operation, kernel, survey);
    }
    holds_cut
}

fn survey_operation(
    ctx: &Context,
    operation: Ptr<Operation>,
    kernel: CutKernel<'_>,
    survey: &mut CutSurvey,
) -> bool {
    survey
        .numbers
        .insert(operation, survey.operations.len() as u32);
    survey.operations.push(operation);
    if let Some(variable) = operation.as_op::<DeclareVariableOp>(ctx) {
        survey_variable(ctx, &variable, kernel.is_alone, survey);
    }
    survey.returns_early |= is_early_return(ctx, operation);
    let atomic = AtomicAccess::try_from_operation(ctx, operation);
    let atomic = atomic.filter(|access| !kernel.is_alone || !is_own(ctx, access.pointer));
    let is_folded = atomic.is_some_and(|access| {
        access.effect == AtomicEffect::Fold && survey_fold(ctx, operation, access.pointer, survey)
    });
    survey.folds.extend(is_folded.then_some(operation));
    let asks = atomic.is_some_and(|access| match access.effect {
        AtomicEffect::Load | AtomicEffect::Store => false,
        AtomicEffect::Fold => !is_folded,
        AtomicEffect::Update => true,
    });
    survey.asks |= asks;
    let is_needed = kernel.barriers.contains(&operation);
    survey.waits_within |= !kernel.is_alone && !is_needed && waits_for_others(ctx, operation);
    let mut is_cut = asks || is_needed;
    is_cut |= atomic.is_some_and(|access| match access.effect {
        AtomicEffect::Store | AtomicEffect::Fold | AtomicEffect::Update => false,
        // A piece can take several passes, and all of them must load the same value whatever other
        // units store. In a `while` loop, a store by another unit only becomes visible between
        // pieces.
        AtomicEffect::Load => kernel.writes_atomics || is_in_while(ctx, operation),
    });
    for block in blocks_of(ctx, operation) {
        is_cut |= survey_block(ctx, block, kernel, survey);
    }
    survey.cuts.extend(is_cut.then_some(operation));
    is_cut
}

/// Returns the blocks directly inside `operation`.
pub fn blocks_of(ctx: &Context, operation: Ptr<Operation>) -> Vec<Ptr<BasicBlock>> {
    let regions: Vec<_> = operation.deref(ctx).regions().collect();
    let blocks = regions.into_iter().flat_map(|region| {
        let blocks: Vec<_> = region.deref(ctx).iter(ctx).collect();
        blocks
    });
    blocks.collect()
}

/// Returns whether an operation in `block` writes to an atomic word.
fn writes_atomics(ctx: &Context, block: Ptr<BasicBlock>) -> bool {
    let operations: Vec<_> = block.deref(ctx).iter(ctx).collect();
    operations.into_iter().any(|operation| {
        let access = AtomicAccess::try_from_operation(ctx, operation);
        let mut blocks = blocks_of(ctx, operation).into_iter();
        access.is_some_and(|access| access.effect != AtomicEffect::Load)
            || blocks.any(|block| writes_atomics(ctx, block))
    })
}

/// Adds `operation`, which updates a word at `pointer`, to the logged atomic operations. Returns
/// `false` if there is no room for another target.
fn survey_fold(
    ctx: &Context,
    operation: Ptr<Operation>,
    pointer: Value,
    survey: &mut CutSurvey,
) -> bool {
    let name = operation.dyn_op(ctx).get_opid().to_string();
    let target = (base_of(ctx, pointer), name);
    let has_room = survey.fold_targets.len() < MAX_FOLD_COUNT;
    let is_folded = has_room || survey.fold_targets.contains(&target);
    survey.fold_targets.extend(is_folded.then_some(target));
    is_folded
}

/// Returns the pointer to the variable or binding that `pointer` points into.
pub fn base_of(ctx: &Context, pointer: Value) -> Value {
    let around = core::iter::successors(Some(pointer), |pointer| {
        let made = pointer.defining_op()?;
        let index = made.as_op::<IndexOp>(ctx).map(|index| index.base(ctx));
        let field = made.as_op::<StructFieldOp>(ctx);
        index.or(field.map(|field| field.base(ctx)))
    });
    around.last().unwrap_or(pointer)
}

/// Returns whether `pointer` points into a variable that the kernel declares.
fn is_own(ctx: &Context, pointer: Value) -> bool {
    let made = base_of(ctx, pointer).defining_op();
    made.is_some_and(|made| made.is_op::<DeclareVariableOp>(ctx))
}

/// Returns whether `operation` is inside a `while` loop.
fn is_in_while(ctx: &Context, operation: Ptr<Operation>) -> bool {
    let mut around = core::iter::successors(Some(operation), |operation| {
        parent_in_function(ctx, *operation)
    });
    around.any(|operation| operation.is_op::<WhileOp>(ctx))
}

/// Returns whether `operation` makes a unit wait for the others of its cube.
pub fn waits_for_others(ctx: &Context, operation: Ptr<Operation>) -> bool {
    let waits = operation.as_op::<SyncOp>(ctx).is_some_and(|sync| {
        // A plane is a single unit in this runtime.
        !matches!(sync.scope(ctx).0, SyncScope::Unit | SyncScope::Plane)
    });
    waits || operation.is_op::<UniformLoadOp>(ctx) || operation.is_op::<AtomicUniformLoadOp>(ctx)
}

/// Returns whether `operation` returns from the kernel inside a branch or a loop.
fn is_early_return(ctx: &Context, operation: Ptr<Operation>) -> bool {
    let is_end = operation.as_op::<ReturnOp>(ctx).is_some()
        || operation.as_op::<UnreachableOp>(ctx).is_some();
    is_end && !ends_function(ctx, operation)
}

/// Returns whether `operation` is outside of all branches and loops.
pub fn ends_function(ctx: &Context, operation: Ptr<Operation>) -> bool {
    let around = operation.deref(ctx).get_parent_op(ctx);
    around.is_some_and(|around| around.as_op::<FuncOp>(ctx).is_some())
}

fn survey_variable(
    ctx: &Context,
    variable: &DeclareVariableOp,
    is_alone: bool,
    survey: &mut CutSurvey,
) {
    // Unsupported types are refused when the variable is written.
    let ty = GlslType::try_from_ir(ctx, variable.value_ty(ctx).get_type(ctx));
    let word_count = ty.map_or(0, |ty| ty.word_count() as u32);
    let is_own = is_alone || variable.addr_space(ctx).0 == AddressSpace::Local;
    let is_large = word_count >= MIN_LARGE_WORDS;
    let fits = !is_large || survey.local_words + word_count <= MAX_LOCAL_WORDS;
    let (owner, end) = match (is_own, fits) {
        (true, true) => {
            survey.local_words += if is_large { word_count } else { 0 };
            return;
        }
        (true, false) => (MemoryOwner::Unit, &mut survey.unit_words),
        (false, _) => (MemoryOwner::Cube, &mut survey.cube_words),
    };
    let first_word = *end;
    *end += word_count.next_multiple_of(TEXEL_WORDS);
    let place = KeptPlace { owner, first_word };
    survey.kept.insert(variable.get_result(ctx), place);
}

fn survey_order_cut(ctx: &Context, cut: &OrderCut, survey: &mut CutSurvey) {
    let holder = match cut {
        OrderCut::Iterations(number) => Some(survey.operations[*number as usize]),
        OrderCut::Between { earlier, later } => {
            let [first, last] = [earlier, later].map(|at| survey.operations[*at as usize]);
            let next = first_apart(ctx, first, last);
            let held = survey.cuts_before.entry(next).or_insert(*earlier);
            *held = (*held).max(*earlier);
            parent_in_function(ctx, next)
        }
    };
    let around = core::iter::successors(holder, |operation| parent_in_function(ctx, *operation));
    survey.cuts.extend(around);
}

/// Returns the operation that contains `operation`, or `None` if that is the function.
fn parent_in_function(ctx: &Context, operation: Ptr<Operation>) -> Option<Ptr<Operation>> {
    let around = operation.deref(ctx).get_parent_op(ctx)?;
    around.as_op::<FuncOp>(ctx).is_none().then_some(around)
}

/// Returns `last`, or the outermost operation that contains it but not `first`.
fn first_apart(ctx: &Context, first: Ptr<Operation>, last: Ptr<Operation>) -> Ptr<Operation> {
    let around = |operation| {
        core::iter::successors(Some(operation), |operation| {
            parent_in_function(ctx, *operation)
        })
    };
    let shared: HashSet<Ptr<Operation>> = around(first).collect();
    let apart = around(last).take_while(|operation| !shared.contains(operation));
    apart.last().unwrap_or(last)
}

/// Returns the number of operations needed to recompute `value` from values known in every piece.
/// Returns `None` if there are too many, or if an operation can't be repeated.
pub fn recomputed_ops(
    ctx: &Context,
    value: Value,
    is_known: &impl Fn(&Value) -> bool,
) -> Option<usize> {
    if is_known(&value) {
        return Some(0);
    }
    let operation = value.defining_op()?;
    if !PieceSplitter::is_pure(ctx, operation) {
        return None;
    }
    let operands: Vec<Value> = operation.deref(ctx).operands().collect();
    let mut ops = 1;
    for operand in operands {
        ops += recomputed_ops(ctx, operand, is_known)?;
        if ops > MAX_RECOMPUTED_OPS {
            return None;
        }
    }
    Some(ops)
}

/// Upper bound on how often a kernel is generated again because the host can't track a value. After
/// that, the host tracks nothing.
const MAX_CORRECTIONS: u32 = 8;

/// A value or variable that units save between pieces.
#[derive(Debug, Clone)]
pub struct StateItem {
    /// Type of the item.
    pub ty: GlslType,
    /// Name of the shader variable that holds the item, the same in every piece.
    pub name: String,
    /// Phase word that holds the item, if the host can compute it because it is the same on every
    /// unit that reads it.
    pub followed: Option<FollowedWord>,
}

/// A phase word that holds an item tracked by the host.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FollowedWord {
    /// Index of the phase word.
    pub index: usize,
    /// Range of the item's type.
    pub range: IntRange,
}

/// A value or variable that is used in more than one piece.
#[derive(Debug, Clone)]
pub struct CrossingValue {
    /// The value, or the pointer to the variable.
    pub value: Value,
    /// Type of the value, or of the contents of the variable.
    pub ty: GlslType,
    /// Whether this is a variable.
    pub is_variable: bool,
}

/// A branch or loop that spans several pieces. Each of these pieces opens it again.
#[derive(Debug, Clone)]
pub struct Scope {
    /// Boolean item that tells whether a unit is inside.
    pub mask: ItemId,
    /// Value of the item for the units inside.
    pub holds: bool,
    /// Conditions known to the host that hold for every unit inside.
    pub conditions: Vec<HostCondition>,
    /// Number of conditions in the recorder before those of the scope.
    pub guard_count: usize,
}

/// A loop whose iterations the host counts.
#[derive(Debug, Clone)]
pub struct HostCount {
    /// First value of the variable.
    pub start: HostFormula,
    /// Exclusive upper bound of the variable.
    pub end: HostFormula,
    /// Increment per iteration.
    pub step: HostFormula,
    /// Range of the variable's type.
    pub range: IntRange,
}

/// A loop of the schedule that is still being written.
#[derive(Debug)]
struct OpenLoop {
    /// Steps before the loop.
    before: Vec<Step>,
    /// Scopes around the loop.
    around: Vec<Scope>,
    /// First piece of the loop.
    first_piece: usize,
    /// Steps up to the point where the host can leave the loop, and the phase word it tests there.
    left: Option<(Vec<Step>, usize)>,
}

/// Tracks the pieces, items and steps of a kernel while it is written.
///
/// A kernel that is split is written at least twice. The first run finds the values that are used
/// in several pieces, and the next one saves them as items. If the host turns out to be unable to
/// track an item, the kernel is written again without tracking it.
#[derive(Debug, Default)]
pub struct PieceSplitter {
    survey: CutSurvey,
    /// Item of each value that is used in more than one piece, or `None` during the first run,
    /// which finds these values.
    crossing: Option<HashMap<Value, ItemId>>,
    /// Values found to be used in more than one piece. The first items hold them, in this order.
    found: Vec<CrossingValue>,
    /// Whether the host tracks items.
    follows: bool,
    /// Number of times the kernel was written again after the first run that saves items.
    correction_count: u32,
    /// Values the host can't track.
    stray_values: HashSet<Value>,
    /// Loops the host can't track.
    stray_loops: HashSet<Ptr<Operation>>,
    /// Whether this run found something that requires writing the kernel again.
    is_astray: bool,
    /// Loops the host tracks.
    followed_loops: HashSet<Ptr<Operation>>,
    /// Masks of the scopes around the place where each item was created.
    homes: HashMap<ItemId, BTreeSet<ItemId>>,
    /// Number of phase words.
    phase_word_count: usize,
    /// Phase word and type range of each loop variable that the host counts.
    counted: HashMap<Value, (usize, IntRange)>,
    /// Items that units save between pieces, by position.
    items: Vec<StateItem>,
    /// Scopes around the current position, outermost first.
    scopes: Vec<Scope>,
    /// Schedule loops around the current position, outermost first.
    open_loops: Vec<OpenLoop>,
    /// First and last piece of each closed schedule loop, inner loops first.
    loops: Vec<(usize, usize)>,
    /// Steps of the innermost open loop so far.
    steps: Vec<Step>,
}

impl PieceSplitter {
    /// Creates a splitter for the first run over a kernel, which finds the values used in several
    /// pieces.
    pub fn new(survey: CutSurvey) -> Self {
        Self {
            survey,
            ..Self::default()
        }
    }

    /// Returns the splitter for the next run, which saves the values found by this one. The host
    /// tracks those that it may be able to compute.
    pub fn into_informed(self) -> Self {
        let correction_count = match self.crossing {
            None => 0,
            Some(_) => self.correction_count + 1,
        };
        let mut next = Self {
            survey: self.survey,
            follows: correction_count < MAX_CORRECTIONS,
            correction_count,
            stray_values: self.stray_values,
            stray_loops: self.stray_loops,
            ..Self::default()
        };
        let mut crossing = HashMap::new();
        for CrossingValue { value, ty, .. } in &self.found {
            let range = one_number(ty).filter(|_| !next.stray_values.contains(value));
            crossing.insert(*value, next.split_item(ty.clone(), range));
        }
        next.crossing = Some(crossing);
        next.found = self.found;
        next
    }

    /// Returns whether the kernel has to be written again, because the host can't track something
    /// or because a piece needs a value that wasn't found before.
    pub fn is_astray(&self) -> bool {
        self.is_astray
    }

    /// Returns the survey of the kernel.
    pub fn survey(&self) -> &CutSurvey {
        &self.survey
    }

    /// Returns whether `operation` has no effect other than computing its results from its
    /// operands.
    pub fn is_pure(ctx: &Context, operation: Ptr<Operation>) -> bool {
        let op = operation.dyn_op(ctx);
        let has_effects = |effects: &dyn MemoryEffectsOp| effects.has_effects(ctx);
        op_cast::<dyn Deterministic>(&*op).is_some()
            && !op_cast::<dyn MemoryEffectsOp>(&*op).is_some_and(has_effects)
            && operation.deref(ctx).num_regions() == 0
    }

    /// Returns the item that holds `value`, if there is one.
    pub fn item_of(&self, value: &Value) -> Option<ItemId> {
        self.crossing.as_ref()?.get(value).copied()
    }

    /// Returns the item at this index.
    pub fn item(&self, item: ItemId) -> &StateItem {
        &self.items[item]
    }

    /// Returns all items, by position.
    pub fn items(&self) -> &[StateItem] {
        &self.items
    }

    /// Returns the phase word and type range of the loop variable `value`, if the host counts it.
    pub fn phase_word_of(&self, value: &Value) -> Option<(usize, IntRange)> {
        self.counted.get(value).copied()
    }

    /// Returns whether any piece can recompute `value` without saved state.
    pub fn is_recomputed(&self, ctx: &Context, value: Value) -> bool {
        let is_known = |value: &Value| self.counted.contains_key(value);
        recomputed_ops(ctx, value, &is_known).is_some()
    }

    /// Returns the number of words the host sets before each phase.
    pub fn phase_word_count(&self) -> usize {
        self.phase_word_count
    }

    /// Returns whether `formula` reads a phase word that may change before the pieces after this
    /// one run.
    pub fn is_passing(&self, formula: &HostFormula) -> bool {
        let is_counted = |word| self.counted.values().any(|(counted, _)| *counted == word);
        formula.reads_phase_word(|word| !is_counted(word))
    }

    /// Returns whether the host tracks items.
    pub fn follows(&self) -> bool {
        self.follows
    }

    /// Returns whether the host tracks the loop `operation`.
    pub fn is_followed_loop(&self, operation: Ptr<Operation>) -> bool {
        self.followed_loops.contains(&operation)
    }

    /// Returns the variables the host tracks, with their phase words.
    pub fn followed_variables(&self) -> impl Iterator<Item = (Value, FollowedWord)> {
        let crossing_count = self.crossing.as_ref().map_or(0, HashMap::len);
        let held = self.found.iter().zip(&self.items).take(crossing_count);
        held.filter_map(|(crossing, item)| {
            let word = item.followed.filter(|_| crossing.is_variable)?;
            Some((crossing.value, word))
        })
    }

    /// Returns the value that `item` holds, or `None` if it is the mask of a scope.
    pub fn value_of(&self, item: ItemId) -> Option<Value> {
        let crossing = self.crossing.as_ref()?;
        let found = self.found.get(item).filter(|_| item < crossing.len());
        found.map(|found| found.value)
    }

    /// Returns whether later pieces can still use the value `item` has here. They can't once a
    /// branch around its creation has ended.
    pub fn is_reachable(&self, item: ItemId) -> bool {
        let home = self.homes.get(&item);
        home.is_none_or(|home| home.is_subset(&self.masks()))
    }

    /// Returns whether every unit that may read `item` later is also at the current position. This
    /// compares the scopes around its creation with the current ones, without those that are the
    /// same for all units.
    pub fn is_at_home(&self, item: ItemId) -> bool {
        let of_units = |masks: &BTreeSet<ItemId>| {
            let masks = masks.iter().copied();
            let masks = masks.filter(|mask| self.items[*mask].followed.is_none());
            masks.collect::<Vec<_>>()
        };
        let home = self.homes.get(&item);
        home.is_none_or(|home| of_units(home) == of_units(&self.masks()))
    }

    /// Returns the scopes around the current position, outermost first.
    pub fn scopes(&self) -> &[Scope] {
        &self.scopes
    }

    /// Returns the outermost mask of the kernel and of each loop around the current position. A
    /// unit runs nothing in later pieces once these are false.
    pub fn outer_masks(&self) -> impl Iterator<Item = ItemId> {
        let around = self.open_loops.iter().map(|open| &open.around);
        let outermost = around.chain([&self.scopes]);
        let masks = outermost.filter_map(|scopes| Some(scopes.first()?.mask));
        masks.dedup()
    }

    /// Returns the first and last piece of each schedule loop, inner loops first.
    pub fn loops(&self) -> &[(usize, usize)] {
        &self.loops
    }
}

impl PieceSplitter {
    /// Records that a piece uses `crossing`, which another piece created.
    pub fn split_value(&mut self, crossing: CrossingValue) {
        let mut found = self.found.iter();
        let is_known = found.any(|found| found.value == crossing.value);
        // A loop tracked by the host is split where its condition is tested, so a value can cross a
        // split that wasn't there in the previous run.
        self.is_astray |= !is_known && self.crossing.is_some();
        self.found.extend((!is_known).then_some(crossing));
    }

    /// Creates an item of type `ty`. The host tracks it if `followed` gives the range of its type
    /// and tracking is enabled.
    pub fn split_item(&mut self, ty: GlslType, followed: Option<IntRange>) -> ItemId {
        let item = self.items.len();
        let range = followed.filter(|_| self.follows);
        let followed = range.map(|range| FollowedWord {
            index: self.split_word(),
            range,
        });
        let name = format!("c{item}");
        self.items.push(StateItem { ty, name, followed });
        item
    }

    /// Allocates a phase word.
    pub fn split_word(&mut self) -> usize {
        self.phase_word_count += 1;
        self.phase_word_count - 1
    }

    /// Records that `item` is created at the current position.
    pub fn split_home(&mut self, item: ItemId) {
        self.homes.insert(item, self.masks());
    }

    /// Records that the host can't track `item`.
    pub fn split_stray_item(&mut self, item: ItemId) {
        self.stray_values.extend(self.value_of(item));
        self.is_astray = true;
    }

    /// Records that the host can't tell when units leave the loop `operation`.
    pub fn split_stray_loop(&mut self, operation: Ptr<Operation>) {
        self.stray_loops.insert(operation);
        self.is_astray = true;
    }

    /// Decides whether the host tracks the loop `operation`, which starts here. This requires that
    /// all units reach the loop or none do, that no unit returns early, and that no earlier run
    /// failed to track it.
    pub fn split_followed_loop(&mut self, operation: Ptr<Operation>) -> bool {
        let masks = self.masks();
        let is_followed = self.follows
            && !self.survey.returns_early
            && !self.stray_loops.contains(&operation)
            && masks
                .iter()
                .all(|mask| self.items[*mask].followed.is_some());
        self.followed_loops.extend(is_followed.then_some(operation));
        is_followed
    }

    /// Adds a step that applies `updates` to the phase words after the last piece.
    pub fn split_updates(&mut self, updates: Vec<PhaseUpdate>) {
        let step = (!updates.is_empty()).then_some(Step::Set(updates));
        self.steps.extend(step);
    }

    /// Marks the point where the host leaves the innermost loop if `phase_word` is zero.
    pub fn split_leave(&mut self, phase_word: usize) {
        let open = self.open_loops.last_mut().expect("a loop should be open");
        open.left = Some((core::mem::take(&mut self.steps), phase_word));
    }

    /// Adds the atomic operation `step` after the last piece.
    pub fn split_atomic(&mut self, step: AtomicStep) {
        self.steps.push(Step::Atomic(step));
    }

    /// Adds a step that runs `piece`.
    pub fn split_piece(&mut self, piece: usize) {
        self.steps.push(Step::Run(piece));
    }

    /// Opens `scope`.
    pub fn split_scope(&mut self, scope: Scope) {
        self.scopes.push(scope);
    }

    /// Updates the number of recorder conditions before the scope at `position`, for a new piece.
    pub fn split_scope_again(&mut self, position: usize, guard_count: usize) {
        self.scopes[position].guard_count = guard_count;
    }

    /// Closes the innermost scope.
    pub fn split_scope_end(&mut self) -> Scope {
        self.scopes.pop().expect("a scope should be open")
    }

    /// Opens a loop that starts at `first_piece`. Its body is only inside `scopes`.
    pub fn split_loop(&mut self, first_piece: usize, scopes: Vec<Scope>) {
        self.open_loops.push(OpenLoop {
            before: core::mem::take(&mut self.steps),
            around: core::mem::replace(&mut self.scopes, scopes),
            first_piece,
            left: None,
        });
    }

    /// Makes the host count `variable`, and returns the phase word that holds it.
    pub fn split_count(&mut self, variable: Value, range: IntRange) -> usize {
        let word = self.split_word();
        self.counted.insert(variable, (word, range));
        word
    }

    /// Closes the innermost loop as one that the host counts as described by `count`.
    pub fn split_count_end(&mut self, last_piece: usize, phase_word: usize, count: HostCount) {
        let (_, steps, conditions) = self.close_loop(last_piece);
        self.steps.push(Step::Counted(CountedSteps {
            phase_word,
            range: count.range,
            start: count.start,
            end: count.end,
            step: count.step,
            conditions,
            steps,
        }));
    }

    /// Closes the innermost loop as one that repeats while `mask` is set for some unit.
    pub fn split_while_end(&mut self, last_piece: usize, mask: ItemId) {
        let (_, steps, conditions) = self.close_loop(last_piece);
        self.steps.push(Step::While(WhileSteps {
            // This is the index of the item for now. `into_steps` replaces it with the item's word.
            state_word: mask as u32,
            conditions,
            steps,
        }));
    }

    /// Closes the innermost loop as one that the host leaves in the middle.
    pub fn split_followed_end(&mut self, last_piece: usize) {
        let (left, after, conditions) = self.close_loop(last_piece);
        let (before, phase_word) = left.expect("the host should leave the loop somewhere");
        self.steps.push(Step::Loop(LoopSteps {
            before,
            phase_word,
            conditions,
            after,
        }));
    }

    /// Returns the steps of the kernel. Pieces for which `is_needed` is false are dropped, and
    /// `word_of` gives the state word of each loop mask.
    pub fn into_steps(
        self,
        is_needed: impl Fn(usize) -> bool,
        word_of: impl Fn(ItemId) -> u32,
    ) -> Vec<Step> {
        settled(self.steps, &is_needed, &word_of)
    }
}

impl PieceSplitter {
    /// Returns the masks of all scopes around the current position.
    fn masks(&self) -> BTreeSet<ItemId> {
        let around = self.open_loops.iter().flat_map(|open| &open.around);
        around.chain(&self.scopes).map(|scope| scope.mask).collect()
    }

    /// Closes the innermost loop. Returns its steps up to the point where the host can leave it,
    /// the remaining steps, and the conditions under which units reach it.
    fn close_loop(&mut self, last_piece: usize) -> ClosedLoop {
        let open = self.open_loops.pop().expect("a loop should be open");
        self.loops.push((open.first_piece, last_piece));
        self.scopes = open.around;
        let conditions = self.scopes.iter().flat_map(|scope| &scope.conditions);
        let conditions = conditions.cloned().collect();
        let steps = core::mem::replace(&mut self.steps, open.before);
        (open.left, steps, conditions)
    }
}

/// The parts of a closed loop, as returned by [`PieceSplitter::close_loop`].
type ClosedLoop = (Option<(Vec<Step>, usize)>, Vec<Step>, Vec<HostCondition>);

/// Returns the range of `ty` if it is a single integer or boolean.
fn one_number(ty: &GlslType) -> Option<IntRange> {
    match ty {
        GlslType::Scalar(GlslScalar::Uint) => Some(IntRange::U32),
        GlslType::Scalar(GlslScalar::Int) => Some(IntRange::I32),
        GlslType::Scalar(GlslScalar::Bool) => Some(IntRange::TRUTH),
        _ => None,
    }
}

fn settled(
    steps: Vec<Step>,
    is_needed: &impl Fn(usize) -> bool,
    word_of: &impl Fn(ItemId) -> u32,
) -> Vec<Step> {
    let steps = steps.into_iter().filter_map(|step| match step {
        Step::Run(piece) => is_needed(piece).then_some(Step::Run(piece)),
        Step::Atomic(step) => Some(Step::Atomic(step)),
        Step::Counted(counted) => {
            let steps = settled(counted.steps, is_needed, word_of);
            (!steps.is_empty()).then_some(Step::Counted(CountedSteps { steps, ..counted }))
        }
        Step::While(repeated) => Some(Step::While(WhileSteps {
            state_word: word_of(repeated.state_word as usize),
            steps: settled(repeated.steps, is_needed, word_of),
            ..repeated
        })),
        Step::Set(updates) => Some(Step::Set(updates)),
        Step::Loop(repeated) => {
            let [before, after] =
                [repeated.before, repeated.after].map(|steps| settled(steps, is_needed, word_of));
            Some(Step::Loop(LoopSteps {
                before,
                after,
                ..repeated
            }))
        }
    });
    steps.collect()
}
