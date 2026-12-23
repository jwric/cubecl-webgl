//! Records the accesses and integer expressions of a kernel for the host, while the kernel is
//! written.

use cubecl_ir::{
    attributes::BoolAttr,
    dialect::{cmp::*, general::*},
    prelude::*,
};
use hashbrown::HashMap;
use pliron::{attribute::Attribute, builtin::ops::ConstantOp};

use crate::host::{
    AccessKind, AccessSite, Guard, HostExpr, HostFormula, HostLoop, HostNode, HostProgram,
    IntRange, LoopCount, LoopId, NodeId, Pick, SiteId, StoreGroup,
};

/// The words an access touches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AccessSpan {
    /// Binding that holds the words.
    pub buffer: usize,
    /// First word.
    pub word: NodeId,
    /// Number of words.
    pub word_count: u32,
    /// Whether the first word is a multiple of the word count on every unit.
    pub is_aligned: bool,
}

/// A word index of the form `factor * root + offset`, modulo 2^32.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WordLine {
    /// `None` for a constant.
    root: Option<NodeId>,
    factor: u32,
    offset: u32,
}

/// The known values of a unit's variables at one point of a kernel.
#[derive(Debug, Clone, Default)]
pub struct HeldNumbers {
    /// Expression of the value of each variable, by pointer. Booleans are 0 or 1.
    nodes: HashMap<Value, NodeId>,
}

/// The state of a branch while its arms are written.
#[derive(Debug)]
pub struct BranchRecord {
    /// Guards that hold if the condition is true.
    holds: Vec<Guard>,
    /// Guards that hold if the condition is false.
    fails: Vec<Guard>,
    /// Values of the variables before the branch.
    before: HeldNumbers,
    /// Values at the start of each arm. The first is the arm for a true condition.
    starts: [HeldNumbers; 2],
}

/// Records the expressions, loops and accesses of a kernel in execution order.
#[derive(Debug, Default)]
pub struct HostRecorder {
    program: HostProgram,
    /// Expression of each integer seen so far, and of each boolean loaded from a variable.
    nodes: HashMap<Value, NodeId>,
    held: HeldNumbers,
    /// Innermost loop in which each value is computed.
    makers: HashMap<Value, Option<LoopId>>,
    /// Conditions around the next access.
    guards: Vec<Guard>,
    /// Loops around the next access, outermost first.
    loops: Vec<LoopId>,
    /// Branch arms around the next access, outermost first.
    arms: Vec<(u32, u32)>,
    branch_count: u32,
}

impl HostRecorder {
    /// Records that `value` is computed as `node`. `range` is the range of its type.
    pub fn record(&mut self, value: Value, node: HostNode, range: IntRange) {
        let node = self.record_expr(node, range);
        self.nodes.insert(value, node);
    }

    /// Records an expression that isn't tied to a value.
    pub fn record_expr(&mut self, node: HostNode, range: IntRange) -> NodeId {
        self.program.exprs.push(HostExpr { node, range });
        self.program.exprs.len() - 1
    }

    /// Records the constant `number`.
    pub fn record_constant(&mut self, number: i128) -> NodeId {
        let exact = IntRange {
            min: number,
            max: number,
        };
        self.record_expr(HostNode::Constant(number), exact)
    }

    /// Records that `value` is computed at the current position.
    pub fn record_made(&mut self, value: Value) {
        self.makers.insert(value, self.loops.last().copied());
    }

    /// Records that `value` was computed before the current loops.
    pub fn record_kept(&mut self, value: Value) {
        self.makers.insert(value, None);
    }

    /// Returns the expression of `value`, whose type has the range `range`. If there is none,
    /// records an unknown one.
    pub fn record_use(&mut self, value: Value, range: IntRange) -> NodeId {
        match self.nodes.get(&value) {
            Some(node) => *node,
            None => {
                let maker = self.makers.get(&value).copied();
                let maker = maker.unwrap_or(self.loops.last().copied());
                let node = self.record_expr(HostNode::Unknown(maker), range);
                self.nodes.insert(value, node);
                node
            }
        }
    }

    /// Returns the formula of `node`, or `None` if the host can't compute it or it differs between
    /// units.
    pub fn formula(&self, node: NodeId) -> Option<HostFormula> {
        HostFormula::try_from_exprs(&self.program.exprs, node)
    }

    /// Returns the range of the type of `node`.
    pub fn range_of(&self, node: NodeId) -> IntRange {
        self.program.exprs[node].range
    }

    /// Returns whether an access recorded so far writes to a buffer.
    pub fn has_stores(&self) -> bool {
        let mut accesses = self.program.accesses.iter();
        accesses.any(|access| access.kind != AccessKind::Load)
    }

    /// Records the access `id` to the words in `span`.
    pub fn record_access(&mut self, id: SiteId, kind: AccessKind, span: AccessSpan) {
        self.program.accesses.push(AccessSite {
            id,
            kind,
            buffer: span.buffer,
            word: span.word,
            word_count: span.word_count,
            is_aligned: span.is_aligned,
            group: None,
            guards: self.guards.clone(),
            loops: self.loops.clone(),
            arms: self.arms.clone(),
        });
    }

    /// Returns whether `next` is always the word after `word`, for two accesses that a unit makes
    /// in a row.
    pub fn is_right_after(&self, word: NodeId, next: NodeId) -> bool {
        let [line, next] = [word, next].map(|node| self.line_of(node));
        let is_one_root = match (line.root, next.root) {
            (Some(one), Some(other)) => self.is_same(one, other),
            (one, other) => one == other,
        };
        is_one_root && line.factor == next.factor && next.offset == line.offset.wrapping_add(1)
    }

    /// Records that the stores `members` form a group that starts at the word `first`.
    pub fn record_group(&mut self, first: NodeId, members: &[SiteId]) {
        let group = StoreGroup {
            first,
            word_count: members.len() as u32,
        };
        let accesses = self.program.accesses.iter_mut();
        accesses
            .filter(|access| members.contains(&access.id))
            .for_each(|access| access.group = Some(group));
    }

    /// Records the start of the loop `operation`, with the iteration count `count`.
    pub fn record_loop(&mut self, operation: u32, count: LoopCount) -> LoopId {
        let id = self.program.loops.len();
        self.program.loops.push(HostLoop {
            operation,
            parent: self.loops.last().copied(),
            count,
        });
        self.loops.push(id);
        id
    }

    /// Records the end of the innermost loop. `may_return` tells whether a unit can return inside
    /// it.
    pub fn record_loop_end(&mut self, may_return: bool) {
        let id = self.loops.pop().expect("a loop should be open");
        let inside = |access: &&mut AccessSite| may_return && access.loops.contains(&id);
        for access in self.program.accesses.iter_mut().filter(inside) {
            // The unit may have returned in an earlier iteration.
            access.guards.push(Guard::Opaque);
        }
    }

    /// Records a new branch and returns its number.
    pub fn record_branch(&mut self) -> u32 {
        self.branch_count += 1;
        self.branch_count
    }

    /// Records the start of an arm of `branch`.
    pub fn record_arm(&mut self, branch: u32, arm: u32) {
        self.arms.push((branch, arm));
    }

    /// Records the end of the innermost arm.
    pub fn record_arm_end(&mut self) {
        self.arms.pop();
    }

    /// Returns the number of guards that apply at the current position.
    pub fn guard_count(&self) -> usize {
        self.guards.len()
    }

    /// Records that `guards` apply from here on.
    pub fn record_guards(&mut self, guards: impl IntoIterator<Item = Guard>) {
        self.guards.extend(guards);
    }

    /// Removes all guards after the first `guard_count`.
    pub fn record_guards_end(&mut self, guard_count: usize) {
        self.guards.truncate(guard_count);
    }

    /// Records that the variable `pointer` holds the value of `node` from here on.
    pub fn record_set(&mut self, pointer: Value, node: NodeId) {
        self.held.nodes.insert(pointer, node);
    }

    /// Records that `value` was loaded from the variable `pointer`.
    pub fn record_get(&mut self, value: Value, pointer: Value) {
        if let Some(node) = self.held.nodes.get(&pointer) {
            self.nodes.insert(value, *node);
        }
    }

    /// Forgets the values of the variables `pointers`.
    pub fn record_changes(&mut self, pointers: impl IntoIterator<Item = Value>) {
        for pointer in pointers {
            self.held.nodes.remove(&pointer);
        }
    }

    /// Forgets the values of all variables except `kept`.
    pub fn record_changes_but(&mut self, kept: &[Value]) {
        self.held.nodes.retain(|pointer, _| kept.contains(pointer));
    }

    /// Returns the recorded expression of `value`. If `value` is a variable, this is the expression
    /// of its contents.
    pub fn node_of(&self, value: Value) -> Option<NodeId> {
        self.held
            .nodes
            .get(&value)
            .or(self.nodes.get(&value))
            .copied()
    }

    /// Returns the known values of the variables.
    pub fn held(&self) -> HeldNumbers {
        self.held.clone()
    }

    /// Replaces the known values of the variables with `held`.
    pub fn record_held(&mut self, held: HeldNumbers) {
        self.held = held;
    }

    /// Records the start of a branch on `condition`.
    pub fn record_split(&mut self, ctx: &Context, condition: Value) -> BranchRecord {
        let guards = [true, false].map(|holds| self.record_condition(ctx, condition, holds));
        self.start_branch(guards, self.nodes.get(&condition).copied())
    }

    /// Records the start of a branch on the boolean expression `node`.
    pub fn record_split_on(&mut self, node: NodeId) -> BranchRecord {
        let guards = [true, false].map(|holds| self.record_decided(node, holds));
        self.start_branch(guards, Some(node))
    }

    /// Records the end of `branch`, when only the arm for the condition value `holds` was written.
    pub fn record_rejoined(&mut self, branch: BranchRecord, holds: bool) {
        let ran = Some(self.held.clone());
        let [on_true, on_false] = branch.starts.clone().map(Some);
        let ends = match holds {
            true => [ran, on_false],
            false => [on_true, ran],
        };
        self.record_joined(branch, ends);
    }

    /// Records the start of the arm of `branch` for the condition value `holds`, and returns its
    /// guards.
    pub fn record_side(&mut self, branch: &BranchRecord, holds: bool) -> Vec<Guard> {
        let (start, guards) = match holds {
            true => (&branch.starts[0], &branch.holds),
            false => (&branch.starts[1], &branch.fails),
        };
        self.held = start.clone();
        guards.clone()
    }

    /// Records the end of `branch`. `ends` holds the values at the end of each arm, with the arm
    /// for a true condition first, or `None` for an arm that returned from the kernel.
    pub fn record_joined(&mut self, branch: BranchRecord, ends: [Option<HeldNumbers>; 2]) {
        let [Some(on_true), Some(on_false)] = ends else {
            self.held = ends.into_iter().flatten().next().unwrap_or_default();
            return;
        };
        let mut held = HeldNumbers::default();
        for (pointer, one) in &on_true.nodes {
            let Some(other) = on_false.nodes.get(pointer) else {
                continue;
            };
            let starts = [0, 1].map(|arm| branch.starts[arm].nodes.get(pointer));
            let node = match starts == [Some(one), Some(other)] {
                // Neither arm set the variable.
                true => branch.before.nodes[pointer],
                false => self.record_pick(&branch, [*one, *other]),
            };
            held.nodes.insert(*pointer, node);
        }
        self.held = held;
    }

    /// Records a value that is `on_true` if `condition` is true and `on_false` otherwise.
    pub fn record_choice(
        &mut self,
        ctx: &Context,
        condition: Value,
        [on_true, on_false]: [NodeId; 2],
    ) -> NodeId {
        let branch = self.record_split(ctx, condition);
        self.record_pick(&branch, [on_true, on_false])
    }

    /// Returns an expression for the boolean `value` that is 1 for true and 0 for false.
    pub fn record_truth(&mut self, ctx: &Context, value: Value) -> NodeId {
        if let Some(node) = self.nodes.get(&value) {
            return *node;
        }
        let numbers = [1, 0].map(|number| self.record_constant(number));
        let node = self.record_choice(ctx, value, numbers);
        self.nodes.insert(value, node);
        node
    }

    /// Returns the guards that hold if `condition` equals `holds`.
    pub fn record_condition(&mut self, ctx: &Context, condition: Value, holds: bool) -> Vec<Guard> {
        if let Some(node) = self.nodes.get(&condition) {
            return self.record_decided(*node, holds);
        }
        let Some(op) = condition.defining_op() else {
            return vec![Guard::Opaque];
        };
        if let Some(not) = op.as_op::<BoolNotOp>(ctx) {
            return self.record_condition(ctx, not.input(ctx), !holds);
        }
        let both = match holds {
            true => op
                .as_op::<BoolAndOp>(ctx)
                .map(|op| (op.lhs(ctx), op.rhs(ctx))),
            false => op
                .as_op::<BoolOrOp>(ctx)
                .map(|op| (op.lhs(ctx), op.rhs(ctx))),
        };
        if let Some((lhs, rhs)) = both {
            let mut guards = self.record_condition(ctx, lhs, holds);
            guards.extend(self.record_condition(ctx, rhs, holds));
            return guards;
        }
        if is_constant(ctx, op, holds) {
            return Vec::new();
        }
        self.record_comparison(ctx, op, holds)
    }

    /// Returns the recorded program without the expressions that no access or loop uses.
    pub fn into_program(self) -> HostProgram {
        pruned(self.program)
    }
}

/// Returns the operands of `$op` and the range of their type if it is one of the listed
/// comparisons.
macro_rules! compared {
    ($ctx:expr, $op:expr; $signed:ty, $unsigned:ty) => {{
        let signed = $op.as_op::<$signed>($ctx);
        let unsigned = $op.as_op::<$unsigned>($ctx);
        signed
            .map(|op| (op.lhs($ctx), op.rhs($ctx), IntRange::I32))
            .or(unsigned.map(|op| (op.lhs($ctx), op.rhs($ctx), IntRange::U32)))
    }};
}

impl HostRecorder {
    /// Creates the record of a branch. `guards` starts with those for a true condition, and `node`
    /// is the expression of the condition.
    fn start_branch(&mut self, guards: [Vec<Guard>; 2], node: Option<NodeId>) -> BranchRecord {
        let starts = [1, 0].map(|truth| {
            let mut start = self.held.clone();
            let truth = self.record_constant(truth);
            // Inside an arm, variables that hold the condition have a known value.
            let same = start.nodes.values_mut().filter(|held| Some(**held) == node);
            same.for_each(|held| *held = truth);
            start
        });
        let [holds, fails] = guards;
        BranchRecord {
            holds,
            fails,
            before: self.held.clone(),
            starts,
        }
    }

    /// Records the value that `branch` selects from `values`. The first applies if the condition is
    /// true.
    fn record_pick(&mut self, branch: &BranchRecord, values: [NodeId; 2]) -> NodeId {
        let [on_true, on_false] = values;
        if self.is_same(on_true, on_false) {
            return on_true;
        }
        let ranges = values.map(|value| self.program.exprs[value].range);
        let range = IntRange {
            min: ranges[0].min.min(ranges[1].min),
            max: ranges[0].max.max(ranges[1].max),
        };
        // Recognizes a minimum or maximum written as a comparison.
        let bound = match &branch.holds[..] {
            [Guard::Less { low, margin, high }] if (-1..=0).contains(margin) => {
                let is = |low: NodeId, high: NodeId| {
                    self.is_same(low, on_true) && self.is_same(high, on_false)
                };
                let least = is(*low, *high).then_some(HostNode::Min(on_true, on_false));
                least.or(is(*high, *low).then_some(HostNode::Max(on_true, on_false)))
            }
            _ => None,
        };
        let pick = || {
            HostNode::Pick(Pick {
                holds: branch.holds.clone(),
                fails: branch.fails.clone(),
                on_true,
                on_false,
            })
        };
        self.record_expr(bound.unwrap_or_else(pick), range)
    }

    /// Returns whether two expressions always have the same value.
    fn is_same(&self, one: NodeId, other: NodeId) -> bool {
        let [one_expr, other_expr] = [one, other].map(|node| &self.program.exprs[node]);
        let is_known = match &one_expr.node {
            HostNode::Unknown(_) => false,
            // Two opaque conditions compare equal even if they differ.
            HostNode::Pick(pick) => !pick.is_opaque(),
            _ => true,
        };
        one == other || (is_known && one_expr == other_expr)
    }

    /// Decomposes `node` into a multiple of another expression plus a constant.
    fn line_of(&self, node: NodeId) -> WordLine {
        let expr = &self.program.exprs[node];
        let itself = WordLine {
            root: Some(node),
            factor: 1,
            offset: 0,
        };
        // Arithmetic in a narrower type wraps at a different value.
        let is_word = [IntRange::U32, IntRange::I32].contains(&expr.range);
        match expr.node {
            HostNode::Constant(number) => WordLine {
                root: None,
                factor: 0,
                offset: number as u32,
            },
            HostNode::Add(a, b) if is_word => {
                let sum = self.line_of(a).plus(self.line_of(b));
                sum.unwrap_or(itself)
            }
            HostNode::Sub(a, b) if is_word => {
                let less = self.line_of(b).scaled(u32::MAX);
                self.line_of(a).plus(less).unwrap_or(itself)
            }
            HostNode::Mul(a, b) if is_word => {
                let product = self.line_of(a).times(self.line_of(b));
                product.unwrap_or(itself)
            }
            HostNode::Cast(a) if is_word => self.line_of(a),
            _ => itself,
        }
    }

    /// Returns the guards that hold if the boolean expression `node` equals `holds`.
    fn record_decided(&mut self, node: NodeId, holds: bool) -> Vec<Guard> {
        let wanted = i128::from(holds);
        let is_other = |this: &Self, node: NodeId| match this.program.exprs[node].node {
            HostNode::Constant(number) => number != wanted,
            _ => false,
        };
        match self.program.exprs[node].node.clone() {
            HostNode::Constant(number) if number == wanted => Vec::new(),
            HostNode::Pick(pick) if is_other(self, pick.on_false) => {
                let mut guards = pick.holds;
                guards.extend(self.record_decided(pick.on_true, holds));
                guards
            }
            HostNode::Pick(pick) if is_other(self, pick.on_true) => {
                let mut guards = pick.fails;
                guards.extend(self.record_decided(pick.on_false, holds));
                guards
            }
            _ => {
                let bound = self.record_expr(HostNode::Constant(1 - wanted), IntRange::TRUTH);
                let (low, high) = match holds {
                    true => (bound, node),
                    false => (node, bound),
                };
                vec![Guard::Less {
                    low,
                    margin: 0,
                    high,
                }]
            }
        }
    }

    fn record_comparison(&mut self, ctx: &Context, op: Ptr<Operation>, holds: bool) -> Vec<Guard> {
        let less = compared!(ctx, op; SLessThanOp, ULessThanOp);
        let less_or_equal = compared!(ctx, op; SLessThanOrEqualOp, ULessThanOrEqualOp);
        let greater = compared!(ctx, op; SGreaterThanOp, UGreaterThanOp).map(flipped);
        let greater_or_equal =
            compared!(ctx, op; SGreaterThanOrEqualOp, UGreaterThanOrEqualOp).map(flipped);
        // `a < b` is used directly, and `a <= b` becomes `a - 1 < b`.
        let strict = less.or(greater).map(|sides| (sides, 0));
        let loose = less_or_equal.or(greater_or_equal).map(|sides| (sides, -1));
        let Some((sides, margin)) = strict.or(loose) else {
            return self.record_equality(ctx, op, holds);
        };
        // A false comparison is reversed: `!(a < b)` is `b <= a`.
        let (sides, margin) = match holds {
            true => (sides, margin),
            false => (flipped(sides), -1 - margin),
        };
        vec![self.less(sides, margin)]
    }

    fn record_equality(&mut self, ctx: &Context, op: Ptr<Operation>, holds: bool) -> Vec<Guard> {
        let equal = op.as_op::<IEqualOp>(ctx).filter(|_| holds);
        let unequal = op.as_op::<INotEqualOp>(ctx).filter(|_| !holds);
        let sides = equal
            .map(|op| (op.lhs(ctx), op.rhs(ctx)))
            .or(unequal.map(|op| (op.lhs(ctx), op.rhs(ctx))));
        let Some((lhs, rhs)) = sides.filter(|(lhs, _)| self.nodes.contains_key(lhs)) else {
            return vec![Guard::Opaque];
        };
        let sides = (lhs, rhs, IntRange::I32);
        vec![self.less(sides, -1), self.less(flipped(sides), -1)]
    }

    fn less(&mut self, (low, high, range): (Value, Value, IntRange), margin: i128) -> Guard {
        Guard::Less {
            low: self.record_use(low, range),
            margin,
            high: self.record_use(high, range),
        }
    }
}

impl WordLine {
    /// Returns the sum, or `None` if it can't be written in this form.
    fn plus(self, other: Self) -> Option<Self> {
        let is_one = self.root.is_none() || other.root.is_none();
        is_one.then(|| Self {
            root: self.root.or(other.root),
            factor: self.factor.wrapping_add(other.factor),
            offset: self.offset.wrapping_add(other.offset),
        })
    }

    /// Returns the product, or `None` if it can't be written in this form.
    fn times(self, other: Self) -> Option<Self> {
        match (self.root, other.root) {
            (_, None) => Some(self.scaled(other.offset)),
            (None, _) => Some(other.scaled(self.offset)),
            _ => None,
        }
    }

    fn scaled(self, factor: u32) -> Self {
        Self {
            root: self.root,
            factor: self.factor.wrapping_mul(factor),
            offset: self.offset.wrapping_mul(factor),
        }
    }
}

fn flipped((lhs, rhs, range): (Value, Value, IntRange)) -> (Value, Value, IntRange) {
    (rhs, lhs, range)
}

fn is_constant(ctx: &Context, op: Ptr<Operation>, holds: bool) -> bool {
    op.as_op::<ConstantOp>(ctx).is_some_and(|constant| {
        let value = constant.get_value(ctx);
        let bool = (&*value as &dyn Attribute).downcast_ref::<BoolAttr>();
        bool.is_some_and(|bool| bool.0 == holds)
    })
}

/// Replaces the operands of `node` with their new indices in `moved`.
fn renumbered(node: HostNode, moved: &[NodeId]) -> HostNode {
    let to = |id: NodeId| moved[id];
    match node {
        HostNode::Add(a, b) => HostNode::Add(to(a), to(b)),
        HostNode::Sub(a, b) => HostNode::Sub(to(a), to(b)),
        HostNode::Mul(a, b) => HostNode::Mul(to(a), to(b)),
        HostNode::Div(a, b) => HostNode::Div(to(a), to(b)),
        HostNode::Rem(a, b) => HostNode::Rem(to(a), to(b)),
        HostNode::Min(a, b) => HostNode::Min(to(a), to(b)),
        HostNode::Max(a, b) => HostNode::Max(to(a), to(b)),
        HostNode::ShiftLeft(a, b) => HostNode::ShiftLeft(to(a), to(b)),
        HostNode::ShiftRight(a, b) => HostNode::ShiftRight(to(a), to(b)),
        HostNode::And(a, b) => HostNode::And(to(a), to(b)),
        HostNode::Pick(pick) => {
            let all = |guards: Vec<Guard>| {
                let moved = guards.iter().map(|guard| guard.renumbered(to));
                moved.collect()
            };
            HostNode::Pick(Pick {
                holds: all(pick.holds),
                fails: all(pick.fails),
                on_true: to(pick.on_true),
                on_false: to(pick.on_false),
            })
        }
        HostNode::Cast(a) => HostNode::Cast(to(a)),
        HostNode::DynamicMeta { base_word, offset } => HostNode::DynamicMeta {
            base_word,
            offset: to(offset),
        },
        leaf => leaf,
    }
}

/// Removes the expressions that no access or loop of `program` uses.
fn pruned(program: HostProgram) -> HostProgram {
    let mut needed = vec![false; program.exprs.len()];
    for host_loop in &program.loops {
        if let LoopCount::Counted { start, end, step } = &host_loop.count {
            [*start, *end, *step]
                .iter()
                .for_each(|node| needed[*node] = true);
        }
    }
    for access in &program.accesses {
        needed[access.word] = true;
        let compared = access.guards.iter().flat_map(Guard::operands);
        compared.for_each(|node| needed[node] = true);
    }
    for id in (0..needed.len()).rev().collect::<Vec<_>>() {
        let used = program.exprs[id].node.operands();
        used.filter(|_| needed[id])
            .collect::<Vec<_>>()
            .into_iter()
            .for_each(|operand| needed[operand] = true);
    }
    let mut exprs = Vec::new();
    let mut moved = vec![0; needed.len()];
    for (id, expr) in program.exprs.into_iter().enumerate() {
        if needed[id] {
            moved[id] = exprs.len();
            exprs.push(HostExpr {
                node: renumbered(expr.node, &moved),
                range: expr.range,
            });
        }
    }
    let count = |count: LoopCount| match count {
        LoopCount::Counted { start, end, step } => LoopCount::Counted {
            start: moved[start],
            end: moved[end],
            step: moved[step],
        },
        LoopCount::Unbounded => LoopCount::Unbounded,
    };
    let loops = program.loops.into_iter().map(|host_loop| HostLoop {
        count: count(host_loop.count),
        ..host_loop
    });
    let guard = |guard: Guard| guard.renumbered(|node| moved[node]);
    let accesses = program.accesses.into_iter().map(|access| AccessSite {
        word: moved[access.word],
        // The first word of a group is also the word of an access, so it is still there.
        group: access.group.map(|group| StoreGroup {
            first: moved[group.first],
            ..group
        }),
        guards: access.guards.into_iter().map(guard).collect(),
        ..access
    });
    HostProgram {
        loops: loops.collect(),
        accesses: accesses.collect(),
        exprs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_what_an_access_needs_is_kept() {
        let mut recorder = HostRecorder::default();
        recorder.record_constant(7);
        let three = recorder.record_constant(3);
        recorder.record_constant(9);
        let sum = recorder.record_expr(HostNode::Add(three, three), IntRange::U32);
        recorder.record_access(
            SiteId::default(),
            AccessKind::Store,
            AccessSpan {
                buffer: 0,
                word: sum,
                word_count: 1,
                is_aligned: true,
            },
        );
        let program = recorder.into_program();
        assert_eq!(program.exprs.len(), 2);
        assert_eq!(program.exprs[1].node, HostNode::Add(0, 0));
        assert_eq!(program.accesses[0].word, 1);
    }

    #[test]
    fn a_loop_that_may_return_hides_its_accesses() {
        let mut recorder = HostRecorder::default();
        let zero = recorder.record_constant(0);
        recorder.record_loop(0, LoopCount::Unbounded);
        recorder.record_access(
            SiteId::default(),
            AccessKind::Load,
            AccessSpan {
                buffer: 0,
                word: zero,
                word_count: 1,
                is_aligned: true,
            },
        );
        recorder.record_loop_end(true);
        let program = recorder.into_program();
        assert_eq!(program.accesses[0].guards, [Guard::Opaque]);
    }

    /// Returns whether each of the words at `offsets` from `base` directly follows the one before.
    fn are_in_a_row(
        base: impl FnOnce(&mut HostRecorder) -> NodeId,
        offsets: [i128; 3],
        range: IntRange,
    ) -> [bool; 2] {
        let mut recorder = HostRecorder::default();
        let base = base(&mut recorder);
        let words = offsets.map(|offset| {
            let offset = recorder.record_constant(offset);
            let sum = recorder.record_expr(HostNode::Add(base, offset), range);
            let one = recorder.record_constant(1);
            recorder.record_expr(HostNode::Mul(sum, one), IntRange::U32)
        });
        [0, 1].map(|at| recorder.is_right_after(words[at], words[at + 1]))
    }

    fn unknown(recorder: &mut HostRecorder) -> NodeId {
        recorder.record_expr(HostNode::Unknown(None), IntRange::U32)
    }

    #[test]
    fn words_are_in_a_row_when_each_is_one_further() {
        let follow = |offsets| are_in_a_row(unknown, offsets, IntRange::U32);
        assert_eq!(follow([0, 1, 2]), [true, true]);
        assert_eq!(follow([5, 6, 8]), [true, false]);
        assert_eq!(follow([1, 0, 1]), [false, true]);
        assert_eq!(follow([-1, 0, 0]), [true, false]);
    }

    #[test]
    fn constant_words_are_in_a_row_too() {
        let constant = |recorder: &mut HostRecorder| recorder.record_constant(40);
        let follow = are_in_a_row(constant, [2, 3, 4], IntRange::U32);
        assert_eq!(follow, [true, true]);
    }

    #[test]
    fn a_sum_that_wraps_early_is_not_followed() {
        let bytes = IntRange { min: 0, max: 255 };
        assert_eq!(are_in_a_row(unknown, [0, 1, 2], bytes), [false, false]);
    }

    #[test]
    fn fields_of_an_item_are_in_a_row() {
        let mut recorder = HostRecorder::default();
        let item = unknown(&mut recorder);
        // The address of each field is computed separately.
        let [first, second] = [0, 1].map(|field| {
            let [stride, field] = [4, field].map(|number| recorder.record_constant(number));
            let start = recorder.record_expr(HostNode::Mul(item, stride), IntRange::U32);
            recorder.record_expr(HostNode::Add(start, field), IntRange::U32)
        });
        assert!(recorder.is_right_after(first, second));
    }

    #[test]
    fn words_of_two_unknown_numbers_are_not_in_a_row() {
        let mut recorder = HostRecorder::default();
        let [one, other] = [0; 2].map(|_| unknown(&mut recorder));
        let step = recorder.record_constant(1);
        let next = recorder.record_expr(HostNode::Add(other, step), IntRange::U32);
        assert!(!recorder.is_right_after(one, next));
    }

    #[test]
    fn choices_only_the_device_makes_are_two_values() {
        let mut recorder = HostRecorder::default();
        let numbers = [3, 8].map(|number| recorder.record_constant(number));
        let branches = [0; 2].map(|_| unknown_branch(&recorder));
        let [one, other] = branches.map(|branch| recorder.record_pick(&branch, numbers));
        assert!(!recorder.is_same(one, other));
    }

    #[test]
    fn a_group_is_known_by_each_of_its_stores() {
        let mut recorder = HostRecorder::default();
        recorder.record_constant(7);
        let words = [4, 5, 6].map(|number| recorder.record_constant(number));
        let ids = [0, 1, 2].map(|part| SiteId { operation: 1, part });
        for (id, word) in ids.into_iter().zip(words) {
            let span = AccessSpan {
                buffer: 0,
                word,
                word_count: 1,
                is_aligned: true,
            };
            recorder.record_access(id, AccessKind::Store, span);
        }
        recorder.record_group(words[1], &ids[1..]);
        let program = recorder.into_program();
        let groups = program.accesses.iter().map(|access| access.group);
        let group = StoreGroup {
            first: program.accesses[1].word,
            word_count: 2,
        };
        assert_eq!(groups.collect::<Vec<_>>(), [None, Some(group), Some(group)]);
    }

    /// Returns a branch with an unknown condition.
    fn unknown_branch(recorder: &HostRecorder) -> BranchRecord {
        BranchRecord {
            holds: vec![Guard::Opaque],
            fails: vec![Guard::Opaque],
            before: recorder.held(),
            starts: [recorder.held(), recorder.held()],
        }
    }

    #[test]
    fn a_value_of_truth_is_decided_by_what_it_was_picked_by() {
        let mut recorder = HostRecorder::default();
        let [one, zero, unit] = [1, 0, 40].map(|number| recorder.record_constant(number));
        let below = Guard::Less {
            low: unit,
            margin: 0,
            high: one,
        };
        let branch = BranchRecord {
            holds: vec![below.clone()],
            ..unknown_branch(&recorder)
        };
        let truth = recorder.record_pick(&branch, [one, zero]);
        assert_eq!(recorder.record_decided(truth, true), [below]);
        assert_eq!(recorder.record_decided(truth, false), [Guard::Opaque]);
    }
}
