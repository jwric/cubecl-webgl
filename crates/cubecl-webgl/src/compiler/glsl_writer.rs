//! Writes the body of a kernel, operation by operation.

use core::{fmt::Write, result::Result};
use std::collections::BTreeSet;

use cubecl_ir::{
    attributes::IndexAttr,
    dialect::memory::{DeclareVariableOp, IndexOp, LoadOp, StoreOp, StructFieldOp},
    prelude::*,
};
use hashbrown::{HashMap, HashSet};
use pliron::{
    attribute::Attribute, basic_block::BasicBlock, builtin::ops::ConstantOp,
    linked_list::ContainsLinkedList,
};

use itertools::Itertools;

use super::{
    AtomicKind, AtomicStep, FoldTarget, REQUEST_ASKED, REQUEST_WORDS, Refusal,
    glsl_type::{GlslScalar, GlslType},
    host_recorder::{AccessSpan, BranchRecord, HostRecorder},
    phased_kernel::{HostCondition, PhaseUpdate, StateLayout, Step},
    piece_splitter::{
        CrossingValue, FollowedWord, HostCount, ItemId, KeptPlace, MAX_LOCAL_WORDS, MemoryOwner,
        PieceSplitter, Scope,
    },
    state_keeper::{PieceItems, StateKeeper, unit_word},
    store_grouper::{StoreGrouper, WrittenStore},
};
use crate::host::{
    AccessKind, Guard, HeldStore, HostFormula, HostNode, IntRange, KeptOrder, LoopCount, NodeId,
    SiteId,
};

const TEXEL_WORDS: usize = 4;

/// Address of a held store that the unit hasn't reached yet. It belongs to no page and is larger
/// than any valid address.
const NO_PLACE: &str = "0xf8000000u";

/// An operation that can be written as GLSL ES 3.00.
#[op_interface]
pub trait OpToGlsl {
    verify_op_succ!();

    /// Writes the operation to `writer`, and returns how control continues.
    fn to_glsl(&self, ctx: &Context, writer: &mut GlslWriter) -> Flow;
}

/// How control continues after an operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flow {
    /// Continues with the next operation.
    Falls,
    /// Continues with the next operation, unless the unit returned.
    MayReturn,
    /// Always returns from the kernel.
    Returns,
}

/// The location a pointer refers to.
#[derive(Debug, Clone)]
pub enum Place {
    /// Words of a binding.
    Buffer(BufferPlace),
    /// A shader variable, or a part of one.
    Local(LocalPlace),
}

/// A shader variable, or a part of one.
#[derive(Debug, Clone)]
pub struct LocalPlace {
    /// GLSL expression that names it.
    pub name: String,
    /// Item that holds the variable, if several pieces use it.
    pub item: Option<ItemId>,
}

/// Words of a binding.
#[derive(Debug, Clone)]
pub struct BufferPlace {
    /// Position of the binding.
    pub buffer: usize,
    /// GLSL expression for the first word.
    pub word: String,
    /// Host expression for the first word.
    pub node: NodeId,
    /// A number that always divides the first word, or zero if the first word is always zero.
    pub multiple: usize,
}

/// The code of one piece while it is written.
#[derive(Debug, Default)]
struct PieceText {
    /// Recomputes values of other pieces, before the rest of the code.
    prelude: String,
    body: String,
    /// GLSL expression for each value seen so far.
    names: HashMap<Value, String>,
    recorder: HostRecorder,
    items: PieceItems,
    /// Number of blocks opened in this piece for the current scopes.
    open_count: usize,
    /// Whether lines are added to the prelude.
    is_in_prelude: bool,
    /// Number of the first operation.
    first_operation: Option<u32>,
    /// Stores whose last value is held in shader variables.
    held: BTreeSet<HeldStore>,
    /// Merges adjacent stores.
    grouper: StoreGrouper,
    /// Whether units make an atomic request at the end.
    asks: bool,
    /// Phase word assignments to apply after the piece, except those for items the piece sets.
    updates: Vec<PhaseUpdate>,
    /// Host expression of each mask that the host tracks.
    masks: HashMap<ItemId, NodeId>,
    /// Branch record of each scope opened in the piece, outermost first, with the value of the
    /// scope's mask inside it. `None` if the mask differs between units.
    branches: Vec<Option<(BranchRecord, bool)>>,
}

/// Writes the statements that run one unit of a kernel.
///
/// # Guarantees
///
/// - Anything unsupported is recorded as a [`Refusal`], and writing continues.
#[derive(Debug, Default)]
pub struct GlslWriter {
    /// Piece being written.
    piece: PieceText,
    /// Finished pieces.
    pieces: Vec<PieceText>,
    splitter: PieceSplitter,
    order: KeptOrder,
    /// Identifies the next access.
    site: SiteId,
    declarations: String,
    /// Values created by any piece so far.
    made: HashSet<Value>,
    /// Number of bindings of the kernel itself.
    binding_count: usize,
    /// Position of each binding, by pointer.
    buffers: HashMap<Value, usize>,
    /// Targets of the atomic operations that are logged like stores.
    folds: Vec<FoldTarget>,
    /// Declared structs. The index is part of the name.
    structs: Vec<GlslType>,
    /// Unsupported features found so far, in the order of the kernel.
    refusals: Vec<Refusal>,
    name_count: usize,
    shared_bytes: usize,
}

impl GlslWriter {
    /// Creates a writer for a kernel with `binding_count` bindings. `buffers` gives the pointer and
    /// position of each binding the kernel uses, `splitter` decides where the kernel is split, and
    /// `order` says how units see their own stores.
    pub fn new(
        buffers: impl IntoIterator<Item = (Value, usize)>,
        binding_count: usize,
        splitter: PieceSplitter,
        order: KeptOrder,
    ) -> Self {
        Self {
            buffers: buffers.into_iter().collect(),
            binding_count,
            splitter,
            order,
            ..Self::default()
        }
    }

    /// Returns whether `operation` splits the kernel or contains an operation that does.
    pub fn is_cut(&self, operation: Ptr<Operation>) -> bool {
        self.splitter.survey().is_cut(operation)
    }

    /// Returns whether the host tracks the loop `operation`.
    pub fn is_followed_loop(&self, operation: Ptr<Operation>) -> bool {
        self.splitter.is_followed_loop(operation)
    }

    /// Returns whether `operation` is an atomic operation that is logged like a store.
    pub fn is_folded(&self, operation: Ptr<Operation>) -> bool {
        self.splitter.survey().is_folded(operation)
    }

    /// Returns whether the variable at `pointer` is kept in a buffer.
    pub fn is_in_memory(&self, pointer: Value) -> bool {
        self.splitter.survey().place_of(&pointer).is_some()
    }

    /// Returns the number of the operation being written.
    pub fn operation_number(&self) -> u32 {
        self.site.operation
    }

    /// Returns whether the kernel is split or keeps variables in buffers.
    pub fn is_phased(&self) -> bool {
        self.splitter.survey().is_phased()
    }

    /// Adds `size_bytes` to the shared memory declared by the kernel.
    pub fn write_shared_bytes(&mut self, size_bytes: usize) {
        self.shared_bytes += size_bytes;
    }

    /// Returns the recorder of the current piece.
    pub fn recorder_mut(&mut self) -> &mut HostRecorder {
        &mut self.piece.recorder
    }

    /// Records that the kernel needs something unsupported.
    pub fn write_refusal(&mut self, refusal: Refusal) {
        self.refusals.push(refusal);
    }

    /// Writes a line of code.
    pub fn write_line(&mut self, line: impl AsRef<str>) {
        let text = match self.piece.is_in_prelude {
            true => &mut self.piece.prelude,
            false => &mut self.piece.body,
        };
        text.push_str(line.as_ref());
        text.push('\n');
    }

    /// Writes the kernel whose body is `block`.
    pub fn write_kernel(&mut self, ctx: &Context, block: Ptr<BasicBlock>) {
        self.record_followed();
        match self.splitter.survey().is_left_early() {
            true => self.write_left_kernel(ctx, block),
            false => drop(self.write_block(ctx, block)),
        }
    }

    /// Writes a return inside a branch or a loop.
    pub fn write_early_return(&mut self) {
        let masks: Vec<ItemId> = match self.is_phased() {
            true => self.splitter.outer_masks().collect(),
            false => Vec::new(),
        };
        for mask in masks {
            let name = self.write_item(mask);
            self.piece.items.stored.insert(mask);
            self.write_line(format!("{name} = false;"));
        }
        self.write_line("return;");
    }

    /// Writes the operations of `block`. Conditions recorded inside it end with it.
    pub fn write_block(&mut self, ctx: &Context, block: Ptr<BasicBlock>) -> Flow {
        let guard_count = self.piece.recorder.guard_count();
        let piece = self.pieces.len();
        let mut flow = Flow::Falls;
        let operations: Vec<_> = block.deref(ctx).iter(ctx).collect();
        for operation in operations {
            self.write_cut_before(operation);
            flow = match (flow, self.write_operation(ctx, operation)) {
                (_, Flow::Returns) => Flow::Returns,
                (Flow::Falls, next) => next,
                (held, _) => held,
            };
        }
        // Stores can't be merged across blocks, because a unit that ran this one may skip the next.
        self.write_group();
        // If a new piece started, its conditions are those of the open scopes, which end
        // separately.
        if piece == self.pieces.len() {
            self.piece.recorder.record_guards_end(guard_count);
        }
        flow
    }

    /// Writes the operations of `block` as an arm of `branch` that runs if `guards` hold.
    pub fn write_arm(
        &mut self,
        ctx: &Context,
        block: Ptr<BasicBlock>,
        (branch, arm): (u32, u32),
        guards: Vec<Guard>,
    ) -> Flow {
        let guard_count = self.piece.recorder.guard_count();
        self.piece.recorder.record_arm(branch, arm);
        self.piece.recorder.record_guards(guards);
        let flow = self.write_block(ctx, block);
        self.piece.recorder.record_guards_end(guard_count);
        self.piece.recorder.record_arm_end();
        flow
    }

    /// Writes a declaration that initializes `value` with `expr`.
    pub fn write_value(&mut self, ctx: &Context, value: Value, expr: &str) {
        let ty = self.write_type(ctx, value.get_type(ctx));
        let type_name = self.write_type_name(&ty);
        self.write_set_variable(value, &type_name, expr);
    }

    /// Declares a variable of type `type_name` for `value`, initialized with `expr`.
    pub fn write_set_variable(&mut self, value: Value, type_name: &str, expr: &str) {
        let line = match self.write_item_set(value) {
            Some(name) => format!("{name} = {expr};"),
            None => format!("{type_name} {} = {expr};", self.write_own_name(value)),
        };
        self.write_line(line);
    }

    /// Declares an uninitialized variable of type `type_name` for `value`, and returns its name.
    pub fn write_variable(&mut self, value: Value, type_name: &str) -> String {
        if let Some(name) = self.write_item_set(value) {
            return name;
        }
        let name = self.write_own_name(value);
        self.write_line(format!("{type_name} {name};"));
        name
    }

    /// Uses `expr` in place of `value` from here on.
    pub fn write_alias(&mut self, value: Value, expr: impl Into<String>) {
        self.made.insert(value);
        self.piece.recorder.record_made(value);
        self.piece.names.insert(value, expr.into());
    }

    /// Returns a new name for `value`, which this piece creates.
    pub fn write_own_name(&mut self, value: Value) -> String {
        let name = self.write_new_name("v");
        self.write_alias(value, name.clone());
        name
    }

    /// Returns the name of `value` in this piece, importing it if another piece created it.
    pub fn write_name(&mut self, ctx: &Context, value: Value) -> String {
        if let Some(name) = self.piece.names.get(&value) {
            return name.clone();
        }
        match self.made.contains(&value) {
            true => self.write_import(ctx, value),
            // The operation that creates the value was refused. Name it anyway, to check the rest
            // of the kernel.
            false => self.write_own_name(value),
        }
    }

    /// Imports the values that `condition` compares into this piece, so that the host can evaluate
    /// them. Values that depend on saved state of the units are skipped.
    pub fn write_compared(&mut self, ctx: &Context, condition: Value) {
        let Some(operation) = condition.defining_op() else {
            return;
        };
        for operand in operation.operands(ctx) {
            let is_missing = !self.piece.names.contains_key(&operand);
            let is_elsewhere = self.made.contains(&operand) && is_missing;
            let is_known = |writer: &Self| {
                let item = writer.splitter.item_of(&operand);
                let followed = item.and_then(|item| writer.splitter.item(item).followed);
                followed.is_some() || writer.splitter.is_recomputed(ctx, operand)
            };
            match is_elsewhere && is_known(self) {
                true => drop(self.write_import(ctx, operand)),
                false => self.write_compared(ctx, operand),
            }
        }
    }

    /// Returns a new unique name that starts with `prefix`.
    pub fn write_new_name(&mut self, prefix: &str) -> String {
        self.name_count += 1;
        format!("{prefix}{}", self.name_count)
    }

    /// Converts the type `ty`. If that fails, records a refusal and returns `uint`.
    pub fn write_type(&mut self, ctx: &Context, ty: TypeHandle) -> GlslType {
        GlslType::try_from_ir(ctx, ty).unwrap_or_else(|refusal| {
            self.write_refusal(refusal);
            GlslType::Scalar(GlslScalar::Uint)
        })
    }

    /// Returns the GLSL name of `ty`, declaring its structs if needed.
    pub fn write_type_name(&mut self, ty: &GlslType) -> String {
        self.write_declarations(ty);
        self.type_name(ty)
    }

    /// Writes statements that set `target`, of type `ty`, to zero.
    pub fn write_zero(&mut self, target: &str, ty: &GlslType) {
        match ty {
            GlslType::Scalar(scalar) => {
                self.write_line(format!("{target} = {};", scalar.as_zero()))
            }
            GlslType::Vector(scalar, _) => {
                let type_name = self.write_type_name(ty);
                self.write_line(format!("{target} = {type_name}({});", scalar.as_zero()));
            }
            GlslType::Array {
                element, length, ..
            } => {
                let index = self.write_new_name("i");
                self.write_line(format!(
                    "for (int {index} = 0; {index} < {length}; ++{index}) {{"
                ));
                let path = ty.element_path(&index);
                self.write_zero(&format!("{target}{path}"), element);
                self.write_line("}");
            }
            GlslType::Struct(members) => {
                for (position, member) in members.iter().enumerate() {
                    self.write_zero(&format!("{target}.m{position}"), &member.ty);
                }
            }
        }
    }

    /// Writes a loop that sets the variable at `pointer`, which is kept in a buffer, to zero.
    pub fn write_kept_zeros(&mut self, ctx: &Context, pointer: Value) {
        let word_count = self.write_pointee(ctx, pointer).word_count();
        let Some(Place::Buffer(start)) = self.write_place(ctx, pointer) else {
            return;
        };
        let texel_count = word_count.div_ceil(TEXEL_WORDS);
        let recorder = &mut self.piece.recorder;
        let [from, to, step, stride] =
            [0, texel_count, 1, TEXEL_WORDS].map(|number| recorder.record_constant(number as i128));
        let count = LoopCount::Counted {
            start: from,
            end: to,
            step,
        };
        let id = recorder.record_loop(self.site.operation, count);
        let texel = recorder.record_expr(HostNode::LoopVariable(id), IntRange::U32);
        let offset = recorder.record_expr(HostNode::Mul(texel, stride), IntRange::U32);
        let node = recorder.record_expr(HostNode::Add(start.node, offset), IntRange::U32);
        let index = self.write_new_name("i");
        self.write_line(format!(
            "for (uint {index} = 0u; {index} < {texel_count}u; ++{index}) {{"
        ));
        let place = BufferPlace {
            word: sum(&start.word, &format!("{index} * {TEXEL_WORDS}u")),
            node,
            ..start
        };
        let words = (GlslScalar::Uint, TEXEL_WORDS);
        self.write_words(AccessKind::Store, "uvec4(0u)", place, words);
        self.write_line("}");
        self.piece.recorder.record_loop_end(false);
    }

    /// Returns the location that `pointer` refers to. If it can't be determined, records a refusal
    /// and returns `None`.
    pub fn write_place(&mut self, ctx: &Context, pointer: Value) -> Option<Place> {
        if let Some(buffer) = self.buffers.get(&pointer) {
            let buffer = *buffer;
            return Some(Place::Buffer(BufferPlace {
                buffer,
                word: "0u".into(),
                node: self.piece.recorder.record_constant(0),
                multiple: 0,
            }));
        }
        let Some(op) = pointer.defining_op() else {
            self.write_refusal(Refusal::Pointer("a block argument".into()));
            return None;
        };
        if let Some(place) = self.splitter.survey().place_of(&pointer) {
            return Some(Place::Buffer(self.write_kept_place(place)));
        }
        if op.as_op::<DeclareVariableOp>(ctx).is_some() {
            return Some(Place::Local(LocalPlace {
                name: self.write_name(ctx, pointer),
                item: self.splitter.item_of(&pointer),
            }));
        }
        if let Some(index) = op.as_op::<IndexOp>(ctx) {
            let base = self.write_place(ctx, index.base(ctx))?;
            let ty = self.write_pointee(ctx, index.base(ctx));
            return Some(self.write_index(ctx, base, &ty, index.index(ctx)));
        }
        if let Some(field) = op.as_op::<StructFieldOp>(ctx) {
            let base = self.write_place(ctx, field.base(ctx))?;
            let ty = self.write_pointee(ctx, field.base(ctx));
            return Some(self.write_field(base, &ty, field.field(ctx).0));
        }
        self.write_refusal(Refusal::Pointer(op.dyn_op(ctx).get_opid().to_string()));
        None
    }

    /// Returns the type that `pointer` points to.
    pub fn write_pointee(&mut self, ctx: &Context, pointer: Value) -> GlslType {
        use cubecl_ir::interfaces::TypedExt;
        let ty = pointer.get_type(ctx).unwrap_ptr(ctx);
        self.write_type(ctx, ty)
    }

    /// Writes a load of type `ty` from `place`, and returns the expression that holds the value.
    pub fn write_load(&mut self, place: Place, ty: &GlslType) -> String {
        match place {
            Place::Local(place) => place.name,
            Place::Buffer(place) => {
                let type_name = self.write_type_name(ty);
                let target = self.write_new_name("l");
                self.write_line(format!("{type_name} {target};"));
                self.write_buffer_access(AccessKind::Load, &target, place, ty);
                target
            }
        }
    }

    /// Writes a store of `value`, of type `ty`, to `place`.
    pub fn write_store(&mut self, place: Place, value: &str, ty: &GlslType) {
        match place {
            Place::Local(place) => {
                if let Some(item) = place.item {
                    self.write_changed_item(item);
                }
                self.write_line(format!("{} = {value};", place.name));
            }
            Place::Buffer(place) => self.write_buffer_access(AccessKind::Store, value, place, ty),
        }
    }

    /// Writes an atomic operation `kind` on the word at `place` with the operand `value`, which is
    /// applied when the piece ends.
    pub fn write_fold(&mut self, kind: AtomicKind, value: &str, place: BufferPlace) {
        let target = FoldTarget {
            buffer: place.buffer,
            kind,
        };
        let known = self.folds.iter().position(|fold| *fold == target);
        let fold = known.unwrap_or(self.folds.len());
        self.folds.extend(known.is_none().then_some(target));
        self.write_words(AccessKind::Fold(fold), value, place, (GlslScalar::Uint, 1));
    }

    /// Returns the finished kernel, or the refusals if there were any.
    pub fn into_parts(mut self) -> Result<WrittenKernel, Vec<Refusal>> {
        if !self.refusals.is_empty() {
            return Err(self.refusals);
        }
        self.end_piece();
        let first_binding = self.state_binding();
        let request_binding = self.request_binding();
        let is_left_early = self.splitter.survey().is_left_early();
        let mut pieces = core::mem::take(&mut self.pieces);
        let items: Vec<PieceItems> = pieces.iter().map(|piece| piece.items.clone()).collect();
        let keeper = StateKeeper::new(self.splitter.items(), &items, self.splitter.loops());
        let written = pieces.iter_mut().enumerate().map(|(position, piece)| {
            let type_name = |ty: &GlslType| self.type_name(ty);
            let recorder = &mut piece.recorder;
            let kept = keeper.keep_items(position, first_binding, recorder, type_name);
            let mut kept = kept;
            if piece.asks {
                let span = request_span(recorder, request_binding);
                recorder.record_access(SiteId::default(), AccessKind::Store, span);
                kept.declared.push_str("uvec4 asked;\n");
                kept.before.push_str("asked = uvec4(0u);\n");
                kept.after.push_str(&format!(
                    "st4_{request_binding}(unit_index * {REQUEST_WORDS}u, asked);\n"
                ));
            }
            let held = held_declarations(&piece.held);
            let own = [&piece.prelude, &held, &piece.body];
            let own = own.into_iter().join("");
            let (declarations, body) = match is_left_early {
                // The code goes in a function of its own, so that a unit that returns early still
                // saves its state.
                true => (
                    format!("{}void piece() {{\n{own}}}\n", kept.declared),
                    format!("{}piece();\n{}", kept.before, kept.after),
                ),
                false => (
                    String::new(),
                    [kept.declared, kept.before, own, kept.after].concat(),
                ),
            };
            WrittenPiece {
                declarations: format!("{}{declarations}", self.declarations),
                body,
                recorder: core::mem::take(recorder),
            }
        });
        let pieces: Vec<WrittenPiece> = written.collect();
        let (state, first_words) = (keeper.layout(), keeper.first_words().to_vec());
        let survey = self.splitter.survey();
        Ok(WrittenKernel {
            shared_bytes: self.shared_bytes,
            is_phased: survey.is_phased(),
            waits_within: survey.waits_within(),
            shared_words: survey.words_of(MemoryOwner::Cube),
            unit_words: survey.words_of(MemoryOwner::Unit),
            request_words: u32::from(survey.has_requests()) * REQUEST_WORDS,
            state,
            phase_word_count: self.splitter.phase_word_count(),
            folds: self.folds,
            steps: self.splitter.into_steps(
                |piece| pieces[piece].recorder.has_stores(),
                |item| first_words[item],
            ),
            pieces,
        })
    }

    /// Returns whether the kernel has to be written again.
    pub fn is_astray(&self) -> bool {
        self.splitter.is_astray()
    }

    /// Returns the splitter, which knows the values that several pieces need.
    pub fn into_splitter(self) -> PieceSplitter {
        self.splitter
    }
}

/// The output of a [`GlslWriter`].
#[derive(Debug)]
pub struct WrittenKernel {
    /// Whether the kernel is split or keeps variables in buffers.
    pub is_phased: bool,
    /// Whether a barrier stays inside a piece.
    pub waits_within: bool,
    /// Pieces of the kernel.
    pub pieces: Vec<WrittenPiece>,
    /// Steps that run the pieces.
    pub steps: Vec<Step>,
    /// Size of the shared memory the kernel declares.
    pub shared_bytes: usize,
    /// Shared memory per cube, a whole number of texels.
    pub shared_words: u32,
    /// Memory per unit for variables that are too large for shader variables.
    pub unit_words: u32,
    /// Size of a unit's atomic request.
    pub request_words: u32,
    /// Layout of the state that units save between pieces.
    pub state: StateLayout,
    /// Number of words the host sets before each phase.
    pub phase_word_count: usize,
    /// Targets of the atomic operations that are logged like stores, by position.
    pub folds: Vec<FoldTarget>,
}

/// One piece of a kernel.
#[derive(Debug)]
pub struct WrittenPiece {
    /// Structs and functions the body needs.
    pub declarations: String,
    /// Statements that run one unit.
    pub body: String,
    /// Accesses and expressions for the host.
    pub recorder: HostRecorder,
}

impl GlslWriter {
    /// Writes a kernel whose units can return early. A mask around every piece tells which units
    /// are still running.
    fn write_left_kernel(&mut self, ctx: &Context, block: Ptr<BasicBlock>) {
        let mask = self.write_condition("true");
        self.write_scope(mask, true, Vec::new());
        self.write_block(ctx, block);
        self.write_scope_end();
    }

    /// Ends the piece if the kernel has to be split right before `operation`.
    fn write_cut_before(&mut self, operation: Ptr<Operation>) {
        let survey = self.splitter.survey();
        let number = survey.number_of(operation);
        let first = self.piece.first_operation.unwrap_or(number);
        if survey.is_cut_before(operation, first) {
            self.write_cut();
        }
        self.piece.first_operation.get_or_insert(number);
    }

    fn write_operation(&mut self, ctx: &Context, operation: Ptr<Operation>) -> Flow {
        let site = SiteId {
            operation: self.splitter.survey().number_of(operation),
            part: 0,
        };
        let around = core::mem::replace(&mut self.site, site);
        let op = operation.dyn_op(ctx);
        // Pending stores can stay open across loads and pure operations, since those may as well
        // run before them.
        let is_apart = operation.as_op::<LoadOp>(ctx).is_none()
            && operation.as_op::<StoreOp>(ctx).is_none()
            && !PieceSplitter::is_pure(ctx, operation);
        is_apart.then(|| self.write_group());
        let flow = match op_cast::<dyn OpToGlsl>(&*op) {
            Some(op) => op.to_glsl(ctx, self),
            None => {
                self.write_refusal(Refusal::from_operation(&op.get_opid().to_string()));
                // The results still get names, so that the rest of the kernel is checked too.
                Flow::Falls
            }
        };
        self.site = around;
        if operation.as_op::<LoadOp>(ctx).is_none() && operation.as_op::<StoreOp>(ctx).is_none() {
            let operands: Vec<Value> = operation.deref(ctx).operands().collect();
            self.piece.recorder.record_changes(operands);
        }
        flow
    }

    /// Returns the name of the item for `value`, which this piece sets, or `None` if no other piece
    /// uses the value.
    fn write_item_set(&mut self, value: Value) -> Option<String> {
        let item = self.splitter.item_of(&value)?;
        self.splitter.split_home(item);
        self.write_changed_item(item);
        let name = self.write_mask(item);
        self.write_alias(value, name.clone());
        Some(name)
    }

    /// Returns the name of `item`, which this piece overwrites completely.
    fn write_mask(&mut self, item: ItemId) -> String {
        self.piece.items.named.insert(item);
        self.piece.items.stored.insert(item);
        self.splitter.item(item).name.clone()
    }

    /// Returns the name of `item`, whose saved value this piece needs.
    fn write_item(&mut self, item: ItemId) -> String {
        let is_new = self.piece.items.named.insert(item);
        self.piece.items.loaded.extend(is_new.then_some(item));
        self.splitter.item(item).name.clone()
    }

    /// Makes `value`, which another piece created, available in this piece and returns its name.
    fn write_import(&mut self, ctx: &Context, value: Value) -> String {
        if let Some((word, range)) = self.splitter.phase_word_of(&value) {
            let ty = self.write_type(ctx, value.get_type(ctx));
            let type_name = self.write_type_name(&ty);
            let recorder = &mut self.piece.recorder;
            recorder.record(value, HostNode::PhaseWord(word), range);
            self.write_alias(value, format!("{type_name}(phase_word({word}))"));
            return self.write_name(ctx, value);
        }
        if self.splitter.is_recomputed(ctx, value) {
            let operation = value.defining_op().expect("an operation should make it");
            let was_in_prelude = core::mem::replace(&mut self.piece.is_in_prelude, true);
            self.write_operation(ctx, operation);
            self.piece.is_in_prelude = was_in_prelude;
            return self.write_name(ctx, value);
        }
        let declared = value.defining_op();
        let is_variable = declared.is_some_and(|op| op.is_op::<DeclareVariableOp>(ctx));
        let Some(item) = self.splitter.item_of(&value) else {
            let ty = match is_variable {
                true => self.write_pointee(ctx, value),
                false => self.write_type(ctx, value.get_type(ctx)),
            };
            let crossing = CrossingValue {
                value,
                ty,
                is_variable,
            };
            self.splitter.split_value(crossing);
            return self.write_own_name(value);
        };
        let name = self.write_item(item);
        self.write_alias(value, name.clone());
        // For a variable that the host tracks, the value was recorded when the piece began.
        match self.splitter.item(item).followed.filter(|_| !is_variable) {
            Some(FollowedWord { index, range }) => {
                let recorder = &mut self.piece.recorder;
                recorder.record(value, HostNode::PhaseWord(index), range);
            }
            None => self.piece.recorder.record_kept(value),
        }
        name
    }

    /// Returns the location of the current unit's copy of the variable at `place`.
    fn write_kept_place(&mut self, place: KeptPlace) -> BufferPlace {
        let KeptPlace { owner, first_word } = place;
        let stride = self.splitter.survey().words_of(owner);
        let (index, node) = match owner {
            MemoryOwner::Cube => ("cube_index", HostNode::CubeIndex),
            MemoryOwner::Unit => ("unit_index", HostNode::UnitIndex),
        };
        let buffer = self.kept_binding(owner);
        let recorder = &mut self.piece.recorder;
        let index_node = recorder.record_expr(node, IntRange::U32);
        let stride_node = recorder.record_constant(stride.into());
        let start = recorder.record_expr(HostNode::Mul(index_node, stride_node), IntRange::U32);
        let first = recorder.record_constant(first_word.into());
        BufferPlace {
            buffer,
            word: format!("{index} * {stride}u + {first_word}u"),
            node: recorder.record_expr(HostNode::Add(start, first), IntRange::U32),
            multiple: TEXEL_WORDS,
        }
    }

    /// Declares the structs that `ty` needs.
    fn write_declarations(&mut self, ty: &GlslType) {
        match ty {
            GlslType::Scalar(_) | GlslType::Vector(..) => return,
            GlslType::Array { element, .. } => {
                self.write_declarations(element);
                if element.is_array() {
                    let members = format!("{} e;", self.type_name(element));
                    self.write_struct(element, &members);
                }
            }
            GlslType::Struct(members) => {
                let named = members.iter().enumerate().map(|(position, member)| {
                    format!("{} m{position}; ", self.write_type_name(&member.ty))
                });
                let members: String = named.collect();
                self.write_struct(ty, &members);
            }
        }
        let word_count = ty.word_count();
        if word_count > MAX_LOCAL_WORDS as usize {
            self.write_refusal(Refusal::LargeValue { word_count });
        }
    }

    /// Declares the struct for `ty`, or the wrapper struct if `ty` is an array, unless it already
    /// exists.
    fn write_struct(&mut self, ty: &GlslType, members: &str) {
        if self.structs.contains(ty) {
            return;
        }
        self.structs.push(ty.clone());
        let name = self.struct_name(ty);
        writeln!(self.declarations, "struct {name} {{ {members} }};")
            .expect("writing to a string should succeed");
    }

    fn write_index(&mut self, ctx: &Context, base: Place, ty: &GlslType, index: Value) -> Place {
        let name = self.write_name(ctx, index);
        match base {
            Place::Local(base) => {
                let constant = constant_index(ctx, index);
                Place::Local(LocalPlace {
                    name: local_element(&base.name, ty, &name, constant),
                    ..base
                })
            }
            Place::Buffer(base) => {
                let stride = match ty {
                    GlslType::Array { stride_words, .. } => *stride_words,
                    _ => 1,
                };
                let index = self.piece.recorder.record_use(index, IntRange::U32);
                let stride_node = self.piece.recorder.record_constant(stride as i128);
                let step = HostNode::Mul(index, stride_node);
                let step = self.piece.recorder.record_expr(step, IntRange::U32);
                let node = HostNode::Add(base.node, step);
                Place::Buffer(BufferPlace {
                    word: sum(&base.word, &format!("{name} * {stride}u")),
                    node: self.piece.recorder.record_expr(node, IntRange::U32),
                    multiple: greatest_common_divisor(base.multiple, stride),
                    ..base
                })
            }
        }
    }

    fn write_field(&mut self, base: Place, ty: &GlslType, field: usize) -> Place {
        match base {
            Place::Local(base) => Place::Local(LocalPlace {
                name: format!("{}.m{field}", base.name),
                ..base
            }),
            Place::Buffer(base) => {
                let offset = match ty {
                    GlslType::Struct(members) => members[field].word_offset,
                    _ => 0,
                };
                Place::Buffer(self.write_offset(&base, offset))
            }
        }
    }

    /// Returns the location `offset` words after `base`.
    fn write_offset(&mut self, base: &BufferPlace, offset: usize) -> BufferPlace {
        let offset_node = self.piece.recorder.record_constant(offset as i128);
        let node = HostNode::Add(base.node, offset_node);
        BufferPlace {
            buffer: base.buffer,
            word: match offset {
                0 => base.word.clone(),
                _ => sum(&base.word, &format!("{offset}u")),
            },
            node: self.piece.recorder.record_expr(node, IntRange::U32),
            multiple: greatest_common_divisor(base.multiple, offset),
        }
    }

    /// Writes the loads or stores between the words at `place` and the variable `name` of type
    /// `ty`.
    fn write_buffer_access(
        &mut self,
        kind: AccessKind,
        name: &str,
        place: BufferPlace,
        ty: &GlslType,
    ) {
        match ty {
            GlslType::Array {
                element,
                length,
                stride_words,
            } => {
                for position in 0..*length {
                    let place = self.write_offset(&place, position * stride_words);
                    self.write_buffer_access(
                        kind,
                        &format!("{name}{}", ty.element_path(&position.to_string())),
                        place,
                        element,
                    );
                }
            }
            GlslType::Struct(members) => {
                for (position, member) in members.iter().enumerate() {
                    let place = self.write_offset(&place, member.word_offset);
                    let name = format!("{name}.m{position}");
                    self.write_buffer_access(kind, &name, place, &member.ty);
                }
            }
            GlslType::Scalar(scalar) => self.write_words(kind, name, place, (*scalar, 1)),
            GlslType::Vector(scalar, lanes) => {
                self.write_words(kind, name, place, (*scalar, *lanes));
            }
        }
    }

    fn write_words(
        &mut self,
        kind: AccessKind,
        name: &str,
        place: BufferPlace,
        (scalar, lanes): (GlslScalar, usize),
    ) {
        // Only the additional bindings of a split kernel can hold a bool, as a word.
        if scalar == GlslScalar::Bool && place.buffer < self.binding_count {
            self.write_refusal(Refusal::Type("bool in memory".into()));
        }
        let is_aligned = place.multiple.is_multiple_of(lanes) && lanes != 3;
        let access = WordAccess {
            site: self.site,
            word: self.write_new_name("w"),
            node: place.node,
            buffer: place.buffer,
            lanes,
            is_aligned,
        };
        self.site.part += 1;
        self.piece.recorder.record_access(
            access.site,
            kind,
            AccessSpan {
                buffer: place.buffer,
                word: place.node,
                word_count: lanes as u32,
                is_aligned,
            },
        );
        self.write_line(format!("uint {} = {};", access.word, place.word));
        match kind {
            AccessKind::Load => {
                let words = self.write_loaded_words(&access);
                self.write_line(format!("{name} = {};", scalar.to_value(lanes, &words)));
            }
            AccessKind::Store => {
                self.write_stored_words(&access, &scalar.to_words(lanes, name));
            }
            AccessKind::Fold(fold) => {
                self.write_line(format!("fold_{fold}({}, {name});", access.word));
            }
        }
    }

    /// Writes the load `access` and returns the loaded words. Words that the unit stored earlier
    /// are taken from the variables that hold them.
    fn write_loaded_words(&mut self, access: &WordAccess) -> String {
        let WordAccess {
            word,
            buffer,
            lanes,
            ..
        } = access;
        let words = match access.is_aligned {
            true => format!("ld{}_{buffer}({word})", width_suffix(*lanes)),
            false => {
                let mut each = (0..*lanes).map(|lane| format!("ld_{buffer}({word} + {lane}u)"));
                format!("uvec{lanes}({})", each.join(", "))
            }
        };
        let held: Vec<HeldStore> = self.order.held_for(access.site).collect();
        if held.is_empty() {
            return words;
        }
        let (loaded, at) = (self.write_new_name("u"), self.write_new_name("p"));
        self.write_line(format!("{} {loaded} = {words};", words_type(*lanes)));
        self.write_line(format!("uint {at} = place_{buffer}({word});"));
        for store in held {
            let name = held_name(&store);
            self.piece.held.insert(store);
            let from = access.to_overlap(&at, &store);
            let lines = from.map(|(lane, condition, held_lane)| {
                format!("if ({condition}) {loaded}{lane} = {name}_v{held_lane};")
            });
            lines.for_each(|line| self.write_line(line));
        }
        loaded
    }

    /// Writes a store of one word. It stays open to be merged with the stores right before and
    /// after it if their words are adjacent.
    fn write_stored_word(&mut self, access: &WordAccess, value: &str) {
        let WordAccess {
            word, node, buffer, ..
        } = access;
        let recorder = &self.piece.recorder;
        let is_next = self.piece.grouper.last().is_some_and(|last| {
            last.buffer == *buffer && recorder.is_right_after(last.node, *node)
        });
        (!is_next).then(|| self.write_group());
        let start = self.piece.body.len();
        self.write_line(format!("st_{buffer}({word}, {value});"));
        self.piece.grouper.push(WrittenStore {
            site: access.site,
            buffer: *buffer,
            word: word.clone(),
            node: *node,
            value: value.into(),
            text: start..self.piece.body.len(),
        });
    }

    /// Merges the pending stores if possible, and starts a new group.
    fn write_group(&mut self) {
        let PieceText {
            grouper,
            body,
            recorder,
            ..
        } = &mut self.piece;
        if let Some((first, members)) = grouper.group(body) {
            recorder.record_group(first, &members);
        }
    }

    /// Writes a store of `words`, and keeps them in variables for later loads that need them.
    fn write_stored_words(&mut self, access: &WordAccess, words: &str) {
        let WordAccess {
            word,
            buffer,
            lanes,
            ..
        } = access;
        match (*lanes, access.is_aligned) {
            (1, _) => self.write_stored_word(access, words),
            (_, true) => {
                self.write_group();
                let suffix = width_suffix(*lanes);
                self.write_line(format!("st{suffix}_{buffer}({word}, {words});"));
            }
            (_, false) => {
                self.write_group();
                let mut each = (0..*lanes)
                    .map(|lane| format!("st_{buffer}({word} + {lane}u, ({words})[{lane}]);"));
                self.write_line(each.join(" "));
            }
        }
        let Some(store) = self.order.held(access.site) else {
            return;
        };
        let name = held_name(&store);
        self.write_line(format!("{name}_at = place_{buffer}({word});"));
        self.write_line(format!("{name}_v = {words};"));
        self.piece.held.insert(store);
        // Other held stores that cover the same words are updated too, so that each always has the
        // last value.
        for other in self.order.held_beside(access.site) {
            let other_name = held_name(&other);
            self.piece.held.insert(other);
            let at = format!("{name}_at");
            let to = access.to_overlap(&at, &other);
            let lines = to.map(|(lane, condition, held_lane)| {
                format!("if ({condition}) {other_name}_v{held_lane} = {name}_v{lane};")
            });
            lines.for_each(|line| self.write_line(line));
        }
    }
}

/// Returns the words of a unit's atomic request in the binding `buffer`.
fn request_span(recorder: &mut HostRecorder, buffer: usize) -> AccessSpan {
    AccessSpan {
        buffer,
        word: unit_word(recorder, REQUEST_WORDS, 0),
        word_count: REQUEST_WORDS,
        is_aligned: true,
    }
}

/// The words of one load or store.
struct WordAccess {
    site: SiteId,
    /// Name of the variable that holds the index of the first word.
    word: String,
    /// Host expression for the first word.
    node: NodeId,
    buffer: usize,
    lanes: usize,
    is_aligned: bool,
}

impl WordAccess {
    /// Compares the words of this access, which start at the address named `at`, with those of
    /// `store`. Yields the lane in this access, the condition under which it overlaps, and the lane
    /// in the store.
    fn to_overlap(
        &self,
        at: &str,
        store: &HeldStore,
    ) -> impl Iterator<Item = (String, String, String)> {
        let name = held_name(store);
        let held_lanes = store.word_count as usize;
        let is_same_grid = self.is_aligned && store.is_aligned && held_lanes == self.lanes;
        let whole = is_same_grid.then(|| {
            let condition = format!("{at} == {name}_at");
            (String::new(), condition, String::new())
        });
        let lane_count = if is_same_grid { 0 } else { self.lanes };
        let at = at.to_string();
        let each = (0..lane_count).map(move |lane| {
            let place = format!("{at} + {lane}u - {name}_at");
            (
                lane_of_words(self.lanes, &lane.to_string()),
                format!("{place} < {held_lanes}u"),
                lane_of_words(held_lanes, &place),
            )
        });
        whole.into_iter().chain(each)
    }
}

/// Returns the prefix for the names of the variables that hold `store`.
fn held_name(store: &HeldStore) -> String {
    format!("h{}_{}", store.site.operation, store.site.part)
}

/// Returns the declarations of the variables that hold `stores`.
fn held_declarations(stores: &BTreeSet<HeldStore>) -> String {
    let each = stores.iter().map(|store| {
        let (name, ty) = (held_name(store), words_type(store.word_count as usize));
        format!("uint {name}_at = {NO_PLACE};\n{ty} {name}_v = {ty}(0u);\n")
    });
    each.collect()
}

/// Returns the GLSL type of `lanes` words.
fn words_type(lanes: usize) -> String {
    match lanes {
        1 => "uint".into(),
        _ => format!("uvec{lanes}"),
    }
}

/// Returns the suffix that selects word `lane` out of `lanes`.
fn lane_of_words(lanes: usize, lane: &str) -> String {
    match lanes {
        1 => String::new(),
        _ => format!("[{lane}]"),
    }
}

impl GlslWriter {
    /// Ends the piece. The next one starts once every unit of the cube has reached this point.
    pub fn write_cut(&mut self) {
        self.end_piece();
        self.begin_piece();
    }

    /// Ends the piece with the atomic operation `kind` on the word at `place`. `value` is the
    /// operand and `sought` the expected value of a compare-exchange. Returns the old value of the
    /// word if it `is_used`.
    pub fn write_request(
        &mut self,
        kind: AtomicKind,
        place: BufferPlace,
        [value, sought]: [&str; 2],
        is_used: bool,
    ) -> Option<String> {
        let (buffer, word) = (place.buffer, self.write_new_name("w"));
        self.write_line(format!("uint {word} = {};", place.word));
        self.write_line(format!(
            "if ({word} < word_count_{buffer}()) \
             asked = uvec4({value}, {sought}, {word}, {REQUEST_ASKED}u);"
        ));
        self.piece.asks = true;
        let step = AtomicStep {
            kind,
            buffer,
            word: self.lasting_formula(place.node),
        };
        self.end_piece();
        self.splitter.split_atomic(step);
        self.begin_piece();
        if !is_used {
            return None;
        }
        let binding = self.request_binding();
        let span = request_span(&mut self.piece.recorder, binding);
        let recorder = &mut self.piece.recorder;
        recorder.record_access(SiteId::default(), AccessKind::Load, span);
        let held = self.write_new_name("l");
        self.write_line(format!(
            "uint {held} = ld4_{binding}(unit_index * {REQUEST_WORDS}u).x;"
        ));
        Some(held)
    }

    /// Sets a new mask to `condition` and returns it.
    pub fn write_condition(&mut self, condition: &str) -> ItemId {
        self.write_new_mask(condition, None)
    }

    /// Sets a new mask to the boolean `condition` and returns it. The host tracks the mask if it
    /// can.
    pub fn write_followed_condition(&mut self, ctx: &Context, condition: Value) -> ItemId {
        let name = self.write_name(ctx, condition);
        self.write_compared(ctx, condition);
        let node = self.piece.recorder.record_truth(ctx, condition);
        let formula = self.piece.recorder.formula(node);
        let mask = self.write_new_mask(&name, formula.is_some().then_some(IntRange::TRUTH));
        if let (Some(word), Some(value)) = (self.splitter.item(mask).followed, formula) {
            self.piece.masks.insert(mask, node);
            self.piece.updates.push(PhaseUpdate {
                phase_word: word.index,
                value,
            });
        }
        mask
    }

    /// Returns the name of `item`.
    pub fn name_of(&self, item: ItemId) -> &str {
        &self.splitter.item(item).name
    }

    /// Opens a branch for the units where `mask` equals `holds`, with the conditions `guards`.
    /// Later pieces open it again until it ends.
    pub fn write_scope(&mut self, mask: ItemId, holds: bool, guards: Vec<Guard>) {
        let conditions = match self.splitter.item(mask).followed {
            Some(word) => vec![HostCondition::from_phase_word(word.index, holds)],
            None => {
                let known = guards
                    .iter()
                    .filter_map(|guard| self.known_condition(guard));
                known.collect()
            }
        };
        let scope = Scope {
            mask,
            holds,
            conditions,
            guard_count: self.piece.recorder.guard_count(),
        };
        self.write_scope_start(&scope);
        self.piece.recorder.record_guards(guards);
        self.splitter.split_scope(scope);
    }

    /// Closes the innermost scope.
    pub fn write_scope_end(&mut self) {
        let scope = self.splitter.split_scope_end();
        self.piece.recorder.record_guards_end(scope.guard_count);
        self.close_branch();
        self.piece.open_count -= 1;
        self.write_line("}");
    }

    /// Returns how the host counts from `start` up to `end` by `step`, or `None` if it can't.
    pub fn host_count(
        &mut self,
        [start, end, step]: [NodeId; 3],
        range: IntRange,
    ) -> Option<HostCount> {
        let mut formula = |node| self.lasting_formula(node);
        Some(HostCount {
            start: formula(start)?,
            end: formula(end)?,
            step: formula(step)?,
            range,
        })
    }

    /// Opens a loop that the host runs for each value of `variable`, and returns the phase word
    /// that holds it. `range` is the range of its type.
    pub fn write_counted(&mut self, variable: Value, range: IntRange) -> usize {
        self.end_piece();
        let phase_word = self.splitter.split_count(variable, range);
        self.made.insert(variable);
        let scopes = self.splitter.scopes().to_vec();
        self.splitter.split_loop(self.pieces.len(), scopes);
        self.begin_piece();
        phase_word
    }

    /// Closes a loop that the host counts as described by `count`.
    pub fn write_counted_end(&mut self, phase_word: usize, count: HostCount) {
        self.end_piece();
        let last_piece = self.pieces.len() - 1;
        self.splitter.split_count_end(last_piece, phase_word, count);
        self.begin_piece();
    }

    /// Opens the loop `operation` as one that the host tracks. Returns `false` if units have to
    /// leave it individually.
    pub fn write_followed_loop(&mut self, operation: Ptr<Operation>) -> bool {
        let is_followed = self.splitter.split_followed_loop(operation);
        if is_followed {
            self.end_piece();
            let scopes = self.splitter.scopes().to_vec();
            self.splitter.split_loop(self.pieces.len(), scopes);
            self.begin_piece();
        }
        is_followed
    }

    /// Makes the host leave the innermost loop, which is `operation`, if `condition` is false.
    pub fn write_leave(&mut self, ctx: &Context, operation: Ptr<Operation>, condition: Value) {
        self.write_compared(ctx, condition);
        let node = self.piece.recorder.record_truth(ctx, condition);
        let phase_word = self.splitter.split_word();
        match self.piece.recorder.formula(node) {
            Some(value) => self.piece.updates.push(PhaseUpdate { phase_word, value }),
            None => self.splitter.split_stray_loop(operation),
        }
        self.end_piece();
        self.splitter.split_leave(phase_word);
        self.begin_piece();
    }

    /// Closes the innermost loop, which the host tracks.
    pub fn write_followed_loop_end(&mut self) {
        self.end_piece();
        self.splitter.split_followed_end(self.pieces.len() - 1);
        self.begin_piece();
    }

    /// Opens a loop that the host repeats while any unit is in it. Units enter it if they reach
    /// this point and `condition` holds.
    pub fn write_while(&mut self, condition: &str) -> ItemId {
        // Items start at zero in the piece that first sets them, so units that never reach this
        // point don't enter the loop.
        let mask = self.write_condition(condition);
        self.end_piece();
        let scope = Scope {
            mask,
            holds: true,
            conditions: Vec::new(),
            guard_count: 0,
        };
        self.splitter.split_loop(self.pieces.len(), vec![scope]);
        self.begin_piece();
        mask
    }

    /// Makes units leave the innermost `while` loop if `condition` is false.
    pub fn write_while_condition(&mut self, condition: &str) {
        let scope = self.splitter.scopes().last();
        let mask = scope.expect("the loop should be open").mask;
        let name = self.write_mask(mask);
        self.write_line(format!("{name} = {condition};"));
        self.write_line(format!("if ({name}) {{"));
        self.piece.open_count += 1;
        self.piece.recorder.record_guards([Guard::Opaque]);
    }

    /// Closes the loop of `mask`. The units still in it run another iteration.
    pub fn write_while_end(&mut self, mask: ItemId) {
        self.end_piece();
        let last_piece = self.pieces.len() - 1;
        self.splitter.split_while_end(last_piece, mask);
        self.begin_piece();
    }

    /// Sets the loop variable `variable` to `expr` and returns its name. The number of iterations
    /// is only known on the GPU.
    pub fn write_loop_variable(&mut self, ctx: &Context, variable: Value, expr: &str) -> String {
        let ty = self.write_type(ctx, variable.get_type(ctx));
        self.splitter.split_value(CrossingValue {
            value: variable,
            ty,
            is_variable: false,
        });
        let name = self.write_item_set(variable);
        // Units leave the loop at different iterations, so the host can't track the variable.
        let followed = self.splitter.item_of(&variable);
        let followed = followed.filter(|item| self.splitter.item(*item).followed.is_some());
        followed
            .into_iter()
            .for_each(|item| self.splitter.split_stray_item(item));
        let name = name.unwrap_or_else(|| self.write_own_name(variable));
        self.write_line(format!("{name} = {expr};"));
        name
    }

    /// Adds `step` to `variable`, and keeps the units where it is below `end` in the innermost
    /// loop.
    pub fn write_loop_step(&mut self, ctx: &Context, variable: Value, step: Value, end: Value) {
        let [name, step, end] = [variable, step, end].map(|value| self.write_name(ctx, value));
        self.piece
            .items
            .stored
            .extend(self.splitter.item_of(&variable));
        self.write_line(format!("{name} += {step};"));
        let scope = self.splitter.scopes().last();
        let mask = scope.expect("the loop should be open").mask;
        let mask = self.write_mask(mask);
        self.write_line(format!("{mask} = {name} < {end};"));
    }
}

impl GlslWriter {
    fn end_piece(&mut self) {
        self.write_group();
        for _ in 0..core::mem::take(&mut self.piece.open_count) {
            self.write_line("}");
        }
        self.piece.recorder.record_guards_end(0);
        while !self.piece.branches.is_empty() {
            self.close_branch();
        }
        self.write_updates();
        self.splitter.split_piece(self.pieces.len());
        let updates = core::mem::take(&mut self.piece.updates);
        self.splitter.split_updates(updates);
        self.pieces.push(core::mem::take(&mut self.piece));
    }

    /// Starts a new piece and opens every current scope again.
    fn begin_piece(&mut self) {
        self.record_followed();
        let scopes = self.splitter.scopes().to_vec();
        for (position, scope) in scopes.iter().enumerate() {
            let guard_count = self.piece.recorder.guard_count();
            self.write_scope_start(scope);
            let is_followed = self.splitter.item(scope.mask).followed.is_some();
            let unknown = (!is_followed).then_some(Guard::Opaque);
            self.piece.recorder.record_guards(unknown);
            self.splitter.split_scope_again(position, guard_count);
        }
    }

    /// Records the values that tracked variables have when the piece begins.
    fn record_followed(&mut self) {
        for (variable, FollowedWord { index, range }) in self.splitter.followed_variables() {
            let recorder = &mut self.piece.recorder;
            let node = recorder.record_expr(HostNode::PhaseWord(index), range);
            recorder.record_set(variable, node);
        }
    }

    /// Makes the host update the phase words of the tracked items that this piece sets.
    fn write_updates(&mut self) {
        for item in self.piece.items.stored.clone() {
            let word = self.splitter.item(item).followed;
            let held = word.zip(self.splitter.value_of(item));
            let Some((word, value)) = held.filter(|_| self.splitter.is_reachable(item)) else {
                continue;
            };
            let recorder = &self.piece.recorder;
            let formula = recorder
                .node_of(value)
                .and_then(|node| recorder.formula(node));
            match formula {
                Some(value) => self.piece.updates.push(PhaseUpdate {
                    phase_word: word.index,
                    value,
                }),
                None => self.splitter.split_stray_item(item),
            }
        }
    }

    /// Records that this piece sets the variable `item` to a value that isn't known yet. The host
    /// can't track the variable if some units that read it later don't reach this point.
    fn write_changed_item(&mut self, item: ItemId) {
        self.piece.items.stored.insert(item);
        let variable = self.splitter.value_of(item);
        self.piece.recorder.record_changes(variable);
        let is_followed = self.splitter.item(item).followed.is_some();
        if is_followed && !self.splitter.is_at_home(item) {
            self.splitter.split_stray_item(item);
        }
    }

    /// Sets a new mask to `condition` and returns it. The host tracks it if `followed` gives its
    /// range.
    fn write_new_mask(&mut self, condition: &str, followed: Option<IntRange>) -> ItemId {
        let ty = GlslType::Scalar(GlslScalar::Bool);
        let mask = self.splitter.split_item(ty, followed);
        let name = self.write_mask(mask);
        self.write_line(format!("{name} = {condition};"));
        mask
    }

    /// Returns the host expression of `mask` in this piece, or `None` if the host doesn't track it.
    fn mask_node(&mut self, mask: ItemId) -> Option<NodeId> {
        let word = self.splitter.item(mask).followed?;
        let recorder = &mut self.piece.recorder;
        let node = self.piece.masks.entry(mask);
        let begun = || recorder.record_expr(HostNode::PhaseWord(word.index), word.range);
        Some(*node.or_insert_with(begun))
    }

    /// Returns the formula of `node` for use in steps after this piece. It stays valid until this
    /// piece runs again.
    fn lasting_formula(&mut self, node: NodeId) -> Option<HostFormula> {
        let value = self.piece.recorder.formula(node)?;
        if !self.splitter.is_passing(&value) {
            return Some(value);
        }
        let phase_word = self.splitter.split_word();
        self.piece.updates.push(PhaseUpdate { phase_word, value });
        let range = self.piece.recorder.range_of(node);
        Some(HostFormula::from_phase_word(phase_word, range))
    }

    /// Records the end of the innermost scope opened in this piece, or of its part in this piece.
    fn close_branch(&mut self) {
        let branch = self.piece.branches.pop();
        match branch.expect("a scope should be open") {
            Some((branch, holds)) => self.piece.recorder.record_rejoined(branch, holds),
            None => self.forget_unfollowed(),
        }
    }

    /// Forgets the values of all variables the host doesn't track. Tracked ones are never set where
    /// units that read them later are missing.
    fn forget_unfollowed(&mut self) {
        let followed = self.splitter.followed_variables();
        let followed: Vec<Value> = followed.map(|(variable, _)| variable).collect();
        self.piece.recorder.record_changes_but(&followed);
    }

    fn write_scope_start(&mut self, scope: &Scope) {
        let branch = match self.mask_node(scope.mask) {
            Some(node) => {
                let recorder = &mut self.piece.recorder;
                let branch = recorder.record_split_on(node);
                let guards = recorder.record_side(&branch, scope.holds);
                recorder.record_guards(guards);
                Some((branch, scope.holds))
            }
            // It isn't known here whether the scope ends in this piece.
            None => {
                self.forget_unfollowed();
                None
            }
        };
        self.piece.branches.push(branch);
        let name = self.write_item(scope.mask);
        let line = match scope.holds {
            true => format!("if ({name}) {{"),
            false => format!("if (!{name}) {{"),
        };
        self.write_line(line);
        self.piece.open_count += 1;
    }

    fn known_condition(&mut self, guard: &Guard) -> Option<HostCondition> {
        let Guard::Less { low, margin, high } = guard else {
            return None;
        };
        Some(HostCondition {
            low: self.lasting_formula(*low)?,
            margin: *margin,
            high: self.lasting_formula(*high)?,
        })
    }

    /// Returns the binding that holds the variables with scope `owner`.
    fn kept_binding(&self, owner: MemoryOwner) -> usize {
        let has_shared = self.splitter.survey().words_of(MemoryOwner::Cube) > 0;
        match owner {
            MemoryOwner::Cube => self.binding_count,
            MemoryOwner::Unit => self.binding_count + usize::from(has_shared),
        }
    }

    /// Returns the binding that holds the atomic requests.
    fn request_binding(&self) -> usize {
        let has_own = self.splitter.survey().words_of(MemoryOwner::Unit) > 0;
        self.kept_binding(MemoryOwner::Unit) + usize::from(has_own)
    }

    /// Returns the first binding that holds saved unit state.
    fn state_binding(&self) -> usize {
        self.request_binding() + usize::from(self.splitter.survey().has_requests())
    }

    /// Returns the name of `ty`, which must be declared.
    fn type_name(&self, ty: &GlslType) -> String {
        match ty {
            GlslType::Scalar(scalar) => scalar.as_glsl().into(),
            GlslType::Vector(scalar, lanes) => format!("{}{lanes}", scalar.as_vector_prefix()),
            GlslType::Array {
                element, length, ..
            } if element.is_array() => format!("{}[{length}]", self.struct_name(element)),
            GlslType::Array {
                element, length, ..
            } => format!("{}[{length}]", self.type_name(element)),
            GlslType::Struct(_) => self.struct_name(ty),
        }
    }

    /// Returns the name of the struct for `ty`, or of the wrapper struct if `ty` is an array.
    fn struct_name(&self, ty: &GlslType) -> String {
        let place = self.structs.iter().position(|held| held == ty);
        format!("T{}", place.expect("a kept type should be declared"))
    }
}

/// Returns the expression for element `name` of the local variable `base`, clamped to its length.
/// An out-of-bounds index is undefined behavior in GLSL, and a driver may access anything.
fn local_element(base: &str, ty: &GlslType, name: &str, constant: Option<usize>) -> String {
    let length = match ty {
        GlslType::Array { length, .. } => *length,
        _ => ty.lanes(),
    };
    let index = match constant {
        Some(index) if index < length => index.to_string(),
        _ => format!("min({name}, {}u)", length.saturating_sub(1)),
    };
    format!("{base}{}", ty.element_path(&index))
}

/// Returns the constant index `value`, or `None` if it isn't constant.
pub fn constant_index(ctx: &Context, value: Value) -> Option<usize> {
    let constant = value.defining_op()?.as_op::<ConstantOp>(ctx)?;
    let attribute = constant.get_value(ctx);
    let index = (&*attribute as &dyn Attribute).downcast_ref::<IndexAttr>()?;
    Some(index.0)
}

fn sum(left: &str, right: &str) -> String {
    match left {
        "0u" => right.into(),
        _ => format!("{left} + {right}"),
    }
}

fn width_suffix(lanes: usize) -> &'static str {
    match lanes {
        2 => "2",
        4 => "4",
        _ => "",
    }
}

fn greatest_common_divisor(a: usize, b: usize) -> usize {
    match b {
        0 => a,
        _ => greatest_common_divisor(b, a % b),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::glsl_type::StructMember;

    #[test]
    fn a_divisor_of_nothing_is_the_other_number() {
        assert_eq!(greatest_common_divisor(0, 4), 4);
        assert_eq!(greatest_common_divisor(4, 0), 4);
        assert_eq!(greatest_common_divisor(4, 6), 2);
    }

    #[test]
    fn a_local_index_the_host_does_not_know_stays_inside() {
        let inner = array(GlslType::Scalar(GlslScalar::Float), 5);
        assert_eq!(local_element("v1", &inner, "v2", None), "v1[min(v2, 4u)]");
        assert_eq!(local_element("v1", &inner, "3u", Some(3)), "v1[3]");
        let outer = array(inner, 2);
        assert_eq!(local_element("v1", &outer, "1u", Some(1)), "v1[1].e");
    }

    #[test]
    fn a_struct_is_declared_once_and_after_its_parts() {
        let mut writer = GlslWriter::default();
        let inner = array(GlslType::Vector(GlslScalar::Float, 4), 2);
        let outer = array(inner.clone(), 3);
        let holder = GlslType::Struct(vec![StructMember {
            ty: outer.clone(),
            word_offset: 0,
        }]);
        assert_eq!(writer.write_type_name(&inner), "vec4[2]");
        assert_eq!(writer.write_type_name(&outer), "T0[3]");
        assert_eq!(writer.write_type_name(&holder), "T1");
        assert_eq!(writer.write_type_name(&outer), "T0[3]");
        assert_eq!(
            writer.declarations,
            "struct T0 { vec4[2] e; };\nstruct T1 { T0[3] m0;  };\n"
        );
    }

    fn array(element: GlslType, length: usize) -> GlslType {
        GlslType::Array {
            stride_words: element.word_count(),
            element: Box::new(element),
            length,
        }
    }
}
