//! Finds the barriers at which a kernel has to be split.
//!
//! The passes of a piece load what memory held before the piece, and its stores only take effect at
//! the end. Loads before a barrier therefore never see stores after it, and such a barrier can stay
//! inside a piece. A split is only needed if units may load or overwrite what others stored before
//! the barrier.

use cubecl_ir::{
    AddressSpace,
    dialect::{
        branch::{RangeLoopOp, WhileOp},
        memory::{CopyOp, DeclareVariableOp, LoadOp, StoreOp},
        synchronization::SyncOp,
    },
    prelude::*,
};
use hashbrown::HashSet;
use pliron::{basic_block::BasicBlock, linked_list::ContainsLinkedList};

use super::{
    atomic_step::{AtomicAccess, AtomicEffect},
    piece_splitter::{base_of, blocks_of, waits_for_others},
};

/// Memory that is visible to other units of the cube. All bindings count as one, because two of
/// them can refer to the same buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum SeenMemory {
    /// Any binding.
    Bindings,
    /// The shared variable with this pointer.
    Shared(Value),
}

/// The stores and barriers that units may have passed since the start of the piece.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Pending {
    /// Memory stored to after the last barrier.
    stored: HashSet<SeenMemory>,
    /// Memory stored to before some barrier.
    awaited: HashSet<SeenMemory>,
    /// The last barrier on each path.
    barriers: HashSet<Ptr<Operation>>,
}

impl Pending {
    /// Merges the states of two paths.
    fn joined(mut self, other: Self) -> Self {
        self.stored.extend(other.stored);
        self.awaited.extend(other.awaited);
        self.barriers.extend(other.barriers);
        self
    }
}

/// Finds the barriers at which a kernel has to be split.
pub struct BarrierFinder<'a> {
    ctx: &'a Context,
    /// Barriers found so far.
    needed: HashSet<Ptr<Operation>>,
}

impl<'a> BarrierFinder<'a> {
    /// Creates a finder for kernels in `ctx`.
    pub fn new(ctx: &'a Context) -> Self {
        Self {
            ctx,
            needed: HashSet::new(),
        }
    }

    /// Returns the barriers at which the kernel with body `block` has to be split.
    ///
    /// # Guarantees
    ///
    /// - Every barrier in a `while` loop is included. The host counts the passes of such a loop and
    ///   stops one that never ends.
    pub fn find(mut self, block: Ptr<BasicBlock>) -> HashSet<Ptr<Operation>> {
        loop {
            let found_count = self.needed.len();
            self.follow_block(block, Pending::default(), false);
            if self.needed.len() == found_count {
                return self.needed;
            }
        }
    }
}

impl BarrierFinder<'_> {
    /// Returns the state after `block`, given the state `pending` before it.
    fn follow_block(
        &mut self,
        block: Ptr<BasicBlock>,
        pending: Pending,
        is_in_while: bool,
    ) -> Pending {
        let operations: Vec<_> = block.deref(self.ctx).iter(self.ctx).collect();
        operations.into_iter().fold(pending, |pending, operation| {
            self.follow_operation(operation, pending, is_in_while)
        })
    }

    fn follow_operation(
        &mut self,
        operation: Ptr<Operation>,
        pending: Pending,
        is_in_while: bool,
    ) -> Pending {
        if waits_for_others(self.ctx, operation) {
            return self.follow_barrier(operation, pending, is_in_while);
        }
        let pending = self.follow_accesses(operation, pending);
        let blocks = blocks_of(self.ctx, operation);
        let is_while = operation.is_op::<WhileOp>(self.ctx);
        let is_loop = is_while || operation.is_op::<RangeLoopOp>(self.ctx);
        let is_in_while = is_in_while || is_while;
        match (blocks.is_empty(), is_loop) {
            (true, _) => pending,
            (false, true) => self.follow_loop(&blocks, pending, is_in_while),
            (false, false) => blocks.into_iter().fold(pending.clone(), |all, block| {
                all.joined(self.follow_block(block, pending.clone(), is_in_while))
            }),
        }
    }

    fn follow_barrier(
        &mut self,
        barrier: Ptr<Operation>,
        pending: Pending,
        is_in_while: bool,
    ) -> Pending {
        // The other operations that wait also load, right after the barrier.
        let is_plain = barrier.is_op::<SyncOp>(self.ctx);
        self.needed
            .extend((is_in_while || !is_plain).then_some(barrier));
        if self.needed.contains(&barrier) {
            return Pending::default();
        }
        let mut awaited = pending.awaited;
        awaited.extend(pending.stored);
        Pending {
            stored: HashSet::new(),
            awaited,
            barriers: HashSet::from([barrier]),
        }
    }

    fn follow_accesses(&mut self, operation: Ptr<Operation>, mut pending: Pending) -> Pending {
        for (memory, is_stored) in accesses(self.ctx, operation) {
            if pending.awaited.contains(&memory) {
                // On every path to here, one of these barriers comes after the awaited stores.
                self.needed.extend(pending.barriers.drain());
                pending.awaited.clear();
            }
            pending.stored.extend(is_stored.then_some(memory));
        }
        pending
    }

    /// Returns the state after any number of iterations of `blocks`.
    fn follow_loop(
        &mut self,
        blocks: &[Ptr<BasicBlock>],
        mut pending: Pending,
        is_in_while: bool,
    ) -> Pending {
        loop {
            let round = blocks.iter().fold(pending.clone(), |pending, block| {
                self.follow_block(*block, pending, is_in_while)
            });
            let all = pending.clone().joined(round);
            if all == pending {
                return pending;
            }
            pending = all;
        }
    }
}

/// Returns the accesses of `operation` itself to memory that other units see, in order, and whether
/// each is a store.
fn accesses(ctx: &Context, operation: Ptr<Operation>) -> Vec<(SeenMemory, bool)> {
    let mut touched = Vec::new();
    if let Some(load) = operation.as_op::<LoadOp>(ctx) {
        touched.push((load.ptr(ctx), false));
    }
    if let Some(store) = operation.as_op::<StoreOp>(ctx) {
        touched.push((store.ptr(ctx), true));
    }
    if let Some(copy) = operation.as_op::<CopyOp>(ctx) {
        touched.extend([(copy.source(ctx), false), (copy.destination(ctx), true)]);
    }
    if let Some(atomic) = AtomicAccess::try_from_operation(ctx, operation) {
        touched.push((atomic.pointer, atomic.effect != AtomicEffect::Load));
    }
    if let Some(variable) = operation.as_op::<DeclareVariableOp>(ctx) {
        let is_set = variable.initializer(ctx).is_some();
        touched.extend(is_set.then_some((variable.get_result(ctx), true)));
    }
    let seen = touched.into_iter().filter_map(|(pointer, is_stored)| {
        let base = base_of(ctx, pointer);
        let made = base.defining_op();
        let variable = made.and_then(|made| made.as_op::<DeclareVariableOp>(ctx));
        match variable.map(|variable| variable.addr_space(ctx).0) {
            Some(AddressSpace::Local) => None,
            Some(_) => Some((SeenMemory::Shared(base), is_stored)),
            None => Some((SeenMemory::Bindings, is_stored)),
        }
    });
    seen.collect()
}
