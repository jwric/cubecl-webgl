//! Finds accesses of a unit that wouldn't take effect in program order.
//!
//! A pass reads memory as it was before the pass. For a load to see an earlier store of its own
//! unit, a variable has to hold the stored value, or the kernel has to be split so that the load
//! runs in a later pass.
//!
//! Logged operations are applied after their units have run: first every store, then the atomic
//! operations whose results are unused, one [`FoldTarget`] after another. If a unit accesses a word
//! in a different order, the kernel is split there as well.

use itertools::Itertools;

use super::BoundSlice;
use crate::{
    compiler::{FoldTarget, GlslKernel, PhasedKernel},
    gl::{PageSize, TEXEL_WORDS},
    host::{
        AccessKind, AccessSite, Axis, Forward, GuardedUnits, HeldStore, HostEvaluator, HostProgram,
        HostValue, IntRange, KeptOrder, LaunchShape, LoopId, OrderCut, Term,
    },
};

/// Maximum number of held stores that a load checks. Each of them costs a comparison at the load,
/// and one at each of the other stores.
const MAX_HELD_STORES: usize = 8;

/// Plans how the units of a kernel see their own accesses in order.
#[derive(Debug, Clone, Copy)]
pub struct OrderPlanner<'a> {
    kernel: &'a PhasedKernel,
    /// The changes that `kernel` already contains.
    kept: &'a KeptOrder,
}

impl<'a> OrderPlanner<'a> {
    /// Creates a planner for `kernel`, which was compiled with the changes in `kept`.
    pub fn new(kernel: &'a PhasedKernel, kept: &'a KeptOrder) -> Self {
        Self { kernel, kept }
    }

    /// Returns the changes that the kernel still needs in a launch of `shape` with its bindings at
    /// `slices`. The result is empty if the accesses of every unit are in order.
    ///
    /// # Guarantees
    ///
    /// - The plan holds for every pass of the launch, however its cubes are split into batches.
    pub fn plan(&self, shape: &LaunchShape, slices: &[BoundSlice]) -> KeptOrder {
        let phases = self.kernel.phases.as_ref();
        let shape = LaunchShape {
            phase_spans: phases.map_or(Vec::new(), |phases| phases.to_spans(shape)),
            ..shape.clone()
        };
        let plans = self.kernel.pieces.iter().map(|piece| {
            // The state of cubes and units has its own pages.
            let own_pages = (slices.len()..piece.io.len()).map(own_page);
            let slices = slices.iter().copied().chain(own_pages).collect_vec();
            self.plan_piece(piece, &shape, &slices)
        });
        plans.fold(KeptOrder::default(), |all, plan| all.joined(&plan))
    }
}

impl OrderPlanner<'_> {
    fn plan_piece(
        &self,
        piece: &GlslKernel,
        shape: &LaunchShape,
        slices: &[BoundSlice],
    ) -> KeptOrder {
        let program = &piece.host;
        let meets = |earlier: &AccessSite, later: &AccessSite| {
            share_words(&slices[earlier.buffer], &slices[later.buffer])
        };
        let numbered = || program.accesses.iter().enumerate();
        let mut pairs = numbered()
            .cartesian_product(numbered())
            .filter(|((_, later), (_, earlier))| {
                is_out_of_order(earlier.kind, later.kind, &piece.folds)
            })
            .filter(|((_, later), (_, earlier))| meets(earlier, later))
            .filter(|((_, later), (_, earlier))| !self.kept.forwards(earlier.id, later.id))
            .peekable();
        if pairs.peek().is_none() {
            return KeptOrder::default();
        }
        let evaluator = HostEvaluator::new(program, shape);
        let clashes = pairs.filter_map(|((later_at, later), (earlier_at, earlier))| {
            let addresses =
                [earlier, later].map(|site| address(site, &evaluator, &slices[site.buffer]));
            let pair = Pair {
                program,
                evaluator: &evaluator,
                earlier,
                later,
                distance: addresses[1].sub(&addresses[0]),
                addresses,
                is_after: later_at > earlier_at,
            };
            Some((later.id, pair.clash()?))
        });
        let by_later = clashes.chunk_by(|(later, _)| *later);
        let orders = by_later.into_iter().map(|(later, clashes)| {
            let clashes = clashes.map(|(_, clash)| clash).collect_vec();
            let held_count = self.kept.held_for(later).count() + clashes.len();
            resolved(clashes, held_count <= MAX_HELD_STORES)
        });
        orders.fold(KeptOrder::default(), |all, order| all.joined(&order))
    }
}

/// Returns whether a pass applies `later` before `earlier`, or has the same effect as if it did.
/// Operations of `folds` with the same kind can be reordered.
fn is_out_of_order(earlier: AccessKind, later: AccessKind, folds: &[FoldTarget]) -> bool {
    match (earlier, later) {
        (AccessKind::Load, _) => false,
        (AccessKind::Store, later) => later == AccessKind::Load,
        (AccessKind::Fold(earlier), AccessKind::Fold(later)) => {
            later < earlier && folds[later].kind != folds[earlier].kind
        }
        (AccessKind::Fold(_), AccessKind::Load | AccessKind::Store) => true,
    }
}

/// Two accesses that a single pass wouldn't apply in order.
struct Clash {
    /// Gives the load the stored value without a split, if that is possible.
    forward: Option<Forward>,
    /// Otherwise, the split that puts the two in order.
    cut: OrderCut,
}

/// Returns the changes that put an access after the others in `clashes`. It only reads held stores
/// if it `has_room` to check all of them.
fn resolved(clashes: Vec<Clash>, has_room: bool) -> KeptOrder {
    let is_forwarded = has_room && clashes.iter().all(|clash| clash.forward.is_some());
    let forwards = clashes.iter().filter_map(|clash| clash.forward);
    let cuts = clashes
        .iter()
        .filter(|clash| !has_room || clash.forward.is_none())
        .map(|clash| clash.cut);
    KeptOrder {
        forwards: forwards.filter(|_| is_forwarded).collect(),
        cuts: cuts.collect(),
    }
}

/// Two accesses of one piece of a kernel to the same page, which a unit may make one after the
/// other.
struct Pair<'a> {
    program: &'a HostProgram,
    evaluator: &'a HostEvaluator<'a>,
    earlier: &'a AccessSite,
    later: &'a AccessSite,
    /// First word of the earlier and of the later access, from the start of their page.
    addresses: [HostValue; 2],
    /// First word of the later access minus that of the earlier one, within one iteration of the
    /// loops around both.
    distance: HostValue,
    /// Whether the later access follows the earlier one in the source of the kernel.
    is_after: bool,
}

impl Pair<'_> {
    /// Returns how the two clash, or `None` if no unit accesses a word with the earlier one and
    /// then with the later one.
    fn clash(&self) -> Option<Clash> {
        if self.never_meet() {
            return None;
        }
        let between = OrderCut::Between {
            earlier: self.earlier.id.operation,
            later: self.later.id.operation,
        };
        let is_in_one_pass = self.comes_after() && self.may_touch(self.distance.range());
        let cut = match (is_in_one_pass, self.carrying_loop()) {
            (true, _) => between,
            (false, Some(id)) => OrderCut::Iterations(self.program.loops[id].operation),
            (false, None) => return None,
        };
        let forward = Forward {
            load: self.later.id,
            store: HeldStore {
                site: self.earlier.id,
                word_count: self.earlier.word_count,
                is_aligned: self.earlier.is_aligned,
            },
        };
        let kinds = (self.earlier.kind, self.later.kind);
        let is_held = kinds == (AccessKind::Store, AccessKind::Load) && self.is_last_store_enough();
        Some(Clash {
            forward: is_held.then_some(forward),
            cut,
        })
    }

    /// Returns whether the guards known to the host prevent every unit from running both accesses.
    fn never_meet(&self) -> bool {
        let known = |site: &AccessSite| {
            let units = site
                .guards
                .iter()
                .map(|guard| self.evaluator.guarded_units(guard));
            let exact = units.filter_map(|units| match units {
                GuardedUnits::Exactly(range) => Some(range),
                GuardedUnits::Unknown => None,
            });
            exact.fold((0, i128::MAX), |(start, end), range| {
                (start.max(range.start), end.min(range.end))
            })
        };
        let (earlier, later) = (known(self.earlier), known(self.later));
        earlier.0.max(later.0) >= earlier.1.min(later.1)
    }

    /// Returns whether a unit reaches the later access after the earlier one in the same iteration.
    fn comes_after(&self) -> bool {
        self.is_after && !self.are_other_arms()
    }

    /// Returns whether the two are in different arms of the same branch.
    fn are_other_arms(&self) -> bool {
        let mut arms = self.earlier.arms.iter();
        arms.any(|(branch, arm)| {
            let mut others = self.later.arms.iter();
            others.any(|(other, other_arm)| branch == other && arm != other_arm)
        })
    }

    /// Returns whether the two can overlap if the later one starts `distance` words after the
    /// earlier one.
    fn may_touch(&self, distance: IntRange) -> bool {
        distance.min < i128::from(self.earlier.word_count)
            && distance.max > -i128::from(self.later.word_count)
    }

    /// Returns the loop to split between iterations, so that no unit accesses the same word in two
    /// iterations of one pass. This is the outermost loop that suffices, since each iteration of a
    /// split loop takes a pass.
    fn carrying_loop(&self) -> Option<LoopId> {
        let both = self.earlier.loops.iter().zip(&self.later.loops);
        let common = both.take_while(|(earlier, later)| earlier == later);
        let common = self.repeated(common.map(|(id, _)| *id));
        let is_clear = |cut_count: &usize| !self.may_touch_across(&common[*cut_count..]);
        let cut_count = (0..=common.len()).find(is_clear)?;
        cut_count.checked_sub(1).map(|innermost| common[innermost])
    }

    /// Returns those of `loops` that may run more than once.
    fn repeated(&self, loops: impl Iterator<Item = LoopId>) -> Vec<LoopId> {
        let trips = |id: &LoopId| self.evaluator.trips(*id);
        loops
            .filter(|id| trips(id).is_none_or(|trips| trips.max > 1))
            .collect()
    }

    /// Returns whether the two can overlap in different iterations of `loops`, within one iteration
    /// of the loops around those.
    fn may_touch_across(&self, loops: &[LoopId]) -> bool {
        let is_moved = |axis: Axis| matches!(axis, Axis::Loop(id) if loops.contains(&id));
        let [earlier, later] = &self.addresses;
        let distance = later
            .without(is_moved)
            .sub(&earlier.without(is_moved))
            .range();
        let [earlier_terms, later_terms] = [earlier, later].map(|address| {
            let terms = address.terms().iter();
            terms
                .filter(|term| is_moved(term.axis))
                .copied()
                .collect_vec()
        });
        let (earlier_reach, later_reach) = (reach(&earlier_terms), reach(&later_terms));
        let apart = IntRange {
            min: distance.min + later_reach.min - earlier_reach.max,
            max: distance.max + later_reach.max - earlier_reach.min,
        };
        let is_same_place = distance == IntRange { min: 0, max: 0 } && earlier_terms == later_terms;
        let is_own_place = is_same_place
            && self.earlier.word_count == self.later.word_count
            && each_has_its_place(&earlier_terms, self.earlier.word_count, loops);
        !loops.is_empty() && self.may_touch(apart) && !is_own_place
    }

    /// Returns whether the load only has to check the last value stored. This holds if the last
    /// time the unit ran the store is the only time it can have stored the loaded words.
    fn is_last_store_enough(&self) -> bool {
        let loops = self.repeated(self.earlier.loops.iter().copied());
        !self.is_moved_in(&loops) || self.is_just_stored(&loops)
    }

    /// Returns whether the address of the store may change between iterations of `loops`.
    fn is_moved_in(&self, loops: &[LoopId]) -> bool {
        let address = &self.addresses[0];
        let is_line = address.rest().min == address.rest().max;
        let is_moved = |axis: Axis| matches!(axis, Axis::Loop(id) if loops.contains(&id));
        match is_line {
            true => address.terms().iter().any(|term| is_moved(term.axis)),
            false => self.program.varies_in(self.earlier.word, loops),
        }
    }

    /// Returns whether the store writes different words in each iteration of `loops`, which are the
    /// loops around it, and the load reads the words of the most recent store.
    fn is_just_stored(&self, loops: &[LoopId]) -> bool {
        let terms = self.addresses[0].terms().iter();
        let terms = terms.filter(|term| matches!(term.axis, Axis::Loop(_)));
        let terms = terms.copied().collect_vec();
        let last_loop = loops.last().map(|id| Axis::Loop(*id));
        let step = terms.iter().find(|term| Some(term.axis) == last_loop);
        let is_inside = |distance: i128| {
            let end = distance + i128::from(self.later.word_count);
            distance >= 0 && end <= self.earlier.word_count.into()
        };
        let is_reached = match (self.distance.as_exact(), self.comes_after(), step) {
            (Some(distance), true, _) => is_inside(distance),
            (Some(distance), false, Some(step)) => is_inside(distance + step.stride),
            _ => false,
        };
        is_reached
            && self.later.loops.starts_with(&self.earlier.loops)
            && each_has_its_place(&terms, self.earlier.word_count, loops)
    }
}

/// Returns the slice of the page at `position`, which holds state of cubes or units.
fn own_page(position: usize) -> BoundSlice {
    BoundSlice {
        page: position,
        page_size: PageSize::from_bytes(0),
        start_texel: 0,
        word_count: u32::MAX,
    }
}

/// Returns whether two bindings overlap.
fn share_words(left: &BoundSlice, right: &BoundSlice) -> bool {
    let start = |slice: &BoundSlice| u64::from(slice.start_texel) * u64::from(TEXEL_WORDS);
    let end = |slice: &BoundSlice| start(slice) + u64::from(slice.word_count);
    left.page == right.page && start(left) < end(right) && start(right) < end(left)
}

/// Returns the first word that `site` accesses, from the start of its page.
fn address(site: &AccessSite, evaluator: &HostEvaluator, slice: &BoundSlice) -> HostValue {
    let value = evaluator.evaluate(site.word);
    let uncut = value.uncut();
    let word = match value.ceiling() {
        Some(ceiling) if ceiling.min < uncut.range().max => HostValue::between(value.range()),
        _ => uncut,
    };
    word.add(&HostValue::exact(
        i128::from(slice.start_texel) * i128::from(TEXEL_WORDS),
    ))
}

fn reach(terms: &[Term]) -> IntRange {
    let ranges = terms.iter().map(Term::range);
    ranges.fold(IntRange { min: 0, max: 0 }, |sum, range| IntRange {
        min: sum.min + range.min,
        max: sum.max + range.max,
    })
}

/// Returns whether `word_count` words along `terms` are different words in every iteration of
/// `loops`, each of which runs more than once.
fn each_has_its_place(terms: &[Term], word_count: u32, loops: &[LoopId]) -> bool {
    let moves = |id: &LoopId| terms.iter().any(|term| term.axis == Axis::Loop(*id));
    let mut terms = terms.to_vec();
    terms.sort_by_key(|term| term.stride.abs());
    let mut width = i128::from(word_count);
    let is_nested = terms.iter().all(|term| {
        let is_clear = term.stride.abs() >= width;
        width += term.stride.abs() * (term.count - 1);
        is_clear
    });
    is_nested && loops.iter().all(moves)
}

#[cfg(test)]
#[path = "order_planner_tests.rs"]
mod tests;
