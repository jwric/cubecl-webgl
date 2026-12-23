//! Checks plans against a simulation of every unit's stores.

use cubecl_ir::{Builtin, settings::Dim3};
use cubecl_server::kernel::BufferIOAttr;
use itertools::Itertools;
use std::collections::BTreeSet;

use super::*;
use crate::{
    compiler::{AtomicKind, FoldTarget},
    gl::PageSize,
    host::{
        Guard, HostExpr, HostLoop, HostNode, HostProgram, IntRange, LoopCount, NodeId, SiteId,
        StoreGroup,
    },
};

/// Fold targets of the test kernels.
const FOLDS: [FoldTarget; 2] = [
    FoldTarget {
        buffer: 0,
        kind: AtomicKind::Add,
    },
    FoldTarget {
        buffer: 0,
        kind: AtomicKind::Or,
    },
];

/// Limits of the least capable device.
const ROOM: PassRoom = PassRoom {
    target_count: 4,
    log_fragment_count: 1 << 20,
    texture_count: 16,
    packs_logs: None,
};

/// Stands in for every value that is only known on the GPU.
const UNKNOWN: i128 = 3;

/// Builds the host program of a kernel, one access at a time.
#[derive(Default)]
struct ProgramBuilder {
    program: HostProgram,
    guards: Vec<Guard>,
    loops: Vec<usize>,
}

impl ProgramBuilder {
    fn node(&mut self, node: HostNode) -> NodeId {
        self.program.exprs.push(HostExpr {
            node,
            range: IntRange::U32,
        });
        self.program.exprs.len() - 1
    }

    fn constant(&mut self, number: i128) -> NodeId {
        self.node(HostNode::Constant(number))
    }

    fn unit(&mut self) -> NodeId {
        self.node(HostNode::Builtin(Builtin::AbsolutePos))
    }

    /// Returns `node * factor + offset`.
    fn line(&mut self, node: NodeId, factor: i128, offset: i128) -> NodeId {
        let factor = self.constant(factor);
        let scaled = self.node(HostNode::Mul(node, factor));
        let offset = self.constant(offset);
        self.node(HostNode::Add(scaled, offset))
    }

    fn begin_loop(&mut self, trips: i128) -> NodeId {
        let [start, end, step] = [0, trips, 1].map(|number| self.constant(number));
        let id = self.begin_loop_of(LoopCount::Counted { start, end, step });
        self.node(HostNode::LoopVariable(id))
    }

    fn begin_loop_of(&mut self, count: LoopCount) -> usize {
        self.program.loops.push(HostLoop {
            operation: 0,
            parent: None,
            count,
        });
        self.loops.push(self.program.loops.len() - 1);
        self.program.loops.len() - 1
    }

    fn access(&mut self, kind: AccessKind, word: NodeId, word_count: u32) {
        self.program.accesses.push(AccessSite {
            id: SiteId::default(),
            kind,
            buffer: 0,
            word,
            word_count,
            is_aligned: true,
            group: None,
            guards: self.guards.clone(),
            loops: self.loops.clone(),
            arms: Vec::new(),
        });
    }

    /// Adds stores of one word each to `word_count` adjacent words, starting at `first`.
    fn group(&mut self, first: NodeId, word_count: u32) {
        for offset in 0..word_count.into() {
            let word = self.line(first, 1, offset);
            self.access(AccessKind::Store, word, 1);
            let access = self.program.accesses.last_mut();
            access.expect("it was just added").group = Some(StoreGroup { first, word_count });
        }
    }

    /// Returns `x * factor + offset`, for an `x` only known on the GPU.
    fn loaded_line(&mut self, factor: i128, offset: i128) -> NodeId {
        let anywhere = self.node(HostNode::Unknown(None));
        self.line(anywhere, factor, offset)
    }

    fn kernel(self) -> GlslKernel {
        GlslKernel {
            name: String::new(),
            cube_dim: Dim3::new_1d(1),
            io: vec![BufferIOAttr::ReadWrite],
            declarations: String::new(),
            body: String::new(),
            dynamic_meta_word: 0,
            reads_info: false,
            phase_word_count: None,
            waits_within: false,
            folds: FOLDS.to_vec(),
            host: self.program,
        }
    }
}

fn shape(units: u32) -> LaunchShape {
    LaunchShape::new(Dim3::new_1d(1), Dim3::new_1d(units))
}

fn slice(word_count: u32) -> BoundSlice {
    BoundSlice {
        page: 0,
        page_size: PageSize::from_bytes(u64::from(word_count) * 4),
        start_texel: 0,
        word_count,
    }
}

/// Returns the words that `unit` stores to, except those outside the binding.
fn stored_words(program: &HostProgram, unit: i128, word_count: u32) -> Vec<i128> {
    let sites = program.accesses.iter();
    let sites = sites.filter(|site| site.kind == AccessKind::Store);
    let mut words = Vec::new();
    for site in sites {
        let trips = site.loops.iter().map(|id| match &program.loops[*id].count {
            LoopCount::Counted { end, .. } => value(program, *end, unit, &[]),
            LoopCount::Unbounded => 1,
        });
        for iteration in trips.map(|trips| 0..trips).multi_cartesian_product() {
            let at: Vec<_> = site.loops.iter().copied().zip(iteration).collect();
            let holds = site.guards.iter().all(|guard| match guard {
                Guard::Less { low, margin, high } => {
                    value(program, *low, unit, &at) + margin < value(program, *high, unit, &at)
                }
                Guard::Opaque => unit % 2 == 0,
            });
            let first = value(program, site.word, unit, &at);
            let stored = first..first + i128::from(site.word_count);
            words.extend(stored.filter(|word| holds && (0..word_count.into()).contains(word)));
        }
    }
    words
}

fn value(program: &HostProgram, node: NodeId, unit: i128, at: &[(usize, i128)]) -> i128 {
    let of = |node: &NodeId| value(program, *node, unit, at);
    match &program.exprs[node].node {
        HostNode::Constant(number) => *number,
        HostNode::Builtin(_) => unit,
        HostNode::LoopVariable(id) => {
            let mut held = at.iter();
            held.find(|(held, _)| held == id)
                .map_or(0, |(_, index)| *index)
        }
        HostNode::Add(a, b) => of(a) + of(b),
        HostNode::Mul(a, b) => of(a) * of(b),
        HostNode::Min(a, b) => of(a).min(of(b)),
        HostNode::Unknown(_) => UNKNOWN,
        node => panic!("no test should use {node:?}"),
    }
}

/// Returns the plan for `units` units and a binding of `word_count` words.
fn planned(kernel: &GlslKernel, units: u32, word_count: u32) -> LaunchPlan {
    match stage(kernel, units, word_count, Counted::Nothing) {
        Ok(LaunchStage::Run(plan)) => plan,
        other => panic!("the launch should be planned: {other:?}"),
    }
}

fn stage(
    kernel: &GlslKernel,
    units: u32,
    word_count: u32,
    counted: Counted,
) -> Result<LaunchStage, Refusal> {
    LaunchPlanner::new(kernel, ROOM).plan(&shape(units), &[slice(word_count)], counted)
}

/// Checks the plan for `units` units of a kernel against the stores of each unit. Some pass has to
/// execute every store, and a pass that isn't merged may only draw words that are stored to.
fn assert_plan_is_right(kernel: &GlslKernel, units: u32, word_count: u32) -> LaunchPlan {
    let plan = planned(kernel, units, word_count);
    let stored: Vec<Vec<i128>> = (0..units.into())
        .map(|unit| stored_words(&kernel.host, unit, word_count))
        .collect();
    let all: BTreeSet<i128> = stored.iter().flatten().copied().collect();
    if let Some(log) = &plan.log {
        assert!(log.records_per_unit <= log.fragments_per_unit * log.layout.records_per_fragment);
        let room = (log.records_per_unit * log.layout.width.word_count()) as usize;
        assert!(stored.iter().all(|words| words.len() <= room), "{log:?}");
    }
    if plan.direct.is_empty() && plan.log.is_none() {
        assert!(all.is_empty(), "stores should be carried out: {all:?}");
    }
    for pass in &plan.direct {
        for word in &all {
            assert!(
                (i128::from(pass.words.start)..pass.words.end.into()).contains(word),
                "word {word} should be drawn: {pass:?}"
            );
            let mut storing =
                (0..units.into()).filter(|unit| stored[*unit as usize].contains(word));
            let last = storing.next_back().expect("some unit should store it");
            assert!(
                candidates(pass, *word / 4, units).contains(&last),
                "unit {last} should run for word {word}: {pass:?}"
            );
        }
        if !pass.is_merged {
            let drawn: BTreeSet<i128> = (pass.words.start.into()..pass.words.end.into()).collect();
            assert_eq!(drawn, all, "{pass:?}");
        }
    }
    plan
}

/// Returns the units that the fragment of `texel` runs, with the shader's arithmetic.
fn candidates(pass: &DirectPass, texel: i128, units: u32) -> core::ops::RangeInclusive<i128> {
    let (word, slope) = (texel * 4, i128::from(pass.slope_words));
    let last = i128::from(units) - 1;
    match slope {
        0 => 0..=last,
        _ => {
            let first = -(i128::from(pass.high_word) - word).div_euclid(slope);
            let end = (word + 3 - i128::from(pass.low_word)).div_euclid(slope);
            first.max(0)..=end.min(last)
        }
    }
}

/// Returns a kernel that stores to `factor * unit + offset`, with the `checks` of
/// [`store_checked`].
fn mapped(factor: i128, offset: i128, word_count: i128, checks: (bool, bool)) -> GlslKernel {
    let mut builder = ProgramBuilder::default();
    let unit = builder.unit();
    let index = builder.line(unit, factor, offset);
    store_checked(&mut builder, index, word_count, checks);
    builder.kernel()
}

/// Stores a word at `index`. `is_cut` clamps the address to the last of `word_count` words, and
/// `is_guarded` adds a bounds check.
fn store_checked(
    builder: &mut ProgramBuilder,
    index: NodeId,
    word_count: i128,
    (is_cut, is_guarded): (bool, bool),
) {
    let length = builder.constant(word_count);
    let last = builder.constant(word_count - 1);
    let cut = builder.node(HostNode::Min(index, last));
    let held = builder.guards.len();
    builder.guards.extend(is_guarded.then_some(Guard::Less {
        low: index,
        margin: 0,
        high: length,
    }));
    let word = match is_cut {
        true => cut,
        false => index,
    };
    builder.access(AccessKind::Store, word, 1);
    builder.guards.truncate(held);
}

const CHECKS: [(bool, bool); 4] = [(false, false), (true, false), (false, true), (true, true)];

#[test]
fn a_map_is_one_pass_that_keeps_nothing() {
    for units in [1, 3, 4, 17, 4096] {
        let kernel = mapped(1, 0, units, (true, true));
        let plan = assert_plan_is_right(&kernel, units as u32, units as u32);
        assert_eq!(plan.direct.len(), 1);
        assert!(!plan.direct[0].is_merged && plan.log.is_none());
    }
}

#[test]
fn lines_of_every_kind_store_every_word() {
    for (factor, offset) in (0..6).cartesian_product(0..6) {
        for (units, word_count) in [1, 5, 8, 16].into_iter().cartesian_product([1, 6, 13, 40]) {
            for checks in CHECKS {
                let kernel = mapped(factor, offset, word_count, checks);
                assert_plan_is_right(&kernel, units, word_count as u32);
            }
        }
    }
}

#[test]
fn loops_of_every_stride_store_every_word() {
    let strides = [1, 2, 3, 4].into_iter().cartesian_product([1, 2, 3, 4]);
    for ((unit_stride, loop_stride), trips) in strides.cartesian_product([0, 1, 3, 4]) {
        for (word_count, checks) in [5, 16, 40].into_iter().cartesian_product(CHECKS) {
            let mut builder = ProgramBuilder::default();
            let unit = builder.unit();
            let index = builder.begin_loop(trips);
            let inner = builder.line(index, loop_stride, 0);
            let outer = builder.line(unit, unit_stride, 0);
            let word = builder.node(HostNode::Add(outer, inner));
            store_checked(&mut builder, word, word_count, checks);
            assert_plan_is_right(&builder.kernel(), 9, word_count as u32);
        }
    }
}

#[test]
fn two_stores_of_a_unit_cover_together() {
    for (word_count, checks) in [5, 8, 9].into_iter().cartesian_product(CHECKS) {
        let mut builder = ProgramBuilder::default();
        let unit = builder.unit();
        for offset in 0..2 {
            let index = builder.line(unit, 2, offset);
            store_checked(&mut builder, index, word_count, checks);
        }
        assert_plan_is_right(&builder.kernel(), 5, word_count as u32);
    }
}

#[test]
fn an_even_pair_of_stores_keeps_nothing() {
    let mut builder = ProgramBuilder::default();
    let unit = builder.unit();
    for offset in 0..2 {
        let index = builder.line(unit, 2, offset);
        store_checked(&mut builder, index, 64, (true, true));
    }
    let plan = assert_plan_is_right(&builder.kernel(), 32, 64);
    assert!(!plan.direct[0].is_merged);
}

#[test]
fn a_store_only_the_device_decides_on_keeps_the_rest() {
    let mut builder = ProgramBuilder::default();
    builder.guards.push(Guard::Opaque);
    let unit = builder.unit();
    builder.access(AccessKind::Store, unit, 1);
    let plan = assert_plan_is_right(&builder.kernel(), 40, 40);
    assert!(plan.direct[0].is_merged);
}

#[test]
fn a_store_anywhere_is_written_down() {
    let mut builder = ProgramBuilder::default();
    let anywhere = builder.node(HostNode::Unknown(None));
    builder.access(AccessKind::Store, anywhere, 1);
    let plan = assert_plan_is_right(&builder.kernel(), 4096, 4096);
    assert!(plan.direct.is_empty() && plan.log.is_some());
}

/// Checks that a launch of `kernel` counts its stores first and then logs them.
fn assert_counted_first(kernel: &GlslKernel) {
    let (units, word_count) = (1 << 20, 1 << 20);
    let first = stage(kernel, units, word_count, Counted::Nothing);
    assert!(matches!(first, Ok(LaunchStage::Count(pass)) if pass.targets.bindings == [0]));
    let log = |counted| match stage(kernel, units, word_count, counted) {
        Ok(LaunchStage::Run(plan)) => plan.log,
        other => panic!("the launch should be planned: {other:?}"),
    };
    let most = log(Counted::Most(9)).expect("the stores should be written down");
    assert_eq!((most.is_packed, most.fragments_per_unit), (false, 2));
    let packed = log(Counted::Packed).expect("the stores should be written down");
    assert!(packed.is_packed);
    assert_eq!(packed.records_per_unit, packed.layout.records_per_fragment);
    assert_eq!(log(Counted::Most(0)), None);
}

#[test]
fn stores_only_the_device_counts_are_counted_first() {
    let mut builder = ProgramBuilder::default();
    let anywhere = builder.node(HostNode::Unknown(None));
    builder.begin_loop_of(LoopCount::Unbounded);
    builder.access(AccessKind::Store, anywhere, 1);
    assert_counted_first(&builder.kernel());
}

#[test]
fn a_loop_only_the_device_ends_is_not_counted_by_its_type() {
    let mut builder = ProgramBuilder::default();
    let anywhere = builder.node(HostNode::Unknown(None));
    let start = builder.constant(0);
    let step = builder.constant(1);
    builder.begin_loop_of(LoopCount::Counted {
        start,
        end: anywhere,
        step,
    });
    builder.access(AccessKind::Store, anywhere, 1);
    assert_counted_first(&builder.kernel());
}

#[test]
fn a_loop_that_may_end_far_sooner_than_its_bound_is_counted() {
    let mut builder = ProgramBuilder::default();
    let anywhere = builder.node(HostNode::Unknown(None));
    let bits = builder.constant((1 << 20) - 1);
    let end = builder.node(HostNode::And(anywhere, bits));
    let start = builder.constant(0);
    let step = builder.constant(1);
    builder.begin_loop_of(LoopCount::Counted { start, end, step });
    builder.access(AccessKind::Store, anywhere, 1);
    assert_counted_first(&builder.kernel());
}

#[test]
fn a_log_is_packed_where_there_is_a_texture_and_room_for_the_tallies() {
    let mut builder = ProgramBuilder::default();
    let anywhere = builder.node(HostNode::Unknown(None));
    builder.access(AccessKind::Load, anywhere, 1);
    builder.begin_loop_of(LoopCount::Unbounded);
    builder.access(AccessKind::Store, anywhere, 1);
    let kernel = builder.kernel();
    let is_packable = |units, texture_count, packs_logs| {
        let room = PassRoom {
            texture_count,
            packs_logs,
            ..ROOM
        };
        let planner = LaunchPlanner::new(&kernel, room);
        match planner.plan(&shape(units), &[slice(1 << 16)], Counted::Nothing) {
            Ok(LaunchStage::Count(pass)) => pass.packed_fragments_per_batch.is_some(),
            other => panic!("the launch should count first: {other:?}"),
        }
    };
    assert!(is_packable(1 << 23, 2, None));
    assert!(!is_packable((1 << 23) + 1, 2, None));
    assert!(!is_packable(1 << 16, 1, None));
    assert!(!is_packable(1 << 16, 2, Some(false)));
}

#[test]
fn a_log_told_to_be_packed_is_counted_whatever_the_host_knows() {
    let mut builder = ProgramBuilder::default();
    let anywhere = builder.node(HostNode::Unknown(None));
    builder.access(AccessKind::Store, anywhere, 1);
    let kernel = builder.kernel();
    let planned = |packs_logs| {
        let room = PassRoom { packs_logs, ..ROOM };
        let planner = LaunchPlanner::new(&kernel, room);
        planner.plan(&shape(4096), &[slice(4096)], Counted::Nothing)
    };
    assert!(matches!(planned(None), Ok(LaunchStage::Run(_))));
    assert!(matches!(planned(Some(true)), Ok(LaunchStage::Count(_))));
}

#[test]
fn stores_only_the_device_counts_are_written_down_for_a_test_of_packed_logs() {
    let mut builder = ProgramBuilder::default();
    let anywhere = builder.node(HostNode::Unknown(None));
    builder.begin_loop_of(LoopCount::Unbounded);
    builder.access(AccessKind::Store, anywhere, 1);
    let kernel = builder.kernel();
    let planned = |packs_logs| {
        let room = PassRoom { packs_logs, ..ROOM };
        let planner = LaunchPlanner::new(&kernel, room);
        planner.plan(&shape(64), &[slice(64)], Counted::Nothing)
    };
    assert!(matches!(planned(None), Ok(LaunchStage::Run(plan)) if plan.log.is_none()));
    assert!(matches!(planned(Some(true)), Ok(LaunchStage::Count(_))));
}

#[test]
fn what_is_folded_is_written_down_beside_the_stores() {
    let mut builder = ProgramBuilder::default();
    let anywhere = builder.node(HostNode::Unknown(None));
    builder.access(AccessKind::Store, anywhere, 4);
    builder.begin_loop(3);
    builder.access(AccessKind::Fold(1), anywhere, 1);
    let plan = planned(&builder.kernel(), 4096, 4096);
    let log = plan.log.expect("both should be written down");
    assert_eq!(log.targets.bindings, [0]);
    assert_eq!(log.targets.folds, [1]);
    assert_eq!(log.layout.width, RecordWidth::One);
    assert_eq!(log.records_per_unit, 7);
    assert_eq!(log.folds[0].target, FOLDS[1]);
}

#[test]
fn a_word_every_operation_is_on_is_known() {
    let word_of = |words: [i128; 2]| {
        let mut builder = ProgramBuilder::default();
        for word in words {
            let word = builder.constant(word);
            builder.access(AccessKind::Fold(0), word, 1);
        }
        let log = planned(&builder.kernel(), 64, 64).log;
        log.expect("the operations should be written down").folds[0].word
    };
    assert_eq!(word_of([5, 5]), Some(5));
    assert_eq!(word_of([5, 6]), None);
}

#[test]
fn a_page_words_are_folded_into_is_not_replaced() {
    let planned = |is_loaded: bool| {
        let mut builder = ProgramBuilder::default();
        let unit = builder.unit();
        let anywhere = builder.node(HostNode::Unknown(None));
        builder.access(AccessKind::Store, unit, 1);
        builder.access(AccessKind::Fold(0), anywhere, 1);
        if is_loaded {
            builder.access(AccessKind::Load, unit, 1);
        }
        planned(&builder.kernel(), 64, 64)
    };
    assert_eq!(planned(false).direct.len(), 1);
    assert!(planned(true).direct.is_empty());
}

/// Returns the log of a kernel whose units each store a group of `count` words, starting at
/// `x * factor + offset` for a loaded number `x`, to a binding of `word_count` words.
fn grouped_log(count: u32, (factor, offset): (i128, i128), word_count: u32) -> LogPass {
    let mut builder = ProgramBuilder::default();
    let first = builder.loaded_line(factor, offset);
    builder.group(first, count);
    let plan = assert_plan_is_right(&builder.kernel(), 4096, word_count);
    plan.log.expect("the stores should be written down")
}

#[test]
fn a_group_is_one_record_where_it_is_a_part_of_a_texel() {
    let width = |count, line| grouped_log(count, line, 4096).layout.width;
    assert_eq!(width(4, (4, 8)), RecordWidth::Four);
    assert_eq!(width(4, (4, 2)), RecordWidth::Two);
    assert_eq!(width(4, (4, 1)), RecordWidth::One);
    assert_eq!(width(4, (2, 0)), RecordWidth::Two);
    assert_eq!(width(4, (1, 0)), RecordWidth::One);
    assert_eq!(width(2, (4, 0)), RecordWidth::Two);
    assert_eq!(width(2, (6, 3)), RecordWidth::One);
}

#[test]
fn a_group_that_may_leave_its_slice_half_way_is_not_one_record() {
    let width = |word_count| grouped_log(4, (4, 0), word_count).layout.width;
    let widths = [4096, 4094, 4095].map(width);
    let [four, two, one] = [RecordWidth::Four, RecordWidth::Two, RecordWidth::One];
    assert_eq!(widths, [four, two, one]);
}

#[test]
fn a_unit_has_a_record_for_each_group() {
    let records = [(4, 0), (4, 2), (4, 1)].map(|line| grouped_log(4, line, 4096).records_per_unit);
    assert_eq!(records, [1, 2, 4]);
}

#[test]
fn a_store_on_its_own_keeps_groups_apart() {
    let mut builder = ProgramBuilder::default();
    let first = builder.loaded_line(4, 0);
    builder.group(first, 4);
    let alone = builder.loaded_line(4, 0);
    builder.access(AccessKind::Store, alone, 1);
    let log = assert_plan_is_right(&builder.kernel(), 4096, 4096).log;
    let log = log.expect("the stores should be written down");
    assert_eq!(
        (log.layout.width, log.records_per_unit),
        (RecordWidth::One, 5)
    );
}

#[test]
fn a_fold_keeps_groups_apart() {
    let mut builder = ProgramBuilder::default();
    let first = builder.loaded_line(4, 0);
    builder.group(first, 4);
    builder.access(AccessKind::Fold(1), first, 1);
    let log = planned(&builder.kernel(), 4096, 4096).log;
    let log = log.expect("both should be written down");
    assert_eq!(
        (log.layout.width, log.records_per_unit),
        (RecordWidth::One, 5)
    );
}

#[test]
fn groups_only_the_device_counts_are_counted_as_records() {
    let mut builder = ProgramBuilder::default();
    let first = builder.loaded_line(4, 0);
    builder.begin_loop_of(LoopCount::Unbounded);
    builder.group(first, 4);
    match stage(&builder.kernel(), 1 << 20, 1 << 20, Counted::Nothing) {
        Ok(LaunchStage::Count(pass)) => {
            assert_eq!(pass.layout.width, RecordWidth::Four);
            assert_eq!(pass.points_per_record, 1);
        }
        other => panic!("the launch should count first: {other:?}"),
    }
}
