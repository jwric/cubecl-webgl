//! Checks what keeps a unit's accesses to one binding in order.

use cubecl_ir::{Builtin, settings::Dim3};
use cubecl_server::kernel::BufferIOAttr;

use super::*;
use crate::{
    compiler::AtomicKind,
    host::{Guard, HostExpr, HostLoop, HostNode, LoopCount, NodeId, SiteId},
};

use AccessKind::{Fold, Load, Store};

/// Kinds of the kernels' fold targets.
const FOLDS: [AtomicKind; 3] = [AtomicKind::Add, AtomicKind::Or, AtomicKind::Add];

/// Operation number of the loop. It comes before the accesses in it.
const LOOP: u32 = 1;
/// Operation number of the first access.
const FIRST: u32 = 2;

/// An access at `unit_stride * unit + loop_stride * iteration + offset`.
#[derive(Clone, Copy)]
struct Line(AccessKind, i128, i128, i128);

fn push(program: &mut HostProgram, node: HostNode) -> NodeId {
    program.exprs.push(HostExpr {
        node,
        range: IntRange::U32,
    });
    program.exprs.len() - 1
}

fn number(program: &mut HostProgram, number: i128) -> NodeId {
    push(program, HostNode::Constant(number))
}

fn scaled(program: &mut HostProgram, node: NodeId, factor: i128) -> NodeId {
    let factor = number(program, factor);
    push(program, HostNode::Mul(node, factor))
}

fn access(kind: AccessKind, word: NodeId, position: usize, loops: Vec<LoopId>) -> AccessSite {
    AccessSite {
        id: SiteId {
            operation: FIRST + position as u32,
            part: 0,
        },
        kind,
        buffer: 0,
        word,
        word_count: 1,
        is_aligned: true,
        group: None,
        guards: vec![Guard::Opaque],
        loops,
        arms: Vec::new(),
    }
}

/// Returns a kernel that makes the accesses `lines` in order, in a loop if `trips` is given.
fn lined(trips: Option<i128>, lines: &[Line]) -> HostProgram {
    let mut program = HostProgram::default();
    let unit = push(&mut program, HostNode::Builtin(Builtin::AbsolutePos));
    let [start, end, step] = [0, trips.unwrap_or(0), 1].map(|at| number(&mut program, at));
    let iteration = match trips {
        Some(_) => HostNode::LoopVariable(0),
        None => HostNode::Constant(0),
    };
    program.loops.extend(trips.map(|_| HostLoop {
        operation: LOOP,
        parent: None,
        count: LoopCount::Counted { start, end, step },
    }));
    let iteration = push(&mut program, iteration);
    for (position, Line(kind, unit_stride, loop_stride, offset)) in lines.iter().enumerate() {
        let outer = scaled(&mut program, unit, *unit_stride);
        let inner = scaled(&mut program, iteration, *loop_stride);
        let sum = push(&mut program, HostNode::Add(outer, inner));
        let offset = number(&mut program, *offset);
        let word = push(&mut program, HostNode::Add(sum, offset));
        let loops = trips.map(|_| 0).into_iter().collect();
        program.accesses.push(access(*kind, word, position, loops));
    }
    program
}

/// Returns what the kernel of `program` needs, for 16 units and a binding of 256 words.
fn planned(program: HostProgram) -> KeptOrder {
    let piece = GlslKernel {
        name: String::new(),
        cube_dim: Dim3::new_1d(1),
        io: vec![BufferIOAttr::ReadWrite],
        declarations: String::new(),
        body: String::new(),
        dynamic_meta_word: 0,
        reads_info: false,
        phase_word_count: None,
        waits_within: false,
        folds: FOLDS.map(|kind| FoldTarget { buffer: 0, kind }).to_vec(),
        host: program,
    };
    let kernel = PhasedKernel {
        name: String::new(),
        cube_dim: Dim3::new_1d(1),
        io: piece.io.clone(),
        reads_info: false,
        dynamic_meta_word: 0,
        shared_bytes: 0,
        pieces: vec![piece],
        phases: None,
    };
    let slice = BoundSlice {
        page: 0,
        page_size: PageSize::from_bytes(1024),
        start_texel: 0,
        word_count: 256,
    };
    let shape = LaunchShape::new(Dim3::new_1d(1), Dim3::new_1d(16));
    OrderPlanner::new(&kernel, &KeptOrder::default()).plan(&shape, &[slice])
}

/// Returns the operation numbers of each forwarded store and its load, and the cuts.
fn needs(trips: Option<i128>, lines: &[Line]) -> (Vec<(u32, u32)>, Vec<OrderCut>) {
    let order = planned(lined(trips, lines));
    let forwards = order.forwards.iter();
    let forwards = forwards.map(|forward| (forward.store.site.operation, forward.load.operation));
    (forwards.collect(), order.cuts.into_iter().collect())
}

const NOTHING: (Vec<(u32, u32)>, Vec<OrderCut>) = (Vec::new(), Vec::new());

#[test]
fn a_load_of_what_its_unit_never_stored_needs_nothing() {
    assert_eq!(
        needs(None, &[Line(Load, 1, 0, 0), Line(Store, 1, 0, 0)]),
        NOTHING
    );
    assert_eq!(
        needs(None, &[Line(Store, 2, 0, 0), Line(Load, 2, 0, 1)]),
        NOTHING
    );
    let once = [Line(Load, 1, 0, 0), Line(Store, 1, 0, 0)];
    assert_eq!(needs(Some(1), &once), NOTHING);
    let own_place = [Line(Load, 4, 1, 0), Line(Store, 4, 1, 0)];
    assert_eq!(needs(Some(4), &own_place), NOTHING);
}

#[test]
fn a_store_made_once_is_held() {
    let same = [Line(Store, 1, 0, 0), Line(Load, 1, 0, 0)];
    assert_eq!(needs(None, &same), (vec![(2, 3)], vec![]));
    // Unit 0 loads the word it stored.
    let some = [Line(Store, 1, 0, 0), Line(Load, 2, 0, 0)];
    assert_eq!(needs(None, &some), (vec![(2, 3)], vec![]));
}

#[test]
fn a_store_made_often_to_one_word_is_held() {
    let one_word = [Line(Load, 1, 0, 0), Line(Store, 1, 0, 0)];
    assert_eq!(needs(Some(99), &one_word), (vec![(3, 2)], vec![]));
}

#[test]
fn a_store_the_next_iteration_loads_is_held() {
    let next = [Line(Load, 9, 1, 0), Line(Store, 9, 1, 1)];
    assert_eq!(needs(Some(9), &next), (vec![(3, 2)], vec![]));
}

#[test]
fn a_store_a_later_iteration_loads_cuts_the_loop() {
    let later = [Line(Load, 9, 1, 0), Line(Store, 9, 1, 2)];
    assert_eq!(
        needs(Some(9), &later),
        (vec![], vec![OrderCut::Iterations(LOOP)])
    );
}

#[test]
fn a_load_after_a_loop_that_may_have_stored_it_is_cut_off() {
    let mut program = lined(Some(9), &[Line(Store, 9, 1, 0), Line(Load, 9, 0, 3)]);
    program.accesses[1].loops.clear();
    let order = planned(program);
    let cut = OrderCut::Between {
        earlier: FIRST,
        later: FIRST + 1,
    };
    assert!(order.forwards.is_empty());
    assert_eq!(order.cuts.into_iter().collect::<Vec<_>>(), [cut]);
}

/// Returns the cut between the access at `earlier` and the one after it.
fn cut_after(earlier: u32) -> OrderCut {
    OrderCut::Between {
        earlier: FIRST + earlier,
        later: FIRST + earlier + 1,
    }
}

#[test]
fn what_looks_at_a_folded_word_or_sets_it_comes_in_a_later_pass() {
    for later in [Load, Store] {
        let same = [Line(Fold(0), 1, 0, 0), Line(later, 1, 0, 0)];
        assert_eq!(needs(None, &same), (vec![], vec![cut_after(0)]));
        let another = [Line(Fold(0), 2, 0, 0), Line(later, 2, 0, 1)];
        assert_eq!(needs(None, &another), NOTHING);
    }
}

#[test]
fn what_comes_before_a_fold_is_in_order() {
    for earlier in [Load, Store] {
        let same = [Line(earlier, 1, 0, 0), Line(Fold(0), 1, 0, 0)];
        assert_eq!(needs(None, &same), NOTHING);
        let cuts = vec![OrderCut::Iterations(LOOP)];
        assert_eq!(needs(Some(4), &same), (vec![], cuts));
    }
}

#[test]
fn unlike_folds_are_cut_apart_where_the_first_is_folded_last() {
    let folds = |one, other| [Line(Fold(one), 1, 0, 0), Line(Fold(other), 1, 0, 0)];
    assert_eq!(needs(None, &folds(0, 1)), NOTHING);
    assert_eq!(needs(None, &folds(1, 0)), (vec![], vec![cut_after(0)]));
    let cuts = vec![OrderCut::Iterations(LOOP)];
    assert_eq!(needs(Some(4), &folds(0, 1)), (vec![], cuts));
}

#[test]
fn like_folds_trade_places() {
    let folds = [Line(Fold(2), 1, 0, 0), Line(Fold(0), 1, 0, 0)];
    assert_eq!(needs(Some(4), &folds), NOTHING);
}

#[test]
fn a_clamp_may_put_a_load_on_its_units_store() {
    // The last unit stores to the last word. It then loads the one after, which is clamped to the
    // last word.
    let mut program = HostProgram::default();
    let unit = push(&mut program, HostNode::Builtin(Builtin::AbsolutePos));
    let last = number(&mut program, 30);
    for (position, (kind, offset)) in [(Store, 0), (Load, 1)].into_iter().enumerate() {
        let double = scaled(&mut program, unit, 2);
        let offset = number(&mut program, offset);
        let index = push(&mut program, HostNode::Add(double, offset));
        let word = push(&mut program, HostNode::Min(index, last));
        program
            .accesses
            .push(access(kind, word, position, Vec::new()));
    }
    assert_eq!(planned(program).forwards.len(), 1);
}

#[test]
fn a_load_of_many_held_stores_is_cut_off_instead() {
    let stores = (0..=MAX_HELD_STORES as i128).map(|offset| Line(Store, 0, 0, offset));
    let lines: Vec<Line> = stores.chain([Line(Load, 1, 0, 0)]).collect();
    let (forwards, cuts) = needs(None, &lines);
    assert!(forwards.is_empty());
    assert_eq!(cuts.len(), MAX_HELD_STORES + 1);
}
