//! Checks digits against a simulation of every unit's stores.

use cubecl_ir::{Builtin, settings::Dim3};

use super::*;
use crate::host::{
    AccessKind, HostExpr, HostLoop, HostNode, HostProgram, LoopCount, NodeId, SiteId,
};

const DIM: (u32, u32, u32) = (4, 2, 1);

/// A kernel whose units store to the words of a grid, built one access at a time.
struct GridKernel {
    program: HostProgram,
    shape: LaunchShape,
    word_count: u32,
}

/// The position of a unit.
#[derive(Clone, Copy)]
struct UnitPlace {
    /// Position along each axis of the launch.
    at: [i128; 3],
    /// Linear position.
    unit: i128,
}

impl GridKernel {
    fn new(cube_count: (u32, u32, u32), word_count: u32) -> Self {
        Self {
            program: HostProgram::default(),
            shape: LaunchShape::new(Dim3::from(DIM), Dim3::from(cube_count)),
            word_count,
        }
    }

    fn node(&mut self, node: HostNode) -> NodeId {
        self.program.exprs.push(HostExpr {
            node,
            range: IntRange::U32,
        });
        self.program.exprs.len() - 1
    }

    fn scaled(&mut self, node: NodeId, factor: i128) -> NodeId {
        let factor = self.node(HostNode::Constant(factor));
        self.node(HostNode::Mul(node, factor))
    }

    /// Returns the guard `node < limit`.
    fn below(&mut self, node: NodeId, limit: i128) -> Guard {
        Guard::Less {
            low: node,
            margin: 0,
            high: self.node(HostNode::Constant(limit)),
        }
    }

    /// Returns `x * strides[0] + y * strides[1] + z * strides[2] + offset`, and the nodes of `x`,
    /// `y` and `z`.
    fn word(&mut self, strides: [i128; 3], offset: i128) -> (NodeId, [NodeId; 3]) {
        let axes = [
            Builtin::AbsolutePosX,
            Builtin::AbsolutePosY,
            Builtin::AbsolutePosZ,
        ];
        let places = axes.map(|axis| self.node(HostNode::Builtin(axis)));
        let mut word = self.node(HostNode::Constant(offset));
        for (place, stride) in places.into_iter().zip(strides) {
            let scaled = self.scaled(place, stride);
            word = self.node(HostNode::Add(word, scaled));
        }
        (word, places)
    }

    fn store(&mut self, word: NodeId, word_count: u32, guards: Vec<Guard>, loops: Vec<usize>) {
        self.program.accesses.push(AccessSite {
            id: SiteId::default(),
            kind: AccessKind::Store,
            buffer: 0,
            word,
            word_count,
            is_aligned: true,
            group: None,
            guards,
            loops,
            arms: Vec::new(),
        });
    }

    fn begin_loop(&mut self, trips: i128) -> (usize, NodeId) {
        let [start, end, step] = [0, trips, 1].map(|number| self.node(HostNode::Constant(number)));
        self.program.loops.push(HostLoop {
            operation: 0,
            parent: None,
            count: LoopCount::Counted { start, end, step },
        });
        let id = self.program.loops.len() - 1;
        (id, self.node(HostNode::LoopVariable(id)))
    }

    fn digits(&self) -> Option<StoreDigits> {
        let evaluator = HostEvaluator::new(&self.program, &self.shape);
        let sites: Vec<&AccessSite> = self.program.accesses.iter().collect();
        StoreDigits::new(&sites, &evaluator, &self.shape, self.word_count)
    }

    fn value(&self, node: NodeId, place: UnitPlace, iteration: i128) -> i128 {
        let of = |node: &NodeId| self.value(*node, place, iteration);
        match &self.program.exprs[node].node {
            HostNode::Constant(number) => *number,
            HostNode::Builtin(Builtin::AbsolutePosX) => place.at[0],
            HostNode::Builtin(Builtin::AbsolutePosY) => place.at[1],
            HostNode::Builtin(Builtin::AbsolutePosZ) => place.at[2],
            HostNode::LoopVariable(_) => iteration,
            HostNode::Add(a, b) => of(a) + of(b),
            HostNode::Mul(a, b) => of(a) * of(b),
            node => panic!("no test should use {node:?}"),
        }
    }

    fn units(&self) -> Vec<UnitPlace> {
        let count = self.shape.cube_count;
        let units = self.shape.unit_count() as i128;
        let dim = [DIM.0, DIM.1, DIM.2].map(i128::from);
        let place = |unit: i128| {
            let (inner, cube) = (unit % 8, unit / 8);
            let (x, y) = (i128::from(count.x), i128::from(count.y));
            let cube_at = [cube % x, cube / x % y, cube / x / y];
            let unit_at = [inner % 4, inner / 4, 0];
            let at = [0, 1, 2].map(|axis| cube_at[axis] * dim[axis] + unit_at[axis]);
            UnitPlace { at, unit }
        };
        (0..units).map(place).collect()
    }

    /// Returns every word that is stored to in the binding, with the unit that stores to it.
    fn stored(&self) -> Vec<(i128, i128)> {
        let mut stored = Vec::new();
        for (place, site) in self
            .units()
            .into_iter()
            .cartesian_product(&self.program.accesses)
        {
            let trips = match site.loops.first() {
                Some(id) => match self.program.loops[*id].count {
                    LoopCount::Counted { end, .. } => self.value(end, place, 0),
                    LoopCount::Unbounded => panic!("no test should loop without end"),
                },
                None => 1,
            };
            for iteration in 0..trips {
                let holds = site.guards.iter().all(|guard| match guard {
                    Guard::Less { low, margin, high } => {
                        let [low, high] =
                            [low, high].map(|node| self.value(*node, place, iteration));
                        low + margin < high
                    }
                    Guard::Opaque => place.unit % 2 == 0,
                });
                let first = self.value(site.word, place, iteration);
                let words = first..first + i128::from(site.word_count);
                let inside = 0..i128::from(self.word_count);
                let words = words.filter(|word| holds && inside.contains(word));
                stored.extend(words.map(|word| (word, place.unit)));
            }
        }
        stored
    }

    /// Checks that the digits of each stored word identify its unit, and that a covered range has
    /// no gaps.
    fn assert_told(&self) -> StoreDigits {
        let digits = self.digits().expect("a word should tell its unit");
        let stored = self.stored();
        for (word, unit) in &stored {
            assert_eq!(
                unit_of(&digits, *word),
                Some(*unit),
                "word {word}: {digits:?}"
            );
            assert!((digits.words.start.into()..digits.words.end.into()).contains(word));
        }
        if digits.is_covered {
            let words = stored.iter().map(|(word, _)| *word).sorted().dedup();
            let all = i128::from(digits.words.start)..i128::from(digits.words.end);
            assert!(words.eq(all), "{digits:?}");
        }
        digits
    }
}

/// Returns the unit that `word` identifies, with the shader's arithmetic.
fn unit_of(digits: &StoreDigits, word: i128) -> Option<i128> {
    let mut left = word - digits.rest.min;
    let mut unit = 0;
    for step in &digits.steps {
        let digit = left / i128::from(step.stride_words);
        left %= i128::from(step.stride_words);
        unit += digit * i128::from(step.weight_units);
        if digit >= step.count.into() {
            return None;
        }
    }
    (left >= 0 && left <= digits.rest.max - digits.rest.min).then_some(unit)
}

#[test]
fn a_grid_of_cubes_covers_its_rows() {
    // 12 columns and 6 rows, in cubes of 4 by 2.
    let mut kernel = GridKernel::new((3, 3, 1), 72);
    let (word, _) = kernel.word([1, 12, 0], 0);
    kernel.store(word, 1, Vec::new(), Vec::new());
    assert!(kernel.assert_told().is_covered);
}

#[test]
fn rows_shorter_than_the_cubes_across_are_told_by_their_bounds() {
    for (width, is_covered) in [(9, true), (10, true), (11, true), (12, true), (13, false)] {
        let mut kernel = GridKernel::new((3, 4, 1), width * 7);
        let (word, [x, y, _]) = kernel.word([1, width.into(), 0], 0);
        let guards = vec![kernel.below(x, width.into()), kernel.below(y, 7)];
        kernel.store(word, 1, guards, Vec::new());
        assert_eq!(kernel.assert_told().is_covered, is_covered, "{width}");
    }
}

#[test]
fn rows_nothing_keeps_apart_tell_nothing() {
    let mut kernel = GridKernel::new((3, 3, 1), 72);
    let (word, _) = kernel.word([1, 11, 0], 0);
    kernel.store(word, 1, Vec::new(), Vec::new());
    assert_eq!(kernel.digits(), None);
}

#[test]
fn units_that_store_to_one_word_are_not_told_apart() {
    let mut kernel = GridKernel::new((3, 3, 2), 72);
    let (word, _) = kernel.word([1, 12, 0], 0);
    kernel.store(word, 1, Vec::new(), Vec::new());
    assert_eq!(kernel.digits(), None);
}

#[test]
fn a_condition_that_leaves_one_layer_tells_it() {
    let mut kernel = GridKernel::new((3, 3, 2), 72);
    let (word, [_, _, z]) = kernel.word([1, 12, 0], 0);
    let guards = vec![kernel.below(z, 1)];
    kernel.store(word, 1, guards, Vec::new());
    assert!(kernel.assert_told().is_covered);
}

#[test]
fn layers_in_any_order_are_told() {
    for strides in [[1, 12, 72], [6, 1, 72], [12, 2, 1], [1, 24, 12]] {
        let mut kernel = GridKernel::new((3, 3, 2), 200);
        let (word, _) = kernel.word(strides, 5);
        kernel.store(word, 1, Vec::new(), Vec::new());
        kernel.assert_told();
    }
}

#[test]
fn a_tile_each_unit_loops_over_is_told() {
    // Each unit has a tile of 3 rows of 4 words.
    let mut kernel = GridKernel::new((2, 2, 1), 384);
    let (id, row) = kernel.begin_loop(3);
    let (word, _) = kernel.word([4, 96, 0], 0);
    let row = kernel.scaled(row, 32);
    let word = kernel.node(HostNode::Add(word, row));
    kernel.store(word, 4, Vec::new(), vec![id]);
    assert!(kernel.assert_told().is_covered);
}

#[test]
fn several_stores_side_by_side_are_one_digit() {
    let mut kernel = GridKernel::new((3, 3, 1), 144);
    for offset in [0, 1] {
        let (word, _) = kernel.word([2, 24, 0], offset);
        kernel.store(word, 1, Vec::new(), Vec::new());
    }
    assert!(kernel.assert_told().is_covered);
}

#[test]
fn what_the_device_decides_on_covers_nothing() {
    let mut kernel = GridKernel::new((3, 3, 1), 72);
    let (word, _) = kernel.word([1, 12, 0], 0);
    kernel.store(word, 1, vec![Guard::Opaque], Vec::new());
    assert!(!kernel.assert_told().is_covered);
}
