//! Evaluates the host expressions of a kernel for one launch.

use super::{
    Axis, Guard, HostExpr, HostNode, HostProgram, HostValue, IntRange, LaunchShape, LoopCount,
    LoopId, NodeId, Pick, Term, UnitLine,
};

/// Iteration count of a loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Trips {
    /// Largest iteration count of any unit.
    pub max: i128,
    /// Whether every unit runs exactly `max` iterations.
    pub is_exact: bool,
}

/// The units in `start..end`, by linear position.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitRange {
    /// First unit.
    pub start: i128,
    /// One past the last unit.
    pub end: i128,
}

/// The units a condition holds on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardedUnits {
    /// The condition holds on these units and no others.
    Exactly(UnitRange),
    /// The host can't tell.
    Unknown,
}

/// Evaluates a [`HostProgram`] for one launch.
#[derive(Debug)]
pub struct HostEvaluator<'a> {
    program: &'a HostProgram,
    shape: &'a LaunchShape,
    /// Value of each expression, indexed by [`NodeId`].
    values: Vec<HostValue>,
}

/// Recursion limit of [`HostEvaluator::greatest_excess`].
const MAX_EXCESS_DEPTH: u32 = 6;

impl<'a> HostEvaluator<'a> {
    /// Evaluates every expression of `program` for the launch `shape`.
    ///
    /// # Assumptions
    ///
    /// - Each expression of `program` comes after its operands.
    pub fn new(program: &'a HostProgram, shape: &'a LaunchShape) -> Self {
        let mut evaluator = Self {
            program,
            shape,
            values: Vec::with_capacity(program.exprs.len()),
        };
        for expr in &program.exprs {
            let value = evaluator.compute(expr);
            evaluator.values.push(value);
        }
        evaluator
    }

    /// Returns the value of the expression `node`.
    pub fn evaluate(&self, node: NodeId) -> &HostValue {
        &self.values[node]
    }

    /// Returns the iteration count of the loop `id`, or `None` if it is only known on the GPU.
    pub fn trips(&self, id: LoopId) -> Option<Trips> {
        let LoopCount::Counted { start, end, step } = &self.program.loops[id].count else {
            return None;
        };
        let step = self.evaluate(*step).as_exact().filter(|step| *step > 0)?;
        let span = self.evaluate(*end).sub(self.evaluate(*start)).range();
        let greatest = span
            .max
            .min(self.greatest_excess(*end, *start, MAX_EXCESS_DEPTH));
        let trips = |span: i128| span.max(0).div_euclid(step) + i128::from(span.max(0) % step != 0);
        Some(Trips {
            max: trips(greatest),
            is_exact: trips(span.min) == trips(greatest),
        })
    }

    /// Returns the units that `guard` holds on.
    pub fn guarded_units(&self, guard: &Guard) -> GuardedUnits {
        let Guard::Less { low, margin, high } = guard else {
            return GuardedUnits::Unknown;
        };
        let margin = HostValue::exact(*margin);
        let room = self.evaluate(*high).sub(self.evaluate(*low)).sub(&margin);
        let range = room.range();
        let units = self.shape.unit_count() as i128;
        if range.min > 0 {
            return GuardedUnits::Exactly(UnitRange {
                start: 0,
                end: units,
            });
        }
        if range.max <= 0 {
            return GuardedUnits::Exactly(UnitRange { start: 0, end: 0 });
        }
        let line = UnitLine::new(&room, self.shape);
        match (line.ceiling, line.exact_rest()) {
            (None, Some(rest)) => positive_units(line.slope, rest, units),
            _ => GuardedUnits::Unknown,
        }
    }

    /// Returns the largest value `word` can have where `guard` holds, or `None` if the host can't
    /// tell.
    ///
    /// This is how a bounds check limits the address it guards. It works if `word` is the low side
    /// of `guard`, scaled by a positive factor and shifted by a constant. The ceiling of `word` is
    /// ignored.
    pub fn word_limit(&self, guard: &Guard, word: &HostValue) -> Option<i128> {
        let Guard::Less { low, margin, high } = guard else {
            return None;
        };
        let (low, word) = (self.evaluate(*low), word.uncut());
        let (low_term, word_term) = (low.terms().first()?, word.terms().first()?);
        let scale = word_term.stride / low_term.stride;
        let shift = word.sub(&low.scaled(scale)).as_exact()?;
        let greatest = self.evaluate(*high).as_exact()? - margin - 1;
        (scale > 0).then_some(scale * greatest + shift)
    }

    /// Returns whether every unit takes `on_true` (`Some(true)`) or every unit takes `on_false`
    /// (`Some(false)`). `None` if units may differ.
    pub fn is_picked(&self, pick: &Pick) -> Option<bool> {
        let holds = self.is_held(&pick.holds);
        holds.or_else(|| self.is_held(&pick.fails).map(|fails| !fails))
    }
}

impl HostEvaluator<'_> {
    fn compute(&self, expr: &HostExpr) -> HostValue {
        let value = |node: &NodeId| self.evaluate(*node);
        let exact = |node: &NodeId| self.evaluate(*node).as_exact().filter(|it| *it > 0);
        let anything = || HostValue::between(expr.range);
        let result = match &expr.node {
            HostNode::Constant(number) => HostValue::exact(*number),
            HostNode::Builtin(builtin) => self.shape.builtin(*builtin),
            HostNode::InfoWord(index) => match self.shape.info_words.get(*index) {
                Some(word) => HostValue::from_word(*word, expr.range),
                None => anything(),
            },
            HostNode::DynamicMeta { base_word, offset } => {
                self.dynamic_meta(*base_word, value(offset), expr.range)
            }
            HostNode::UnitIndex => self.shape.unit_index(),
            HostNode::CubeIndex => self.shape.cube_index(),
            HostNode::PhaseWord(index) => self.shape.phase_word(*index, expr.range),
            HostNode::LoopVariable(id) => self.loop_variable(*id),
            HostNode::Add(a, b) => value(a).add(value(b)),
            HostNode::Sub(a, b) => value(a).sub(value(b)),
            HostNode::Mul(a, b) => value(a).mul(value(b)),
            HostNode::Div(a, b) => exact(b).map_or_else(anything, |b| value(a).div(b)),
            HostNode::Rem(a, b) => exact(b).map_or_else(anything, |b| value(a).rem(b)),
            HostNode::Min(a, b) => value(a).min_with(value(b)),
            HostNode::Max(a, b) => value(a).max_with(value(b)),
            HostNode::ShiftLeft(a, b) => match value(b).as_exact() {
                Some(bits @ 0..32) => value(a).scaled(1 << bits),
                _ => anything(),
            },
            HostNode::ShiftRight(a, b) => match (value(b).as_exact(), value(a).range().min) {
                (Some(bits @ 0..32), 0..) => value(a).div(1 << bits),
                _ => anything(),
            },
            HostNode::And(a, b) => masked(value(a), value(b)).unwrap_or_else(anything),
            HostNode::Pick(pick) => match self.is_picked(pick) {
                Some(true) => value(&pick.on_true).clone(),
                Some(false) => value(&pick.on_false).clone(),
                None => value(&pick.on_true).either(value(&pick.on_false)),
            },
            HostNode::Cast(a) => value(a).clone(),
            HostNode::Unknown(_) => anything(),
        };
        result.wrapped_to(expr.range)
    }

    /// Returns `Some(true)` if all of `guards` hold on every unit, and `Some(false)` if one of them
    /// fails on every unit.
    fn is_held(&self, guards: &[Guard]) -> Option<bool> {
        let units = self.shape.unit_count() as i128;
        let held = guards.iter().map(|guard| match self.guarded_units(guard) {
            GuardedUnits::Exactly(range) if range.start >= range.end => Some(false),
            GuardedUnits::Exactly(range) if (range.start, range.end) == (0, units) => Some(true),
            _ => None,
        });
        if held.clone().any(|held| held == Some(false)) {
            return Some(false);
        }
        held.clone().all(|held| held == Some(true)).then_some(true)
    }

    /// Returns an upper bound on `node - start` over all units, derived from the structure of the
    /// expressions.
    ///
    /// The end of a tile is often `min(start + size, length)`. It is at most `size` past `start`,
    /// even if `start` itself is only known on the GPU.
    fn greatest_excess(&self, node: NodeId, start: NodeId, depth: u32) -> i128 {
        let span = self.evaluate(node).sub(self.evaluate(start)).range().max;
        if depth == 0 || node == start {
            return span;
        }
        let excess = |node: &NodeId| self.greatest_excess(*node, start, depth - 1);
        // A sum that wraps ends up below `start`, so the bound still holds.
        let added = |node: &NodeId| match self.evaluate(*node).range() {
            IntRange { min: 0.., max } => max,
            _ => i128::MAX,
        };
        let written = match &self.program.exprs[node].node {
            HostNode::Min(a, b) => excess(a).min(excess(b)),
            HostNode::Max(a, b) => excess(a).max(excess(b)),
            HostNode::Pick(pick) => excess(&pick.on_true).max(excess(&pick.on_false)),
            HostNode::Add(a, b) if *a == start => added(b),
            HostNode::Add(a, b) if *b == start => added(a),
            _ => i128::MAX,
        };
        span.min(written)
    }

    fn dynamic_meta(&self, base_word: usize, offset: &HostValue, range: IntRange) -> HostValue {
        let base = self.shape.info_words.get(base_word);
        let word = base.zip(offset.as_exact()).and_then(|(base, offset)| {
            let place = usize::try_from(i128::from(*base) + offset).ok()?;
            self.shape
                .info_words
                .get(self.shape.dynamic_meta_word + place)
        });
        word.map_or(HostValue::between(range), |word| {
            HostValue::exact((*word).into())
        })
    }

    fn loop_variable(&self, id: LoopId) -> HostValue {
        let LoopCount::Counted { start, end, step } = &self.program.loops[id].count else {
            return HostValue::between(IntRange::U32);
        };
        let first = self.evaluate(*start);
        let step = self.evaluate(*step).as_exact();
        match self.trips(id).zip(step) {
            Some((trips, step)) => first.add(&HostValue::from_terms([Term {
                axis: Axis::Loop(id),
                stride: step,
                count: trips.max,
            }])),
            None => HostValue::between(IntRange {
                min: first.range().min,
                max: (self.evaluate(*end).range().max - 1).max(first.range().max),
            }),
        }
    }
}

/// Returns `a & b` if one of them is a mask of low bits and the other is never negative.
fn masked(a: &HostValue, b: &HostValue) -> Option<HostValue> {
    let low_bits = |value: &HostValue| {
        let mask = value.as_exact()?;
        (mask >= 0 && mask & (mask + 1) == 0).then_some(mask + 1)
    };
    let (value, count) = match (low_bits(a), low_bits(b)) {
        (_, Some(count)) => (a, count),
        (Some(count), None) => (b, count),
        (None, None) => return None,
    };
    (value.range().min >= 0).then(|| value.rem(count))
}

/// Returns the units in `0..units` where `slope * unit + rest > 0`, for a nonzero `slope`.
fn positive_units(slope: i128, rest: i128, units: i128) -> GuardedUnits {
    let range = match slope.signum() {
        // unit > -rest / slope
        1 => UnitRange {
            start: ((-rest).div_euclid(slope) + 1).clamp(0, units),
            end: units,
        },
        // unit < rest / -slope
        -1 => UnitRange {
            start: 0,
            end: (rest - 1)
                .div_euclid(-slope)
                .saturating_add(1)
                .clamp(0, units),
        },
        _ => return GuardedUnits::Unknown,
    };
    GuardedUnits::Exactly(range)
}

#[cfg(test)]
mod tests {
    use cubecl_ir::{Builtin, settings::Dim3};

    use super::*;
    use crate::host::HostLoop;

    const UNITS: u32 = 24;

    fn shape(info_words: Vec<u32>) -> LaunchShape {
        LaunchShape {
            info_words,
            dynamic_meta_word: 1,
            ..LaunchShape::new(Dim3::new_1d(8), Dim3::new_1d(UNITS / 8))
        }
    }

    fn unsigned(node: HostNode) -> HostExpr {
        HostExpr {
            node,
            range: IntRange::U32,
        }
    }

    fn program(nodes: impl IntoIterator<Item = HostNode>) -> HostProgram {
        HostProgram {
            exprs: nodes.into_iter().map(unsigned).collect(),
            ..HostProgram::default()
        }
    }

    #[test]
    fn positive_units_are_those_the_line_is_above_zero_on() {
        for slope in [-5, -3, -1, 1, 2, 7] {
            for rest in -40..40 {
                let GuardedUnits::Exactly(range) = positive_units(slope, rest, 24) else {
                    panic!("a sloped line should be decided");
                };
                for unit in 0..24 {
                    let held = (range.start..range.end).contains(&unit);
                    assert_eq!(held, slope * unit + rest > 0, "{slope} * {unit} + {rest}");
                }
            }
        }
    }

    #[test]
    fn a_bounds_guard_is_a_prefix_of_the_units() {
        let shape = shape(vec![10]);
        let program = program([
            HostNode::Builtin(Builtin::AbsolutePos),
            HostNode::InfoWord(0),
        ]);
        let evaluator = HostEvaluator::new(&program, &shape);
        let guard = Guard::Less {
            low: 0,
            margin: 0,
            high: 1,
        };
        assert_eq!(
            evaluator.guarded_units(&guard),
            GuardedUnits::Exactly(UnitRange { start: 0, end: 10 })
        );
    }

    /// Returns the value of a pick that is 5 where `unit < bound` and 9 elsewhere.
    fn picked_below(bound: u32) -> HostValue {
        let shape = shape(vec![bound]);
        let [holds, fails] = [(0, 0, 1), (1, -1, 0)].map(|(low, margin, high)| {
            let guard = Guard::Less { low, margin, high };
            vec![guard]
        });
        let program = program([
            HostNode::Builtin(Builtin::AbsolutePos),
            HostNode::InfoWord(0),
            HostNode::Constant(5),
            HostNode::Constant(9),
            HostNode::Pick(Pick {
                holds,
                fails,
                on_true: 2,
                on_false: 3,
            }),
        ]);
        HostEvaluator::new(&program, &shape).evaluate(4).clone()
    }

    #[test]
    fn a_pick_every_unit_makes_alike_is_one_value() {
        assert_eq!(picked_below(UNITS).as_exact(), Some(5));
        assert_eq!(picked_below(0).as_exact(), Some(9));
    }

    #[test]
    fn a_pick_units_differ_in_is_either_value() {
        assert_eq!(picked_below(3).range(), IntRange { min: 5, max: 9 });
    }

    #[test]
    fn dynamic_metadata_is_read_through_its_offset() {
        // Info word 0 is the table's position in the dynamic metadata, which starts at word 1.
        let shape = shape(vec![1, 100, 7, 9]);
        let program = program([
            HostNode::Constant(1),
            HostNode::DynamicMeta {
                base_word: 0,
                offset: 0,
            },
        ]);
        let evaluator = HostEvaluator::new(&program, &shape);
        assert_eq!(evaluator.evaluate(1).as_exact(), Some(9));
    }

    #[test]
    fn a_counted_loop_steps_along_its_own_axis() {
        let shape = shape(vec![]);
        let mut program = program([
            HostNode::Constant(2),
            HostNode::Constant(11),
            HostNode::Constant(3),
            HostNode::LoopVariable(0),
        ]);
        program.loops.push(HostLoop {
            operation: 0,
            parent: None,
            count: LoopCount::Counted {
                start: 0,
                end: 1,
                step: 2,
            },
        });
        let evaluator = HostEvaluator::new(&program, &shape);
        assert_eq!(
            evaluator.trips(0),
            Some(Trips {
                max: 3,
                is_exact: true
            })
        );
        assert_eq!(evaluator.evaluate(3).range(), IntRange { min: 2, max: 8 });
    }

    #[test]
    fn a_loop_over_a_tile_runs_its_length_at_most() {
        // The start is only known on the GPU, and the end is `min(1000, start + 8)`.
        let shape = shape(vec![]);
        let mut program = program([
            HostNode::Unknown(None),
            HostNode::Constant(8),
            HostNode::Add(0, 1),
            HostNode::Constant(1000),
            HostNode::Min(3, 2),
            HostNode::Constant(1),
        ]);
        program.loops.push(HostLoop {
            operation: 0,
            parent: None,
            count: LoopCount::Counted {
                start: 0,
                end: 4,
                step: 5,
            },
        });
        let trips = HostEvaluator::new(&program, &shape).trips(0);
        assert_eq!(
            trips,
            Some(Trips {
                max: 8,
                is_exact: false
            })
        );
    }
}
