//! Finds the remainders modulo 4 of a kernel's values, including values only known on the GPU.

use super::{
    HostEvaluator, HostExpr, HostNode, HostProgram, IntRange, LoopCount, LoopId, NodeId, Remainders,
};

/// Finds the [`Remainders`] of the expressions of a [`HostProgram`] for one launch.
///
/// An expression can have known remainders without having a known value: four times a loaded number
/// is a multiple of four, whatever was loaded.
#[derive(Debug)]
pub struct RemainderFinder<'a> {
    program: &'a HostProgram,
    evaluator: &'a HostEvaluator<'a>,
    /// Remainders of each expression, indexed by [`NodeId`].
    found: Vec<Remainders>,
}

impl<'a> RemainderFinder<'a> {
    /// Creates a finder for the expressions of `program`, whose values come from `evaluator`.
    ///
    /// # Assumptions
    ///
    /// - Each expression of `program` comes after its operands.
    pub fn new(program: &'a HostProgram, evaluator: &'a HostEvaluator) -> Self {
        let mut finder = Self {
            program,
            evaluator,
            found: Vec::with_capacity(program.exprs.len()),
        };
        for (node, expr) in program.exprs.iter().enumerate() {
            let known = Remainders::from_value(evaluator.evaluate(node));
            let found = known.both(finder.written(expr));
            finder.found.push(found);
        }
        finder
    }

    /// Returns the remainders of the expression `node`.
    pub fn find(&self, node: NodeId) -> Remainders {
        self.found[node]
    }
}

impl RemainderFinder<'_> {
    /// Derives the remainders of `expr` from those of its operands.
    fn written(&self, expr: &HostExpr) -> Remainders {
        let of = |node: &NodeId| self.found[*node];
        match &expr.node {
            // Any nonzero number converts to 1, so a boolean doesn't keep the remainder of its
            // operand.
            _ if expr.range == IntRange::TRUTH => Remainders::ANY,
            HostNode::Add(a, b) => of(a).combined(of(b), u32::wrapping_add),
            HostNode::Sub(a, b) => of(a).combined(of(b), u32::wrapping_sub),
            HostNode::Mul(a, b) => of(a).combined(of(b), u32::wrapping_mul),
            HostNode::And(a, b) => of(a).combined(of(b), |a, b| a & b),
            HostNode::ShiftLeft(a, b) => match self.exact(b) {
                Some(bits @ 0..32) => {
                    of(a).combined(Remainders::from_number(1 << bits), u32::wrapping_mul)
                }
                _ => Remainders::ANY,
            },
            HostNode::Rem(a, b) => match self.exact(b) {
                Some(divisor @ 1..) => {
                    let whole = Remainders::from_steps(Remainders::from_number(divisor));
                    of(a).combined(whole, u32::wrapping_sub)
                }
                _ => Remainders::ANY,
            },
            HostNode::Min(a, b) | HostNode::Max(a, b) => of(a).either(of(b)),
            HostNode::Pick(pick) => match self.evaluator.is_picked(pick) {
                Some(true) => of(&pick.on_true),
                Some(false) => of(&pick.on_false),
                None => of(&pick.on_true).either(of(&pick.on_false)),
            },
            HostNode::Cast(a) => of(a),
            HostNode::LoopVariable(id) => self.stepped(*id),
            _ => Remainders::ANY,
        }
    }

    /// Returns the remainders of the variable of the loop `id`.
    fn stepped(&self, id: LoopId) -> Remainders {
        match &self.program.loops[id].count {
            LoopCount::Counted { start, step, .. } => {
                let steps = Remainders::from_steps(self.found[*step]);
                self.found[*start].combined(steps, u32::wrapping_add)
            }
            LoopCount::Unbounded => Remainders::ANY,
        }
    }

    fn exact(&self, node: &NodeId) -> Option<i128> {
        self.evaluator.evaluate(*node).as_exact()
    }
}

#[cfg(test)]
mod tests {
    use cubecl_ir::settings::Dim3;

    use super::*;
    use crate::host::{Guard, HostLoop, LaunchShape, Pick};

    /// Returns whether the last expression of `program` is a multiple of 2 and of 4, in a launch
    /// with the scalar `scalar`.
    fn multiples_in(program: &HostProgram, scalar: u32) -> [bool; 2] {
        let shape = LaunchShape {
            info_words: vec![scalar],
            ..LaunchShape::new(Dim3::new_1d(8), Dim3::new_1d(3))
        };
        let evaluator = HostEvaluator::new(program, &shape);
        let finder = RemainderFinder::new(program, &evaluator);
        let found = finder.find(program.exprs.len() - 1);
        [2, 4].map(|count| found.are_multiples_of(count))
    }

    fn program(nodes: impl IntoIterator<Item = HostNode>) -> HostProgram {
        let exprs = nodes.into_iter().map(|node| HostExpr {
            node,
            range: IntRange::U32,
        });
        HostProgram {
            exprs: exprs.collect(),
            ..HostProgram::default()
        }
    }

    fn multiples(nodes: impl IntoIterator<Item = HostNode>) -> [bool; 2] {
        multiples_in(&program(nodes), 0)
    }

    const NEITHER: [bool; 2] = [false, false];
    const EVEN: [bool; 2] = [true, false];
    const WHOLE: [bool; 2] = [true, true];

    /// Returns nodes that multiply a value only known on the GPU by `factor`, followed by `more`.
    fn loaded_times(factor: i128, more: impl IntoIterator<Item = HostNode>) -> Vec<HostNode> {
        let mut nodes = vec![
            HostNode::Unknown(None),
            HostNode::Constant(factor),
            HostNode::Mul(0, 1),
        ];
        nodes.extend(more);
        nodes
    }

    #[test]
    fn a_loaded_number_is_a_multiple_of_what_it_is_scaled_by() {
        let found = [1, 2, 4, 12].map(|factor| multiples(loaded_times(factor, [])));
        assert_eq!(found, [NEITHER, EVEN, WHOLE, WHOLE]);
    }

    #[test]
    fn a_scalar_shifts_what_is_loaded() {
        let nodes = loaded_times(4, [HostNode::InfoWord(0), HostNode::Add(2, 3)]);
        let program = program(nodes);
        let found = [0, 1, 2, 4, u32::MAX].map(|scalar| multiples_in(&program, scalar));
        assert_eq!(found, [WHOLE, NEITHER, EVEN, WHOLE, NEITHER]);
    }

    #[test]
    fn a_choice_is_a_multiple_when_both_numbers_are() {
        let picked = |other| {
            let pick = Pick {
                holds: vec![Guard::Opaque],
                fails: vec![Guard::Opaque],
                on_true: 2,
                on_false: 3,
            };
            multiples(loaded_times(
                4,
                [HostNode::Constant(other), HostNode::Pick(pick)],
            ))
        };
        assert_eq!([0, 1, 6].map(picked), [WHOLE, NEITHER, EVEN]);
    }

    #[test]
    fn a_bound_may_be_what_a_number_is() {
        let bounded = |bound| {
            multiples(loaded_times(
                4,
                [HostNode::Constant(bound), HostNode::Min(2, 3)],
            ))
        };
        assert_eq!([64, 63].map(bounded), [WHOLE, NEITHER]);
    }

    #[test]
    fn a_shift_scales_by_a_power_of_two() {
        let shifted = |bits| {
            multiples([
                HostNode::Unknown(None),
                HostNode::Constant(bits),
                HostNode::ShiftLeft(0, 1),
            ])
        };
        assert_eq!([0, 1, 2, 31].map(shifted), [NEITHER, EVEN, WHOLE, WHOLE]);
    }

    #[test]
    fn low_bits_masked_away_are_zero() {
        let masked = |mask| {
            multiples([
                HostNode::Unknown(None),
                HostNode::Constant(mask),
                HostNode::And(0, 1),
            ])
        };
        let masks = [u32::MAX, !1, !3].map(i128::from);
        assert_eq!(masks.map(masked), [NEITHER, EVEN, WHOLE]);
    }

    #[test]
    fn a_remainder_keeps_what_divides_both_numbers() {
        let left = |divisor| {
            multiples(loaded_times(
                4,
                [HostNode::Constant(divisor), HostNode::Rem(2, 3)],
            ))
        };
        assert_eq!([64, 6, 5].map(left), [WHOLE, EVEN, NEITHER]);
    }

    #[test]
    fn a_quotient_may_be_anything() {
        let quotient = [HostNode::Constant(2), HostNode::Div(2, 3)];
        assert_eq!(multiples(loaded_times(4, quotient)), NEITHER);
    }

    #[test]
    fn a_value_of_truth_is_not_the_number_it_is_made_of() {
        let mut program = program(loaded_times(4, [HostNode::Cast(2)]));
        program.exprs[3].range = IntRange::TRUTH;
        assert_eq!(multiples_in(&program, 0), NEITHER);
    }

    #[test]
    fn a_loop_keeps_what_its_start_and_its_step_have_in_common() {
        let variable = |step| {
            let nodes = [
                HostNode::Constant(step),
                HostNode::Unknown(None),
                HostNode::LoopVariable(0),
            ];
            let mut program = program(loaded_times(4, nodes));
            program.loops.push(HostLoop {
                operation: 0,
                parent: None,
                count: LoopCount::Counted {
                    start: 2,
                    end: 4,
                    step: 3,
                },
            });
            multiples_in(&program, 0)
        };
        assert_eq!([1, 2, 4].map(variable), [NEITHER, EVEN, WHOLE]);
    }
}
