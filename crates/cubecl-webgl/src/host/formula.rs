//! Evaluates expressions on the host with the wrapping arithmetic of the GPU.

use cubecl_ir::Builtin;
use hashbrown::HashMap;

use super::{
    Guard, HostEvaluator, HostExpr, HostNode, HostProgram, IntRange, LaunchShape, NodeId, Pick,
};

/// An expression that has the same value on every unit and can be computed at launch.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HostFormula {
    /// Subexpressions, each after its operands. The last one is the result.
    parts: Vec<HostExpr>,
}

impl HostFormula {
    /// Creates the formula of the expression `root` of `exprs`, or returns `None` if it depends on
    /// something that only the GPU knows or that differs between units.
    ///
    /// # Assumptions
    ///
    /// - Each expression of `exprs` comes after its operands.
    pub fn try_from_exprs(exprs: &[HostExpr], root: NodeId) -> Option<Self> {
        let mut copy = FormulaCopy::default();
        copy.copy_part(exprs, root)?;
        Some(Self { parts: copy.parts })
    }

    /// Creates a formula that reads the phase word at `index`, whose type has the range `range`.
    pub fn from_phase_word(index: usize, range: IntRange) -> Self {
        let node = HostNode::PhaseWord(index);
        Self {
            parts: vec![HostExpr { node, range }],
        }
    }

    /// Creates a formula for a constant.
    pub fn from_number(number: i128) -> Self {
        let range = IntRange {
            min: number,
            max: number,
        };
        let node = HostNode::Constant(number);
        Self {
            parts: vec![HostExpr { node, range }],
        }
    }

    /// Returns whether the formula reads a phase word that satisfies `is_sought`.
    pub fn reads_phase_word(&self, is_sought: impl Fn(usize) -> bool) -> bool {
        let mut nodes = self.parts.iter().map(|part| &part.node);
        nodes.any(|node| matches!(node, HostNode::PhaseWord(index) if is_sought(*index)))
    }

    /// Returns the value of the formula for a launch of `shape`.
    ///
    /// A part without a value, such as a division by zero, counts as zero.
    pub fn evaluate(&self, shape: &LaunchShape) -> i128 {
        let mut values: Vec<i128> = Vec::with_capacity(self.parts.len());
        for part in &self.parts {
            let value = value_of(&part.node, &values, shape).unwrap_or(0);
            values.push(part.range.wrapped(value));
        }
        values.last().copied().unwrap_or(0)
    }

    /// Returns the range of values the formula can have in a launch of `shape`.
    pub fn range(&self, shape: &LaunchShape) -> IntRange {
        let program = HostProgram {
            exprs: self.parts.clone(),
            ..HostProgram::default()
        };
        let evaluator = HostEvaluator::new(&program, shape);
        evaluator.evaluate(self.parts.len() - 1).range()
    }
}

/// The parts of a formula while they are being copied.
#[derive(Debug, Default)]
struct FormulaCopy {
    /// Parts copied so far, each after its operands.
    parts: Vec<HostExpr>,
    /// Position of each visited expression in `parts`, or `None` if it has no formula.
    places: HashMap<NodeId, Option<NodeId>>,
}

impl FormulaCopy {
    /// Copies the expression `node` of `exprs` and its operands, each only once, and returns its
    /// position in `parts`.
    fn copy_part(&mut self, exprs: &[HostExpr], node: NodeId) -> Option<NodeId> {
        if let Some(place) = self.places.get(&node) {
            return *place;
        }
        let part = self.copied_node(exprs, &exprs[node].node);
        let place = part.map(|part| {
            self.parts.push(HostExpr {
                node: part,
                range: exprs[node].range,
            });
            self.parts.len() - 1
        });
        self.places.insert(node, place);
        place
    }

    /// Copies the operands of `node` and returns `node` with their positions in `parts`.
    fn copied_node(&mut self, exprs: &[HostExpr], node: &HostNode) -> Option<HostNode> {
        let mut copy = |id: &NodeId| self.copy_part(exprs, *id);
        let node = match node {
            HostNode::Constant(_) | HostNode::InfoWord(_) | HostNode::PhaseWord(_) => node.clone(),
            HostNode::Builtin(builtin) if is_same_everywhere(*builtin) => node.clone(),
            HostNode::DynamicMeta { base_word, offset } => HostNode::DynamicMeta {
                base_word: *base_word,
                offset: copy(offset)?,
            },
            HostNode::Add(a, b) => HostNode::Add(copy(a)?, copy(b)?),
            HostNode::Sub(a, b) => HostNode::Sub(copy(a)?, copy(b)?),
            HostNode::Mul(a, b) => HostNode::Mul(copy(a)?, copy(b)?),
            HostNode::Div(a, b) => HostNode::Div(copy(a)?, copy(b)?),
            HostNode::Rem(a, b) => HostNode::Rem(copy(a)?, copy(b)?),
            HostNode::Min(a, b) => HostNode::Min(copy(a)?, copy(b)?),
            HostNode::Max(a, b) => HostNode::Max(copy(a)?, copy(b)?),
            HostNode::ShiftLeft(a, b) => HostNode::ShiftLeft(copy(a)?, copy(b)?),
            HostNode::ShiftRight(a, b) => HostNode::ShiftRight(copy(a)?, copy(b)?),
            HostNode::And(a, b) => HostNode::And(copy(a)?, copy(b)?),
            HostNode::Cast(a) => HostNode::Cast(copy(a)?),
            HostNode::Pick(pick) => {
                let mut copy_all = |guards: &[Guard]| {
                    let copies = guards.iter().map(|guard| match guard {
                        Guard::Less { low, margin, high } => Some(Guard::Less {
                            low: copy(low)?,
                            margin: *margin,
                            high: copy(high)?,
                        }),
                        Guard::Opaque => None,
                    });
                    copies.collect::<Option<Vec<_>>>()
                };
                let opaque = || vec![Guard::Opaque];
                let holds = copy_all(&pick.holds);
                let fails = match holds.is_some() {
                    true => opaque(),
                    false => copy_all(&pick.fails)?,
                };
                HostNode::Pick(Pick {
                    holds: holds.unwrap_or_else(opaque),
                    fails,
                    on_true: copy(&pick.on_true)?,
                    on_false: copy(&pick.on_false)?,
                })
            }
            HostNode::Builtin(_)
            | HostNode::UnitIndex
            | HostNode::CubeIndex
            | HostNode::LoopVariable(_)
            | HostNode::Unknown(_) => return None,
        };
        Some(node)
    }
}

fn is_same_everywhere(builtin: Builtin) -> bool {
    matches!(
        builtin,
        Builtin::CubeDim
            | Builtin::CubeDimX
            | Builtin::CubeDimY
            | Builtin::CubeDimZ
            | Builtin::CubeCount
            | Builtin::CubeCountX
            | Builtin::CubeCountY
            | Builtin::CubeCountZ
            | Builtin::PlaneDim
    )
}

/// Returns the value of `node` given the `values` of the parts before it, or `None` if it has none.
fn value_of(node: &HostNode, values: &[i128], shape: &LaunchShape) -> Option<i128> {
    let of = |id: &NodeId| values[*id];
    let word = |words: &[u32], index: usize| words.get(index).map(|word| i128::from(*word));
    // The shaders mask shift counts to five bits too.
    let bits = |id: &NodeId| of(id) & 31;
    match node {
        HostNode::Constant(number) => Some(*number),
        HostNode::Builtin(builtin) => shape.builtin(*builtin).as_exact(),
        HostNode::InfoWord(index) => word(&shape.info_words, *index),
        HostNode::PhaseWord(index) => word(&shape.phase_words, *index),
        HostNode::DynamicMeta { base_word, offset } => {
            let place = usize::try_from(word(&shape.info_words, *base_word)? + of(offset)).ok()?;
            word(&shape.info_words, shape.dynamic_meta_word + place)
        }
        HostNode::Add(a, b) => Some(of(a) + of(b)),
        HostNode::Sub(a, b) => Some(of(a) - of(b)),
        HostNode::Mul(a, b) => Some(of(a) * of(b)),
        HostNode::Div(a, b) => of(a).checked_div(of(b)),
        HostNode::Rem(a, b) => of(a).checked_rem(of(b)),
        HostNode::Min(a, b) => Some(of(a).min(of(b))),
        HostNode::Max(a, b) => Some(of(a).max(of(b))),
        HostNode::ShiftLeft(a, b) => Some(of(a) << bits(b)),
        HostNode::ShiftRight(a, b) => Some(of(a) >> bits(b)),
        HostNode::And(a, b) => Some(of(a) & of(b)),
        HostNode::Cast(a) => Some(of(a)),
        HostNode::Pick(pick) => {
            let is_held = |guard: &Guard| match guard {
                Guard::Less { low, margin, high } => of(low) + margin < of(high),
                Guard::Opaque => false,
            };
            // At least one of the two lists has no opaque guard.
            let is_picked = match pick.holds.contains(&Guard::Opaque) {
                true => !pick.fails.iter().all(is_held),
                false => pick.holds.iter().all(is_held),
            };
            Some(of(if is_picked {
                &pick.on_true
            } else {
                &pick.on_false
            }))
        }
        HostNode::UnitIndex
        | HostNode::CubeIndex
        | HostNode::LoopVariable(_)
        | HostNode::Unknown(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use cubecl_ir::settings::Dim3;

    use super::*;

    fn unsigned(node: HostNode) -> HostExpr {
        HostExpr {
            node,
            range: IntRange::U32,
        }
    }

    fn shape(info_words: Vec<u32>) -> LaunchShape {
        LaunchShape {
            info_words,
            ..LaunchShape::new(Dim3::new_1d(4), Dim3::new_1d(3))
        }
    }

    #[test]
    fn a_formula_wraps_as_the_device_does() {
        let exprs = [
            unsigned(HostNode::Constant(9)),
            unsigned(HostNode::InfoWord(0)),
            unsigned(HostNode::Constant(3)),
            unsigned(HostNode::Sub(1, 2)),
        ];
        let formula = HostFormula::try_from_exprs(&exprs, 3).expect("the host should know it");
        assert_eq!(formula.evaluate(&shape(vec![5])), 2);
        assert_eq!(formula.evaluate(&shape(vec![1])), i128::from(u32::MAX - 1));
    }

    #[test]
    fn a_formula_shifts_by_the_low_bits_of_the_count() {
        let exprs = [
            unsigned(HostNode::Constant(3)),
            unsigned(HostNode::InfoWord(0)),
            unsigned(HostNode::ShiftLeft(0, 1)),
        ];
        let formula = HostFormula::try_from_exprs(&exprs, 2).expect("the host should know it");
        let shifted = [4, 31, 33].map(|count| formula.evaluate(&shape(vec![count])));
        assert_eq!(shifted, [48, 1 << 31, 6]);
    }

    #[test]
    fn a_formula_knows_the_phase_words_it_takes() {
        let formula = HostFormula::from_phase_word(2, IntRange::I32);
        assert!(formula.reads_phase_word(|word| word == 2));
        assert!(!formula.reads_phase_word(|word| word == 1));
        let shape = LaunchShape {
            phase_words: vec![0, 0, u32::MAX],
            ..shape(Vec::new())
        };
        assert_eq!(formula.evaluate(&shape), -1);
    }

    #[test]
    fn a_formula_holds_each_part_once() {
        let mut exprs = vec![unsigned(HostNode::InfoWord(0))];
        exprs.extend((0..64).map(|last| unsigned(HostNode::Add(last, last))));
        let formula = HostFormula::try_from_exprs(&exprs, 20).expect("the host should know it");
        assert_eq!(formula.evaluate(&shape(vec![3])), 3 << 20);
        let formula = HostFormula::try_from_exprs(&exprs, 64).expect("the host should know it");
        assert_eq!(formula.evaluate(&shape(vec![3])), 0);
    }

    #[test]
    fn what_units_differ_in_has_no_formula() {
        let exprs = [
            unsigned(HostNode::Builtin(Builtin::UnitPos)),
            unsigned(HostNode::Builtin(Builtin::CubeCount)),
            unsigned(HostNode::Add(0, 1)),
        ];
        assert_eq!(HostFormula::try_from_exprs(&exprs, 2), None);
        let count = HostFormula::try_from_exprs(&exprs, 1).expect("the host should know it");
        assert_eq!(count.evaluate(&shape(Vec::new())), 3);
    }
}
