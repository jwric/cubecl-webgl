//! Values as linear functions of the unit's position.

use super::{Axis, HostValue, IntRange, LaunchShape, Term};

/// A value written as `slope * unit + rest`, plus the contribution of the enclosing loops. `unit`
/// is the unit's linear position, and `rest` lies in an interval.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnitLine {
    /// Change per unit.
    pub slope: i128,
    /// Interval of the rest, without the loops.
    pub rest: IntRange,
    /// Contribution of each loop, ordered by the magnitude of its stride.
    pub loops: Vec<Term>,
    /// Interval that the cap on the value lies in, if it has one.
    pub ceiling: Option<IntRange>,
}

impl UnitLine {
    /// Expresses `value` as a line over the units of `shape`.
    ///
    /// The slope is that of the slowest digit with more than one value. If the other digits deviate
    /// from it, their deviation widens the rest.
    pub fn new(value: &HostValue, shape: &LaunchShape) -> Self {
        let weights = shape.weights();
        let extents = shape.extents();
        let strides = unit_strides(value);
        let slowest = (0..extents.len()).rev().find(|axis| extents[*axis] > 1);
        let slope = slowest.map_or(0, |axis| strides[axis] / weights[axis]);
        let rest = (0..extents.len())
            .map(|axis| Term {
                axis: Axis::Unit(axis),
                stride: match extents[axis] > 1 {
                    true => strides[axis] - slope * weights[axis],
                    false => 0,
                },
                count: extents[axis].into(),
            })
            .chain(phase_terms(value))
            .fold(value.rest(), |rest, term| widened(rest, term.range()));
        let mut loops: Vec<Term> = value
            .terms()
            .iter()
            .filter(|term| matches!(term.axis, Axis::Loop(_)))
            .copied()
            .collect();
        loops.sort_by_key(|term| term.stride.abs());
        Self {
            slope,
            rest,
            loops,
            ceiling: value.ceiling(),
        }
    }

    /// Returns the interval of the rest, including the loops.
    pub fn whole_rest(&self) -> IntRange {
        self.loops
            .iter()
            .fold(self.rest, |rest, term| widened(rest, term.range()))
    }

    /// Returns the rest if it is a single known number and no loop contributes to it.
    pub fn exact_rest(&self) -> Option<i128> {
        let rest = self.whole_rest();
        (rest.min == rest.max).then_some(rest.min)
    }
}

/// Returns the terms of `value` for phase words that the host hasn't set yet.
fn phase_terms(value: &HostValue) -> impl Iterator<Item = Term> {
    let terms = value.terms().iter();
    let phases = terms.filter(|term| matches!(term.axis, Axis::Phase(_)));
    phases.copied()
}

/// Returns the stride of `value` along each digit of a unit's position.
fn unit_strides(value: &HostValue) -> [i128; 6] {
    let mut strides = [0; 6];
    for term in value.terms() {
        if let Axis::Unit(axis) = term.axis {
            strides[axis] = term.stride;
        }
    }
    strides
}

fn widened(range: IntRange, by: IntRange) -> IntRange {
    IntRange {
        min: range.min + by.min,
        max: range.max + by.max,
    }
}

#[cfg(test)]
mod tests {
    use cubecl_ir::{Builtin, settings::Dim3};

    use super::*;

    fn shape() -> LaunchShape {
        LaunchShape::new(Dim3::new_3d(8, 2, 1), Dim3::new_3d(4, 3, 1))
    }

    #[test]
    fn the_linear_position_is_the_unit_line() {
        let shape = shape();
        let line = UnitLine::new(&shape.builtin(Builtin::AbsolutePos), &shape);
        assert_eq!((line.slope, line.exact_rest()), (1, Some(0)));
    }

    #[test]
    fn a_position_put_together_from_its_parts_is_the_same_line() {
        let shape = shape();
        let cube = shape.builtin(Builtin::CubePos);
        let value = cube
            .mul(&shape.builtin(Builtin::CubeDim))
            .add(&shape.builtin(Builtin::UnitPos));
        assert_eq!(value, shape.builtin(Builtin::AbsolutePos));
    }

    #[test]
    fn a_cube_position_leaves_its_range_over() {
        let shape = shape();
        let line = UnitLine::new(&shape.builtin(Builtin::CubePos), &shape);
        assert_eq!(line.slope, 0);
        assert_eq!(line.rest, IntRange { min: 0, max: 11 });
    }
}
