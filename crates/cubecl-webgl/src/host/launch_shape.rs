//! The shape and arguments of one launch.

use cubecl_ir::{Builtin, settings::Dim3};

use super::{Axis, HostValue, IntRange, Term};

/// Number of digits in a unit's linear position: the unit's position in its cube, then the cube's
/// position, each along `x`, `y` and `z`.
pub const UNIT_AXIS_COUNT: usize = 6;

/// A box of adjacent cubes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeBox {
    /// Position of the first cube along each axis.
    pub first: Dim3,
    /// Number of cubes along each axis.
    pub count: Dim3,
}

impl CubeBox {
    /// Splits `cube_count` into boxes of at most `max_cubes` cubes, ordered by the cubes' linear
    /// positions.
    ///
    /// # Assumptions
    ///
    /// - `max_cubes` is greater than zero.
    pub fn split(cube_count: Dim3, max_cubes: u32) -> Vec<Self> {
        let Dim3 { x, y, z } = cube_count;
        let row = u64::from(x);
        let layer = row * u64::from(y);
        let max = u64::from(max_cubes);
        // Whole layers if one fits, else whole rows, else parts of a row.
        let rows = (max / row).clamp(1, u64::from(y)) as u32;
        let step = Dim3 {
            x: row.min(max) as u32,
            y: rows,
            z: (max / layer).clamp(1, u64::from(z)) as u32,
        };
        let starts = |end: u32, step: u32| (0..end).step_by(step as usize);
        let mut boxes = Vec::new();
        for first_z in starts(z, step.z) {
            for first_y in starts(y, step.y) {
                boxes.extend(starts(x, step.x).map(|first_x| Self {
                    first: Dim3::new_3d(first_x, first_y, first_z),
                    count: Dim3::new_3d(
                        step.x.min(x - first_x),
                        step.y.min(y - first_y),
                        step.z.min(z - first_z),
                    ),
                }));
            }
        }
        boxes
    }
}

/// The values of a phase word during a launch: `start`, `start + step`, and so on.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct PhaseSpan {
    /// First value.
    pub start: i128,
    /// Difference between consecutive values.
    pub step: i128,
    /// Maximum number of values.
    pub count: i128,
}

/// The units a pass runs, and the arguments of the launch.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LaunchShape {
    /// Units per cube along each axis.
    pub cube_dim: Dim3,
    /// Cubes in the launch along each axis.
    pub cube_count: Dim3,
    /// Cubes that this pass runs.
    pub batch: CubeBox,
    /// Info words of the launch (shapes, strides and scalars), as the kernel reads them.
    pub info_words: Vec<u32>,
    /// Index of the info word where the dynamic metadata starts.
    pub dynamic_meta_word: usize,
    /// Words that the host sets before each phase.
    pub phase_words: Vec<u32>,
    /// Possible values of each phase word. Used while `phase_words` is empty, for conclusions that
    /// have to hold in every phase.
    pub phase_spans: Vec<PhaseSpan>,
}

impl LaunchShape {
    /// Creates the shape of a launch that runs all of its cubes, without info words.
    pub fn new(cube_dim: Dim3, cube_count: Dim3) -> Self {
        Self {
            cube_dim,
            cube_count,
            batch: CubeBox {
                first: Dim3::new_3d(0, 0, 0),
                count: cube_count,
            },
            info_words: Vec::new(),
            dynamic_meta_word: 0,
            phase_words: Vec::new(),
            phase_spans: Vec::new(),
        }
    }

    /// Returns the number of units that run.
    pub fn unit_count(&self) -> u64 {
        self.extents()
            .iter()
            .map(|extent| u64::from(*extent))
            .product()
    }

    /// Returns the number of values of each digit of a unit's position, fastest first.
    pub fn extents(&self) -> [u32; UNIT_AXIS_COUNT] {
        [
            self.cube_dim.x,
            self.cube_dim.y,
            self.cube_dim.z,
            self.batch.count.x,
            self.batch.count.y,
            self.batch.count.z,
        ]
    }

    /// Returns the weight of each digit in a unit's linear position.
    pub fn weights(&self) -> [i128; UNIT_AXIS_COUNT] {
        let mut weight = 1;
        self.extents().map(|extent| {
            let current = weight;
            weight *= i128::from(extent);
            current
        })
    }

    /// Returns the value of the phase word at `index`, whose type has the range `range`.
    pub fn phase_word(&self, index: usize, range: IntRange) -> HostValue {
        let span = self.phase_spans.get(index).filter(|span| span.count > 0);
        match (self.phase_words.get(index), span) {
            (Some(word), _) => HostValue::from_word(*word, range),
            (None, Some(span)) => {
                HostValue::exact(span.start).add(&HostValue::from_terms([Term {
                    axis: Axis::Phase(index),
                    stride: span.step,
                    count: span.count,
                }]))
            }
            (None, None) => HostValue::between(range),
        }
    }

    /// Returns the value of `builtin` over all units that run.
    pub fn builtin(&self, builtin: Builtin) -> HostValue {
        let (dim, count) = (self.cube_dim, self.cube_count);
        let (row, layer) = (dim.x, dim.x * dim.y);
        let (cube_row, cube_layer) = (count.x, u64::from(count.x) * u64::from(count.y));
        let exact = |value: u32| HostValue::exact(value.into());
        match builtin {
            Builtin::UnitPos | Builtin::PlanePos => {
                self.digits(&[(0, 1), (1, row.into()), (2, layer.into())])
            }
            Builtin::UnitPosX => self.digits(&[(0, 1)]),
            Builtin::UnitPosY => self.digits(&[(1, 1)]),
            Builtin::UnitPosZ => self.digits(&[(2, 1)]),
            Builtin::CubePos => {
                self.digits(&[(3, 1), (4, cube_row.into()), (5, cube_layer.into())])
            }
            Builtin::CubePosX => self.digits(&[(3, 1)]),
            Builtin::CubePosY => self.digits(&[(4, 1)]),
            Builtin::CubePosZ => self.digits(&[(5, 1)]),
            Builtin::AbsolutePos => {
                let cube = i128::from(dim.num_elems());
                self.digits(&[
                    (0, 1),
                    (1, row.into()),
                    (2, layer.into()),
                    (3, cube),
                    (4, cube * i128::from(cube_row)),
                    (5, cube * i128::from(cube_layer)),
                ])
            }
            Builtin::AbsolutePosX => self.digits(&[(0, 1), (3, dim.x.into())]),
            Builtin::AbsolutePosY => self.digits(&[(1, 1), (4, dim.y.into())]),
            Builtin::AbsolutePosZ => self.digits(&[(2, 1), (5, dim.z.into())]),
            Builtin::CubeDim => exact(dim.num_elems()),
            Builtin::CubeDimX => exact(dim.x),
            Builtin::CubeDimY => exact(dim.y),
            Builtin::CubeDimZ => exact(dim.z),
            Builtin::CubeCount => HostValue::exact(i128::from(cube_layer) * i128::from(count.z)),
            Builtin::CubeCountX => exact(count.x),
            Builtin::CubeCountY => exact(count.y),
            Builtin::CubeCountZ => exact(count.z),
            Builtin::PlaneDim
            | Builtin::CubeClusterDim
            | Builtin::CubeClusterDimX
            | Builtin::CubeClusterDimY
            | Builtin::CubeClusterDimZ => HostValue::exact(1),
            Builtin::UnitPosPlane
            | Builtin::CubePosCluster
            | Builtin::CubePosClusterX
            | Builtin::CubePosClusterY
            | Builtin::CubePosClusterZ => HostValue::exact(0),
        }
    }

    /// Returns the position of each unit among those that run.
    pub fn unit_index(&self) -> HostValue {
        let weights = self.weights();
        HostValue::from_terms((0..UNIT_AXIS_COUNT).map(|axis| self.digit(axis, weights[axis])))
    }

    /// Returns the position of each unit's cube among those that run.
    pub fn cube_index(&self) -> HostValue {
        let Dim3 { x, y, .. } = self.batch.count;
        let layer = i128::from(x) * i128::from(y);
        let strides = [(3, 1), (4, x.into()), (5, layer)];
        HostValue::from_terms(strides.map(|(axis, stride)| self.digit(axis, stride)))
    }
}

impl LaunchShape {
    /// Returns the sum of the given digits, each multiplied by the stride it is paired with. Cube
    /// digits start at the first cube of the batch.
    fn digits(&self, parts: &[(usize, i128)]) -> HostValue {
        let Dim3 { x, y, z } = self.batch.first;
        let first = [0, 0, 0, x, y, z];
        let start = parts
            .iter()
            .map(|&(axis, stride)| i128::from(first[axis]) * stride);
        let start = HostValue::exact(start.sum());
        let terms = parts.iter().map(|&(axis, stride)| self.digit(axis, stride));
        HostValue::from_terms(terms).add(&start)
    }

    fn digit(&self, axis: usize, stride: i128) -> Term {
        Term {
            axis: Axis::Unit(axis),
            stride,
            count: self.extents()[axis].into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_split_holds_every_cube_once_and_in_order() {
        for count in [(1, 1, 1), (7, 1, 1), (3, 5, 2), (2, 3, 4), (1, 1, 9)] {
            let count = Dim3::from(count);
            for max_cubes in [1, 2, 3, 6, 7, 100] {
                let boxes = CubeBox::split(count, max_cubes);
                let mut positions = Vec::new();
                for CubeBox { first, count: size } in boxes {
                    assert!(size.num_elems() <= max_cubes);
                    for index in 0..size.num_elems() {
                        let x = first.x + index % size.x;
                        let y = first.y + index / size.x % size.y;
                        let z = first.z + index / size.x / size.y;
                        positions.push(x + count.x * (y + count.y * z));
                    }
                }
                assert_eq!(positions, (0..count.num_elems()).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn a_batch_counts_from_its_first_cube() {
        let shape = LaunchShape {
            batch: CubeBox {
                first: Dim3::new_3d(0, 2, 1),
                count: Dim3::new_3d(3, 1, 1),
            },
            ..LaunchShape::new(Dim3::new_1d(4), Dim3::new_3d(3, 5, 2))
        };
        // 3 * 2 + 15 cubes come before the batch.
        let positions = shape.builtin(Builtin::AbsolutePos).range();
        assert_eq!((positions.min, positions.max), (21 * 4, 24 * 4 - 1));
        assert_eq!(shape.unit_index().range().max, 11);
        assert_eq!(shape.cube_index().range().max, 2);
    }
}
