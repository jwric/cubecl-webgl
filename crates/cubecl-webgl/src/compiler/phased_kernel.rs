//! A kernel split into the pieces that run between its barriers and atomic operations.

use core::fmt;

use cubecl_ir::settings::Dim3;
use cubecl_server::kernel::BufferIOAttr;
use itertools::Itertools;

use super::{AtomicStep, GlslKernel};
use crate::host::{HostFormula, IntRange, LaunchShape, PhaseSpan};

/// Upper bound on the bindings that hold saved unit state. A pass renders to all of them at once.
const MAX_STATE_PLANES: u32 = 4;
/// Upper bound on the bindings that a split adds to those of the kernel: shared memory, large unit
/// variables, atomic requests and saved unit state.
pub const MAX_ADDED_BINDING_COUNT: usize = 3 + MAX_STATE_PLANES as usize;
/// Upper bound on the steps followed to find the first pieces of a launch.
const MAX_FIRST_STEPS: u32 = 512;
const TEXEL_WORDS: u32 = 4;

/// A compiled kernel. It has several pieces if it was split. All units of a cube finish one piece
/// before the next starts.
#[derive(Debug, Clone)]
pub struct PhasedKernel {
    /// Name of the kernel.
    pub name: String,
    /// Units of a cube along each axis.
    pub cube_dim: Dim3,
    /// Visibility of each binding, by position.
    pub io: Vec<BufferIOAttr>,
    /// Whether the kernel reads the info of the launch.
    pub reads_info: bool,
    /// Index of the info word where the dynamic metadata starts.
    pub dynamic_meta_word: usize,
    /// Size of the memory shared by the units of a cube.
    pub shared_bytes: usize,
    /// Pieces of the kernel. Their bindings are those of the kernel, followed by the ones the split
    /// needs: shared memory, large unit variables, atomic requests and saved unit state, in this
    /// order.
    pub pieces: Vec<GlslKernel>,
    /// How the pieces run, or `None` if the kernel wasn't split.
    pub phases: Option<Phases>,
}

impl PhasedKernel {
    /// Clears the parts of `shape` that the host doesn't read, if the kernel wasn't split.
    pub fn narrowed(&self, shape: &LaunchShape) -> LaunchShape {
        match self.phases {
            None => self.pieces[0].host.narrowed(shape),
            Some(_) => shape.clone(),
        }
    }
}

/// Execution plan for the pieces of a kernel.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Phases {
    /// Steps to run, in order.
    pub steps: Vec<Step>,
    /// Layout of the state that units save between pieces.
    pub state: StateLayout,
    /// Shared memory per cube, rounded up to whole texels.
    pub shared_words: u32,
    /// Memory per unit for variables that are too large for shader variables, rounded up to whole
    /// texels.
    pub unit_words: u32,
    /// Size of a unit's atomic request, rounded up to whole texels.
    pub request_words: u32,
    /// Number of words the host sets before each phase.
    pub phase_word_count: usize,
}

impl Phases {
    /// Returns the binding of the atomic requests, for a kernel with `own_count` bindings.
    pub fn request_binding(&self, own_count: usize) -> usize {
        let before = [self.shared_words, self.unit_words];
        own_count + before.iter().filter(|words| **words > 0).count()
    }

    /// Returns the values each phase word can take in a launch of `shape`.
    pub fn to_spans(&self, shape: &LaunchShape) -> Vec<PhaseSpan> {
        let mut shape = LaunchShape {
            phase_words: Vec::new(),
            phase_spans: vec![PhaseSpan::default(); self.phase_word_count],
            ..shape.clone()
        };
        fill_spans(&self.steps, &mut shape);
        shape.phase_spans
    }

    /// Returns the first pieces that a launch of `shape` runs, with the phase words of each. A loop
    /// whose end depends on the units is assumed to run once.
    pub fn to_first_runs(&self, shape: &LaunchShape) -> Vec<(usize, LaunchShape)> {
        let mut walk = FirstRuns {
            runs: Vec::new(),
            shape: shape.clone(),
            left_count: MAX_FIRST_STEPS,
        };
        walk.follow(&self.steps);
        walk.runs
    }
}

/// State of [`Phases::to_first_runs`].
struct FirstRuns {
    /// Pieces found so far, with the shape each one runs with.
    runs: Vec<(usize, LaunchShape)>,
    /// Shape of the launch, with the current phase words.
    shape: LaunchShape,
    /// Number of steps left to follow.
    left_count: u32,
}

impl FirstRuns {
    fn follow(&mut self, steps: &[Step]) {
        for step in steps {
            if !self.is_going_on() {
                return;
            }
            self.follow_step(step);
        }
    }

    fn follow_step(&mut self, step: &Step) {
        match step {
            Step::Run(piece) => self.runs.push((*piece, self.shape.clone())),
            Step::Atomic(_) => {}
            Step::Set(updates) => PhaseUpdate::set_all(updates, &mut self.shape),
            Step::Counted(counted) => {
                let mut values = counted.to_values(&self.shape);
                while let Some(value) = values.next().filter(|_| self.is_going_on()) {
                    self.shape.phase_words[counted.phase_word] = value;
                    self.follow(&counted.steps);
                }
            }
            Step::While(repeated) => {
                let runs = HostCondition::all_hold(&repeated.conditions, &self.shape);
                self.follow(if runs { &repeated.steps } else { &[] });
            }
            Step::Loop(repeated) => {
                let runs = HostCondition::all_hold(&repeated.conditions, &self.shape);
                self.follow(if runs { &repeated.before } else { &[] });
                let word = repeated.phase_word;
                while runs && self.shape.phase_words[word] != 0 && self.is_going_on() {
                    self.follow(&repeated.after);
                    self.follow(&repeated.before);
                }
            }
        }
    }

    /// Counts a step and returns whether to continue.
    fn is_going_on(&mut self) -> bool {
        self.left_count = self.left_count.saturating_sub(1);
        self.left_count > 0
    }
}

/// Fills in the spans of the loop variables in `steps`, outer loops first.
fn fill_spans(steps: &[Step], shape: &mut LaunchShape) {
    for step in steps {
        match step {
            // A word assigned by `Set` can have any value of its type.
            Step::Run(_) | Step::Atomic(_) | Step::Set(_) => {}
            Step::Counted(counted) => {
                shape.phase_spans[counted.phase_word] = counted.to_span(shape);
                fill_spans(&counted.steps, shape);
            }
            Step::While(repeated) => fill_spans(&repeated.steps, shape),
            Step::Loop(repeated) => {
                fill_spans(&repeated.before, shape);
                fill_spans(&repeated.after, shape);
            }
        }
    }
}

/// A step the host runs.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Step {
    /// Runs the piece at this position on every unit.
    Run(usize),
    /// Performs an atomic operation for every unit that requested it.
    Atomic(AtomicStep),
    /// A loop whose iteration count the host computes.
    Counted(CountedSteps),
    /// A loop that runs while at least one unit continues.
    While(WhileSteps),
    /// Assigns phase words. Every value is computed before any word changes.
    Set(Vec<PhaseUpdate>),
    /// A loop whose condition is the same for every unit, so that the host evaluates it.
    Loop(LoopSteps),
}

/// An assignment to a phase word.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PhaseUpdate {
    /// Index of the word.
    pub phase_word: usize,
    /// New value, computed from the phase words that the previous piece ran with.
    pub value: HostFormula,
}

impl PhaseUpdate {
    /// Applies `updates` to `shape`. Every value is computed before any word changes.
    pub fn set_all(updates: &[Self], shape: &mut LaunchShape) {
        let values = updates.iter().map(|update| update.value.evaluate(shape));
        let values: Vec<i128> = values.collect();
        for (update, value) in updates.iter().zip(values) {
            shape.phase_words[update.phase_word] = value as u32;
        }
    }
}

/// A loop that ends when a phase word is zero after the steps in `before`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LoopSteps {
    /// Steps that run before the word is tested.
    pub before: Vec<Step>,
    /// Index of the word.
    pub phase_word: usize,
    /// Conditions under which units reach the loop.
    pub conditions: Vec<HostCondition>,
    /// Steps that run after the test, if the word isn't zero.
    pub after: Vec<Step>,
}

/// A loop over a variable from `start` up to but not including `end`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CountedSteps {
    /// Phase word that holds the variable.
    pub phase_word: usize,
    /// Range of the variable's type.
    pub range: IntRange,
    /// First value of the variable.
    pub start: HostFormula,
    /// Exclusive upper bound of the variable.
    pub end: HostFormula,
    /// Increment per iteration.
    pub step: HostFormula,
    /// Conditions under which units reach the loop.
    pub conditions: Vec<HostCondition>,
    /// Body of the loop.
    pub steps: Vec<Step>,
}

impl CountedSteps {
    /// Returns the values the variable takes in a launch of `shape`. There are none if no unit
    /// reaches the loop.
    pub fn to_values(&self, shape: &LaunchShape) -> impl Iterator<Item = u32> + use<> {
        let bounds = [&self.start, &self.end, &self.step];
        let [start, end, step] = bounds.map(|bound| bound.evaluate(shape));
        let range = self.range;
        let first = HostCondition::all_hold(&self.conditions, shape).then_some(start);
        let next = move |value: &i128| Some(range.wrapped(value + step));
        let values = core::iter::successors(first, next);
        values
            .take_while(move |value| *value < end)
            .map(|value| value as u32)
    }

    /// Returns a span that contains every value of the variable in a launch of `shape`. If the
    /// start or the step isn't a single number, the span has a step of 1 from the smallest start.
    fn to_span(&self, shape: &LaunchShape) -> PhaseSpan {
        let [start, end, step] = [&self.start, &self.end, &self.step].map(|it| it.range(shape));
        let is_exact = start.min == start.max && step.min == step.max && step.min > 0;
        let step = if is_exact { step.min } else { 1 };
        let reach = (end.max - start.min).max(0);
        PhaseSpan {
            start: start.min,
            step,
            count: reach.div_euclid(step) + i128::from(reach % step != 0),
        }
    }
}

/// A loop that runs while a word in the state of some unit is not zero.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct WhileSteps {
    /// Index of the word in the unit's state.
    pub state_word: u32,
    /// Conditions under which units reach the loop.
    pub conditions: Vec<HostCondition>,
    /// Body of the loop.
    pub steps: Vec<Step>,
}

/// The condition `low + margin < high`, which has the same value on every unit.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HostCondition {
    /// Left side.
    pub low: HostFormula,
    /// Number added to the left side.
    pub margin: i128,
    /// Right side.
    pub high: HostFormula,
}

impl HostCondition {
    /// Returns the condition that the phase word at `index` is not zero if `holds`, or that it is
    /// zero otherwise.
    pub fn from_phase_word(index: usize, holds: bool) -> Self {
        let word = HostFormula::from_phase_word(index, IntRange::TRUTH);
        let (low, high) = match holds {
            true => (HostFormula::from_number(0), word),
            false => (word, HostFormula::from_number(1)),
        };
        Self {
            low,
            margin: 0,
            high,
        }
    }

    /// Returns whether all of `conditions` hold in a launch of `shape`.
    pub fn all_hold(conditions: &[Self], shape: &LaunchShape) -> bool {
        conditions.iter().all(|condition| condition.holds(shape))
    }

    /// Returns whether the condition holds in a launch of `shape`.
    pub fn holds(&self, shape: &LaunchShape) -> bool {
        self.low.evaluate(shape) + self.margin < self.high.evaluate(shape)
    }
}

/// Layout of the state a unit saves between pieces. The words are spread over several bindings, so
/// that one pass can write more of them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct StateLayout {
    /// Number of words per unit.
    pub word_count: u32,
}

/// Location of a word of a unit's state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StatePlace {
    /// Index of the binding, among those that hold state.
    pub plane: u32,
    /// First word of the texel, relative to the unit's first word in the binding.
    pub texel_word: u32,
    /// Lane of the word in the texel.
    pub lane: u32,
}

impl StateLayout {
    /// Returns the number of bindings that hold the state.
    pub fn plane_count(&self) -> u32 {
        self.word_count.div_ceil(TEXEL_WORDS).min(MAX_STATE_PLANES)
    }

    /// Returns the number of words each unit takes in each binding, a multiple of four.
    pub fn stride_words(&self) -> u32 {
        let texels = self.word_count.div_ceil(TEXEL_WORDS);
        texels.div_ceil(self.plane_count().max(1)) * TEXEL_WORDS
    }

    /// Returns the location of the word at this index.
    pub fn place(&self, word: u32) -> StatePlace {
        let texel = word / TEXEL_WORDS;
        StatePlace {
            plane: texel % self.plane_count(),
            texel_word: texel / self.plane_count() * TEXEL_WORDS,
            lane: word % TEXEL_WORDS,
        }
    }
}

impl fmt::Display for PhasedKernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.pieces.iter().join("\n"))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::host::{HostExpr, HostNode};

    #[test]
    fn every_word_a_unit_keeps_has_a_place_of_its_own() {
        for word_count in 1..70 {
            let layout = StateLayout { word_count };
            let places = (0..word_count).map(|word| {
                let place = layout.place(word);
                assert!(place.plane < layout.plane_count());
                assert!(place.texel_word < layout.stride_words());
                (place.plane, place.texel_word, place.lane)
            });
            assert_eq!(places.collect::<BTreeSet<_>>().len(), word_count as usize);
        }
    }

    #[test]
    fn a_phase_word_steps_from_the_loops_start_to_its_end() {
        let number = |number: i128| {
            let node = HostNode::Constant(number);
            let range = IntRange::U32;
            let formula = HostFormula::try_from_exprs(&[HostExpr { node, range }], 0);
            formula.expect("the host should know a constant")
        };
        let phases = Phases {
            steps: vec![Step::Counted(CountedSteps {
                phase_word: 0,
                range: IntRange::U32,
                start: number(2),
                end: number(9),
                step: number(3),
                conditions: Vec::new(),
                steps: vec![Step::Run(0)],
            })],
            state: StateLayout::default(),
            shared_words: 0,
            unit_words: 0,
            request_words: 0,
            phase_word_count: 1,
        };
        let shape = LaunchShape::new(Dim3::new_1d(1), Dim3::new_1d(1));
        let span = phases.to_spans(&shape)[0];
        assert_eq!((span.start, span.step, span.count), (2, 3, 3));
    }

    #[test]
    fn words_are_set_from_what_all_of_them_were() {
        let word = |index| HostFormula::from_phase_word(index, IntRange::U32);
        let updates = [(0, word(1)), (1, word(0))];
        let updates = updates.map(|(phase_word, value)| PhaseUpdate { phase_word, value });
        let mut shape = LaunchShape {
            phase_words: vec![4, 9],
            ..LaunchShape::new(Dim3::new_1d(1), Dim3::new_1d(1))
        };
        PhaseUpdate::set_all(&updates, &mut shape);
        assert_eq!(shape.phase_words, [9, 4]);
    }

    /// Returns a kernel that sets word 0 to `start`, then runs its piece and subtracts `step` until
    /// the word is zero.
    fn counting_down(start: u32, step: u32) -> Phases {
        let exprs = [
            HostNode::PhaseWord(0),
            HostNode::Constant(step.into()),
            HostNode::Sub(0, 1),
        ];
        let range = IntRange::U32;
        let less = exprs.map(|node| HostExpr { node, range });
        let less = HostFormula::try_from_exprs(&less, 2).expect("the host should know it");
        let set = |value| {
            Step::Set(vec![PhaseUpdate {
                phase_word: 0,
                value,
            }])
        };
        Phases {
            steps: vec![
                set(HostFormula::from_number(start.into())),
                Step::Loop(LoopSteps {
                    before: Vec::new(),
                    phase_word: 0,
                    conditions: Vec::new(),
                    after: vec![Step::Run(0), set(less)],
                }),
            ],
            state: StateLayout::default(),
            shared_words: 0,
            unit_words: 0,
            request_words: 0,
            phase_word_count: 1,
        }
    }

    #[test]
    fn a_launch_begins_with_the_pieces_its_loops_run() {
        let shape = LaunchShape {
            phase_words: vec![0],
            ..LaunchShape::new(Dim3::new_1d(1), Dim3::new_1d(1))
        };
        let words = |phases: Phases| {
            let runs = phases.to_first_runs(&shape).into_iter();
            runs.map(|(_, shape)| shape.phase_words[0])
                .collect::<Vec<_>>()
        };
        assert_eq!(words(counting_down(6, 2)), [6, 4, 2]);
        // A loop that never ends is only followed up to the limit.
        assert!(words(counting_down(1, 0)).len() < MAX_FIRST_STEPS as usize);
    }

    #[test]
    fn a_few_words_take_one_texel_of_each_binding() {
        let layout = StateLayout { word_count: 13 };
        assert_eq!((layout.plane_count(), layout.stride_words()), (4, 4));
    }
}
