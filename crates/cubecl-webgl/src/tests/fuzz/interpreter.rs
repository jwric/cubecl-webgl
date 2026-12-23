//! Runs a [`Program`] in plain Rust.

use std::collections::{BTreeMap, HashMap};

use itertools::Itertools;

use super::{
    launch::{Launch, Slice},
    order_finder::{Ending, Event, OrderFinder},
    program::{
        AtomicMemory, AtomicOp, AtomicStep, BinaryKind, Binding, BoundsKind, ComparisonKind,
        Condition, Expr, LANE_STEP, Owner, Partition, Place, Position, Program, SharedPlace,
        Statement, loads_from,
    },
};

/// Maximum number of statements in a launch, summed over its units.
const MAX_STATEMENTS: u64 = 4_000_000;

/// The reason why the result of a program is undefined, or why the tests can't check it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Undefined {
    /// Several units access the same word without synchronization.
    Race,
    /// An index is out of bounds, or a word of shared memory is read before it is set.
    Outside,
    /// A division by zero or by a negative number, or a shift by 32 bits or more.
    Arithmetic,
    /// The program runs too many statements or takes too many notes.
    Long,
    /// The units of a cube don't all reach the same barrier.
    Divergent,
    /// The search for the final value of a word with atomic operations gave up.
    Unjudged,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Word {
    /// A buffer and the index of a word in it.
    Buffer(usize, u32),
    /// Index of a word in the cube's shared memory.
    Shared(u32),
}

/// The contents of memory after a launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Memory {
    /// The words of every buffer for one order of the units.
    pub buffers: Vec<Vec<u32>>,
    /// The possible values of words that several units may store to, by buffer and index.
    pub open: HashMap<(usize, usize), Vec<u32>>,
    /// The final value of each word accessed with atomic operations, by buffer and index.
    pub counted: HashMap<(usize, usize), Ending>,
    /// Whether an order of the units explains what the atomic operations on shared memory returned.
    pub is_explained: bool,
}

impl Memory {
    /// Returns whether some order of the units leaves `value` in the word `at` of `buffer`.
    pub fn allows(&self, buffer: usize, at: usize, value: u32) -> bool {
        let others = self.open.get(&(buffer, at));
        let is_same = self.buffers[buffer][at] == value;
        match self.counted.get(&(buffer, at)) {
            Some(ending) => ending.allows(value),
            None => is_same || others.is_some_and(|others| others.contains(&value)),
        }
    }
}

/// A word accessed with atomic operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Counter {
    /// A buffer and the index of a word in it.
    Buffer(usize, u32),
    /// A word in the shared memory of a cube.
    Shared { cube: u32, at: u32 },
}

/// The units that accessed a word since the last barrier.
#[derive(Debug, Clone, Copy, Default)]
struct Visits {
    reader: Option<u32>,
    writer: Option<u32>,
}

/// How a unit continues after a statement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Course {
    Runs,
    Breaks,
    Continues,
    Ended,
}

#[derive(Debug, Clone)]
struct Unit {
    position: u32,
    variables: Vec<u32>,
    array: Vec<u32>,
    /// The variable of each enclosing loop, by the loop's id.
    loops: HashMap<u32, u32>,
    /// Its stores since the last barrier, in order.
    stores: Vec<(Word, u32)>,
    /// Number of notes that it has taken.
    note_count: u32,
    course: Course,
}

/// Runs a program, one cube at a time. The units of a cube run each statement together.
///
/// # Guarantees
///
/// - If CubeCL doesn't define the result of a program, it returns an [`Undefined`].
#[derive(Debug)]
pub struct Interpreter<'a> {
    program: &'a Program,
    launch: &'a Launch,
    buffers: Vec<Vec<u32>>,
    /// The cube's shared memory. A word is `None` until it is set.
    shared: Vec<Option<u32>>,
    units: Vec<Unit>,
    /// The accesses to each word since the last barrier.
    visits: HashMap<Word, Visits>,
    /// The last cube that accessed each word, and whether any cube stored to it.
    cubes: HashMap<Word, (u32, bool)>,
    /// The last value that each unit stored to a word that several units may store to, by word and
    /// unit.
    contested: HashMap<(usize, u32), BTreeMap<u32, u32>>,
    /// The notes that the units took on the GPU, or `None` if the interpreter takes them.
    noted: Option<&'a [u32]>,
    /// The atomic operations on each word. Those of the same unit are in order.
    events: BTreeMap<Counter, Vec<Event>>,
    /// The current values of the words accessed with atomic operations.
    counters: HashMap<Counter, u32>,
    /// Number of barriers so far. The end of a cube counts as one.
    epoch: u32,
    statements: u64,
    loads_in_place: bool,
    meets: bool,
}

impl<'a> Interpreter<'a> {
    /// Creates an interpreter that runs the atomic operations itself, one cube after another.
    pub fn new(program: &'a Program, launch: &'a Launch) -> Self {
        Self {
            noted: None,
            events: BTreeMap::new(),
            counters: HashMap::new(),
            epoch: 0,
            program,
            launch,
            buffers: launch.contents(),
            shared: Vec::new(),
            units: Vec::new(),
            visits: HashMap::new(),
            cubes: HashMap::new(),
            contested: HashMap::new(),
            statements: 0,
            loads_in_place: loads_from(&program.body, Binding::InPlace),
            meets: meets(&program.body),
        }
    }

    /// Creates an interpreter whose atomic operations return the values that were `noted` on the
    /// GPU.
    pub fn from_notes(program: &'a Program, launch: &'a Launch, noted: &'a [u32]) -> Self {
        Self {
            noted: Some(noted),
            ..Self::new(program, launch)
        }
    }

    /// Runs the launch and returns the contents of memory.
    pub fn interpret(mut self) -> Result<Memory, Undefined> {
        let cube_units = self.launch.cube_units();
        for cube in 0..self.launch.unit_count() / cube_units {
            self.shared = vec![None; (cube_units * self.program.shared_items) as usize];
            self.units = (0..cube_units)
                .map(|unit| Unit {
                    position: cube * cube_units + unit,
                    variables: vec![0; self.program.variable_count as usize],
                    array: vec![0; self.program.array_length as usize],
                    loops: HashMap::new(),
                    stores: Vec::new(),
                    note_count: 0,
                    course: Course::Runs,
                })
                .collect();
            let everyone: Vec<usize> = (0..cube_units as usize).collect();
            self.run(&self.program.body, &everyone)?;
            self.meet();
        }
        let endings = self.endings();
        let mut all = endings.values();
        if self.noted.is_none() && all.any(|ending| *ending == Ending::Unknown) {
            return Err(Undefined::Unjudged);
        }
        let shared = endings
            .iter()
            .filter(|(counter, _)| matches!(counter, Counter::Shared { .. }));
        let is_explained = shared
            .map(|(_, ending)| ending)
            .all(|it| *it != Ending::Never);
        let counted = endings
            .into_iter()
            .filter_map(|(counter, ending)| match counter {
                Counter::Buffer(buffer, at) => Some(((buffer, at as usize), ending)),
                Counter::Shared { .. } => None,
            });
        let counted = counted.collect();
        let contested = self.contested.into_iter();
        let open = contested.map(|((buffer, at), by_unit)| {
            let values = by_unit.into_values().collect();
            ((buffer, at as usize), values)
        });
        Ok(Memory {
            open: open.collect(),
            counted,
            is_explained,
            buffers: self.buffers,
        })
    }
}

impl Interpreter<'_> {
    /// Runs `block` on the units `active`.
    fn run(&mut self, block: &[Statement], active: &[usize]) -> Result<(), Undefined> {
        for statement in block {
            let running: Vec<usize> = active
                .iter()
                .copied()
                .filter(|unit| self.units[*unit].course == Course::Runs)
                .collect();
            if running.is_empty() {
                return Ok(());
            }
            self.statements += running.len() as u64;
            if self.statements > MAX_STATEMENTS {
                return Err(Undefined::Long);
            }
            self.step(statement, &running)?;
        }
        Ok(())
    }

    /// Returns the final value of each word accessed with atomic operations.
    fn endings(&self) -> HashMap<Counter, Ending> {
        let endings = self.events.iter().map(|(counter, events)| {
            // Shared memory is uninitialized, but the first operation on it is a store.
            let start = match counter {
                Counter::Buffer(buffer, at) => self.buffers[*buffer][*at as usize],
                Counter::Shared { .. } => 0,
            };
            let is_one_cube = events.iter().map(|event| event.cube).all_equal();
            let ending = match is_one_cube {
                // Each epoch starts with the final value of the one before it.
                true => events.chunk_by(|one, next| one.epoch == next.epoch).fold(
                    Ending::Exactly(start),
                    |ending, events| match ending {
                        Ending::Exactly(start) => OrderFinder::new(events, start).find(),
                        Ending::Never => Ending::Never,
                        Ending::OneOf(_) | Ending::Unknown => Ending::Unknown,
                    },
                ),
                false => OrderFinder::new(events, start).find(),
            };
            (*counter, ending)
        });
        endings.collect()
    }

    fn count(&mut self, unit: usize, step: &AtomicStep) -> Result<(), Undefined> {
        let position = self.units[unit].position;
        let cube = position / self.launch.cube_units();
        let index = self.number(unit, &step.index)?;
        let counter = match step.memory {
            AtomicMemory::Counters => {
                let slice = self.launch.slice(Binding::Counters);
                let at = slice.start_word + index % slice.element_count;
                Counter::Buffer(slice.buffer, at)
            }
            AtomicMemory::Shared => Counter::Shared {
                cube,
                at: index % self.program.shared_counters,
            },
        };
        let value = self.number(unit, &step.value)?;
        let compare = self.number(unit, &step.compare)?;
        let held = match (self.counters.get(&counter), counter) {
            (Some(held), _) => *held,
            (None, Counter::Buffer(buffer, at)) => self.buffers[buffer][at as usize],
            // Shared memory is uninitialized, so the first operation has to be a store.
            (None, _) if step.op == AtomicOp::Store => 0,
            (None, _) => return Err(Undefined::Outside),
        };
        self.counters
            .insert(counter, step.op.apply(held, value, compare));
        let returned = match step.is_noted {
            true => Some(self.note(unit, held)?),
            false => None,
        };
        if let (Some(variable), Some(returned)) = (step.variable, returned) {
            self.units[unit].variables[variable as usize] = returned;
        }
        self.events.entry(counter).or_default().push(Event {
            unit: position,
            cube,
            epoch: self.epoch,
            op: step.op,
            value,
            compare,
            returned,
        });
        Ok(())
    }

    /// Records what an atomic operation of `unit` returned, and returns it. This is the value noted
    /// on the GPU, or `held` if there are no such notes.
    fn note(&mut self, unit: usize, held: u32) -> Result<u32, Undefined> {
        let Unit {
            position,
            note_count,
            ..
        } = self.units[unit];
        if note_count >= self.program.notes {
            return Err(Undefined::Long);
        }
        self.units[unit].note_count += 1;
        let slice = self.launch.slice(Binding::Notes);
        let at = (slice.start_word + position * self.program.notes + note_count) as usize;
        let returned = self.noted.map_or(held, |noted| noted[at]);
        self.buffers[slice.buffer][at] = returned;
        Ok(returned)
    }

    fn step(&mut self, statement: &Statement, active: &[usize]) -> Result<(), Undefined> {
        match statement {
            Statement::Atomic(step) => {
                for unit in active {
                    self.count(*unit, step)?;
                }
            }
            Statement::Assign { variable, value } => {
                for unit in active {
                    let value = self.number(*unit, value)?;
                    self.units[*unit].variables[*variable as usize] = value;
                }
            }
            Statement::SetArray { index, value } => {
                for unit in active {
                    let index = self.number(*unit, index)? % self.program.array_length;
                    let value = self.number(*unit, value)?;
                    self.units[*unit].array[index as usize] = value;
                }
            }
            Statement::Store {
                place,
                value,
                bounds,
            } => {
                for unit in active {
                    self.store(*unit, place, value, *bounds)?;
                }
            }
            Statement::StoreRow {
                place,
                skipped,
                values,
            } => {
                for unit in active {
                    self.store_row(*unit, (place, *skipped), values)?;
                }
            }
            Statement::StoreShared { place, value } => {
                for unit in active {
                    let word = self.shared_word(*unit, place)?;
                    let value = self.number(*unit, value)?;
                    self.write(*unit, word, value)?;
                }
            }
            Statement::If {
                condition,
                then,
                otherwise,
            } => {
                let mut arms = [Vec::new(), Vec::new()];
                for unit in active {
                    let arm = usize::from(!self.holds(*unit, condition)?);
                    arms[arm].push(*unit);
                }
                if meets(then) || meets(otherwise) {
                    self.agree(&arms[0], &arms[1])?;
                }
                self.run(then, &arms[0])?;
                self.run(otherwise, &arms[1])?;
            }
            Statement::For {
                id,
                start,
                end,
                step,
                body,
            } => {
                let mut ends = HashMap::new();
                for unit in active {
                    let start = self.number(*unit, start)?;
                    ends.insert(*unit, self.number(*unit, end)?);
                    self.units[*unit].loops.insert(*id, start);
                }
                self.repeat((*id, *step), &ends, body, active)?;
            }
            Statement::While { id, end, body } => {
                // The end is evaluated in every iteration.
                for unit in active {
                    self.units[*unit].loops.insert(*id, 0);
                }
                let mut looping = active.to_vec();
                while !looping.is_empty() {
                    let mut ends = Vec::new();
                    for unit in &looping {
                        ends.push(self.units[*unit].loops[id] < self.number(*unit, end)?);
                    }
                    let (on, off): (Vec<_>, Vec<_>) =
                        looping.iter().zip(ends).partition(|(_, goes_on)| *goes_on);
                    let on: Vec<usize> = on.into_iter().map(|(unit, _)| *unit).collect();
                    let off: Vec<usize> = off.into_iter().map(|(unit, _)| *unit).collect();
                    if meets(body) {
                        self.agree(&on, &off)?;
                    }
                    looping = self.iterate((*id, 1), body, on)?;
                }
                self.leave(active);
            }
            Statement::Break => self.go(active, Course::Breaks),
            Statement::Continue => self.go(active, Course::Continues),
            Statement::Terminate => self.go(active, Course::Ended),
            Statement::Barrier => {
                let everyone = self.units.iter().enumerate();
                let running = everyone.filter(|(_, unit)| unit.course != Course::Ended);
                if running.count() != active.len() {
                    return Err(Undefined::Divergent);
                }
                self.meet();
            }
        }
        Ok(())
    }

    /// Runs `body` while the variable of the loop `id` is below the end for each unit.
    fn repeat(
        &mut self,
        (id, step): (u32, u32),
        ends: &HashMap<usize, u32>,
        body: &[Statement],
        active: &[usize],
    ) -> Result<(), Undefined> {
        let mut looping = active.to_vec();
        while !looping.is_empty() {
            let (on, off): (Vec<usize>, Vec<usize>) = looping
                .into_iter()
                .partition(|unit| self.units[*unit].loops[&id] < ends[unit]);
            if meets(body) {
                self.agree(&on, &off)?;
            }
            looping = self.iterate((id, step), body, on)?;
        }
        self.leave(active);
        Ok(())
    }

    /// Runs `body` once on the units `on`, and returns those that continue with the next iteration.
    fn iterate(
        &mut self,
        (id, step): (u32, u32),
        body: &[Statement],
        on: Vec<usize>,
    ) -> Result<Vec<usize>, Undefined> {
        self.run(body, &on)?;
        let mut looping = Vec::new();
        for unit in on {
            let state = &mut self.units[unit];
            if state.course == Course::Continues {
                state.course = Course::Runs;
            }
            if state.course == Course::Runs {
                let variable = state.loops.get_mut(&id).expect("the loop should be open");
                *variable = variable.wrapping_add(step);
                looping.push(unit);
            }
        }
        Ok(looping)
    }

    /// Ends a loop for the units `active`.
    fn leave(&mut self, active: &[usize]) {
        for unit in active {
            let state = &mut self.units[*unit];
            if state.course == Course::Breaks {
                state.course = Course::Runs;
            }
        }
    }

    fn go(&mut self, active: &[usize], course: Course) {
        active
            .iter()
            .for_each(|unit| self.units[*unit].course = course);
    }

    /// Checks that the units take the same path, which they have to if there are barriers on it.
    fn agree(&self, on: &[usize], off: &[usize]) -> Result<(), Undefined> {
        match on.is_empty() || off.is_empty() {
            true => Ok(()),
            false => Err(Undefined::Divergent),
        }
    }

    /// Writes the stores of the units to memory, one unit after another.
    fn meet(&mut self) {
        for unit in 0..self.units.len() {
            for (word, value) in core::mem::take(&mut self.units[unit].stores) {
                match word {
                    Word::Buffer(buffer, at) => self.buffers[buffer][at as usize] = value,
                    Word::Shared(at) => self.shared[at as usize] = Some(value),
                }
            }
        }
        self.visits.clear();
        self.epoch += 1;
    }

    fn store(
        &mut self,
        unit: usize,
        place: &Place,
        value: &Expr,
        bounds: BoundsKind,
    ) -> Result<(), Undefined> {
        let (binding, element) = self.element(unit, place)?;
        let slice = *self.launch.slice(binding);
        let value = self.number(unit, value)?;
        let element = match bounds {
            BoundsKind::Skipped if element >= slice.element_count => return Ok(()),
            BoundsKind::Clamped => element.min(slice.element_count - 1),
            _ => self.inside(element, binding)?,
        };
        self.store_lanes(unit, &slice, element, value)
    }

    /// Stores `values` to consecutive elements, starting `skipped` elements after `place`. Those
    /// past the end are left out.
    fn store_row(
        &mut self,
        unit: usize,
        (place, skipped): (&Place, u32),
        values: &[Expr],
    ) -> Result<(), Undefined> {
        let (binding, first) = self.element(unit, place)?;
        let slice = *self.launch.slice(binding);
        for (at, value) in (skipped..).zip(values) {
            let value = self.number(unit, value)?;
            let element = first.wrapping_add(at);
            if element < slice.element_count {
                self.store_lanes(unit, &slice, element, value)?;
            }
        }
        Ok(())
    }

    fn store_lanes(
        &mut self,
        unit: usize,
        slice: &Slice,
        element: u32,
        value: u32,
    ) -> Result<(), Undefined> {
        for lane in 0..slice.lanes {
            let word = Word::Buffer(
                slice.buffer,
                slice.start_word + element * slice.lanes + lane,
            );
            let value = value.wrapping_add(lane.wrapping_mul(LANE_STEP));
            self.write(unit, word, value)?;
        }
        Ok(())
    }

    fn inside(&self, element: u32, binding: Binding) -> Result<u32, Undefined> {
        match element < self.launch.slice(binding).element_count {
            true => Ok(element),
            false => Err(Undefined::Outside),
        }
    }

    fn write(&mut self, unit: usize, word: Word, value: u32) -> Result<(), Undefined> {
        // Without barriers, several units may store to a word that is never loaded, in any order.
        let is_contested = self.is_output_only(word) && !self.meets;
        let position = self.units[unit].position;
        let visits = self.visits.entry(word).or_default();
        let is_alone = |other: Option<u32>| other.is_none_or(|other| other == position);
        if !is_contested && !(is_alone(visits.writer) && is_alone(visits.reader)) {
            return Err(Undefined::Race);
        }
        visits.writer = Some(position);
        match word {
            Word::Buffer(buffer, at) if is_contested => {
                let by_unit = self.contested.entry((buffer, at)).or_default();
                by_unit.insert(position, value);
            }
            _ => self.visit_cube(word, position, true)?,
        }
        self.units[unit].stores.push((word, value));
        Ok(())
    }

    fn read(&mut self, unit: usize, word: Word) -> Result<u32, Undefined> {
        let position = self.units[unit].position;
        let visits = self.visits.entry(word).or_default();
        if visits.writer.is_some_and(|writer| writer != position) {
            return Err(Undefined::Race);
        }
        visits.reader = match visits.reader {
            // With several readers, none of them may write.
            Some(reader) if reader != position => Some(u32::MAX),
            _ => Some(position),
        };
        self.visit_cube(word, position, false)?;
        let own = self.units[unit].stores.iter().rev();
        let held = own.clone().find(|(stored, _)| *stored == word);
        match (held, word) {
            (Some((_, value)), _) => Ok(*value),
            (None, Word::Buffer(buffer, at)) => Ok(self.buffers[buffer][at as usize]),
            (None, Word::Shared(at)) => self.shared[at as usize].ok_or(Undefined::Outside),
        }
    }

    /// Records that a unit accessed `word`. Cubes may only share a word that none of them stores
    /// to.
    fn visit_cube(&mut self, word: Word, unit: u32, is_store: bool) -> Result<(), Undefined> {
        if matches!(word, Word::Shared(_)) {
            return Ok(());
        }
        let cube = unit / self.launch.cube_units();
        let (visitor, is_stored) = self.cubes.entry(word).or_insert((cube, false));
        if *visitor != cube && (is_store || *is_stored) {
            return Err(Undefined::Race);
        }
        *is_stored |= is_store;
        *visitor = cube;
        Ok(())
    }

    /// Returns whether `word` is in a buffer, but in no binding that the program loads from.
    fn is_output_only(&self, word: Word) -> bool {
        let Word::Buffer(buffer, at) = word else {
            return false;
        };
        let holds = |binding: Binding| {
            let slice = self.launch.slice(binding);
            slice.buffer == buffer && (slice.start_word..slice.end_word()).contains(&at)
        };
        let in_place = holds(Binding::InPlace) && self.loads_in_place;
        !in_place && !holds(Binding::Input) && !holds(Binding::Table)
    }

    fn number(&mut self, unit: usize, expr: &Expr) -> Result<u32, Undefined> {
        Ok(match expr {
            Expr::Constant(number) => *number,
            Expr::Scalar => self.launch.scalar,
            Expr::Length(binding) => self.launch.slice(*binding).element_count,
            Expr::CubeDim => self.launch.cube_units(),
            Expr::Position(position) => self.position(self.units[unit].position, *position),
            Expr::Loop(id) => *self.units[unit].loops.get(id).ok_or(Undefined::Outside)?,
            Expr::Variable(variable) => self.units[unit].variables[*variable as usize],
            Expr::Array(index) => {
                let index = self.number(unit, index)? % self.program.array_length;
                self.units[unit].array[index as usize]
            }
            Expr::Load { place, lane } => {
                let (binding, element) = self.element(unit, place)?;
                let element = self.inside(element, binding)?;
                self.lane(unit, binding, element, *lane)?
            }
            Expr::Shared(place) => {
                let word = self.shared_word(unit, place)?;
                self.read(unit, word)?
            }
            Expr::Binary(kind, a, b) => {
                let (a, b) = (self.number(unit, a)?, self.number(unit, b)?);
                combined(*kind, a, b)?
            }
            Expr::Select(condition, a, b) => {
                let holds = self.holds(unit, condition)?;
                let (a, b) = (self.number(unit, a)?, self.number(unit, b)?);
                match holds {
                    true => a,
                    false => b,
                }
            }
        })
    }

    fn holds(&mut self, unit: usize, condition: &Condition) -> Result<bool, Undefined> {
        Ok(match condition {
            Condition::Compare(kind, a, b) => {
                let (a, b) = (self.number(unit, a)?, self.number(unit, b)?);
                match kind {
                    ComparisonKind::Less => a < b,
                    ComparisonKind::LessEqual => a <= b,
                    ComparisonKind::Greater => a > b,
                    ComparisonKind::GreaterEqual => a >= b,
                    ComparisonKind::Equal => a == b,
                    ComparisonKind::NotEqual => a != b,
                    ComparisonKind::SignedLess => (a as i32) < b as i32,
                    ComparisonKind::SignedGreaterEqual => a as i32 >= b as i32,
                }
            }
            Condition::And(a, b) => self.holds(unit, a)? & self.holds(unit, b)?,
            Condition::Or(a, b) => self.holds(unit, a)? | self.holds(unit, b)?,
            Condition::Not(a) => !self.holds(unit, a)?,
        })
    }

    fn position(&self, unit: u32, position: Position) -> u32 {
        let [dim_x, dim_y, _] = self.launch.cube_dim;
        let [count_x, count_y, _] = self.launch.cube_count;
        let cube_units = self.launch.cube_units();
        let (cube, in_cube) = (unit / cube_units, unit % cube_units);
        let (unit_x, unit_y) = (in_cube % dim_x, in_cube / dim_x % dim_y);
        let (cube_x, cube_y) = (cube % count_x, cube / count_x % count_y);
        match position {
            Position::Absolute => unit,
            Position::AbsoluteX => cube_x * dim_x + unit_x,
            Position::AbsoluteY => cube_y * dim_y + unit_y,
            Position::Unit => in_cube,
            Position::UnitX => unit_x,
            Position::UnitY => unit_y,
            Position::Cube => cube,
            Position::CubeX => cube_x,
            Position::CubeY => cube_y,
        }
    }

    /// Returns the binding and the index of the element at `place`, which may be out of bounds.
    fn element(&mut self, unit: usize, place: &Place) -> Result<(Binding, u32), Undefined> {
        match place {
            Place::Owned {
                binding,
                partition,
                owner,
                item,
                ..
            } => {
                let item = self.number(unit, item)?;
                if item >= self.program.items {
                    return Err(Undefined::Race);
                }
                let me = self.units[unit].position;
                let cube_units = self.launch.cube_units();
                let owner = match owner {
                    Owner::Me | Owner::MeFromParts => me,
                    Owner::Neighbour(place) => {
                        let place = self.number(unit, place)? % cube_units;
                        me / cube_units * cube_units + place
                    }
                };
                let owner = match partition {
                    Partition::Permuted => self.lane(unit, Binding::Table, owner, 0)?,
                    Partition::Rows { width } => {
                        let ([x, y, z], [_, rows, _]) = grid_place(self.launch, owner);
                        if x >= *width {
                            return Err(Undefined::Race);
                        }
                        x + width * (y + rows * z)
                    }
                    Partition::Columns => {
                        let ([x, y, z], [_, rows, layers]) = grid_place(self.launch, owner);
                        z + layers * (y + rows * x)
                    }
                    _ => owner,
                };
                let units = self.launch.unit_count();
                let element = partition_element(*partition, owner, (units, self.program.items));
                Ok((*binding, element + item * item_step(*partition, units)))
            }
            Place::Wrapped { binding, index } => {
                let count = self.launch.slice(*binding).element_count;
                Ok((*binding, self.number(unit, index)? % count))
            }
            Place::Clamped { binding, index } => {
                let last = self.launch.slice(*binding).element_count - 1;
                Ok((*binding, self.number(unit, index)?.min(last)))
            }
        }
    }

    fn shared_word(&mut self, unit: usize, place: &SharedPlace) -> Result<Word, Undefined> {
        let units = self.launch.cube_units();
        let items = self.program.shared_items;
        let at = match place {
            SharedPlace::Owned { partition, item } => {
                let item = self.number(unit, item)?;
                if item >= items {
                    return Err(Undefined::Race);
                }
                let owner = self.units[unit].position % units;
                partition_element(*partition, owner, (units, items))
                    + item * item_step(*partition, units)
            }
            SharedPlace::Wrapped(index) => self.number(unit, index)? % (units * items),
        };
        Ok(Word::Shared(at))
    }

    fn lane(
        &mut self,
        unit: usize,
        binding: Binding,
        element: u32,
        lane: u32,
    ) -> Result<u32, Undefined> {
        let slice = *self.launch.slice(binding);
        let at = slice.start_word + element * slice.lanes + lane % slice.lanes;
        self.read(unit, Word::Buffer(slice.buffer, at))
    }
}

/// Returns the position of the unit `number` along each axis, and the number of units along each.
fn grid_place(launch: &Launch, number: u32) -> ([u32; 3], [u32; 3]) {
    let cube_units = launch.cube_units();
    let mut left = [number % cube_units, number / cube_units];
    let mut place = [0; 3];
    let mut extents = [0; 3];
    for axis in 0..3 {
        let (dim, count) = (launch.cube_dim[axis], launch.cube_count[axis]);
        place[axis] = left[1] % count * dim + left[0] % dim;
        extents[axis] = count * dim;
        left = [left[0] / dim, left[1] / count];
    }
    (place, extents)
}

/// Returns the first element of `unit`, one of `units` with `items` elements each.
fn partition_element(partition: Partition, unit: u32, (units, items): (u32, u32)) -> u32 {
    match partition {
        Partition::Block | Partition::Permuted | Partition::Rows { .. } => unit * items,
        Partition::Interleaved | Partition::Columns => unit,
        Partition::Reversed => (units - 1 - unit) * items,
    }
}

/// Returns the distance between consecutive elements of the same unit.
fn item_step(partition: Partition, units: u32) -> u32 {
    match partition {
        Partition::Interleaved | Partition::Columns => units,
        _ => 1,
    }
}

fn combined(kind: BinaryKind, a: u32, b: u32) -> Result<u32, Undefined> {
    let (signed_a, signed_b) = (a as i32, b as i32);
    let is_defined = match kind {
        BinaryKind::Div | BinaryKind::Rem => b != 0,
        BinaryKind::SignedDiv | BinaryKind::SignedRem => signed_b > 0,
        BinaryKind::ShiftLeft | BinaryKind::ShiftRight => b < u32::BITS,
        _ => true,
    };
    if !is_defined {
        return Err(Undefined::Arithmetic);
    }
    Ok(match kind {
        BinaryKind::Add => a.wrapping_add(b),
        BinaryKind::Sub => a.wrapping_sub(b),
        BinaryKind::Mul => a.wrapping_mul(b),
        BinaryKind::Div => a / b,
        BinaryKind::Rem => a % b,
        BinaryKind::Min => a.min(b),
        BinaryKind::Max => a.max(b),
        BinaryKind::And => a & b,
        BinaryKind::Or => a | b,
        BinaryKind::Xor => a ^ b,
        BinaryKind::ShiftLeft => a << b,
        BinaryKind::ShiftRight => a >> b,
        BinaryKind::SignedMin => signed_a.min(signed_b) as u32,
        BinaryKind::SignedMax => signed_a.max(signed_b) as u32,
        BinaryKind::SignedDiv => (signed_a / signed_b) as u32,
        BinaryKind::SignedRem => (signed_a % signed_b) as u32,
    })
}

/// Returns whether `block` contains a barrier.
pub fn meets(block: &[Statement]) -> bool {
    block.iter().any(|statement| match statement {
        Statement::Barrier => true,
        Statement::If {
            then, otherwise, ..
        } => meets(then) || meets(otherwise),
        Statement::For { body, .. } | Statement::While { body, .. } => meets(body),
        _ => false,
    })
}
