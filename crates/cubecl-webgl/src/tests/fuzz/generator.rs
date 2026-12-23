//! Generates random kernels and launches.

use super::{
    launch::{Launch, Slice},
    program::{
        AtomicMemory, AtomicOp, AtomicStep, BinaryKind, Binding, BoundsKind, ComparisonKind,
        Condition, Expr, Owner, Partition, Place, Position, Program, SharedPlace, Statement,
        loads_from,
    },
    random::Random,
};

const COMPARISONS: [ComparisonKind; 8] = [
    ComparisonKind::Less,
    ComparisonKind::LessEqual,
    ComparisonKind::Greater,
    ComparisonKind::GreaterEqual,
    ComparisonKind::Equal,
    ComparisonKind::NotEqual,
    ComparisonKind::SignedLess,
    ComparisonKind::SignedGreaterEqual,
];
const POSITIONS: [Position; 9] = [
    Position::Absolute,
    Position::AbsoluteX,
    Position::AbsoluteY,
    Position::Unit,
    Position::UnitX,
    Position::UnitY,
    Position::Cube,
    Position::CubeX,
    Position::CubeY,
];
const CUBE_POSITIONS: [Position; 3] = [Position::Cube, Position::CubeX, Position::CubeY];
const PARTITIONS: [Partition; 5] = [
    Partition::Block,
    Partition::Interleaved,
    Partition::Reversed,
    Partition::Permuted,
    Partition::Columns,
];

/// Groups of operations whose order doesn't affect the final value of a word.
const FAMILIES: [&[AtomicOp]; 6] = [
    &[AtomicOp::Add, AtomicOp::Sub],
    &[AtomicOp::Min],
    &[AtomicOp::Max],
    &[AtomicOp::And],
    &[AtomicOp::Or],
    &[AtomicOp::Xor],
];
/// The operations that return a value.
const RETURNING: [AtomicOp; 10] = [
    AtomicOp::Load,
    AtomicOp::Exchange,
    AtomicOp::CompareExchange,
    AtomicOp::Add,
    AtomicOp::Sub,
    AtomicOp::Min,
    AtomicOp::Max,
    AtomicOp::And,
    AtomicOp::Or,
    AtomicOp::Xor,
];

/// One in this many programs with barriers has units replace their values with those of others.
const PROGRAMS_PER_TURN: u64 = 2;

/// One in this many programs with barriers has control flow that depends on a number which changes
/// between barriers.
const PROGRAMS_PER_COUNT: u64 = 2;

/// One in this many programs with [`Features::spans`] has a loop that is far longer for a few
/// units.
const PROGRAMS_PER_SPAN: u64 = 3;

/// One in this many programs with [`Features::rows`] stores to consecutive elements.
const PROGRAMS_PER_ROW: u64 = 3;

/// What a program may use besides plain loads and stores.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Features {
    /// Barriers and shared memory.
    pub barriers: bool,
    pub atomics: bool,
    /// In some programs, loops that are far longer for a few units than for the others.
    pub spans: bool,
    /// In some programs, stores to consecutive elements.
    pub rows: bool,
}

/// Words that are only accessed with certain atomic operations, so that a test can check them.
#[derive(Debug, Clone, PartialEq, Eq)]
struct CounterRegion {
    memory: AtomicMemory,
    /// Index of the first word.
    start: u32,
    word_count: u32,
    ops: Vec<AtomicOp>,
    /// Whether units record what the operations return. `None` if it varies.
    notes: Option<bool>,
    /// How many consecutive units share each word, or `None` if any unit may access any word.
    sharing_count: Option<u32>,
}

/// A program and one launch of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Case {
    pub program: Program,
    pub launch: Launch,
}

/// What units may access until the next barrier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Access {
    /// Whether units may load any in-place element of their cube. If so, none may store to them.
    reads_neighbours: bool,
    /// Whether units may load any element of the shared memory. If so, none may store to it.
    reads_shared: bool,
}

/// The variables of a part of a program whose control flow depends on a number that it changes.
#[derive(Debug, Clone, Copy)]
struct Kept {
    /// The variable that holds the number.
    number: u32,
    /// The variable that holds the value each unit passes on.
    held: u32,
    /// Whether the number is only computed from values that the host knows.
    is_known: bool,
}

#[derive(Debug, Clone, Copy)]
struct OpenLoop {
    id: u32,
    /// Exclusive upper bound of its variable.
    bound: u32,
    is_uniform: bool,
}

/// How a program stores to rows of consecutive elements.
#[derive(Debug, Clone)]
struct RowStyle {
    /// Rows in the output start at a multiple of this, except where the launch's scalar is added.
    multiple: u32,
    /// Whether the output ends with a full texel.
    is_output_whole: bool,
    /// Whether nothing else is stored to the output.
    is_alone: bool,
    /// Makes all other decisions about rows, so that they don't affect the rest of the program.
    random: Random,
}

/// Generates cases.
///
/// # Guarantees
///
/// - The same random numbers and features result in the same case.
#[derive(Debug)]
pub struct Generator {
    random: Random,
    features: Features,
    launch: Launch,
    program: Program,
    in_place: Partition,
    is_in_place_short: bool,
    is_output_short: bool,
    access: Access,
    regions: Vec<CounterRegion>,
    rows: Option<RowStyle>,
    /// The loops around the next statement, outermost first.
    loops: Vec<OpenLoop>,
    loop_count: u32,
}

impl Generator {
    /// Creates a generator that makes its decisions with `random`.
    pub fn new(mut random: Random, features: Features) -> Self {
        let launch = launch_of(&mut random, features.atomics);
        let is_sharing = features.barriers && !random.next_one_in(4);
        let program = Program {
            items: random.next_below(5) + 1,
            shared_items: match is_sharing {
                true => random.next_below(3) + 1,
                false => 0,
            },
            variable_count: random.next_below(4),
            array_length: random.next_of(&[0, 0, 3, 8]),
            shared_counters: 0,
            notes: 0,
            is_checked: random.next_one_in(2),
            cube_units: launch.cube_units(),
            body: Vec::new(),
        };
        let in_place = random.next_of(&PARTITIONS);
        let is_in_place_short = random.next_one_in(6);
        let is_output_short = random.next_one_in(4);
        let regions = match features.atomics {
            true => regions_of(&mut random, &launch, features.barriers),
            false => Vec::new(),
        };
        let program = Program {
            shared_counters: end_of(&regions, AtomicMemory::Shared),
            notes: match features.atomics {
                true => random.next_of(&[4, 8, 16]),
                false => 0,
            },
            ..program
        };
        Self {
            in_place,
            is_in_place_short,
            is_output_short,
            regions,
            random,
            rows: row_style_of(&launch).filter(|_| features.rows),
            features,
            launch,
            program,
            access: Access {
                reads_neighbours: false,
                reads_shared: false,
            },
            loops: Vec::new(),
            loop_count: 0,
        }
    }

    pub fn generate(mut self) -> Case {
        let mut body = Vec::new();
        if self.program.shared_items > 0 {
            for item in 0..self.program.shared_items {
                body.push(Statement::StoreShared {
                    place: SharedPlace::Owned {
                        partition: Partition::Block,
                        item: Expr::Constant(item),
                    },
                    value: self.number(1),
                });
            }
        }
        let shared = self.regions.clone().into_iter();
        let shared = shared.filter(|region| region.memory == AtomicMemory::Shared);
        let started = shared.flat_map(|region| self.started(&region));
        let started: Vec<Statement> = started.collect();
        let is_started = !started.is_empty();
        body.extend(started);
        body.extend(is_started.then_some(Statement::Barrier));
        if self.features.atomics {
            body.push(self.atomic());
        }
        match self.features.barriers {
            true => body.extend(self.meeting_block(2)),
            false => body.extend(self.block(3)),
        }
        // Reuse a number that is already drawn, so that a seed keeps generating the same program.
        let turns = self.launch.contents_seed.is_multiple_of(PROGRAMS_PER_TURN);
        if turns && self.features.barriers && self.program.variable_count > 0 {
            body.extend(self.turned());
        }
        let counts = (self.launch.contents_seed / 2).is_multiple_of(PROGRAMS_PER_COUNT);
        if counts && self.features.barriers {
            body.extend(self.followed());
        }
        let spans = (self.launch.contents_seed / 4).is_multiple_of(PROGRAMS_PER_SPAN);
        if spans && self.features.spans {
            body.push(self.span());
        }
        let rows = self.rows.clone();
        body.extend(rows.iter().flat_map(|style| self.rows(style)));
        // Store at least once, so that there is a result to check.
        body.push(self.store(Binding::Output));
        self.program.body = match rows.is_some_and(|style| style.is_alone) {
            true => without_stores(body, Binding::Output),
            false => body,
        };
        self.place_bindings();
        Case {
            program: self.program,
            launch: self.launch,
        }
    }
}

impl Generator {
    /// Assigns a part of a buffer to each binding.
    fn place_bindings(&mut self) {
        let units = self.launch.unit_count();
        let owned = units * self.program.items;
        let random = &mut self.random;
        let short = |random: &mut Random, count: u32| (count - random.next_below(count)).max(1);
        let counts = [
            units + random.next_below(20),
            random.next_below(100) + 1,
            match self.is_in_place_short {
                true => short(random, owned),
                false => owned,
            },
            match (self.is_output_short, random.next_below(3)) {
                (true, _) => short(random, owned),
                (_, 1) => owned + random.next_below(9),
                _ => owned,
            },
        ];
        let lanes = [1, 2, 4];
        let mut slices = [0, 1, 2, 3].map(|buffer| Slice {
            buffer,
            start_word: random.next_of(&[0, 0, 4, 12]),
            element_count: counts[buffer],
            lanes: match buffer {
                0 => 1,
                _ => random.next_of(&lanes),
            },
        });
        let after = |slice: &Slice| slice.end_word().next_multiple_of(4);
        let [_, input, in_place, output] = &mut slices;
        if let Some(style) = &self.rows {
            // A store of a whole vector already writes several words, so use scalars for rows.
            [in_place.lanes, output.lanes] = [1; 2];
            let whole = output.element_count.next_multiple_of(4);
            output.element_count = match style.is_output_whole {
                true => whole,
                false => output.element_count,
            };
        }
        match random.next_below(6) {
            0 => {
                output.buffer = in_place.buffer;
                output.start_word = after(in_place) + random.next_of(&[0, 4]);
            }
            1 => {
                input.buffer = in_place.buffer;
                input.start_word = after(in_place);
            }
            2 if !loads_from(&self.program.body, Binding::InPlace) && !self.features.barriers => {
                // The same word may be stored to through both bindings.
                output.buffer = in_place.buffer;
                output.start_word = in_place.start_word + random.next_of(&[0, 0, 4, 16]);
            }
            _ => {}
        }
        self.launch.spare_words = random.next_of(&[0, 0, 8]);
        let of_scalars = |binding: Binding, count: u32| Slice {
            buffer: binding as usize,
            start_word: 0,
            element_count: count.max(1),
            lanes: 1,
        };
        let mut counters = of_scalars(
            Binding::Counters,
            end_of(&self.regions, AtomicMemory::Counters),
        );
        let mut notes = of_scalars(Binding::Notes, units * self.program.notes);
        if self.features.atomics {
            counters.start_word = random.next_of(&[0, 0, 8]);
            notes.start_word = random.next_of(&[0, 4]);
            if random.next_one_in(3) {
                // Put the counters in the same buffer as the output.
                let beside = slices.iter().filter(|it| it.buffer == slices[3].buffer);
                counters.buffer = slices[3].buffer;
                counters.start_word = beside.map(after).max().unwrap_or(0);
            }
        }
        let [table, input, in_place, output] = slices;
        self.launch.slices = [table, input, in_place, output, counters, notes];
    }

    /// Generates statements without barriers, which each unit runs on its own.
    fn block(&mut self, depth: u32) -> Vec<Statement> {
        let count = self.random.next_below(4) + 1;
        let mut statements = Vec::new();
        for _ in 0..count {
            match self.program.variable_count > 0 && self.random.next_one_in(8) {
                true => statements.extend(self.picked_store()),
                false => statements.push(self.statement(depth)),
            }
        }
        statements
    }

    /// Generates a store to one of the unit's own elements. Its index is in a variable that
    /// conditional statements change.
    fn picked_store(&mut self) -> Vec<Statement> {
        let variable = self.random.next_below(self.program.variable_count);
        let set = |this: &mut Self| {
            let value = this.item(this.program.items);
            vec![Statement::Assign { variable, value }]
        };
        let mut statements = set(self);
        for _ in 0..self.random.next_below(3) {
            let condition = match self.random.next_one_in(2) {
                true => self.uniform_condition(),
                false => self.condition(1),
            };
            let then = set(self);
            let otherwise = match self.random.next_one_in(3) {
                true => set(self),
                false => Vec::new(),
            };
            statements.push(Statement::If {
                condition,
                then,
                otherwise,
            });
        }
        let mut store = self.store(Binding::Output);
        if let Statement::Store {
            place: Place::Owned { item, .. },
            ..
        } = &mut store
        {
            *item = Expr::Variable(variable);
        }
        statements.push(store);
        statements
    }

    /// Generates stores that initialize every word of `region`.
    fn started(&mut self, region: &CounterRegion) -> Vec<Statement> {
        let indices = match region.sharing_count {
            Some(count) => vec![shared_by(count, Position::Unit)],
            None => (0..region.word_count).map(Expr::Constant).collect(),
        };
        let store = |index: Expr| {
            Statement::Atomic(AtomicStep {
                op: AtomicOp::Store,
                memory: region.memory,
                index: binary(BinaryKind::Add, index, Expr::Constant(region.start)),
                value: Expr::Constant(self.random.next_below(4)),
                compare: Expr::Constant(0),
                is_noted: false,
                variable: None,
            })
        };
        indices.into_iter().map(store).collect()
    }

    fn atomic(&mut self) -> Statement {
        let region = self.random.next_of(&self.regions);
        let op = self.random.next_of(&region.ops);
        let is_noted = match (op, region.notes) {
            (AtomicOp::Store, _) => false,
            (_, Some(is_noted)) => is_noted,
            _ => self.random.next_one_in(2),
        };
        let place = match (region.sharing_count, region.memory) {
            (Some(count), AtomicMemory::Counters) => shared_by(count, Position::Absolute),
            (Some(count), AtomicMemory::Shared) => shared_by(count, Position::Unit),
            (None, _) => {
                let any = self.number(1);
                binary(BinaryKind::Rem, any, Expr::Constant(region.word_count))
            }
        };
        let value = self.number(1);
        // Small numbers are equal more often, which matters for compare-exchanges.
        let value = match self.random.next_one_in(2) {
            true => binary(BinaryKind::Rem, value, Expr::Constant(4)),
            false => value,
        };
        let has_variable = is_noted && self.program.variable_count > 0;
        Statement::Atomic(AtomicStep {
            op,
            memory: region.memory,
            index: binary(BinaryKind::Add, place, Expr::Constant(region.start)),
            value,
            compare: Expr::Constant(self.random.next_below(4)),
            is_noted,
            variable: (has_variable && self.random.next_one_in(2))
                .then(|| self.random.next_below(self.program.variable_count)),
        })
    }

    fn statement(&mut self, depth: u32) -> Statement {
        if self.features.atomics && self.random.next_one_in(3) {
            return self.atomic();
        }
        let kinds = match depth {
            0 => 6,
            _ => 10,
        };
        match self.random.next_below(kinds) {
            0 if self.program.variable_count > 0 => self.assign(),
            1 if self.program.array_length > 0 => Statement::SetArray {
                index: self.number(1),
                value: self.number(2),
            },
            2 if self.program.shared_items > 0 && !self.access.reads_shared => {
                Statement::StoreShared {
                    place: self.own_shared_place(),
                    value: self.number(2),
                }
            }
            0..=1 => self.store(Binding::Output),
            2 => self.short_rows(),
            3 | 4 if !self.access.reads_neighbours => self.store(Binding::InPlace),
            3 | 4 => self.store(Binding::Output),
            5 if !self.loops.is_empty() && self.random.next_one_in(3) => {
                let leave = self
                    .random
                    .next_of(&[Statement::Break, Statement::Continue]);
                self.when(vec![leave])
            }
            5 if self.random.next_one_in(6) => self.when(vec![Statement::Terminate]),
            5 => self.store(Binding::Output),
            6 | 7 => {
                let condition = self.condition(1);
                let then = self.block(depth - 1);
                let otherwise = match self.random.next_one_in(2) {
                    true => self.block(depth - 1),
                    false => Vec::new(),
                };
                Statement::If {
                    condition,
                    then,
                    otherwise,
                }
            }
            8 => {
                let (end, bound) = self.loop_end(false);
                self.counted_loop((end, bound), false, |this| this.block(depth - 1))
            }
            _ => {
                let (end, bound) = self.loop_end(false);
                self.ending_loop((end, bound), false, |this| this.block(depth - 1))
            }
        }
    }

    /// Generates statements that the units of a cube run together, which may include barriers.
    fn meeting_block(&mut self, depth: u32) -> Vec<Statement> {
        let entered = self.access;
        let mut block = Vec::new();
        for _ in 0..self.random.next_below(4) + 2 {
            match self.random.next_below(8) {
                0..=2 => block.push(self.barrier()),
                3 if depth > 0 => {
                    let condition = self.uniform_condition();
                    let then = self.meeting_block(depth - 1);
                    let otherwise = match self.random.next_one_in(2) {
                        true => self.meeting_block(depth - 1),
                        false => Vec::new(),
                    };
                    block.push(Statement::If {
                        condition,
                        then,
                        otherwise,
                    });
                }
                4 if depth > 0 => {
                    let end = self.loop_end(true);
                    let each = self.counted_loop(end, true, |this| this.meeting_block(depth - 1));
                    block.push(each);
                }
                5 if depth > 0 => {
                    let end = self.loop_end(true);
                    let each = self.ending_loop(end, true, |this| this.meeting_block(depth - 1));
                    block.push(each);
                }
                _ => block.push(self.statement(1)),
            }
        }
        if self.access != entered {
            // If the block never runs, the code before it is followed directly by the code after
            // it. Restore the access rights that it had.
            block.push(Statement::Barrier);
            self.access = entered;
        }
        block
    }

    /// Generates statements in which each unit loads the value of another unit, waits at a barrier,
    /// and stores that value over its own.
    fn turned(&mut self) -> Vec<Statement> {
        let variable = self.random.next_below(self.program.variable_count);
        self.turned_through(variable)
    }

    /// Like [`Self::turned`], with the loaded value in `variable`.
    fn turned_through(&mut self, variable: u32) -> Vec<Statement> {
        let is_shared =
            self.program.shared_items > 0 && (self.is_in_place_short || self.random.next_one_in(3));
        let mut statements = Vec::new();
        for _ in 0..self.random.next_below(3) + 1 {
            self.access = Access {
                reads_neighbours: true,
                reads_shared: true,
            };
            let value = match (is_shared, self.is_in_place_short) {
                (true, _) => Expr::Shared(Box::new(SharedPlace::Wrapped(self.number(1)))),
                (false, false) => self.loaded(Self::in_place),
                (false, true) => self.number(1),
            };
            statements.extend([Statement::Barrier, Statement::Assign { variable, value }]);
            self.access = Access {
                reads_neighbours: false,
                reads_shared: false,
            };
            let mut store = match is_shared {
                true => Statement::StoreShared {
                    place: self.own_shared_place(),
                    value: Expr::Constant(0),
                },
                false => self.store(Binding::InPlace),
            };
            if let Statement::Store { value, .. } | Statement::StoreShared { value, .. } =
                &mut store
            {
                *value = Expr::Variable(variable);
            }
            statements.extend([Statement::Barrier, store]);
        }
        statements
    }

    /// Generates statements around a number that changes between barriers, in the same way for all
    /// units or for those of a cube. Branches and loops depend on it.
    fn followed(&mut self) -> Vec<Statement> {
        // Use other random numbers here, so that the rest of the program is the same without this
        // part.
        let random = Random::from_seed(!self.launch.contents_seed);
        let random = core::mem::replace(&mut self.random, random);
        let count = self.program.variable_count;
        self.program.variable_count += 2;
        let kept = Kept {
            number: count,
            held: count + 1,
            is_known: !self.random.next_one_in(4),
        };
        let start = self.kept_number(kept, 0);
        let mut statements = vec![Statement::Assign {
            variable: kept.number,
            value: start,
        }];
        statements.extend(self.followed_block(kept, 2));
        let mut store = self.store(Binding::Output);
        if let Statement::Store { value, .. } = &mut store {
            let [number, held] = [kept.number, kept.held].map(Expr::Variable);
            *value = self.combined(number, held);
        }
        statements.push(store);
        self.random = random;
        statements
    }

    /// Generates a loop with stores and folds that is far longer for a few units than for the
    /// others. The host can't tell the length before the launch.
    fn span(&mut self) -> Statement {
        // Use other random numbers here, so that the rest of the program is the same without this
        // loop.
        let random = Random::from_seed(self.launch.contents_seed.rotate_left(17));
        let random = core::mem::replace(&mut self.random, random);
        let bound = self.random.next_below(150) + 10;
        let long_units = self.random.next_of(&[0, 1, 1, 2, 5]);
        let short = self.random.next_below(3);
        // The table starts with a permutation of the units.
        let turn = Expr::Load {
            place: Box::new(Place::Wrapped {
                binding: Binding::Table,
                index: Expr::Position(Position::Absolute),
            }),
            lane: 0,
        };
        let is_long = Condition::Compare(
            ComparisonKind::Less,
            turn.clone(),
            Expr::Constant(long_units),
        );
        let length = Expr::Select(
            Box::new(is_long),
            Box::new(Expr::Constant(bound)),
            Box::new(Expr::Constant(short)),
        );
        // The same length as a difference of two numbers that the host doesn't know, so that it
        // finds no bound.
        let end = match self.random.next_one_in(4) {
            true => length,
            false => {
                let past = Expr::Constant(bound + 1);
                let sum = binary(
                    BinaryKind::Add,
                    binary(BinaryKind::Mul, turn, past.clone()),
                    length,
                );
                let whole = binary(BinaryKind::Div, sum.clone(), past.clone());
                binary(BinaryKind::Sub, sum, binary(BinaryKind::Mul, whole, past))
            }
        };
        let id = self.open_loop(bound, false);
        let mut body = Vec::new();
        for _ in 0..self.random.next_below(3) + 1 {
            let step = match self.random.next_one_in(3) {
                true => self.span_store(id),
                false => self.span_fold(id),
            };
            let step = match self.random.next_one_in(4) {
                true => self.when(vec![step]),
                false => step,
            };
            body.push(step);
        }
        self.loops.pop();
        self.random = random;
        let start = Expr::Constant(0);
        Statement::For {
            id,
            start,
            end,
            step: 1,
            body,
        }
    }

    /// Generates stores to rows of consecutive elements. Some are in a branch and some in a loop.
    fn rows(&mut self, style: &RowStyle) -> Vec<Statement> {
        let random = core::mem::replace(&mut self.random, style.random.clone());
        let mut statements = Vec::new();
        for _ in 0..self.random.next_below(3) + 1 {
            match self.random.next_below(4) {
                0 => {
                    let row = self.row(style.multiple);
                    statements.extend(self.parted(row));
                }
                1 => {
                    let end = self.loop_end(false);
                    let row = |this: &mut Self| vec![whole(this.row(style.multiple))];
                    statements.push(self.counted_loop(end, false, row));
                }
                _ => statements.push(whole(self.row(style.multiple))),
            }
        }
        self.random = random;
        statements
    }

    /// Generates stores to parts of a row. The first third is always stored, and a condition
    /// selects which of the other two follows.
    fn parted(&mut self, (place, values): (Place, Vec<Expr>)) -> Vec<Statement> {
        let count = values.len().div_ceil(3);
        let mut parts = (0..)
            .zip(values.chunks(count))
            .map(|(part, values)| Statement::StoreRow {
                place: place.clone(),
                skipped: part * count as u32,
                values: values.to_vec(),
            });
        let first = parts.next().into_iter();
        let chosen = Statement::If {
            condition: self.condition(1),
            then: parts.next().into_iter().collect(),
            otherwise: parts.collect(),
        };
        first.chain([chosen]).collect()
    }

    /// Returns the start of a row and the value for each of its elements. The start is often a
    /// multiple of `multiple`.
    fn row(&mut self, multiple: u32) -> (Place, Vec<Expr>) {
        let is_in_a_row = !matches!(self.in_place, Partition::Interleaved | Partition::Columns);
        let is_in_place =
            is_in_a_row && !self.access.reads_neighbours && self.random.next_one_in(3);
        let (place, count) = match is_in_place {
            true => {
                let place = Place::Owned {
                    binding: Binding::InPlace,
                    partition: self.in_place,
                    owner: Owner::Me,
                    item: Expr::Constant(0),
                    is_sliced: false,
                };
                (place, self.program.items)
            }
            false => {
                let place = Place::Wrapped {
                    binding: Binding::Output,
                    index: self.row_start(multiple),
                };
                let count = match self.random.next_one_in(4) {
                    true => self.random.next_of(&[2, 3, 5]),
                    false => multiple * self.random.next_of(&[1, 1, 2]),
                };
                (place, count)
            }
        };
        let values = (0..count).map(|_| self.number(1));
        (place, values.collect())
    }

    /// Returns the start of a row in the output. Some rows reach past the end.
    fn row_start(&mut self, multiple: u32) -> Expr {
        let stride = Expr::Constant(multiple * self.random.next_of(&[1, 1, 2]));
        let fitting = binary(
            BinaryKind::Div,
            Expr::Length(Binding::Output),
            stride.clone(),
        );
        let count = binary(BinaryKind::Add, fitting, Expr::Constant(1));
        let number = binary(BinaryKind::Rem, self.number(1), count);
        let before = match self.random.next_below(6) {
            0 => Expr::Scalar,
            number => Expr::Constant(number / 2 * multiple),
        };
        let start = binary(BinaryKind::Mul, number, stride);
        binary(BinaryKind::Add, before, start)
    }

    /// Generates a store to the output at an index that depends on the iteration of the loop `id`.
    fn span_store(&mut self, id: u32) -> Statement {
        let index = self.span_number(id);
        let mut store = self.store(Binding::Output);
        if let Statement::Store { place, .. } = &mut store {
            *place = Place::Wrapped {
                binding: Binding::Output,
                index,
            };
        }
        store
    }

    /// Generates an atomic operation whose returned value is ignored, or a store if no region is
    /// limited to one kind of operation that commutes.
    fn span_fold(&mut self, id: u32) -> Statement {
        let is_fold = |region: &&CounterRegion| {
            let family = region.ops[0].family();
            let is_one = region.ops.iter().all(|op| op.family() == family);
            region.memory == AtomicMemory::Counters && family.is_some() && is_one
        };
        let regions: Vec<CounterRegion> = self.regions.iter().filter(is_fold).cloned().collect();
        if regions.is_empty() {
            return self.span_store(id);
        }
        let region = self.random.next_of(&regions);
        let place = self.span_number(id);
        let place = binary(BinaryKind::Rem, place, Expr::Constant(region.word_count));
        Statement::Atomic(AtomicStep {
            op: self.random.next_of(&region.ops),
            memory: region.memory,
            index: binary(BinaryKind::Add, place, Expr::Constant(region.start)),
            value: self.number(1),
            compare: Expr::Constant(0),
            is_noted: false,
            variable: None,
        })
    }

    /// Returns a number that depends on the unit and on the iteration of the loop `id`.
    fn span_number(&mut self, id: u32) -> Expr {
        let unit = Expr::Position(self.random.next_of(&POSITIONS));
        let factor = Expr::Constant(self.random.next_of(&[1, 3, 7]));
        let unit = binary(BinaryKind::Mul, unit, factor);
        binary(BinaryKind::Add, unit, Expr::Loop(id))
    }

    fn followed_block(&mut self, kept: Kept, depth: u32) -> Vec<Statement> {
        let mut statements = Vec::new();
        for _ in 0..self.random.next_below(3) + 1 {
            let kinds = if depth > 0 { 7 } else { 4 };
            match self.random.next_below(kinds) {
                0 | 1 => {
                    let assign = self.kept_assign(kept);
                    let some = match self.random.next_one_in(12) {
                        // From here on, units may take different paths. Most of these programs are
                        // undefined.
                        true => self.when(vec![assign]),
                        false => assign,
                    };
                    statements.push(some);
                }
                2 | 3 => statements.extend(self.turned_through(kept.held)),
                4 => {
                    let [a, b] = [1; 2].map(|depth| self.kept_number(kept, depth));
                    let condition = Condition::Compare(self.random.next_of(&COMPARISONS), a, b);
                    let then = self.followed_block(kept, depth - 1);
                    let otherwise = match self.random.next_one_in(2) {
                        true => self.followed_block(kept, depth - 1),
                        false => Vec::new(),
                    };
                    statements.push(Statement::If {
                        condition,
                        then,
                        otherwise,
                    });
                }
                kind => {
                    let bound = self.random.next_below(4) + 1;
                    let end = match self.random.next_one_in(2) {
                        // The loop's end depends on a number set before it, with no barrier in
                        // between.
                        true => {
                            statements.push(self.kept_assign(kept));
                            Expr::Variable(kept.number)
                        }
                        false => self.kept_number(kept, 1),
                    };
                    let end = binary(BinaryKind::Rem, end, Expr::Constant(bound + 1));
                    let body = |this: &mut Self| this.followed_block(kept, depth - 1);
                    statements.push(match kind {
                        5 => self.counted_loop((end, bound), true, body),
                        _ => self.ending_loop((end, bound), true, body),
                    });
                }
            }
        }
        statements
    }

    /// Assigns a new value to the number in `kept`, computed from its current one.
    fn kept_assign(&mut self, kept: Kept) -> Statement {
        Statement::Assign {
            variable: kept.number,
            value: self.kept_number(kept, 2),
        }
    }

    /// Returns a number computed from the one in `kept` and from others that are equal for the same
    /// units.
    fn kept_number(&mut self, kept: Kept, depth: u32) -> Expr {
        if depth > 0 && !self.random.next_one_in(4) {
            let [a, b] = [depth - 1; 2].map(|depth| self.kept_number(kept, depth));
            return self.combined(a, b);
        }
        match self.random.next_below(8) {
            0..=2 => Expr::Variable(kept.number),
            3 => Expr::Scalar,
            4 => Expr::CubeDim,
            5 if !kept.is_known => self.uniform_number(1),
            6 if !self.loops.is_empty() => {
                let around = self.loops.iter().map(|open| open.id);
                let around: Vec<u32> = around.collect();
                Expr::Loop(self.random.next_of(&around))
            }
            _ => Expr::Constant(self.random.next_below(5)),
        }
    }

    fn barrier(&mut self) -> Statement {
        self.access = Access {
            reads_neighbours: self.random.next_one_in(3),
            reads_shared: self.random.next_one_in(2),
        };
        Statement::Barrier
    }

    fn assign(&mut self) -> Statement {
        Statement::Assign {
            variable: self.random.next_below(self.program.variable_count),
            value: self.number(3),
        }
    }

    fn when(&mut self, then: Vec<Statement>) -> Statement {
        Statement::If {
            condition: self.condition(1),
            then,
            otherwise: Vec::new(),
        }
    }

    fn store(&mut self, binding: Binding) -> Statement {
        let is_short = match binding {
            Binding::InPlace => self.is_in_place_short,
            _ => self.is_output_short,
        };
        let place = match (binding, self.random.next_below(4)) {
            (Binding::Output, 0) => self.any_place(binding),
            _ => self.own_place(binding),
        };
        Statement::Store {
            place,
            value: self.number(2),
            bounds: match (is_short, self.random.next_below(4)) {
                (true, 0 | 1) | (_, 0) => BoundsKind::Clamped,
                (true, _) | (_, 1) => BoundsKind::Skipped,
                _ => BoundsKind::Trusted,
            },
        }
    }

    /// Generates a store to rows that may be shorter than the launch is wide, for the units inside
    /// them.
    fn short_rows(&mut self) -> Statement {
        let across = self.launch.cube_count[0] * self.launch.cube_dim[0];
        let width = self.random.next_below(across) + 1;
        let mut store = self.store(Binding::Output);
        if let Statement::Store {
            place: Place::Owned { partition, .. },
            ..
        } = &mut store
        {
            *partition = Partition::Rows { width };
        }
        Statement::If {
            condition: Condition::Compare(
                ComparisonKind::Less,
                Expr::Position(Position::AbsoluteX),
                Expr::Constant(width),
            ),
            then: vec![store],
            otherwise: Vec::new(),
        }
    }

    fn own_place(&mut self, binding: Binding) -> Place {
        let partition = match binding {
            Binding::InPlace => self.in_place,
            _ => match self.random.next_one_in(4) {
                true => whole_rows(&self.launch),
                false => self.random.next_of(&PARTITIONS),
            },
        };
        let item = self.item(self.program.items);
        Place::Owned {
            binding,
            partition,
            owner: self
                .random
                .next_of(&[Owner::Me, Owner::Me, Owner::MeFromParts]),
            item,
            is_sliced: !matches!(partition, Partition::Interleaved | Partition::Columns)
                && !self.is_in_place_short
                && !self.is_output_short
                && self.random.next_one_in(4),
        }
    }

    fn any_place(&mut self, binding: Binding) -> Place {
        let index = self.number(1);
        match self.random.next_one_in(3) {
            true => Place::Clamped { binding, index },
            false => Place::Wrapped { binding, index },
        }
    }

    fn own_shared_place(&mut self) -> SharedPlace {
        SharedPlace::Owned {
            // All accesses in a program have to agree on which elements belong to a unit.
            partition: Partition::Block,
            item: self.item(self.program.shared_items),
        }
    }

    /// Returns a number below `count`.
    fn item(&mut self, count: u32) -> Expr {
        let fitting: Vec<u32> = self
            .loops
            .iter()
            .filter(|open| open.bound <= count)
            .map(|open| open.id)
            .collect();
        match self.random.next_below(6) {
            0 | 1 => Expr::Constant(self.random.next_below(count)),
            2 | 3 if !fitting.is_empty() => Expr::Loop(self.random.next_of(&fitting)),
            4 => binary(BinaryKind::Min, self.number(1), Expr::Constant(count - 1)),
            _ => binary(BinaryKind::Rem, self.number(1), Expr::Constant(count)),
        }
    }

    /// Returns the end of a loop and an upper bound for it.
    fn loop_end(&mut self, is_uniform: bool) -> (Expr, u32) {
        let bound = match self.random.next_one_in(2) {
            true => self.program.items,
            false => self.random.next_below(6) + 1,
        };
        let any = match is_uniform {
            true => self.uniform_number(1),
            false => self.number(1),
        };
        let end = match self.random.next_below(4) {
            0 | 1 => Expr::Constant(bound),
            2 => binary(BinaryKind::Min, any, Expr::Constant(bound)),
            _ => binary(BinaryKind::Rem, any, Expr::Constant(bound + 1)),
        };
        (end, bound)
    }

    fn counted_loop(
        &mut self,
        (end, bound): (Expr, u32),
        is_uniform: bool,
        body: impl FnOnce(&mut Self) -> Vec<Statement>,
    ) -> Statement {
        let start = match self.random.next_below(4) {
            0 => {
                let any = match is_uniform {
                    true => self.uniform_number(1),
                    false => self.number(1),
                };
                binary(BinaryKind::Rem, any, Expr::Constant(3))
            }
            _ => Expr::Constant(self.random.next_of(&[0, 0, 0, 1])),
        };
        let step = self.random.next_of(&[1, 1, 1, 2, 3]);
        let id = self.open_loop(bound, is_uniform);
        let body = body(self);
        self.loops.pop();
        Statement::For {
            id,
            start,
            end,
            step,
            body,
        }
    }

    fn ending_loop(
        &mut self,
        (end, bound): (Expr, u32),
        is_uniform: bool,
        body: impl FnOnce(&mut Self) -> Vec<Statement>,
    ) -> Statement {
        let id = self.open_loop(bound, is_uniform);
        let body = body(self);
        self.loops.pop();
        Statement::While { id, end, body }
    }

    fn open_loop(&mut self, bound: u32, is_uniform: bool) -> u32 {
        let id = self.loop_count;
        self.loop_count += 1;
        self.loops.push(OpenLoop {
            id,
            bound,
            is_uniform,
        });
        id
    }

    /// Returns any number, with expressions nested up to about `depth` levels.
    fn number(&mut self, depth: u32) -> Expr {
        if depth == 0 || self.random.next_one_in(4) {
            return self.leaf();
        }
        match self.random.next_below(10) {
            0..=4 => {
                let (a, b) = (self.number(depth - 1), self.number(depth - 1));
                self.combined(a, b)
            }
            5 => Expr::Select(
                Box::new(self.condition(0)),
                Box::new(self.number(depth - 1)),
                Box::new(self.number(depth - 1)),
            ),
            6 => {
                let binding = self.random.next_of(&[Binding::Table, Binding::Input]);
                self.loaded(|this| this.any_place(binding))
            }
            7 if !self.is_in_place_short => self.loaded(Self::in_place),
            8 if self.program.array_length > 0 => Expr::Array(Box::new(self.number(depth - 1))),
            9 if self.program.shared_items > 0 => {
                let place = match self.access.reads_shared {
                    true => SharedPlace::Wrapped(self.number(depth - 1)),
                    false => self.own_shared_place(),
                };
                Expr::Shared(Box::new(place))
            }
            _ => self.leaf(),
        }
    }

    fn loaded(&mut self, place: impl FnOnce(&mut Self) -> Place) -> Expr {
        Expr::Load {
            place: Box::new(place(self)),
            lane: self.random.next_below(4),
        }
    }

    /// Returns an in-place element that the unit may load at this point.
    fn in_place(&mut self) -> Place {
        let mut place = self.own_place(Binding::InPlace);
        if let Place::Owned { owner, .. } = &mut place
            && self.access.reads_neighbours
        {
            *owner = Owner::Neighbour(self.number(1));
        }
        place
    }

    fn combined(&mut self, a: Expr, b: Expr) -> Expr {
        let kinds = [
            BinaryKind::Add,
            BinaryKind::Add,
            BinaryKind::Sub,
            BinaryKind::Mul,
            BinaryKind::Min,
            BinaryKind::Max,
            BinaryKind::And,
            BinaryKind::Or,
            BinaryKind::Xor,
            BinaryKind::SignedMin,
            BinaryKind::SignedMax,
        ];
        let by_constant = [
            BinaryKind::Div,
            BinaryKind::Rem,
            BinaryKind::ShiftLeft,
            BinaryKind::ShiftRight,
            BinaryKind::SignedDiv,
            BinaryKind::SignedRem,
        ];
        match self.random.next_below(3) {
            0 => {
                let kind = self.random.next_of(&by_constant);
                binary(kind, a, Expr::Constant(self.random.next_below(9) + 1))
            }
            _ => binary(self.random.next_of(&kinds), a, b),
        }
    }

    fn leaf(&mut self) -> Expr {
        match self.random.next_below(8) {
            0 | 1 => Expr::Position(self.random.next_of(&POSITIONS)),
            2 if !self.loops.is_empty() => {
                let place = self.random.next_below(self.loops.len() as u32);
                Expr::Loop(self.loops[place as usize].id)
            }
            3 | 4 if self.program.variable_count > 0 => {
                Expr::Variable(self.random.next_below(self.program.variable_count))
            }
            _ => self.uniform_leaf(),
        }
    }

    /// Returns a number that is equal for all units of a cube.
    fn uniform_number(&mut self, depth: u32) -> Expr {
        if depth == 0 || self.random.next_one_in(4) {
            return self.uniform_leaf();
        }
        match self.random.next_below(4) {
            0 => {
                let index = self.uniform_number(depth - 1);
                let binding = self.random.next_of(&[Binding::Table, Binding::Input]);
                self.loaded(|_| Place::Wrapped { binding, index })
            }
            1 if self.program.shared_items > 0 && self.access.reads_shared => {
                let index = self.uniform_number(depth - 1);
                Expr::Shared(Box::new(SharedPlace::Wrapped(index)))
            }
            _ => {
                let a = self.uniform_number(depth - 1);
                let b = self.uniform_number(depth - 1);
                self.combined(a, b)
            }
        }
    }

    fn uniform_leaf(&mut self) -> Expr {
        let uniform: Vec<u32> = self
            .loops
            .iter()
            .filter(|open| open.is_uniform)
            .map(|open| open.id)
            .collect();
        match self.random.next_below(8) {
            0 => Expr::Scalar,
            1 => Expr::Length(self.random.next_of(&super::program::BINDINGS)),
            2 => Expr::CubeDim,
            3 => Expr::Position(self.random.next_of(&CUBE_POSITIONS)),
            4 if !uniform.is_empty() => Expr::Loop(self.random.next_of(&uniform)),
            5 => Expr::Constant(self.random.next_of(&[
                u32::MAX,
                i32::MAX as u32,
                i32::MIN as u32,
                0xffff,
            ])),
            _ => Expr::Constant(self.random.next_below(10)),
        }
    }

    fn uniform_condition(&mut self) -> Condition {
        let (a, b) = (self.uniform_number(1), self.uniform_number(1));
        Condition::Compare(self.random.next_of(&COMPARISONS), a, b)
    }

    fn condition(&mut self, depth: u32) -> Condition {
        let inner = depth.saturating_sub(1);
        match self.random.next_below(8) {
            0 if depth > 0 => Condition::And(
                Box::new(self.condition(inner)),
                Box::new(self.condition(inner)),
            ),
            1 if depth > 0 => Condition::Or(
                Box::new(self.condition(inner)),
                Box::new(self.condition(inner)),
            ),
            2 if depth > 0 => Condition::Not(Box::new(self.condition(inner))),
            3 => {
                let small = Expr::Constant(self.random.next_below(6));
                let position = Expr::Position(self.random.next_of(&POSITIONS));
                Condition::Compare(self.random.next_of(&COMPARISONS), position, small)
            }
            _ => {
                let (a, b) = (self.number(1), self.number(1));
                Condition::Compare(self.random.next_of(&COMPARISONS), a, b)
            }
        }
    }
}

fn binary(kind: BinaryKind, a: Expr, b: Expr) -> Expr {
    Expr::Binary(kind, Box::new(a), Box::new(b))
}

/// Returns the index of a word that each group of `count` consecutive units shares.
fn shared_by(count: u32, position: Position) -> Expr {
    match count {
        1 => Expr::Position(position),
        _ => binary(
            BinaryKind::Div,
            Expr::Position(position),
            Expr::Constant(count),
        ),
    }
}

/// Returns the index after the last word of `regions` in `memory`.
fn end_of(regions: &[CounterRegion], memory: AtomicMemory) -> u32 {
    let regions = regions.iter().filter(|region| region.memory == memory);
    let ends = regions.map(|region| region.start + region.word_count);
    ends.max().unwrap_or(0)
}

/// Creates the regions for the atomic operations of a launch. If the units have barriers, some of
/// the regions are in shared memory.
fn regions_of(random: &mut Random, launch: &Launch, meets: bool) -> Vec<CounterRegion> {
    let mut regions: Vec<CounterRegion> = Vec::new();
    for _ in 0..random.next_below(3) + 1 {
        let memory = match meets && random.next_one_in(2) {
            true => AtomicMemory::Shared,
            false => AtomicMemory::Counters,
        };
        let owners = match memory {
            AtomicMemory::Counters => launch.unit_count(),
            AtomicMemory::Shared => launch.cube_units(),
        };
        let few = (None, random.next_of(&[1, 1, 2, 5]));
        let among = |count: u32| (Some(count), owners.div_ceil(count));
        let family = random.next_of(&FAMILIES).to_vec();
        let all = || [&RETURNING[..], &[AtomicOp::Store]].concat();
        let (ops, notes, (sharing_count, word_count)) = match random.next_below(10) {
            0..=2 => {
                let is_sum = family[0] == AtomicOp::Add;
                (family, (!is_sum).then_some(false), few)
            }
            3..=5 => (RETURNING.to_vec(), Some(true), few),
            6 => (all(), None, among(1)),
            7 => (vec![AtomicOp::Store], Some(false), few),
            // So few units share a word that every order of their operations can be tried.
            _ => (all(), None, among(random.next_of(&[2, 3]))),
        };
        regions.push(CounterRegion {
            memory,
            start: end_of(&regions, memory),
            word_count,
            ops,
            notes,
            sharing_count,
        });
    }
    regions
}

/// Returns how a program stores to rows, or `None` if it has no such stores.
fn row_style_of(launch: &Launch) -> Option<RowStyle> {
    let number = launch.contents_seed / (4 * PROGRAMS_PER_SPAN);
    let mut random = Random::from_seed(launch.contents_seed.rotate_left(29));
    number.is_multiple_of(PROGRAMS_PER_ROW).then(|| RowStyle {
        multiple: random.next_of(&[4, 4, 2, 1]),
        is_output_whole: !random.next_one_in(4),
        is_alone: !random.next_one_in(3),
        random,
    })
}

/// Creates a statement that stores `values` to consecutive elements, starting at `place`.
fn whole((place, values): (Place, Vec<Expr>)) -> Statement {
    Statement::StoreRow {
        place,
        skipped: 0,
        values,
    }
}

/// Returns `block` without the stores of single elements to `binding`.
fn without_stores(block: Vec<Statement>, binding: Binding) -> Vec<Statement> {
    let is_kept = |statement: &Statement| match statement {
        Statement::Store { place, .. } => place.binding() != binding,
        _ => true,
    };
    let statements = block.into_iter().filter(is_kept);
    let statements = statements.map(|statement| match statement {
        Statement::If {
            condition,
            then,
            otherwise,
        } => Statement::If {
            condition,
            then: without_stores(then, binding),
            otherwise: without_stores(otherwise, binding),
        },
        Statement::For {
            id,
            start,
            end,
            step,
            body,
        } => Statement::For {
            id,
            start,
            end,
            step,
            body: without_stores(body, binding),
        },
        Statement::While { id, end, body } => Statement::While {
            id,
            end,
            body: without_stores(body, binding),
        },
        still => still,
    });
    statements.collect()
}

/// Returns rows that include every unit along x.
fn whole_rows(launch: &Launch) -> Partition {
    Partition::Rows {
        width: launch.cube_count[0] * launch.cube_dim[0],
    }
}

/// Creates a launch without bindings, usually with few units. How atomic operations run depends on
/// the number of units, so large launches are more common with `atomics`.
fn launch_of(random: &mut Random, atomics: bool) -> Launch {
    let is_large = random.next_one_in(if atomics { 8 } else { 20 });
    let small = |random: &mut Random| random.next_of(&[1, 1, 1, 2, 3]);
    let (cube_dim, cube_count) = match is_large {
        true => (
            [random.next_of(&[16, 64]), 1, 1],
            [random.next_below(40) + 1, 1, 1],
        ),
        false => (
            [random.next_below(8) + 1, small(random), small(random)],
            [random.next_below(6) + 1, small(random), small(random)],
        ),
    };
    let nothing = Slice {
        buffer: 0,
        start_word: 0,
        element_count: 0,
        lanes: 1,
    };
    Launch {
        cube_dim,
        cube_count,
        scalar: random.next_of(&[0, 1, 2, 3, 5, 100, u32::MAX]),
        contents_seed: random.next_word().into(),
        slices: [nothing; 6],
        spare_words: 0,
    }
}
