//! Expands a [`Program`] into a kernel.

use std::collections::HashMap;

use cubecl_core::{self as cubecl, ir::Scope, prelude::*};

use super::program::{
    AtomicMemory, AtomicOp, AtomicStep, BinaryKind, Binding, BoundsKind, ComparisonKind, Condition,
    Expr, LANE_STEP, Owner, Partition, Place, Position, Program, SharedPlace, Statement,
    loads_from,
};
use crate::tests::fuzz::interpreter::meets;

/// Runs `program`.
#[cube(launch, launch_unchecked)]
pub fn fuzz_kernel<A: Size, B: Size, C: Size>(
    table: &[u32],
    input: &[Vector<u32, A>],
    in_place: &mut [Vector<u32, B>],
    output: &mut [Vector<u32, C>],
    counters: &[Atomic<u32>],
    notes: &mut [u32],
    scalar: u32,
    #[comptime] program: Program,
) {
    run_program::<A, B, C>(
        table, input, in_place, output, counters, notes, scalar, program,
    );
}

/// Runs the body of `program`. Its expansion is written by hand, since it depends on a value.
#[allow(unused_variables, dead_code, clippy::too_many_arguments)]
fn run_program<A: Size, B: Size, C: Size>(
    table: &[u32],
    input: &[Vector<u32, A>],
    in_place: &mut [Vector<u32, B>],
    output: &mut [Vector<u32, C>],
    counters: &[Atomic<u32>],
    notes: &mut [u32],
    scalar: u32,
    program: Program,
) {
    unreachable!("a kernel should be expanded")
}

type Number = NativeExpand<u32>;
type Truth = NativeExpand<bool>;
type Buffer<N> = NativeExpand<[Vector<u32, N>]>;

mod run_program {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    pub fn expand<A: Size, B: Size, C: Size>(
        scope: &Scope,
        table: &NativeExpand<[u32]>,
        input: &Buffer<A>,
        in_place: &mut Buffer<B>,
        output: &mut Buffer<C>,
        counters: &NativeExpand<[Atomic<u32>]>,
        notes: &mut NativeExpand<[u32]>,
        scalar: Number,
        program: Program,
    ) {
        let shared_length = (program.cube_units * program.shared_items) as usize;
        let mut expander = Expander {
            table,
            input,
            in_place,
            output,
            counters,
            notes,
            note_count: RuntimeCell::<u32>::__expand_new(scope, constant(scope, 0)),
            shared_counters: (program.shared_counters > 0).then(|| {
                let length = program.shared_counters as usize;
                Shared::<[Atomic<u32>]>::__expand_new_slice(scope, length)
            }),
            scalar,
            variables: (0..program.variable_count)
                .map(|_| RuntimeCell::<u32>::__expand_new(scope, constant(scope, 0)))
                .collect(),
            array: (program.array_length > 0)
                .then(|| Array::<u32>::__expand_new(scope, program.array_length as usize)),
            shared: (shared_length > 0)
                .then(|| Shared::<[u32]>::__expand_new_slice(scope, shared_length)),
            loops: HashMap::new(),
            syncs_storage: (loads_from(&program.body, Binding::InPlace) || program.notes > 0)
                && meets(&program.body),
            program: &program,
        };
        expander.block(scope, &program.body);
    }
}

fn constant(scope: &Scope, number: u32) -> Number {
    number.__expand_runtime_method(scope)
}

struct Expander<'a, A: Size, B: Size, C: Size> {
    table: &'a NativeExpand<[u32]>,
    input: &'a Buffer<A>,
    in_place: &'a mut Buffer<B>,
    output: &'a mut Buffer<C>,
    counters: &'a NativeExpand<[Atomic<u32>]>,
    notes: &'a mut NativeExpand<[u32]>,
    note_count: RuntimeCellExpand<u32>,
    shared_counters: Option<SharedExpand<[Atomic<u32>]>>,
    scalar: Number,
    variables: Vec<RuntimeCellExpand<u32>>,
    array: Option<NativeExpand<Array<u32>>>,
    shared: Option<SharedExpand<[u32]>>,
    /// The variable of each enclosing loop, by the loop's id.
    loops: HashMap<u32, Number>,
    syncs_storage: bool,
    program: &'a Program,
}

impl<A: Size, B: Size, C: Size> Expander<'_, A, B, C> {
    fn block(&mut self, scope: &Scope, block: &[Statement]) {
        for statement in block {
            self.statement(scope, statement);
        }
    }

    fn atomic(&mut self, scope: &Scope, step: &AtomicStep) {
        let numbers = [&step.index, &step.value, &step.compare];
        let [index, value, compare] = numbers.map(|expr| self.number(scope, expr));
        let returned = match step.memory {
            AtomicMemory::Counters => {
                let word = counter::expand(scope, self.counters, index);
                atomic(scope, step.op, word, value, compare)
            }
            AtomicMemory::Shared => {
                let shared = self.shared_counters.as_ref();
                let shared = shared.expect("the program should share counters");
                let length = self.program.shared_counters;
                let word = shared_counter::expand(scope, shared, index, length);
                atomic(scope, step.op, word, value, compare)
            }
        };
        if step.is_noted {
            let count = self.note_count.__expand_read_method(scope);
            note::expand(scope, self.notes, count, returned, self.program.notes);
            let next = add::expand(scope, count, constant(scope, 1));
            self.note_count.__expand_store_method(scope, next);
        }
        if let Some(variable) = step.variable {
            self.variables[variable as usize].__expand_store_method(scope, returned);
        }
    }

    fn statement(&mut self, scope: &Scope, statement: &Statement) {
        match statement {
            Statement::Atomic(step) => self.atomic(scope, step),
            Statement::Assign { variable, value } => {
                let value = self.number(scope, value);
                self.variables[*variable as usize].__expand_store_method(scope, value);
            }
            Statement::SetArray { index, value } => {
                let index = self.number(scope, index);
                let value = self.number(scope, value);
                let length = self.program.array_length;
                let array = self
                    .array
                    .as_mut()
                    .expect("the program should have an array");
                set_array::expand(scope, array, index, value, length);
            }
            Statement::Store {
                place,
                value,
                bounds,
            } => {
                let (base, offset) = self.element(scope, place);
                let value = self.number(scope, value);
                let is_sliced = matches!(
                    place,
                    Place::Owned {
                        is_sliced: true,
                        ..
                    }
                );
                let items = self.program.items;
                let how = StoreForm {
                    bounds: *bounds,
                    is_sliced,
                    items,
                };
                match place.binding() {
                    Binding::InPlace => {
                        store::expand::<B>(scope, self.in_place, base, offset, value, how)
                    }
                    Binding::Output => {
                        store::expand::<C>(scope, self.output, base, offset, value, how)
                    }
                    _ => panic!("nothing stores to it"),
                }
            }
            Statement::StoreRow {
                place,
                skipped,
                values,
            } => {
                let (base, offset) = self.element(scope, place);
                let first = binary(scope, BinaryKind::Add, base, offset);
                for (at, value) in (*skipped..).zip(values) {
                    let value = self.number(scope, value);
                    let at = constant(scope, at);
                    self.store_plainly(scope, place.binding(), (first, at), value);
                }
            }
            Statement::StoreShared { place, value } => {
                let index = self.shared_index(scope, place);
                let value = self.number(scope, value);
                let shared = self
                    .shared
                    .as_mut()
                    .expect("the program should share memory");
                store_shared::expand(scope, shared, index, value);
            }
            Statement::If {
                condition,
                then,
                otherwise,
            } => {
                let condition = self.condition(scope, condition);
                match otherwise.is_empty() {
                    true => {
                        branch::if_expand(scope, condition, false, |scope| self.block(scope, then))
                    }
                    false => {
                        let arms = branch::if_else_expand(scope, condition, false, |scope| {
                            self.block(scope, then)
                        });
                        arms.or_else(scope, |scope| self.block(scope, otherwise));
                    }
                }
            }
            Statement::For {
                id,
                start,
                end,
                step,
                body,
            } => {
                let (start, end) = (self.number(scope, start), self.number(scope, end));
                let range = RangeExpand::<u32>::new(start, end);
                let mut each = |scope: &Scope, variable: Number| {
                    self.loops.insert(*id, variable);
                    self.block(scope, body);
                };
                match step {
                    1 => branch::for_expand(scope, range, false, &mut each),
                    _ => {
                        let range = range.__expand_step_by_method(scope, *step);
                        branch::for_expand(scope, range, false, &mut each);
                    }
                }
            }
            Statement::While { id, end, body } => {
                let counter = RuntimeCell::<u32>::__expand_new(scope, constant(scope, 0));
                branch::loop_expand(scope, |scope| {
                    let count = counter.__expand_read_method(scope);
                    let end = self.number(scope, end);
                    let is_over = greater_equal::expand(scope, count, end);
                    branch::if_expand(scope, is_over, false, branch::break_expand);
                    let next = add::expand(scope, count, constant(scope, 1));
                    counter.__expand_store_method(scope, next);
                    self.loops.insert(*id, count);
                    self.block(scope, body);
                });
            }
            Statement::Break => branch::break_expand(scope),
            Statement::Continue => branch::continue_expand(scope),
            Statement::Terminate => branch::terminate_expand(scope),
            Statement::Barrier => match self.syncs_storage {
                true => sync_storage::expand(scope),
                false => sync_cube::expand(scope),
            },
        }
    }

    fn number(&mut self, scope: &Scope, expr: &Expr) -> Number {
        match expr {
            Expr::Constant(number) => constant(scope, *number),
            Expr::Scalar => self.scalar,
            Expr::Length(Binding::Table) => length::expand::<Const<1>>(scope, scalars(self.table)),
            Expr::Length(Binding::Input) => length::expand::<A>(scope, self.input),
            Expr::Length(Binding::InPlace) => length::expand::<B>(scope, self.in_place),
            Expr::Length(Binding::Output) => length::expand::<C>(scope, self.output),
            Expr::Length(Binding::Counters | Binding::Notes) => panic!("nothing asks"),
            Expr::CubeDim => CUBE_DIM::expand(scope),
            Expr::Position(position) => position_number(scope, *position),
            Expr::Loop(id) => self.loops[id],
            Expr::Variable(variable) => {
                self.variables[*variable as usize].__expand_read_method(scope)
            }
            Expr::Array(index) => {
                let index = self.number(scope, index);
                let length = self.program.array_length;
                let array = self
                    .array
                    .as_ref()
                    .expect("the program should have an array");
                get_array::expand(scope, array, index, length)
            }
            Expr::Load { place, lane } => self.load(scope, place, *lane),
            Expr::Shared(place) => {
                let index = self.shared_index(scope, place);
                let shared = self
                    .shared
                    .as_ref()
                    .expect("the program should share memory");
                load_shared::expand(scope, shared, index)
            }
            Expr::Binary(kind, a, b) => {
                let (a, b) = (self.number(scope, a), self.number(scope, b));
                binary(scope, *kind, a, b)
            }
            Expr::Select(condition, a, b) => {
                let condition = self.condition(scope, condition);
                let (a, b) = (self.number(scope, a), self.number(scope, b));
                select::expand(scope, condition, a, b)
            }
        }
    }

    fn condition(&mut self, scope: &Scope, condition: &Condition) -> Truth {
        match condition {
            Condition::Compare(kind, a, b) => {
                let (a, b) = (self.number(scope, a), self.number(scope, b));
                let compare = match kind {
                    ComparisonKind::Less => less::expand,
                    ComparisonKind::LessEqual => less_equal::expand,
                    ComparisonKind::Greater => greater::expand,
                    ComparisonKind::GreaterEqual => greater_equal::expand,
                    ComparisonKind::Equal => equal::expand,
                    ComparisonKind::NotEqual => not_equal::expand,
                    ComparisonKind::SignedLess => signed_less::expand,
                    ComparisonKind::SignedGreaterEqual => signed_greater_equal::expand,
                };
                compare(scope, a, b)
            }
            Condition::And(a, b) => {
                let (a, b) = (self.condition(scope, a), self.condition(scope, b));
                both::expand(scope, a, b)
            }
            Condition::Or(a, b) => {
                let (a, b) = (self.condition(scope, a), self.condition(scope, b));
                either::expand(scope, a, b)
            }
            Condition::Not(a) => {
                let a = self.condition(scope, a);
                not::expand(scope, a)
            }
        }
    }

    fn load(&mut self, scope: &Scope, place: &Place, lane: u32) -> Number {
        let (base, offset) = self.element(scope, place);
        let is_sliced = matches!(
            place,
            Place::Owned {
                is_sliced: true,
                ..
            }
        );
        let items = is_sliced.then_some(self.program.items);
        match place.binding() {
            Binding::Table => {
                load::expand::<Const<1>>(scope, scalars(self.table), base, offset, lane, items)
            }
            Binding::Input => load::expand::<A>(scope, self.input, base, offset, lane, items),
            Binding::InPlace => load::expand::<B>(scope, self.in_place, base, offset, lane, items),
            Binding::Output | Binding::Counters | Binding::Notes => {
                panic!("nothing loads from it")
            }
        }
    }

    /// Returns the number of the owning unit. For rows and columns, this is its rank in their
    /// order.
    fn owner_number(&mut self, scope: &Scope, partition: Partition, owner: &Owner) -> Number {
        let number = match owner {
            Owner::Me => position_number(scope, Position::Absolute),
            Owner::MeFromParts => position_from_parts::expand(scope),
            Owner::Neighbour(place) => {
                let place = self.number(scope, place);
                neighbour::expand(scope, place)
            }
        };
        match partition {
            Partition::Rows { width } => row_rank_of::expand(scope, number, width),
            Partition::Columns => column_rank_of::expand(scope, number),
            _ => number,
        }
    }

    /// Returns the index of the element at `place` as a base and an offset to add.
    fn element(&mut self, scope: &Scope, place: &Place) -> (Number, Number) {
        match place {
            Place::Owned {
                partition,
                owner,
                item,
                ..
            } => {
                let owner = match (*partition, owner) {
                    (Partition::Rows { width }, Owner::Me) => row_rank::expand(scope, width),
                    (Partition::Columns, Owner::Me) => column_rank::expand(scope),
                    (_, owner) => self.owner_number(scope, *partition, owner),
                };
                let item = self.number(scope, item);
                let items = self.program.items;
                let base = match partition {
                    Partition::Block | Partition::Rows { .. } => {
                        block_start::expand(scope, owner, items)
                    }
                    Partition::Interleaved | Partition::Columns => owner,
                    Partition::Reversed => reversed_start::expand(scope, owner, items),
                    Partition::Permuted => {
                        let zero = constant(scope, 0);
                        let table = scalars(self.table);
                        let owner = load::expand::<Const<1>>(scope, table, owner, zero, 0, None);
                        block_start::expand(scope, owner, items)
                    }
                };
                let offset = match partition {
                    Partition::Interleaved | Partition::Columns => unit_stride::expand(scope, item),
                    _ => item,
                };
                (base, offset)
            }
            Place::Wrapped { binding, index } => {
                let index = self.number(scope, index);
                let length = self.number(scope, &Expr::Length(*binding));
                let zero = constant(scope, 0);
                (binary(scope, BinaryKind::Rem, index, length), zero)
            }
            Place::Clamped { binding, index } => {
                let index = self.number(scope, index);
                let length = self.number(scope, &Expr::Length(*binding));
                let last = binary(scope, BinaryKind::Sub, length, constant(scope, 1));
                let zero = constant(scope, 0);
                (binary(scope, BinaryKind::Min, index, last), zero)
            }
        }
    }

    /// Stores `value` to the element of `binding` at the sum of both numbers, without checking
    /// bounds.
    fn store_plainly(
        &mut self,
        scope: &Scope,
        binding: Binding,
        (base, offset): (Number, Number),
        value: Number,
    ) {
        let how = StoreForm {
            bounds: BoundsKind::Trusted,
            is_sliced: false,
            items: self.program.items,
        };
        match binding {
            Binding::InPlace => store::expand::<B>(scope, self.in_place, base, offset, value, how),
            Binding::Output => store::expand::<C>(scope, self.output, base, offset, value, how),
            _ => panic!("nothing stores to it"),
        }
    }

    fn shared_index(&mut self, scope: &Scope, place: &SharedPlace) -> Number {
        let items = self.program.shared_items;
        match place {
            SharedPlace::Owned { partition, item } => {
                let item = self.number(scope, item);
                match partition {
                    Partition::Interleaved => shared_interleaved::expand(scope, item),
                    Partition::Reversed => shared_reversed::expand(scope, item, items),
                    Partition::Block
                    | Partition::Permuted
                    | Partition::Rows { .. }
                    | Partition::Columns => shared_block::expand(scope, item, items),
                }
            }
            SharedPlace::Wrapped(index) => {
                let index = self.number(scope, index);
                let length = constant(scope, items * self.program.cube_units);
                binary(scope, BinaryKind::Rem, index, length)
            }
        }
    }
}

/// Returns `table` as vectors with one lane.
fn scalars(table: &NativeExpand<[u32]>) -> &Buffer<Const<1>> {
    // SAFETY: a vector with one lane has the same representation as a scalar.
    unsafe { table.as_type_ref_unchecked() }
}

fn position_number(scope: &Scope, position: Position) -> Number {
    match position {
        Position::Absolute => absolute_position::expand(scope),
        Position::AbsoluteX => ABSOLUTE_POS_X::expand(scope),
        Position::AbsoluteY => ABSOLUTE_POS_Y::expand(scope),
        Position::Unit => UNIT_POS::expand(scope),
        Position::UnitX => UNIT_POS_X::expand(scope),
        Position::UnitY => UNIT_POS_Y::expand(scope),
        Position::Cube => cube_position::expand(scope),
        Position::CubeX => CUBE_POS_X::expand(scope),
        Position::CubeY => CUBE_POS_Y::expand(scope),
    }
}

fn binary(scope: &Scope, kind: BinaryKind, a: Number, b: Number) -> Number {
    let combine = match kind {
        BinaryKind::Add => add::expand,
        BinaryKind::Sub => sub::expand,
        BinaryKind::Mul => mul::expand,
        BinaryKind::Div => div::expand,
        BinaryKind::Rem => rem::expand,
        BinaryKind::Min => smaller::expand,
        BinaryKind::Max => larger::expand,
        BinaryKind::And => bits_and::expand,
        BinaryKind::Or => bits_or::expand,
        BinaryKind::Xor => bits_xor::expand,
        BinaryKind::ShiftLeft => shift_left::expand,
        BinaryKind::ShiftRight => shift_right::expand,
        BinaryKind::SignedMin => signed_smaller::expand,
        BinaryKind::SignedMax => signed_larger::expand,
        BinaryKind::SignedDiv => signed_div::expand,
        BinaryKind::SignedRem => signed_rem::expand,
    };
    combine(scope, a, b)
}

/// Applies `op` to `word` and returns the result.
fn atomic(
    scope: &Scope,
    op: AtomicOp,
    word: &NativeExpand<Atomic<u32>>,
    value: Number,
    compare: Number,
) -> Number {
    let expand = match op {
        AtomicOp::Load => load_counter::expand,
        AtomicOp::Store => store_counter::expand,
        AtomicOp::Exchange => exchange_counter::expand,
        AtomicOp::CompareExchange => compare_exchange_counter::expand,
        AtomicOp::Add => add_to_counter::expand,
        AtomicOp::Sub => sub_from_counter::expand,
        AtomicOp::Min => min_counter::expand,
        AtomicOp::Max => max_counter::expand,
        AtomicOp::And => and_counter::expand,
        AtomicOp::Or => or_counter::expand,
        AtomicOp::Xor => xor_counter::expand,
    };
    expand(scope, word, value, compare)
}

/// Defines functions that apply an atomic operation to a counter.
macro_rules! of_counter {
    ($($name:ident: $word:ident, $value:ident, $compare:ident => $body:block)*) => {$(
        #[cube]
        #[allow(unused_variables)]
        fn $name($word: &Atomic<u32>, $value: u32, $compare: u32) -> u32 $body
    )*};
}

of_counter! {
    load_counter: word, value, compare => { word.load() }
    store_counter: word, value, compare => { word.store(value); value }
    exchange_counter: word, value, compare => { word.exchange(value) }
    compare_exchange_counter: word, value, compare => { word.compare_exchange_weak(compare, value) }
    add_to_counter: word, value, compare => { word.fetch_add(value) }
    sub_from_counter: word, value, compare => { word.fetch_sub(value) }
    min_counter: word, value, compare => { word.fetch_min(value) }
    max_counter: word, value, compare => { word.fetch_max(value) }
    and_counter: word, value, compare => { word.fetch_and(value) }
    or_counter: word, value, compare => { word.fetch_or(value) }
    xor_counter: word, value, compare => { word.fetch_xor(value) }
}

#[cube]
fn counter(counters: &[Atomic<u32>], index: u32) -> &Atomic<u32> {
    &counters[(index % counters.len() as u32) as usize]
}

#[cube]
fn shared_counter(
    counters: &Shared<[Atomic<u32>]>,
    index: u32,
    #[comptime] length: u32,
) -> &Atomic<u32> {
    &counters[(index % length) as usize]
}

/// Records the value that an atomic operation returned, if the unit has room for it.
#[cube]
fn note(notes: &mut [u32], count: u32, returned: u32, #[comptime] room: u32) {
    if count < room {
        notes[(ABSOLUTE_POS as u32 * room + count) as usize] = returned;
    }
}

/// How a store is expanded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct StoreForm {
    bounds: BoundsKind,
    is_sliced: bool,
    items: u32,
}

#[cube]
fn store<N: Size>(
    buffer: &mut [Vector<u32, N>],
    base: u32,
    offset: u32,
    value: u32,
    #[comptime] form: StoreForm,
) {
    let mut lanes = Vector::<u32, N>::empty();
    #[unroll]
    for lane in 0..N::value() {
        lanes.insert(
            lane,
            value + comptime!((lane as u32).wrapping_mul(LANE_STEP)),
        );
    }
    if comptime!(form.bounds == BoundsKind::Skipped) {
        let at = (base + offset) as usize;
        if at < buffer.len() {
            buffer[at] = lanes;
        }
    } else if comptime!(form.bounds == BoundsKind::Clamped) {
        let at = (base + offset) as usize;
        buffer[at.min(buffer.len() - 1)] = lanes;
    } else if form.is_sliced {
        let start = base as usize;
        let own = &mut buffer[start..start + form.items as usize];
        own[offset as usize] = lanes;
    } else {
        buffer[(base + offset) as usize] = lanes;
    }
}

#[cube]
fn load<N: Size>(
    buffer: &[Vector<u32, N>],
    base: u32,
    offset: u32,
    #[comptime] lane: u32,
    #[comptime] sliced_items: Option<u32>,
) -> u32 {
    let lanes = N::value();
    let lane = comptime!(lane as usize % lanes);
    if let Some(items) = sliced_items {
        let start = base as usize;
        let own = &buffer[start..start + items as usize];
        own[offset as usize].extract(lane)
    } else {
        buffer[(base + offset) as usize].extract(lane)
    }
}

#[cube]
fn length<N: Size>(buffer: &[Vector<u32, N>]) -> u32 {
    buffer.len() as u32
}

#[cube]
fn set_array(array: &mut Array<u32>, index: u32, value: u32, #[comptime] length: u32) {
    array[(index % length) as usize] = value;
}

#[cube]
fn get_array(array: &Array<u32>, index: u32, #[comptime] length: u32) -> u32 {
    array[(index % length) as usize]
}

#[cube]
fn store_shared(shared: &mut Shared<[u32]>, index: u32, value: u32) {
    shared[index as usize] = value;
}

#[cube]
fn load_shared(shared: &Shared<[u32]>, index: u32) -> u32 {
    shared[index as usize]
}

#[cube]
fn absolute_position() -> u32 {
    ABSOLUTE_POS as u32
}

#[cube]
fn cube_position() -> u32 {
    CUBE_POS as u32
}

#[cube]
fn position_from_parts() -> u32 {
    CUBE_POS as u32 * CUBE_DIM + UNIT_POS
}

#[cube]
fn neighbour(place: u32) -> u32 {
    CUBE_POS as u32 * CUBE_DIM + place % CUBE_DIM
}

/// Returns the number of units along an axis of the launch.
#[cube]
fn units_along(cube_count: u32, cube_dim: u32) -> u32 {
    cube_count * cube_dim
}

#[cube]
fn row_rank(#[comptime] width: u32) -> u32 {
    let rows = units_along(CUBE_COUNT_Y, CUBE_DIM_Y);
    ABSOLUTE_POS_X + width * (ABSOLUTE_POS_Y + rows * ABSOLUTE_POS_Z)
}

#[cube]
fn column_rank() -> u32 {
    let rows = units_along(CUBE_COUNT_Y, CUBE_DIM_Y);
    let layers = units_along(CUBE_COUNT_Z, CUBE_DIM_Z);
    ABSOLUTE_POS_Z + layers * (ABSOLUTE_POS_Y + rows * ABSOLUTE_POS_X)
}

/// Returns the position of the unit `number` along x.
#[cube]
fn place_x(number: u32) -> u32 {
    let (cube, unit) = (number / CUBE_DIM, number % CUBE_DIM);
    cube % CUBE_COUNT_X * CUBE_DIM_X + unit % CUBE_DIM_X
}

/// Returns the position of the unit `number` along y.
#[cube]
fn place_y(number: u32) -> u32 {
    let (cube, unit) = (number / CUBE_DIM, number % CUBE_DIM);
    cube / CUBE_COUNT_X % CUBE_COUNT_Y * CUBE_DIM_Y + unit / CUBE_DIM_X % CUBE_DIM_Y
}

/// Returns the position of the unit `number` along z.
#[cube]
fn place_z(number: u32) -> u32 {
    let (cube, unit) = (number / CUBE_DIM, number % CUBE_DIM);
    cube / CUBE_COUNT_X / CUBE_COUNT_Y * CUBE_DIM_Z + unit / CUBE_DIM_X / CUBE_DIM_Y
}

#[cube]
fn row_rank_of(number: u32, #[comptime] width: u32) -> u32 {
    let rows = units_along(CUBE_COUNT_Y, CUBE_DIM_Y);
    place_x(number) + width * (place_y(number) + rows * place_z(number))
}

#[cube]
fn column_rank_of(number: u32) -> u32 {
    let rows = units_along(CUBE_COUNT_Y, CUBE_DIM_Y);
    let layers = units_along(CUBE_COUNT_Z, CUBE_DIM_Z);
    place_z(number) + layers * (place_y(number) + rows * place_x(number))
}

#[cube]
fn block_start(owner: u32, #[comptime] items: u32) -> u32 {
    owner * items
}

#[cube]
fn reversed_start(owner: u32, #[comptime] items: u32) -> u32 {
    counted_back(CUBE_COUNT as u32 * CUBE_DIM, owner) * items
}

#[cube]
fn counted_back(count: u32, place: u32) -> u32 {
    count - 1 - place
}

#[cube]
fn unit_stride(item: u32) -> u32 {
    item * (CUBE_COUNT as u32 * CUBE_DIM)
}

#[cube]
fn shared_block(item: u32, #[comptime] items: u32) -> u32 {
    UNIT_POS * items + item
}

#[cube]
fn shared_interleaved(item: u32) -> u32 {
    item * CUBE_DIM + UNIT_POS
}

#[cube]
fn shared_reversed(item: u32, #[comptime] items: u32) -> u32 {
    counted_back(CUBE_DIM, UNIT_POS) * items + item
}

/// Defines functions of two numbers.
macro_rules! of_two {
    ($($name:ident: $a:ident, $b:ident => $result:ty = $body:expr;)*) => {$(
        #[cube]
        fn $name($a: u32, $b: u32) -> $result {
            $body
        }
    )*};
}

of_two! {
    add: a, b => u32 = a + b;
    sub: a, b => u32 = a - b;
    mul: a, b => u32 = a * b;
    div: a, b => u32 = a / b;
    rem: a, b => u32 = a % b;
    smaller: a, b => u32 = a.min(b);
    larger: a, b => u32 = a.max(b);
    bits_and: a, b => u32 = a & b;
    bits_or: a, b => u32 = a | b;
    bits_xor: a, b => u32 = a ^ b;
    shift_left: a, b => u32 = a << b;
    shift_right: a, b => u32 = a >> b;
    signed_smaller: a, b => u32 = (a as i32).min(b as i32) as u32;
    signed_larger: a, b => u32 = (a as i32).max(b as i32) as u32;
    signed_div: a, b => u32 = (a as i32 / b as i32) as u32;
    signed_rem: a, b => u32 = (a as i32 % b as i32) as u32;
    less: a, b => bool = a < b;
    less_equal: a, b => bool = a <= b;
    greater: a, b => bool = a > b;
    greater_equal: a, b => bool = a >= b;
    equal: a, b => bool = a == b;
    not_equal: a, b => bool = a != b;
    signed_less: a, b => bool = (a as i32) < b as i32;
    signed_greater_equal: a, b => bool = a as i32 >= b as i32;
}

#[cube]
fn both(a: bool, b: bool) -> bool {
    a & b
}

#[cube]
fn either(a: bool, b: bool) -> bool {
    a | b
}

#[cube]
fn not(a: bool) -> bool {
    !a
}
