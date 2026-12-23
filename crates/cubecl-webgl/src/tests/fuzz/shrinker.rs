//! Shrinks a failing case.

use super::{
    generator::Case,
    launch::Launch,
    program::{
        AtomicStep, BinaryKind, BoundsKind, Condition, Expr, Owner, Place, Program, Statement,
        with_numbers,
    },
};

/// Maximum number of cases to try.
const MAX_TRIES: usize = 3000;

/// Shrinks failing cases.
#[derive(Debug, Default)]
pub struct Shrinker {
    tries: usize,
}

impl Shrinker {
    /// Returns the smallest case found, starting from `case`, that still `fails`.
    pub fn shrink(mut self, case: Case, fails: impl Fn(&Case) -> bool) -> Case {
        let mut smallest = case;
        while let Some(smaller) = self.step(&smallest, &fails) {
            smallest = smaller;
        }
        smallest
    }
}

impl Shrinker {
    fn step(&mut self, case: &Case, fails: &impl Fn(&Case) -> bool) -> Option<Case> {
        let programs = smaller_programs(&case.program).map(|program| Case {
            program,
            launch: case.launch.clone(),
        });
        let launches = smaller_launches(&case.launch).into_iter().map(|launch| {
            let mut program = case.program.clone();
            program.cube_units = launch.cube_units();
            Case { program, launch }
        });
        programs.chain(launches).find(|smaller| {
            self.tries += 1;
            self.tries < MAX_TRIES && smaller != case && fails(smaller)
        })
    }
}

fn smaller_programs(program: &Program) -> impl Iterator<Item = Program> {
    let blocks = smaller_blocks(&program.body);
    let numbers = smaller_numbers(&program.body);
    let bodies = blocks.into_iter().chain(numbers);
    bodies.filter(|body| compiles(body)).map(|body| Program {
        body,
        ..program.clone()
    })
}

/// Returns whether CubeCL compiles `block`. It panics on a division by a constant zero, even in
/// code that no unit reaches.
fn compiles(block: &[Statement]) -> bool {
    use BinaryKind::{Div, Rem, SignedDiv, SignedRem};
    let mut compiles = true;
    with_numbers(block, &mut |expr| {
        if let Expr::Binary(Div | Rem | SignedDiv | SignedRem, _, divisor) = &expr {
            compiles &= **divisor != Expr::Constant(0);
        }
        expr
    });
    compiles
}

fn smaller_launches(launch: &Launch) -> Vec<Launch> {
    let mut smaller = Vec::new();
    for axis in 0..3 {
        for extent in [1, launch.cube_dim[axis] / 2, launch.cube_dim[axis] - 1] {
            let mut next = launch.clone();
            next.cube_dim[axis] = extent.max(1);
            smaller.push(next);
        }
        for extent in [1, launch.cube_count[axis] / 2, launch.cube_count[axis] - 1] {
            let mut next = launch.clone();
            next.cube_count[axis] = extent.max(1);
            smaller.push(next);
        }
    }
    for binding in 0..launch.slices.len() {
        let is_shared = |slice: &super::launch::Slice| slice.buffer != binding;
        if launch
            .slices
            .iter()
            .filter(|slice| !is_shared(slice))
            .count()
            == 1
        {
            let mut next = launch.clone();
            next.slices[binding].start_word = 0;
            smaller.push(next);
        }
        for lanes in [1, 2] {
            let mut next = launch.clone();
            next.slices[binding].lanes = lanes.min(next.slices[binding].lanes);
            smaller.push(next);
        }
    }
    let mut next = launch.clone();
    next.spare_words = 0;
    smaller.push(next);
    let mut next = launch.clone();
    next.scalar = 0;
    smaller.push(next);
    smaller
}

/// Returns copies of `block` in which one statement is removed or replaced by a smaller one.
fn smaller_blocks(block: &[Statement]) -> Vec<Vec<Statement>> {
    let mut smaller = Vec::new();
    let mut replace = |at: usize, with: Vec<Statement>| {
        let mut next = block.to_vec();
        next.splice(at..=at, with);
        smaller.push(next);
    };
    for (at, statement) in block.iter().enumerate() {
        replace(at, Vec::new());
        match statement {
            Statement::If {
                condition,
                then,
                otherwise,
            } => {
                // Keep blocks with a `Terminate`. CubeCL checks whether a unit has ended after
                // nested blocks and in each loop iteration, so in the outer block the next
                // statements would still run.
                for inner in [then, otherwise] {
                    if !inner.contains(&Statement::Terminate) {
                        replace(at, inner.clone());
                    }
                }
                let mut with = |condition: &Condition, then: &[Statement], other: &[Statement]| {
                    let smaller = Statement::If {
                        condition: condition.clone(),
                        then: then.to_vec(),
                        otherwise: other.to_vec(),
                    };
                    replace(at, vec![smaller]);
                };
                for smaller in smaller_blocks(then) {
                    with(condition, &smaller, otherwise);
                }
                for smaller in smaller_blocks(otherwise) {
                    with(condition, then, &smaller);
                }
                for smaller in smaller_conditions(condition) {
                    with(&smaller, then, otherwise);
                }
            }
            Statement::For {
                id,
                start,
                end,
                step,
                body,
            } => {
                replace(at, without_loop(body, *id));
                for body in smaller_blocks(body) {
                    let (start, end) = (start.clone(), end.clone());
                    let smaller = Statement::For {
                        id: *id,
                        start,
                        end,
                        step: *step,
                        body,
                    };
                    replace(at, vec![smaller]);
                }
            }
            Statement::While { id, end, body } => {
                replace(at, without_loop(body, *id));
                for body in smaller_blocks(body) {
                    let end = end.clone();
                    replace(at, vec![Statement::While { id: *id, end, body }]);
                }
            }
            Statement::Atomic(step) if step.variable.is_some() => {
                let step = AtomicStep {
                    variable: None,
                    ..step.clone()
                };
                replace(at, vec![Statement::Atomic(step)]);
            }
            Statement::StoreRow {
                place,
                skipped,
                values,
            } if values.len() > 1 => {
                let smaller = Statement::StoreRow {
                    place: plain(place),
                    skipped: *skipped,
                    values: values[..values.len() - 1].to_vec(),
                };
                replace(at, vec![smaller]);
            }
            Statement::Store {
                place,
                value,
                bounds,
            } => {
                let mut with = |place: Place, bounds: BoundsKind| {
                    let value = value.clone();
                    let smaller = Statement::Store {
                        place,
                        value,
                        bounds,
                    };
                    replace(at, vec![smaller]);
                };
                with(plain(place), *bounds);
                with(place.clone(), BoundsKind::Trusted);
            }
            _ => {}
        }
    }
    smaller
}

/// Returns `place` in its plainest form: owned by this unit and without a slice.
fn plain(place: &Place) -> Place {
    match place.clone() {
        Place::Owned {
            binding,
            partition,
            item,
            ..
        } => Place::Owned {
            binding,
            partition,
            owner: Owner::Me,
            item,
            is_sliced: false,
        },
        other => other,
    }
}

/// Returns the `body` of a loop without its `Break` and `Continue` statements.
fn without_jumps(body: &[Statement]) -> Vec<Statement> {
    let kept = body
        .iter()
        .filter(|statement| !matches!(statement, Statement::Break | Statement::Continue));
    let kept = kept.map(|statement| match statement {
        Statement::If {
            condition,
            then,
            otherwise,
        } => Statement::If {
            condition: condition.clone(),
            then: without_jumps(then),
            otherwise: without_jumps(otherwise),
        },
        other => other.clone(),
    });
    kept.collect()
}

/// Returns the `body` of the loop `id` as a block that runs once, with zero as the loop's variable.
fn without_loop(body: &[Statement], id: u32) -> Vec<Statement> {
    with_numbers(
        &without_jumps(body),
        &mut |expr| match expr == Expr::Loop(id) {
            true => Expr::Constant(0),
            false => expr,
        },
    )
}

fn smaller_conditions(condition: &Condition) -> Vec<Condition> {
    match condition {
        Condition::And(a, b) | Condition::Or(a, b) => vec![(**a).clone(), (**b).clone()],
        Condition::Not(a) => vec![(**a).clone()],
        Condition::Compare(..) => Vec::new(),
    }
}

/// Returns copies of `block` in which one expression is replaced by a constant or a part of it.
fn smaller_numbers(block: &[Statement]) -> impl Iterator<Item = Vec<Statement>> {
    let mut count = 0;
    let mut parts = Vec::new();
    with_numbers(block, &mut |expr| {
        let is_plain = matches!(expr, Expr::Constant(0));
        let smaller = parts_of(&expr);
        if !is_plain {
            parts.push((count, Expr::Constant(0)));
            if expr != Expr::Constant(1) {
                parts.push((count, Expr::Constant(1)));
            }
        }
        parts.extend(smaller.into_iter().map(|part| (count, part)));
        count += 1;
        expr
    });
    let block = block.to_vec();
    parts.into_iter().map(move |(chosen, part)| {
        let mut at = 0;
        with_numbers(&block, &mut |expr| {
            at += 1;
            match at - 1 == chosen {
                true => part.clone(),
                false => expr,
            }
        })
    })
}

fn parts_of(expr: &Expr) -> Vec<Expr> {
    match expr {
        Expr::Binary(_, a, b) | Expr::Select(_, a, b) => vec![(**a).clone(), (**b).clone()],
        Expr::Array(index) => vec![(**index).clone()],
        Expr::Load { place, lane } => vec![Expr::Load {
            place: Box::new(plain(place)),
            lane: lane / 2,
        }],
        _ => Vec::new(),
    }
}
