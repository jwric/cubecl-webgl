//! Small programs that Apple's compiler miscompiled, along with tests of their parts.

use super::{
    generator::Case,
    launch::{Launch, Slice},
    program::{
        BinaryKind, Binding, BoundsKind, ComparisonKind, Condition, Expr, Owner, Partition, Place,
        Program, Statement,
    },
    runner::{Outcome, Runner},
};

fn binary(kind: BinaryKind, a: Expr, b: Expr) -> Expr {
    Expr::Binary(kind, Box::new(a), Box::new(b))
}

/// Loads the word of the input at `0 - back`, wrapped as a `u32` and taken modulo the length.
fn load(back: u32) -> Expr {
    let index = binary(BinaryKind::Sub, Expr::Constant(0), Expr::Constant(back));
    let binding = Binding::Input;
    Expr::Load {
        place: Box::new(Place::Wrapped { binding, index }),
        lane: 0,
    }
}

fn store(partition: Partition, item: Expr, value: Expr) -> Statement {
    Statement::Store {
        place: Place::Owned {
            binding: Binding::Output,
            partition,
            owner: Owner::Me,
            item,
            is_sliced: false,
        },
        value,
        bounds: BoundsKind::Trusted,
    }
}

/// Creates a case in which one unit runs `step`. Each slice is given as a buffer, a first word and
/// a number of elements.
fn case(step: Statement, scalar: u32, contents_seed: u64, slices: [(usize, u32, u32); 6]) -> Case {
    Case {
        program: Program {
            items: 4,
            shared_items: 0,
            shared_counters: 0,
            notes: 0,
            variable_count: 0,
            array_length: 0,
            is_checked: false,
            cube_units: 1,
            body: vec![step],
        },
        launch: Launch {
            cube_dim: [1; 3],
            cube_count: [1; 3],
            scalar,
            contents_seed,
            slices: slices.map(|(buffer, start_word, element_count)| Slice {
                buffer,
                start_word,
                element_count,
                lanes: 1,
            }),
            spare_words: 0,
        },
    }
}

/// Returns the cases with their names.
fn cases() -> Vec<(&'static str, Case)> {
    let length = || Expr::Length(Binding::Input);
    let first = |step| {
        let slices = [
            (0, 0, 30),
            (1, 0, 83),
            (2, 12, 24),
            (2, 36, 22),
            (4, 0, 1),
            (5, 0, 1),
        ];
        case(step, u32::MAX, 171_324_217, slices)
    };
    let second = |step| {
        let slices = [
            (0, 0, 74),
            (1, 0, 17),
            (2, 4, 256),
            (2, 20, 256),
            (4, 0, 1),
            (5, 0, 1),
        ];
        case(step, 0, 527_349_569, slices)
    };
    let kept = |value| store(Partition::Interleaved, Expr::Constant(0), value);
    let last = |back| binary(BinaryKind::Sub, Expr::Constant(0), Expr::Constant(back));
    let is_past = |value| Statement::If {
        condition: Condition::Compare(ComparisonKind::GreaterEqual, Expr::Constant(0), value),
        then: vec![kept(Expr::Scalar)],
        otherwise: Vec::new(),
    };
    let placed = |value| {
        let item = binary(BinaryKind::Rem, value, Expr::Constant(4));
        store(Partition::Rows { width: 24 }, item, Expr::Constant(0))
    };
    let mut cases = vec![
        ("a store if a word is zero", first(is_past(load(1)))),
        ("its length", first(kept(length()))),
        (
            "its place",
            first(kept(binary(BinaryKind::Rem, last(1), length()))),
        ),
        (
            "its quotient",
            first(kept(binary(BinaryKind::Div, last(1), length()))),
        ),
        ("its word", first(kept(load(1)))),
        (
            "a store if the scalar is zero",
            first(is_past(Expr::Scalar)),
        ),
        ("a store where a word says", second(placed(load(3)))),
        ("that length", second(kept(length()))),
        (
            "that place",
            second(kept(binary(BinaryKind::Rem, last(3), length()))),
        ),
        ("that word", second(kept(load(3)))),
    ];
    // These scalars are NaN when read as floats.
    for scalar in [i32::MAX as u32, u32::MAX - 1, u32::MAX] {
        let slices = [
            (0, 0, 30),
            (1, 0, 83),
            (2, 12, 24),
            (2, 36, 22),
            (4, 0, 1),
            (5, 0, 1),
        ];
        let place = binary(BinaryKind::Rem, last(1), length());
        let is_there = Condition::Compare(ComparisonKind::Equal, place, Expr::Constant(76));
        for condition in [is_there.clone(), Condition::Not(Box::new(is_there))] {
            let step = Statement::If {
                condition,
                then: vec![kept(Expr::Scalar)],
                otherwise: vec![kept(Expr::Constant(5))],
            };
            cases.push((
                "a scalar where a place is known",
                case(step, scalar, 171_324_217, slices),
            ));
        }
    }
    cases
}

#[test_log::test]
fn programs_apples_compiler_got_wrong_come_out_right() {
    const ROUNDS: usize = 3;
    let runner = Runner::new();
    let mut wrong = Vec::new();
    for (name, case) in cases() {
        for _ in 0..ROUNDS {
            let outcome = runner.run(&case).expect("CubeCL defines what it leaves");
            if outcome != Outcome::Same {
                wrong.push(format!("{name}: {outcome:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
