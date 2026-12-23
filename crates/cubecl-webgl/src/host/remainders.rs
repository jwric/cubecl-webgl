//! Sets of remainders modulo 4, the number of words in a texel.

use super::{HostValue, IntRange, Term};

/// Words per texel.
const DIVISOR: i128 = 4;
/// All remainders, one bit each.
const EVERY: u8 = 0b1111;

/// The remainders a number can have when it is divided by four.
///
/// # Guarantees
///
/// - Arithmetic keeps every remainder the exact result can have. Because 256, 65536 and 2^32 are
///   multiples of four, these include the remainders of a result that wraps at any of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Remainders {
    bits: u8,
}

impl Remainders {
    /// The remainders of an arbitrary number.
    pub const ANY: Self = Self { bits: EVERY };

    /// Returns the remainder of `number`.
    pub fn from_number(number: i128) -> Self {
        Self {
            bits: 1 << number.rem_euclid(DIVISOR),
        }
    }

    /// Returns the remainders of the numbers in `range`.
    pub fn from_range(range: IntRange) -> Self {
        let last = range.max.min(range.min.saturating_add(DIVISOR - 1));
        Self::gathered((range.min..=last).map(Self::from_number))
    }

    /// Returns the remainders of `n * step` for every `n >= 0`.
    pub fn from_steps(step: Self) -> Self {
        let every = 0..DIVISOR;
        Self::gathered(
            every.map(|times| step.combined(Self::from_number(times), u32::wrapping_mul)),
        )
    }

    /// Returns the remainders that `value` can have.
    pub fn from_value(value: &HostValue) -> Self {
        let rest = Self::from_range(value.rest());
        let sum = value.terms().iter().fold(rest, |sum, term| {
            sum.combined(Self::from_term(term), u32::wrapping_add)
        });
        let ceiling = value.ceiling().map(Self::from_range);
        ceiling.map_or(sum, |ceiling| sum.either(ceiling))
    }

    /// Returns whether every number with these remainders is a multiple of `word_count`, which must
    /// be 1, 2 or 4.
    pub fn are_multiples_of(&self, word_count: u32) -> bool {
        self.iter().all(|remainder| remainder % word_count == 0)
    }

    /// Returns the remainders of a number that has either set.
    pub fn either(self, other: Self) -> Self {
        Self {
            bits: self.bits | other.bits,
        }
    }

    /// Returns the remainders of a number that is known to have both sets.
    pub fn both(self, other: Self) -> Self {
        Self {
            bits: self.bits & other.bits,
        }
    }

    /// Returns the remainders of `operation` applied to two numbers with these sets.
    ///
    /// # Assumptions
    ///
    /// - The two lowest bits of the result of `operation` depend only on the two lowest bits of its
    ///   operands.
    pub fn combined(self, other: Self, operation: impl Fn(u32, u32) -> u32) -> Self {
        let pairs = self.iter().flat_map(|a| other.iter().map(move |b| (a, b)));
        Self::gathered(pairs.map(|(a, b)| Self::from_number(operation(a, b).into())))
    }
}

impl Remainders {
    /// Returns the remainders of the values that `term` can have.
    fn from_term(term: &Term) -> Self {
        let every = 0..term.count.clamp(1, DIVISOR);
        Self::gathered(every.map(|number| Self::from_number(number * term.stride)))
    }

    fn gathered(each: impl Iterator<Item = Self>) -> Self {
        each.fold(Self { bits: 0 }, Self::either)
    }

    fn iter(self) -> impl Iterator<Item = u32> + Clone {
        (0..DIVISOR as u32).filter(move |remainder| self.bits >> remainder & 1 == 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::Axis;

    fn of(numbers: impl IntoIterator<Item = i128>) -> Remainders {
        Remainders::gathered(numbers.into_iter().map(Remainders::from_number))
    }

    #[test]
    fn a_range_leaves_what_its_numbers_do() {
        for min in -9..9 {
            for max in min..min + 9 {
                let range = IntRange { min, max };
                assert_eq!(Remainders::from_range(range), of(min..=max), "{range:?}");
            }
        }
    }

    #[test]
    fn a_product_with_an_unknown_number_is_a_multiple_of_the_other() {
        let times =
            |factor| Remainders::ANY.combined(Remainders::from_number(factor), u32::wrapping_mul);
        let multiples = [1, 2, 3, 4, 6, 8].map(|factor| {
            let product = times(factor);
            [2, 4].map(|count| product.are_multiples_of(count))
        });
        let [none, two, four] = [[false, false], [true, false], [true, true]];
        assert_eq!(multiples, [none, two, none, four, two, four]);
    }

    #[test]
    fn a_difference_below_zero_leaves_what_it_does_once_wrapped() {
        let one = Remainders::from_number(1);
        let difference = one.combined(Remainders::from_number(3), u32::wrapping_sub);
        assert_eq!(difference, Remainders::from_number(1_i128 - 3));
        assert_eq!(
            difference,
            Remainders::from_number(1_u32.wrapping_sub(3).into())
        );
    }

    #[test]
    fn a_line_leaves_what_its_steps_reach() {
        let line = |stride, count| {
            let term = Term {
                axis: Axis::Unit(0),
                stride,
                count,
            };
            Remainders::from_value(&HostValue::from_terms([term]).add(&HostValue::exact(6)))
        };
        assert_eq!(line(4, 100), of([6]));
        assert_eq!(line(2, 100), of([6, 8]));
        assert_eq!(line(-3, 3), of([6, 3, 0]));
    }

    #[test]
    fn a_value_cut_off_leaves_what_its_ceiling_does_too() {
        let term = Term {
            axis: Axis::Unit(0),
            stride: 4,
            count: 10,
        };
        let cut = HostValue::from_terms([term]).min_with(&HostValue::exact(7));
        assert!(!Remainders::from_value(&cut).are_multiples_of(2));
    }
}
