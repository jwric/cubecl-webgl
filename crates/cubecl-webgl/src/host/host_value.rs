//! Values that differ between units, as linear terms plus an interval.

use super::IntRange;

/// What a [`Term`] varies with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Axis {
    /// A digit of the unit's linear position. Digit 0 varies fastest.
    Unit(usize),
    /// The iteration of a loop.
    Loop(usize),
    /// The values the host gives to a phase word, one for each run of a piece of the kernel.
    Phase(usize),
}

/// `stride * i`, for an index `i` in `0..count` that is determined by `axis`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Term {
    /// What the index depends on.
    pub axis: Axis,
    /// Difference between consecutive indices.
    pub stride: i128,
    /// Number of index values.
    pub count: i128,
}

impl Term {
    /// Returns the smallest and largest value of the term.
    pub fn range(&self) -> IntRange {
        let end = self.stride * (self.count - 1).max(0);
        IntRange {
            min: end.min(0),
            max: end.max(0),
        }
    }
}

/// A sum of [`Term`]s and a rest that lies in an interval, optionally capped by a ceiling.
///
/// # Guarantees
///
/// - Arithmetic is conservative: the result covers every value the exact result can have. Whatever
///   can't be expressed as terms widens the rest.
/// - Terms are sorted by [`Axis`]. Each axis has at most one term, and no term is always zero.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HostValue {
    /// Sorted by [`Axis`].
    terms: Vec<Term>,
    low: i128,
    high: i128,
    ceiling: Option<IntRange>,
}

impl HostValue {
    /// Creates a value that is the same known number on every unit.
    pub fn exact(value: i128) -> Self {
        Self::between(IntRange {
            min: value,
            max: value,
        })
    }

    /// Creates an exact value from `word`, read as a type with the range `range`.
    pub fn from_word(word: u32, range: IntRange) -> Self {
        match range == IntRange::I32 {
            true => Self::exact((word as i32).into()),
            false => Self::exact(word.into()),
        }
    }

    /// Creates a value that can be any number in `range`.
    pub fn between(range: IntRange) -> Self {
        Self {
            terms: Vec::new(),
            low: range.min,
            high: range.max,
            ceiling: None,
        }
    }

    /// Creates the sum of `terms`, which must all have different axes.
    pub fn from_terms(terms: impl IntoIterator<Item = Term>) -> Self {
        let mut terms: Vec<Term> = terms
            .into_iter()
            .filter(|term| term.stride != 0 && term.count > 1)
            .collect();
        terms.sort_by_key(|term| term.axis);
        Self {
            terms,
            ..Self::exact(0)
        }
    }

    /// Returns the terms, sorted by axis.
    pub fn terms(&self) -> &[Term] {
        &self.terms
    }

    /// Returns the interval of the part that isn't covered by terms.
    pub fn rest(&self) -> IntRange {
        IntRange {
            min: self.low,
            max: self.high,
        }
    }

    /// Returns the interval that the cap on the value lies in, if it has one.
    pub fn ceiling(&self) -> Option<IntRange> {
        self.ceiling
    }

    /// Returns the number, if it is known and the same on every unit.
    pub fn as_exact(&self) -> Option<i128> {
        let range = self.range();
        (range.min == range.max).then_some(range.min)
    }

    /// Returns the range of the value.
    pub fn range(&self) -> IntRange {
        let sum = self.uncut_range();
        match self.ceiling {
            Some(ceiling) => IntRange {
                min: sum.min.min(ceiling.min),
                max: sum.max.min(ceiling.max),
            },
            None => sum,
        }
    }

    /// Returns the value without its ceiling, which may exceed the original.
    pub fn uncut(&self) -> Self {
        Self {
            ceiling: None,
            ..self.clone()
        }
    }

    /// Returns the value without the terms on axes that satisfy `is_left_out`.
    pub fn without(&self, is_left_out: impl Fn(Axis) -> bool) -> Self {
        let kept = self.terms.iter().filter(|term| !is_left_out(term.axis));
        Self {
            terms: kept.copied().collect(),
            ..self.clone()
        }
    }

    pub fn add(&self, other: &Self) -> Self {
        match (self.ceiling, other.ceiling) {
            (None, None) => Self {
                terms: merge(&self.terms, &other.terms),
                low: self.low + other.low,
                high: self.high + other.high,
                ceiling: None,
            },
            (Some(ceiling), None) if other.terms.is_empty() => self.shifted(ceiling, other),
            (None, Some(ceiling)) if self.terms.is_empty() => other.shifted(ceiling, self),
            _ => self.without_ceiling().add(&other.without_ceiling()),
        }
    }

    pub fn sub(&self, other: &Self) -> Self {
        self.add(&other.scaled(-1))
    }

    pub fn scaled(&self, factor: i128) -> Self {
        if self.ceiling.is_some() && factor <= 0 {
            return self.without_ceiling().scaled(factor);
        }
        let (low, high) = (self.low * factor, self.high * factor);
        let terms = self.terms.iter().map(|term| Term {
            stride: term.stride * factor,
            ..*term
        });
        Self {
            low: low.min(high),
            high: low.max(high),
            ceiling: self.ceiling.map(|ceiling| IntRange {
                min: ceiling.min * factor,
                max: ceiling.max * factor,
            }),
            ..Self::from_terms(terms)
        }
    }

    pub fn mul(&self, other: &Self) -> Self {
        match (self.as_exact(), other.as_exact()) {
            (_, Some(factor)) => self.scaled(factor),
            (Some(factor), None) => other.scaled(factor),
            (None, None) => {
                let (a, b) = (self.range(), other.range());
                let corners = [a.min * b.min, a.min * b.max, a.max * b.min, a.max * b.max];
                Self::hull(corners)
            }
        }
    }

    /// Divides by `divisor`, rounding toward zero.
    ///
    /// # Assumptions
    ///
    /// - `divisor` is positive.
    pub fn div(&self, divisor: i128) -> Self {
        match self.split(divisor) {
            Some((whole, _)) => Self {
                low: whole.low / divisor,
                high: whole.high / divisor,
                ..Self::from_terms(whole.terms.iter().map(|term| Term {
                    stride: term.stride / divisor,
                    ..*term
                }))
            },
            None => {
                let range = self.range();
                Self::hull([range.min / divisor, range.max / divisor])
            }
        }
    }

    /// Returns the remainder of [`div`](Self::div).
    ///
    /// # Assumptions
    ///
    /// - `divisor` is positive.
    pub fn rem(&self, divisor: i128) -> Self {
        match self.split(divisor) {
            Some((_, part)) => part,
            None => {
                let range = self.range();
                Self::hull([
                    range.min.max(1 - divisor).min(0),
                    range.max.min(divisor - 1).max(0),
                ])
            }
        }
    }

    /// Returns the smaller of two values. If it can be either one and only one has terms, the other
    /// becomes its ceiling.
    pub fn min_with(&self, other: &Self) -> Self {
        let (a, b) = (self.range(), other.range());
        if a.max <= b.min {
            return self.clone();
        }
        if b.max <= a.min {
            return other.clone();
        }
        match (self.terms.is_empty(), other.terms.is_empty()) {
            (false, true) => self.with_ceiling(b),
            (true, false) => other.with_ceiling(a),
            _ => Self::hull([a.min.min(b.min), a.max.min(b.max)]),
        }
    }

    /// Returns the larger of two values.
    pub fn max_with(&self, other: &Self) -> Self {
        let (a, b) = (self.range(), other.range());
        if a.min >= b.max {
            return self.clone();
        }
        if b.min >= a.max {
            return other.clone();
        }
        Self::hull([a.min.max(b.min), a.max.max(b.max)])
    }

    /// Returns a value that covers both `self` and `other`.
    pub fn either(&self, other: &Self) -> Self {
        if self.terms == other.terms && self.ceiling.is_none() && other.ceiling.is_none() {
            return Self {
                low: self.low.min(other.low),
                high: self.high.max(other.high),
                ..self.clone()
            };
        }
        let (a, b) = (self.range(), other.range());
        Self::hull([a.min.min(b.min), a.max.max(b.max)])
    }

    /// Converts to a type with the range `range`.
    ///
    /// The value is unchanged if it fits, with and without its ceiling. Otherwise the arithmetic
    /// may have wrapped, and the result is all of `range`.
    pub fn wrapped_to(self, range: IntRange) -> Self {
        match range.contains(&self.uncut_range()) && range.contains(&self.range()) {
            true => self,
            false => Self::between(range),
        }
    }
}

impl HostValue {
    fn hull<const N: usize>(numbers: [i128; N]) -> Self {
        Self::between(IntRange {
            min: numbers.into_iter().fold(i128::MAX, i128::min),
            max: numbers.into_iter().fold(i128::MIN, i128::max),
        })
    }

    /// Returns the range the value would have without its ceiling.
    fn uncut_range(&self) -> IntRange {
        let start = self.rest();
        self.terms
            .iter()
            .map(Term::range)
            .fold(start, |sum, term| IntRange {
                min: sum.min + term.min,
                max: sum.max + term.max,
            })
    }

    fn without_ceiling(&self) -> Self {
        match self.ceiling {
            Some(_) => Self::between(self.range()),
            None => self.clone(),
        }
    }

    fn with_ceiling(&self, ceiling: IntRange) -> Self {
        let held = self.ceiling.unwrap_or(ceiling);
        Self {
            ceiling: Some(IntRange {
                min: held.min.min(ceiling.min),
                max: held.max.min(ceiling.max),
            }),
            ..self.clone()
        }
    }

    /// Returns the sum of this value, capped at `ceiling`, and `other`, which has no terms.
    fn shifted(&self, ceiling: IntRange, other: &Self) -> Self {
        Self {
            terms: self.terms.clone(),
            low: self.low + other.low,
            high: self.high + other.high,
            ceiling: Some(IntRange {
                min: ceiling.min + other.low,
                max: ceiling.max + other.high,
            }),
        }
    }

    /// Splits the value into a multiple of `divisor` and a part in `0..divisor`, or returns `None`
    /// if its terms don't separate that way.
    fn split(&self, divisor: i128) -> Option<(Self, Self)> {
        if self.ceiling.is_some() || self.range().min < 0 {
            return None;
        }
        let is_whole = |term: &&Term| term.stride % divisor == 0;
        let whole_rest = match self.low.div_euclid(divisor) == self.high.div_euclid(divisor) {
            true => self.low.div_euclid(divisor) * divisor,
            false => 0,
        };
        let part = Self {
            low: self.low - whole_rest,
            high: self.high - whole_rest,
            ..Self::from_terms(self.terms.iter().filter(|term| !is_whole(term)).copied())
        };
        let whole = Self {
            low: whole_rest,
            high: whole_rest,
            ..Self::from_terms(self.terms.iter().filter(is_whole).copied())
        };
        let inside = IntRange {
            min: 0,
            max: divisor - 1,
        };
        inside.contains(&part.range()).then_some((whole, part))
    }
}

/// Adds two lists of terms, combining those on the same axis.
fn merge(left: &[Term], right: &[Term]) -> Vec<Term> {
    let mut merged = left.to_vec();
    for term in right {
        match merged.iter_mut().find(|held| held.axis == term.axis) {
            Some(held) => {
                held.stride += term.stride;
                held.count = held.count.max(term.count);
            }
            None => merged.push(*term),
        }
    }
    HostValue::from_terms(merged).terms
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digit(axis: usize, stride: i128, count: i128) -> HostValue {
        HostValue::from_terms([Term {
            axis: Axis::Unit(axis),
            stride,
            count,
        }])
    }

    fn range(min: i128, max: i128) -> IntRange {
        IntRange { min, max }
    }

    #[test]
    fn sums_keep_their_terms() {
        let value = digit(0, 1, 8)
            .add(&digit(1, 8, 4))
            .scaled(4)
            .add(&HostValue::exact(3));
        assert_eq!(value.range(), range(3, 127));
        assert_eq!(value.terms().len(), 2);
    }

    #[test]
    fn a_term_taken_from_itself_leaves_nothing() {
        let value = digit(0, 4, 8);
        assert_eq!(value.sub(&value).as_exact(), Some(0));
    }

    #[test]
    fn division_splits_the_digits() {
        let linear = digit(0, 1, 8).add(&digit(1, 8, 4));
        assert_eq!(linear.div(8), digit(1, 1, 4));
        assert_eq!(linear.rem(8), digit(0, 1, 8));
    }

    #[test]
    fn division_that_does_not_split_is_a_range() {
        let value = digit(0, 3, 8);
        assert_eq!(value.div(4), HostValue::between(range(0, 5)));
        assert_eq!(value.rem(4), HostValue::between(range(0, 3)));
    }

    #[test]
    fn a_minimum_that_cuts_is_a_ceiling() {
        let value = digit(0, 1, 16).min_with(&HostValue::exact(9));
        assert_eq!(value.range(), range(0, 9));
        let word = value.scaled(4).add(&HostValue::exact(1));
        assert_eq!(word.ceiling(), Some(range(37, 37)));
        assert_eq!(word.terms().len(), 1);
    }

    #[test]
    fn a_minimum_that_cuts_nothing_is_dropped() {
        let value = digit(0, 1, 8);
        assert_eq!(value.min_with(&HostValue::exact(7)), value);
    }

    #[test]
    fn a_value_past_its_type_is_anything() {
        let value = HostValue::exact(-1).wrapped_to(IntRange::U32);
        assert_eq!(value.range(), IntRange::U32);
    }

    /// The range of each result has to contain the exact result for every choice of operands.
    #[test]
    fn arithmetic_holds_every_result() {
        let left = digit(0, 3, 5).add(&HostValue::between(range(2, 4)));
        let right = digit(1, 2, 3).add(&HostValue::exact(1));
        for a in 0..5 {
            for rest in 2..=4 {
                for b in 0..3 {
                    let (x, y) = (a * 3 + rest, b * 2 + 1);
                    let holds = |value: HostValue, exact: i128| {
                        value.range().contains(&range(exact, exact))
                    };
                    assert!(holds(left.add(&right), x + y));
                    assert!(holds(left.sub(&right), x - y));
                    assert!(holds(left.mul(&right), x * y));
                    assert!(holds(left.div(5), x / 5));
                    assert!(holds(left.rem(5), x % 5));
                    assert!(holds(left.min_with(&right), x.min(y)));
                    assert!(holds(left.max_with(&right), x.max(y)));
                    assert!(holds(left.either(&right), x));
                    assert!(holds(left.either(&right), y));
                }
            }
        }
    }
}
