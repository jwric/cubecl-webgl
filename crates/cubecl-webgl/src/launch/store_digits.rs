//! Finds the unit that stores to a word from the digits of the word's address.

use itertools::Itertools;

use super::{DigitStep, store_shape::merged};
use crate::{
    gl::WordRange,
    host::{AccessSite, Axis, Guard, GuardedUnits, HostEvaluator, IntRange, LaunchShape, Term},
};

/// Maximum number of digits in an address: those of a unit's position, and a few for loops.
pub const MAX_DIGIT_COUNT: usize = 10;

/// Bound on addresses, which the shader computes in an `int`.
const MAX_WORD: i128 = 1 << 30;

/// Addresses as mixed-radix numbers. Each digit has its own stride, and the digits of a word
/// identify the only unit that may store to it.
///
/// One example is `y * width + x`, where the word gives the column and the row, whichever cubes
/// they are in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoreDigits {
    /// The digits, largest stride first.
    pub steps: Vec<DigitStep>,
    /// First and last word stored to if every digit is zero.
    pub rest: IntRange,
    /// Words that a unit may store to.
    pub words: WordRange,
    /// Whether some unit stores to each of `words`.
    pub is_covered: bool,
}

/// The digits in the address of one site, before they are checked for overlap.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SiteDigits {
    /// The digits, smallest stride first.
    terms: Vec<Term>,
    /// Part of the address that the digits leave over.
    rest: IntRange,
    /// Bounds that guards put on sums of digits.
    caps: Vec<DigitCap>,
    /// Digits of a unit's position that aren't in the address, and are zero wherever the site runs.
    zero_axes: Vec<Axis>,
    /// Whether nothing else affects which units run the site, how often they run it, and which
    /// words it stores to.
    is_certain: bool,
}

/// An upper bound on the sum of adjacent digits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DigitCap {
    /// Index of the first digit.
    first: usize,
    /// Index of the last digit.
    last: usize,
    /// Largest sum for which the guard may hold.
    sum: i128,
    /// Whether the guard holds for every smaller sum.
    is_exact: bool,
}

impl StoreDigits {
    /// Returns the digits of the words that `sites` store to, in a binding of `word_count` words.
    /// Returns `None` unless it is certain that no two units store to the same word.
    pub fn new(
        sites: &[&AccessSite],
        evaluator: &HostEvaluator,
        shape: &LaunchShape,
        word_count: u32,
    ) -> Option<Self> {
        let running = sites.iter().filter(|site| may_run(site, evaluator));
        let sites: Option<Vec<SiteDigits>> = running
            .map(|site| SiteDigits::new(site, evaluator, shape))
            .collect();
        let sites = sites?;
        let first = sites.first()?;
        let tells_all = |site: &SiteDigits| {
            let extents = shape.extents().into_iter().enumerate();
            let mut axes = extents.filter(|(_, extent)| *extent > 1);
            site.terms == first.terms && axes.all(|(axis, _)| site.tells(Axis::Unit(axis)))
        };
        if !sites.iter().all(tells_all) || first.terms.len() > MAX_DIGIT_COUNT {
            return None;
        }
        let rests = merged(sites.iter().map(|site| site.rest).collect());
        let rest = IntRange {
            min: rests.first()?.min,
            max: rests.last()?.max,
        };
        let caps = first.caps.iter().filter_map(|cap| cap.joined(&sites));
        let caps: Vec<DigitCap> = caps.collect();
        let (reach, is_dense) = reach_of(&first.terms, rest.max - rest.min, &caps)?;
        let last_word = rest.min + reach;
        if rest.min <= -MAX_WORD || last_word >= MAX_WORD {
            return None;
        }
        let words = WordRange {
            start: rest.min.clamp(0, word_count.into()) as u32,
            end: (last_word + 1).clamp(0, word_count.into()) as u32,
        };
        let is_certain = sites.iter().all(|site| site.is_certain)
            && sites.iter().all(|site| site.caps.len() == caps.len())
            && caps.iter().all(|cap| cap.is_exact);
        let weights = shape.weights();
        let steps = first.terms.iter().rev().map(|term| DigitStep {
            stride_words: term.stride.unsigned_abs() as u32,
            count: term.count as u32,
            weight_units: match term.axis {
                Axis::Unit(axis) => weights[axis] as u32,
                Axis::Loop(_) | Axis::Phase(_) => 0,
            },
        });
        (!words.is_empty()).then(|| Self {
            steps: steps.collect(),
            rest,
            words,
            is_covered: is_dense && is_certain && rests.len() == 1,
        })
    }

    /// Returns the maximum number of units that a fragment runs for its texel.
    pub fn units_per_texel(&self) -> u64 {
        let of_units = self.steps.iter().filter(|step| step.weight_units > 0);
        let least = of_units.map(|step| step.stride_words).min();
        match least {
            Some(stride @ 1..4) => 4u64.div_ceil(stride.into()),
            Some(stride) if stride % 4 != 0 || self.rest.min % 4 != 0 => 2,
            _ => 1,
        }
    }
}

impl SiteDigits {
    /// Returns the digits in the first word of `site`, or `None` if the host doesn't know them.
    fn new(site: &AccessSite, evaluator: &HostEvaluator, shape: &LaunchShape) -> Option<Self> {
        let value = evaluator.evaluate(site.word);
        let mut terms = value.terms().to_vec();
        let is_known = |term: &Term| term.stride > 0 && !matches!(term.axis, Axis::Phase(_));
        if value.ceiling().is_some() || !terms.iter().all(is_known) {
            return None;
        }
        terms.sort_by_key(|term| term.stride);
        let units = shape.unit_count() as i128;
        let open = site.guards.iter().filter(|guard| {
            !matches!(
                evaluator.guarded_units(guard),
                GuardedUnits::Exactly(range) if (range.start, range.end) == (0, units)
            )
        });
        let mut site_digits = Self {
            terms,
            rest: value.rest(),
            caps: Vec::new(),
            zero_axes: Vec::new(),
            is_certain: true,
        };
        open.for_each(|guard| site_digits.keep_guard(guard, evaluator));
        let mut trips = site.loops.iter().map(|id| evaluator.trips(*id));
        site_digits.is_certain &= is_exact(site_digits.rest)
            && trips.all(|trips| trips.is_some_and(|trips| trips.is_exact));
        site_digits.rest.max += i128::from(site.word_count) - 1;
        Some(site_digits)
    }

    /// Returns whether the digit `axis` follows from the address, or from the fact that the site
    /// runs.
    fn tells(&self, axis: Axis) -> bool {
        self.terms.iter().any(|term| term.axis == axis) || self.zero_axes.contains(&axis)
    }

    /// Records what `guard` implies for the digits.
    fn keep_guard(&mut self, guard: &Guard, evaluator: &HostEvaluator) {
        let Some(limit) = SumLimit::new(guard, evaluator) else {
            self.is_certain = false;
            return;
        };
        self.is_certain &= limit.is_exact;
        let is_zero = limit.terms.iter().all(|term| limit.sum < term.stride);
        let mut axes = limit.terms.iter().map(|term| term.axis);
        match DigitCap::new(&limit, &self.terms) {
            Some(cap) => self.caps.push(cap),
            None if is_zero && !axes.any(|axis| self.tells(axis)) => {
                self.zero_axes
                    .extend(limit.terms.iter().map(|term| term.axis));
            }
            None => self.is_certain = false,
        }
    }
}

/// An upper bound that a guard puts on a sum.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SumLimit {
    /// Terms of the sum, all with positive strides.
    terms: Vec<Term>,
    /// Largest sum for which the guard may hold.
    sum: i128,
    /// Whether the guard holds for every smaller sum.
    is_exact: bool,
}

impl SumLimit {
    /// Returns the bound that `guard` sets, or `None` if it has a different form.
    fn new(guard: &Guard, evaluator: &HostEvaluator) -> Option<Self> {
        let Guard::Less { low, margin, high } = guard else {
            return None;
        };
        let (low, high) = (evaluator.evaluate(*low), evaluator.evaluate(*high).range());
        let is_sum = low.ceiling().is_none() && low.terms().iter().all(|term| term.stride > 0);
        let sum = high.max - margin - 1 - low.rest().min;
        is_sum.then(|| Self {
            terms: low.terms().to_vec(),
            sum: sum.max(0),
            is_exact: sum >= 0 && is_exact(high) && is_exact(low.rest()),
        })
    }
}

impl DigitCap {
    /// Converts `limit` to a bound on the digits `terms`. Returns `None` unless it covers adjacent
    /// digits, all scaled by the same factor.
    fn new(limit: &SumLimit, terms: &[Term]) -> Option<Self> {
        let limited = limit.terms.iter();
        let places: Option<Vec<(usize, i128)>> =
            limited.map(|term| place_of(term, terms)).collect();
        let places = places?;
        let (first, last) = places
            .iter()
            .map(|(place, _)| *place)
            .minmax()
            .into_option()?;
        let is_one_scale = places.iter().map(|(_, scale)| *scale).all_equal();
        if !is_one_scale || last - first + 1 != places.len() {
            return None;
        }
        let sum = limit.sum * places[0].1;
        let stride = terms[first].stride;
        let mut strides = terms[first..=last].iter().map(|term| term.stride);
        let is_stepped = strides.all(|other| other % stride == 0);
        Some(Self {
            first,
            last,
            sum: match is_stepped {
                true => sum - sum % stride,
                false => sum,
            },
            is_exact: is_stepped && limit.is_exact,
        })
    }

    /// Returns the bound that holds for all of `sites`, or `None` if one of them has none for the
    /// same digits.
    fn joined(&self, sites: &[SiteDigits]) -> Option<Self> {
        let held = sites.iter().map(|site| {
            let mut caps = site.caps.iter();
            caps.find(|cap| (cap.first, cap.last) == (self.first, self.last))
        });
        let held: Option<Vec<&Self>> = held.collect();
        let held = held?;
        Some(Self {
            sum: held.iter().map(|cap| cap.sum).max()?,
            is_exact: held.iter().all(|cap| cap.is_exact && cap.sum == self.sum),
            ..*self
        })
    }
}

/// Returns whether any unit may run `site`.
fn may_run(site: &AccessSite, evaluator: &HostEvaluator) -> bool {
    let mut trips = site.loops.iter().filter_map(|id| evaluator.trips(*id));
    let is_never = |guard: &Guard| {
        matches!(
            evaluator.guarded_units(guard),
            GuardedUnits::Exactly(range) if range.start >= range.end
        )
    };
    !trips.any(|trips| trips.max == 0) && !site.guards.iter().any(is_never)
}

/// Returns the index in `terms` of the digit on the axis of `term`, and the ratio of its stride to
/// that of `term`. Returns `None` if there is no such digit or the ratio isn't an integer.
fn place_of(term: &Term, terms: &[Term]) -> Option<(usize, i128)> {
    let place = terms.iter().position(|other| other.axis == term.axis)?;
    let stride = terms[place].stride;
    let is_whole = term.stride > 0 && stride % term.stride == 0;
    is_whole.then(|| (place, stride / term.stride))
}

fn is_exact(range: IntRange) -> bool {
    range.min == range.max
}

/// Returns the largest sum of `terms` and a rest of up to `width` for which all of `caps` hold, and
/// whether every smaller sum is possible. Returns `None` if two combinations may have the same sum.
fn reach_of(terms: &[Term], width: i128, caps: &[DigitCap]) -> Option<(i128, bool)> {
    // The largest sum of the rest and the digits before each index.
    let mut reaches = vec![width];
    let mut is_dense = true;
    for (place, term) in terms.iter().enumerate() {
        let before = reaches[place];
        if before >= term.stride {
            return None;
        }
        is_dense &= before + 1 == term.stride;
        let ending = caps.iter().filter(|cap| cap.last == place);
        let capped = ending.map(|cap| reaches[cap.first] + cap.sum);
        let free = before + term.stride * (term.count - 1);
        reaches.push(capped.fold(free, i128::min));
    }
    Some((*reaches.last()?, is_dense))
}

#[cfg(test)]
#[path = "store_digits_tests.rs"]
mod tests;
