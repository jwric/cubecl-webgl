//! Determines where the units of a launch store to a binding.

use itertools::Itertools;

use crate::{
    gl::WordRange,
    host::{
        AccessSite, GuardedUnits, HostEvaluator, HostValue, IntRange, LaunchShape, LoopId,
        UnitLine, UnitRange,
    },
};

/// Bound on addresses, which the shader computes in an `int`, with room to add the words of a
/// texel.
const MAX_REST: i128 = 1 << 30;

/// The words that a site stores to, as a line over the units that run it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SiteShape {
    /// Words between consecutive units.
    slope: i128,
    /// First and last word stored to, without the slope.
    rest: IntRange,
    /// Units that run the site, as far as the host knows.
    units: UnitRange,
    /// Upper bound on the words stored to, if a guard sets one.
    last_word: Option<i128>,
    /// Words that every unit in `units` stores to, without the slope and up to `last_word`. `None`
    /// if they aren't all known and contiguous.
    run: Option<IntRange>,
}

/// What the guards around a site imply.
struct SiteBounds {
    /// Units on which every guard holds that the host can evaluate per unit.
    units: UnitRange,
    /// Largest first word that the guards allow.
    limit: Option<i128>,
    /// Whether nothing else decides if the site runs.
    is_certain: bool,
}

/// Where the units of a launch store to one binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoreShape {
    /// Words between consecutive units. Zero if sites have different slopes, if the slope is
    /// negative, or if the rest is too large.
    pub slope: i128,
    /// First and last word that a unit stores to, without the slope.
    pub rest: IntRange,
    /// Words that a unit may store to.
    pub words: WordRange,
    /// Whether some unit stores to each of `words`.
    pub is_covered: bool,
}

impl StoreShape {
    /// Returns where `sites` store to a binding of `word_count` words, or `None` if no unit stores
    /// to it.
    pub fn new(
        sites: &[&AccessSite],
        evaluator: &HostEvaluator,
        shape: &LaunchShape,
        word_count: u32,
    ) -> Option<Self> {
        let sites: Vec<SiteShape> = sites
            .iter()
            .filter_map(|site| SiteShape::new(site, evaluator, shape))
            .collect();
        let words = sites.iter().map(SiteShape::words).reduce(hull)?;
        let inside = IntRange {
            min: words.min.max(0),
            max: words.max.min(i128::from(word_count) - 1),
        };
        let words = WordRange {
            start: inside.min.min(i128::from(word_count)) as u32,
            end: (inside.max + 1).max(0) as u32,
        };
        if words.is_empty() {
            return None;
        }
        let is_one_slope = sites.iter().map(|site| site.slope).all_equal() && sites[0].slope >= 0;
        let rest = sites.iter().map(|site| site.rest).reduce(hull)?;
        let is_bounded = rest.min > -MAX_REST && rest.max < MAX_REST;
        let (slope, rest) = match is_one_slope && is_bounded {
            true => (sites[0].slope, rest),
            false => (0, sites.iter().map(SiteShape::words).reduce(hull)?),
        };
        Some(Self {
            slope,
            rest,
            words,
            is_covered: is_covered(&sites, inside),
        })
    }

    /// Returns the maximum number of units that a fragment runs for its texel, out of `unit_count`.
    pub fn units_per_texel(&self, unit_count: u64) -> u64 {
        let span = self.rest.max - self.rest.min + 3;
        let near = match self.slope {
            0 => i128::MAX,
            slope => span / slope + 1,
        };
        near.min(unit_count.into()) as u64
    }
}

impl SiteShape {
    /// Returns where `site` stores, or `None` if no unit runs it.
    fn new(site: &AccessSite, evaluator: &HostEvaluator, shape: &LaunchShape) -> Option<Self> {
        let value = evaluator.evaluate(site.word);
        let bounds = SiteBounds::new(site, value, evaluator, shape);
        let trips: Option<Vec<_>> = site.loops.iter().map(|id| evaluator.trips(*id)).collect();
        let never_loops = trips
            .as_ref()
            .is_some_and(|trips| trips.iter().any(|trips| trips.max == 0));
        if bounds.units.start >= bounds.units.end || never_loops {
            return None;
        }
        let word_count = i128::from(site.word_count);
        let line = UnitLine::new(value, shape);
        let Some(limit) = bounds.limit_along(&line) else {
            return Some(Self::anywhere(value, bounds.units, word_count));
        };
        let is_every_trip = trips.is_some_and(|trips| trips.iter().all(|trips| trips.is_exact));
        let run = run_of(&line, word_count)
            .filter(|_| bounds.is_certain && is_every_trip)
            .filter(|_| limit.is_none_or(|limit| meets(&line, word_count, limit)));
        let rest = line.whole_rest();
        Some(Self {
            slope: line.slope,
            rest: IntRange {
                min: rest.min,
                max: rest.max + word_count - 1,
            },
            units: bounds.units,
            last_word: limit.map(|limit| limit + word_count - 1),
            run,
        })
    }

    /// Returns the shape of a site when only the range of `value` is known.
    fn anywhere(value: &HostValue, units: UnitRange, word_count: i128) -> Self {
        let range = value.range();
        Self {
            slope: 0,
            rest: IntRange {
                min: range.min,
                max: range.max + word_count - 1,
            },
            units,
            last_word: None,
            run: None,
        }
    }

    /// Returns the words that the site may store to.
    fn words(&self) -> IntRange {
        let words = along(self.slope, self.units, self.rest);
        IntRange {
            min: words.min,
            max: words.max.min(self.last_word.unwrap_or(words.max)),
        }
    }
}

impl SiteBounds {
    /// Returns what the guards around `site` imply. `value` is the first word of the site.
    fn new(
        site: &AccessSite,
        value: &HostValue,
        evaluator: &HostEvaluator,
        shape: &LaunchShape,
    ) -> Self {
        let all = Self {
            units: UnitRange {
                start: 0,
                end: shape.unit_count() as i128,
            },
            limit: None,
            is_certain: true,
        };
        site.guards.iter().fold(all, |bounds, guard| {
            let limit = evaluator.word_limit(guard, value);
            match (evaluator.guarded_units(guard), limit) {
                (GuardedUnits::Exactly(units), _) => Self {
                    units: UnitRange {
                        start: bounds.units.start.max(units.start),
                        end: bounds.units.end.min(units.end),
                    },
                    ..bounds
                },
                (GuardedUnits::Unknown, Some(limit)) => Self {
                    limit: Some(bounds.limit.map_or(limit, |held| held.min(limit))),
                    ..bounds
                },
                (GuardedUnits::Unknown, None) => Self {
                    is_certain: false,
                    ..bounds
                },
            }
        })
    }

    /// Returns the largest first word that the guards allow along `line`, if they set a limit.
    ///
    /// The outer `None` means that `line` exceeds its ceiling. Units past the ceiling store at the
    /// ceiling, and the line doesn't show which of them is last.
    fn limit_along(&self, line: &UnitLine) -> Option<Option<i128>> {
        let last = along(line.slope, self.units, line.whole_rest()).max;
        let last = self.limit.map_or(last, |limit| limit.min(last));
        let is_cut = line.ceiling.is_some_and(|ceiling| last > ceiling.min);
        (!is_cut).then_some(self.limit)
    }
}

/// Number of stores, or of stored words, per unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoreCount {
    /// Largest count of any unit.
    pub max: u64,
    /// Whether every loop around a store runs exactly as often as `max` assumes.
    pub is_exact: bool,
}

impl StoreCount {
    pub const NONE: Self = Self {
        max: 0,
        is_exact: true,
    };

    /// Returns the number of stores that `site` makes per unit, or `None` if only the GPU knows.
    pub fn of_site(site: &AccessSite, evaluator: &HostEvaluator) -> Option<Self> {
        let mut trips = site.loops.iter().map(|id: &LoopId| evaluator.trips(*id));
        let once = Self {
            max: 1,
            ..Self::NONE
        };
        trips.try_fold(once, |count, trips| {
            // A bound this large is the end of the type's range and says nothing about the loop.
            let trips = trips.filter(|trips| trips.is_exact || trips.max < MAX_REST)?;
            Some(Self {
                max: count.max.checked_mul(u64::try_from(trips.max).ok()?)?,
                is_exact: count.is_exact && trips.is_exact,
            })
        })
    }

    /// Converts a number of stores to a number of words, for stores of `word_count` words.
    pub fn in_words(self, word_count: u32) -> Option<Self> {
        let max = self.max.checked_mul(word_count.into())?;
        Some(Self { max, ..self })
    }

    /// Returns the sum of two counts.
    pub fn joined(self, other: Self) -> Option<Self> {
        Some(Self {
            max: self.max.checked_add(other.max)?,
            is_exact: self.is_exact && other.is_exact,
        })
    }
}

/// Returns whether the stores along `line`, each `word_count` words long, are aligned with `limit`.
/// If they are, a guard that stops at `limit` stops at the end of a store.
fn meets(line: &UnitLine, word_count: i128, limit: i128) -> bool {
    let mut strides = line.loops.iter().map(|term| term.stride);
    line.slope % word_count == 0
        && strides.all(|stride| stride % word_count == 0)
        && (limit - line.rest.min) % word_count == 0
}

/// Returns the words that `units` reach along `slope`, with an offset in `rest`.
fn along(slope: i128, units: UnitRange, rest: IntRange) -> IntRange {
    let ends = [units.start, units.end - 1].map(|unit| slope * unit);
    IntRange {
        min: ends[0].min(ends[1]) + rest.min,
        max: ends[0].max(ends[1]) + rest.max,
    }
}

/// Returns the words that a unit stores to along `line`, `word_count` at a time, or `None` if the
/// rest isn't exact or the loops leave gaps.
fn run_of(line: &UnitLine, word_count: i128) -> Option<IntRange> {
    let is_exact = line.rest.min == line.rest.max;
    let mut run = IntRange {
        min: line.rest.min,
        max: line.rest.max + word_count - 1,
    };
    for term in &line.loops {
        let width = run.max - run.min + 1;
        if term.stride.abs() > width {
            return None;
        }
        run.min += term.range().min;
        run.max += term.range().max;
    }
    is_exact.then_some(run)
}

/// Returns whether the known runs of `sites` contain every word of `words`.
fn is_covered(sites: &[SiteShape], words: IntRange) -> bool {
    let known = sites.iter().filter(|site| site.run.is_some());
    let bounds: Vec<i128> = known
        .clone()
        .flat_map(|site| [site.units.start, site.units.end])
        .sorted()
        .dedup()
        .collect();
    // Between two consecutive bounds, the same sites run on every unit.
    let mut covered: Vec<IntRange> = Vec::new();
    for (start, end) in bounds.into_iter().tuple_windows() {
        let running = known
            .clone()
            .filter(|site| site.units.start <= start && end <= site.units.end);
        let groups = running.into_group_map_by(|site| (site.slope, site.last_word));
        for ((slope, last_word), sites) in groups {
            let runs = merged(sites.iter().filter_map(|site| site.run).collect());
            covered.extend(runs.into_iter().filter_map(|run| {
                let is_solid = run.max - run.min + 1 >= slope.abs() || end - start == 1;
                let words = along(slope, UnitRange { start, end }, run);
                is_solid.then(|| IntRange {
                    min: words.min,
                    max: words.max.min(last_word.unwrap_or(words.max)),
                })
            }));
        }
    }
    let mut covered = merged(covered).into_iter();
    covered.any(|range| range.contains(&words))
}

/// Sorts `ranges` and joins those that overlap or touch.
pub fn merged(mut ranges: Vec<IntRange>) -> Vec<IntRange> {
    ranges.retain(|range| range.min <= range.max);
    ranges.sort_by_key(|range| range.min);
    let mut joined: Vec<IntRange> = Vec::new();
    for range in ranges {
        match joined.last_mut().filter(|last| range.min <= last.max + 1) {
            Some(last) => last.max = last.max.max(range.max),
            None => joined.push(range),
        }
    }
    joined
}

fn hull(a: IntRange, b: IntRange) -> IntRange {
    IntRange {
        min: a.min.min(b.min),
        max: a.max.max(b.max),
    }
}
