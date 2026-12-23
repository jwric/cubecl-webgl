//! Chooses the passes of a launch.

use itertools::Itertools;

use super::{
    BoundSlice, CountPass, Counted, DirectPass, FoldPass, LaunchPlan, LaunchStage, LogPass,
    store_digits::StoreDigits,
    store_shape::{StoreCount, StoreShape},
};
use crate::{
    compiler::{GlslKernel, LogLayout, LogTargets, RecordWidth, Refusal},
    gl::{TEXEL_WORDS, WordRange},
    host::{
        AccessKind, AccessSite, HostEvaluator, LaunchShape, LoopId, RemainderFinder, Remainders,
    },
};

/// Maximum number of units a fragment runs for its texel. Above this, logging the stores is
/// cheaper.
const MAX_UNITS_PER_TEXEL: u64 = 8;
/// Maximum number of kernel runs in a direct pass whose stores can't be counted on the host.
const MAX_UNCOUNTED_RUNS: u64 = 1 << 20;
/// Number of loads and stores in a kernel that take as long as drawing one record.
const ACCESSES_PER_RECORD: u64 = 100;
/// Assumed iteration count of a loop whose bounds are only known on the GPU.
const GUESSED_TRIPS: u64 = 16;
/// Upper bound on the size of a log whose record count is a guess. Above this, counting the records
/// first is cheaper.
const MAX_GUESSED_RECORDS: u64 = 1 << 20;
/// Maximum number of units for which a log is packed. The tallies of all units are held at once, at
/// 16 bytes per unit plus an eighth. Without packing, the batches of a count reuse one page.
const MAX_PACKED_UNITS: u64 = 1 << 23;
/// Total number of texels in the textures of a log, per fragment it has room for.
const LOG_TEXELS_PER_FRAGMENT: u32 = 4;

/// Plans the launches of one kernel.
#[derive(Debug, Clone, Copy)]
pub struct LaunchPlanner<'a> {
    kernel: &'a GlslKernel,
    room: PassRoom,
}

/// The limits of a pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PassRoom {
    /// Maximum number of render targets.
    pub target_count: usize,
    /// Maximum number of fragments in the log of a batch.
    pub log_fragment_count: u32,
    /// Maximum number of sampled textures.
    pub texture_count: usize,
    /// Overrides whether logs are packed. Set by tests. With `Some(true)`, stores that only the GPU
    /// can count are logged even if they could be rendered directly.
    pub packs_logs: Option<bool>,
}

/// How the stores to one binding are executed.
enum StoreRoute {
    /// No unit stores to the binding.
    Unused,
    /// The binding is rendered to.
    Direct(DirectPass),
    /// The stores are logged. Holds the number of words per unit, or `None` if only the GPU can
    /// count them.
    Logged(Option<StoreCount>),
}

/// The contents of a [`LogPass`].
struct Logged {
    targets: LogTargets,
    folds: Vec<FoldPass>,
    /// Number of words that each unit stores and folds, or `None` if only the GPU can count them.
    word_count: Option<StoreCount>,
    /// Widest record that suits all of the stores and folds.
    width: RecordWidth,
}

impl<'a> LaunchPlanner<'a> {
    /// Creates a planner for the launches of `kernel`, with passes limited by `room`.
    ///
    /// # Assumptions
    ///
    /// - `room` has at least four render targets, the minimum in OpenGL ES 3.0.
    pub fn new(kernel: &'a GlslKernel, room: PassRoom) -> Self {
        Self { kernel, room }
    }

    /// Returns the next step of a launch of `shape`, given the slice of each binding and what has
    /// been counted so far.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal::TooManyUnits`] or [`Refusal::TooManyStores`] if the launch is too large.
    pub fn plan(
        &self,
        shape: &LaunchShape,
        slices: &[BoundSlice],
        counted: Counted,
    ) -> Result<LaunchStage, Refusal> {
        let unit_count = shape.unit_count();
        if unit_count > i32::MAX as u64 {
            return Err(Refusal::TooManyUnits { unit_count });
        }
        let evaluator = HostEvaluator::new(&self.kernel.host, shape);
        let widths = self.record_widths(&evaluator, slices);
        let is_counted = counted != Counted::Nothing;
        let mut direct = Vec::new();
        let mut logged = self.folded(&evaluator, shape, slices);
        for binding in self.kernel.stored() {
            let width = widths[binding];
            match self.route((binding, width), &evaluator, shape, slices) {
                StoreRoute::Unused => {}
                StoreRoute::Direct(pass) => direct.push(pass),
                StoreRoute::Logged(count) => {
                    logged.targets.bindings.push(binding);
                    logged.word_count = sum(logged.word_count, count);
                    logged.width = logged.width.min(width);
                }
            }
        }
        let is_forced = self.room.packs_logs == Some(true)
            && self.can_pack(unit_count)
            && logged.targets != LogTargets::default();
        logged.word_count = logged.word_count.filter(|count| {
            !is_counted && !is_forced && self.is_worth_trusting(*count, unit_count)
        });
        if logged.word_count.is_none() && !is_counted {
            let layout = self.log_layout(&logged);
            return Ok(LaunchStage::Count(CountPass {
                points_per_record: points_per_record(&logged, slices),
                targets: logged.targets,
                layout,
                units_per_batch: unit_count.min(self.room.log_fragment_count.into()) as u32,
                packed_fragments_per_batch: self
                    .can_pack(unit_count)
                    .then(|| self.log_room(layout)),
            }));
        }
        Ok(LaunchStage::Run(LaunchPlan {
            direct: self.grouped(direct, slices),
            log: self.log_pass(logged, unit_count, counted, slices)?,
        }))
    }
}

impl LaunchPlanner<'_> {
    fn stores(&self, binding: usize) -> impl Iterator<Item = &AccessSite> {
        let accesses = self.kernel.host.accesses.iter();
        accesses.filter(move |access| access.kind == AccessKind::Store && access.buffer == binding)
    }

    /// Collects the atomic operations whose results are unused.
    fn folded(
        &self,
        evaluator: &HostEvaluator,
        shape: &LaunchShape,
        slices: &[BoundSlice],
    ) -> Logged {
        let start = Logged {
            targets: LogTargets::default(),
            folds: Vec::new(),
            word_count: Some(StoreCount::NONE),
            width: RecordWidth::Four,
        };
        self.kernel.folded().fold(start, |mut logged, position| {
            let target = self.kernel.folds[position];
            let accesses = self.kernel.host.accesses.iter();
            let sites = accesses.filter(|access| access.kind == AccessKind::Fold(position));
            let sites = sites.collect_vec();
            let word_count = slices[target.buffer].word_count;
            if StoreShape::new(&sites, evaluator, shape, word_count).is_none() {
                return logged;
            }
            let counts = sites
                .iter()
                .map(|site| StoreCount::of_site(site, evaluator));
            logged.word_count = counts.fold(logged.word_count, sum);
            let mut words = sites.iter().map(|site| evaluator.evaluate(site.word));
            let first = words.next().and_then(|word| word.as_exact());
            let word = first.filter(|first| words.all(|word| word.as_exact() == Some(*first)));
            logged.targets.folds.push(position);
            // An atomic operation applies to a single word.
            logged.width = RecordWidth::One;
            logged.folds.push(FoldPass {
                position,
                target,
                word: word.and_then(|word| u32::try_from(word).ok()),
            });
            logged
        })
    }

    fn route(
        &self,
        (binding, width): (usize, RecordWidth),
        evaluator: &HostEvaluator,
        shape: &LaunchShape,
        slices: &[BoundSlice],
    ) -> StoreRoute {
        let sites: Vec<&AccessSite> = self.stores(binding).collect();
        let slice = &slices[binding];
        let Some(stores) = StoreShape::new(&sites, evaluator, shape, slice.word_count) else {
            return StoreRoute::Unused;
        };
        let counts = sites
            .iter()
            .map(|site| StoreCount::of_site(site, evaluator)?.in_words(site.word_count));
        let count = counts.fold(Some(StoreCount::NONE), sum);
        let mut others = self.kernel.stored().filter(|other| *other != binding);
        let has_own_page = !others.any(|other| slices[other].page == slice.page);
        let mut folds = self.kernel.folded().map(|fold| self.kernel.folds[fold]);
        let is_folded = folds.any(|fold| slices[fold.buffer].page == slice.page);
        let is_loaded = || {
            let mut loaded = self.kernel.loaded();
            loaded.any(|loaded| slices[loaded].page == slice.page)
        };
        // A merged pass replaces the page at the end, which would discard what was folded into it.
        let is_allowed = |pass: &DirectPass| has_own_page && !(is_folded && pass.is_merged);
        let line = DirectPass {
            targets: vec![binding],
            is_merged: is_loaded() || !stores.is_covered,
            slope_words: stores.slope as u32,
            digits: Vec::new(),
            low_word: stores.rest.min as i32,
            high_word: stores.rest.max as i32,
            words: stores.words,
        };
        let unit_count = shape.unit_count();
        let most_uncounted_runs = match self.room.packs_logs {
            Some(true) => 0,
            _ => MAX_UNCOUNTED_RUNS,
        };
        let is_worth = |words: WordRange, per_texel: u64| {
            let texels = words.texels();
            let runs = u64::from(texels.end - texels.start).saturating_mul(per_texel);
            match count.filter(|count| count.max <= self.room.log_fragment_count.into()) {
                Some(count) => {
                    per_texel <= MAX_UNITS_PER_TEXEL
                        && self.is_cheaper(evaluator, (runs, unit_count), width, count.max)
                }
                None => per_texel <= MAX_UNITS_PER_TEXEL || runs <= most_uncounted_runs,
            }
        };
        if is_allowed(&line) && is_worth(stores.words, stores.units_per_texel(unit_count)) {
            return StoreRoute::Direct(line);
        }
        let digits = StoreDigits::new(&sites, evaluator, shape, slice.word_count)
            .filter(|digits| is_worth(digits.words, digits.units_per_texel()));
        let told = digits.map(|digits| DirectPass {
            targets: vec![binding],
            is_merged: is_loaded() || !digits.is_covered,
            slope_words: 0,
            digits: digits.steps,
            low_word: digits.rest.min as i32,
            high_word: digits.rest.max as i32,
            words: digits.words,
        });
        match told.filter(is_allowed) {
            Some(pass) => StoreRoute::Direct(pass),
            None => StoreRoute::Logged(count),
        }
    }

    /// Returns whether running the kernel `runs` times to render the texels costs less than logging
    /// the `word_count` words that each unit stores, in records of `width`.
    ///
    /// A unit that fills a row runs the whole row for each of its texels. It runs less often when
    /// its stores are logged, because a fragment holds several records.
    fn is_cheaper(
        &self,
        evaluator: &HostEvaluator,
        (runs, unit_count): (u64, u64),
        width: RecordWidth,
        word_count: u64,
    ) -> bool {
        let records = word_count.div_ceil(width.word_count().into()).max(1);
        let layout = LogLayout::new(width, records, self.room.target_count);
        let logged_runs = records.div_ceil(layout.records_per_fragment.into());
        let accesses = self.accesses_per_run(evaluator);
        let logged = logged_runs
            .saturating_mul(accesses)
            .saturating_add(records.saturating_mul(ACCESSES_PER_RECORD));
        runs.saturating_mul(accesses) <= unit_count.saturating_mul(logged)
    }

    /// Returns the approximate number of loads and stores per unit, as the cost of running the
    /// kernel.
    fn accesses_per_run(&self, evaluator: &HostEvaluator) -> u64 {
        let trips = |id: &LoopId| {
            let trips = evaluator.trips(*id).map(|trips| u64::try_from(trips.max));
            trips.and_then(Result::ok).unwrap_or(GUESSED_TRIPS)
        };
        let counts = self.kernel.host.accesses.iter().map(|access| {
            let trips = access.loops.iter().map(trips);
            trips.fold(1, u64::saturating_mul)
        });
        counts.fold(0, u64::saturating_add)
    }

    /// Returns the pass that logs the contents of `logged`, if there are any.
    fn log_pass(
        &self,
        logged: Logged,
        unit_count: u64,
        counted: Counted,
        slices: &[BoundSlice],
    ) -> Result<Option<LogPass>, Refusal> {
        if logged.targets == LogTargets::default() || counted == Counted::Most(0) {
            return Ok(None);
        }
        let layout = self.log_layout(&logged);
        let room = self.log_room(layout);
        let is_packed = counted == Counted::Packed;
        let store_count = match (counted, record_bound(&logged)) {
            (Counted::Packed, _) => layout.records_per_fragment.into(),
            (Counted::Most(count), _) | (Counted::Nothing, Some(count)) => count.max(1),
            (Counted::Nothing, None) => unreachable!("the records should be counted"),
        };
        let fragments = store_count.div_ceil(layout.records_per_fragment.into());
        if fragments > room.into() {
            return Err(Refusal::TooManyStores { store_count });
        }
        let fragments_per_unit = fragments as u32;
        let units_per_batch = match is_packed {
            true => room.into(),
            false => u64::from(room / fragments_per_unit).min(unit_count),
        };
        let is_split = is_packed || units_per_batch < unit_count;
        let copied = match is_split && self.kernel.waits_within {
            true => self.loaded_and_changed(&logged, slices),
            false => Vec::new(),
        };
        Ok(Some(LogPass {
            targets: logged.targets,
            folds: logged.folds,
            layout,
            is_packed,
            records_per_unit: store_count as u32,
            fragments_per_unit,
            units_per_batch: units_per_batch as u32,
            copied,
        }))
    }

    fn log_layout(&self, logged: &Logged) -> LogLayout {
        // Counts made on the GPU vary from launch to launch. They don't affect the layout, because
        // each layout needs its own program.
        let bound = record_bound(logged).unwrap_or(u64::MAX);
        LogLayout::new(logged.width, bound, self.room.target_count)
    }

    /// Returns the maximum number of fragments in a log with the given `layout`.
    fn log_room(&self, layout: LogLayout) -> u32 {
        let most = self.room.log_fragment_count;
        most.min(LOG_TEXELS_PER_FRAGMENT * most / layout.texture_count() as u32)
    }

    /// Returns whether a log can be packed. The tallies of `unit_count` units have to fit, and the
    /// kernel has to leave a texture unit free for the texture that maps fragments to units.
    fn can_pack(&self, unit_count: u64) -> bool {
        self.room.packs_logs != Some(false)
            && unit_count <= MAX_PACKED_UNITS
            && self.kernel.loaded().count() < self.room.texture_count
    }

    /// Returns the bindings the kernel loads from on pages that are changed by writing `logged`.
    fn loaded_and_changed(&self, logged: &Logged, slices: &[BoundSlice]) -> Vec<usize> {
        let stored = logged.targets.bindings.iter().copied();
        let folded = logged.folds.iter().map(|fold| fold.target.buffer);
        let changed = stored.chain(folded).map(|at| slices[at].page).collect_vec();
        let loaded = self.kernel.loaded();
        loaded
            .filter(|at| changed.contains(&slices[*at].page))
            .collect()
    }

    /// Returns whether a log with room for `count` words per unit is acceptable without counting
    /// how many there really are.
    fn is_worth_trusting(&self, count: StoreCount, unit_count: u64) -> bool {
        match count.is_exact {
            true => count.max <= self.room.log_fragment_count.into(),
            false => count.max.saturating_mul(unit_count) <= MAX_GUESSED_RECORDS,
        }
    }

    /// Returns the widest record that suits every store to a binding, for each binding.
    fn record_widths(&self, evaluator: &HostEvaluator, slices: &[BoundSlice]) -> Vec<RecordWidth> {
        let mut accesses = self.kernel.host.accesses.iter();
        let has_groups = accesses.any(|access| access.group.is_some());
        let finder = has_groups.then(|| RemainderFinder::new(&self.kernel.host, evaluator));
        let of_binding = |(binding, slice): (usize, &BoundSlice)| {
            let widths = self.stores(binding).map(|site| {
                let own = match site.is_aligned {
                    true => site.word_count,
                    false => 1,
                };
                let grouped = site.group.zip(finder.as_ref());
                let grouped = grouped.map(|(group, finder)| {
                    fitting_word_count(group.word_count, finder.find(group.first), slice)
                });
                RecordWidth::from_word_count(grouped.map_or(own, |count| count.max(own)))
            });
            widths.min().unwrap_or(RecordWidth::Four)
        };
        slices.iter().enumerate().map(of_binding).collect()
    }

    /// Merges passes that render the same texels.
    fn grouped(&self, passes: Vec<DirectPass>, slices: &[BoundSlice]) -> Vec<DirectPass> {
        let mut groups: Vec<DirectPass> = Vec::new();
        for pass in passes {
            let slice = |pass: &DirectPass| {
                let slice = &slices[pass.targets[0]];
                (slice.page_size, slice.start_texel)
            };
            let shares = |group: &&mut DirectPass| {
                group.targets.len() < self.room.target_count
                    && slice(group) == slice(&pass)
                    && (group.is_merged, group.slope_words) == (pass.is_merged, pass.slope_words)
                    && are_told_alike(group, &pass)
                    && (group.words == pass.words || is_nearly_one(group, &pass, slices))
            };
            match groups.iter_mut().find(shares) {
                Some(group) => {
                    group.low_word = group.low_word.min(pass.low_word);
                    group.high_word = group.high_word.max(pass.high_word);
                    group.words = group.words.hull(&pass.words);
                    group.targets.extend(pass.targets);
                }
                None => groups.push(pass),
            }
        }
        groups
    }
}

/// Returns how many adjacent words of a group always share an aligned part of a texel. The group
/// has `word_count` words in `slice`, and its first word has one of `remainders`.
fn fitting_word_count(word_count: u32, remainders: Remainders, slice: &BoundSlice) -> u32 {
    // A record is stored as a whole or not at all, so the slice can't end inside one.
    let fits = |count: &u32| {
        remainders.are_multiples_of(*count) && slice.word_count.is_multiple_of(*count)
    };
    let counts = [4, 2, 1].into_iter();
    let mut held = counts.filter(|count| *count <= word_count);
    held.find(fits).unwrap_or(1)
}

/// Returns the maximum number of records per unit in `logged`, if the host knows it.
fn record_bound(logged: &Logged) -> Option<u64> {
    let words = logged.word_count?;
    Some(words.max.div_ceil(logged.width.word_count().into()))
}

/// Returns the approximate number of points drawn per record of `logged`: one for each part of a
/// texel on each page stored to, and one for each fold. Some folds take more.
fn points_per_record(logged: &Logged, slices: &[BoundSlice]) -> u32 {
    let stored = logged.targets.bindings.iter();
    let page_count = stored.map(|at| slices[*at].page).unique().count() as u32;
    page_count * TEXEL_WORDS / logged.width.word_count() + logged.folds.len() as u32
}

/// Returns the sum of both counts, if both are known.
fn sum(one: Option<StoreCount>, other: Option<StoreCount>) -> Option<StoreCount> {
    one?.joined(other?)
}

/// Returns whether both passes find the units of a word in the same way.
fn are_told_alike(one: &DirectPass, other: &DirectPass) -> bool {
    let rest = |pass: &DirectPass| (pass.low_word, pass.high_word);
    one.digits == other.digits && (one.digits.is_empty() || rest(one) == rest(other))
}

/// Returns whether two merged passes can both render the words of either one. All of their bindings
/// have to contain these words, and the extra words have to be fewer than the slope.
fn is_nearly_one(group: &DirectPass, pass: &DirectPass, slices: &[BoundSlice]) -> bool {
    let words = group.words.hull(&pass.words);
    let spare = words.word_count() - group.words.word_count().min(pass.words.word_count());
    let mut targets = group.targets.iter().chain(&pass.targets);
    group.is_merged
        && spare < group.slope_words
        && targets.all(|target| words.end <= slices[*target].word_count)
}

#[cfg(test)]
#[path = "launch_planner_tests.rs"]
mod tests;
