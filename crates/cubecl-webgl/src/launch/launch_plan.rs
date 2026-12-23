//! The passes of a launch.

use crate::{
    compiler::{FoldTarget, LogLayout, LogTargets},
    gl::{PageSize, WordRange},
};

/// The part of a page that a binding covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BoundSlice {
    /// Identifies the page. Bindings with the same number share one.
    pub page: usize,
    pub page_size: PageSize,
    /// First texel of the binding.
    pub start_texel: u32,
    /// Number of words in the binding.
    pub word_count: u32,
}

/// A digit of a word's address. It gives a digit of the storing unit's position, or the iteration
/// of a loop around the store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DigitStep {
    /// Words between consecutive values of the digit.
    pub stride_words: u32,
    /// Number of values.
    pub count: u32,
    /// What each step adds to the unit's linear position, or zero for a loop.
    pub weight_units: u32,
}

/// A pass that renders to bindings.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DirectPass {
    /// Bindings rendered to. All of them start at the same texel, on pages of the same size.
    pub targets: Vec<usize>,
    /// Whether words that no unit stores to must keep their contents. The pass then renders to a
    /// spare page.
    pub is_merged: bool,
    /// Words between the first stores of consecutive units. Zero if `digits` is used, or if any
    /// unit may store to any texel.
    pub slope_words: u32,
    /// Digits that identify the only unit that stores to a word, largest stride first. Empty if the
    /// slope determines which units may.
    pub digits: Vec<DigitStep>,
    /// Smallest word that a unit stores to, without the part from its slope or digits.
    pub low_word: i32,
    /// Largest word that a unit stores to, without the part from its slope or digits.
    pub high_word: i32,
    /// Words that units store to, relative to the start of each binding.
    pub words: WordRange,
}

/// A pass that logs stores, which are then drawn as points, and atomic operations whose results are
/// unused.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LogPass {
    /// What is logged.
    pub targets: LogTargets,
    /// How the operations are folded into their words, in order, after the stores are written.
    pub folds: Vec<FoldPass>,
    /// Layout of the records.
    pub layout: LogLayout,
    /// Whether each unit gets only as many fragments as its own records need, according to the
    /// tallies made on the GPU. The resulting log is packed as if each fragment were a unit, and
    /// the next three fields refer to such units.
    pub is_packed: bool,
    /// Maximum number of records per unit.
    pub records_per_unit: u32,
    /// Number of fragments per unit.
    pub fragments_per_unit: u32,
    /// Number of units per batch.
    pub units_per_batch: u32,
    /// Bindings that every batch loads from a copy made before the first one. Only needed if there
    /// are several batches and units wait for others, which may be in a different batch.
    pub copied: Vec<usize>,
}

/// Folds the atomic operations of one [`FoldTarget`] into their words.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FoldPass {
    /// Index of the target in the kernel.
    pub position: usize,
    /// The operation and the binding it applies to.
    pub target: FoldTarget,
    /// The word that all of the operations are on, if the host knows it.
    pub word: Option<u32>,
}

/// A pass that counts the records of each unit, for launches that can't be planned without it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CountPass {
    /// What is counted.
    pub targets: LogTargets,
    /// Layout the log will have.
    pub layout: LogLayout,
    /// Number of units per batch.
    pub units_per_batch: u32,
    /// Maximum number of fragments in a batch of the log, or `None` if the log can't be
    /// [packed](LogPass::is_packed).
    pub packed_fragments_per_batch: Option<u32>,
    /// Approximate number of points drawn per record.
    pub points_per_record: u32,
}

/// The result of a [`CountPass`].
///
/// Plans and programs are cached per result, and every launch can have a different one. Counts are
/// therefore rounded, and those that a packed log uses are left out.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Counted {
    /// Nothing has been counted yet.
    #[default]
    Nothing,
    /// Upper bound on the records of any unit.
    Most(u64),
    /// The log should be packed, because most units have far fewer records than some others.
    Packed,
}

/// The next step of a launch.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum LaunchStage {
    /// The host needs the result of this pass to plan the launch.
    Count(CountPass),
    /// The launch is fully planned.
    Run(LaunchPlan),
}

/// The passes of a launch, in the order they run.
///
/// # Guarantees
///
/// - Every pass reads the bindings as they were before the launch. Direct passes run first, and a
///   page that the kernel loads from is only replaced after the last pass.
/// - Once an [`OrderPlanner`](super::OrderPlanner) has nothing to add, memory ends up as if the
///   accesses of all units ran in some order that keeps each unit's accesses to a word in program
///   order. Within a batch of units, the stores come first, then the operations of each
///   [`FoldPass`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct LaunchPlan {
    /// Passes that render to bindings.
    pub direct: Vec<DirectPass>,
    /// The pass for all other stores and for the atomic operations.
    pub log: Option<LogPass>,
}
