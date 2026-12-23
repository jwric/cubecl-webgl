//! Selects how the atomic operations of a kernel run.

use crate::compiler::{AtomicKind, FoldKind};

/// Maximum number of words folded per draw. Each word takes a float texel in each render target.
pub const MAX_FOLDED_WORDS: u32 = 1 << 20;
/// Maximum number of times the records are drawn to cover all the words they may name.
const MAX_FOLD_WINDOWS: u32 = 4;

/// Maximum number of units for which each unit goes through the requests of all units before it.
const MAX_LISTED_UNITS: u32 = 512;

/// How an atomic operation whose result is used runs, once every unit has written its request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtomicRoute {
    /// Each unit goes through the requests of the units before it, one by one.
    Turns,
    /// All requests are for one word. A tree combines the operands of the units before each unit.
    Scan,
    /// The units are sorted by word, and each word is a [`Scan`](Self::Scan).
    Sort,
    /// In each round, one unit per word gets its turn. The rest wait for the next round.
    Rounds,
}

impl AtomicRoute {
    /// Selects the route of `kind` for `unit_count` units. `is_one_word` means that all of them use
    /// a single word, known to the host.
    pub fn new(kind: AtomicKind, unit_count: u32, is_one_word: bool) -> Self {
        let is_chain = kind == AtomicKind::CompareExchange;
        match (unit_count <= MAX_LISTED_UNITS, is_chain, is_one_word) {
            (true, _, _) => Self::Turns,
            // Whether a compare-exchange succeeds depends on all of those before it.
            (false, true, _) => Self::Rounds,
            (false, false, true) => Self::Scan,
            (false, false, false) => Self::Sort,
        }
    }
}

/// How the records of atomic operations with unused results are folded into their words.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FoldRoute {
    /// Blending combines the operands of each word into one, which is then applied to the word.
    Blend(FoldKind),
    /// A tree combines the operands of a single word.
    Reduce,
    /// Each record is answered like the request of a unit.
    Ask,
}

impl FoldRoute {
    /// Selects the route of `kind` on `word_count` words. `is_one_word` means that all operations
    /// are on a single word, known to the host. `can_blend` tells whether the device blends into
    /// float textures.
    pub fn new(kind: AtomicKind, is_one_word: bool, word_count: u32, can_blend: bool) -> Self {
        let has_room = word_count <= MAX_FOLDED_WORDS * MAX_FOLD_WINDOWS;
        let fold = FoldKind::try_from_atomic(kind).filter(|_| can_blend && has_room);
        match (is_one_word, fold) {
            // Points on the same texel are blended one after another, which takes several times as
            // long.
            (true, _) => Self::Reduce,
            (false, Some(fold)) => Self::Blend(fold),
            (false, None) => Self::Ask,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn operands_nobody_looks_back_at_are_blended_where_floats_can_be() {
        let route = |can_blend| FoldRoute::new(AtomicKind::Add, false, 256, can_blend);
        assert_eq!(route(true), FoldRoute::Blend(FoldKind::Digits));
        assert_eq!(route(false), FoldRoute::Ask);
    }

    #[test]
    fn operands_of_more_words_than_there_is_room_to_blend_ask() {
        let route = FoldRoute::new(AtomicKind::Add, false, 5 * MAX_FOLDED_WORDS, true);
        assert_eq!(route, FoldRoute::Ask);
    }

    #[test]
    fn operations_on_one_word_are_joined_in_a_tree() {
        let route = FoldRoute::new(AtomicKind::Add, true, 256, true);
        assert_eq!(route, FoldRoute::Reduce);
        let used = AtomicRoute::new(AtomicKind::Add, 1 << 20, true);
        assert_eq!(used, AtomicRoute::Scan);
    }

    #[test]
    fn compare_exchanges_have_every_turn() {
        let route = AtomicRoute::new(AtomicKind::CompareExchange, 1 << 20, true);
        assert_eq!(route, AtomicRoute::Rounds);
    }

    #[test]
    fn a_few_units_go_through_one_another() {
        for kind in [AtomicKind::CompareExchange, AtomicKind::Add] {
            assert_eq!(AtomicRoute::new(kind, 64, false), AtomicRoute::Turns);
        }
    }
}
