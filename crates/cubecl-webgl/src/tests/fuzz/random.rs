//! A seeded random number generator.

/// A random number generator whose output only depends on its seed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Random {
    state: u64,
}

impl Random {
    pub fn from_seed(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Returns the next number, which may be any `u32`.
    pub fn next_word(&mut self) -> u32 {
        // SplitMix64.
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut mixed = self.state;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((mixed ^ (mixed >> 31)) >> 32) as u32
    }

    /// Returns a number below `count`, or zero if `count` is zero.
    pub fn next_below(&mut self, count: u32) -> u32 {
        self.next_word() % count.max(1)
    }

    /// Returns `true` with a probability of one in `count`.
    pub fn next_one_in(&mut self, count: u32) -> bool {
        self.next_below(count) == 0
    }

    /// Returns one of `choices`.
    pub fn next_of<T: Clone>(&mut self, choices: &[T]) -> T {
        choices[self.next_below(choices.len() as u32) as usize].clone()
    }
}
