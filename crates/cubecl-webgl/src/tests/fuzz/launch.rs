//! The launch of a [`Program`](super::program::Program).

use super::{program::Binding, random::Random};

/// Number of words per texel. Bindings start at a multiple of it.
const TEXEL_WORDS: u32 = 4;

/// The part of a buffer that a binding covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Slice {
    /// Index of the buffer.
    pub buffer: usize,
    /// Number of words before the slice, a multiple of four.
    pub start_word: u32,
    pub element_count: u32,
    /// Number of words per element.
    pub lanes: u32,
}

impl Slice {
    /// Returns the index of the first word after the slice.
    pub fn end_word(&self) -> u32 {
        self.start_word + self.element_count * self.lanes
    }
}

/// The size, scalar and buffers of a launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Launch {
    pub cube_dim: [u32; 3],
    pub cube_count: [u32; 3],
    pub scalar: u32,
    /// Seed for the contents of the buffers.
    pub contents_seed: u64,
    /// The slice of each binding, indexed by [`Binding`].
    pub slices: [Slice; 6],
    /// Number of words in each buffer after its last binding.
    pub spare_words: u32,
}

impl Launch {
    /// Returns the number of units per cube.
    pub fn cube_units(&self) -> u32 {
        self.cube_dim.iter().product()
    }

    pub fn unit_count(&self) -> u32 {
        self.cube_units() * self.cube_count.iter().product::<u32>()
    }

    pub fn slice(&self, binding: Binding) -> &Slice {
        &self.slices[binding as usize]
    }

    /// Returns the contents of every buffer before the launch.
    pub fn contents(&self) -> Vec<Vec<u32>> {
        let mut random = Random::from_seed(self.contents_seed);
        let mut counted = Random::from_seed(!self.contents_seed);
        let last = self.slices.iter().map(|slice| slice.buffer).max();
        let mut buffers: Vec<Vec<u32>> = (0..=last.unwrap_or(0))
            .map(|buffer| {
                let slices = self.slices.iter().filter(|slice| slice.buffer == buffer);
                let end = slices.map(Slice::end_word).max().unwrap_or(0) + self.spare_words;
                let words = end.next_multiple_of(TEXEL_WORDS);
                // Use a separate generator, so that the counters don't affect the other buffers.
                let random = match buffer < Binding::Counters as usize {
                    true => &mut random,
                    false => &mut counted,
                };
                (0..words).map(|_| random.next_word()).collect()
            })
            .collect();
        let units = self.unit_count();
        let mut table: Vec<u32> = (0..units).collect();
        for place in (1..table.len()).rev() {
            table.swap(place, random.next_below(place as u32 + 1) as usize);
        }
        let slice = self.slice(Binding::Table);
        let start = slice.start_word as usize;
        buffers[slice.buffer][start..start + table.len()].copy_from_slice(&table);
        buffers
    }

    /// Returns the index of the buffer with the units' notes.
    pub fn notes_buffer(&self) -> usize {
        self.slice(Binding::Notes).buffer
    }
}
