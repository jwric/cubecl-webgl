//! Word ranges, and the texels they cover fully or partially.

use super::{
    gl_device::{ALL_WORDS, WordMask},
    page::TEXEL_WORDS,
    texel_rect::TexelRange,
};

/// The words `start..end` of a page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WordRange {
    /// The first word.
    pub start: u32,
    /// One past the last word.
    pub end: u32,
}

/// Texels, and which of their words are part of a range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaskedTexels {
    /// The texels.
    pub texels: TexelRange,
    /// The words of each texel that are in the range.
    pub mask: WordMask,
}

impl WordRange {
    /// Returns whether the range has no words.
    pub fn is_empty(&self) -> bool {
        self.start >= self.end
    }

    /// Returns the number of words in the range.
    pub fn word_count(&self) -> u32 {
        self.end.saturating_sub(self.start)
    }

    /// Returns the smallest range that contains both `self` and `other`. Neither may be empty.
    pub fn hull(&self, other: &Self) -> Self {
        Self {
            start: self.start.min(other.start),
            end: self.end.max(other.end),
        }
    }

    /// Returns every texel that has at least one word in the range.
    pub fn texels(&self) -> TexelRange {
        TexelRange {
            start: self.start / TEXEL_WORDS,
            end: self.end.div_ceil(TEXEL_WORDS),
        }
    }

    /// Splits the range into texels it covers fully and texels it covers partially.
    pub fn to_masked_texels(self) -> impl Iterator<Item = MaskedTexels> {
        let first_whole = self.start.div_ceil(TEXEL_WORDS);
        let end_whole = (self.end / TEXEL_WORDS).max(first_whole);
        let texels = self.texels();
        let whole = TexelRange {
            start: first_whole,
            end: end_whole,
        };
        let head = TexelRange {
            start: texels.start,
            end: first_whole.min(texels.end),
        };
        let tail = TexelRange {
            start: end_whole.max(head.end),
            end: texels.end,
        };
        let range = self;
        [(head, false), (whole, true), (tail, false)]
            .into_iter()
            .filter(|(texels, _)| !texels.is_empty())
            .map(move |(texels, is_whole)| MaskedTexels {
                texels,
                mask: match is_whole {
                    true => ALL_WORDS,
                    false => range.mask_of(texels.start),
                },
            })
    }
}

impl WordRange {
    /// Returns which words of `texel` are in the range.
    fn mask_of(&self, texel: u32) -> WordMask {
        core::array::from_fn(|word| {
            let word = texel * TEXEL_WORDS + word as u32;
            (self.start..self.end).contains(&word)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masked_texels_hold_every_word_once() {
        for start in 0..14 {
            for end in start..18 {
                let range = WordRange { start, end };
                let words: Vec<u32> = range
                    .to_masked_texels()
                    .flat_map(|part| {
                        (part.texels.start..part.texels.end).flat_map(move |texel| {
                            (0..TEXEL_WORDS)
                                .filter(move |word| part.mask[*word as usize])
                                .map(move |word| texel * TEXEL_WORDS + word)
                        })
                    })
                    .collect();
                assert_eq!(words, (start..end).collect::<Vec<_>>(), "{start}..{end}");
            }
        }
    }

    #[test]
    fn whole_texels_are_one_part() {
        let range = WordRange { start: 8, end: 64 };
        assert_eq!(range.to_masked_texels().count(), 1);
    }
}
