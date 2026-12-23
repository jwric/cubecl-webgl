//! Texel ranges, and the rectangles that cover them in a page.

use super::page::PAGE_WIDTH_TEXELS;

/// The texels `start..end`, numbered row by row through a page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TexelRange {
    /// The first texel.
    pub start: u32,
    /// One past the last texel.
    pub end: u32,
}

/// A rectangle of texels in a page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TexelRect {
    /// The first column.
    pub x: u32,
    /// The first row.
    pub y: u32,
    /// Number of columns.
    pub width_texels: u32,
    /// Number of rows.
    pub height_texels: u32,
}

impl TexelRange {
    /// Returns whether the range has no texels.
    pub fn is_empty(&self) -> bool {
        self.start >= self.end
    }

    /// Splits the range into rectangles that cover it exactly, in order: the end of the first row,
    /// the whole rows, and the start of the last row. Empty rectangles are left out.
    pub fn to_rects(self) -> impl Iterator<Item = TexelRect> {
        let first_whole_row = self.start.div_ceil(PAGE_WIDTH_TEXELS);
        let end_row = self.end / PAGE_WIDTH_TEXELS;
        let head_end = self.end.min(first_whole_row * PAGE_WIDTH_TEXELS);
        let tail_start = self.start.max(end_row * PAGE_WIDTH_TEXELS).max(head_end);
        let rows = TexelRect {
            x: 0,
            y: first_whole_row,
            width_texels: PAGE_WIDTH_TEXELS,
            height_texels: end_row.saturating_sub(first_whole_row),
        };
        [
            Self::row_piece(self.start, head_end),
            rows,
            Self::row_piece(tail_start, self.end),
        ]
        .into_iter()
        .filter(|rect| rect.width_texels > 0 && rect.height_texels > 0)
    }
}

impl TexelRange {
    /// Returns the rectangle for the texels `start..end`, which must be in the same row.
    fn row_piece(start: u32, end: u32) -> TexelRect {
        TexelRect {
            x: start % PAGE_WIDTH_TEXELS,
            y: start / PAGE_WIDTH_TEXELS,
            width_texels: end.saturating_sub(start),
            height_texels: 1,
        }
    }
}

impl TexelRect {
    /// Returns the number of texels in the rectangle.
    pub fn texel_count(&self) -> u32 {
        self.width_texels * self.height_texels
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Returns the texels covered by the rectangles of `start..end`, in order.
    fn covered(start: u32, end: u32) -> Vec<u32> {
        TexelRange { start, end }
            .to_rects()
            .flat_map(|rect| {
                (0..rect.height_texels).flat_map(move |row| {
                    (0..rect.width_texels)
                        .map(move |column| (rect.y + row) * PAGE_WIDTH_TEXELS + rect.x + column)
                })
            })
            .collect()
    }

    #[test]
    fn rects_cover_the_range_once_and_in_order() {
        let bounds = [0, 1, 5, 2047, 2048, 2049, 4095, 4096, 4097, 6144, 7000];
        for start in bounds {
            for end in bounds.into_iter().filter(|end| *end >= start) {
                assert_eq!(covered(start, end), (start..end).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn a_range_of_whole_rows_is_one_rect() {
        let range = TexelRange {
            start: 2048,
            end: 8192,
        };
        assert_eq!(range.to_rects().count(), 1);
    }
}
