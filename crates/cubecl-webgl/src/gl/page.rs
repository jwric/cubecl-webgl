//! Pages: the textures that hold buffer memory.

use super::TexelRange;

/// Width of a page with more than one row.
pub const PAGE_WIDTH_TEXELS: u32 = 2048;
/// 32-bit words per texel.
pub const TEXEL_WORDS: u32 = 4;
/// Bytes per texel.
pub const TEXEL_BYTES: u64 = 16;

/// The size of a page's texture.
///
/// A page with a single row is only as wide as needed, so that small buffers don't take a whole
/// row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PageSize {
    /// Texels per row.
    pub width_texels: u32,
    /// Number of rows.
    pub height_texels: u32,
}

impl PageSize {
    /// Returns the smallest page size that holds `size_bytes`.
    pub fn from_bytes(size_bytes: u64) -> Self {
        let texels = size_bytes.div_ceil(TEXEL_BYTES).max(1);
        let width = u64::from(PAGE_WIDTH_TEXELS);
        Self {
            width_texels: texels.min(width) as u32,
            height_texels: texels.div_ceil(width) as u32,
        }
    }

    /// Returns a size for at least `texel_count` texels, rounded up to a power-of-two number of
    /// rows. With so few distinct sizes, a recycled page is more likely to fit.
    pub fn common_for_texels(texel_count: u32) -> Self {
        Self {
            width_texels: PAGE_WIDTH_TEXELS,
            height_texels: texel_count.div_ceil(PAGE_WIDTH_TEXELS).next_power_of_two(),
        }
    }

    /// Like [`common_for_texels`](Self::common_for_texels), but at most an eighth larger than
    /// needed, with eight sizes between consecutive powers of two. Used where many pages are alive
    /// at once.
    pub fn close_for_texels(texel_count: u32) -> Self {
        let rows = texel_count.div_ceil(PAGE_WIDTH_TEXELS);
        let step = (rows.next_power_of_two() / 16).max(1);
        Self {
            width_texels: PAGE_WIDTH_TEXELS,
            height_texels: rows.next_multiple_of(step),
        }
    }

    /// Returns the number of texels in the page.
    pub fn texel_count(&self) -> u32 {
        self.width_texels * self.height_texels
    }

    /// Returns the size of the page in bytes.
    pub fn size_bytes(&self) -> u64 {
        u64::from(self.texel_count()) * TEXEL_BYTES
    }
}

/// The texel format of a page.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum PageFormat {
    /// Four 32-bit words, `RGBA32UI`.
    #[default]
    Words,
    /// Four floats, `RGBA32F`. Draws can blend into them.
    Floats,
}

/// A texture with its size and format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Page {
    /// The texture.
    pub texture: glow::Texture,
    /// The size of the texture.
    pub size: PageSize,
    /// The texel format.
    pub format: PageFormat,
}

/// A byte range within a page.
#[derive(Debug, Clone, Copy)]
pub struct PageBytes {
    /// The page.
    pub page: Page,
    /// Offset of the first byte.
    pub offset_bytes: u64,
    /// Length of the range.
    pub size_bytes: u64,
}

impl PageBytes {
    /// Returns the texels that overlap the range.
    pub fn texels(&self) -> TexelRange {
        TexelRange {
            start: (self.offset_bytes / TEXEL_BYTES) as u32,
            end: (self.offset_bytes + self.size_bytes).div_ceil(TEXEL_BYTES) as u32,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_small_page_is_one_short_row() {
        let size = PageSize::from_bytes(40);
        assert_eq!((size.width_texels, size.height_texels), (3, 1));
    }

    #[test]
    fn a_large_page_has_whole_rows() {
        let size = PageSize::from_bytes(32 * 1024 + 1);
        assert_eq!((size.width_texels, size.height_texels), (2048, 2));
    }

    #[test]
    fn a_close_page_is_little_larger_than_it_has_to_be_and_one_of_few() {
        let rows_for = |rows: u32| PageSize::close_for_texels(rows * PAGE_WIDTH_TEXELS);
        assert_eq!(PageSize::close_for_texels(1).height_texels, 1);
        assert!((1..5000).all(|rows| {
            let taken = rows_for(rows).height_texels;
            taken >= rows && taken - rows <= rows / 8
        }));
        let sizes = (513..=1024).map(|rows| rows_for(rows).height_texels);
        assert_eq!(sizes.collect::<std::collections::BTreeSet<_>>().len(), 8);
    }

    #[test]
    fn an_empty_page_still_has_a_texel() {
        assert_eq!(PageSize::from_bytes(0).texel_count(), 1);
    }
}
