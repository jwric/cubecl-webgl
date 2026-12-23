//! The log to which units write their stores, and the atomic operations whose results are unused.
//!
//! A record has a header and a payload: the stored words, or one operand. The header holds the word
//! index and a number that identifies either the binding to write or the fold target to update.

use itertools::Itertools;

/// Number of bits in a record header that hold the word index.
pub const RECORD_WORD_BITS: u32 = 27;
/// Mask for the word index in a record header.
pub const RECORD_WORD_MASK: u32 = (1 << RECORD_WORD_BITS) - 1;
/// Header of an empty record.
pub const NO_RECORD: &str = "0xffffffffu";
/// Upper bound on the textures of a log, on devices that can render to that many at once.
const MAX_LOG_TEXTURES: usize = 8;
/// Number of record headers in a texel.
const TEXEL_HEADERS: usize = 4;

/// Payload size of a record, smallest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RecordWidth {
    /// One word, anywhere in a texel.
    One,
    /// Two words, in either half of a texel.
    Two,
    /// Four words, a whole texel.
    Four,
}

impl RecordWidth {
    /// Returns the widest record for stores of `word_count` words.
    pub fn from_word_count(word_count: u32) -> Self {
        match word_count {
            4.. => Self::Four,
            2 | 3 => Self::Two,
            _ => Self::One,
        }
    }

    /// Returns the number of words.
    pub fn word_count(&self) -> u32 {
        match self {
            Self::One => 1,
            Self::Two => 2,
            Self::Four => 4,
        }
    }

    /// Returns the GLSL type of the payload.
    pub fn as_glsl(&self) -> &'static str {
        match self {
            Self::One => "uint",
            Self::Two => "uvec2",
            Self::Four => "uvec4",
        }
    }

    /// Returns the supported numbers of records per fragment, smallest first. Each one requires
    /// another program.
    fn fragment_sizes(&self) -> &'static [u32] {
        match self {
            Self::One => &[2, 4, 8, 16],
            Self::Two => &[1, 2, 4, 8],
            Self::Four => &[1, 3, 6],
        }
    }
}

/// Layout of the records of a fragment across the textures of the log.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LogLayout {
    /// Payload size of a record.
    pub width: RecordWidth,
    /// Number of records per fragment.
    pub records_per_fragment: u32,
}

impl LogLayout {
    /// Returns the smallest layout that holds `record_count` records in one fragment, for a pass
    /// that can render to `target_count` textures. If none does, returns the one with the most
    /// records per fragment.
    ///
    /// # Assumptions
    ///
    /// - `target_count` is at least two.
    pub fn new(width: RecordWidth, record_count: u64, target_count: usize) -> Self {
        let layouts = width.fragment_sizes().iter().map(|size| Self {
            width,
            records_per_fragment: *size,
        });
        let mut layouts = layouts.filter(|layout| layout.texture_count() <= target_count);
        let fitting = layouts
            .clone()
            .find(|layout| u64::from(layout.records_per_fragment) >= record_count);
        let layout = fitting.or_else(|| layouts.next_back());
        layout.expect("a pass should render to two textures")
    }

    /// Returns the number of textures in the log.
    pub fn texture_count(&self) -> usize {
        let records = self.records_per_fragment as usize;
        match self.width {
            RecordWidth::One => records.div_ceil(2),
            RecordWidth::Two => records,
            RecordWidth::Four => self.header_textures() + records,
        }
    }

    /// Returns the number of textures that only hold headers. They come first.
    fn header_textures(&self) -> usize {
        match self.width {
            RecordWidth::Four => (self.records_per_fragment as usize).div_ceil(TEXEL_HEADERS),
            RecordWidth::One | RecordWidth::Two => 0,
        }
    }

    /// Returns the sampler names of the textures, in order.
    pub fn sampler_names(&self) -> &'static [&'static str] {
        const NAMES: [&str; MAX_LOG_TEXTURES] = ["l0", "l1", "l2", "l3", "l4", "l5", "l6", "l7"];
        &NAMES[..self.texture_count()]
    }

    /// Returns the GLSL function `log_store`, which keeps the records that belong to this fragment.
    pub fn to_log_store(self) -> String {
        let (records, payload) = (self.records_per_fragment, self.width.as_glsl());
        format!(
            "\
uint log_skipped, log_count;
uint log_at[{records}];
{payload} log_words[{records}];
void log_store(uint at, {payload} v) {{
  uint place = log_count - log_skipped;
  ++log_count;
  if (place < {records}u) {{ log_at[place] = at; log_words[place] = v; }}
}}
"
        )
    }

    /// Returns the statements that write the records of a fragment to the textures.
    pub fn to_log_writes(self) -> String {
        let records = self.records_per_fragment as usize;
        let header_textures = self.header_textures();
        let texel = |slot: usize| match (self.width, slot < header_textures) {
            (RecordWidth::One, _) => {
                let (one, other) = (slot * 2, slot * 2 + 1);
                format!("log_at[{one}], log_words[{one}], log_at[{other}], log_words[{other}]")
            }
            (RecordWidth::Two, _) => format!("log_at[{slot}], log_words[{slot}], 0u"),
            (RecordWidth::Four, true) => {
                let first = slot * TEXEL_HEADERS;
                let headers = (first..first + TEXEL_HEADERS).map(|record| match record < records {
                    true => format!("log_at[{record}]"),
                    false => "0u".into(),
                });
                headers.collect_vec().join(", ")
            }
            (RecordWidth::Four, false) => format!("log_words[{}]", slot - header_textures),
        };
        let writes =
            (0..self.texture_count()).map(|slot| format!("  o{slot} = uvec4({});\n", texel(slot)));
        writes.collect()
    }

    /// Returns the GLSL function `read_record`, which returns the header of a record and outputs
    /// its payload, repeated to fill a texel. Each unit takes `fragments` fragments and uses
    /// `per_unit` records of them.
    pub fn to_record_reader(self) -> String {
        let last = self.texture_count() - 1;
        let others =
            (0..last).map(|slot| format!("slot == {slot}u ? texelFetch(l{slot}, at, 0) : "));
        let texel = format!("{}texelFetch(l{last}, at, 0)", others.collect::<String>());
        let read = match self.width {
            RecordWidth::One => "\
  uvec4 pair = log_texel(place >> 1u, at);
  uvec2 record_words = (place & 1u) == 0u ? pair.xy : pair.zw;
  words = record_words.yyyy;
  return record_words.x;
"
            .to_string(),
            RecordWidth::Two => "\
  uvec4 all = log_texel(place, at);
  words = all.yzyz;
  return all.x;
"
            .to_string(),
            RecordWidth::Four => format!(
                "\
  words = log_texel({}u + place, at);
  return log_texel(place >> 2u, at)[place & 3u];
",
                self.header_textures(),
            ),
        };
        format!(
            "\
uvec4 log_texel(uint slot, ivec2 at) {{ return {texel}; }}
uint read_record(uint number, uint per_unit, uint fragments, out uvec4 words) {{
  uint place = number % per_unit;
  uint fragment = number / per_unit * fragments + place / {records}u;
  place %= {records}u;
  ivec2 at = ivec2(int(fragment & 2047u), int(fragment >> 11u));
{read}}}
",
            records = self.records_per_fragment,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_few_records_take_few_textures() {
        let textures = |width, count| LogLayout::new(width, count, 8).texture_count();
        let of_one = [1, 2, 3, 5, 8, 9, 100].map(|count| textures(RecordWidth::One, count));
        assert_eq!(of_one, [1, 1, 2, 4, 4, 8, 8]);
        let of_two = [1, 2, 3, 9].map(|count| textures(RecordWidth::Two, count));
        assert_eq!(of_two, [1, 2, 4, 8]);
        let of_four = [1, 2, 4, 9].map(|count| textures(RecordWidth::Four, count));
        assert_eq!(of_four, [2, 4, 8, 8]);
    }

    #[test]
    fn no_layout_takes_more_textures_than_a_pass_renders_to() {
        let widths = [RecordWidth::One, RecordWidth::Two, RecordWidth::Four];
        let records = widths.map(|width| LogLayout::new(width, 100, 4).records_per_fragment);
        assert_eq!(records, [8, 4, 3]);
    }
}
