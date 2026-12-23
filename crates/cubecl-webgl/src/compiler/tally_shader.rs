//! Shaders that pack a log, so that each unit only takes the space its records need.
//!
//! A tally is a tree over the units with one texel per node. A node holds the number of records of
//! its units, the number of log fragments they take if each unit starts a new one, and the largest
//! record count of a single unit. Each leaf is one unit. Levels alternate between two pages,
//! because a pass can't sample a page it renders to.

use itertools::Itertools;

use super::{
    LogLayout, ShaderSource, SharedTexture, record_log::NO_RECORD, record_log::RecordWidth,
    shader::FULL_SCREEN,
};

/// Number of children per node.
pub const TALLY_CHILDREN: u32 = 8;
/// Upper bound on the levels of a tally.
pub const MAX_TALLY_LEVELS: usize = 12;
/// First row with the first texel of each level.
const LEVELS_ROW: usize = 2;
/// Number of `u_launch` rows in these programs.
pub const TALLY_ROWS: usize = LEVELS_ROW + MAX_TALLY_LEVELS / 4;

/// A program that builds or reads a tally.
///
/// Row 0 of `u_launch` holds the number of records per fragment, the first unit of the tally, and
/// the first record and fragment of the batch. Row 1 is specific to each program and documented
/// below. The rows after it hold the first texel of each level in its page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TallyShader {
    /// Sums the nodes of a level into the next one. Row 1 holds the first texel of the level, its
    /// number of nodes, and the first texel of the next level.
    Rise,
    /// Computes for each fragment of a log which unit it runs, and how many of the unit's records
    /// belong to earlier fragments. Row 1 starts with the index of the last level.
    Assign,
    /// Copies a log in which each unit starts a new fragment to one without gaps. Row 1 holds the
    /// index of the last level and the end of the batch's records.
    Pack(LogLayout),
}

impl TallyShader {
    /// Returns the source of the program.
    pub fn to_source(self) -> ShaderSource {
        match self {
            Self::Rise => source(&["nodes"], 1, RISE),
            Self::Assign => {
                let body = format!("{}{ASSIGN}", finder("y"));
                source(&["even", "odd"], 1, &body)
            }
            Self::Pack(layout) => {
                let samplers = layout.sampler_names().iter().copied();
                let samplers = samplers.chain(["even", "odd"]).collect_vec();
                let body = [finder("x"), layout.to_record_reader(), pack_main(layout)].concat();
                source(&samplers, layout.texture_count(), &body)
            }
        }
    }
}

const PREAMBLE: &str = "\
#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;
uniform uvec4 u_launch[ROWS];
#define LOG (u_launch[0])
#define OWN (u_launch[1])
#define HERE (uint(gl_FragCoord.y) * 2048u + uint(gl_FragCoord.x))
ivec2 place_of(uint at) { return ivec2(int(at & 2047u), int(at >> 11u)); }
";

/// Sums saturate at the largest value of a word.
const RISE: &str = "\
uvec2 added(uvec2 a, uvec2 b) {
  uvec2 sum = a + b;
  return uvec2(sum.x < a.x ? 0xffffffffu : sum.x, sum.y < a.y ? 0xffffffffu : sum.y);
}
void main() {
  uint first = (HERE - OWN.z) * CHILDREN;
  uvec4 total = uvec4(0u);
  for (uint at = first; at < min(first + CHILDREN, OWN.y); ++at) {
    uvec4 node = texelFetch(nodes, place_of(OWN.x + at), 0);
    total = uvec4(added(total.xy, node.xy), max(total.z, node.z), 0u);
  }
  o0 = total;
}
";

const ASSIGN: &str = "\
void main() {
  uint number = LOG.w + HERE;
  uvec2 passed;
  uint held;
  uint unit = unit_of(number, passed, held);
  o0 = uvec4(LOG.y + unit, (number - passed.y) * LOG.x, 0u, 0u);
}
";

/// Returns the GLSL function `unit_of`, which finds the unit that owns the record or fragment
/// `number`, depending on `lane`. It also outputs the number of records and fragments of the units
/// before it, and its own record count.
fn finder(lane: &str) -> String {
    format!(
        "\
uvec4 node_at(int level, uint at) {{
  ivec2 place = place_of(u_launch[{LEVELS_ROW} + level / 4][level % 4] + at);
  return (level & 1) == 0 ? texelFetch(even, place, 0) : texelFetch(odd, place, 0);
}}
uint unit_of(uint number, out uvec2 passed, out uint held) {{
  uint at = 0u;
  uvec4 node;
  passed = uvec2(0u);
  for (int level = int(OWN.x); level >= 0; --level) {{
    at *= CHILDREN;
    node = node_at(level, at);
    for (uint child = 1u; child < CHILDREN; ++child) {{
      if (number - passed.{lane} < node.{lane}) break;
      passed += node.xy;
      ++at;
      node = node_at(level, at);
    }}
  }}
  held = node.x;
  return at;
}}
"
    )
}

/// Returns a `main` that copies the records of one fragment. It only searches for a unit when the
/// previous one has no records left.
fn pack_main(layout: LogLayout) -> String {
    let (records, payload) = (layout.records_per_fragment, layout.width.as_glsl());
    let lanes = match layout.width {
        RecordWidth::One => "x",
        RecordWidth::Two => "xy",
        RecordWidth::Four => "xyzw",
    };
    format!(
        "\
void main() {{
  uint log_at[{records}];
  {payload} log_words[{records}];
  uint number = LOG.z + HERE * {records}u;
  uint place = 0u;
  uint held = 0u;
  uvec2 passed = uvec2(0u);
  for (int i = 0; i < {records}; ++i) {{
    log_at[i] = {NO_RECORD};
    log_words[i] = {payload}(0u);
    if (number < OWN.y) {{
      if (place >= held) {{
        unit_of(number, passed, held);
        place = number - passed.x;
      }}
      uvec4 words;
      log_at[i] = read_record((passed.y - LOG.w) * {records}u + place, {records}u, 1u, words);
      log_words[i] = words.{lanes};
      ++place;
      ++number;
    }}
  }}
{writes}}}
",
        writes = layout.to_log_writes(),
    )
}

/// Returns the program with this `body`, which samples `samplers` and renders to `target_count`
/// textures.
fn source(samplers: &[&str], target_count: usize, body: &str) -> ShaderSource {
    let declared = samplers
        .iter()
        .map(|name| format!("uniform usampler2D {name};\n"));
    let outputs =
        (0..target_count).map(|slot| format!("layout(location = {slot}) out uvec4 o{slot};\n"));
    let lines: String = declared.chain(outputs).collect();
    let fragment = format!("{PREAMBLE}{lines}{body}")
        .replace("ROWS", &TALLY_ROWS.to_string())
        .replace("CHILDREN", &format!("{TALLY_CHILDREN}u"));
    let named = samplers.iter().enumerate();
    ShaderSource {
        vertex: FULL_SCREEN.into(),
        fragment,
        samplers: named
            .map(|(unit, name)| (name.to_string(), SharedTexture::Log(unit)))
            .collect(),
    }
}
