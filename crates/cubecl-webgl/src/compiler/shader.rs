//! The shaders that run a [`GlslKernel`].

use core::fmt::Write;

use itertools::Itertools;

use super::{
    FoldTarget, GlslKernel, LogLayout, MAX_ADDED_BINDING_COUNT, RecordWidth,
    helpers::helper_sources,
    record_log::{NO_RECORD, RECORD_WORD_BITS, RECORD_WORD_MASK},
};
use crate::launch::MAX_DIGIT_COUNT;

/// Row of `u_launch` with the parameters of the pass.
const PASS_WORDS_ROW: usize = 1;

/// First row of `u_launch` that describes a binding. The last word of these rows is zero.
const BINDINGS_ROW: usize = 2;

/// Offset of the phase words from the end of the binding rows. The two rows before them hold the
/// first cube of the batch and the number of cubes along each axis.
const PHASE_WORDS_ROW: usize = 2;

/// Upper bound on the bindings of a kernel. A fragment shader can sample at least sixteen textures.
pub const MAX_BINDING_COUNT: usize = 15;
/// Upper bound on the bindings of a piece: those of the kernel and those that [`Phases`] adds.
///
/// [`Phases`]: super::Phases
pub const MAX_PIECE_BINDING_COUNT: usize = MAX_BINDING_COUNT + MAX_ADDED_BINDING_COUNT;
/// Upper bound on the [`FoldTarget`](super::FoldTarget)s of a kernel. A record header has five bits
/// to identify a binding or a fold target, and all ones marks an empty record.
pub const MAX_FOLD_COUNT: usize = 31 - MAX_PIECE_BINDING_COUNT;
/// First row that describes a binding in the program of [`scatter_source`].
pub const SCATTER_BINDINGS_ROW: usize = 2;
/// Number of `u_launch` rows in the program of [`scatter_source`].
pub const SCATTER_ROWS: usize = SCATTER_BINDINGS_ROW + MAX_PIECE_BINDING_COUNT;
/// Number of classes that [`census_source`] sorts numbers into.
pub const CENSUS_CLASS_COUNT: u32 = 128;
/// Number of bits below the highest set bit that distinguish classes.
const CENSUS_EXTRA_BITS: u32 = 2;

/// Vertex shader that covers the render target with one triangle.
pub const FULL_SCREEN: &str = "\
#version 300 es
void main() {
  gl_Position = vec4(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0, 0.0, 1.0);
}
";

/// Describes a program to generate for a kernel.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ShaderRequest {
    /// How the program runs the kernel.
    pub variant: ShaderVariant,
    /// Capacity of the info block, in rows of four words.
    pub info_rows: usize,
}

/// Accesses that units log.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct LogTargets {
    /// Bindings whose stores are logged.
    pub bindings: Vec<usize>,
    /// Positions of the kernel's [`FoldTarget`](super::FoldTarget)s whose operands are logged.
    pub folds: Vec<usize>,
}

/// A way of running a kernel.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ShaderVariant {
    /// Each fragment is a texel of the bindings in `targets` and runs the units that store to it.
    Direct {
        /// Bindings to render to, in the order of the draw buffers.
        targets: Vec<usize>,
        /// Whether words that no unit stores to keep their old value, read from the binding.
        is_merged: bool,
        /// Whether the unit that stores to a word is computed from the digits of its address, at
        /// most [`MAX_DIGIT_COUNT`] of them.
        is_told: bool,
    },
    /// Each fragment runs one unit and writes some or all of its records to the log.
    Log {
        /// Accesses to log.
        targets: LogTargets,
        /// Layout of the records in the log.
        layout: LogLayout,
        /// Whether a texture assigns a unit and a range of its records to each fragment. Otherwise
        /// every unit gets the same number of fragments.
        is_packed: bool,
    },
    /// Each fragment runs one unit and counts its records.
    Count {
        /// Accesses to count.
        targets: LogTargets,
        /// Size of a record.
        width: RecordWidth,
    },
}

/// A texture that a shader samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SharedTexture {
    /// The page of a binding.
    Binding(usize),
    /// An input that isn't a binding, such as a texture of the log.
    Log(usize),
}

/// The source of a program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderSource {
    /// Vertex shader.
    pub vertex: String,
    /// Fragment shader.
    pub fragment: String,
    /// Name and texture of each sampler, by texture unit.
    pub samplers: Vec<(String, SharedTexture)>,
}

impl GlslKernel {
    /// Generates the program that runs the kernel as described by `request`.
    pub fn to_shader(&self, request: &ShaderRequest) -> ShaderSource {
        let sampled = self.sampled(&request.variant);
        let mut fragment = self.preamble(&sampled, request);
        fragment.push_str(&record_function(&request.variant));
        for binding in 0..self.io.len() {
            fragment.push_str(&store_functions(&request.variant, binding));
        }
        for (position, fold) in self.folds.iter().enumerate() {
            fragment.push_str(&fold_function(&request.variant, position, fold));
        }
        let text = format!("{}{}", self.declarations, self.body);
        let named = |binding: &usize| text.contains(&format!("place_{binding}("));
        let places = (0..self.io.len()).filter(named).map(place_function);
        fragment.extend(places);
        let groups = (0..self.io.len()).cartesian_product([2, 4]);
        let named =
            |(binding, count): &(usize, u32)| text.contains(&format!("sg{count}_{binding}("));
        let groups = groups.filter(named);
        fragment.extend(groups.map(|group| group_function(&request.variant, group)));
        let named = |binding: &usize| text.contains(&format!("word_count_{binding}("));
        let counts = (0..self.io.len()).filter(named).map(word_count_function);
        fragment.extend(counts);
        fragment.push_str(&helper_sources(&text));
        let main = main_function(&request.variant);
        write!(fragment, "{self}{main}").expect("writing to a string should succeed");
        let samplers = sampled
            .into_iter()
            .map(|binding| (format!("s{binding}"), SharedTexture::Binding(binding)));
        let is_packed = matches!(
            request.variant,
            ShaderVariant::Log {
                is_packed: true,
                ..
            }
        );
        let shares = is_packed.then(|| ("shares".into(), SharedTexture::Log(0)));
        let samplers = samplers.chain(shares);
        ShaderSource {
            vertex: FULL_SCREEN.into(),
            fragment,
            samplers: samplers.collect(),
        }
    }
}

impl GlslKernel {
    /// Returns the bindings that `variant` samples, in order.
    fn sampled(&self, variant: &ShaderVariant) -> Vec<usize> {
        let merged: &[usize] = match variant {
            ShaderVariant::Direct {
                targets,
                is_merged: true,
                ..
            } => targets,
            _ => &[],
        };
        let sampled = self.loaded().chain(merged.iter().copied());
        sampled.sorted().dedup().collect()
    }

    fn preamble(&self, sampled: &[usize], request: &ShaderRequest) -> String {
        let dim = self.cube_dim;
        let mut text = format!(
            "\
#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;
uniform uvec4 u_launch[{rows}];
const uvec3 CUBE_DIM = uvec3({x}u, {y}u, {z}u);
#define CUBE_COUNT (u_launch[0].xyz)
#define UNIT_COUNT (u_launch[0].w)
#define PASS (u_launch[{PASS_WORDS_ROW}])
#define HIDDEN_ZERO (u_launch[{BINDINGS_ROW}].w)
uint absolute_pos, unit_pos, cube_pos;
uvec3 unit_at, cube_at;
{set_unit}",
            set_unit = self.set_unit_function(),
            rows = self.launch_rows() + digit_rows(&request.variant),
            x = dim.x,
            y = dim.y,
            z = dim.z,
        );
        text.push_str(&format!("#define DIGITS {row}\n", row = self.launch_rows()));
        let info_rows = request.info_rows;
        if self.reads_info {
            text.push_str(&format!(
                "layout(std140) uniform Info {{ uvec4 info[{info_rows}]; }};\n"
            ));
        }
        for binding in sampled {
            text.push_str(&load_functions(*binding));
        }
        text
    }
}

impl GlslKernel {
    /// Returns the number of `u_launch` rows, without those for digits.
    fn launch_rows(&self) -> usize {
        let phase_rows = self
            .phase_word_count
            .map_or(0, |count| PHASE_WORDS_ROW + count.div_ceil(4));
        BINDINGS_ROW + self.io.len() + phase_rows
    }

    /// Returns the GLSL function that computes a unit's builtins from its index.
    fn set_unit_function(&self) -> String {
        let dim = self.cube_dim;
        let (x, y, count) = (dim.x, dim.y, dim.num_elems());
        let unit_at = format!(
            "  uint row = unit_pos / {x}u;
  unit_at = uvec3(unit_pos % {x}u, row % {y}u, row / {y}u);\n"
        );
        if self.phase_word_count.is_none() {
            return format!(
                "\
void set_unit(uint unit) {{
  absolute_pos = unit;
  unit_pos = unit % {count}u;
  cube_pos = unit / {count}u;
{unit_at}  uint cube_row = cube_pos / CUBE_COUNT.x;
  cube_at = uvec3(cube_pos % CUBE_COUNT.x, cube_row % CUBE_COUNT.y, cube_row / CUBE_COUNT.y);
}}
"
            );
        }
        // A phase may run only some of the cubes, with units numbered from zero.
        let row = BINDINGS_ROW + self.io.len();
        let (boxes, words) = (row + 1, row + PHASE_WORDS_ROW);
        format!(
            "\
#define phase_word(n) (u_launch[{words} + (n) / 4][(n) % 4])
uint unit_index, cube_index;
void set_unit(uint unit) {{
  unit_index = unit;
  unit_pos = unit % {count}u;
  cube_index = unit / {count}u;
{unit_at}  uvec3 cubes = u_launch[{boxes}].xyz;
  uint cube_row = cube_index / cubes.x;
  cube_at = u_launch[{row}].xyz
    + uvec3(cube_index % cubes.x, cube_row % cubes.y, cube_row / cubes.y);
  cube_pos = cube_at.x + CUBE_COUNT.x * (cube_at.y + CUBE_COUNT.y * cube_at.z);
  absolute_pos = cube_pos * {count}u + unit_pos;
}}
"
        )
    }
}

/// Returns the GLSL functions that load words from `binding`.
///
/// LLVM-based drivers may keep texels as floats. If the shader masks off the sign bit of a word and
/// compares it with zero, they compare floats, and with denormals flushed every number below 2^23
/// equals zero. The XOR with a zero that the optimizer can't see keeps the words integers.
fn load_functions(binding: usize) -> String {
    let row = BINDINGS_ROW + binding;
    format!(
        "\
uniform usampler2D s{binding};
uvec4 ld4_{binding}(uint w) {{
  uint t = u_launch[{row}].x + (w >> 2u);
  return texelFetch(s{binding}, ivec2(int(t & 2047u), int(t >> 11u)), 0) ^ HIDDEN_ZERO;
}}
uvec2 ld2_{binding}(uint w) {{
  uvec4 v = ld4_{binding}(w);
  return (w & 2u) == 0u ? v.xy : v.zw;
}}
uint ld_{binding}(uint w) {{ return ld4_{binding}(w)[w & 3u]; }}
"
    )
}

/// Returns the GLSL function that identifies a word of `binding` by its page and its position
/// there. The result is the same for every binding that contains the word.
fn place_function(binding: usize) -> String {
    let row = BINDINGS_ROW + binding;
    format!(
        "uint place_{binding}(uint w) {{ \
         return (u_launch[{row}].z << {RECORD_WORD_BITS}u) | (u_launch[{row}].x * 4u + w); }}\n"
    )
}

/// Returns the GLSL function that returns the size of `binding` in words.
fn word_count_function(binding: usize) -> String {
    let row = BINDINGS_ROW + binding;
    format!("uint word_count_{binding}() {{ return u_launch[{row}].y; }}\n")
}

/// Returns the GLSL functions that store to `binding` in `variant`.
fn store_functions(variant: &ShaderVariant, binding: usize) -> String {
    match variant {
        ShaderVariant::Direct {
            targets, is_merged, ..
        } => match targets.contains(&binding) {
            true => direct_store_functions(binding, *is_merged),
            false => no_store_functions(binding),
        },
        ShaderVariant::Log {
            targets,
            layout: LogLayout { width, .. },
            ..
        }
        | ShaderVariant::Count { targets, width } => match targets.bindings.contains(&binding) {
            true => log_store_functions(binding, *width),
            false => no_store_functions(binding),
        },
    }
}

/// Returns the GLSL function that stores `count` adjacent words to `binding`, with no requirement
/// on the alignment of the first.
fn group_function(variant: &ShaderVariant, (binding, count): (usize, u32)) -> String {
    let body = match variant {
        ShaderVariant::Direct { .. } => {
            let each = (0..count).map(|lane| format!("st_{binding}(w + {lane}u, v[{lane}]);"));
            each.collect::<Vec<_>>().join(" ")
        }
        // A record holds all of the words, or as many as its width allows.
        ShaderVariant::Log { .. } | ShaderVariant::Count { .. } => {
            format!("st{count}_{binding}(w, v);")
        }
    };
    format!("void sg{count}_{binding}(uint w, uvec{count} v) {{ {body} }}\n")
}

/// Returns the GLSL function that applies an operation to a word of `fold`, the target at
/// `position`.
fn fold_function(variant: &ShaderVariant, position: usize, fold: &FoldTarget) -> String {
    let is_kept = match variant {
        ShaderVariant::Direct { .. } => false,
        ShaderVariant::Log { targets, .. } | ShaderVariant::Count { targets, .. } => {
            targets.folds.contains(&position)
        }
    };
    let row = BINDINGS_ROW + fold.buffer;
    let slot = fold_slot(position);
    let body = is_kept.then(|| {
        format!("if (w < u_launch[{row}].y) log_store(({slot}u << {RECORD_WORD_BITS}u) | w, v); ")
    });
    format!(
        "void fold_{position}(uint w, uint v) {{ {}}}\n",
        body.unwrap_or_default()
    )
}

/// Returns the number that identifies the fold target at `position` in a record header. Smaller
/// numbers are bindings.
pub fn fold_slot(position: usize) -> u32 {
    (MAX_PIECE_BINDING_COUNT + position) as u32
}

/// Returns the GLSL function that receives the records of `variant`.
fn record_function(variant: &ShaderVariant) -> String {
    match variant {
        ShaderVariant::Direct { .. } => String::new(),
        ShaderVariant::Log { layout, .. } => layout.to_log_store(),
        ShaderVariant::Count { width, .. } => {
            let payload = width.as_glsl();
            format!("uint log_count;\nvoid log_store(uint at, {payload} v) {{ ++log_count; }}\n")
        }
    }
}

fn no_store_functions(binding: usize) -> String {
    format!(
        "\
void st_{binding}(uint w, uint v) {{}}
void st2_{binding}(uint w, uvec2 v) {{}}
void st4_{binding}(uint w, uvec4 v) {{}}
"
    )
}

fn direct_store_functions(binding: usize, is_merged: bool) -> String {
    // A mask of the stored words is only needed to merge them with the old ones.
    let [one, two, four] =
        ["1u << (w & 3u)", "3u << (w & 2u)", "15u"].map(|bits| match is_merged {
            true => format!(" m{binding} |= {bits};"),
            false => String::new(),
        });
    format!(
        "\
uvec4 w{binding};
uint m{binding};
uint t{binding};
void st_{binding}(uint w, uint v) {{
  if ((w >> 2u) == t{binding}) {{ w{binding}[w & 3u] = v;{one} }}
}}
void st2_{binding}(uint w, uvec2 v) {{
  if ((w >> 2u) == t{binding}) {{
    if ((w & 2u) == 0u) {{ w{binding}.xy = v; }} else {{ w{binding}.zw = v; }}{two}
  }}
}}
void st4_{binding}(uint w, uvec4 v) {{
  if ((w >> 2u) == t{binding}) {{ w{binding} = v;{four} }}
}}
"
    )
}

fn log_store_functions(binding: usize, width: RecordWidth) -> String {
    let words = width.word_count();
    let row = BINDINGS_ROW + binding;
    let store = |count: u32| {
        let calls = (0..count / words).map(|record| {
            let first = record * words;
            let value = match (count, width) {
                (1, _) => "v".to_string(),
                (_, RecordWidth::One) => format!("v[{first}]"),
                (4, RecordWidth::Two) => format!("uvec2(v[{first}], v[{}])", first + 1),
                _ => "v".into(),
            };
            format!(
                "if (w + {first}u < u_launch[{row}].y) \
                 log_store(({binding}u << {RECORD_WORD_BITS}u) | (w + {first}u), {value});"
            )
        });
        calls.collect::<Vec<_>>().join(" ")
    };
    format!(
        "\
void st_{binding}(uint w, uint v) {{ {one} }}
void st2_{binding}(uint w, uvec2 v) {{ {two} }}
void st4_{binding}(uint w, uvec4 v) {{ {four} }}
",
        one = store(1),
        two = store(2),
        four = store(4),
    )
}

/// Returns the `main` function of the fragment shader.
fn main_function(variant: &ShaderVariant) -> String {
    match variant {
        ShaderVariant::Direct {
            targets,
            is_merged,
            is_told,
        } => direct_main(targets, *is_merged, *is_told),
        ShaderVariant::Log {
            layout, is_packed, ..
        } => log_main(*layout, *is_packed),
        ShaderVariant::Count { .. } => count_main(),
    }
}

/// Returns the number of `u_launch` rows that describe the digits of an address: one for their
/// count, then one per digit.
fn digit_rows(variant: &ShaderVariant) -> usize {
    match variant {
        ShaderVariant::Direct { is_told: true, .. } => 1 + MAX_DIGIT_COUNT,
        _ => 0,
    }
}

/// Returns a `main` that runs the units that may store to the fragment's texel, in order.
fn direct_main(targets: &[usize], is_merged: bool, is_told: bool) -> String {
    let outputs = targets.iter().enumerate();
    let outputs = outputs
        .map(|(slot, _)| format!("layout(location = {slot}) out uvec4 o{slot};\n"))
        .join("");
    let resets = targets
        .iter()
        .map(|target| format!("  w{target} = uvec4(0u); m{target} = 0u; t{target} = texel;\n"))
        .join("");
    let writes = targets
        .iter()
        .enumerate()
        .map(|(slot, target)| match is_merged {
            true => format!(
                "  uvec4 old{slot} = ld4_{target}(texel * 4u);
  o{slot} = uvec4(
    (m{target} & 1u) != 0u ? w{target}.x : old{slot}.x,
    (m{target} & 2u) != 0u ? w{target}.y : old{slot}.y,
    (m{target} & 4u) != 0u ? w{target}.z : old{slot}.z,
    (m{target} & 8u) != 0u ? w{target}.w : old{slot}.w);\n"
            ),
            false => format!("  o{slot} = w{target};\n"),
        })
        .join("");
    let runs = match is_told {
        true => TOLD_RUNS,
        false => LINE_RUNS,
    };
    // `PASS` holds the slope of the address, its smallest and largest offset, and the first texel.
    format!(
        "\
{outputs}int floor_div(int a, int b) {{ return a >= 0 ? a / b : -((b - 1 - a) / b); }}
void main() {{
  uint texel = uint(gl_FragCoord.y) * 2048u + uint(gl_FragCoord.x) - PASS.w;
{resets}{runs}{writes}}}
"
    )
}

/// Runs the units whose linear address can fall in the texel.
const LINE_RUNS: &str = "  \
  int slope = int(PASS.x);
  int word = int(texel * 4u);
  int first = 0;
  int last = int(UNIT_COUNT) - 1;
  if (slope > 0) {
    first = max(first, -floor_div(int(PASS.z) - word, slope));
    last = min(last, floor_div(word + 3 - int(PASS.y), slope));
  }
  for (int unit = first; unit <= last; ++unit) {
    set_unit(uint(unit));
    kernel();
  }
";

/// Computes the unit that stores to each word of the texel and runs it. Consecutive words with the
/// same unit run it once.
const TOLD_RUNS: &str = "  \
  uint held = 0xffffffffu;
  for (int lane = 0; lane < 4; ++lane) {
    int past = int(texel * 4u) + lane - int(PASS.y);
    if (past < 0) continue;
    uint left = uint(past);
    uint unit = 0u;
    bool is_some = true;
    for (int i = 1; i <= int(u_launch[DIGITS].x); ++i) {
      uvec3 row = u_launch[DIGITS + i].xyz;
      uint digit = left / row.x;
      left -= digit * row.x;
      is_some = is_some && digit < row.y;
      unit += digit * row.z;
    }
    if (is_some && left <= uint(int(PASS.z) - int(PASS.y)) && unit != held) {
      held = unit;
      set_unit(unit);
      kernel();
    }
  }
";

/// Computes the unit of a fragment and the number of its records in earlier fragments, when every
/// unit has the same number of fragments.
const EVEN_SHARE: &str = "  \
  uint fragment = uint(gl_FragCoord.y) * 2048u + uint(gl_FragCoord.x);
  uint unit = PASS.x + fragment / PASS.y;
  log_skipped = (fragment % PASS.y) * RECORDS;
";

/// Reads the same from a texture.
const TOLD_SHARE: &str = "  \
  uvec4 share = texelFetch(shares, ivec2(gl_FragCoord.xy), 0);
  uint unit = share.x;
  log_skipped = share.y;
";

/// Returns a `main` that runs one unit and writes the records that belong to this fragment.
fn log_main(layout: LogLayout, is_packed: bool) -> String {
    let outputs = (0..layout.texture_count())
        .map(|slot| format!("layout(location = {slot}) out uvec4 o{slot};\n"))
        .join("");
    let writes = layout.to_log_writes();
    let records = layout.records_per_fragment;
    // `PASS` holds the first unit and the number of fragments per unit.
    let (shares, share) = match is_packed {
        true => ("uniform usampler2D shares;\n", TOLD_SHARE),
        false => ("", EVEN_SHARE),
    };
    let share = share.replace("RECORDS", &format!("{records}u"));
    format!(
        "\
{outputs}{shares}void main() {{
{share}  log_count = 0u;
  for (int i = 0; i < {records}; ++i) log_at[i] = {NO_RECORD};
  if (unit < UNIT_COUNT) {{
    set_unit(unit);
    kernel();
  }}
{writes}}}
"
    )
}

/// Returns a `main` that runs one unit and outputs a leaf of a tally: the unit's record count, the
/// fragments those records need, and the largest record count, which is its own.
///
/// GPUs shade blocks of 2x2 pixels, even if only some of them are drawn. The loads of a unit that
/// doesn't exist return arbitrary values, so its loops could run for any number of iterations. The
/// bounds check on the unit prevents this.
fn count_main() -> String {
    // `PASS` holds the first unit and the number of records per fragment.
    "\
layout(location = 0) out uvec4 o0;
void main() {
  uint unit = PASS.x + uint(gl_FragCoord.y) * 2048u + uint(gl_FragCoord.x);
  log_count = 0u;
  if (unit < UNIT_COUNT) {
    set_unit(unit);
    kernel();
  }
  uint fragments = log_count / PASS.y + (log_count % PASS.y == 0u ? 0u : 1u);
  o0 = uvec4(log_count, fragments, log_count, 0u);
}
"
    .into()
}

/// Returns a program that sorts the numbers in a page into [`CENSUS_CLASS_COUNT`] classes. It draws
/// one point per nonzero number, which marks the texel of its class.
pub fn census_source() -> ShaderSource {
    // `u_launch` holds the texel of the first number, the distance to the next in texels, and the
    // lane.
    let vertex = format!(
        "\
#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;
uniform uvec4 u_launch[1];
uniform usampler2D l0;
void main() {{
  uint texel = u_launch[0].x + uint(gl_VertexID) * u_launch[0].y;
  uint number = texelFetch(l0, ivec2(int(texel & 2047u), int(texel >> 11u)), 0)[u_launch[0].z];
  uint high = 0u;
  for (uint half_width = 16u; half_width > 0u; half_width >>= 1u) {{
    if ((number >> high) >> half_width != 0u) high += half_width;
  }}
  uint extra = high >= {CENSUS_EXTRA_BITS}u
    ? number >> (high - {CENSUS_EXTRA_BITS}u)
    : number << ({CENSUS_EXTRA_BITS}u - high);
  uint slot = (high << {CENSUS_EXTRA_BITS}u) | (extra & {extra_mask}u);
  gl_PointSize = 1.0;
  gl_Position = number == 0u
    ? vec4(2.0, 2.0, 2.0, 1.0)
    : vec4((float(slot) + 0.5) / {CENSUS_CLASS_COUNT}.0 * 2.0 - 1.0, 0.0, 0.0, 1.0);
}}
",
        extra_mask = (1 << CENSUS_EXTRA_BITS) - 1,
    );
    let fragment = "\
#version 300 es
precision highp float;
precision highp int;
layout(location = 0) out uvec4 o0;
void main() { o0 = uvec4(1u); }
";
    ShaderSource {
        vertex,
        fragment: fragment.into(),
        samplers: vec![("l0".into(), SharedTexture::Log(0))],
    }
}

/// Returns the class that [`census_source`] assigns to `number`, which must not be zero.
pub fn census_class(number: u32) -> u32 {
    let high = number.ilog2();
    let extra = match high >= CENSUS_EXTRA_BITS {
        true => number >> (high - CENSUS_EXTRA_BITS),
        false => number << (CENSUS_EXTRA_BITS - high),
    };
    (high << CENSUS_EXTRA_BITS) | (extra & ((1 << CENSUS_EXTRA_BITS) - 1))
}

/// Returns the largest number in `class`.
pub fn census_class_max(class: u32) -> u64 {
    let (high, extra) = (
        class >> CENSUS_EXTRA_BITS,
        class & ((1 << CENSUS_EXTRA_BITS) - 1),
    );
    let first_past = u64::from((1 << CENSUS_EXTRA_BITS) + extra + 1) << high;
    first_past.div_ceil(1 << CENSUS_EXTRA_BITS) - 1
}

/// Returns a program that writes the records of a log to their addresses, with one point per
/// record.
pub fn scatter_source(layout: LogLayout) -> ShaderSource {
    let samplers = layout.sampler_names().iter().enumerate();
    let samplers = samplers
        .map(|(slot, name)| (name.to_string(), SharedTexture::Log(slot)))
        .collect_vec();
    let declared = samplers
        .iter()
        .map(|(name, _)| format!("uniform usampler2D {name};\n"))
        .join("");
    // `u_launch` holds the part of a texel to draw and the size of the page, then the number of
    // records and fragments per unit, then the first texel of each binding and whether it is on
    // this page.
    let vertex = format!(
        "\
#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;
uniform uvec4 u_launch[{rows}];
{declared}{reader}flat out uvec4 v_words;
void main() {{
  uint header = read_record(uint(gl_VertexID), u_launch[1].x, u_launch[1].y, v_words);
  uint word = header & {RECORD_WORD_MASK}u;
  uint binding = header >> {RECORD_WORD_BITS}u;
  uvec4 slice = binding < {MAX_PIECE_BINDING_COUNT}u
    ? u_launch[binding + {SCATTER_BINDINGS_ROW}u]
    : uvec4(0u);
  uint texel = slice.x + (word >> 2u);
  bool is_drawn = slice.y == 1u && (word & 3u) / {words}u == u_launch[0].x;
  vec2 corner = vec2(float(texel & 2047u), float(texel >> 11u));
  vec2 size = vec2(float(u_launch[0].y), float(u_launch[0].z));
  gl_PointSize = 1.0;
  gl_Position = is_drawn
    ? vec4((corner + 0.5) / size * 2.0 - 1.0, 0.0, 1.0)
    : vec4(2.0, 2.0, 2.0, 1.0);
}}
",
        reader = layout.to_record_reader(),
        words = layout.width.word_count(),
        rows = SCATTER_ROWS,
    );
    let fragment = "\
#version 300 es
precision highp float;
precision highp int;
flat in uvec4 v_words;
layout(location = 0) out uvec4 o0;
void main() { o0 = v_words; }
";
    ShaderSource {
        vertex,
        fragment: fragment.into(),
        samplers,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_class_ends_at_its_greatest_number() {
        for number in (1..2000).chain([u32::MAX - 1, u32::MAX]) {
            let class = census_class(number);
            let max = census_class_max(class);
            assert!(class < CENSUS_CLASS_COUNT);
            assert!(max >= number.into() && max <= u64::from(number) * 5 / 4);
            assert_eq!(census_class(max as u32), class);
        }
    }
}
