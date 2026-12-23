//! Shaders that perform atomic operations.
//!
//! A request is a texel with the operand, the expected value of a compare-exchange, the word index
//! and [`REQUEST_ASKED`]. An answer is also a texel: the old value of the word, the new one, the
//! word index, and one if the new value still has to be stored.
//!
//! Operations whose results are unused come from the log instead, as records.

use itertools::Itertools;

use super::{
    AtomicKind, LogLayout, REQUEST_ASKED, ShaderSource, SharedTexture,
    helpers::helper_sources,
    record_log::{RECORD_WORD_BITS, RECORD_WORD_MASK},
};

/// Number of nodes that are combined into one node of the next level.
pub const NODE_CHILDREN: u32 = 16;
/// Number of `u_launch` rows in these programs.
pub const ATOMIC_ROWS: usize = 3;
/// Number of bits of a word index that one sorting pass handles.
pub const DIGIT_BITS: u32 = 4;
/// Number of texels that hold one word for each value of a digit.
pub const DIGIT_TEXELS: u32 = 4;

/// A program that performs part of an atomic operation.
///
/// Row 0 of `u_launch` describes the target: its width and height, a count, and a lane. Row 1 is
/// specific to each program and documented below. Row 2 describes the log: the records and
/// fragments per unit, the number that identifies the operation in record headers, and the word
/// that all operations share, for programs that need one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AtomicShader {
    /// Draws a point for each request on the texel of its word. The last one claims the word. The
    /// second word of row 1 is the mask that maps a word to a texel.
    Claim,
    /// Answers each request by first applying all earlier requests for the same word one by one.
    /// Row 1 starts with the first texel of the binding.
    Turns(AtomicKind),
    /// Answers the requests that claimed their word and those that don't change it. Row 1 holds the
    /// first texel of the binding and the mask.
    Resolve(AtomicKind),
    /// Draws a point for each answer on the texel of its word, if the word is in the current lane.
    /// Row 1 starts with the first texel of the binding.
    Store,
    /// Combines the nodes of a level, or the requests, into the nodes of the next level.
    Rise(AtomicKind),
    /// Computes what comes before each node of a level, from the same for the level above.
    Fall(AtomicKind),
    /// Answers each request from what comes before the nodes of the first level. If the requests
    /// aren't sorted, they all use the last word of row 2.
    Finish(AtomicKind),
    /// Converts requests to the form in which they are sorted: the operand, the unit, the word
    /// index and the state. Units without a request use word zero.
    Gather,
    /// Counts how often each digit value occurs in each block of requests. Row 1 starts with the
    /// position of the digit's lowest bit.
    Count,
    /// Adds up the counts of the nodes of a level into those of the next level.
    Tally,
    /// Computes how many requests come before the first one of each node and digit value, from the
    /// same for the level above.
    Precede,
    /// Draws a point for each request on the texel it moves to.
    Move,
    /// Draws a point for each answer to a sorted request on the texel of its unit.
    Deliver,
    /// Draws a point for each record of a log on the texel of its word. The targets accumulate with
    /// blending, and [`Merge`](Self::Merge) converts them to values. The second to fourth words of
    /// row 1 are the first word, the number of words and the first record.
    Fold(AtomicKind, u32, LogLayout),
    /// Writes a page with the folded operands applied. Row 1 holds the first texel of the binding,
    /// the first folded word and the number of folded words.
    Merge(AtomicKind, u32),
    /// Combines the records of a log, which all use the same word, into the nodes of a level.
    Reduce(AtomicKind, LogLayout),
    /// Computes the answer for the node that combines all records. Row 1 holds the first texel of
    /// the binding and the word index.
    Settle(AtomicKind),
    /// Converts the records of a log to requests. The fourth word of row 1 is the first record.
    Unpack(LogLayout),
}

impl AtomicShader {
    /// Returns the source of the program.
    pub fn to_source(self) -> ShaderSource {
        match self {
            Self::Turns(kind) => texels(&[TURNS.into()], kind, &["requests", "memory"]),
            Self::Claim => points(CLAIM, &[(0, "uvec4")], &["requests"]),
            Self::Resolve(kind) => {
                texels(&[RESOLVE.into()], kind, &["requests", "claims", "memory"])
            }
            Self::Store => points(STORE, &[(0, "uvec4")], &["requests"]),
            Self::Rise(kind) => {
                let parts = [NODES, JOINED, RISE].map(String::from);
                texels(&parts, kind, &["nodes"])
            }
            Self::Fall(kind) => {
                let parts = [NODES, JOINED, BEFORE, FALL].map(String::from);
                texels(&parts, kind, &["nodes", "above"])
            }
            Self::Finish(kind) => {
                let parts = [NODES, JOINED, BEFORE, FINISH].map(String::from);
                texels(&parts, kind, &["nodes", "above", "memory"])
            }
            Self::Reduce(kind, layout) => {
                let reader = layout.to_record_reader();
                let parts = [&reader, RECORD_NODES, JOINED, RISE].map(String::from);
                texels(&parts, kind, layout.sampler_names())
            }
            Self::Settle(kind) => texels(&[SETTLE.into()], kind, &["nodes", "memory"]),
            Self::Unpack(layout) => {
                let parts = [layout.to_record_reader(), UNPACK.into()];
                texels(&parts, AtomicKind::Exchange, layout.sampler_names())
            }
            Self::Gather => texels(&[GATHER.into()], AtomicKind::Exchange, &["requests"]),
            Self::Count => texels(&[COUNT.into()], AtomicKind::Exchange, &["requests"]),
            Self::Tally => texels(&[TALLY.into()], AtomicKind::Exchange, &["nodes"]),
            Self::Precede => texels(&[PRECEDE.into()], AtomicKind::Exchange, &["nodes", "above"]),
            Self::Move => points(MOVE, &[(0, "uvec4")], &["requests", "before"]),
            Self::Deliver => points(DELIVER, &[(0, "uvec4")], &["requests", "answers"]),
            Self::Fold(kind, part, layout) => fold_source(kind, part, layout),
            Self::Merge(kind, part) => merge_source(kind, part),
        }
    }
}

/// How blending folds the operations of an [`AtomicKind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FoldKind {
    /// Sums 4-bit digits, which stay small enough for floats to be exact.
    Digits,
    /// Sums floats.
    Floats,
    /// Counts the operands that have each bit set, for half of the bits at a time.
    Bits,
    /// Finds the largest upper half of a key, then the largest lower half among the keys that have
    /// it.
    Halves,
}

impl FoldKind {
    /// Returns how `kind` is folded, or `None` if it can't be.
    pub fn try_from_atomic(kind: AtomicKind) -> Option<Self> {
        match kind {
            AtomicKind::Add => Some(Self::Digits),
            AtomicKind::AddFloat => Some(Self::Floats),
            AtomicKind::And | AtomicKind::Or | AtomicKind::Xor => Some(Self::Bits),
            AtomicKind::MinUint
            | AtomicKind::MinInt
            | AtomicKind::MinFloat
            | AtomicKind::MaxUint
            | AtomicKind::MaxInt
            | AtomicKind::MaxFloat => Some(Self::Halves),
            AtomicKind::Exchange | AtomicKind::CompareExchange => None,
        }
    }

    /// Returns the number of render targets of a draw.
    pub fn target_count(&self) -> usize {
        match self {
            Self::Digits => 2,
            Self::Floats | Self::Halves => 1,
            Self::Bits => 4,
        }
    }

    /// Returns the largest number of records that one draw can fold while every channel stays
    /// exact.
    pub fn max_records(&self) -> u32 {
        match self {
            // Each record adds at most 15, and floats are exact up to 2^24.
            Self::Digits => 1 << 20,
            Self::Bits => 1 << 23,
            Self::Floats | Self::Halves => u32::MAX,
        }
    }
}

const PREAMBLE: &str = "\
#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp usampler2D;
uniform uvec4 u_launch[3];
#define TARGET (u_launch[0])
#define OWN (u_launch[1])
#define RECORDS (u_launch[2])
ivec2 place_of(uint at) { return ivec2(int(at & 2047u), int(at >> 11u)); }
uvec4 texel_of(usampler2D page, uint at) { return texelFetch(page, place_of(at), 0); }
";

const DRAW_AT: &str = "\
void draw_at(uint at, bool is_drawn) {
  vec2 corner = vec2(place_of(at));
  gl_PointSize = 1.0;
  gl_Position = is_drawn
    ? vec4((corner + 0.5) / vec2(TARGET.xy) * 2.0 - 1.0, 0.0, 1.0)
    : vec4(2.0, 2.0, 2.0, 1.0);
}
";

const CLAIM: &str = "\
  uvec4 asked = texel_of(requests, uint(gl_VertexID));
  draw_at(asked.z & OWN.y, asked.w == ASKED);
  v0 = uvec4(uint(gl_VertexID), 0u, 0u, 0u);
";

const STORE: &str = "\
  uvec4 answer = texel_of(requests, uint(gl_VertexID));
  draw_at(OWN.x + (answer.z >> 2u), answer.w == 1u && (answer.z & 3u) == TARGET.w);
  v0 = uvec4(answer.y);
";

const DELIVER: &str = "\
  uvec4 asked = texel_of(requests, uint(gl_VertexID));
  draw_at(asked.y, asked.w == ASKED);
  v0 = uvec4(texel_of(answers, uint(gl_VertexID)).x);
";

const TURNS: &str = "\
uvec4 made(uint here) {
  uvec4 asked = texel_of(requests, here);
  if (asked.w != ASKED) return uvec4(asked.xyz, 0u);
  uint held = texel_of(memory, OWN.x + (asked.z >> 2u))[asked.z & 3u];
  for (uint at = 0u; at < here; ++at) {
    uvec4 other = texel_of(requests, at);
    if (other.w == ASKED && other.z == asked.z) held = APPLY(held, other.x, other.y);
  }
  return uvec4(held, APPLY(held, asked.x, asked.y), asked.z, 1u);
}
";

const RESOLVE: &str = "\
uvec4 made(uint here) {
  uvec4 asked = texel_of(requests, here);
  if (asked.w != ASKED) return uvec4(asked.xyz, 0u);
  uint held = texel_of(memory, OWN.x + (asked.z >> 2u))[asked.z & 3u];
  uint next = APPLY(held, asked.x, asked.y);
  if (next == held) return uvec4(held, held, asked.z, 0u);
  if (texel_of(claims, asked.z & OWN.y).x == here) return uvec4(held, next, asked.z, 1u);
  return asked;
}
";

/// Reads a node: the combined operand of its requests, whether there is one, and whether it belongs
/// to a different word than what comes before.
const NODES: &str = "\
uvec4 node(uint at) {
  uvec4 held = texel_of(nodes, at);
  if (OWN.x == 0u) return held;
  bool is_first = OWN.y == 1u && (at == 0u || texel_of(nodes, at - 1u).z != held.z);
  return uvec4(held.x, held.w == ASKED ? 1u : 0u, is_first ? 1u : 0u, 0u);
}
";

/// Reads a node of the first level from a record.
const RECORD_NODES: &str = "\
uvec4 node(uint at) {
  uvec4 words;
  uint header = read_record(at, RECORDS.x, RECORDS.y, words);
  bool is_ours = header >> WORD_BITS == RECORDS.z && (header & WORD_MASK) == RECORDS.w;
  return uvec4(words.x, is_ours ? 1u : 0u, 0u, 0u);
}
";

/// Combines two adjacent nodes.
const JOINED: &str = "\
uvec4 joined(uvec4 before, uvec4 after) {
  if (after.z == 1u) return after;
  if (after.y == 0u) return before;
  if (before.y == 0u) return uvec4(after.x, 1u, before.z, 0u);
  return uvec4(APPLY(before.x, after.x, 0u), 1u, before.z, 0u);
}
";

const RISE: &str = "\
uvec4 made(uint here) {
  uvec4 all = uvec4(0u);
  uint first = here * CHILDREN;
  for (uint at = first; at < min(first + CHILDREN, TARGET.z); ++at) all = joined(all, node(at));
  return all;
}
";

const BEFORE: &str = "\
uvec4 before(uint here) {
  uint block = here / CHILDREN;
  uvec4 all = OWN.z == 1u ? texel_of(above, block) : uvec4(0u);
  for (uint at = block * CHILDREN; at < here; ++at) all = joined(all, node(at));
  return all;
}
";

const FALL: &str = "\
uvec4 made(uint here) { return before(here); }
";

/// Only the answer of the last request for a word is stored. That can be a unit without a request,
/// which then passes on the current value.
const FINISH: &str = "\
uvec4 made(uint here) {
  bool is_sorted = OWN.y == 1u;
  uvec4 asked = texel_of(nodes, here);
  uint word = is_sorted ? asked.z : RECORDS.w;
  uvec4 own = node(here);
  uvec4 all = own.z == 1u ? uvec4(0u) : before(here);
  uint start = texel_of(memory, OWN.w + (word >> 2u))[word & 3u];
  uint held = all.y == 1u ? APPLY(start, all.x, 0u) : start;
  uint next = own.y == 1u ? APPLY(held, asked.x, 0u) : held;
  bool is_last = here + 1u == TARGET.z || (is_sorted && texel_of(nodes, here + 1u).z != word);
  return uvec4(held, next, word, is_last ? 1u : 0u);
}
";

const SETTLE: &str = "\
uvec4 made(uint here) {
  uvec4 all = texel_of(nodes, 0u);
  uint held = texel_of(memory, OWN.x + (OWN.y >> 2u))[OWN.y & 3u];
  return uvec4(held, APPLY(held, all.x, 0u), OWN.y, all.y);
}
";

const UNPACK: &str = "\
uvec4 made(uint here) {
  uvec4 words;
  uint header = read_record(OWN.w + here, RECORDS.x, RECORDS.y, words);
  return header >> WORD_BITS == RECORDS.z
    ? uvec4(words.x, 0u, header & WORD_MASK, ASKED)
    : uvec4(0u);
}
";

const GATHER: &str = "\
uvec4 made(uint here) {
  uvec4 asked = texel_of(requests, here);
  return asked.w == ASKED ? uvec4(asked.x, here, asked.z, ASKED) : uvec4(0u, here, 0u, 0u);
}
";

/// Each node takes four texels, with one count per digit value.
const COUNT: &str = "\
uvec4 made(uint here) {
  uint first = here / DIGIT_TEXELS * CHILDREN;
  uint own = here % DIGIT_TEXELS;
  uvec4 counts = uvec4(0u);
  for (uint at = first; at < min(first + CHILDREN, TARGET.z); ++at) {
    uint digit = texel_of(requests, at).z >> OWN.x & DIGIT_MASK;
    if (digit >> 2u == own) counts[digit & 3u] += 1u;
  }
  return counts;
}
";

const TALLY: &str = "\
uvec4 made(uint here) {
  uint first = here / DIGIT_TEXELS * CHILDREN;
  uint own = here % DIGIT_TEXELS;
  uvec4 counts = uvec4(0u);
  for (uint at = first; at < min(first + CHILDREN, TARGET.z); ++at) {
    counts += texel_of(nodes, at * DIGIT_TEXELS + own);
  }
  return counts;
}
";

const PRECEDE: &str = "\
uvec4 made(uint here) {
  uint node = here / DIGIT_TEXELS;
  uint own = here % DIGIT_TEXELS;
  uint block = node / CHILDREN;
  uvec4 counts = uvec4(0u);
  if (OWN.z == 1u) {
    counts = texel_of(above, block * DIGIT_TEXELS + own);
  } else {
    uvec4 all = uvec4(0u);
    uint lower = 0u;
    for (uint part = 0u; part <= own; ++part) {
      lower += all.x + all.y + all.z + all.w;
      all = uvec4(0u);
      for (uint at = 0u; at < TARGET.z; ++at) all += texel_of(nodes, at * DIGIT_TEXELS + part);
    }
    counts = lower + uvec4(0u, all.x, all.x + all.y, all.x + all.y + all.z);
  }
  for (uint at = block * CHILDREN; at < node; ++at) {
    counts += texel_of(nodes, at * DIGIT_TEXELS + own);
  }
  return counts;
}
";

const MOVE: &str = "\
  uint here = uint(gl_VertexID);
  uvec4 asked = texel_of(requests, here);
  uint digit = asked.z >> OWN.x & DIGIT_MASK;
  uint block = here / CHILDREN;
  uint there = texel_of(before, block * DIGIT_TEXELS + (digit >> 2u))[digit & 3u];
  for (uint at = block * CHILDREN; at < here; ++at) {
    if ((texel_of(requests, at).z >> OWN.x & DIGIT_MASK) == digit) there += 1u;
  }
  draw_at(there, true);
  v0 = asked;
";

/// Returns expressions that convert an operand `v` to a key and a key `k` back to an operand. The
/// operand that the operation selects has the largest key.
fn key_of(kind: AtomicKind) -> [&'static str; 2] {
    // The bits of positive floats sort like the numbers, and those of negative floats in reverse.
    match kind {
        AtomicKind::MinUint => ["~v", "~k"],
        AtomicKind::MaxInt => ["v ^ 0x80000000u", "k ^ 0x80000000u"],
        AtomicKind::MinInt => ["v ^ 0x7fffffffu", "k ^ 0x7fffffffu"],
        AtomicKind::MaxFloat => [
            "(v >> 31u) == 1u ? ~v : v | 0x80000000u",
            "(k >> 31u) == 0u ? ~k : k & 0x7fffffffu",
        ],
        AtomicKind::MinFloat => [
            "(v >> 31u) == 1u ? v : v ^ 0x7fffffffu",
            "(k >> 31u) == 1u ? k : k ^ 0x7fffffffu",
        ],
        _ => ["v", "k"],
    }
}

fn is_float(kind: AtomicKind) -> bool {
    matches!(kind, AtomicKind::MinFloat | AtomicKind::MaxFloat)
}

fn fold_source(kind: AtomicKind, part: u32, layout: LogLayout) -> ShaderSource {
    let fold = FoldKind::try_from_atomic(kind).unwrap_or(FoldKind::Digits);
    let [key, _] = key_of(kind);
    let is_number = match is_float(kind) {
        true => "(v & 0x7fffffffu) <= 0x7f800000u",
        false => "true",
    };
    let values = match fold {
        FoldKind::Digits => "\
  v0 = vec4((uvec4(v) >> uvec4(0u, 4u, 8u, 12u)) & 15u);
  v1 = vec4((uvec4(v) >> uvec4(16u, 20u, 24u, 28u)) & 15u);
"
        .into(),
        FoldKind::Floats => "  v0 = vec4(uintBitsToFloat(v), 1.0, 0.0, 0.0);\n".into(),
        FoldKind::Bits => {
            let bits = if kind == AtomicKind::And { "~v" } else { "v" };
            let each = (0..4).map(|slot| {
                let first = part * 16 + slot * 4;
                format!(
                    "  v{slot} = vec4((uvec4({bits}) >> uvec4({}u, {}u, {}u, {}u)) & 1u);\n",
                    first,
                    first + 1,
                    first + 2,
                    first + 3
                )
            });
            each.collect::<String>()
        }
        FoldKind::Halves if part == 0 => {
            format!("  v0 = vec4(float((({key}) >> 16u) + 1u), 0.0, 0.0, 0.0);\n")
        }
        FoldKind::Halves => format!(
            "\
  uint k = {key};
  float upper = float((k >> 16u) + 1u);
  draw_at(at, is_drawn && texelFetch(highest, place_of(at), 0).x == upper);
  v0 = vec4(float((k & 0xffffu) + 1u), 0.0, 0.0, 0.0);
"
        ),
    };
    let body = format!(
        "\
  uvec4 words;
  uint header = read_record(OWN.w + uint(gl_VertexID), RECORDS.x, RECORDS.y, words);
  uint v = words.x;
  uint at = (header & WORD_MASK) - OWN.y;
  bool is_drawn = header >> WORD_BITS == RECORDS.z && at < OWN.z && {is_number};
  draw_at(at, is_drawn);
{values}"
    );
    let targets = (0..fold.target_count())
        .map(|slot| (slot, "vec4"))
        .collect_vec();
    let highest = (fold == FoldKind::Halves && part == 1).then_some("highest");
    let samplers = layout.sampler_names().iter().copied().chain(highest);
    points_with(
        &layout.to_record_reader(),
        &body,
        &targets,
        &samplers.collect_vec(),
    )
}

fn merge_source(kind: AtomicKind, part: u32) -> ShaderSource {
    let fold = FoldKind::try_from_atomic(kind).unwrap_or(FoldKind::Digits);
    let [_, value] = key_of(kind);
    let merged = match fold {
        FoldKind::Digits => "\
  uvec4 low = uvec4(texelFetch(f0, place, 0));
  uvec4 high = uvec4(texelFetch(f1, place, 0));
  return held + low.x + (low.y << 4u) + (low.z << 8u) + (low.w << 12u)
    + (high.x << 16u) + (high.y << 20u) + (high.z << 24u) + (high.w << 28u);
"
        .into(),
        FoldKind::Floats => "\
  vec4 sum = texelFetch(f0, place, 0);
  return sum.y == 0.0 ? held : APPLY(held, floatBitsToUint(sum.x), 0u);
"
        .into(),
        FoldKind::Bits => {
            let bit = match kind {
                AtomicKind::Xor => "count & 1u",
                _ => "min(count, uvec4(1u))",
            };
            let each = (0..4).map(|slot| {
                let first = part * 16 + slot * 4;
                format!(
                    "\
  count = uvec4(texelFetch(f{slot}, place, 0));
  bits |= shifted({bit}, {first}u);
"
                )
            });
            let last = match kind {
                AtomicKind::And => "held & ~bits",
                AtomicKind::Or => "held | bits",
                _ => "held ^ bits",
            };
            format!(
                "  uint bits = 0u;\n  uvec4 count;\n{}  return {last};\n",
                each.collect::<String>()
            )
        }
        FoldKind::Halves => format!(
            "\
  uint high = uint(texelFetch(f0, place, 0).x);
  uint low = uint(texelFetch(f1, place, 0).x);
  if (high == 0u) return held;
  uint k = ((high - 1u) << 16u) | (low - 1u);
  return APPLY(held, {value}, 0u);
"
        ),
    };
    let shifted = "\
uint shifted(uvec4 bits, uint first) {
  uvec4 each = bits << (first + uvec4(0u, 1u, 2u, 3u));
  return each.x | each.y | each.z | each.w;
}
";
    let made = "\
uvec4 made(uint here) {
  uvec4 held = texel_of(memory, here);
  uvec4 next = held;
  for (uint lane = 0u; lane < 4u; ++lane) {
    uint at = (here - OWN.x) * 4u + lane - OWN.y;
    if (at < OWN.z) next[lane] = merged(held[lane], place_of(at));
  }
  return next;
}
";
    let parts = [
        shifted.into(),
        format!("uint merged(uint held, ivec2 place) {{\n{merged}}}\n"),
        made.into(),
    ];
    let folded = match fold {
        FoldKind::Halves => 2,
        _ => fold.target_count(),
    };
    let names = ["memory", "f0", "f1", "f2", "f3"];
    texels(&parts, kind, &names[..=folded])
}

/// Returns a program that draws points. `body` is the code of the vertex shader, which sets one
/// output for each of `targets`, given as slot and type.
fn points(body: &str, targets: &[(usize, &str)], samplers: &[&str]) -> ShaderSource {
    points_with("", body, targets, samplers)
}

/// Like [`points`], for a `body` that calls `functions`.
fn points_with(
    functions: &str,
    body: &str,
    targets: &[(usize, &str)],
    samplers: &[&str],
) -> ShaderSource {
    let declared = |flow: &str| {
        let each = targets.iter();
        each.map(|(slot, ty)| format!("flat {flow} {ty} v{slot};\n"))
            .join("")
    };
    let outputs = targets
        .iter()
        .map(|(slot, ty)| format!("layout(location = {slot}) out {ty} o{slot};\n"));
    let writes = targets
        .iter()
        .map(|(slot, _)| format!("  o{slot} = v{slot};\n"));
    ShaderSource {
        vertex: filled(format!(
            "{PREAMBLE}{}{}{functions}{DRAW_AT}void main() {{\n{body}}}\n",
            sampler_lines(samplers),
            declared("out"),
        )),
        fragment: format!(
            "{PREAMBLE}{}{}void main() {{\n{}}}\n",
            declared("in"),
            outputs.collect::<String>(),
            writes.collect::<String>(),
        ),
        samplers: numbered(samplers),
    }
}

/// Returns a full-screen program. The last of `parts` defines the function `made`, which computes a
/// texel. `APPLY` stands for the function of `kind`.
fn texels(parts: &[String], kind: AtomicKind, samplers: &[&str]) -> ShaderSource {
    let text = parts.concat().replace("APPLY", kind.as_glsl());
    let helpers = helper_sources(&text);
    ShaderSource {
        vertex: super::shader::FULL_SCREEN.into(),
        fragment: filled(format!(
            "\
{PREAMBLE}{}layout(location = 0) out uvec4 o0;
{helpers}{text}void main() {{
  o0 = made(uint(gl_FragCoord.y) * 2048u + uint(gl_FragCoord.x));
}}
",
            sampler_lines(samplers),
        )),
        samplers: numbered(samplers),
    }
}

/// Replaces the placeholders in `text` with constants.
fn filled(text: String) -> String {
    text.replace("DIGIT_TEXELS", &format!("{DIGIT_TEXELS}u"))
        .replace("DIGIT_MASK", &format!("{}u", (1 << DIGIT_BITS) - 1))
        .replace("WORD_MASK", &format!("{RECORD_WORD_MASK}u"))
        .replace("WORD_BITS", &format!("{RECORD_WORD_BITS}u"))
        .replace("CHILDREN", &format!("{NODE_CHILDREN}u"))
        .replace("ASKED", &format!("{REQUEST_ASKED}u"))
}

fn sampler_lines(samplers: &[&str]) -> String {
    let each = samplers.iter().map(|name| {
        let ty = match *name {
            "highest" | "f0" | "f1" | "f2" | "f3" => "sampler2D",
            _ => "usampler2D",
        };
        format!("uniform {ty} {name};\n")
    });
    each.collect()
}

fn numbered(samplers: &[&str]) -> Vec<(String, SharedTexture)> {
    let named = samplers.iter().enumerate();
    named
        .map(|(unit, name)| (name.to_string(), SharedTexture::Log(unit)))
        .collect()
}
