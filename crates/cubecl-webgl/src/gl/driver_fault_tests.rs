//! Reproductions of the driver bugs in `docs/driver-bugs.md`.
//!
//! Each test draws the same thing twice: with a shader that triggers the bug, and with the version
//! that the crate generates. The generated version must be correct on every device. The other
//! result is only printed, with `--nocapture` or next to the test's name in a page. Once no device
//! has the bug anymore, its workaround can be removed.

use glow::HasContext;

use super::{
    ALL_WORDS, GlDevice,
    tests::{all, device},
};
use crate::{
    compiler::{FULL_SCREEN, helper_sources},
    gl::{GlProgram, Page, PageFormat, PageSize},
};

/// A driver bug. Each fragment writes four words to `o`, based on the word `loaded` at texel `at`
/// of the sampler `s0`.
struct Fault {
    name: &'static str,
    /// Where the bug was seen.
    met_on: &'static str,
    /// Declarations used by both versions.
    declarations: &'static str,
    /// Statements that trigger the bug.
    plain: &'static str,
    /// The same computation as the crate generates it.
    written: &'static str,
}

impl Fault {
    /// Draws both versions for every word in `loaded`. Prints whether `plain` is wrong on this
    /// device, and asserts that `written` is correct.
    fn check(&self, loaded: &[u32], expected: impl Fn(u32) -> [u32; 4]) {
        let device = device();
        let expected: Vec<u32> = loaded.iter().flat_map(|word| expected(*word)).collect();
        let is_right = |statements: &str| {
            let source = fragment(self.declarations, statements);
            drawn(&device, &source, loaded) == expected
        };
        say(self.name, self.met_on, is_right(self.plain));
        assert!(is_right(self.written), "{}: wrong as written", self.name);
        device.check("the test").expect("no call should fail");
    }
}

/// Prints whether the bug `name` is absent on this device.
fn say(name: &str, met_on: &str, is_gone: bool) {
    let state = match is_gone {
        true => "not here",
        false => "STILL HERE",
    };
    let line = format!("driver fault, {name} (met on {met_on}): {state}");
    #[cfg(target_family = "wasm")]
    crate::tests::page::note(&line);
    #[cfg(not(target_family = "wasm"))]
    println!("{line}, on {}", device().renderer());
}

fn fragment(declarations: &str, statements: &str) -> String {
    let helpers = helper_sources(statements);
    format!(
        "\
#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;
uniform uvec4 u_launch[1];
#define HIDDEN_ZERO (u_launch[0].x)
uniform usampler2D s0;
layout(location = 0) out uvec4 o;
{helpers}{declarations}
void main() {{
  uint at = uint(gl_FragCoord.x);
  {statements}
}}
"
    )
}

/// Creates a page with a single row of `texel_count` texels.
fn row(device: &GlDevice, texel_count: usize) -> Page {
    let size = PageSize {
        width_texels: texel_count as u32,
        height_texels: 1,
    };
    let page = device.create_page(size, PageFormat::Words);
    page.expect("the page should fit")
}

/// Draws with `fragment` and returns the output, four words per element of `loaded`.
fn drawn(device: &std::sync::Arc<GlDevice>, fragment: &str, loaded: &[u32]) -> Vec<u32> {
    let texels: Vec<[u32; 4]> = loaded.iter().map(|word| [*word; 4]).collect();
    let [source, target] = [(); 2].map(|()| row(device, texels.len()));
    device.write_texels(&source, all(&source), bytemuck::cast_slice(&texels));
    let samplers = vec![("s0".to_string(), 0)];
    let program = GlProgram::start(device, FULL_SCREEN, fragment, samplers);
    let program = program.expect("there should be room for a program");
    program.bind(&[0; 4]).expect("the program should link");
    device.bind_sampled(0, &source);
    device.bind_targets(&[target]);
    device.draw_texels(all(&target), ALL_WORDS);
    let bytes = device.read_texels(&target, all(&target));
    for page in [source, target] {
        device.delete_page(page);
    }
    bytemuck::pod_collect_to_vec(&bytes)
}

#[test]
fn an_array_is_in_no_struct() {
    let fault = Fault {
        name: "a load from an array in a struct gives an old value",
        met_on: "NVIDIA 2060 and 4060",
        declarations: "struct Held { uint e[3]; };",
        plain: "\
Held a;
  for (int i = 0; i < 3; ++i) { a.e[i] = 0u; }
  a.e[min(at % 3u, 2u)] = 0u;
  uint first = a.e[0];
  a.e[min(first % 3u, 2u)] = 1u;
  o = uvec4(a.e[0], a.e[1], a.e[2], first);",
        written: "\
uint[3] a;
  for (int i = 0; i < 3; ++i) { a[i] = 0u; }
  a[min(at % 3u, 2u)] = 0u;
  uint first = a[0];
  a[min(first % 3u, 2u)] = 1u;
  o = uvec4(a[0], a[1], a[2], first);",
    };
    fault.check(&[0; 8], |_| [1, 0, 0, 0]);
}

#[test]
fn no_driver_knows_that_a_number_it_divides_is_a_constant() {
    let fault = Fault {
        name: "a constant just below 2^32 has too large a quotient",
        met_on: "Apple M1",
        declarations: "",
        plain: "\
uint by = texelFetch(s0, ivec2(int(at), 0), 0).x;
  o = uvec4(4294967293u / by, 4294967293u % by, 4294967295u / by, 4294967167u / by);",
        written: "\
uint by = texelFetch(s0, ivec2(int(at), 0), 0).x;
  uint a = hidden_integer(4294967293u);
  o = uvec4(a / by, a % by, hidden_integer(4294967295u) / by, hidden_integer(4294967167u) / by);",
    };
    let divisors: Vec<u32> = (1..=64).chain([255, 256, 257, 65537, 1 << 24]).collect();
    fault.check(&divisors, |by| {
        let number = u32::MAX - 2;
        [number / by, number % by, u32::MAX / by, 0xffff_ff7f / by]
    });
}

#[test]
fn no_driver_takes_a_loaded_word_for_a_float() {
    let fault = Fault {
        name: "a small word without its sign bit is zero",
        met_on: "llvmpipe",
        declarations: "",
        plain: "\
uint word = texelFetch(s0, ivec2(int(at), 0), 0).x;
  o = uvec4(min(word & 0x7fffffffu, 1u), uint((word << 1u) != 0u), 0u, 0u);",
        written: "\
uint word = (texelFetch(s0, ivec2(int(at), 0), 0) ^ HIDDEN_ZERO).x;
  o = uvec4(min(word & 0x7fffffffu, 1u), uint((word << 1u) != 0u), 0u, 0u);",
    };
    let words = [0, 1, 2, 3, 0x007f_ffff, 0x0080_0000, 1 << 31, (1 << 31) + 1];
    fault.check(&words, |word| {
        let is_set = u32::from(word << 1 != 0);
        [is_set, is_set, 0, 0]
    });
}

#[test]
fn a_hyperbolic_tangent_ends_at_one() {
    let fault = Fault {
        name: "the hyperbolic tangent of a large number is no number",
        met_on: "Apple, by CubeCL's own runtimes",
        declarations: "",
        plain: "\
float x = uintBitsToFloat(texelFetch(s0, ivec2(int(at), 0), 0).x);
  o = uvec4(floatBitsToUint(tanh(x)), floatBitsToUint(tanh(-x)), 0u, 0u);",
        written: "\
float x = uintBitsToFloat(texelFetch(s0, ivec2(int(at), 0), 0).x);
  o = uvec4(floatBitsToUint(safe_tanh(x)), floatBitsToUint(safe_tanh(-x)), 0u, 0u);",
    };
    let numbers = [
        43.5,
        60.0,
        88.0,
        89.0,
        100.0,
        1e4,
        1e20,
        f32::MAX,
        f32::INFINITY,
    ];
    fault.check(&numbers.map(f32::to_bits), |_| {
        [1f32.to_bits(), (-1f32).to_bits(), 0, 0]
    });
}

/// Draws one point per texel of `s0`, which writes the texel's word at the same position.
const POINTS: &str = "\
#version 300 es
precision highp int;
precision highp usampler2D;
uniform usampler2D s0;
flat out uint word;
void main() {
  int width = textureSize(s0, 0).x;
  word = texelFetch(s0, ivec2(gl_VertexID, 0), 0).x;
  gl_Position = vec4((float(gl_VertexID) + 0.5) / float(width) * 2.0 - 1.0, 0.0, 0.0, 1.0);
  gl_PointSize = 1.0;
}
";
const TAKEN: &str = "\
#version 300 es
precision highp int;
flat in uint word;
layout(location = 0) out uvec4 o;
void main() { o = uvec4(word); }
";
/// Slow enough that the points run before it is done, if they don't wait for it.
const ROUND: &str = "\
uint sum = 0u;
  for (uint i = 0u; i < 100000u; ++i) { sum += (i ^ at) & HIDDEN_ZERO; }
  o = uvec4(u_launch[0].y + sum);";
const COPY: &str = "o = texelFetch(s0, ivec2(int(at), 0), 0);";

#[test]
fn points_sample_what_was_drawn_before_them() {
    /// Rounds submitted before the first read, which waits for all of them.
    const ROUNDS: usize = 16;
    const TEXELS: usize = 512;
    let device = device();
    let drawn = row(&device, TEXELS);
    // The bug on llvmpipe needs draws to other pages after the one to the sampled page, and a
    // fragment shader that sampled the page before.
    let others = [(); 2].map(|()| row(&device, TEXELS));
    let taken = [(); ROUNDS].map(|()| row(&device, TEXELS));
    let round = GlProgram::start(&device, FULL_SCREEN, &fragment("", ROUND), Vec::new());
    let s0 = || vec![("s0".to_string(), 0)];
    let copy = GlProgram::start(&device, FULL_SCREEN, &fragment("", COPY), s0());
    let points = GlProgram::start(&device, POINTS, TAKEN, s0());
    let programs = [round, copy, points];
    let [round, copy, points] = programs.map(|it| it.expect("there should be room for it"));
    // Returns the number of rounds in which the points didn't see the latest draw.
    let wrong_rounds = |draw_points: &dyn Fn()| {
        copy.bind(&[0; 4]).expect("the program should link");
        device.bind_sampled(0, &drawn);
        device.bind_targets(&[others[0]]);
        device.draw_texels(all(&drawn), ALL_WORDS);
        for (number, taken) in taken.iter().enumerate() {
            for (page, word) in [(drawn, number), (others[0], ROUNDS), (others[1], ROUNDS)] {
                let words = [0, word as u32, 0, 0];
                round.bind(&words).expect("the program should link");
                device.bind_targets(&[page]);
                device.draw_texels(all(&page), ALL_WORDS);
            }
            points.bind(&[]).expect("the program should link");
            device.bind_sampled(0, &drawn);
            device.bind_targets(&[*taken]);
            draw_points();
        }
        let is_wrong = |(number, taken): &(usize, &Page)| {
            let bytes = device.read_texels(taken, all(taken));
            let found: Vec<u32> = bytemuck::pod_collect_to_vec(&bytes);
            found.iter().any(|word| *word != *number as u32)
        };
        taken.iter().enumerate().filter(is_wrong).count()
    };
    let plain = wrong_rounds(&|| {
        let gl = device.gl();
        // SAFETY: `gl` is current on this thread.
        unsafe {
            gl.disable(glow::SCISSOR_TEST);
            gl.draw_arrays(glow::POINTS, 0, TEXELS as i32);
        }
    });
    let name = "points sample a texture as it was before a draw still in flight";
    say(name, "llvmpipe", plain == 0);
    let written = wrong_rounds(&|| device.draw_points(TEXELS as u32, ALL_WORDS));
    assert_eq!(written, 0, "{name}: in as many rounds of {ROUNDS}");
    for page in taken.into_iter().chain(others).chain([drawn]) {
        device.delete_page(page);
    }
    device.check("the test").expect("no call should fail");
}
