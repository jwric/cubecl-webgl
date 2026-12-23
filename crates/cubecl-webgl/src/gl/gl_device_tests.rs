//! Tests for page writes, copies, partial writes and programs. The tests on one thread share a
//! context.

use std::sync::Arc;

use super::*;

/// Returns this thread's device. WebKit runs every test on one thread of a worker, and doesn't
/// allow enough contexts there for each test to open its own.
pub fn device() -> Arc<GlDevice> {
    thread_local! {
        static DEVICE: Arc<GlDevice> = {
            let device = GlDevice::open(0);
            Arc::new(device.expect("this machine should have an OpenGL ES 3.0 device"))
        };
    }
    DEVICE.with(Arc::clone)
}

fn words(count: u32) -> Vec<u32> {
    (0..count)
        .map(|index| index.wrapping_mul(0x9E37_79B9))
        .collect()
}

fn page_of(device: &GlDevice, words: &[u32]) -> Page {
    let bytes: &[u8] = bytemuck::cast_slice(words);
    let page = device
        .create_page(PageSize::from_bytes(bytes.len() as u64), PageFormat::Words)
        .expect("the page should fit");
    device.write_texels(&page, all(&page), bytes);
    page
}

pub fn all(page: &Page) -> TexelRange {
    TexelRange {
        start: 0,
        end: page.size.texel_count(),
    }
}

fn read(device: &GlDevice, page: &Page) -> Vec<u32> {
    bytemuck::pod_collect_to_vec(&device.read_texels(page, all(page)))
}

#[test]
fn a_device_says_what_draws() {
    let device = device();
    // Shows the renderer in use when run with `--nocapture`.
    println!("renderer: {}", device.renderer());
    assert!(!device.renderer().is_empty());
    device.check("the test").expect("no call should fail");
}

#[test]
fn a_page_of_several_rows_reads_back_as_written() {
    let device = device();
    let expected = words(2048 * 4 * 3);
    let page = page_of(&device, &expected);
    assert_eq!(read(&device, &page), expected);
    device.check("the test").expect("no call should fail");
}

#[test]
fn a_range_across_rows_reads_back() {
    let device = device();
    let expected = words(2048 * 4 * 3);
    let page = page_of(&device, &expected);
    let texels = TexelRange {
        start: 2040,
        end: 4100,
    };
    let found: Vec<u32> = bytemuck::pod_collect_to_vec(&device.read_texels(&page, texels));
    assert_eq!(found, expected[2040 * 4..4100 * 4]);
    device.check("the test").expect("no call should fail");
}

#[test]
fn a_partial_write_leaves_the_other_words() {
    let device = device();
    let mut expected = words(16);
    let page = page_of(&device, &expected);
    device.write_words(&page, 2, [7, 8, 9, 10], [false, true, true, false]);
    expected[9] = 8;
    expected[10] = 9;
    assert_eq!(read(&device, &page), expected);
    device.check("the test").expect("no call should fail");
}

#[test]
fn a_copy_changes_only_its_range() {
    let device = device();
    let source = page_of(&device, &words(2048 * 4 * 2));
    let mut expected = vec![5; 2048 * 4 * 2];
    let target = page_of(&device, &expected);
    let texels = TexelRange {
        start: 2000,
        end: 2100,
    };
    device.copy_texels(&source, &target, texels);
    expected[2000 * 4..2100 * 4].copy_from_slice(&words(2048 * 4 * 2)[2000 * 4..2100 * 4]);
    assert_eq!(read(&device, &target), expected);
    device.check("the test").expect("no call should fail");
}

#[test]
fn a_page_taller_than_a_texture_is_refused() {
    let device = device();
    let size = PageSize {
        width_texels: 2048,
        height_texels: device.limits().max_texture_size_texels + 1,
    };
    assert!(matches!(
        device.create_page(size, PageFormat::Words),
        Err(GlError::OutOfMemory { .. })
    ));
    device.check("the test").expect("no call should fail");
}

#[test]
fn a_shader_the_driver_refuses_is_reported_with_its_source() {
    let device = device();
    let program = crate::gl::GlProgram::start(&device, "#version 300 es\nnonsense", "", Vec::new());
    let program = program.expect("nothing should be refused before the driver is done");
    let Err(GlError::Shader { source_text, .. }) = program.bind(&[]) else {
        panic!("the shader should be refused");
    };
    assert!(source_text.contains("2 nonsense"));
    device.check("the test").expect("no call should fail");
}

#[test]
fn a_linked_program_keeps_no_shader() {
    let device = device();
    let vertex = "#version 300 es\nvoid main() { gl_Position = vec4(0.0); }";
    let fragment = "#version 300 es\nprecision highp float;\nout vec4 color;\nvoid main() { color = vec4(1.0); }";
    let program = crate::gl::GlProgram::start(&device, vertex, fragment, Vec::new());
    let program = program.expect("the driver should start on a program");
    program.bind(&[]).expect("the program should link");
    let gl = device.gl();
    // SAFETY: `gl` is current on this thread, and the program in use is the one just bound.
    let shader_count = unsafe {
        let bound = gl.get_parameter_program(glow::CURRENT_PROGRAM);
        let bound = bound.expect("the program should be in use");
        gl.get_program_parameter_i32(bound, glow::ATTACHED_SHADERS)
    };
    // A deleted shader that stays attached still takes up its memory.
    assert_eq!(shader_count, 0);
    device.check("the test").expect("no call should fail");
}

#[test]
fn a_draw_goes_where_it_was_bound_after_a_wait() {
    let device = device();
    let vertex = "#version 300 es\nvoid main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 1.0, 0.0, 1.0); }";
    let fragment = "#version 300 es\nprecision highp float;\nprecision highp int;\nprecision highp usampler2D;\nuniform usampler2D u_source;\nout uvec4 words;\nvoid main() { words = texelFetch(u_source, ivec2(gl_FragCoord.xy), 0); }";
    let samplers = vec![("u_source".into(), 0)];
    let program = crate::gl::GlProgram::start(&device, vertex, fragment, samplers);
    let program = program.expect("the driver should start on a program");
    let source = page_of(&device, &words(64));
    let target = page_of(&device, &[0; 64]);
    device.bind_targets(&[target]);
    device.bind_sampled(0, &source);
    program.bind(&[]).expect("the program should link");
    device.finish().expect("the context should be there");
    device.draw_texels(TexelRange { start: 0, end: 16 }, ALL_WORDS);
    assert_eq!(read(&device, &target), words(64));
    device.check("the test").expect("no call should fail");
}

/// Number of repetitions, since the race doesn't show up every time.
const RACE_ROUNDS: u32 = 200;

/// Slowly fills a page with `u_launch[0].x` and the three numbers after it.
const SLOW_FRAGMENT: &str = "#version 300 es\nprecision highp float;\nprecision highp int;\nuniform uvec4 u_launch[1];\nout uvec4 words;\nvoid main() { uint word = u_launch[0].x; for (uint i = 0u; i < u_launch[0].y; i++) { word = word * 3u + uint(gl_FragCoord.x); word ^= word >> 7u; } words = word == 1u ? uvec4(0u) : u_launch[0].x + uvec4(0u, 1u, 2u, 3u); }";
const COPYING_FRAGMENT: &str = "#version 300 es\nprecision highp float;\nprecision highp int;\nprecision highp usampler2D;\nuniform usampler2D u_source;\nout uvec4 words;\nvoid main() { words = texelFetch(u_source, ivec2(gl_FragCoord.xy), 0); }";
const COVERING_VERTEX: &str = "#version 300 es\nvoid main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 1.0, 0.0, 1.0); }";

/// Pages are recycled as soon as nothing refers to them, while draws into them may still be
/// pending.
#[test]
fn an_upload_stands_after_the_draws_before_it() {
    let device = device();
    let start = |fragment: &str, samplers: Vec<(String, u32)>| {
        let program = crate::gl::GlProgram::start(&device, COVERING_VERTEX, fragment, samplers);
        program.expect("the driver should start on a program")
    };
    let slow = start(SLOW_FRAGMENT, Vec::new());
    let copying = start(COPYING_FRAGMENT, vec![("u_source".into(), 0)]);
    let page = page_of(&device, &vec![0; 2048 * 4]);
    let copy = page_of(&device, &vec![0; 2048 * 4]);
    let uploaded = TexelRange { start: 0, end: 9 };
    let mut wrong = Vec::new();
    for round in 0..RACE_ROUNDS {
        device.bind_targets(&[page]);
        slow.bind(&[round << 8, 500, 0, 0])
            .expect("the program should link");
        device.draw_texels(all(&page), ALL_WORDS);
        let expected: Vec<u32> = (0..36).map(|word| !(round * 36 + word)).collect();
        device.write_texels(&page, uploaded, bytemuck::cast_slice(&expected));
        device.bind_targets(&[copy]);
        device.bind_sampled(0, &page);
        copying.bind(&[]).expect("the program should link");
        device.draw_texels(uploaded, ALL_WORDS);
        let found = device.read_texels(&copy, uploaded);
        if bytemuck::pod_collect_to_vec::<u8, u32>(&found) != expected {
            wrong.push(round);
        }
    }
    assert!(wrong.is_empty(), "{} rounds: {wrong:?}", wrong.len());
    device.check("the test").expect("no call should fail");
}
