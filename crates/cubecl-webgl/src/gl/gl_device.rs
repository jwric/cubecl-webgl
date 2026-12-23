//! The OpenGL context and the operations the runtime performs on it.

use std::{
    sync::atomic::{AtomicUsize, Ordering},
    thread::ThreadId,
};

use glow::HasContext;

#[cfg(not(target_family = "wasm"))]
use super::native_display::NativeDisplay as Display;
use super::{
    DriverFaults, GlError, GlLimits, Page, PageBytes, PageSize, TexelRange, TexelRect, WordRange,
    page::{PageFormat, TEXEL_BYTES, TEXEL_WORDS},
};
#[cfg(target_family = "wasm")]
use super::{link_watcher::LinkWatcher, web_display::WebDisplay as Display};

const WORD_BYTES: u64 = 4;

/// The extension and parameter that give the GPU's name in a browser.
const RENDERER_EXTENSION: &str = "WEBGL_debug_renderer_info";
const UNMASKED_RENDERER: u32 = 0x9246;

/// The error code of a lost WebGL2 context.
const CONTEXT_LOST: u32 = 0x9242;

/// Selects which of a texel's four words a draw may write.
pub type WordMask = [bool; TEXEL_WORDS as usize];

/// Writes every word of a texel.
pub const ALL_WORDS: WordMask = [true; TEXEL_WORDS as usize];

/// How a draw combines a float with the one already in the render target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlendKind {
    /// Adds them.
    Sum,
    /// Keeps the larger one.
    Max,
}

/// The texel used by a [`Beacon`].
#[cfg(target_family = "wasm")]
pub const BEACON_TEXELS: TexelRange = TexelRange { start: 0, end: 1 };

/// A marker texel, written after the work it guards.
///
/// A browser only reports a lost context in a later task, and until then every read returns zeros.
/// If the marker is read last and has the expected value, the context was still alive at that
/// point.
#[cfg(target_family = "wasm")]
#[derive(Debug, Clone, Copy)]
pub struct Beacon {
    /// The page of the marker texel.
    pub page: Page,
    /// The value written to it.
    pub words: [u32; TEXEL_WORDS as usize],
}

/// The texel that every [`Beacon`] of a context uses. It has its own framebuffer, so that a wait
/// between binding a draw's targets and drawing doesn't disturb the draw.
#[cfg(target_family = "wasm")]
struct BeaconLight {
    page: Page,
    target: glow::Framebuffer,
    /// The value last written to the texel.
    number: core::cell::Cell<u32>,
}

#[cfg(target_family = "wasm")]
impl BeaconLight {
    /// Creates the texel, without a value.
    ///
    /// # Safety
    ///
    /// The context of `gl` must be current on this thread.
    unsafe fn new(gl: &glow::Context) -> Result<Self, GlError> {
        let page = |texture| Page {
            texture,
            size: PageSize::from_bytes(TEXEL_BYTES),
            format: PageFormat::Words,
        };
        // SAFETY: the caller guarantees that the context is current, and it creates every object
        // used.
        unsafe {
            let texture = gl.create_texture().map_err(GlError::NoContext)?;
            gl.bind_texture(glow::TEXTURE_2D, Some(texture));
            gl.tex_storage_2d(glow::TEXTURE_2D, 1, glow::RGBA32UI, 1, 1);
            let target = gl.create_framebuffer().map_err(GlError::NoContext)?;
            gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(target));
            gl.framebuffer_texture_2d(
                glow::DRAW_FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::TEXTURE_2D,
                Some(texture),
                0,
            );
            Ok(Self {
                page: page(texture),
                target,
                number: Default::default(),
            })
        }
    }
}

#[cfg(target_family = "wasm")]
impl Beacon {
    /// Checks that the marker, read back as `found`, has the expected value.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::Lost`] if it does not.
    pub fn ensure_seen(&self, found: &[u8]) -> Result<(), GlError> {
        match found == bytemuck::bytes_of(&self.words) {
            true => Ok(()),
            false => Err(GlError::Lost),
        }
    }
}

/// An OpenGL ES 3.0 context and the objects shared by all passes.
///
/// # Assumptions
///
/// - Every function is called on the thread that opened the device, where its context stays
///   current.
/// - On a device without a context, only [`ensure_usable`](Self::ensure_usable), the functions that
///   return a [`GlError`] and those documented to allow it are called.
///
/// # Guarantees
///
/// - A call from another thread panics instead of using a context that is not current.
/// - Work runs in the order it was requested.
/// - Once the context is lost, no call hangs or panics, and every function that returns a
///   [`GlError`] returns [`GlError::Lost`].
pub struct GlDevice {
    context: Result<GlContext, GlError>,
    limits: GlLimits,
    faults: DriverFaults,
    renderer: String,
    thread: ThreadId,
    program_count: AtomicUsize,
    /// Number of render targets of the last pass.
    target_count: AtomicUsize,
}

/// A context and the objects created in it.
struct GlContext {
    gl: glow::Context,
    draw_target: glow::Framebuffer,
    read_target: glow::Framebuffer,
    vertex_array: glow::VertexArray,
    info_buffer: glow::Buffer,
    display: Display,
    #[cfg(target_family = "wasm")]
    light: BeaconLight,
    #[cfg(target_family = "wasm")]
    links: LinkWatcher,
}

// SAFETY: every access to the context goes through `context`, which panics on any thread other than
// the one where the context is current.
unsafe impl Send for GlDevice {}
// SAFETY: same as for `Send`.
unsafe impl Sync for GlDevice {}

impl core::fmt::Debug for GlDevice {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GlDevice")
            .field("renderer", &self.renderer)
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

impl GlDevice {
    /// Opens the `index`th device that supports OpenGL ES 3.0, and makes its context current on
    /// this thread. In a browser, `index` selects a context stored by `WebDisplay::keep`.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::NoContext`] if there is no such device.
    pub fn open(index: usize) -> Result<Self, GlError> {
        let (display, gl) = Display::open(index)?;
        // SAFETY: `Display::open` made the context current on this thread.
        unsafe {
            let renderer = renderer_of(&gl);
            let faults = DriverFaults::of(&renderer);
            let limits = GlLimits::from_context(&gl, faults);
            let draw_target = gl.create_framebuffer().map_err(GlError::NoContext)?;
            let read_target = gl.create_framebuffer().map_err(GlError::NoContext)?;
            let vertex_array = gl.create_vertex_array().map_err(GlError::NoContext)?;
            let info_buffer = gl.create_buffer().map_err(GlError::NoContext)?;
            gl.bind_vertex_array(Some(vertex_array));
            gl.disable(glow::DITHER);
            #[cfg(target_family = "wasm")]
            let light = BeaconLight::new(&gl)?;
            #[cfg(target_family = "wasm")]
            let links = LinkWatcher::new(&gl);
            Ok(Self {
                context: Ok(GlContext {
                    gl,
                    draw_target,
                    read_target,
                    vertex_array,
                    info_buffer,
                    display,
                    #[cfg(target_family = "wasm")]
                    light,
                    #[cfg(target_family = "wasm")]
                    links,
                }),
                limits,
                faults,
                renderer,
                thread: std::thread::current().id(),
                program_count: AtomicUsize::new(0),
                target_count: AtomicUsize::new(0),
            })
        }
    }

    /// Creates a device without a context, whose operations fail with `error`.
    pub fn from_refusal(error: GlError) -> Self {
        Self {
            limits: GlLimits::LEAST,
            faults: DriverFaults::of(""),
            renderer: format!("none ({error})"),
            thread: std::thread::current().id(),
            program_count: AtomicUsize::new(0),
            target_count: AtomicUsize::new(0),
            context: Err(error),
        }
    }

    /// Returns the number of devices that [`open`](Self::open) can open.
    pub fn count() -> usize {
        Display::count()
    }

    /// Checks that there is a context and that it wasn't lost.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::NoContext`] or [`GlError::Lost`].
    pub fn ensure_usable(&self) -> Result<(), GlError> {
        match &self.context {
            Err(error) => Err(error.clone()),
            Ok(context) if context.display.is_lost() => Err(GlError::Lost),
            Ok(_) => Ok(()),
        }
    }

    /// Releases the context early, unless it was supplied by the application.
    #[cfg(target_family = "wasm")]
    pub fn give_up(&self) {
        if let Ok(context) = &self.context {
            context.display.give_up();
        }
    }

    /// Returns the limits of the context.
    pub fn limits(&self) -> &GlLimits {
        &self.limits
    }

    /// Returns the device name reported by the driver.
    pub fn renderer(&self) -> &str {
        &self.renderer
    }

    /// Returns the number of programs that currently exist.
    pub fn program_count(&self) -> usize {
        self.program_count.load(Ordering::Relaxed)
    }

    /// Creates a program without shaders.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::Shader`] if the driver can't create another program.
    pub fn create_program(&self) -> Result<glow::Program, GlError> {
        // SAFETY: `gl` is current on this thread.
        let program = unsafe { self.gl().create_program() };
        let program = program.map_err(|log| GlError::Shader {
            log,
            source_text: String::new(),
        })?;
        self.program_count.fetch_add(1, Ordering::Relaxed);
        Ok(program)
    }

    /// Deletes `program`, which must come from [`create_program`](Self::create_program) and must
    /// not be used afterwards.
    pub fn delete_program(&self, program: glow::Program) {
        #[cfg(target_family = "wasm")]
        self.links().forget(program);
        // SAFETY: `gl` is current on this thread and created the program.
        unsafe { self.gl().delete_program(program) };
        self.program_count.fetch_sub(1, Ordering::Relaxed);
    }

    /// Creates a page with unspecified contents.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::OutOfMemory`] if the allocation fails or the page is taller than the
    /// maximum texture size, and the errors of [`check`](Self::check) for earlier work.
    pub fn create_page(&self, size: PageSize, format: PageFormat) -> Result<Page, GlError> {
        let refused = GlError::OutOfMemory {
            size_bytes: size.size_bytes(),
        };
        if size.height_texels > self.limits.max_texture_size_texels {
            return Err(refused);
        }
        self.check("the work before an allocation")?;
        let gl = self.gl();
        // SAFETY: `gl` is current on this thread.
        unsafe {
            let texture = gl.create_texture().map_err(|_| refused.clone())?;
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, Some(texture));
            for filter in [glow::TEXTURE_MIN_FILTER, glow::TEXTURE_MAG_FILTER] {
                gl.tex_parameter_i32(glow::TEXTURE_2D, filter, glow::NEAREST as i32);
            }
            gl.tex_storage_2d(
                glow::TEXTURE_2D,
                1,
                match format {
                    PageFormat::Words => glow::RGBA32UI,
                    PageFormat::Floats => glow::RGBA32F,
                },
                size.width_texels as i32,
                size.height_texels as i32,
            );
            if gl.get_error() != glow::NO_ERROR {
                gl.delete_texture(texture);
                self.ensure_usable()?;
                return Err(refused);
            }
            Ok(Page {
                texture,
                size,
                format,
            })
        }
    }

    /// Deletes the texture of `page`.
    pub fn delete_page(&self, page: Page) {
        // SAFETY: `gl` is current on this thread and created the texture.
        unsafe { self.gl().delete_texture(page.texture) }
    }

    /// Writes `bytes` to the texels `texels` of `page`. Their sizes must match.
    pub fn write_texels(&self, page: &Page, texels: TexelRange, bytes: &[u8]) {
        let gl = self.gl();
        let mut rest = bytes;
        // SAFETY: `gl` is current on this thread, and each piece of `bytes` has the size of its
        // rectangle.
        unsafe {
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, Some(page.texture));
            for rect in texels.to_rects() {
                let (piece, after) = rest.split_at(rect_bytes(&rect));
                rest = after;
                gl.tex_sub_image_2d(
                    glow::TEXTURE_2D,
                    0,
                    rect.x as i32,
                    rect.y as i32,
                    rect.width_texels as i32,
                    rect.height_texels as i32,
                    glow::RGBA_INTEGER,
                    glow::UNSIGNED_INT,
                    glow::PixelUnpackData::Slice(Some(piece)),
                );
            }
        }
    }

    /// Writes the words of one texel that are selected by `mask`.
    pub fn write_words(
        &self,
        page: &Page,
        texel: u32,
        words: [u32; TEXEL_WORDS as usize],
        mask: WordMask,
    ) {
        let texels = TexelRange {
            start: texel,
            end: texel + 1,
        };
        self.fill_texels(page, texels, words, mask);
    }

    /// Sets every texel in `texels` to `words`, writing only the words selected by `mask`.
    pub fn fill_texels(
        &self,
        page: &Page,
        texels: TexelRange,
        words: [u32; TEXEL_WORDS as usize],
        mask: WordMask,
    ) {
        self.bind_targets(&[*page]);
        let gl = self.gl();
        // SAFETY: `gl` is current on this thread.
        unsafe {
            gl.enable(glow::SCISSOR_TEST);
            gl.color_mask(mask[0], mask[1], mask[2], mask[3]);
            for rect in texels.to_rects() {
                self.scissor(&rect);
                gl.clear_buffer_u32_slice(glow::COLOR, 0, &words);
            }
            gl.color_mask(true, true, true, true);
        }
    }

    /// Reads the texels `texels` of `page`. Blocks until earlier work that writes them is done.
    pub fn read_texels(&self, page: &Page, texels: TexelRange) -> Vec<u8> {
        let gl = self.gl();
        let count = texels.end.saturating_sub(texels.start) as usize;
        let mut bytes = vec![0; count * TEXEL_BYTES as usize];
        let mut rest = bytes.as_mut_slice();
        self.bind_source(page);
        for rect in texels.to_rects() {
            let (piece, after) = rest.split_at_mut(rect_bytes(&rect));
            rest = after;
            // SAFETY: `gl` is current on this thread, and `piece` has the size of the rectangle.
            unsafe {
                gl.read_pixels(
                    rect.x as i32,
                    rect.y as i32,
                    rect.width_texels as i32,
                    rect.height_texels as i32,
                    glow::RGBA_INTEGER,
                    glow::UNSIGNED_INT,
                    glow::PixelPackData::Slice(Some(piece)),
                );
            }
        }
        bytes
    }

    /// Copies the texels `texels` of `page` to the bound pixel buffer, starting at `offset_bytes`.
    /// Returns the offset after the last byte.
    #[cfg(target_family = "wasm")]
    pub fn pack_texels(&self, page: &Page, texels: TexelRange, offset_bytes: u64) -> u64 {
        let gl = self.gl();
        self.bind_source(page);
        let mut offset_bytes = offset_bytes;
        for rect in texels.to_rects() {
            // SAFETY: `gl` is current on this thread, and WebGL checks the bounds of the buffer.
            unsafe {
                gl.read_pixels(
                    rect.x as i32,
                    rect.y as i32,
                    rect.width_texels as i32,
                    rect.height_texels as i32,
                    glow::RGBA_INTEGER,
                    glow::UNSIGNED_INT,
                    glow::PixelPackData::BufferOffset(offset_bytes as u32),
                );
            }
            offset_bytes += rect_bytes(&rect) as u64;
        }
        offset_bytes
    }

    /// Writes `bytes` to `page` at `offset_bytes`, leaving all other bytes unchanged.
    pub fn write_bytes(&self, page: &Page, offset_bytes: u64, bytes: &[u8]) {
        let end_bytes = offset_bytes + bytes.len() as u64;
        let is_words = [offset_bytes, end_bytes]
            .iter()
            .all(|bound| bound % WORD_BYTES == 0);
        match is_words {
            true => self.write_whole_words(page, (offset_bytes / WORD_BYTES) as u32, bytes),
            false => self.write_part_words(page, offset_bytes, bytes),
        }
    }

    /// Reads the bytes of `part`. Blocks until earlier work that writes them is done.
    pub fn read_bytes(&self, part: &PageBytes) -> Vec<u8> {
        let mut bytes = self.read_texels(&part.page, part.texels());
        bytes.drain(..(part.offset_bytes % TEXEL_BYTES) as usize);
        bytes.truncate(part.size_bytes as usize);
        bytes
    }

    /// Copies the texels `texels` of `source` to the same position in `target`, which must be
    /// another page.
    pub fn copy_texels(&self, source: &Page, target: &Page, texels: TexelRange) {
        self.bind_targets(&[*target]);
        self.bind_source(source);
        let gl = self.gl();
        for rect in texels.to_rects() {
            let (left, right) = (rect.x as i32, (rect.x + rect.width_texels) as i32);
            let (low, high) = (rect.y as i32, (rect.y + rect.height_texels) as i32);
            // SAFETY: `gl` is current on this thread, and the framebuffers use two different
            // textures.
            unsafe {
                gl.disable(glow::SCISSOR_TEST);
                gl.blit_framebuffer(
                    left,
                    low,
                    right,
                    high,
                    left,
                    low,
                    right,
                    high,
                    glow::COLOR_BUFFER_BIT,
                    glow::NEAREST,
                );
            }
        }
    }

    /// Makes `targets` the render targets of the following draws. They must have the same size, and
    /// there can be at most [`GlLimits::target_count`].
    pub fn bind_targets(&self, targets: &[Page]) {
        let gl = self.gl();
        let buffers: Vec<u32> = (0..targets.len() as u32)
            .map(|slot| glow::COLOR_ATTACHMENT0 + slot)
            .collect();
        // SAFETY: `gl` is current on this thread and created every object used.
        unsafe {
            gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(self.context().draw_target));
            let bound = self.target_count.swap(targets.len(), Ordering::Relaxed);
            for slot in 0..targets.len().max(bound) {
                gl.framebuffer_texture_2d(
                    glow::DRAW_FRAMEBUFFER,
                    glow::COLOR_ATTACHMENT0 + slot as u32,
                    glow::TEXTURE_2D,
                    targets.get(slot).map(|page| page.texture),
                    0,
                );
            }
            gl.draw_buffers(&buffers);
            if let Some(page) = targets.first() {
                gl.viewport(
                    0,
                    0,
                    page.size.width_texels as i32,
                    page.size.height_texels as i32,
                );
            }
        }
    }

    /// Binds `page` to texture unit `unit` for sampling.
    pub fn bind_sampled(&self, unit: u32, page: &Page) {
        let gl = self.gl();
        // SAFETY: `gl` is current on this thread and created the texture.
        unsafe {
            gl.active_texture(glow::TEXTURE0 + unit);
            gl.bind_texture(glow::TEXTURE_2D, Some(page.texture));
        }
    }

    /// Writes `bytes` to the uniform block that holds the launch info, and binds it.
    pub fn bind_info(&self, bytes: &[u8]) {
        let gl = self.gl();
        // SAFETY: `gl` is current on this thread and created the buffer.
        unsafe {
            gl.bind_buffer_base(glow::UNIFORM_BUFFER, 0, Some(self.context().info_buffer));
            gl.buffer_data_u8_slice(glow::UNIFORM_BUFFER, bytes, glow::STREAM_DRAW);
        }
    }

    /// Runs the bound program's fragment shader once per texel of `texels`, writing only the words
    /// selected by `mask`.
    pub fn draw_texels(&self, texels: TexelRange, mask: WordMask) {
        let gl = self.gl();
        // SAFETY: `gl` is current on this thread.
        unsafe {
            gl.enable(glow::SCISSOR_TEST);
            gl.color_mask(mask[0], mask[1], mask[2], mask[3]);
            for rect in texels.to_rects() {
                self.scissor(&rect);
                gl.draw_arrays(glow::TRIANGLES, 0, 3);
            }
            gl.color_mask(true, true, true, true);
        }
    }

    /// Draws `count` points with the bound program, writing only the words selected by `mask`.
    pub fn draw_points(&self, count: u32, mask: WordMask) {
        if self.faults.races_points {
            // The next `check` reports a lost context.
            let _ = self.finish();
        }
        let gl = self.gl();
        // SAFETY: `gl` is current on this thread.
        unsafe {
            gl.disable(glow::SCISSOR_TEST);
            gl.color_mask(mask[0], mask[1], mask[2], mask[3]);
            gl.draw_arrays(glow::POINTS, 0, count as i32);
            gl.color_mask(true, true, true, true);
        }
    }

    /// Clears the first `texel_count` texels of the first `target_count` bound render targets,
    /// which must be float pages.
    pub fn clear_floats(&self, target_count: usize, texel_count: u32) {
        let gl = self.gl();
        let texels = TexelRange {
            start: 0,
            end: texel_count,
        };
        // SAFETY: `gl` is current on this thread.
        unsafe {
            gl.enable(glow::SCISSOR_TEST);
            for rect in texels.to_rects() {
                self.scissor(&rect);
                for slot in 0..target_count as u32 {
                    gl.clear_buffer_f32_slice(glow::COLOR, slot, &[0.0; TEXEL_WORDS as usize]);
                }
            }
        }
    }

    /// Draws `count` points with the bound program and blends their output into the bound render
    /// targets, which must be float pages.
    pub fn draw_blended(&self, count: u32, blend: BlendKind) {
        let gl = self.gl();
        // SAFETY: `gl` is current on this thread.
        unsafe {
            gl.enable(glow::BLEND);
            gl.blend_func(glow::ONE, glow::ONE);
            gl.blend_equation(match blend {
                BlendKind::Sum => glow::FUNC_ADD,
                BlendKind::Max => glow::MAX,
            });
            self.draw_points(count, ALL_WORDS);
            gl.disable(glow::BLEND);
        }
    }

    /// Submits all requested work without waiting for it. Does nothing if the device is not usable.
    pub fn flush(&self) {
        if self.ensure_usable().is_ok() {
            // SAFETY: `gl` is current on this thread.
            unsafe { self.gl().flush() }
        }
    }

    /// Blocks until all requested work is done.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`ensure_usable`](Self::ensure_usable), checked before the wait.
    #[cfg(not(target_family = "wasm"))]
    pub fn finish(&self) -> Result<(), GlError> {
        self.ensure_usable()?;
        // SAFETY: `gl` is current on this thread.
        unsafe { self.gl().finish() };
        Ok(())
    }

    /// Blocks until all requested work is done, including work the browser has queued.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`ensure_usable`](Self::ensure_usable), checked before the wait, and
    /// [`GlError::Lost`] if the context was lost by the end of it.
    #[cfg(target_family = "wasm")]
    pub fn finish(&self) -> Result<(), GlError> {
        // Browsers treat `finish` like `flush`. Reading a texel does wait for the work that writes
        // it.
        let beacon = self.light_beacon()?;
        let found = self.read_texels(&beacon.page, BEACON_TEXELS);
        beacon.ensure_seen(&found)
    }

    /// Writes a new value to the marker texel, after all work requested so far. The bindings of the
    /// next draw are unaffected.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`ensure_usable`](Self::ensure_usable).
    #[cfg(target_family = "wasm")]
    pub fn light_beacon(&self) -> Result<Beacon, GlError> {
        self.ensure_usable()?;
        let context = self.context();
        let light = &context.light;
        // Never zero, which is what a failed read returns.
        let number = light.number.get().wrapping_add(1).max(1);
        light.number.set(number);
        let words = [number; TEXEL_WORDS as usize];
        let gl = &context.gl;
        // SAFETY: `gl` is current on this thread and created both framebuffers.
        unsafe {
            gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(light.target));
            // Draws and fills set the scissor state they need themselves.
            gl.disable(glow::SCISSOR_TEST);
            gl.clear_buffer_u32_slice(glow::COLOR, 0, &words);
            gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(context.draw_target));
        }
        Ok(Beacon {
            page: light.page,
            words,
        })
    }

    /// Checks that OpenGL accepted every call since the last check.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::Call`] with the context's error code and `operation`, and the errors of
    /// [`ensure_usable`](Self::ensure_usable).
    pub fn check(&self, operation: &'static str) -> Result<(), GlError> {
        self.ensure_usable()?;
        // SAFETY: `gl` is current on this thread.
        match unsafe { self.gl().get_error() } {
            glow::NO_ERROR => Ok(()),
            CONTEXT_LOST => Err(GlError::Lost),
            code => Err(GlError::Call { code, operation }),
        }
    }

    /// Returns the watcher for programs that are still linking.
    ///
    /// # Panics
    ///
    /// Panics under the same conditions as [`gl`](Self::gl).
    #[cfg(target_family = "wasm")]
    pub fn links(&self) -> &LinkWatcher {
        &self.context().links
    }

    /// Returns the context.
    ///
    /// # Panics
    ///
    /// Panics on any thread other than the one that opened the device, and if there is no context.
    pub fn gl(&self) -> &glow::Context {
        &self.context().gl
    }
}

impl GlDevice {
    fn context(&self) -> &GlContext {
        assert!(
            std::thread::current().id() == self.thread,
            "the context should be used on the thread that opened it"
        );
        let context = self.context.as_ref();
        context.expect("a device without a context should not be asked to work")
    }

    /// Writes `bytes`, a whole number of words, to `page` starting at word `start`.
    fn write_whole_words(&self, page: &Page, start: u32, bytes: &[u8]) {
        let words = WordRange {
            start,
            end: start + (bytes.len() as u64 / WORD_BYTES) as u32,
        };
        let mut rest = bytes;
        for part in words.to_masked_texels() {
            let word_count = part.mask.iter().filter(|held| **held).count() as u64;
            let texel_count = u64::from(part.texels.end - part.texels.start);
            let (piece, after) = rest.split_at((texel_count * word_count * WORD_BYTES) as usize);
            rest = after;
            match part.mask == ALL_WORDS {
                true => self.write_texels(page, part.texels, piece),
                false => {
                    self.write_words(page, part.texels.start, spread(piece, part.mask), part.mask)
                }
            }
        }
    }

    /// Writes `bytes` to `page` at `offset_bytes`, when they start or end in the middle of a word.
    fn write_part_words(&self, page: &Page, offset_bytes: u64, bytes: &[u8]) {
        let texels = TexelRange {
            start: (offset_bytes / TEXEL_BYTES) as u32,
            end: (offset_bytes + bytes.len() as u64).div_ceil(TEXEL_BYTES) as u32,
        };
        let mut held = self.read_texels(page, texels);
        let start = (offset_bytes % TEXEL_BYTES) as usize;
        held[start..start + bytes.len()].copy_from_slice(bytes);
        self.write_texels(page, texels, &held);
    }

    fn bind_source(&self, page: &Page) {
        let gl = self.gl();
        // SAFETY: `gl` is current on this thread and created the objects used.
        unsafe {
            gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(self.context().read_target));
            gl.framebuffer_texture_2d(
                glow::READ_FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::TEXTURE_2D,
                Some(page.texture),
                0,
            );
            gl.read_buffer(glow::COLOR_ATTACHMENT0);
        }
    }

    fn scissor(&self, rect: &TexelRect) {
        // SAFETY: `gl` is current on this thread.
        unsafe {
            self.gl().scissor(
                rect.x as i32,
                rect.y as i32,
                rect.width_texels as i32,
                rect.height_texels as i32,
            );
        }
    }
}

impl Drop for GlDevice {
    fn drop(&mut self) {
        let is_current = std::thread::current().id() == self.thread;
        let Some(context) = self.context.as_ref().ok().filter(|_| is_current) else {
            // The objects are freed with their context, which the display destroys.
            return;
        };
        // SAFETY: the context is current on this thread and created every object.
        unsafe {
            context.gl.delete_framebuffer(context.draw_target);
            context.gl.delete_framebuffer(context.read_target);
            context.gl.delete_vertex_array(context.vertex_array);
            context.gl.delete_buffer(context.info_buffer);
            #[cfg(target_family = "wasm")]
            {
                context.gl.delete_framebuffer(context.light.target);
                context.gl.delete_texture(context.light.page.texture);
            }
        }
    }
}

/// Returns the name of the renderer behind `gl`. A browser only gives the GPU's name through an
/// extension.
///
/// # Safety
///
/// The context of `gl` must be current on this thread.
unsafe fn renderer_of(gl: &glow::Context) -> String {
    let name = match gl.supported_extensions().contains(RENDERER_EXTENSION) {
        true => UNMASKED_RENDERER,
        false => glow::RENDERER,
    };
    // SAFETY: the caller guarantees that the context is current.
    unsafe { gl.get_parameter_string(name) }
}

/// Distributes the words in `bytes` over the positions selected by `mask`, in order. The other
/// words are zero.
fn spread(bytes: &[u8], mask: WordMask) -> [u32; TEXEL_WORDS as usize] {
    let (words, _) = bytes.as_chunks();
    let mut words = words.iter();
    mask.map(|held| match held {
        true => words.next().map_or(0, |word| u32::from_ne_bytes(*word)),
        false => 0,
    })
}

fn rect_bytes(rect: &TexelRect) -> usize {
    rect.texel_count() as usize * TEXEL_BYTES as usize
}

#[cfg(test)]
#[path = "driver_fault_tests.rs"]
mod fault_tests;
#[cfg(test)]
#[path = "gl_device_tests.rs"]
mod tests;
