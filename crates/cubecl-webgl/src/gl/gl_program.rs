//! Shader programs and their uniforms.

use std::sync::Arc;

use cubecl_environment::sync::Mutex;
use glow::HasContext;

use super::{GlDevice, GlError};

/// A shader program, compiled and linked asynchronously and deleted on drop.
///
/// # Assumptions
///
/// - It is used and dropped on the thread of the device that built it.
///
/// # Guarantees
///
/// - Nothing waits for the driver until the program is first bound, so drivers that can link in
///   parallel do so when several programs are started in a row.
#[derive(Debug)]
pub struct GlProgram {
    device: Arc<GlDevice>,
    program: glow::Program,
    state: Mutex<LinkState>,
}

/// The progress of a link.
#[derive(Debug)]
enum LinkState {
    /// Compilation and linking were requested.
    Started(StartedLink),
    /// The program is ready. Holds the location of its `u_launch` array, if it has one.
    Linked(Option<glow::UniformLocation>),
    /// The driver rejected the program.
    Refused(GlError),
}

/// What is needed to finish a link.
#[derive(Debug)]
struct StartedLink {
    /// The vertex shader and the fragment shader, with their sources.
    shaders: Vec<(glow::Shader, String)>,
    samplers: Vec<(String, u32)>,
}

// SAFETY: it is only used on its device's thread, which `GlDevice::gl` checks.
#[cfg(target_family = "wasm")]
unsafe impl Send for GlProgram {}
// SAFETY: same as for `Send`.
#[cfg(target_family = "wasm")]
unsafe impl Sync for GlProgram {}

impl GlProgram {
    /// Starts compiling and linking `vertex` and `fragment`. `samplers` pairs the name of each
    /// sampler with its texture unit.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::Shader`] if the driver can't create another program or shader, and the
    /// errors of [`GlDevice::ensure_usable`].
    pub fn start(
        device: &Arc<GlDevice>,
        vertex: &str,
        fragment: &str,
        samplers: Vec<(String, u32)>,
    ) -> Result<Self, GlError> {
        device.ensure_usable()?;
        let gl = device.gl();
        let refused = |log| GlError::Shader {
            log,
            source_text: String::new(),
        };
        let stages = [
            (glow::VERTEX_SHADER, vertex),
            (glow::FRAGMENT_SHADER, fragment),
        ];
        let mut started = StartedLink {
            shaders: Vec::with_capacity(stages.len()),
            samplers,
        };
        let program = device.create_program()?;
        // SAFETY: `gl` is current on this thread and created every object used.
        let created = stages.into_iter().try_for_each(|(kind, source)| unsafe {
            let shader = gl.create_shader(kind).map_err(refused)?;
            gl.shader_source(shader, source);
            gl.compile_shader(shader);
            gl.attach_shader(program, shader);
            started.shaders.push((shader, source.into()));
            Ok(())
        });
        // Dropping it on an error deletes the program and the shaders created until then.
        let started = Self {
            device: device.clone(),
            program,
            state: Mutex::new(LinkState::Started(started)),
        };
        created?;
        // SAFETY: as above.
        unsafe { gl.link_program(program) };
        #[cfg(target_family = "wasm")]
        device.links().watch(program);
        Ok(started)
    }

    /// Makes this the current program and sets its `u_launch` array to `words`. The first call
    /// waits for the link to finish.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::Shader`] if the driver rejected a shader or the link, and the errors of
    /// [`GlDevice::ensure_usable`].
    pub fn bind(&self, words: &[u32]) -> Result<(), GlError> {
        self.device.ensure_usable()?;
        let mut state = self.state.lock();
        if let LinkState::Started(started) = &*state {
            *state = self
                .finish(started)
                .map_or_else(LinkState::Refused, LinkState::Linked);
        }
        let launch_words = match &*state {
            LinkState::Linked(launch_words) => launch_words.as_ref(),
            LinkState::Refused(error) => return Err(error.clone()),
            LinkState::Started(_) => unreachable!("a link should be finished once"),
        };
        let gl = self.device.gl();
        // SAFETY: `gl` is current on this thread and created the program.
        unsafe {
            gl.use_program(Some(self.program));
            // WebGL reports an error for an empty slice, even without a location.
            if launch_words.is_some() {
                gl.uniform_4_u32_slice(launch_words, words);
            }
        }
        Ok(())
    }
}

impl GlProgram {
    /// Waits for the link and prepares the program for its first draw.
    fn finish(&self, started: &StartedLink) -> Result<Option<glow::UniformLocation>, GlError> {
        let gl = self.device.gl();
        // SAFETY: `gl` is current on this thread and created every object used.
        unsafe {
            let is_linked = gl.get_program_link_status(self.program);
            #[cfg(target_family = "wasm")]
            self.device.links().forget(self.program);
            let refusal = (!is_linked).then(|| self.refusal(started));
            for (shader, _) in &started.shaders {
                // An attached shader lives as long as the program, along with its source and
                // compiled code.
                gl.detach_shader(self.program, *shader);
                gl.delete_shader(*shader);
            }
            if let Some(refusal) = refusal {
                // Links also fail on a context that was just lost, which a browser only reports
                // later.
                self.device.finish()?;
                return Err(refusal);
            }
            gl.use_program(Some(self.program));
            for (name, unit) in &started.samplers {
                let location = gl.get_uniform_location(self.program, name);
                gl.uniform_1_i32(location.as_ref(), *unit as i32);
            }
            if let Some(block) = gl.get_uniform_block_index(self.program, "Info") {
                gl.uniform_block_binding(self.program, block, 0);
            }
            Ok(gl.get_uniform_location(self.program, "u_launch"))
        }
    }

    /// Returns the error for a failed link: the log of the first rejected shader, or the link log
    /// if both compiled.
    fn refusal(&self, started: &StartedLink) -> GlError {
        let gl = self.device.gl();
        // SAFETY: `gl` is current on this thread and created every object used.
        unsafe {
            let mut shaders = started.shaders.iter();
            let refused = shaders.find(|(shader, _)| !gl.get_shader_compile_status(*shader));
            let (log, source) = match refused {
                Some((shader, source)) => (gl.get_shader_info_log(*shader), source),
                None => {
                    let fragment = started.shaders.last();
                    let (_, source) = fragment.expect("a program should have a fragment shader");
                    (gl.get_program_info_log(self.program), source)
                }
            };
            GlError::Shader {
                log,
                source_text: numbered(source),
            }
        }
    }
}

impl Drop for GlProgram {
    fn drop(&mut self) {
        let gl = self.device.gl();
        // SAFETY: this context created the program and its shaders, and it is current because
        // programs are dropped on their device's thread.
        unsafe {
            if let LinkState::Started(started) = &*self.state.lock() {
                for (shader, _) in &started.shaders {
                    gl.delete_shader(*shader);
                }
            }
        }
        self.device.delete_program(self.program);
    }
}

fn numbered(source: &str) -> String {
    source
        .lines()
        .enumerate()
        .map(|(index, line)| format!("{:4} {line}\n", index + 1))
        .collect()
}
