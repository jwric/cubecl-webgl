//! OpenGL ES contexts without a window, created through EGL.

use std::sync::{
    OnceLock,
    atomic::{AtomicBool, Ordering},
};

use khronos_egl as egl;

use super::{GlError, Renderer};

const PLATFORM_DEVICE: egl::Enum = 0x313F;
const PLATFORM_SURFACELESS: egl::Enum = 0x31DD;
const MAX_DEVICE_COUNT: usize = 32;

/// Context attribute from `EGL_EXT_create_context_robustness`.
const RESET_STRATEGY: egl::Int = 0x3138;
const LOSE_CONTEXT_ON_RESET: egl::Int = 0x31BF;
/// Possible names of the entry point that reports a device reset.
const RESET_STATUS_NAMES: [&str; 3] = [
    "glGetGraphicsResetStatusEXT",
    "glGetGraphicsResetStatusKHR",
    "glGetGraphicsResetStatus",
];

type Egl = egl::DynamicInstance<egl::EGL1_5>;
type QueryDevices =
    unsafe extern "system" fn(egl::Int, *mut egl::NativeDisplayType, *mut egl::Int) -> egl::Boolean;

type ResetStatus = unsafe extern "system" fn() -> u32;

/// An OpenGL ES context with its EGL objects, current on the thread that created it.
pub struct NativeDisplay {
    egl: Egl,
    display: egl::Display,
    context: egl::Context,
    surface: Option<egl::Surface>,
    /// Whether the context renders on the CPU.
    is_software: bool,
    /// Queries the reset status, if the context supports it.
    reset_status: Option<ResetStatus>,
    /// Whether a reset has been reported since the context was created.
    is_reset: AtomicBool,
}

impl NativeDisplay {
    /// Creates a context on the `index`th EGL device that supports OpenGL ES 3.0, with GPUs listed
    /// before software renderers, and makes it current on this thread.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::NoContext`] if there is no such device.
    pub fn open(index: usize) -> Result<(Self, glow::Context), GlError> {
        let places = places();
        let place = places.get(index).ok_or_else(|| {
            let count = places.len();
            GlError::NoContext(format!(
                "device {index} of the {count} that offer OpenGL ES 3.0"
            ))
        })?;
        // SAFETY: this loads the system's libEGL, whose entry points are called as EGL 1.5
        // specifies.
        let probe = unsafe { Egl::load_required() }.map_err(no_context)?;
        let mut listed = candidates(&probe);
        Self::open_candidate(listed.swap_remove(*place))
    }

    /// Returns the number of devices that [`open`](Self::open) can open.
    pub fn count() -> usize {
        places().len()
    }

    /// Returns whether the context was lost because the driver reset the device. Any program can
    /// cause a reset, and earlier draws of this context may then be missing. Always `false` if the
    /// driver can't report resets.
    ///
    /// # Assumptions
    ///
    /// - The context is current on this thread.
    pub fn is_lost(&self) -> bool {
        // SAFETY: the entry point has this signature in every extension that defines it.
        let status = self.reset_status.map(|status| unsafe { status() });
        // The driver only reports the reset until it is over, but the context stays lost.
        let is_reset = status.is_some_and(|status| status != glow::NO_ERROR);
        self.is_reset.fetch_or(is_reset, Ordering::Relaxed) || is_reset
    }
}

impl NativeDisplay {
    fn open_candidate(candidate: Candidate) -> Result<(Self, glow::Context), GlError> {
        // SAFETY: same as in `open`.
        let egl = unsafe { Egl::load_required() }.map_err(no_context)?;
        // SAFETY: the native display is a device listed by EGL, or the platform's default.
        let display = unsafe {
            egl.get_platform_display(candidate.platform, candidate.native, &[egl::ATTRIB_NONE])
        }
        .map_err(no_context)?;
        egl.initialize(display).map_err(no_context)?;
        egl.bind_api(egl::OPENGL_ES_API).map_err(no_context)?;
        let config = egl
            .choose_first_config(
                display,
                &[
                    egl::RENDERABLE_TYPE,
                    egl::OPENGL_ES3_BIT,
                    egl::SURFACE_TYPE,
                    egl::PBUFFER_BIT,
                    egl::NONE,
                ],
            )
            .map_err(no_context)?
            .ok_or_else(|| GlError::NoContext("no OpenGL ES 3.0 configuration".into()))?;
        let version = [egl::CONTEXT_CLIENT_VERSION, 3];
        let noticing = [&version[..], &[RESET_STRATEGY, LOSE_CONTEXT_ON_RESET]].concat();
        let create = |attributes: &[egl::Int]| {
            let attributes = [attributes, &[egl::NONE]].concat();
            egl.create_context(display, config, None, &attributes)
        };
        let noticing = create(&noticing).ok();
        let reset_status = noticing.and_then(|_| {
            let mut names = RESET_STATUS_NAMES.iter();
            let entry = names.find_map(|name| egl.get_proc_address(name))?;
            // SAFETY: the entry point has the signature defined by its extension.
            Some(unsafe { std::mem::transmute::<extern "system" fn(), ResetStatus>(entry) })
        });
        if reset_status.is_none() {
            log::debug!("cubecl-webgl: the driver does not say when it resets the device");
        }
        let context = noticing.map_or_else(|| create(&version), Ok);
        let mut opened = Self {
            context: context.map_err(no_context)?,
            egl,
            display,
            surface: None,
            is_software: false,
            reset_status,
            is_reset: AtomicBool::new(false),
        };
        if opened.make_current().is_err() {
            opened.surface = Some(
                opened
                    .egl
                    .create_pbuffer_surface(
                        display,
                        config,
                        &[egl::WIDTH, 1, egl::HEIGHT, 1, egl::NONE],
                    )
                    .map_err(no_context)?,
            );
            opened.make_current()?;
        }
        // SAFETY: the entry points come from the context that was just made current.
        let gl = unsafe {
            glow::Context::from_loader_function(|name| {
                opened
                    .egl
                    .get_proc_address(name)
                    .map_or(std::ptr::null(), |entry| entry as *const _)
            })
        };
        opened.is_software = is_software(&gl);
        Ok((opened, gl))
    }

    fn make_current(&self) -> Result<(), GlError> {
        self.egl
            .make_current(self.display, self.surface, self.surface, Some(self.context))
            .map_err(no_context)
    }
}

impl Drop for NativeDisplay {
    fn drop(&mut self) {
        // All contexts on a device share its display, so the display is not terminated.
        if let Err(error) = self.egl.destroy_context(self.display, self.context) {
            log::warn!("cubecl-webgl: the context could not be destroyed: {error}");
        }
        if let Some(surface) = self.surface.take() {
            let _ = self.egl.destroy_surface(self.display, surface);
        }
    }
}

/// A display that EGL may be able to open.
struct Candidate {
    platform: egl::Enum,
    native: egl::NativeDisplayType,
}

/// The platform without a window system, for drivers that don't list devices.
const SURFACELESS: Candidate = Candidate {
    platform: PLATFORM_SURFACELESS,
    native: egl::DEFAULT_DISPLAY,
};

/// Returns all devices listed by EGL.
fn devices(egl: &Egl) -> Vec<Candidate> {
    let mut native = [std::ptr::null_mut(); MAX_DEVICE_COUNT];
    let mut count = 0;
    if let Some(query) = egl.get_proc_address("eglQueryDevicesEXT") {
        // SAFETY: the entry point has the signature defined by `EGL_EXT_device_enumeration`, and
        // `native` has room for the number of devices passed to it.
        unsafe {
            let query: QueryDevices = std::mem::transmute(query);
            query(
                MAX_DEVICE_COUNT as egl::Int,
                native.as_mut_ptr(),
                &mut count,
            );
        }
    }
    native[..count.max(0) as usize]
        .iter()
        .map(|native| Candidate {
            platform: PLATFORM_DEVICE,
            native: *native,
        })
        .collect()
}

/// Returns the devices listed by EGL, or the surfaceless platform if there are none.
fn candidates(egl: &Egl) -> Vec<Candidate> {
    let mut listed = devices(egl);
    if listed.is_empty() {
        listed.push(SURFACELESS);
    }
    listed
}

/// Returns the positions in [`candidates`] of the devices that support OpenGL ES 3.0, GPUs first.
///
/// This opens every candidate, once per process, because it can take a driver a second and can
/// block while another thread is using the device. It runs on a separate thread, since the caller's
/// thread may have a current context.
fn places() -> &'static [usize] {
    static PLACES: OnceLock<Vec<usize>> = OnceLock::new();
    PLACES.get_or_init(|| {
        let looked = std::thread::spawn(|| opened_places().unwrap_or_default()).join();
        looked.unwrap_or_default()
    })
}

fn opened_places() -> Result<Vec<usize>, GlError> {
    // SAFETY: same as in `NativeDisplay::open`.
    let probe = unsafe { Egl::load_required() }.map_err(no_context)?;
    let listed = candidates(&probe).into_iter().enumerate();
    let opened = listed.filter_map(|(place, candidate)| {
        let (display, _) = NativeDisplay::open_candidate(candidate)
            .inspect_err(|error| log::debug!("cubecl-webgl: skipped an EGL device: {error}"))
            .ok()?;
        Some((display.is_software, place))
    });
    let mut opened: Vec<_> = opened.collect();
    opened.sort();
    Ok(opened.into_iter().map(|(_, place)| place).collect())
}

/// Returns whether `gl` renders on the CPU. Its context must be current.
fn is_software(gl: &glow::Context) -> bool {
    use glow::HasContext;
    // SAFETY: the context was just made current on this thread.
    let name = unsafe { gl.get_parameter_string(glow::RENDERER) };
    Renderer::from_gl_name(&name).is_on_cpu
}

fn no_context(error: impl core::fmt::Display) -> GlError {
    GlError::NoContext(error.to_string())
}
