//! WebGL2 contexts in a page or worker.

use std::{cell::RefCell, collections::HashMap};

use wasm_bindgen::{JsCast, JsValue};
use web_sys::{
    HtmlCanvasElement, OffscreenCanvas, WebGl2RenderingContext, WebGlContextAttributes,
    WebGlPowerPreference,
};

use super::GlError;

const CONTEXT_KIND: &str = "webgl2";
/// Size of the hidden canvas.
const CANVAS_SIDE_PIXELS: u32 = 1;

thread_local! {
    /// Contexts that were opened or supplied but not yet used by a device, keyed by device index.
    static WAITING: RefCell<HashMap<usize, Waiting>> = RefCell::default();
    static NEXT_INDEX: RefCell<usize> = const { RefCell::new(1) };
}

/// A WebGL2 context in the current page or worker.
///
/// # Guarantees
///
/// - Device 0 uses a canvas created for it, so it works in both pages and workers.
/// - A context created here is released on drop, because browsers limit how many a page can have.
#[derive(Debug)]
pub struct WebDisplay {
    context: WebGl2RenderingContext,
    is_own: bool,
}

/// A context that no device uses yet.
struct Waiting {
    context: WebGl2RenderingContext,
    /// Whether its canvas was created here.
    is_own: bool,
}

impl WebDisplay {
    /// Takes the context stored for device `index`. Device 0 gets a new context if none is stored.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::NoContext`] if the browser can't create a context, or none is stored for
    /// `index`.
    pub fn open(index: usize) -> Result<(Self, glow::Context), GlError> {
        let kept = WAITING.with_borrow_mut(|waiting| waiting.remove(&index));
        let Waiting { context, is_own } = match (kept, index) {
            (Some(kept), _) => kept,
            (None, 0) => Waiting {
                context: new_context()?,
                is_own: true,
            },
            (None, _) => {
                let reason = format!("none was opened for device {index} in this thread");
                return Err(GlError::NoContext(reason));
            }
        };
        let gl = glow::Context::from_webgl2_context(context.clone());
        Ok((Self { context, is_own }, gl))
    }

    /// Returns the number of devices, always one because the browser picks the GPU.
    pub fn count() -> usize {
        1
    }

    /// Stores `context`, or a new one on its own canvas, for a later [`open`](Self::open). Returns
    /// the index of its device.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::NoContext`] if the browser can't create a context, and [`GlError::Lost`]
    /// if `context` is already lost.
    pub fn keep(context: Option<WebGl2RenderingContext>) -> Result<usize, GlError> {
        let is_own = context.is_none();
        let context = context.map_or_else(new_context, Ok)?;
        if context.is_context_lost() {
            return Err(GlError::Lost);
        }
        let index = NEXT_INDEX.with_borrow_mut(|next| {
            *next += 1;
            *next - 1
        });
        WAITING.with_borrow_mut(|waiting| waiting.insert(index, Waiting { context, is_own }));
        Ok(index)
    }

    /// Returns whether the browser reports the context as lost.
    pub fn is_lost(&self) -> bool {
        self.context.is_context_lost()
    }

    /// Releases the context, unless it was supplied by the caller.
    pub fn give_up(&self) {
        let extension = self.context.get_extension("WEBGL_lose_context");
        let extension = extension.ok().flatten().filter(|_| self.is_own);
        if let Some(extension) = extension {
            extension
                .unchecked_into::<web_sys::WebglLoseContext>()
                .lose_context();
        }
    }
}

impl Drop for WebDisplay {
    fn drop(&mut self) {
        self.give_up();
    }
}

/// Creates a context on a hidden canvas: an [`OffscreenCanvas`], which also works in workers, or a
/// `canvas` element if that fails.
fn new_context() -> Result<WebGl2RenderingContext, GlError> {
    let attributes = WebGlContextAttributes::new();
    attributes.set_alpha(false);
    attributes.set_antialias(false);
    attributes.set_depth(false);
    attributes.set_stencil(false);
    attributes.set_power_preference(WebGlPowerPreference::HighPerformance);
    let of_worker = OffscreenCanvas::new(CANVAS_SIDE_PIXELS, CANVAS_SIDE_PIXELS)
        .and_then(|canvas| canvas.get_context_with_context_options(CONTEXT_KIND, &attributes));
    let found = match of_worker {
        Ok(Some(context)) => Some(context),
        _ => context_of_page(&attributes),
    };
    found
        .and_then(|context| context.dyn_into().ok())
        .ok_or_else(|| GlError::NoContext("the browser gives no WebGL2 context".into()))
}

/// Creates a context on a `canvas` element. Returns `None` in a worker.
fn context_of_page(attributes: &WebGlContextAttributes) -> Option<js_sys::Object> {
    let property = |of: &JsValue, name: &str| js_sys::Reflect::get(of, &name.into()).ok();
    let document = property(&js_sys::global(), "document").filter(JsValue::is_object)?;
    let create: js_sys::Function = property(&document, "createElement")?.dyn_into().ok()?;
    let canvas = create.call1(&document, &"canvas".into()).ok()?;
    let canvas: HtmlCanvasElement = canvas.dyn_into().ok()?;
    let context = canvas.get_context_with_context_options(CONTEXT_KIND, attributes);
    context.ok().flatten()
}
