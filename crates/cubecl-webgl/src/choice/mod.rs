//! Runtime selection: WebGPU where it works, WebGL2 otherwise.

mod candidate;
mod chosen_client;
mod client_chooser;
mod client_request;
#[cfg(all(feature = "webgpu", target_family = "wasm"))]
mod refusal_catcher;
mod runtime_kind;
mod runtime_refusal;
mod time_limiter;
mod trial_runner;
mod web_gl_opener;
#[cfg(feature = "webgpu")]
mod web_gpu_opener;

pub use candidate::ChosenDevice;
pub use chosen_client::ChosenClient;
pub use client_request::ClientRequest;
pub use runtime_kind::RuntimeKind;
pub use runtime_refusal::{NoClient, RuntimeRefusal};
