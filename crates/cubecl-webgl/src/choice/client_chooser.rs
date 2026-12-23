//! Chooses between the runtimes.

use cubecl_core::client::Client;

use super::{
    ChosenDevice, ClientRequest, NoClient, RuntimeKind, RuntimeRefusal, candidate::Candidate,
    time_limiter::TimeLimiter, trial_runner::TrialRunner, web_gl_opener::WebGlOpener,
};

/// The chosen runtime, and why the other one was rejected.
#[derive(Clone)]
pub struct Choice {
    pub candidate: Candidate,
    /// `None` if the other runtime wasn't tried.
    pub other: Option<RuntimeRefusal>,
}

/// Chooses the runtime for an application.
///
/// # Guarantees
///
/// - The chosen runtime meets the limits in the request, ran the test kernel correctly and passed
///   the application's trial.
/// - A GPU is preferred over the CPU, and then WebGPU over WebGL2.
/// - Devices that are not chosen are released.
pub struct ClientChooser<T> {
    request: ClientRequest,
    /// The application's trial.
    trial: T,
}

impl<T: AsyncFn(Client) -> Result<(), String>> ClientChooser<T> {
    pub fn new(request: ClientRequest, trial: T) -> Self {
        Self { request, trial }
    }

    /// Tries the runtimes allowed by the request and returns the best one.
    ///
    /// # Errors
    ///
    /// Returns the reason for each runtime if none works.
    pub async fn choose(&self) -> Result<Choice, NoClient> {
        match self.request.runtime {
            Some(runtime) => self.choose_named(runtime).await,
            None => self.choose_any().await,
        }
    }
}

impl<T: AsyncFn(Client) -> Result<(), String>> ClientChooser<T> {
    async fn choose_named(&self, runtime: RuntimeKind) -> Result<Choice, NoClient> {
        match self.proven(runtime).await {
            Ok(candidate) => Ok(Choice {
                candidate,
                other: None,
            }),
            Err(refusal) => Err(NoClient {
                refusals: vec![(runtime, refusal)],
            }),
        }
    }

    async fn choose_any(&self) -> Result<Choice, NoClient> {
        let web_gpu = self.proven(RuntimeKind::WebGpu).await;
        let web_gpu = match web_gpu {
            Ok(candidate) if !candidate.renderer.is_on_cpu => {
                return Ok(Choice {
                    candidate,
                    other: None,
                });
            }
            other => other,
        };
        match (web_gpu, self.proven(RuntimeKind::WebGl).await) {
            (Ok(web_gpu), Ok(web_gl)) => Ok(faster(web_gpu, web_gl)),
            (Ok(candidate), Err(refusal)) | (Err(refusal), Ok(candidate)) => Ok(Choice {
                candidate,
                other: Some(refusal),
            }),
            (Err(web_gpu), Err(web_gl)) => Err(NoClient {
                refusals: vec![(RuntimeKind::WebGpu, web_gpu), (RuntimeKind::WebGl, web_gl)],
            }),
        }
    }

    /// Opens `runtime` and tests it, all within the time limit.
    async fn proven(&self, runtime: RuntimeKind) -> Result<Candidate, RuntimeRefusal> {
        let limiter = TimeLimiter::new(self.request.time_limit);
        let late = || RuntimeRefusal::TimedOut(self.request.time_limit);
        let opened = limiter.limit(opened(runtime)).await;
        let candidate = opened.unwrap_or_else(|| Err(late()))?;
        let proven = limiter.limit(self.prove(&candidate)).await;
        match proven.unwrap_or_else(|| Err(late())) {
            Ok(()) => Ok(candidate),
            Err(refusal) => {
                candidate.give_up();
                Err(refusal)
            }
        }
    }

    /// Checks that `candidate` meets the limits in the request and runs kernels correctly.
    async fn prove(&self, candidate: &Candidate) -> Result<(), RuntimeRefusal> {
        candidate.ensure_room(&self.request)?;
        let trial = async {
            TrialRunner::new().run(&candidate.client).await?;
            let own = (self.trial)(candidate.client.clone()).await;
            own.map_err(RuntimeRefusal::OwnTrialFailed)
        };
        match &candidate.device {
            #[cfg(all(feature = "webgpu", target_family = "wasm"))]
            ChosenDevice::WebGpu { setup, .. } => {
                let catcher = super::refusal_catcher::RefusalCatcher::new(&setup.device);
                catcher.catch(trial).await
            }
            #[cfg(all(feature = "webgpu", not(target_family = "wasm")))]
            ChosenDevice::WebGpu { .. } => trial.await,
            ChosenDevice::WebGl(_) => trial.await,
        }
    }
}

async fn opened(runtime: RuntimeKind) -> Result<Candidate, RuntimeRefusal> {
    match runtime {
        #[cfg(feature = "webgpu")]
        RuntimeKind::WebGpu => super::web_gpu_opener::WebGpuOpener.open().await,
        #[cfg(not(feature = "webgpu"))]
        RuntimeKind::WebGpu => Err(RuntimeRefusal::NotBuilt),
        RuntimeKind::WebGl => WebGlOpener.open(),
    }
}

/// Chooses between two working runtimes when WebGPU runs on the CPU. WebGL2 wins if it runs on a
/// GPU.
fn faster(web_gpu: Candidate, web_gl: Candidate) -> Choice {
    let (candidate, other) = match web_gl.renderer.is_on_cpu {
        true => (web_gpu, web_gl),
        false => (web_gl, web_gpu),
    };
    let refusal = RuntimeRefusal::OnCpu {
        renderer: other.renderer.name.clone(),
    };
    other.give_up();
    Choice {
        candidate,
        other: Some(refusal),
    }
}
