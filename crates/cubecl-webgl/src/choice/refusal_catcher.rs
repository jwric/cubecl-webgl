//! Catches validation errors that a browser reports for a WebGPU device.

use cubecl_wgpu::wgpu;

use super::RuntimeRefusal;

/// Runs work on a device and catches the errors the browser reports for it.
///
/// In a browser, CubeCL can't wait for the result of shader and pipeline validation. If validation
/// fails, wgpu reports an uncaught error, and CubeCL panics.
///
/// # Assumptions
///
/// - Nothing else uses the device at the same time.
pub struct RefusalCatcher<'a> {
    device: &'a wgpu::Device,
}

impl<'a> RefusalCatcher<'a> {
    pub fn new(device: &'a wgpu::Device) -> Self {
        Self { device }
    }

    /// Runs `work`, which uses the device.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeRefusal::TrialFailed`] if the browser reported an error, and otherwise the
    /// error of `work`. [`RuntimeRefusal::Lost`] takes precedence over both.
    pub async fn catch(
        &self,
        work: impl Future<Output = Result<(), RuntimeRefusal>>,
    ) -> Result<(), RuntimeRefusal> {
        let invalid = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let internal = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
        let worked = work.await;
        let (internal, invalid) = (internal.pop(), invalid.pop());
        match (worked, invalid.await.or(internal.await)) {
            (Err(RuntimeRefusal::Lost(reason)), _) => Err(RuntimeRefusal::Lost(reason)),
            (_, Some(refused)) => Err(refused.into()),
            (worked, None) => worked,
        }
    }
}
