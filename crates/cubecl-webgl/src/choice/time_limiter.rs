//! A time limit for asynchronous work.

use core::{future::poll_fn, pin::pin, task::Poll};

use cubecl_environment::time::{Duration, Instant};

/// Limits the total time of one or more pieces of work.
///
/// # Assumptions
///
/// - The work yields regularly. Blocking calls are not interrupted.
///
/// # Guarantees
///
/// - Work that is ready when the time runs out still counts as done.
pub struct TimeLimiter {
    start: Instant,
    limit: Duration,
}

impl TimeLimiter {
    /// Creates a limiter whose time starts now.
    pub fn new(limit: Duration) -> Self {
        Self {
            start: Instant::now(),
            limit,
        }
    }

    /// Runs `work` and returns its result, or `None` if it takes longer than the time left.
    pub async fn limit<T>(&self, work: impl Future<Output = T>) -> Option<T> {
        let mut work = pin!(work);
        let mut end = pin!(passed(self.limit.saturating_sub(self.start.elapsed())));
        poll_fn(|cx| match work.as_mut().poll(cx) {
            Poll::Ready(done) => Poll::Ready(Some(done)),
            Poll::Pending => end.as_mut().poll(cx).map(|()| None),
        })
        .await
    }
}

/// Waits for `time` using a browser timer.
#[cfg(target_family = "wasm")]
async fn passed(time: Duration) {
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    extern "C" {
        /// Available in both pages and workers.
        #[wasm_bindgen(js_name = setTimeout)]
        fn set_timeout(then: &js_sys::Function, delay_ms: i32) -> i32;
    }

    let delay_ms = i32::try_from(time.as_millis()).unwrap_or(i32::MAX);
    let timer = js_sys::Promise::new(&mut |kept, _| {
        set_timeout(&kept, delay_ms);
    });
    // This promise never rejects.
    let _ = wasm_bindgen_futures::JsFuture::from(timer).await;
}

/// Waits for `time` on a new thread, which ends early if the future is dropped.
#[cfg(not(target_family = "wasm"))]
async fn passed(time: Duration) {
    let (waits, is_waited_for) = std::sync::mpsc::channel::<()>();
    let (tell, told) = cubecl_environment::future::channel::bounded(1);
    std::thread::spawn(move || {
        let _ = is_waited_for.recv_timeout(time);
        // This fails if the future was dropped.
        let _ = tell.try_send(());
    });
    let _ = told.recv().await;
    drop(waits);
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use core::future::{pending, ready};

    use cubecl_environment::future::block_on;

    use super::*;

    #[test]
    fn work_that_ends_in_time_gives_its_result() {
        let limiter = TimeLimiter::new(Duration::from_secs(60));
        let slow = passed(Duration::from_millis(5));
        assert_eq!(block_on(limiter.limit(slow)), Some(()));
    }

    #[test]
    fn work_that_never_ends_is_given_up() {
        let limiter = TimeLimiter::new(Duration::from_millis(5));
        assert_eq!(block_on(limiter.limit(pending::<()>())), None);
    }

    #[test]
    fn work_that_is_done_when_the_time_is_up_counts() {
        let limiter = TimeLimiter::new(Duration::ZERO);
        assert_eq!(block_on(limiter.limit(ready(7))), Some(7));
    }
}
