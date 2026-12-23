//! Settings read from the environment.

/// Returns the value of the environment variable `name`.
#[cfg(not(target_family = "wasm"))]
pub fn setting(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// Returns the string in the global variable `name` of the page or worker.
#[cfg(target_family = "wasm")]
pub fn setting(name: &str) -> Option<String> {
    let value = js_sys::Reflect::get(&js_sys::global(), &name.into()).ok()?;
    value.as_string()
}
