//! Tests of the runtime selection on the devices of this machine. `browser/choose.mjs` covers
//! browsers.

use cubecl_core::{self as cubecl, prelude::*};
use cubecl_environment::future::block_on;

use crate::{ChosenClient, ClientRequest, NoClient, RuntimeKind, RuntimeRefusal};

#[cube(launch)]
fn triple(input: &[u32], output: &mut [u32]) {
    output[ABSOLUTE_POS] = input[ABSOLUTE_POS] * 3;
}

fn opened(request: ClientRequest) -> Result<ChosenClient, NoClient> {
    block_on(ChosenClient::open(request))
}

fn web_gl() -> ClientRequest {
    ClientRequest {
        runtime: Some(RuntimeKind::WebGl),
        ..Default::default()
    }
}

/// Runs `triple` on 1, 2, 3 and 4 and returns the output.
fn tripled(chosen: &ChosenClient) -> Vec<u32> {
    let client = chosen.client();
    let input = client.create_from_slice(u32::as_bytes(&[1, 2, 3, 4]));
    let output = client.empty(16);
    triple::launch(
        client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(4),
        // SAFETY: both buffers hold four words.
        unsafe { BufferArg::from_raw_parts(input, 4) },
        unsafe { BufferArg::from_raw_parts(output.clone(), 4) },
    );
    let bytes = client.read_one(output).expect("the kernel should run");
    u32::from_bytes(&bytes).to_vec()
}

#[cfg(not(feature = "webgpu"))]
#[test]
fn without_webgpu_built_in_webgl2_is_chosen() {
    let chosen = opened(ClientRequest::default()).expect("WebGL2 should work");
    assert_eq!(chosen.runtime(), RuntimeKind::WebGl);
    assert_eq!(chosen.refusal(), Some(&RuntimeRefusal::NotBuilt));
    assert_eq!(tripled(&chosen), [3, 6, 9, 12]);
}

#[cfg(not(feature = "webgpu"))]
#[test]
fn a_runtime_that_is_named_has_no_other_in_its_place() {
    let request = ClientRequest {
        runtime: Some(RuntimeKind::WebGpu),
        ..Default::default()
    };
    let refused = opened(request).expect_err("it is not built in");
    let expected = vec![(RuntimeKind::WebGpu, RuntimeRefusal::NotBuilt)];
    assert_eq!(refused.refusals, expected);
}

/// All uses of WebGPU are in one test, because a process can only open it once.
#[cfg(feature = "webgpu")]
#[test]
fn webgpu_is_opened_once_and_webgl2_after_that() {
    let first = opened(ClientRequest {
        runtime: Some(RuntimeKind::WebGpu),
        ..Default::default()
    });
    let first = first.expect("WebGPU should work");
    assert_eq!(first.runtime(), RuntimeKind::WebGpu);
    assert_eq!(tripled(&first), [3, 6, 9, 12]);
    let second = opened(ClientRequest::default()).expect("WebGL2 should work");
    assert_eq!(second.runtime(), RuntimeKind::WebGl);
    let refusal = second.refusal();
    assert!(
        matches!(refusal, Some(RuntimeRefusal::NoDevice(_))),
        "{refusal:?}"
    );
    assert_eq!(tripled(&second), [3, 6, 9, 12]);
    assert_eq!(tripled(&first), [3, 6, 9, 12]);
}

#[test]
fn a_request_for_too_many_bindings_is_refused() {
    let request = ClientRequest {
        binding_count: 1000,
        ..web_gl()
    };
    let refused = opened(request).expect_err("no device binds as many");
    let [(_, refusal)] = refused.refusals.as_slice() else {
        panic!("only one runtime should be tried: {refused}");
    };
    assert!(
        matches!(refusal, RuntimeRefusal::TooFewBindings { needed: 1000, .. }),
        "{refusal}"
    );
}

#[test]
fn a_runtime_the_applications_trial_refuses_is_not_taken() {
    let trial = async |_: Client| Err("too slow".to_string());
    let refused = block_on(ChosenClient::open_tried(web_gl(), trial));
    let refused = refused.expect_err("the only runtime was refused");
    let refusal = RuntimeRefusal::OwnTrialFailed("too slow".into());
    assert_eq!(refused.refusals, [(RuntimeKind::WebGl, refusal)]);
}

#[test]
fn a_request_for_too_large_a_buffer_is_refused() {
    let request = ClientRequest {
        buffer_bytes: 1 << 50,
        ..web_gl()
    };
    let refused = opened(request).expect_err("no buffer is as large");
    let expected = "a buffer holds";
    assert!(refused.to_string().contains(expected), "{refused}");
}
