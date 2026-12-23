//! Records the results of integer operations for the host.

use cubecl_ir::{interfaces::TypedExt, prelude::*};

use crate::{
    compiler::glsl_writer::GlslWriter,
    host::{HostNode, IntRange, NodeId},
};

/// Returns the range of the type of `value` if it is a scalar 32-bit integer.
pub fn int_range(ctx: &Context, value: Value) -> Option<IntRange> {
    let ty = value.get_type(ctx);
    is_word(ctx, ty).then(|| match ty.is_signed_int(ctx) {
        true => IntRange::I32,
        false => IntRange::U32,
    })
}

/// Returns whether `ty` is a scalar 32-bit integer.
pub fn is_word(ctx: &Context, ty: TypeHandle) -> bool {
    ty.is_index(ctx) || ty.is_int_of_width(ctx, 32)
}

/// Records the integer `result` as `node`, applied to the expressions of `operands`. Results of
/// other types are ignored.
pub fn record<const N: usize>(
    writer: &mut GlslWriter,
    ctx: &Context,
    result: Value,
    operands: [Value; N],
    node: impl FnOnce([NodeId; N]) -> HostNode,
) {
    let Some(range) = int_range(ctx, result) else {
        return;
    };
    let recorder = writer.recorder_mut();
    let operands = operands.map(|operand| {
        let range = int_range(ctx, operand).unwrap_or(IntRange::I32);
        recorder.record_use(operand, range)
    });
    recorder.record(result, node(operands), range);
}

/// Records `result` as `input` clamped between `min` and `max`.
pub fn record_clamp(
    writer: &mut GlslWriter,
    ctx: &Context,
    result: Value,
    [input, min, max]: [Value; 3],
) {
    let Some(range) = int_range(ctx, result) else {
        return;
    };
    let recorder = writer.recorder_mut();
    let raised = HostNode::Max(
        recorder.record_use(input, range),
        recorder.record_use(min, range),
    );
    let raised = recorder.record_expr(raised, range);
    let node = HostNode::Min(raised, recorder.record_use(max, range));
    recorder.record(result, node, range);
}
