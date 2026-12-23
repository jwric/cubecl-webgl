//! Comparisons.

use cubecl_ir::{dialect::cmp::*, prelude::*};

use super::{
    host::{record, record_clamp},
    macros::{glsl_call, glsl_expr, glsl_op},
    math::write_lanes,
};
use crate::{
    compiler::glsl_writer::{Flow, GlslWriter},
    host::{HostNode, NodeId},
};

glsl_call!(FMinOp => "min", FMaxOp => "max", FClampOp => "clamp");

glsl_op!(SMinOp, UMinOp; |op, ctx, writer| {
    write_bound(ctx, writer, op.get_operation(), "min", HostNode::Min)
});
glsl_op!(SMaxOp, UMaxOp; |op, ctx, writer| {
    write_bound(ctx, writer, op.get_operation(), "max", HostNode::Max)
});
glsl_op!(SClampOp, UClampOp; |op, ctx, writer| {
    let operands = [op.input(ctx), op.min(ctx), op.max(ctx)];
    let [input, min, max] = operands.map(|value| writer.write_name(ctx, value));
    let result = op.get_result(ctx);
    // `clamp` is undefined if `min` is greater than `max`.
    writer.write_value(ctx, result, &format!("min(max({input}, {min}), {max})"));
    record_clamp(writer, ctx, result, operands);
    Flow::Falls
});

/// Implements each listed comparison by applying `$symbol` to each lane.
macro_rules! glsl_comparison {
    ($($ty:ty),* => $symbol:literal) => {$(
        glsl_expr!($ty; |op, ctx, writer| {
            write_lanes(ctx, writer, op.get_operation(), |lane| {
                format!("{} {} {}", lane[0], $symbol, lane[1])
            })
        });
    )*};
}

glsl_comparison!(SLessThanOp, ULessThanOp, FLessThanOp => "<");
glsl_comparison!(SLessThanOrEqualOp, ULessThanOrEqualOp, FLessThanOrEqualOp => "<=");
glsl_comparison!(SGreaterThanOp, UGreaterThanOp, FGreaterThanOp => ">");
glsl_comparison!(SGreaterThanOrEqualOp, UGreaterThanOrEqualOp, FGreaterThanOrEqualOp => ">=");
glsl_comparison!(IEqualOp, FEqualOp, BoolEqualOp => "==");
glsl_comparison!(INotEqualOp, FNotEqualOp, BoolNotEqualOp => "!=");

/// Writes the integer operation `op` as a call to `name`, and records it as `node`.
fn write_bound(
    ctx: &Context,
    writer: &mut GlslWriter,
    op: Ptr<Operation>,
    name: &str,
    node: impl FnOnce(NodeId, NodeId) -> HostNode,
) -> Flow {
    let operands = [op.operand(ctx, 0), op.operand(ctx, 1)];
    let [lhs, rhs] = operands.map(|value| writer.write_name(ctx, value));
    let result = op.result(ctx);
    writer.write_value(ctx, result, &format!("{name}({lhs}, {rhs})"));
    record(writer, ctx, result, operands, |[a, b]| node(a, b));
    Flow::Falls
}
