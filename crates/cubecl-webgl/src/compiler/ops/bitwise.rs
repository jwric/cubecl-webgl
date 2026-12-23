//! Bitwise operations.

use cubecl_ir::{dialect::bitwise::*, prelude::*};

use super::{
    host::record,
    macros::{glsl_expr, glsl_infix, glsl_op},
    math::write_lanes,
};
use crate::{
    compiler::glsl_writer::{Flow, GlslWriter},
    host::{HostNode, NodeId},
};

glsl_infix!(BitwiseOrOp => "|");
glsl_infix!(BitwiseXorOp => "^");
glsl_expr!(BitwiseNotOp; |op, ctx, writer| format!("~{}", writer.write_name(ctx, op.input(ctx))));

glsl_op!(BitwiseAndOp; |op, ctx, writer| {
    let operands = [op.lhs(ctx), op.rhs(ctx)];
    let [lhs, rhs] = operands.map(|value| writer.write_name(ctx, value));
    let result = op.get_result(ctx);
    writer.write_value(ctx, result, &format!("{lhs} & {rhs}"));
    record(writer, ctx, result, operands, |[a, b]| HostNode::And(a, b));
    Flow::Falls
});

glsl_op!(ShiftLeftOp; |op, ctx, writer| {
    write_shift(ctx, writer, op.get_operation(), "<<", HostNode::ShiftLeft)
});
glsl_op!(ShiftRightOp; |op, ctx, writer| {
    write_shift(ctx, writer, op.get_operation(), ">>", HostNode::ShiftRight)
});

glsl_expr!(CountOnesOp; |op, ctx, writer| {
    write_counted(ctx, writer, op.get_operation(), "count_ones")
});
glsl_expr!(LeadingZerosBitsOp; |op, ctx, writer| {
    write_counted(ctx, writer, op.get_operation(), "leading_zeros")
});
glsl_expr!(TrailingZerosBitsOp; |op, ctx, writer| {
    write_counted(ctx, writer, op.get_operation(), "trailing_zeros")
});
glsl_expr!(FindFirstSetOp; |op, ctx, writer| {
    write_counted(ctx, writer, op.get_operation(), "find_first_set")
});
glsl_expr!(ReverseBitsOp; |op, ctx, writer| {
    let ty = writer.write_type(ctx, op.get_result(ctx).get_type(ctx));
    let scalar = ty.scalar().map_or("uint", |scalar| scalar.as_glsl());
    write_lanes(ctx, writer, op.get_operation(), |lane| {
        format!("{scalar}(reverse_bits(uint({})))", lane[0])
    })
});

/// Writes a shift that uses the low five bits of the count, because larger counts are undefined.
fn write_shift(
    ctx: &Context,
    writer: &mut GlslWriter,
    op: Ptr<Operation>,
    symbol: &str,
    node: impl FnOnce(NodeId, NodeId) -> HostNode,
) -> Flow {
    let operands = [op.operand(ctx, 0), op.operand(ctx, 1)];
    let expr = write_lanes(ctx, writer, op, |lane| {
        format!("{} {symbol} (uint({}) & 31u)", lane[0], lane[1])
    });
    let result = op.result(ctx);
    writer.write_value(ctx, result, &expr);
    record(writer, ctx, result, operands, |[a, b]| node(a, b));
    Flow::Falls
}

/// Returns the result of `op`, which applies the bit-counting helper `name` to each lane.
fn write_counted(ctx: &Context, writer: &mut GlslWriter, op: Ptr<Operation>, name: &str) -> String {
    let ty = writer.write_type(ctx, op.result(ctx).get_type(ctx));
    let scalar = ty.scalar().map_or("uint", |scalar| scalar.as_glsl());
    write_lanes(ctx, writer, op, |lane| {
        format!("{scalar}({name}(uint({})))", lane[0])
    })
}
