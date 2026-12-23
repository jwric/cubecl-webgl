//! Arithmetic.

use cubecl_core::frontend::polyfills::SimplePowOp;
use cubecl_ir::{
    attributes::ZeroAttr,
    dialect::{math::*, vector::VectorBroadcastOp},
    prelude::*,
    settings::FloatContraction,
};
use pliron::{attribute::Attribute, builtin::ops::ConstantOp};

use super::{
    host::record,
    literal::{Literal, literal},
    macros::{glsl_call, glsl_expr, glsl_op, lane_by_lane},
};
use crate::{
    compiler::glsl_writer::{Flow, GlslWriter},
    host::{HostNode, NodeId},
};

/// Implements a float operation as an expression of its two operands.
macro_rules! glsl_float {
    ($ty:ty; $write:expr) => {
        glsl_expr!($ty; |op, ctx, writer| {
            let [lhs, rhs] = [op.lhs(ctx), op.rhs(ctx)];
            let [lhs, rhs] = [lhs, rhs].map(|value| write_operand(ctx, writer, value));
            let write: fn(String, String) -> String = $write;
            write(lhs, rhs)
        });
    };
}

/// Bits of positive infinity.
const INFINITY_BITS: &str = "0x7f800000u";

glsl_call!(
    SAbsOp => "abs",
    FAbsOp => "abs",
    ExpOp => "exp",
    Exp2Op => "exp2",
    LogOp => "log",
    SinOp => "sin",
    CosOp => "cos",
    TanOp => "tan",
    SinhOp => "sinh",
    CoshOp => "cosh",
    ArcSinOp => "asin",
    ArcCosOp => "acos",
    ArcTanOp => "atan",
    ArcTan2Op => "atan",
    ArcSinhOp => "asinh",
    ArcCoshOp => "acosh",
    ArcTanhOp => "atanh",
    DegreesOp => "degrees",
    RadiansOp => "radians",
    RoundOp => "roundEven",
    FloorOp => "floor",
    CeilOp => "ceil",
    TruncOp => "trunc",
    SqrtOp => "sqrt",
    RsqrtOp => "inversesqrt",
    SimplePowOp => "pow",
    SNegOp => "-",
    FNegOp => "-",
);

glsl_float!(FAddOp; |a, b| format!("{a} + {b}"));
glsl_float!(FDivOp; |a, b| format!("{a} / {b}"));
glsl_float!(FRemOp; |a, b| format!("{a} - {b} * trunc({a} / {b})"));
glsl_expr!(FMulOp; |op, ctx, writer| {
    let [a, b] = [op.lhs(ctx), op.rhs(ctx)].map(|value| write_operand(ctx, writer, value));
    match ctx.float_contraction() {
        FloatContraction::Off => format!("own_rounding({a} * {b})"),
        _ => format!("{a} * {b}"),
    }
});
glsl_expr!(FSubOp; |op, ctx, writer| {
    let [a, b] = [op.lhs(ctx), op.rhs(ctx)].map(|value| write_operand(ctx, writer, value));
    match op.lhs(ctx) == op.rhs(ctx) {
        true => write_lanes(ctx, writer, op.get_operation(), |lane| {
            format!("self_difference({})", lane[0])
        }),
        false => format!("{a} - {b}"),
    }
});

glsl_op!(IAddOp; |op, ctx, writer| {
    write_int(ctx, writer, op.get_operation(), "+", HostNode::Add)
});
glsl_op!(ISubOp; |op, ctx, writer| {
    write_int(ctx, writer, op.get_operation(), "-", HostNode::Sub)
});
glsl_op!(IMulOp; |op, ctx, writer| {
    write_int(ctx, writer, op.get_operation(), "*", HostNode::Mul)
});
glsl_op!(SDivOp, UDivOp; |op, ctx, writer| {
    let write = |a: &str, b: &str| format!("{a} / {b}");
    write_division(ctx, writer, op.get_operation(), write, HostNode::Div)
});
glsl_op!(URemOp; |op, ctx, writer| {
    let write = |a: &str, b: &str| format!("{a} % {b}");
    write_division(ctx, writer, op.get_operation(), write, HostNode::Rem)
});
glsl_op!(SRemOp; |op, ctx, writer| {
    // `%` is undefined if either operand is negative.
    let write = |a: &str, b: &str| format!("{a} - {b} * ({a} / {b})");
    write_division(ctx, writer, op.get_operation(), write, HostNode::Rem)
});

glsl_expr!(RecipOp; |op, ctx, writer| format!("1.0 / {}", writer.write_name(ctx, op.input(ctx))));
glsl_expr!(FmaOp; |op, ctx, writer| {
    let [a, b, c] = [op.a(ctx), op.b(ctx), op.c(ctx)].map(|value| writer.write_name(ctx, value));
    // With two products, the driver may fuse either one, and its choice can vary with the vector
    // size.
    match is_product(ctx, op.c(ctx)) {
        true => format!("{a} * {b} + own_rounding({c})"),
        false => format!("{a} * {b} + {c}"),
    }
});

glsl_expr!(TanhOp; |op, ctx, writer| {
    write_lane_call(ctx, writer, op.get_operation(), "safe_tanh")
});
glsl_expr!(LdexpOp; |op, ctx, writer| {
    write_lane_call(ctx, writer, op.get_operation(), "ldexp_bits")
});

glsl_expr!(IsNanOp; |op, ctx, writer| {
    // Comparisons may treat a NaN as a number, so test the bits.
    write_lanes(ctx, writer, op.get_operation(), |lane| {
        format!("(floatBitsToUint({}) & 0x7fffffffu) > {INFINITY_BITS}", lane[0])
    })
});
glsl_expr!(IsInfOp; |op, ctx, writer| {
    write_lanes(ctx, writer, op.get_operation(), |lane| {
        format!("(floatBitsToUint({}) & 0x7fffffffu) == {INFINITY_BITS}", lane[0])
    })
});

/// Writes the integer operation `op` with `write` and records it as `node`.
///
/// Apple's compiler computes too large a quotient if the dividend is a constant just below 2^32, so
/// `hidden_integer` keeps it from seeing the constant. A constant divisor doesn't need this,
/// because CubeCL has already folded divisions of two constants.
fn write_division(
    ctx: &Context,
    writer: &mut GlslWriter,
    op: Ptr<Operation>,
    write: impl FnOnce(&str, &str) -> String,
    node: impl FnOnce(NodeId, NodeId) -> HostNode,
) -> Flow {
    let operands = [op.operand(ctx, 0), op.operand(ctx, 1)];
    let [number, divisor] = operands.map(|value| writer.write_name(ctx, value));
    let number = match is_constant(ctx, operands[1]) {
        true => number,
        false => format!("hidden_integer({number})"),
    };
    let result = op.result(ctx);
    writer.write_value(ctx, result, &write(&number, &divisor));
    record(writer, ctx, result, operands, |[a, b]| node(a, b));
    Flow::Falls
}

/// Returns whether all lanes of `value` are the same constant.
fn is_constant(ctx: &Context, value: Value) -> bool {
    let Some(op) = value.defining_op() else {
        return false;
    };
    match op.as_op::<VectorBroadcastOp>(ctx) {
        Some(broadcast) => is_constant(ctx, broadcast.input(ctx)),
        None => op.is_op::<ConstantOp>(ctx),
    }
}

/// Returns whether `value` is a product or a negated product.
fn is_product(ctx: &Context, value: Value) -> bool {
    let Some(op) = value.defining_op() else {
        return false;
    };
    match op.as_op::<FNegOp>(ctx) {
        Some(negated) => is_product(ctx, negated.input(ctx)),
        None => op.is_op::<FMulOp>(ctx),
    }
}

/// Returns the name of the float `value`, or an expression that hides it from the optimizer if it
/// is a constant zero.
///
/// GLSL lets a driver fold `0.0 * x` to zero and `x + 0.0` to `x`, which is wrong for NaN, infinity
/// and negative zero.
fn write_operand(ctx: &Context, writer: &mut GlslWriter, value: Value) -> String {
    let name = writer.write_name(ctx, value);
    let ty = writer.write_type(ctx, value.get_type(ctx));
    match zero_bits(ctx, value) {
        Some(bits) => {
            let type_name = writer.write_type_name(&ty);
            format!("{type_name}(uintBitsToFloat({bits:#x}u | HIDDEN_ZERO))")
        }
        None => name,
    }
}

/// Returns the bits of `value` if every lane is a constant zero of the same sign.
fn zero_bits(ctx: &Context, value: Value) -> Option<u32> {
    let op = value.defining_op()?;
    if let Some(broadcast) = op.as_op::<VectorBroadcastOp>(ctx) {
        return zero_bits(ctx, broadcast.input(ctx));
    }
    let constant = op.as_op::<ConstantOp>(ctx)?.get_value(ctx);
    match literal(ctx, &*constant as &dyn Attribute) {
        Some(Literal::Float(number)) => (number == 0.0).then(|| number.to_bits()),
        Some(_) => None,
        None => (&*constant as &dyn Attribute).is::<ZeroAttr>().then_some(0),
    }
}

/// Writes the integer operation `op` as `symbol` between its operands and records it as `node`.
fn write_int(
    ctx: &Context,
    writer: &mut GlslWriter,
    op: Ptr<Operation>,
    symbol: &str,
    node: impl FnOnce(NodeId, NodeId) -> HostNode,
) -> Flow {
    let operands = [op.operand(ctx, 0), op.operand(ctx, 1)];
    let [lhs, rhs] = operands.map(|value| writer.write_name(ctx, value));
    let result = op.result(ctx);
    writer.write_value(ctx, result, &format!("{lhs} {symbol} {rhs}"));
    record(writer, ctx, result, operands, |[a, b]| node(a, b));
    Flow::Falls
}

/// Returns the result of `op`, applying `write` to each lane of its operands.
pub fn write_lanes(
    ctx: &Context,
    writer: &mut GlslWriter,
    op: Ptr<Operation>,
    write: impl Fn(&[String]) -> String,
) -> String {
    let operands = op.operands(ctx).into_iter();
    let names: Vec<_> = operands
        .map(|value| writer.write_name(ctx, value))
        .collect();
    let ty = writer.write_type(ctx, op.result(ctx).get_type(ctx));
    lane_by_lane(writer, &ty, &names, write)
}

/// Returns the result of `op`, calling the helper `name` on each lane.
pub fn write_lane_call(
    ctx: &Context,
    writer: &mut GlslWriter,
    op: Ptr<Operation>,
    name: &str,
) -> String {
    write_lanes(ctx, writer, op, |lane| {
        format!("{name}({})", lane.join(", "))
    })
}
