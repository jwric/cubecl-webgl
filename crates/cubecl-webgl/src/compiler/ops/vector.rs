//! Vectors.

use cubecl_ir::{dialect::vector::*, prelude::*};
use itertools::Itertools;

use super::macros::{glsl_call, glsl_expr, glsl_op, lane_of};
use crate::compiler::{
    glsl_type::GlslType,
    glsl_writer::{Flow, GlslWriter, constant_index},
};

glsl_call!(MagnitudeOp => "length", NormalizeOp => "normalize", FDotOp => "dot");

glsl_expr!(SDotOp, UDotOp; |op, ctx, writer| {
    // GLSL's `dot` only takes floats.
    let lanes = writer.write_type(ctx, op.lhs(ctx).get_type(ctx)).lanes();
    let (lhs, rhs) = (writer.write_name(ctx, op.lhs(ctx)), writer.write_name(ctx, op.rhs(ctx)));
    let product = |lane| format!("{} * {}", lane_of(&lhs, lane, lanes), lane_of(&rhs, lane, lanes));
    (0..lanes).map(product).join(" + ")
});

glsl_expr!(ISumOp, FSumOp; |op, ctx, writer| {
    let lanes = writer.write_type(ctx, op.input(ctx).get_type(ctx)).lanes();
    let input = writer.write_name(ctx, op.input(ctx));
    (0..lanes).map(|lane| lane_of(&input, lane, lanes)).join(" + ")
});

glsl_op!(CompositeConstructOp; |op, ctx, writer| {
    let values = op.values(ctx).into_iter();
    let values: Vec<_> = values.map(|value| writer.write_name(ctx, value)).collect();
    write_parts(ctx, writer, op.get_result(ctx), &values);
    Flow::Falls
});

glsl_expr!(VectorBroadcastOp; |op, ctx, writer| {
    let ty = writer.write_type(ctx, op.get_result(ctx).get_type(ctx));
    format!("{}({})", writer.write_type_name(&ty), writer.write_name(ctx, op.input(ctx)))
});

glsl_op!(CompositeInsertOp; |op, ctx, writer| {
    let (composite, value) = (op.composite(ctx), writer.write_name(ctx, op.value(ctx)));
    let composite = writer.write_name(ctx, composite);
    writer.write_value(ctx, op.get_result(ctx), &composite);
    let ty = writer.write_type(ctx, op.get_result(ctx).get_type(ctx));
    let name = writer.write_name(ctx, op.get_result(ctx));
    writer.write_line(format!("{} = {value};", part_of(&name, &ty, op.index(ctx).0)));
    Flow::Falls
});

glsl_expr!(CompositeExtractOp; |op, ctx, writer| {
    let ty = writer.write_type(ctx, op.composite(ctx).get_type(ctx));
    let composite = writer.write_name(ctx, op.composite(ctx));
    part_of(&composite, &ty, op.index(ctx).0)
});

glsl_op!(VectorInsertDynamicOp; |op, ctx, writer| {
    let vector = writer.write_name(ctx, op.vector(ctx));
    let value = writer.write_name(ctx, op.value(ctx));
    let result = op.get_result(ctx);
    writer.write_value(ctx, result, &vector);
    let lane = write_lane(ctx, writer, (result, op.index(ctx)));
    writer.write_line(format!("{lane} = {value};"));
    Flow::Falls
});

glsl_expr!(VectorExtractDynamicOp; |op, ctx, writer| {
    write_lane(ctx, writer, (op.vector(ctx), op.index(ctx)))
});

/// Writes `result` as a composite of `values`.
fn write_parts(ctx: &Context, writer: &mut GlslWriter, result: Value, values: &[String]) {
    let ty = writer.write_type(ctx, result.get_type(ctx));
    let type_name = writer.write_type_name(&ty);
    if let GlslType::Scalar(_) | GlslType::Vector(..) = ty {
        return writer.write_value(ctx, result, &format!("{type_name}({})", values.join(", ")));
    }
    let name = writer.write_variable(result, &type_name);
    for (index, value) in values.iter().enumerate() {
        writer.write_line(format!("{} = {value};", part_of(&name, &ty, index)));
    }
}

/// Returns the expression for lane `index` of `vector`, with the index clamped to the last lane.
fn write_lane(ctx: &Context, writer: &mut GlslWriter, (vector, index): (Value, Value)) -> String {
    let lanes = writer.write_type(ctx, vector.get_type(ctx)).lanes();
    let vector = writer.write_name(ctx, vector);
    let name = writer.write_name(ctx, index);
    match constant_index(ctx, index) {
        Some(lane) if lane < lanes => lane_of(&vector, lane, lanes),
        _ => format!("{vector}[min({name}, {}u)]", lanes - 1),
    }
}

/// Returns the expression for part `index` of `name`, whose type is `ty`.
fn part_of(name: &str, ty: &GlslType, index: usize) -> String {
    match ty {
        GlslType::Scalar(_) => name.into(),
        GlslType::Vector(..) => format!("{name}[{index}]"),
        GlslType::Array { .. } => format!("{name}{}", ty.element_path(&index.to_string())),
        GlslType::Struct(_) => format!("{name}.m{index}"),
    }
}
