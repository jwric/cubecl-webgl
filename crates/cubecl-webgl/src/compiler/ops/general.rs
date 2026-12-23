//! Casts, selections, builtins and the info of a launch.

use cubecl_ir::{
    Builtin,
    dialect::{
        general::*,
        synchronization::{ScheduleBarrierOp, SyncOp},
    },
    metadata::Info,
    prelude::*,
};

use pliron::printable::Printable;

use super::{
    host::{int_range, record},
    macros::{glsl_expr, glsl_op, lane_by_lane, write_nothing},
    math::write_lanes,
};
use crate::{
    compiler::{
        Refusal,
        glsl_type::{GlslScalar, GlslType},
        glsl_writer::{Flow, GlslWriter},
    },
    host::HostNode,
};

const WORD_BYTES: usize = 4;

/// Bounds of the floats that fit in an `int` and a `uint`. Casting a float outside of them is
/// undefined.
const INT_FLOATS: &str = "-2147483648.0, 2147483520.0";
const UINT_FLOATS: &str = "0.0, 4294967040.0";

glsl_expr!(BoolAndOp; |op, ctx, writer| {
    write_lanes(ctx, writer, op.get_operation(), |lane| format!("{} && {}", lane[0], lane[1]))
});
glsl_expr!(BoolOrOp; |op, ctx, writer| {
    write_lanes(ctx, writer, op.get_operation(), |lane| format!("{} || {}", lane[0], lane[1]))
});
glsl_expr!(BoolNotOp; |op, ctx, writer| {
    write_lanes(ctx, writer, op.get_operation(), |lane| format!("!{}", lane[0]))
});

glsl_op!(CastOp; |op, ctx, writer| {
    let (input, result) = (op.input(ctx), op.get_result(ctx));
    let from = writer.write_type(ctx, input.get_type(ctx));
    let to = writer.write_type(ctx, result.get_type(ctx));
    let (name, type_name) = (writer.write_name(ctx, input), writer.write_type_name(&to));
    let cast = match (from.scalar(), to.scalar()) {
        (Some(GlslScalar::Float), Some(GlslScalar::Uint)) => {
            format!("{type_name}(clamp({name}, {UINT_FLOATS}))")
        }
        (Some(GlslScalar::Float), Some(GlslScalar::Int)) => {
            format!("{type_name}(clamp({name}, {INT_FLOATS}))")
        }
        _ => format!("{type_name}({name})"),
    };
    writer.write_value(ctx, result, &cast);
    if int_range(ctx, input).is_some() {
        record(writer, ctx, result, [input], |[input]| HostNode::Cast(input));
    }
    Flow::Falls
});

glsl_expr!(ReinterpretCastOp; |op, ctx, writer| {
    let from = writer.write_type(ctx, op.input(ctx).get_type(ctx));
    let to = writer.write_type(ctx, op.get_result(ctx).get_type(ctx));
    let (name, type_name) = (writer.write_name(ctx, op.input(ctx)), writer.write_type_name(&to));
    if from.lanes() != to.lanes() {
        writer.write_refusal(Refusal::Operation("a reinterpretation that changes lanes".into()));
    }
    match (from.scalar(), to.scalar()) {
        (Some(GlslScalar::Float), Some(GlslScalar::Int)) => format!("floatBitsToInt({name})"),
        (Some(GlslScalar::Float), Some(GlslScalar::Uint)) => format!("floatBitsToUint({name})"),
        (Some(GlslScalar::Int), Some(GlslScalar::Float)) => format!("intBitsToFloat({name})"),
        (Some(GlslScalar::Uint), Some(GlslScalar::Float)) => format!("uintBitsToFloat({name})"),
        _ => format!("{type_name}({name})"),
    }
});

glsl_op!(SelectOp; |op, ctx, writer| {
    let (condition, result) = (op.condition(ctx), op.get_result(ctx));
    let (on_true, on_false) = (op.true_value(ctx), op.false_value(ctx));
    let condition_ty = writer.write_type(ctx, condition.get_type(ctx));
    let names = [condition, on_true, on_false].map(|value| writer.write_name(ctx, value));
    let ty = writer.write_type(ctx, result.get_type(ctx));
    let expr = match condition_ty.lanes() {
        1 => format!("{} ? {} : {}", names[0], names[1], names[2]),
        _ => lane_by_lane(writer, &ty, &names, |lane| {
            format!("{} ? {} : {}", lane[0], lane[1], lane[2])
        }),
    };
    writer.write_value(ctx, result, &expr);
    if let Some(range) = int_range(ctx, result) {
        let recorder = writer.recorder_mut();
        let numbers = [on_true, on_false].map(|value| recorder.record_use(value, range));
        let node = recorder.record_choice(ctx, condition, numbers);
        recorder.record(result, HostNode::Cast(node), range);
    }
    Flow::Falls
});

glsl_op!(CopyOp; |op, ctx, writer| {
    let (value, result) = (op.value(ctx), op.get_result(ctx));
    let name = writer.write_name(ctx, value);
    writer.write_value(ctx, result, &name);
    record(writer, ctx, result, [value], |[value]| HostNode::Cast(value));
    Flow::Falls
});

glsl_op!(PoisonOp; |op, ctx, writer| {
    let result = op.get_result(ctx);
    let ty = writer.write_type(ctx, result.get_type(ctx));
    let type_name = writer.write_type_name(&ty);
    let name = writer.write_variable(result, &type_name);
    writer.write_zero(&name, &ty);
    Flow::Falls
});

glsl_op!(FreeOp, PrintfOp, CommentOp, ScheduleBarrierOp; |op, ctx, writer| {
    write_nothing(op, ctx, writer)
});

glsl_op!(SyncOp; |op, _, writer| {
    if writer.is_cut(op.get_operation()) {
        writer.write_cut();
    }
    Flow::Falls
});

glsl_op!(ReadBuiltinOp; |op, ctx, writer| {
    let (builtin, result) = (op.builtin(ctx).0, op.get_result(ctx));
    writer.write_alias(result, builtin_expr(builtin));
    record(writer, ctx, result, [], |[]| HostNode::Builtin(builtin));
    Flow::Falls
});

glsl_op!(ReadScalarOp; |op, ctx, writer| {
    let result = op.get_result(ctx);
    let ty = writer.write_type(ctx, op.ty(ctx).get_type(ctx));
    let Some(word) = scalar_word(ctx, &ty, op) else {
        writer.write_refusal(Refusal::Type(op.ty(ctx).disp(ctx).to_string()));
        return Flow::Falls;
    };
    let read = info_word(word);
    let expr = match ty.scalar() {
        Some(GlslScalar::Float) => format!("uintBitsToFloat({read})"),
        Some(GlslScalar::Int) => format!("int({read})"),
        Some(GlslScalar::Bool) => format!("bool({read})"),
        _ => read,
    };
    writer.write_alias(result, expr);
    record(writer, ctx, result, [], |[]| HostNode::InfoWord(word));
    Flow::Falls
});

glsl_op!(BufferLenOp; |op, ctx, writer| {
    let info = ctx.aux_ty::<Info>();
    let word = static_meta_word(info) + info.buffer_len_index(op.buffer_idx(ctx).0);
    let result = op.get_result(ctx);
    writer.write_alias(result, info_word(word));
    record(writer, ctx, result, [], |[]| HostNode::InfoWord(word));
    Flow::Falls
});

glsl_op!(ShapeOp; |op, ctx, writer| {
    let info = ctx.aux_ty::<Info>();
    let base = static_meta_word(info) + info.shape_offset_index(op.buffer_idx(ctx).0);
    write_dynamic_meta(ctx, writer, op.get_result(ctx), (base, op.dim(ctx)))
});

glsl_op!(StrideOp; |op, ctx, writer| {
    let info = ctx.aux_ty::<Info>();
    let base = static_meta_word(info) + info.stride_offset_index(op.buffer_idx(ctx).0);
    write_dynamic_meta(ctx, writer, op.get_result(ctx), (base, op.dim(ctx)))
});

/// Writes `result` as the metadata word at offset `dim` from the position stored in info word
/// `base`.
fn write_dynamic_meta(
    ctx: &Context,
    writer: &mut GlslWriter,
    result: Value,
    (base, dim): (usize, Value),
) -> Flow {
    let start = ctx.aux_ty::<Info>().dynamic_meta_offset / WORD_BYTES;
    let dim_name = writer.write_name(ctx, dim);
    let place = format!("{start}u + {} + {dim_name}", info_word(base));
    writer.write_value(ctx, result, &format!("info_word({place})"));
    record(writer, ctx, result, [dim], |[offset]| {
        HostNode::DynamicMeta {
            base_word: base,
            offset,
        }
    });
    Flow::Falls
}

/// Returns the info word that holds the scalar `op` reads, whose type is `ty`.
fn scalar_word(ctx: &Context, ty: &GlslType, op: &ReadScalarOp) -> Option<usize> {
    let elem = op.ty(ctx).get_type(ctx);
    let info = ctx.aux_ty::<Info>();
    let mut fields = info.scalars.iter();
    let field = fields.find(|field| field.ty.to_type(ctx) == elem)?;
    let is_word = matches!(ty, GlslType::Scalar(_));
    is_word.then(|| field.offset / WORD_BYTES + op.id(ctx).0)
}

fn static_meta_word(info: &Info) -> usize {
    info.sized_meta.map_or(0, |field| field.offset / WORD_BYTES)
}

/// Returns the expression for the info word at a constant index.
fn info_word(word: usize) -> String {
    format!("info[{}][{}]", word / WORD_BYTES, word % WORD_BYTES)
}

/// Returns the expression for `builtin`, based on the variables that `set_unit` assigns.
fn builtin_expr(builtin: Builtin) -> &'static str {
    match builtin {
        Builtin::UnitPos | Builtin::PlanePos => "unit_pos",
        Builtin::UnitPosX => "unit_at.x",
        Builtin::UnitPosY => "unit_at.y",
        Builtin::UnitPosZ => "unit_at.z",
        Builtin::CubePos => "cube_pos",
        Builtin::CubePosX => "cube_at.x",
        Builtin::CubePosY => "cube_at.y",
        Builtin::CubePosZ => "cube_at.z",
        Builtin::CubeDim => "(CUBE_DIM.x * CUBE_DIM.y * CUBE_DIM.z)",
        Builtin::CubeDimX => "CUBE_DIM.x",
        Builtin::CubeDimY => "CUBE_DIM.y",
        Builtin::CubeDimZ => "CUBE_DIM.z",
        Builtin::CubeCount => "(CUBE_COUNT.x * CUBE_COUNT.y * CUBE_COUNT.z)",
        Builtin::CubeCountX => "CUBE_COUNT.x",
        Builtin::CubeCountY => "CUBE_COUNT.y",
        Builtin::CubeCountZ => "CUBE_COUNT.z",
        Builtin::AbsolutePos => "absolute_pos",
        Builtin::AbsolutePosX => "(cube_at.x * CUBE_DIM.x + unit_at.x)",
        Builtin::AbsolutePosY => "(cube_at.y * CUBE_DIM.y + unit_at.y)",
        Builtin::AbsolutePosZ => "(cube_at.z * CUBE_DIM.z + unit_at.z)",
        Builtin::PlaneDim
        | Builtin::CubeClusterDim
        | Builtin::CubeClusterDimX
        | Builtin::CubeClusterDimY
        | Builtin::CubeClusterDimZ => "1u",
        Builtin::UnitPosPlane
        | Builtin::CubePosCluster
        | Builtin::CubePosClusterX
        | Builtin::CubePosClusterY
        | Builtin::CubePosClusterZ => "0u",
    }
}
