//! Variables, pointers, loads and stores.

use cubecl_ir::{
    AddressSpace,
    attributes::ZeroAttr,
    dialect::{memory::*, plane::UniformLoadOp},
    interfaces::TypedExt,
    prelude::*,
};
use pliron::{attribute::Attribute, builtin::ops::ConstantOp};

use super::{
    host::{int_range, is_word},
    literal::literal,
    macros::{glsl_op, write_nothing},
};
use crate::compiler::{
    Refusal,
    glsl_writer::{Flow, GlslWriter},
};

glsl_op!(DeclareVariableOp; |op, ctx, writer| {
    let is_shared = op.addr_space(ctx).0 != AddressSpace::Local;
    let ty = op.value_ty(ctx).get_type(ctx);
    let shared_bytes = is_shared.then(|| ty.try_size(ctx)).flatten();
    writer.write_shared_bytes(shared_bytes.unwrap_or_default());
    let ty = writer.write_type(ctx, ty);
    let initializer = op.initializer(ctx);
    let initial = initializer
        .as_ref()
        .and_then(|initializer| literal(ctx, &***initializer as &dyn Attribute));
    let is_zero = initializer
        .as_ref()
        .is_none_or(|initializer| initializer.is::<ZeroAttr>());
    if !is_zero && initial.is_none() {
        writer.write_refusal(Refusal::Operation(
            "a variable that starts as several constants".into(),
        ));
    }
    let pointer = op.get_result(ctx);
    if writer.is_in_memory(pointer) {
        // A variable without an initializer keeps what earlier writes left in the buffer.
        let is_set = initializer.is_some() && pointer.is_used(ctx);
        is_set.then(|| writer.write_kept_zeros(ctx, pointer));
        return Flow::Falls;
    }
    let type_name = writer.write_type_name(&ty);
    match initial {
        Some(initial) => {
            writer.write_set_variable(op.get_result(ctx), &type_name, &initial.to_glsl());
            if let Some((number, _)) = initial.to_number() {
                let recorder = writer.recorder_mut();
                let number = recorder.record_constant(number);
                recorder.record_set(pointer, number);
            }
        }
        None => {
            // Reading an uninitialized variable is undefined in GLSL, so every variable is set to
            // zero.
            let name = writer.write_variable(op.get_result(ctx), &type_name);
            writer.write_zero(&name, &ty);
            if is_one_number(ctx, pointer) {
                let recorder = writer.recorder_mut();
                let zero = recorder.record_constant(0);
                recorder.record_set(pointer, zero);
            }
        }
    }
    Flow::Falls
});

// These are folded into the load or store that uses the pointer.
glsl_op!(IndexOp, StructFieldOp; write_nothing);

glsl_op!(LoadOp; |op, ctx, writer| {
    let value = write_loaded(ctx, writer, op.ptr(ctx));
    writer.write_value(ctx, op.get_result(ctx), &value);
    let recorder = writer.recorder_mut();
    recorder.record_get(op.get_result(ctx), op.ptr(ctx));
    Flow::Falls
});

// All units of the cube load a value that one of them stored, so every unit has to get here first.
glsl_op!(UniformLoadOp; |op, ctx, writer| {
    if writer.is_cut(op.get_operation()) {
        writer.write_cut();
    }
    let value = write_loaded(ctx, writer, op.ptr(ctx));
    writer.write_value(ctx, op.get_result(ctx), &value);
    Flow::Falls
});

glsl_op!(StoreOp; |op, ctx, writer| {
    if writes_kept_zeros(ctx, writer, op) {
        writer.write_kept_zeros(ctx, op.ptr(ctx));
        return Flow::Falls;
    }
    let value = writer.write_name(ctx, op.value(ctx));
    write_stored(ctx, writer, op.ptr(ctx), &value);
    record_set(ctx, writer, op.ptr(ctx), op.value(ctx));
    Flow::Falls
});

glsl_op!(CopyOp; |op, ctx, writer| {
    if op.len(ctx).0 != 1 {
        writer.write_refusal(Refusal::Operation("memory.copy of several elements".into()));
    }
    let value = write_loaded(ctx, writer, op.source(ctx));
    write_stored(ctx, writer, op.destination(ctx), &value);
    Flow::Falls
});

/// Records that `value` was stored to the variable `pointer`, if the variable is a single integer
/// or boolean and isn't kept in a buffer.
fn record_set(ctx: &Context, writer: &mut GlslWriter, pointer: Value, value: Value) {
    if writer.is_in_memory(pointer) || !is_one_number(ctx, pointer) {
        return;
    }
    let range = int_range(ctx, value);
    let recorder = writer.recorder_mut();
    let node = match range {
        Some(range) => recorder.record_use(value, range),
        None => recorder.record_truth(ctx, value),
    };
    recorder.record_set(pointer, node);
}

/// Returns whether `pointer` is a variable that holds a single integer or boolean.
fn is_one_number(ctx: &Context, pointer: Value) -> bool {
    let declared = pointer.defining_op();
    let declared = declared.and_then(|op| op.as_op::<DeclareVariableOp>(ctx));
    declared.is_some_and(|variable| {
        let ty = variable.value_ty(ctx).get_type(ctx);
        is_word(ctx, ty) || ty.is_bool(ctx)
    })
}

/// Returns whether `store` sets an entire variable that is kept in a buffer to zero.
pub fn writes_kept_zeros(ctx: &Context, writer: &GlslWriter, store: &StoreOp) -> bool {
    let constant = store.value(ctx).defining_op();
    let constant = constant.and_then(|made| made.as_op::<ConstantOp>(ctx));
    let is_zero = constant.is_some_and(|constant| {
        let attribute = constant.get_value(ctx);
        (&*attribute as &dyn Attribute).is::<ZeroAttr>()
    });
    is_zero && writer.is_in_memory(store.ptr(ctx))
}

/// Writes a load from `pointer` and returns the expression for the value.
pub fn write_loaded(ctx: &Context, writer: &mut GlslWriter, pointer: Value) -> String {
    let ty = writer.write_pointee(ctx, pointer);
    match writer.write_place(ctx, pointer) {
        Some(place) => writer.write_load(place, &ty),
        None => String::new(),
    }
}

/// Writes a store of `value` to `pointer`.
pub fn write_stored(ctx: &Context, writer: &mut GlslWriter, pointer: Value, value: &str) {
    let ty = writer.write_pointee(ctx, pointer);
    if let Some(place) = writer.write_place(ctx, pointer) {
        writer.write_store(place, value, &ty);
    }
}
