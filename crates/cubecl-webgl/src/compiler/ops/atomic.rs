//! Atomic operations.

use cubecl_ir::{
    dialect::{atomic::*, plane::AtomicUniformLoadOp, synchronization::SyncScope},
    prelude::*,
};

use super::{
    macros::glsl_op,
    memory::{write_loaded, write_stored},
};
use crate::compiler::{
    AtomicKind, Refusal,
    glsl_type::{GlslScalar, GlslType},
    glsl_writer::{Flow, GlslWriter, Place},
};

/// Implements each listed operation as an update of the given kind.
macro_rules! glsl_atomic {
    ($($ty:ty => $kind:ident),* $(,)?) => {$(
        glsl_op!($ty; |op, ctx, writer| {
            let value = write_words(ctx, writer, op.value(ctx));
            let update = Update { kind: AtomicKind::$kind, value, sought: "0u".into() };
            write_update(ctx, writer, op.get_operation(), &update)
        });
    )*};
}

glsl_atomic! {
    AtomicIAddOp => Add,
    AtomicFAddOp => AddFloat,
    AtomicUMinOp => MinUint,
    AtomicSMinOp => MinInt,
    AtomicFMinOp => MinFloat,
    AtomicUMaxOp => MaxUint,
    AtomicSMaxOp => MaxInt,
    AtomicFMaxOp => MaxFloat,
    AtomicAndOp => And,
    AtomicOrOp => Or,
    AtomicXorOp => Xor,
}

glsl_op!(AtomicISubOp; |op, ctx, writer| {
    let value = write_words(ctx, writer, op.value(ctx));
    let update = Update {
        kind: AtomicKind::Add,
        value: format!("(0u - {value})"),
        sought: "0u".into(),
    };
    write_update(ctx, writer, op.get_operation(), &update)
});

glsl_op!(AtomicFSubOp; |op, ctx, writer| {
    let value = write_words(ctx, writer, op.value(ctx));
    let update = Update {
        kind: AtomicKind::AddFloat,
        value: format!("({value} ^ 0x80000000u)"),
        sought: "0u".into(),
    };
    write_update(ctx, writer, op.get_operation(), &update)
});

glsl_op!(AtomicExchangeOp; |op, ctx, writer| {
    if !op.get_result(ctx).is_used(ctx) {
        refuse_scope(ctx, writer, op.get_operation());
        let value = writer.write_name(ctx, op.value(ctx));
        write_stored(ctx, writer, op.ptr(ctx), &value);
        return Flow::Falls;
    }
    let value = write_words(ctx, writer, op.value(ctx));
    let update = Update { kind: AtomicKind::Exchange, value, sought: "0u".into() };
    write_update(ctx, writer, op.get_operation(), &update)
});

glsl_op!(AtomicCompareExchangeWeakOp; |op, ctx, writer| {
    let [value, sought] = [op.value(ctx), op.cmp(ctx)].map(|it| write_words(ctx, writer, it));
    let update = Update { kind: AtomicKind::CompareExchange, value, sought };
    write_update(ctx, writer, op.get_operation(), &update)
});

// The split makes stores of other units visible when a loop gets back to this load.
glsl_op!(AtomicLoadOp; |op, ctx, writer| {
    refuse_scope(ctx, writer, op.get_operation());
    let value = write_loaded(ctx, writer, op.ptr(ctx));
    writer.write_value(ctx, op.get_result(ctx), &value);
    if writer.is_cut(op.get_operation()) {
        writer.write_cut();
    }
    Flow::Falls
});

glsl_op!(AtomicStoreOp; |op, ctx, writer| {
    refuse_scope(ctx, writer, op.get_operation());
    let value = writer.write_name(ctx, op.value(ctx));
    write_stored(ctx, writer, op.ptr(ctx), &value);
    Flow::Falls
});

glsl_op!(AtomicUniformLoadOp; |op, ctx, writer| {
    if writer.is_cut(op.get_operation()) {
        writer.write_cut();
    }
    let value = write_loaded(ctx, writer, op.ptr(ctx));
    writer.write_value(ctx, op.get_result(ctx), &value);
    Flow::Falls
});

/// An atomic read-modify-write.
struct Update {
    kind: AtomicKind,
    /// Operand, as a word.
    value: String,
    /// Expected value of a compare-exchange, as a word.
    sought: String,
}

/// Writes `operation`, which applies `update` to a word.
fn write_update(
    ctx: &Context,
    writer: &mut GlslWriter,
    operation: Ptr<Operation>,
    update: &Update,
) -> Flow {
    refuse_scope(ctx, writer, operation);
    let (pointer, result) = (operation.operands(ctx)[0], operation.results(ctx)[0]);
    let GlslType::Scalar(scalar) = writer.write_pointee(ctx, pointer) else {
        writer.write_refusal(Refusal::Atomic("of vectors".into()));
        return Flow::Falls;
    };
    let Some(place) = writer.write_place(ctx, pointer) else {
        return Flow::Falls;
    };
    let Update {
        kind,
        value,
        sought,
    } = update;
    match place {
        Place::Buffer(place) if writer.is_folded(operation) => {
            writer.write_fold(*kind, value, place);
        }
        Place::Buffer(place) if writer.is_cut(operation) => {
            let is_used = result.is_used(ctx);
            let held = writer.write_request(*kind, place, [value, sought], is_used);
            let held = held.map(|held| scalar.to_value(1, &held));
            held.into_iter()
                .for_each(|held| writer.write_value(ctx, result, &held));
        }
        // No other unit can access the word.
        place => {
            let ty = GlslType::Scalar(scalar);
            let loaded = writer.write_load(place.clone(), &ty);
            let held = writer.write_new_name("a");
            writer.write_line(format!("uint {held} = {};", scalar.to_words(1, &loaded)));
            writer.write_value(ctx, result, &scalar.to_value(1, &held));
            let next = format!("{}({held}, {value}, {sought})", kind.as_glsl());
            writer.write_store(place, &scalar.to_value(1, &next), &ty);
        }
    }
    Flow::Falls
}

/// Returns the scalar `value` as a word.
fn write_words(ctx: &Context, writer: &mut GlslWriter, value: Value) -> String {
    let scalar = match writer.write_type(ctx, value.get_type(ctx)) {
        GlslType::Scalar(scalar) => scalar,
        // `write_update` refuses atomics on other types.
        _ => GlslScalar::Uint,
    };
    let name = writer.write_name(ctx, value);
    scalar.to_words(1, &name)
}

/// Refuses `operation` if its scope includes other devices or the host.
fn refuse_scope(ctx: &Context, writer: &mut GlslWriter, operation: Ptr<Operation>) {
    if atomic_scope(ctx, operation) == SyncScope::System {
        writer.write_refusal(Refusal::Atomic("in the order of other devices".into()));
    }
}
