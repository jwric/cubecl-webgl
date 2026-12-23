//! Macros and helpers shared by most operations.

use cubecl_ir::prelude::*;
use itertools::Itertools;

use crate::compiler::{
    glsl_type::GlslType,
    glsl_writer::{Flow, GlslWriter},
};

/// Implements the listed operations with one closure that writes them and returns the [`Flow`].
macro_rules! glsl_op {
    ($($ty:ty),*; $impl:expr) => {$(
        #[pliron::derive::op_interface_impl]
        impl $crate::compiler::glsl_writer::OpToGlsl for $ty {
            fn to_glsl(
                &self,
                ctx: &pliron::context::Context,
                writer: &mut $crate::compiler::glsl_writer::GlslWriter,
            ) -> $crate::compiler::glsl_writer::Flow {
                $crate::compiler::ops::macros::inferred::<$ty, _>(self, ctx, writer, $impl)
            }
        }
    )*};
}
pub(super) use glsl_op;

/// Implements the listed operations with one closure that returns the expression for the result.
macro_rules! glsl_expr {
    ($($ty:ty),*; $impl:expr) => {$(
        #[pliron::derive::op_interface_impl]
        impl $crate::compiler::glsl_writer::OpToGlsl for $ty {
            fn to_glsl(
                &self,
                ctx: &pliron::context::Context,
                writer: &mut $crate::compiler::glsl_writer::GlslWriter,
            ) -> $crate::compiler::glsl_writer::Flow {
                use cubecl_ir::prelude::*;
                let expr: String =
                    $crate::compiler::ops::macros::inferred::<$ty, _>(self, ctx, writer, $impl);
                writer.write_value(ctx, self.get_result(ctx), &expr);
                $crate::compiler::glsl_writer::Flow::Falls
            }
        }
    )*};
}
pub(super) use glsl_expr;

/// Implements each listed operation as a call to `$name` with its operands.
macro_rules! glsl_call {
    ($($ty:ty => $name:literal),* $(,)?) => {$(
        $crate::compiler::ops::macros::glsl_expr!($ty; |op, ctx, writer| {
            let operands = op.get_operation().operands(ctx);
            let operands = operands.into_iter().map(|value| writer.write_name(ctx, value));
            let operands: Vec<String> = operands.collect();
            format!("{}({})", $name, operands.join(", "))
        });
    )*};
}
pub(super) use glsl_call;

/// Implements the listed operations as `$symbol` between their two operands.
macro_rules! glsl_infix {
    ($($ty:ty),* => $symbol:literal) => {$(
        $crate::compiler::ops::macros::glsl_expr!($ty; |op, ctx, writer| {
            let (lhs, rhs) = (writer.write_name(ctx, op.lhs(ctx)), writer.write_name(ctx, op.rhs(ctx)));
            format!("{lhs} {} {rhs}", $symbol)
        });
    )*};
}
pub(super) use glsl_infix;

/// Calls `write`. This lets the compiler infer the argument types of a closure passed to a macro.
pub fn inferred<T, R>(
    op: &T,
    ctx: &Context,
    writer: &mut GlslWriter,
    write: impl FnOnce(&T, &Context, &mut GlslWriter) -> R,
) -> R {
    write(op, ctx, writer)
}

/// Returns an expression of type `ty` that applies `write` to each lane of `operands`.
pub fn lane_by_lane(
    writer: &mut GlslWriter,
    ty: &GlslType,
    operands: &[String],
    write: impl Fn(&[String]) -> String,
) -> String {
    let lanes = ty.lanes();
    let lane = |lane: usize| {
        let names = operands.iter().map(|name| lane_of(name, lane, lanes));
        write(&names.collect::<Vec<_>>())
    };
    let each = (0..lanes).map(lane).join(", ");
    match lanes {
        1 => each,
        _ => format!("{}({each})", writer.write_type_name(ty)),
    }
}

/// Returns the expression for lane `lane` of `name`, which has `lanes` lanes.
pub fn lane_of(name: &str, lane: usize, lanes: usize) -> String {
    match lanes {
        1 => name.into(),
        _ => format!("{name}[{lane}]"),
    }
}

/// Implements operations that need no code.
pub fn write_nothing<T>(_: &T, _: &Context, _: &mut GlslWriter) -> Flow {
    Flow::Falls
}
