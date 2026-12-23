//! Constants.

use cubecl_ir::{
    attributes::{BoolAttr, FloatAttr, IndexAttr, ZeroAttr},
    dialect::memory::StoreOp,
    interfaces::TypedExt,
    prelude::*,
};
use pliron::{
    attribute::Attribute,
    builtin::{attributes::IntegerAttr, ops::ConstantOp},
};

use super::{macros::glsl_op, memory::writes_kept_zeros};
use crate::{
    compiler::{
        Refusal,
        glsl_type::{GlslScalar, GlslType},
        glsl_writer::{Flow, GlslWriter},
    },
    host::{HostNode, IntRange},
};

/// Upper bound on floats written in decimal. Every driver parses these exactly.
const MAX_DECIMAL: f32 = 65536.0;

/// A scalar constant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Literal {
    Float(f32),
    Int(i32),
    Uint(u32),
    Bool(bool),
}

glsl_op!(ConstantOp; |op, ctx, writer| {
    let attribute = op.get_value(ctx);
    let (value, attribute) = (op.get_result(ctx), &*attribute as &dyn Attribute);
    match (literal(ctx, attribute), attribute.is::<ZeroAttr>()) {
        (Some(literal), _) => write_literal(writer, value, literal),
        (None, true) => write_zero(ctx, writer, value),
        (None, false) => {
            writer.write_refusal(Refusal::Operation(format!("constant {}", attribute.disp(ctx))));
        }
    }
    Flow::Falls
});

/// Returns the scalar constant in `attribute`, or `None` if it isn't one.
pub fn literal(ctx: &Context, attribute: &dyn Attribute) -> Option<Literal> {
    let index = attribute.downcast_ref::<IndexAttr>();
    let integer = attribute.downcast_ref::<IntegerAttr>().and_then(|integer| {
        let ty = integer.get_type().to_handle();
        let is_word = ty.is_int_of_width(ctx, 32);
        is_word.then(|| match ty.is_signed_int(ctx) {
            true => Literal::Int(integer.value().to_i64() as i32),
            false => Literal::Uint(integer.value().to_u64() as u32),
        })
    });
    let float = attribute.downcast_ref::<FloatAttr>();
    let bool = attribute.downcast_ref::<BoolAttr>();
    index
        .map(|index| Literal::Uint(index.0 as u32))
        .or(integer)
        .or(float.map(|float| {
            let value = float.float_type(ctx).value_to_f64(float.val);
            Literal::Float(value as f32)
        }))
        .or(bool.map(|bool| Literal::Bool(bool.0)))
}

impl Literal {
    /// Returns the value as an integer with the range of its type, or `None` for a float. `true` is
    /// 1 and `false` is 0.
    pub fn to_number(self) -> Option<(i128, IntRange)> {
        match self {
            Self::Int(number) => Some((number.into(), IntRange::I32)),
            Self::Uint(number) => Some((number.into(), IntRange::U32)),
            Self::Bool(value) => Some((value.into(), IntRange::TRUTH)),
            Self::Float(_) => None,
        }
    }

    /// Returns the literal in GLSL.
    pub fn to_glsl(self) -> String {
        match self {
            Self::Float(value) if is_decimal(value) => format!("({value:?})"),
            Self::Float(value) => format!("uintBitsToFloat({:#x}u)", value.to_bits()),
            Self::Int(i32::MIN) => "int(0x80000000u)".into(),
            Self::Int(value) => format!("({value})"),
            Self::Uint(value) => format!("{value}u"),
            Self::Bool(value) => value.to_string(),
        }
    }
}

fn is_decimal(value: f32) -> bool {
    let is_negative_zero = value == 0.0 && value.is_sign_negative();
    value.abs() < MAX_DECIMAL && (value * MAX_DECIMAL).fract() == 0.0 && !is_negative_zero
}

fn write_literal(writer: &mut GlslWriter, value: Value, literal: Literal) {
    writer.write_alias(value, literal.to_glsl());
    if let Some((number, range)) = literal.to_number() {
        let recorder = writer.recorder_mut();
        recorder.record(value, HostNode::Constant(number), range);
    }
}

fn write_zero(ctx: &Context, writer: &mut GlslWriter, value: Value) {
    let mut uses = value.uses(ctx).into_iter();
    let needs_no_name = uses.all(|used| {
        let store = used.user_op().as_op::<StoreOp>(ctx);
        store.is_some_and(|store| writes_kept_zeros(ctx, writer, &store))
    });
    if needs_no_name {
        return;
    }
    let ty = writer.write_type(ctx, value.get_type(ctx));
    match &ty {
        GlslType::Scalar(GlslScalar::Int) => write_literal(writer, value, Literal::Int(0)),
        GlslType::Scalar(GlslScalar::Uint) => write_literal(writer, value, Literal::Uint(0)),
        GlslType::Scalar(GlslScalar::Bool) => write_literal(writer, value, Literal::Bool(false)),
        GlslType::Scalar(scalar) => writer.write_alias(value, scalar.as_zero()),
        _ => {
            let type_name = writer.write_type_name(&ty);
            let name = writer.write_variable(value, &type_name);
            writer.write_zero(&name, &ty);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_are_written_exactly() {
        assert_eq!(Literal::Float(1.5).to_glsl(), "(1.5)");
        assert_eq!(Literal::Float(-2.0).to_glsl(), "(-2.0)");
        assert_eq!(
            Literal::Float(0.1).to_glsl(),
            "uintBitsToFloat(0x3dcccccdu)"
        );
        assert_eq!(
            Literal::Float(-0.0).to_glsl(),
            "uintBitsToFloat(0x80000000u)"
        );
        assert_eq!(
            Literal::Float(f32::INFINITY).to_glsl(),
            "uintBitsToFloat(0x7f800000u)"
        );
    }

    #[test]
    fn the_smallest_int_is_written_as_its_bits() {
        assert_eq!(Literal::Int(i32::MIN).to_glsl(), "int(0x80000000u)");
        assert_eq!(Literal::Int(-3).to_glsl(), "(-3)");
    }
}
