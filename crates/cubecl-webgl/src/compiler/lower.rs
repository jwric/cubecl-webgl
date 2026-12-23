//! Lowers operations that have no direct GLSL equivalent to other operations, before code
//! generation.

use cubecl_core::{
    self as cubecl,
    prelude::{polyfills::*, *},
};
use cubecl_ir::{
    NamedRewrite, Scope,
    dialect::{OperationPtrExt, bitwise::BytePermuteOp, cmp::*, math::*},
    interfaces::TypedExt,
    prelude::*,
};

/// An operation that can be lowered to others.
#[op_interface]
pub trait OpLowerer {
    verify_op_succ!();

    /// Returns whether this operation has to be lowered. The default is `true`.
    fn needs_lowering(&self, _ctx: &Context) -> bool {
        true
    }

    /// Emits the replacement in `scope` and returns the values that replace the results.
    fn lower(&self, scope: &Scope) -> Vec<Value>;
}

/// Pass that lowers every [`OpLowerer`].
pub type LowerOpsGlslPass = MatchRewritePass<LowerOpsGlsl>;

/// Rewrite that replaces an [`OpLowerer`] with its lowered form.
#[derive(Default, NamedRewrite)]
pub struct LowerOpsGlsl;

impl MatchRewrite for LowerOpsGlsl {
    fn r#match(&mut self, ctx: &Context, op: Ptr<Operation>) -> bool {
        let op = op.dyn_op(ctx);
        op_cast::<dyn OpLowerer>(&*op).is_some_and(|lowerer| lowerer.needs_lowering(ctx))
    }

    fn rewrite(
        &mut self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        op: Ptr<Operation>,
    ) -> Result<()> {
        let dyn_op = op.dyn_op(ctx);
        let scope = Scope::from_context_and_inserter(ctx, rewriter);
        let lowerer = op_cast::<dyn OpLowerer>(&*dyn_op).expect("it should have matched");
        let values = lowerer.lower(&scope);
        rewriter.replace_operation_with_values(ctx, op, values);
        Ok(())
    }
}

/// Lowers each listed unary operation to the `#[cube]` function that follows it.
macro_rules! lower_unary {
    ($($ty:ty => $name:ident),* $(,)?) => {$(
        #[op_interface_impl]
        impl OpLowerer for $ty {
            fn lower(&self, scope: &Scope) -> Vec<Value> {
                define_scalar!(T);
                define_size!(S);
                let input = self.get_operation().operand(scope.ctx(), 0);
                scope.register_value_type::<T, S>(input);
                vec![$name::expand::<T, S>(scope, input.into()).read_value(scope)]
            }
        }
    )*};
}

/// Lowers each listed binary operation to the `#[cube]` function that follows it. An optional
/// condition limits this to the operations that meet it.
macro_rules! lower_binary {
    ($($ty:ty => $name:ident $(if $condition:expr)?),* $(,)?) => {$(
        #[op_interface_impl]
        impl OpLowerer for $ty {
            $(fn needs_lowering(&self, ctx: &Context) -> bool {
                let condition: fn(&Self, &Context) -> bool = $condition;
                condition(self, ctx)
            })?

            fn lower(&self, scope: &Scope) -> Vec<Value> {
                define_scalar!(T);
                define_size!(S);
                let lhs = self.get_operation().operand(scope.ctx(), 0);
                let rhs = self.get_operation().operand(scope.ctx(), 1);
                scope.register_value_type::<T, S>(lhs);
                vec![$name::expand::<T, S>(scope, lhs.into(), rhs.into()).read_value(scope)]
            }
        }
    )*};
}

/// Lowers each listed operation with the function that follows it, which takes the operands.
macro_rules! lower_with {
    ($($ty:ty => $lower:expr),* $(,)?) => {$(
        #[op_interface_impl]
        impl OpLowerer for $ty {
            fn lower(&self, scope: &Scope) -> Vec<Value> {
                let operands = self.get_operation().operands(scope.ctx());
                let lower: fn(&Scope, &[Value]) -> Value = $lower;
                vec![lower(scope, &operands)]
            }
        }
    )*};
}

lower_unary!(
    ErfOp => erf,
    Log1pOp => log1p,
    Expm1Op => expm1,
    CbrtOp => cbrt,
    RcbrtOp => inverse_cbrt,
);

lower_binary!(
    // `flex32` is excluded: it has the width of `f32` but asks for less precision.
    FRemOp => f32_remainder if |op, ctx| op.lhs(ctx).scalar_ty(ctx).is_float32(ctx),
    FModFloorOp => float_mod_floor,
    HypotOp => hypot,
    PowfOp => powf,
    RhypotOp => rhypot,
);

lower_with!(
    SModFloorOp => |scope, of| {
        cubecl_core::frontend::polyfills::expand_signed_mod_floor(scope, of[0], of[1])
    },
    SMulHiOp => |scope, of| {
        define_scalar!(T);
        define_size!(S);
        scope.register_value_type::<T, S>(of[0]);
        let high = expand_himul_sim(scope, of[0], of[1]);
        signed_high::expand::<T, S>(scope, high.into(), of[0].into(), of[1].into())
            .read_value(scope)
    },
    UMulHiOp => |scope, of| expand_himul_sim(scope, of[0], of[1]),
    FMinNanOp => |scope, of| {
        cubecl_core::frontend::polyfills::expand_min_nan(scope, of[0], of[1])
    },
    FMaxNanOp => |scope, of| {
        cubecl_core::frontend::polyfills::expand_max_nan(scope, of[0], of[1])
    },
    FClampNanOp => |scope, of| {
        cubecl_core::frontend::polyfills::expand_clamp_nan(scope, of[0], of[1], of[2])
    },
    Dp4aOp => |scope, of| expand_dp4a_polyfill(scope, of[0], of[1], of[2]),
);

/// Returns the high word of a signed product, given the high word of the unsigned product of the
/// same bits.
#[cube]
fn signed_high<T: Int, N: Size>(
    unsigned_high: Vector<T, N>,
    lhs: Vector<T, N>,
    rhs: Vector<T, N>,
) -> Vector<T, N> {
    let sign_shift = Vector::new(T::new(31));
    unsigned_high - ((lhs >> sign_shift) & rhs) - ((rhs >> sign_shift) & lhs)
}

#[op_interface_impl]
impl OpLowerer for BytePermuteOp {
    fn lower(&self, scope: &Scope) -> Vec<Value> {
        vec![polyfills::expand_byte_permute_polyfill(scope, self)]
    }
}

#[op_interface_impl]
impl OpLowerer for PowiOp {
    fn lower(&self, scope: &Scope) -> Vec<Value> {
        define_scalar!(T);
        define_size!(S);
        let (lhs, rhs) = (self.lhs(scope.ctx()), self.rhs(scope.ctx()));
        scope.register_value_type::<T, S>(lhs);
        let ty = lhs.scalar_ty(scope.ctx());
        let is_whole = ty.is_int(scope.ctx()) || ty.is_index(scope.ctx());
        vec![match is_whole {
            true => powi_int::expand::<T, S>(scope, lhs.into(), rhs.into()).read_value(scope),
            false => powi::expand::<T, S>(scope, lhs.into(), rhs.into()).read_value(scope),
        }]
    }
}
