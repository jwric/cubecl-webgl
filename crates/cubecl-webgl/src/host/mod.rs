//! Symbolic evaluation of a kernel's integer expressions on the host.
//!
//! The compiler records the addresses, loop bounds and conditions of a kernel in a [`HostProgram`].
//! At launch, a [`HostEvaluator`] evaluates them with the actual shapes and scalars, which tells
//! the planner where each unit stores and how often.

mod evaluator;
mod formula;
mod host_value;
mod kept_order;
mod launch_shape;
mod program;
mod remainder_finder;
mod remainders;
mod unit_line;

pub use evaluator::{GuardedUnits, HostEvaluator, UnitRange};
pub use formula::HostFormula;
pub use host_value::{Axis, HostValue, Term};
pub use kept_order::{Forward, HeldStore, KeptOrder, OrderCut, SiteId};
pub use launch_shape::{CubeBox, LaunchShape, PhaseSpan};
pub use program::{
    AccessKind, AccessSite, Guard, HostExpr, HostLoop, HostNode, HostProgram, IntRange, LoopCount,
    LoopId, NodeId, Pick, StoreGroup,
};
pub use remainder_finder::RemainderFinder;
pub use remainders::Remainders;
pub use unit_line::UnitLine;
