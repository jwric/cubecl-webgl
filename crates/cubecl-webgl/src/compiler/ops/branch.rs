//! Branches and loops.

use cubecl_ir::{
    dialect::{branch::*, memory::LoadOp},
    interfaces::TypedExt,
    prelude::*,
};
use itertools::Itertools;
use pliron::{basic_block::BasicBlock, linked_list::ContainsLinkedList};

use super::{
    host::int_range,
    macros::{glsl_op, write_nothing},
};
use crate::{
    compiler::{
        Refusal,
        glsl_writer::{Flow, GlslWriter},
        host_recorder::HeldNumbers,
        piece_splitter::{blocks_of, ends_function},
    },
    host::{Guard, HostNode, IntRange, LoopCount},
};

glsl_op!(YieldOp; |op, ctx, writer| {
    refuse_forwarded(writer, op.yield_values(ctx).len());
    write_nothing(op, ctx, writer)
});

glsl_op!(ConditionOp; |op, ctx, writer| {
    refuse_forwarded(writer, op.forward_values(ctx).len());
    let condition = writer.write_name(ctx, op.condition(ctx));
    let around = op.get_operation().deref(ctx).get_parent_op(ctx);
    match around.filter(|around| writer.is_cut(*around)) {
        Some(followed) if writer.is_followed_loop(followed) => {
            writer.write_leave(ctx, followed, op.condition(ctx));
        }
        Some(_) => writer.write_while_condition(&condition),
        None => writer.write_line(format!("if (!{condition}) break;")),
    }
    Flow::Falls
});

glsl_op!(UnreachableOp, ReturnOp; |op, ctx, writer| {
    if !ends_function(ctx, op.get_operation()) {
        writer.write_early_return();
    }
    Flow::Returns
});

glsl_op!(IfOp; |op, ctx, writer| {
    refuse_forwarded(writer, op.get_operation().results(ctx).len());
    match writer.is_cut(op.get_operation()) {
        true => write_cut_if(op, ctx, writer),
        false => write_if(op, ctx, writer),
    }
});

glsl_op!(SwitchOp; |op, ctx, writer| {
    refuse_forwarded(writer, op.get_operation().results(ctx).len());
    match writer.is_cut(op.get_operation()) {
        true => write_cut_switch(op, ctx, writer),
        false => write_switch(op, ctx, writer),
    }
});

glsl_op!(RangeLoopOp; |op, ctx, writer| {
    refuse_forwarded(writer, op.get_operation().results(ctx).len());
    match writer.is_cut(op.get_operation()) {
        true => write_cut_range(op, ctx, writer),
        false => write_range(op, ctx, writer),
    }
});

glsl_op!(WhileOp; |op, ctx, writer| {
    refuse_forwarded(writer, op.get_operation().results(ctx).len());
    match writer.is_cut(op.get_operation()) {
        true => write_cut_while(op, ctx, writer),
        false => write_while(op, ctx, writer),
    }
});

fn write_if(op: &IfOp, ctx: &Context, writer: &mut GlslWriter) -> Flow {
    let condition = op.condition(ctx);
    let split = writer.recorder_mut().record_split(ctx, condition);
    let branch = writer.recorder_mut().record_branch();
    let name = writer.write_name(ctx, condition);
    writer.write_line(format!("if ({name}) {{"));
    let on_true = writer.recorder_mut().record_side(&split, true);
    let then = writer.write_arm(ctx, op.then_block(ctx), (branch, 0), on_true.clone());
    let after_then = writer.recorder_mut().held();
    writer.write_line("} else {");
    let on_false = writer.recorder_mut().record_side(&split, false);
    let otherwise = writer.write_arm(ctx, op.else_block(ctx), (branch, 1), on_false.clone());
    let after_otherwise = writer.recorder_mut().held();
    writer.write_line("}");
    let ends = [(then, after_then), (otherwise, after_otherwise)];
    let ends = ends.map(|(flow, held)| (flow != Flow::Returns).then_some(held));
    writer.recorder_mut().record_joined(split, ends);
    let (flow, guards) = match (then, otherwise) {
        (Flow::Falls, Flow::Falls) => (Flow::Falls, Vec::new()),
        (Flow::Returns, Flow::Returns) => (Flow::Returns, vec![Guard::Opaque]),
        (Flow::Returns, Flow::Falls) => (Flow::MayReturn, on_false),
        (Flow::Falls, Flow::Returns) => (Flow::MayReturn, on_true),
        _ => (Flow::MayReturn, vec![Guard::Opaque]),
    };
    writer.recorder_mut().record_guards(guards);
    flow
}

fn write_switch(op: &SwitchOp, ctx: &Context, writer: &mut GlslWriter) -> Flow {
    let value = op.value(ctx);
    let suffix = match value.get_type(ctx).is_signed_int(ctx) {
        true => "",
        false => "u",
    };
    let value = writer.write_name(ctx, value);
    let branch = writer.recorder_mut().record_branch();
    let held = held_around(op.get_operation(), ctx, writer);
    let mut flows = Vec::new();
    // Written as a chain of `if` statements, since a `switch` has no advantage here.
    for (arm, (case, block)) in op.cases(ctx).into_iter().enumerate() {
        let case = case.value().to_i128();
        writer.write_line(format!("if ({value} == {case}{suffix}) {{"));
        writer.recorder_mut().record_held(held.clone());
        flows.push(writer.write_arm(ctx, block, (branch, arm as u32), vec![Guard::Opaque]));
        writer.write_line("} else");
    }
    writer.write_line("{");
    let default = op.default_block(ctx);
    let arm = flows.len() as u32;
    writer.recorder_mut().record_held(held.clone());
    flows.push(writer.write_arm(ctx, default, (branch, arm), vec![Guard::Opaque]));
    writer.write_line("}");
    writer.recorder_mut().record_held(held);
    match (flows.iter().all_equal(), flows[0]) {
        (true, flow @ (Flow::Falls | Flow::Returns)) => flow,
        _ => {
            writer.recorder_mut().record_guards([Guard::Opaque]);
            Flow::MayReturn
        }
    }
}

fn write_range(op: &RangeLoopOp, ctx: &Context, writer: &mut GlslWriter) -> Flow {
    let variable = op.iter_var(ctx);
    let ty = writer.write_type(ctx, variable.get_type(ctx));
    let type_name = writer.write_type_name(&ty);
    let name = writer.write_own_name(variable);
    let bounds = [op.start(ctx), op.end(ctx), op.step(ctx)];
    let [start, end, step] = bounds.map(|bound| writer.write_name(ctx, bound));
    let range = int_range(ctx, variable).unwrap_or(IntRange::U32);
    let operation = writer.operation_number();
    let recorder = writer.recorder_mut();
    let [start_node, end_node, step_node] = bounds.map(|bound| recorder.record_use(bound, range));
    let count = LoopCount::Counted {
        start: start_node,
        end: end_node,
        step: step_node,
    };
    let id = recorder.record_loop(operation, count);
    recorder.record(variable, HostNode::LoopVariable(id), range);
    writer.write_line(format!(
        "for ({type_name} {name} = {start}; {name} < {end}; {name} += {step}) {{"
    ));
    let held = held_around(op.get_operation(), ctx, writer);
    let flow = writer.write_block(ctx, op.loop_body(ctx));
    writer.recorder_mut().record_held(held);
    write_loop_end(writer, flow)
}

fn write_while(op: &WhileOp, ctx: &Context, writer: &mut GlslWriter) -> Flow {
    let operation = writer.operation_number();
    let recorder = writer.recorder_mut();
    recorder.record_loop(operation, LoopCount::Unbounded);
    writer.write_line("while (true) {");
    let held = held_around(op.get_operation(), ctx, writer);
    let before = writer.write_block(ctx, op.before_block(ctx));
    let after = writer.write_block(ctx, op.after_block(ctx));
    let flow = match before {
        Flow::Falls => after,
        _ => before,
    };
    writer.recorder_mut().record_held(held);
    write_loop_end(writer, flow)
}

/// Writes a branch that contains a split. Each arm becomes a separate scope that every piece in it
/// opens again.
fn write_cut_if(op: &IfOp, ctx: &Context, writer: &mut GlslWriter) -> Flow {
    let condition = op.condition(ctx);
    let mask = writer.write_followed_condition(ctx, condition);
    let arms = [(true, op.then_block(ctx)), (false, op.else_block(ctx))];
    for (holds, block) in arms.into_iter().filter(|(_, block)| !is_empty(ctx, *block)) {
        writer.write_compared(ctx, condition);
        let recorder = writer.recorder_mut();
        let guards = recorder.record_condition(ctx, condition, holds);
        writer.write_scope(mask, holds, guards);
        writer.write_block(ctx, block);
        writer.write_scope_end();
    }
    Flow::Falls
}

/// Writes a switch that contains a split. Each arm becomes a separate scope.
fn write_cut_switch(op: &SwitchOp, ctx: &Context, writer: &mut GlslWriter) -> Flow {
    let value = op.value(ctx);
    let is_signed = value.get_type(ctx).is_signed_int(ctx);
    let name = writer.write_name(ctx, value);
    let cases = op.cases(ctx).into_iter().map(|(case, block)| {
        let suffix = if is_signed { "" } else { "u" };
        let condition = format!("{name} == {}{suffix}", case.value().to_i128());
        (writer.write_condition(&condition), true, block)
    });
    let mut arms = cases.collect_vec();
    let none = arms
        .iter()
        .map(|(mask, ..)| format!("!{}", writer.name_of(*mask)));
    let none = none.collect_vec().join(" && ");
    let none = match none.is_empty() {
        true => writer.write_condition("true"),
        false => writer.write_condition(&none),
    };
    arms.push((none, true, op.default_block(ctx)));
    for (mask, holds, block) in arms {
        writer.write_scope(mask, holds, vec![Guard::Opaque]);
        writer.write_block(ctx, block);
        writer.write_scope_end();
    }
    Flow::Falls
}

/// Writes a counted loop that contains a split. The host counts the iterations if it can. Otherwise
/// each unit does.
fn write_cut_range(op: &RangeLoopOp, ctx: &Context, writer: &mut GlslWriter) -> Flow {
    let variable = op.iter_var(ctx);
    let bounds = [op.start(ctx), op.end(ctx), op.step(ctx)];
    let names = bounds.map(|bound| writer.write_name(ctx, bound));
    let range = int_range(ctx, variable).unwrap_or(IntRange::U32);
    let recorder = writer.recorder_mut();
    let nodes = bounds.map(|bound| recorder.record_use(bound, range));
    let body = op.loop_body(ctx);
    match writer.host_count(nodes, range) {
        Some(count) => {
            let phase_word = writer.write_counted(variable, range);
            writer.write_block(ctx, body);
            writer.write_counted_end(phase_word, count);
        }
        None => {
            let [start, end, _] = names;
            let name = writer.write_loop_variable(ctx, variable, &start);
            let mask = writer.write_while(&format!("{name} < {end}"));
            writer.write_block(ctx, body);
            writer.write_loop_step(ctx, variable, bounds[2], bounds[1]);
            writer.write_while_end(mask);
        }
    }
    Flow::Falls
}

/// Writes a `while` loop that contains a split. The host ends the loop if the condition is the same
/// for every unit and it can evaluate it. Otherwise each unit leaves on its own.
fn write_cut_while(op: &WhileOp, ctx: &Context, writer: &mut GlslWriter) -> Flow {
    let blocks = [op.before_block(ctx), op.after_block(ctx)];
    let mask = match writer.write_followed_loop(op.get_operation()) {
        true => None,
        false => Some(writer.write_while("true")),
    };
    for block in blocks {
        writer.write_block(ctx, block);
    }
    match mask {
        Some(mask) => writer.write_while_end(mask),
        None => writer.write_followed_loop_end(),
    }
    Flow::Falls
}

/// Forgets the variables that a block of `operation` may set, and returns the values of the others.
/// These hold in every block and after the operation.
fn held_around(operation: Ptr<Operation>, ctx: &Context, writer: &mut GlslWriter) -> HeldNumbers {
    let recorder = writer.recorder_mut();
    recorder.record_changes(changed_in(ctx, operation));
    recorder.held()
}

/// Returns the operands of all operations inside `operation` except loads. These include every
/// variable that is set there.
fn changed_in(ctx: &Context, operation: Ptr<Operation>) -> Vec<Value> {
    let mut changed = Vec::new();
    for block in blocks_of(ctx, operation) {
        for inner in block.deref(ctx).iter(ctx) {
            if inner.as_op::<LoadOp>(ctx).is_none() {
                changed.extend(inner.deref(ctx).operands());
            }
            changed.extend(changed_in(ctx, inner));
        }
    }
    changed
}

/// Returns whether `block` contains only its terminator.
fn is_empty(ctx: &Context, block: Ptr<BasicBlock>) -> bool {
    block.deref(ctx).iter(ctx).count() <= 1
}

/// Closes the innermost loop, whose body ended with `body`, and returns how control continues.
fn write_loop_end(writer: &mut GlslWriter, body: Flow) -> Flow {
    writer.write_line("}");
    let may_return = body != Flow::Falls;
    let recorder = writer.recorder_mut();
    recorder.record_loop_end(may_return);
    recorder.record_guards(may_return.then_some(Guard::Opaque));
    match may_return {
        true => Flow::MayReturn,
        false => Flow::Falls,
    }
}

/// Refuses blocks that yield values, which GLSL has no equivalent for. The earlier passes replace
/// them with variables.
fn refuse_forwarded(writer: &mut GlslWriter, value_count: usize) {
    if value_count > 0 {
        writer.write_refusal(Refusal::Operation("a block that yields values".into()));
    }
}
