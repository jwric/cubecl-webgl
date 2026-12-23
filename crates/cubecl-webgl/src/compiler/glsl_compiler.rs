//! Compiles a kernel definition to a [`PhasedKernel`].

use cubecl_core::{
    codegen::KernelDump,
    post_processing::{
        checked_io::{CheckedIo, CheckedIoPass},
        minifloat::{
            Fp8Container, LowerMinifloatCast, LowerMinifloatCastPass, LowerMinifloatCompare,
            LowerMinifloatComparePass,
        },
        saturating::LowerSaturatingArithmeticPass,
        unroll::UnrollPass,
    },
};
use cubecl_environment::backtrace::BackTrace;
use cubecl_ir::{
    ContextExt,
    attributes::{ATTR_BUFFER_BINDING, BufferBindingAttr, FuncInterface},
    features::EnumSet,
    metadata::Info,
    pliron::{
        builtin::ops::{FuncOp, ModuleOp},
        operation::verify_operation,
        opts::dce::DCEPass,
        printable::Printable,
    },
    prelude::{AnalysisManager, Context, NestedOpsPass, Op, OpPass, Pass, Passes, Value},
    rewrite::{CanonicalizePass, LowerOpsPass, SimplifyOpsPass},
    settings::KernelSettings,
};
use cubecl_opt::passes::{
    annotate_buffer_visibility::AnnotateGlobalVisibilityPass, inst_combine::InstCombinePass,
    mem2reg::Mem2RegPass, sccp::SCCPPass, simple_cse::SimpleCSEPass, sroa::SROAPass,
    stack_move::RemoveStackMoves,
};
use cubecl_server::{
    compiler::CompilationError,
    kernel::{BufferIOAttr, KernelDefinition},
};
use itertools::Itertools;

use super::{
    GlslKernel, PhasedKernel, Phases, Refusal,
    glsl_writer::{GlslWriter, WrittenKernel},
    lower::LowerOpsGlslPass,
    piece_splitter::{CutSurvey, PieceSplitter},
};
use crate::host::{HostProgram, KeptOrder};

/// Largest number of lanes in a GLSL vector.
const MAX_LANES: usize = 4;
const WORD_BYTES: usize = 4;

/// Compiles kernels to GLSL ES 3.00.
#[derive(Clone, Debug, Default)]
pub struct GlslCompiler;

impl cubecl_core::Compiler for GlslCompiler {
    type Representation = PhasedKernel;
    type CompilationOptions = KeptOrder;

    fn compile(
        &mut self,
        kernel: KernelDefinition,
        order: &KeptOrder,
    ) -> Result<PhasedKernel, CompilationError> {
        let errors = kernel.body.pop_errors();
        if !errors.is_empty() {
            return Err(CompilationError::Validation {
                reason: errors.iter().map(ToString::to_string).join("\n"),
                backtrace: BackTrace::capture(),
            });
        }
        compile_valid(kernel, order)
    }

    fn buffer_io(kernel: &PhasedKernel) -> Option<Vec<BufferIOAttr>> {
        Some(kernel.io.clone())
    }

    fn extension(&self) -> &'static str {
        "glsl"
    }

    fn lang_tag(&self) -> &'static str {
        "glsl-es-300"
    }
}

/// Compiles `kernel`. `order` says how units see their own stores.
fn compile_valid(
    kernel: KernelDefinition,
    order: &KeptOrder,
) -> Result<PhasedKernel, CompilationError> {
    let KernelDefinition {
        body,
        info,
        settings,
    } = kernel;
    let (module, entry) = (body.state().module, body.state().entry_func);
    let mut ctx = body.into_context().expect("the scope should be unique");
    let reads_info = info.has_info();
    let dynamic_meta_word = info.dynamic_meta_offset / WORD_BYTES;
    ctx.set_aux_ty::<Info>(info);
    optimize(&mut ctx, module, &settings)?;

    let io = cubecl_core::ir::attributes::buffer_io_by_position(&ctx, entry);
    let block = entry.get_entry_block(&ctx);
    let is_alone = settings.cube_dim.num_elems() == 1;
    let written_by = |splitter| {
        let bindings = bindings(&ctx, entry);
        let mut writer = GlslWriter::new(bindings, io.len(), splitter, order.clone());
        writer.write_kernel(&ctx, block);
        writer
    };
    let mut splitter = PieceSplitter::new(CutSurvey::new(&ctx, block, is_alone, order));
    if splitter.survey().has_cuts() {
        // The values that several pieces need are only known once every piece is written.
        splitter = written_by(splitter).into_splitter().into_informed();
    }
    let mut writer = written_by(splitter);
    while writer.is_astray() {
        // Whether the host can really track a value also shows only once every piece is written.
        writer = written_by(writer.into_splitter().into_informed());
    }
    let written = writer.into_parts().map_err(refused)?;
    let kernel = GlslKernel {
        name: settings.kernel_name,
        cube_dim: settings.cube_dim,
        io,
        declarations: String::new(),
        body: String::new(),
        dynamic_meta_word,
        reads_info,
        phase_word_count: None,
        waits_within: written.waits_within,
        folds: written.folds.clone(),
        host: HostProgram::default(),
    };
    Ok(phased(kernel, written))
}

/// Builds the compiled kernel from `written`. The pieces take their other fields from `kernel`.
fn phased(kernel: GlslKernel, written: WrittenKernel) -> PhasedKernel {
    let phases = written.is_phased.then_some(Phases {
        steps: written.steps,
        state: written.state,
        shared_words: written.shared_words,
        unit_words: written.unit_words,
        request_words: written.request_words,
        phase_word_count: written.phase_word_count,
    });
    let own_bindings = phases.iter().flat_map(|phases| {
        let kept = [phases.shared_words, phases.unit_words, phases.request_words];
        let kept_count = kept.iter().filter(|words| **words > 0).count();
        let count = kept_count + phases.state.plane_count() as usize;
        core::iter::repeat_n(BufferIOAttr::ReadWrite, count)
    });
    let piece_io = kernel.io.iter().copied().chain(own_bindings).collect_vec();
    let pieces = written.pieces.into_iter().zip(1..).map(|(piece, number)| {
        let name = match &phases {
            Some(_) => format!("{}_{number}", kernel.name),
            None => kernel.name.clone(),
        };
        GlslKernel {
            name,
            io: piece_io.clone(),
            declarations: piece.declarations,
            body: piece.body,
            phase_word_count: phases.as_ref().map(|phases| phases.phase_word_count),
            host: piece.recorder.into_program(),
            ..kernel.clone()
        }
    });
    PhasedKernel {
        pieces: pieces.collect(),
        name: kernel.name.clone(),
        cube_dim: kernel.cube_dim,
        reads_info: kernel.reads_info,
        dynamic_meta_word: kernel.dynamic_meta_word,
        shared_bytes: written.shared_bytes,
        io: kernel.io,
        phases,
    }
}

/// Runs the optimization and lowering passes on `module`, so that only operations the writer
/// supports remain.
fn optimize(
    ctx: &mut Context,
    module: ModuleOp,
    settings: &KernelSettings,
) -> Result<(), CompilationError> {
    let module_op = module.get_operation();
    let dump = KernelDump::new(&settings.kernel_name);
    dump.write("initial.plir", || module_op.disp(ctx).to_string());
    verify_operation(module_op, ctx)?;

    let mut analyses = AnalysisManager::default();
    analyses.set_config(dump.pass_config());
    let mut passes = OpPass::<ModuleOp, Passes>::default();
    passes.add_pass(NestedOpsPass::new(function_passes(settings)));
    passes.add_pass(AnnotateGlobalVisibilityPass);
    passes.run(module_op, ctx, &mut analyses)?;
    Ok(verify_operation(module_op, ctx)?)
}

fn function_passes(settings: &KernelSettings) -> OpPass<FuncOp, Passes> {
    let mut passes = OpPass::<FuncOp, Passes>::default();
    passes.add_pass(LowerOpsPass::default());
    passes.add_pass(SROAPass);
    passes.add_pass(CheckedIoPass::new(CheckedIo::new(
        settings.execution_mode,
        settings.kernel_name.clone(),
    )));
    passes.add_pass(UnrollPass::new(MAX_LANES));
    passes.add_pass(LowerMinifloatCastPass::new(LowerMinifloatCast::new(
        EnumSet::empty(),
        Fp8Container::Words,
    )));
    passes.add_pass(LowerMinifloatComparePass::new(LowerMinifloatCompare::new(
        Fp8Container::Words,
    )));
    passes.add_pass(LowerOpsGlslPass::default());
    passes.add_pass(LowerSaturatingArithmeticPass::default());

    passes.add_pass(SCCPPass);
    passes.add_pass(InstCombinePass::default());
    passes.add_pass(SimpleCSEPass::without_memory());
    passes.add_pass(SimplifyOpsPass::default());
    passes.add_pass(DCEPass);
    passes.add_pass(Mem2RegPass);
    passes.add_pass(RemoveStackMoves);
    passes.add_pass(DCEPass);
    passes.add_pass(SROAPass);
    // Constants found by the passes above may free more variables.
    passes.add_pass(Mem2RegPass);
    passes.add_pass(SROAPass);
    passes.add_pass(SCCPPass);
    passes.add_pass(SimpleCSEPass::with_memory());
    passes.add_pass(SimplifyOpsPass::default());
    passes.add_pass(CanonicalizePass::default());
    passes.add_pass(DCEPass);
    passes
}

/// Returns the pointer and position of each binding of `entry`.
fn bindings(ctx: &Context, entry: FuncOp) -> Vec<(Value, usize)> {
    let block = entry.get_entry_block(ctx);
    let arguments = block.deref(ctx).arguments().collect_vec();
    let position = |argument: usize| {
        let binding =
            entry.get_arg_attr::<BufferBindingAttr>(ctx, argument, &ATTR_BUFFER_BINDING)?;
        Some(binding.buffer_pos)
    };
    let numbered = arguments.into_iter().enumerate();
    numbered
        .filter_map(|(argument, value)| Some((value, position(argument)?)))
        .collect()
}

/// Returns the error for a kernel refused for `refusals`, with the first one leading the message.
fn refused(refusals: Vec<Refusal>) -> CompilationError {
    let others = refusals.iter().skip(1).unique();
    let others = others.map(|refusal| format!("; nor {refusal}")).join("");
    let first = refusals.first().map_or(String::new(), ToString::to_string);
    CompilationError::UnsupportedInstruction {
        reason: format!("cubecl-webgl does not support {first}{others}"),
        backtrace: BackTrace::capture(),
    }
}
