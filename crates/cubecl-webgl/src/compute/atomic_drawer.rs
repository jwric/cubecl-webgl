//! Runs the shaders that implement atomic operations.

use std::sync::Arc;

use super::{page_recycler::PageRecycler, stage_linker::StageLinker};
use crate::{
    compiler::{ATOMIC_ROWS, AtomicKind, AtomicShader, NODE_CHILDREN},
    gl::{
        ALL_WORDS, BlendKind, GlDevice, GlError, Page, PageSize, TEXEL_BYTES, TEXEL_WORDS,
        TexelRange, WordMask,
    },
};

/// Draws with [`AtomicShader`]s.
#[derive(Debug)]
pub struct AtomicDrawer {
    recycler: Arc<PageRecycler>,
    linker: Arc<StageLinker>,
}

/// One draw with an [`AtomicShader`].
#[derive(Debug, Clone, Copy)]
pub struct AtomicPass<'a> {
    /// Shader to use.
    pub shader: AtomicShader,
    /// Render targets.
    pub targets: &'a [Page],
    /// Pages to sample, by texture unit.
    pub sampled: &'a [Page],
    /// Number of nodes, requests or records the shader reads.
    pub count: u32,
    /// Position in its texel of the word that each point writes.
    pub lane: u32,
    /// Parameters specific to the shader.
    pub own: [u32; TEXEL_WORDS as usize],
    /// Parameters that describe the records of a log.
    pub records: [u32; TEXEL_WORDS as usize],
}

/// One level of a tree over units or records.
#[derive(Debug, Clone, Copy)]
pub struct Level {
    /// Page that holds the nodes. A node takes one texel, or several in a tree of digit counts.
    pub page: Page,
    /// Number of nodes.
    pub node_count: u32,
}

impl AtomicPass<'_> {
    /// Creates a draw of `shader` over `count` nodes, requests or records. All other fields are
    /// empty or zero.
    pub fn new(shader: AtomicShader, count: u32) -> Self {
        Self {
            shader,
            targets: &[],
            sampled: &[],
            count,
            lane: 0,
            own: [0; _],
            records: [0; _],
        }
    }
}

impl AtomicDrawer {
    /// Creates a drawer that takes spare pages from `recycler` and programs from `linker`.
    pub fn new(recycler: Arc<PageRecycler>, linker: Arc<StageLinker>) -> Self {
        Self { recycler, linker }
    }

    /// Draws the points of `pass`, writing only the words selected by `mask`.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::Shader`] if the driver rejects the shader.
    pub fn draw_points(&self, pass: &AtomicPass, mask: WordMask) -> Result<(), GlError> {
        self.bind(pass)?;
        self.device().draw_points(pass.count, mask);
        Ok(())
    }

    /// Draws the first `texel_count` texels of the target of `pass`.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::Shader`] if the driver rejects the shader.
    pub fn draw_texels(&self, pass: &AtomicPass, texel_count: u32) -> Result<(), GlError> {
        let texels = TexelRange {
            start: 0,
            end: texel_count,
        };
        self.draw_range(pass, texels)
    }

    /// Draws the texels `texels` of the target of `pass`.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::Shader`] if the driver rejects the shader.
    pub fn draw_range(&self, pass: &AtomicPass, texels: TexelRange) -> Result<(), GlError> {
        self.bind(pass)?;
        self.device().draw_texels(texels, ALL_WORDS);
        Ok(())
    }

    /// Clears the first `texel_count` texels of the targets of `pass` and blends its points into
    /// them.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::Shader`] if the driver rejects the shader.
    pub fn draw_blended(
        &self,
        pass: &AtomicPass,
        texel_count: u32,
        blend: BlendKind,
    ) -> Result<(), GlError> {
        self.bind(pass)?;
        self.device().clear_floats(pass.targets.len(), texel_count);
        self.device().draw_blended(pass.count, blend);
        Ok(())
    }

    /// Combines the nodes of `level` with `kind` into the next level of the tree, on a new page.
    /// `own` holds the shader's own parameters.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::OutOfMemory`] if there is no memory for the page, and [`GlError::Shader`]
    /// if the driver rejects the shader.
    pub fn draw_level(
        &self,
        kind: AtomicKind,
        level: &Level,
        own: [u32; TEXEL_WORDS as usize],
    ) -> Result<Level, GlError> {
        let node_count = level.node_count.div_ceil(NODE_CHILDREN);
        let page = self.take_texels(node_count)?;
        let pass = AtomicPass {
            targets: &[page],
            sampled: &[level.page],
            own,
            ..AtomicPass::new(AtomicShader::Rise(kind), level.node_count)
        };
        self.draw_texels(&pass, node_count)?;
        Ok(Level { page, node_count })
    }

    /// Writes the new values in the first `count` texels of `answers` to their words. The binding
    /// starts at texel `first_texel` of the page `memory`. If several answers are for the same
    /// word, the last one wins. `lanes` lists the positions within a texel that the words can have.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::Shader`] if the driver rejects the shader.
    pub fn draw_answers(
        &self,
        answers: &Page,
        count: u32,
        (memory, first_texel): (Page, u32),
        lanes: impl Iterator<Item = u32>,
    ) -> Result<(), GlError> {
        for lane in lanes {
            let pass = AtomicPass {
                targets: &[memory],
                sampled: &[*answers],
                lane,
                own: [first_texel, 0, 0, 0],
                ..AtomicPass::new(AtomicShader::Store, count)
            };
            let mask: WordMask = core::array::from_fn(|word| word as u32 == lane);
            self.draw_points(&pass, mask)?;
        }
        Ok(())
    }

    /// Takes a spare page with at least `texel_count` texels.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::OutOfMemory`] if there is no memory for it.
    pub fn take_texels(&self, texel_count: u32) -> Result<Page, GlError> {
        self.recycler
            .take(PageSize::from_bytes(u64::from(texel_count) * TEXEL_BYTES))
    }
}

impl AtomicDrawer {
    fn device(&self) -> &Arc<GlDevice> {
        self.recycler.device()
    }

    /// Binds the program, targets, textures and parameters of `pass`.
    fn bind(&self, pass: &AtomicPass) -> Result<(), GlError> {
        let shader = self.linker.link_atomic(pass.shader)?;
        self.device().bind_targets(pass.targets);
        for (unit, page) in (0..).zip(pass.sampled) {
            self.device().bind_sampled(unit, page);
        }
        let size = pass.targets[0].size;
        let target = [size.width_texels, size.height_texels, pass.count, pass.lane];
        let rows: [[u32; 4]; ATOMIC_ROWS] = [target, pass.own, pass.records];
        shader.program.bind(rows.as_flattened())
    }
}
