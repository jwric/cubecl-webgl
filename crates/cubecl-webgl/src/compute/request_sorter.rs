//! Sorts atomic requests by the index of their word.

use std::sync::Arc;

use super::{
    atomic_drawer::{AtomicDrawer, AtomicPass, Level},
    page_recycler::PageRecycler,
    stage_linker::StageLinker,
};
use crate::{
    compiler::{AtomicShader, DIGIT_BITS, DIGIT_TEXELS, NODE_CHILDREN},
    gl::{ALL_WORDS, GlError, Page},
};

/// A stable radix sort of atomic requests that starts with the lowest digit of the word index.
///
/// In each pass, the new position of a request is the number of requests with a lower digit plus
/// the number of earlier requests with the same digit. Both come from a tree of digit counts over
/// blocks of requests.
#[derive(Debug)]
pub struct RequestSorter {
    recycler: Arc<PageRecycler>,
    drawer: AtomicDrawer,
}

impl RequestSorter {
    /// Creates a sorter that takes spare pages from `recycler` and programs from `linker`.
    pub fn new(recycler: Arc<PageRecycler>, linker: Arc<StageLinker>) -> Self {
        Self {
            drawer: AtomicDrawer::new(recycler.clone(), linker),
            recycler,
        }
    }

    /// Returns a new page with the first `count` requests sorted by word index, which must be below
    /// `word_count`. Requests for the same word stay in unit order. Units without a request are
    /// sorted as if they used the first word.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::OutOfMemory`] if there is no memory for a page, and [`GlError::Shader`]
    /// if the driver rejects a shader.
    pub fn sort(&self, requests: &Page, count: u32, word_count: u32) -> Result<Page, GlError> {
        let mut sorted = self.recycler.take(requests.size)?;
        let mut spare = self.recycler.take(requests.size)?;
        let gather = AtomicPass::new(AtomicShader::Gather, count);
        self.drawer.draw_texels(
            &AtomicPass {
                targets: &[sorted],
                sampled: &[*requests],
                ..gather
            },
            count,
        )?;
        for first_bit in digits_of(word_count) {
            self.sort_digit(&sorted, &spare, count, first_bit)?;
            core::mem::swap(&mut sorted, &mut spare);
        }
        self.recycler.recycle(spare);
        Ok(sorted)
    }
}

impl RequestSorter {
    /// Writes the first `count` requests to `sorted`, ordered by the digit of the word index that
    /// starts at bit `first_bit`.
    fn sort_digit(
        &self,
        requests: &Page,
        sorted: &Page,
        count: u32,
        first_bit: u32,
    ) -> Result<(), GlError> {
        let own = [first_bit, 0, 0, 0];
        let first = self.draw_counts(AtomicShader::Count, requests, count, own)?;
        let mut levels = vec![first];
        while let Some(level) = levels.last().filter(|it| it.node_count > NODE_CHILDREN) {
            let above =
                self.draw_counts(AtomicShader::Tally, &level.page, level.node_count, own)?;
            levels.push(above);
        }
        let mut above: Option<Page> = None;
        for level in levels.iter().rev() {
            let texels = level.node_count * DIGIT_TEXELS;
            let before = self.drawer.take_texels(texels)?;
            let pass = AtomicPass {
                targets: &[before],
                sampled: &[level.page, above.unwrap_or(level.page)],
                own: [0, 0, u32::from(above.is_some()), 0],
                ..AtomicPass::new(AtomicShader::Precede, level.node_count)
            };
            self.drawer.draw_texels(&pass, texels)?;
            self.recycler.recycle(level.page);
            above
                .replace(before)
                .into_iter()
                .for_each(|page| self.recycler.recycle(page));
        }
        let before = above.unwrap_or(first.page);
        let pass = AtomicPass {
            targets: &[*sorted],
            sampled: &[*requests, before],
            own,
            ..AtomicPass::new(AtomicShader::Move, count)
        };
        self.drawer.draw_points(&pass, ALL_WORDS)?;
        self.recycler.recycle(before);
        Ok(())
    }

    /// Counts how often each digit occurs in each block of `below`, which has `count` requests or
    /// nodes. Returns the counts as a new level.
    fn draw_counts(
        &self,
        shader: AtomicShader,
        below: &Page,
        count: u32,
        own: [u32; 4],
    ) -> Result<Level, GlError> {
        let node_count = count.div_ceil(NODE_CHILDREN);
        let texels = node_count * DIGIT_TEXELS;
        let page = self.drawer.take_texels(texels)?;
        let pass = AtomicPass {
            targets: &[page],
            sampled: &[*below],
            own,
            ..AtomicPass::new(shader, count)
        };
        self.drawer.draw_texels(&pass, texels)?;
        Ok(Level { page, node_count })
    }
}

/// Returns the first bit of each digit needed for numbers below `end`.
fn digits_of(end: u32) -> impl Iterator<Item = u32> {
    let bits = u32::BITS - end.saturating_sub(1).leading_zeros();
    (0..bits).step_by(DIGIT_BITS as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_have_only_the_digits_the_greatest_needs() {
        let digits = |end| digits_of(end).collect::<Vec<_>>();
        assert_eq!(digits(1), Vec::<u32>::new());
        assert_eq!(digits(16), [0]);
        assert_eq!(digits(17), [0, 4]);
        assert_eq!(digits(u32::MAX).len(), 8);
    }
}
