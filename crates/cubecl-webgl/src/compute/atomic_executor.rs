//! Runs the atomic operations between the pieces of a kernel.

use core::ops::Range;
use std::sync::Arc;

use cubecl_server::server::ServerError;

use super::{
    atomic_drawer::{AtomicDrawer, AtomicPass, Level},
    census_taker::{CensusTaker, Numbers},
    page_recycler::PageRecycler,
    page_storage::SharedPage,
    request_sorter::RequestSorter,
    stage_linker::StageLinker,
};
use crate::{
    compiler::{AtomicKind, AtomicShader, NODE_CHILDREN, REQUEST_ASKED, Refusal},
    gl::{ALL_WORDS, GlError, Page, TEXEL_WORDS},
    launch::AtomicRoute,
};

/// Maximum number of texels used to claim words. If a binding has more words than this, words that
/// are a multiple of it apart share a texel, and their units wait for each other.
const MAX_CLAIM_TEXELS: u32 = 1 << 20;
/// Maximum number of rounds before the launch fails.
const MAX_ROUNDS: u32 = 1 << 16;
/// Maximum number of rounds between two checks for units that are still waiting.
const MAX_ROUND_CHUNK: u32 = 64;
/// Position of the state in a request.
const STATE_LANE: u32 = 3;

/// Runs atomic operations whose results are used.
#[derive(Debug)]
pub struct AtomicExecutor {
    recycler: Arc<PageRecycler>,
    linker: Arc<StageLinker>,
    drawer: AtomicDrawer,
    sorter: RequestSorter,
    census: CensusTaker,
}

/// Input of an atomic operation.
#[derive(Debug, Clone, Copy)]
pub struct AtomicInput<'a> {
    /// The units' requests, one texel per unit.
    pub requests: &'a SharedPage,
    /// Number of units.
    pub unit_count: u32,
    /// Page that holds the words.
    pub memory: Page,
    /// First texel of the binding in that page.
    pub first_texel: u32,
    /// Number of words in the binding.
    pub word_count: u32,
    /// The word all requests are for, if the host knows it.
    pub word: Option<u32>,
}

impl AtomicInput<'_> {
    /// Returns the range of words that the requests can be for.
    pub fn named_words(&self) -> Range<u32> {
        self.word.map_or(0..self.word_count, |word| word..word + 1)
    }
}

impl AtomicExecutor {
    /// Creates an executor that takes spare pages from `recycler` and programs from `linker`.
    pub fn new(recycler: Arc<PageRecycler>, linker: Arc<StageLinker>) -> Self {
        Self {
            drawer: AtomicDrawer::new(recycler.clone(), linker.clone()),
            sorter: RequestSorter::new(recycler.clone(), linker.clone()),
            census: CensusTaker::new(recycler.clone()),
            recycler,
            linker,
        }
    }

    /// Performs the operation `kind` for every request in `input`, as if one after the other in
    /// some order. The first word of each request is replaced with the old value of its word. Does
    /// nothing if all requests are for one word that is out of bounds.
    ///
    /// # Errors
    ///
    /// Fails if there is no memory for a page, if the driver rejects a shader, or if the units need
    /// too many rounds because they use the same word.
    pub fn execute(&self, kind: AtomicKind, input: &AtomicInput) -> Result<(), ServerError> {
        if input.named_words().end > input.word_count {
            return Ok(());
        }
        let route = AtomicRoute::new(kind, input.unit_count, input.word.is_some());
        log::debug!(
            "cubecl-webgl: {kind:?} of {} units on {} words as {route:?}",
            input.unit_count,
            input.named_words().len(),
        );
        match route {
            AtomicRoute::Turns => Ok(self.execute_turns(kind, input)?),
            AtomicRoute::Scan => Ok(self.execute_scan(kind, input)?),
            AtomicRoute::Sort => Ok(self.execute_sorted(kind, input)?),
            AtomicRoute::Rounds => self.execute_rounds(kind, input),
        }
    }
}

impl AtomicExecutor {
    fn execute_turns(&self, kind: AtomicKind, input: &AtomicInput) -> Result<(), GlError> {
        let requests = input.requests.page();
        let answers = self.recycler.take(requests.size)?;
        let pass = AtomicPass {
            targets: &[answers],
            sampled: &[requests, input.memory],
            own: [input.first_texel, 0, 0, 0],
            ..AtomicPass::new(AtomicShader::Turns(kind), input.unit_count)
        };
        self.drawer.draw_texels(&pass, input.unit_count)?;
        input.requests.replace(answers);
        self.store(input, &answers)
    }

    fn execute_rounds(&self, kind: AtomicKind, input: &AtomicInput) -> Result<(), ServerError> {
        let texels = input.word_count.next_power_of_two().min(MAX_CLAIM_TEXELS);
        let claims = self.drawer.take_texels(texels)?;
        let mut rounds = 0;
        let mut is_active = true;
        while is_active && rounds < MAX_ROUNDS {
            let chunk = rounds.clamp(1, MAX_ROUND_CHUNK);
            for _ in 0..chunk {
                self.execute_round(kind, input, &claims, texels - 1)?;
            }
            rounds += chunk;
            is_active = self.is_any_active(input)?;
        }
        self.recycler.recycle(claims);
        log::debug!("cubecl-webgl: {kind:?} took {rounds} rounds, with units left: {is_active}");
        match is_active {
            true => Err(Refusal::EndlessLaunch { run_count: rounds }.into()),
            false => Ok(()),
        }
    }

    /// Performs the request of one unit for each word that still has requests.
    fn execute_round(
        &self,
        kind: AtomicKind,
        input: &AtomicInput,
        claims: &Page,
        mask: u32,
    ) -> Result<(), GlError> {
        let requests = input.requests.page();
        let claim = AtomicPass {
            targets: &[*claims],
            sampled: &[requests],
            own: [0, mask, 0, 0],
            ..AtomicPass::new(AtomicShader::Claim, input.unit_count)
        };
        self.drawer.draw_points(&claim, ALL_WORDS)?;
        let answers = self.recycler.take(requests.size)?;
        let resolve = AtomicPass {
            targets: &[answers],
            sampled: &[requests, *claims, input.memory],
            own: [input.first_texel, mask, 0, 0],
            ..AtomicPass::new(AtomicShader::Resolve(kind), input.unit_count)
        };
        self.drawer.draw_texels(&resolve, input.unit_count)?;
        input.requests.replace(answers);
        self.store(input, &answers)
    }

    /// Writes the new values in `answers` to their words. The last answer for a word wins.
    fn store(&self, input: &AtomicInput, answers: &Page) -> Result<(), GlError> {
        let words = input.named_words();
        let lanes = words.start..words.end.min(words.start + TEXEL_WORDS);
        let lanes = lanes.map(|word| word % TEXEL_WORDS);
        let memory = (input.memory, input.first_texel);
        self.drawer
            .draw_answers(answers, input.unit_count, memory, lanes)
    }

    fn is_any_active(&self, input: &AtomicInput) -> Result<bool, GlError> {
        let states = Numbers {
            page: input.requests.page(),
            first_texel: 0,
            stride_texels: 1,
            lane: STATE_LANE,
            count: input.unit_count,
        };
        let census = self.linker.link_census()?;
        let greatest = self.census.take_greatest(&census, &states)?;
        Ok(greatest.is_some_and(|state| state >= REQUEST_ASKED.into()))
    }

    fn execute_scan(&self, kind: AtomicKind, input: &AtomicInput) -> Result<(), GlError> {
        let answers = self.scan(kind, input, &input.requests.page(), false)?;
        self.store(input, &answers)?;
        input.requests.replace(answers);
        Ok(())
    }

    fn execute_sorted(&self, kind: AtomicKind, input: &AtomicInput) -> Result<(), GlError> {
        let requests = input.requests.page();
        let sorted = self
            .sorter
            .sort(&requests, input.unit_count, input.word_count)?;
        let answers = self.scan(kind, input, &sorted, true)?;
        self.store(input, &answers)?;
        let deliver = AtomicPass {
            targets: &[requests],
            sampled: &[sorted, answers],
            ..AtomicPass::new(AtomicShader::Deliver, input.unit_count)
        };
        self.drawer.draw_points(&deliver, ALL_WORDS)?;
        for page in [sorted, answers] {
            self.recycler.recycle(page);
        }
        Ok(())
    }

    /// Returns a new page with the answer to each request. The requests must be sorted by word if
    /// `is_sorted`, and all for the same word otherwise.
    fn scan(
        &self,
        kind: AtomicKind,
        input: &AtomicInput,
        requests: &Page,
        is_sorted: bool,
    ) -> Result<Page, GlError> {
        let first = Level {
            page: *requests,
            node_count: input.unit_count,
        };
        let is_sorted = u32::from(is_sorted);
        let mut levels = vec![first];
        while let Some(level) = levels.last().filter(|it| it.node_count > NODE_CHILDREN) {
            let is_first = u32::from(levels.len() == 1);
            let own = [is_first, is_sorted, 0, 0];
            let above = self.drawer.draw_level(kind, level, own)?;
            levels.push(above);
        }
        let mut above = None;
        for level in levels[1..].iter().rev() {
            let own = [0, 0, u32::from(above.is_some()), 0];
            let before = self.drawer.take_texels(level.node_count)?;
            let pass = AtomicPass {
                targets: &[before],
                sampled: &[level.page, above.unwrap_or(level.page)],
                own,
                ..AtomicPass::new(AtomicShader::Fall(kind), level.node_count)
            };
            self.drawer.draw_texels(&pass, level.node_count)?;
            self.recycler.recycle(level.page);
            above
                .replace(before)
                .into_iter()
                .for_each(|page| self.recycler.recycle(page));
        }
        let answers = self.recycler.take(requests.size)?;
        let pass = AtomicPass {
            targets: &[answers],
            sampled: &[*requests, above.unwrap_or(*requests), input.memory],
            own: [1, is_sorted, u32::from(above.is_some()), input.first_texel],
            records: [0, 0, 0, input.word.unwrap_or(0)],
            ..AtomicPass::new(AtomicShader::Finish(kind), input.unit_count)
        };
        self.drawer.draw_texels(&pass, input.unit_count)?;
        above
            .into_iter()
            .for_each(|page| self.recycler.recycle(page));
        Ok(answers)
    }
}
