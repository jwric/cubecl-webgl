#!/usr/bin/env node
// Runs random programs in a browser and compares what they leave with an interpreter.
import { drive, isRenderer } from './driver/drive.mjs';
import { BROWSER, readOptions, readSettings } from './driver/options.mjs';
import { startTask } from './driver/report.mjs';

/** The test that generates each kind of program. */
const TESTS = {
  plain: 'plain_kernels_leave_what_the_interpreter_does',
  barriers: 'kernels_with_barriers_leave_what_the_interpreter_does',
  atomics: 'some_order_explains_what_atomics_return',
  both: 'some_order_explains_what_atomics_return_between_barriers',
};
/** How many programs run between two reports. A hang or a wrong program ends its block. */
const BLOCK = 5;

const options = readOptions({
  ...BROWSER,
  kinds: { type: 'string', default: Object.keys(TESTS).join() },
  programs: { type: 'string', default: '1000' },
  first: { type: 'string', default: '0' },
  jobs: { type: 'string', default: '1' },
  shrink: { type: 'boolean', default: true },
  set: { type: 'string', multiple: true, default: [] },
});
const { browser, gpu, where, pages } = options;
const [first, programs, jobs] = [options.first, options.programs, options.jobs].map(Number);
const end = first + programs;
const settings = { ...readSettings(options.set), ...(!options.shrink && { CUBECL_WEBGL_FUZZ_SHRINK: '0' }) };

async function run(kind) {
  const task = startTask('random programs', { kind, first_seed: first, browser, gpu, where });
  const total = { ran: 0, wrong: 0, refused: 0, open: 0, packed: 0 };
  const renderers = new Set();
  const start = performance.now();
  let next = first;
  const fail = (seed, why) => {
    total.wrong += 1;
    console.log(`WRONG ${kind} from seed ${seed}: ${why}`);
    task.event('wrong', { seed, why });
  };
  const listeners = {
    start: ({ seed }) => { next = seed; },
    programs({ seed, next: following, tally, error, renderer }) {
      next = following;
      task.progress(Math.min(next, end) - first, programs, `seed ${next}`);
      if (renderer) renderers.add(renderer);
      if (error) {
        fail(seed, error);
        return;
      }
      const [ran, refused, open, packed] = tally;
      total.ran += ran;
      total.refused += refused;
      total.open += open;
      total.packed += packed;
    },
    broken: ({ message }) => console.log(`error outside of a program: ${message}`),
    done() {},
  };
  while (next < end) {
    const query = { task: 'fuzz', where, test: `tests::fuzz::tests::${TESTS[kind]}`, first: next, count: end - next, block: BLOCK, ...settings };
    const how = await drive({ browser, gpu, pages, query, hear: (message) => listeners[message.kind](message) });
    if (how === 'done') break;
    fail(next, `the browser ${how}`);
    next += BLOCK;
  }

  const seconds = ((performance.now() - start) / 1000).toFixed(0);
  const { ran, wrong, refused, open, packed } = total;
  const names = [...renderers].join(', ') || 'no GPU';
  console.log(`${kind}: ${ran} programs ran, ${wrong} wrong, ${refused} refused, ${open} open, ${packed} with a packed log, in ${seconds} s, ${browser} on ${names}`);
  const isRightGpu = renderers.size > 0 && [...renderers].every((renderer) => isRenderer(renderer, gpu));
  if (!isRightGpu) console.log(`the programs did not run on ${gpu}`);
  if (wrong || !isRightGpu) process.exitCode = 1;
  for (const [name, value] of Object.entries(total)) task.metric(name, value);
  task.end((wrong || !isRightGpu) && `${wrong} wrong, on ${names}`);
}

const kinds = options.kinds.split(',');
const unknown = kinds.find((kind) => !TESTS[kind]);
if (unknown) throw new Error(`${unknown} is not one of the kinds ${Object.keys(TESTS).join(', ')}`);
await Promise.all(Array.from({ length: jobs }, async () => {
  while (kinds.length) await run(kinds.shift());
}));
