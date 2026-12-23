#!/usr/bin/env node
// Runs CubeCL's test suite and the tests of cubecl-webgl in a browser.
import { drive, isRenderer } from './driver/drive.mjs';
import { BROWSER, readOptions, readSettings } from './driver/options.mjs';
import { startTask } from './driver/report.mjs';

/** Tests that cannot run in a page, and why. */
const NOT_RUNNABLE = [
  [/::test_launch_(shape|stride|usize)_past_the_address_type_is_refused$/, 'they pass a value past 32 bits, which a `usize` of wasm32 cannot hold'],
  [/::test_launch_(expansion_panic_|buffer_len_beyond_the_handle_panics$)/, 'they catch a panic, which ends a wasm module'],
  [/::test_a_group_of_one_device_runs_its_collectives$/, 'CubeCL runs collectives on a thread of the device'],
  [/::test_read_lazy_holds_its_source$/, 'a lazy read copies at once on wasm, and keeps nothing'],
  [/::test_kernel_load_file$/, 'there is no file system'],
  [/^tests::fuzz::tests::(plain_kernels|kernels_with_barriers|some_order)_/, 'fuzz.mjs runs them'],
];

const { set, filter, verbose, ...options } = readOptions({
  ...BROWSER,
  filter: { type: 'string', default: '' },
  set: { type: 'string', multiple: true, default: [] },
  verbose: { type: 'boolean', default: false },
});
const { browser, gpu, where } = options;
const skip = NOT_RUNNABLE.map(([pattern]) => pattern.source).join('|');

const suite = startTask('suite', { browser, gpu, where, filter, set: set.join(' ') });
const results = [];
const renderers = new Set();
let total = 0;
let running = null;

function finish(result) {
  running = null;
  results.push(result);
  const { name, outcome, message, ms } = result;
  if (outcome === 'failed') {
    const reason = verbose ? message : message.split('\n    at ')[0].slice(0, 1500);
    console.log(`FAILED ${name}: ${reason}`);
    suite.event('failed', { test: name, why: reason });
  } else if (verbose) {
    console.log(`${outcome} ${name}${ms === undefined ? '' : ` ${ms.toFixed(0)} ms`}`);
  }
}

const listeners = {
  tests({ names, agent }) {
    total = names.filter((name) => name.includes(filter)).length;
    console.log(`${total} tests, ${agent}`);
  },
  start(test) {
    running = test;
    suite.progress(results.length, total, test.name);
  },
  end(result) {
    if (result.renderer) renderers.add(result.renderer);
    for (const note of result.notes ?? []) console.log(note);
    finish(result);
  },
  broken: ({ message }) => console.log(`error outside of a test: ${message}`),
  done() {},
};

// A test that hangs or takes the browser down fails, and another browser goes on after it.
for (;;) {
  const from = results.length ? results.at(-1).index + 1 : 0;
  const query = { task: 'suite', where, filter, skip, from, ...readSettings(set) };
  const how = await drive({ ...options, query, hear: (message) => listeners[message.kind](message) });
  if (how === 'done') break;
  if (!running) {
    console.log(`the browser ${how} outside of a test`);
    process.exitCode = 1;
    break;
  }
  finish({ ...running, outcome: 'failed', message: `the browser ${how}` });
}

const count = (outcome) => results.filter((result) => result.outcome === outcome).length;
const [passed, failed, ignored, skipped] = ['passed', 'failed', 'ignored', 'skipped'].map(count);
for (const [pattern, why] of NOT_RUNNABLE) {
  const names = results.map(({ name }) => name).filter((name) => pattern.test(name));
  if (names.length) console.log(`skipped, as ${why}:\n  ${names.join('\n  ')}`);
}
console.log(`${passed} passed, ${failed} failed, ${ignored} ignored, ${skipped} skipped, ${browser} on ${[...renderers].join(', ')}`);

const isRightGpu = renderers.size > 0 && [...renderers].every((renderer) => isRenderer(renderer, gpu));
if (!isRightGpu) console.log(`the tests did not run on ${gpu}`);
if (failed || !isRightGpu) process.exitCode = 1;
suite.progress(results.length, total);
suite.metric('passed', passed);
suite.metric('failed', failed);
suite.metric('ignored', ignored);
suite.metric('skipped', skipped);
suite.end(process.exitCode && `${failed} failed, on ${[...renderers].join(', ') || 'no GPU'}`);
