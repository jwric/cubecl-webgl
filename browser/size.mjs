#!/usr/bin/env node
// Prints the size of a page that runs one kernel, and times it up to its first result.
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { cpus, loadavg } from 'node:os';
import { join } from 'node:path';
import { promisify } from 'node:util';
import { brotliCompress, gzip } from 'node:zlib';
import { drive, isRenderer, pairGpus } from './driver/drive.mjs';
import { BROWSER, readOptions } from './driver/options.mjs';
import { startTask } from './driver/report.mjs';

/** The pages in `first-result-<name>`, by what is compiled into them. */
const PAGES = {
  webgl2: 'WebGL2',
  choice: 'WebGL2 through ChosenClient',
  webgpu: 'WebGL2 and WebGPU',
  stores: "WebGL2 and CubeCL's stores on disk",
};
/** The pages that are timed, as shipped: built for size. */
const TIMED = ['webgl2', 'choice', 'webgpu'];
/** What the kernel leaves in its last element. */
const LAST_VALUE = 1023 * 3 + 1;

const { browser, where, pages, webgpu, ...options } = readOptions({
  ...BROWSER,
  gpu: { type: 'string' },
  where: { type: 'string', default: 'page' },
  webgpu: { type: 'string' },
  runs: { type: 'string', default: '5' },
});
const gpu = options.gpu ?? webgpu ?? BROWSER.gpu.default;
const runs = Number(options.runs);

function fail(why) {
  console.log(why);
  process.exitCode = 1;
}

const formatMb = (bytes) => (bytes.length / 1e6).toFixed(2);
const row = (label, ...cells) => console.log(`${label.padEnd(48)}${cells.map((cell) => cell.padStart(14)).join('')}`);

/** A row of the table: the size of a module as it is, with gzip and with brotli. */
async function measure(label, file) {
  const bytes = await readFile(file);
  const compressed = await Promise.all([promisify(gzip)(bytes, { level: 9 }), promisify(brotliCompress)(bytes)]);
  return [label, ...[bytes, ...compressed].map(formatMb)];
}

const sizes = [];
for (const [name, description] of Object.entries(PAGES)) {
  for (const [suffix, profile] of [['', 'release'], ['-small', 'small']]) {
    const file = join(pages, `first-result-${name}${suffix}`, 'module_bg.wasm');
    if (existsSync(file)) sizes.push(measure(`${description}, ${profile}`, file));
  }
}
row('MB', 'module', 'gzip', 'brotli');
for (const cells of await Promise.all(sizes)) row(...cells);

const task = startTask('first result', { browser, gpu, webgpu, where });
const found = Object.fromEntries(TIMED.map((name) => [name, []]));

/** Loads a page once, in a new browser without caches. */
async function time(name) {
  const isOnWebGpu = name === 'webgpu' && !!webgpu;
  const listeners = {
    result(result) {
      // Without a WebGL2 context, it was WebGPU that computed.
      const isRightDevice = isOnWebGpu ? !result.renderer : isRenderer(result.renderer, gpu);
      if (!isRightDevice) fail(`${name} ran on ${result.renderer ?? 'WebGPU'}`);
      if (result.value !== LAST_VALUE) fail(`${name} computed ${result.value}, not ${LAST_VALUE}`);
      found[name].push(result);
    },
    broken: ({ message }) => fail(`${name}: ${message}`),
    done() {},
  };
  const gpus = isOnWebGpu ? pairGpus({ browser, gpu, webgpu }) : { gpu };
  const query = { task: 'first_result', where, module: `first-result-${name}-small` };
  const how = await drive({ browser, pages, ...gpus, query, hear: (message) => listeners[message.kind](message) });
  if (how !== 'done') fail(`${name}: the browser ${how}`);
}

// The pages take turns, so that other load falls on all alike.
for (let run = 0; run < runs; run++) {
  for (const name of TIMED) await time(name);
  task.progress(run + 1, runs);
}

const STEPS = ['script', 'module', 'first_result', 'second_result'];
console.log(`\n${browser} on ${gpu}, load ${loadavg()[0].toFixed(0)} on ${cpus().length} threads`);
row(`ms since the page was requested, median of ${runs}`, 'ran on', 'script', 'module ready', 'first result', 'second result');
for (const [name, results] of Object.entries(found)) {
  if (!results.length) continue;
  const median = (step) => results.map(({ times }) => times[step]).sort((a, b) => a - b)[results.length >> 1];
  row(PAGES[name], results[0].renderer ? 'WebGL2' : 'WebGPU', ...STEPS.map((step) => median(step).toFixed(0)));
  const page = startTask(name, {}, task);
  for (const step of STEPS) page.metric(step, median(step), 'ms');
  page.end();
}
task.end(process.exitCode && 'a run was not right');
