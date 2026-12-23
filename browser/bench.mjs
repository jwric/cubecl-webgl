#!/usr/bin/env node
// Times the kernels of benchmarks/src/bin/kernels.rs in a browser: on WebGL2 against plain Rust in
// wasm or, with --webgpu, on WebGL2 against CubeCL's WebGPU runtime.
import { cpus, loadavg } from 'node:os';
import { drive, isRenderer, pairGpus } from './driver/drive.mjs';
import { BROWSER, readOptions } from './driver/options.mjs';
import { startTask } from './driver/report.mjs';

/** The columns after a kernel's name, which takes up to 34 characters. */
const NAME_WIDTH = 34;
const COLUMNS = ['device', 'in_row', 'asked', 'one_thread', 'all_threads', 'over_one', 'over_all', 'first_run', 'wrong'];

const { browser, where, pages, webgpu, ...options } = readOptions({
  ...BROWSER,
  gpu: { type: 'string' },
  webgpu: { type: 'string' },
  rounds: { type: 'string', default: '3' },
});
const gpu = options.gpu ?? webgpu ?? BROWSER.gpu.default;

function fail(why) {
  console.log(why);
  process.exitCode = 1;
}

/** The times in a line about a kernel, or nothing for any other line. */
function readKernel(line) {
  const numbers = line.slice(NAME_WIDTH).trim().split(/\s+/).map((word) => (word.startsWith('NaN') ? null : parseFloat(word)));
  if (numbers.length !== COLUMNS.length || numbers.some(Number.isNaN)) return null;
  return { name: line.slice(0, NAME_WIDTH).trim(), ...Object.fromEntries(COLUMNS.map((column, at) => [column, numbers[at]])) };
}

/** Runs the kernels of `module` on `runtime` once. Returns the last message of the page, or nothing. */
async function run(module, runtime, hasCpu, gpus) {
  let found = null;
  const listeners = {
    line() {},
    kernels: (message) => { found = message; },
    broken: ({ message }) => fail(`error outside of a kernel: ${message}`),
    done() {},
  };
  const query = { task: 'kernels', where, module, runtime, has_cpu: hasCpu };
  const how = await drive({ browser, pages, ...gpus, query, silence_s: 600, hear: (message) => listeners[message.kind](message) });
  if (how !== 'done') fail(`the browser ${how}`);
  if (found?.error) fail(found.error);
  return found;
}

/** Times WebGL2 against plain Rust compiled to wasm, without and with SIMD. */
async function againstCpu() {
  for (const module of ['kernels', 'kernels-simd']) {
    const task = startTask(module, { browser, gpu, where });
    const found = await run(module, 'WebGL2', true, { gpu });
    if (!found || !isRenderer(found.renderer, gpu)) fail(`the kernels did not run on ${gpu}`);
    console.log(`\n${module}, ${browser} on ${found?.renderer}\n${found?.lines.join('\n')}`);
    for (const { name, wrong, ...times } of (found?.lines ?? []).map(readKernel).filter(Boolean)) {
      const kernel = startTask(name, {}, task);
      for (const time of ['device', 'in_row', 'asked', 'one_thread', 'first_run']) kernel.metric(time, times[time], 'ms');
      kernel.end(wrong && `${wrong} values are wrong`);
      if (wrong) fail(`${name}: ${wrong} values are wrong`);
    }
    task.end(process.exitCode && 'a run was not right');
  }
}

const RUNTIMES = ['WebGL2', 'WebGPU'];
const formatMs = (ms) => (ms < 0.1 ? ms.toFixed(3) : ms < 10 ? ms.toFixed(2) : ms.toFixed(ms < 100 ? 1 : 0));

/** Whether a run was on the runtime and GPU asked for. Firefox does not name its WebGPU adapter. */
function isOn(runtime, message) {
  if (!message?.device?.startsWith(`${runtime} on`)) return false;
  if (runtime === 'WebGL2') return isRenderer(message.renderer, gpu);
  return browser === 'firefox' || message.device.toLowerCase().includes(webgpu);
}

/** Times WebGL2 against WebGPU, which take turns so that other load falls on both alike. */
async function againstWebGpu() {
  const gpus = { WebGL2: { gpu }, WebGPU: pairGpus({ browser, gpu, webgpu }) };
  const rounds = Number(options.rounds);
  const task = startTask('both runtimes', { browser, gpu, webgpu, where });
  /** The times of each round, by kernel and runtime. */
  const found = new Map();
  for (let round = 0; round < rounds; round++) {
    for (const runtime of round % 2 ? RUNTIMES.toReversed() : RUNTIMES) {
      const before = loadavg()[0].toFixed(0);
      const message = await run('kernels-webgpu', runtime, false, gpus[runtime]);
      console.log(`round ${round + 1}, ${message?.device}, load ${before} to ${loadavg()[0].toFixed(0)} on ${cpus().length} threads`);
      if (!isOn(runtime, message)) fail(`the kernels did not run on ${runtime} on ${gpus[runtime].webgpu ?? gpu}`);
      for (const { name, ...times } of (message?.lines ?? []).map(readKernel).filter(Boolean)) {
        if (times.wrong) fail(`${name} on ${runtime}: ${times.wrong} values are wrong`);
        if (!found.has(name)) found.set(name, { WebGL2: [], WebGPU: [] });
        found.get(name)[runtime].push(times);
      }
    }
    task.progress(round + 1, rounds);
  }

  console.log(`\nms, lowest to highest of ${rounds} rounds, and the ratio of the lowest\n${'kernel'.padEnd(NAME_WIDTH)} ${'time'.padEnd(10)} ${'WebGL2'.padStart(16)} ${'WebGPU'.padStart(16)} ${'ratio'.padStart(7)}`);
  for (const [name, times] of found) {
    const kernel = startTask(name, {}, task);
    for (const column of ['device', 'in_row', 'asked', 'first_run']) {
      const [webGl, webGpu] = RUNTIMES.map((runtime) => times[runtime].map((round) => round[column]).sort((a, b) => a - b));
      const range = (sorted) => (sorted.length ? `${formatMs(sorted[0])} to ${formatMs(sorted.at(-1))}` : 'none');
      const ratio = webGl.length && webGpu.length ? (webGl[0] / webGpu[0]).toFixed(2) : '';
      console.log(`${name.padEnd(NAME_WIDTH)} ${column.padEnd(10)} ${range(webGl).padStart(16)} ${range(webGpu).padStart(16)} ${ratio.padStart(7)}`);
      if (webGl.length) kernel.metric(`${column}_webgl2`, webGl[0], 'ms');
      if (webGpu.length) kernel.metric(`${column}_webgpu`, webGpu[0], 'ms');
    }
    kernel.end();
  }
  task.end(process.exitCode && 'a run was not right');
}

await (webgpu ? againstWebGpu() : againstCpu());
