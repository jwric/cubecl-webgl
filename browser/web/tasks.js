// The tasks a page or worker runs. Its URL names one, along with its options.
import { loseContexts, Module, nextPanic, renderer, takeNotes, takePanic } from './instances.js';
import { loseDevice, sabotage } from './sabotage.js';

const options = Object.fromEntries(new URLSearchParams(location.search));
const report = (message) => fetch('/report', { method: 'POST', body: JSON.stringify(message) });

// The runtime reads its settings from global variables, as it reads the environment elsewhere.
for (const [name, value] of Object.entries(options)) {
  if (name.startsWith('CUBECL_')) globalThis[name] = value;
}

// Failures outside of any call, such as in a destructor the browser runs.
for (const event of ['error', 'unhandledrejection']) {
  globalThis.addEventListener(event, ({ error, reason }) => {
    report({ kind: 'broken', message: takePanic(error ?? reason) });
  });
}

/** The tests of the module: those of the harness, then those that wait for the browser. */
function listTests(instance) {
  const lines = instance.test_list().trim().split('\n');
  const tests = lines.map((line, index) => {
    const [name, isIgnored, shouldPanic, message] = line.split('\t');
    return {
      name,
      isIgnored: isIgnored === 'true',
      expectedPanic: shouldPanic === 'true' ? message : null,
      run: async (instance) => instance.run_test(index),
    };
  });
  const pageTests = instance.page_test_list().map((name, index) => ({
    name: `tests::page::page_tests::${name}`,
    isIgnored: false,
    expectedPanic: null,
    run: (instance) => instance.run_page_test(index),
  }));
  return [...tests, ...pageTests];
}

/** Runs the tests from number `from` on whose names contain `filter` and do not match `skip`. */
async function suite() {
  const module = new Module('suite');
  let instance = await module.open();
  const tests = listTests(instance);
  const skip = new RegExp(options.skip);
  await report({ kind: 'tests', names: tests.map(({ name }) => name), agent: navigator.userAgent });
  for (let index = Number(options.from); index < tests.length; index++) {
    const { name, isIgnored, expectedPanic, run } = tests[index];
    if (!name.includes(options.filter)) continue;
    if (isIgnored || skip.test(name)) {
      await report({ kind: 'end', index, name, outcome: isIgnored ? 'ignored' : 'skipped' });
      continue;
    }
    await report({ kind: 'start', index, name });
    const start = performance.now();
    let error = null;
    let isTrapped = false;
    try {
      error = (await Promise.race([nextPanic(), run(instance)])) ?? null;
    } catch (trap) {
      error = takePanic(trap);
      isTrapped = true;
    }
    const ms = performance.now() - start;
    const hasPassed = expectedPanic === null ? error === null : error?.includes(expectedPanic);
    await report({
      kind: 'end',
      index,
      name,
      outcome: hasPassed ? 'passed' : 'failed',
      message: hasPassed ? undefined : (error ?? 'it did not panic'),
      notes: takeNotes(),
      ms,
      renderer: renderer(),
    });
    if (isTrapped) {
      loseContexts();
      instance = await module.open();
    }
  }
  await report({ kind: 'done' });
}

/** Runs `count` random programs from the seed `first` on, `block` of them for each report. */
async function fuzz() {
  const [first, count, block] = [options.first, options.count, options.block].map(Number);
  const module = new Module('suite');
  let instance = await module.open();
  const test = listTests(instance).find(({ name }) => name === options.test);
  globalThis.CUBECL_WEBGL_FUZZ_PROGRAMS = String(block);
  for (let seed = first; seed < first + count; seed += block) {
    await report({ kind: 'start', seed });
    globalThis.CUBECL_WEBGL_FUZZ_SEED = String(seed);
    let error = null;
    try {
      await test.run(instance);
    } catch (trap) {
      error = takePanic(trap);
    }
    const [tally] = takeNotes();
    await report({ kind: 'programs', seed, next: seed + block, tally: tally?.split(' ').map(Number), error, renderer: renderer() });
    if (error) {
      loseContexts();
      instance = await module.open();
    }
  }
  await report({ kind: 'done' });
}

/** Runs `benchmarks/src/bin/kernels.rs`, whose first line names the device it runs on. */
async function kernels() {
  const { onNote } = globalThis;
  // Notes come between the timed parts, so reporting them at once disturbs no measurement.
  globalThis.onNote = (line) => {
    onNote(line);
    report({ kind: 'line', line });
  };
  let error = null;
  try {
    const instance = await new Module(options.module).open();
    await Promise.race([nextPanic(), instance.time_kernels(options.runtime, options.has_cpu === 'true')]);
  } catch (trap) {
    error = takePanic(trap);
  }
  const [device, ...lines] = takeNotes();
  await report({ kind: 'kernels', device, lines, error, renderer: renderer() });
  await report({ kind: 'done' });
}

/** Runs one kernel twice, and reports when each step ended, counted from the start of the page. */
async function first_result() {
  const times = { script: performance.now() };
  const instance = await new Module(options.module).open();
  times.module = performance.now();
  const value = await instance.last_value();
  times.first_result = performance.now();
  await instance.last_value();
  times.second_result = performance.now();
  await report({ kind: 'result', value, times, renderer: renderer() });
  await report({ kind: 'done' });
}

const LOSSES = { device: loseDevice, context: loseContexts, 'gpu process': globalThis.endGpuProcess };

/**
 * Opens a client in a browser broken as `sabotage` says and checks kernels on it. With `lose`, then
 * loses its device in that way and opens a client of the runtime `then`.
 */
async function choose() {
  sabotage(options.sabotage);
  const { Page, Request } = await new Module('chosen-client').open();
  const open = async (runtime) => {
    const request = new Request();
    request.runtime = runtime;
    for (const name of ['binding_count', 'buffer_bytes', 'time_limit_ms']) {
      if (options[name]) request[name] = Number(options[name]);
    }
    request.has_own_trial = !!options.own_trial;
    const start = performance.now();
    try {
      const page = await Promise.race([nextPanic(), Page.open(request)]);
      const ms = performance.now() - start;
      return [page, { runtime: page.runtime(), log: page.log(), isOnCpu: page.is_on_cpu(), ms, wrong: await page.check() }];
    } catch (error) {
      return [null, { log: takePanic(error), ms: performance.now() - start }];
    }
  };
  const [page, chosen] = await open(options.runtime);
  await report({ kind: 'chosen', ...chosen });
  if (page && options.lose) {
    LOSSES[options.lose]();
    // The browser announces the loss in a later task.
    await new Promise((resolve) => setTimeout(resolve, 200));
    await report({ kind: 'lost', error: await page.check() });
    const [, next] = await open(options.then === 'other' ? page.other_runtime() : '');
    await report({ kind: 'chosen', ...next });
  }
  await report({ kind: 'done' });
}

const TASKS = { suite, fuzz, kernels, first_result, choose };
TASKS[options.task]().catch((error) => report({ kind: 'broken', message: String(error?.stack ?? error) }));
