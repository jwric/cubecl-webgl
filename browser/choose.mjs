#!/usr/bin/env node
// Checks which runtime `ChosenClient` opens in browsers that have, lack or break one.
import { drive, IS_MAC } from './driver/drive.mjs';
import { readOptions } from './driver/options.mjs';
import { startTask } from './driver/report.mjs';

const options = readOptions({
  browser: { type: 'string', default: '' },
  filter: { type: 'string', default: '' },
  jobs: { type: 'string', default: '4' },
});

const WEBGPU = { runtime: 'WebGPU', isOnCpu: false };
const WEBGPU_ON_CPU = { runtime: 'WebGPU', isOnCpu: true };
const WEBGL = { runtime: 'WebGL2', isOnCpu: false };

/**
 * The situations of a browser that has both runtimes on one GPU, whose name contains `gpu`: a name,
 * the browser, the options of the page, and what is expected.
 *
 * `log` is what `ChosenClient` or its error says. Without a `runtime`, none should open. After a
 * loss, `next` is what the page should get then.
 */
const withBoth = (card, gpu) => [
  ['WebGPU and WebGL2 on one GPU', card, {}, { ...WEBGPU, log: new RegExp(`^WebGPU on .*${gpu}`, 'i') }],
  ['an adapter that never comes', card, { sabotage: 'the adapter never comes', time_limit_ms: 1000 }, { ...WEBGL, log: /WebGPU: .*1(\.0)? ?s/ }],
  ['an adapter without a device', card, { sabotage: 'no device' }, { ...WEBGL, log: /WebGPU: .*no more devices/ }],
  ['a device lost at once', card, { sabotage: 'the device is lost at once' }, { ...WEBGL, log: /WebGPU: .*lost/ }],
  ['refused shaders', card, { sabotage: 'shaders are refused' }, { ...WEBGL, log: /WebGPU: .*trial/ }],
  ['wrong results', card, { sabotage: 'results are wrong' }, { ...WEBGL, log: /WebGPU: .*trial.*wrong/ }],
  ['reads that never end', card, { sabotage: 'reads never end', time_limit_ms: 1500 }, { ...WEBGL, log: /WebGPU: .*1\.5 ?s/ }],
  // WebKit does not say which shader it refused.
  ["a kernel of the page's own that WebGPU refuses", card, { own_trial: 'yes' }, { ...WEBGL, log: card.browser === 'webkit' ? /WebGPU: a trial launch failed: \S/ : /WebGPU: .*pass_each_on/ }],
  ['kernels that bind more buffers than either allows', card, { binding_count: 100 }, { log: /WebGPU: .*100.*WebGL2: .*100/s }],
  ['a buffer larger than either allows', card, { buffer_bytes: 2 ** 40 }, { log: /WebGPU: .*WebGL2: /s }],
  ['neither works', card, { sabotage: 'the device is lost at once,no WebGL2' }, { log: /WebGPU: .*lost.*WebGL2: .*context/s }],
  ['WebGL2 by name', card, { runtime: 'WebGL2' }, { ...WEBGL, log: new RegExp(`^WebGL2 on .*${gpu}`, 'i') }],
  ['WebGPU outside of a worker', card, { where: 'page' }, { ...WEBGPU, log: /^WebGPU on / }],
  ['WebGPU lost, then the other', card, { lose: 'device', then: 'other' }, { ...WEBGPU, next: { ...WEBGL, log: /^WebGL2 on/ } }],
  ['WebGPU lost, then whichever works', card, { lose: 'device' }, { ...WEBGPU, next: { ...WEBGPU, log: /^WebGPU on/ } }],
  ['WebGL2 lost, then the other', card, { runtime: 'WebGL2', lose: 'context', then: 'other' }, { ...WEBGL, next: { ...WEBGPU, log: /^WebGPU on/ } }],
];

// Only Chromium can crash its GPU process on request.
const withCrash = (card) => [
  ['WebGPU lost with the GPU process', card, { lose: 'gpu process', then: 'other' }, { ...WEBGPU, next: { ...WEBGL, log: /^WebGL2 on/ } }],
];

const INTEL = { browser: 'chromium', gpu: 'intel', webgpu: 'intel' };
const NVIDIA_BESIDE_INTEL = { browser: 'chromium', gpu: 'intel', webgpu: 'nvidia' };
const NVIDIA_WITHOUT_WEBGPU = { browser: 'chromium', gpu: 'nvidia' };
const WEBGPU_ON_CPU_ONLY = { browser: 'chromium', gpu: 'nvidia', webgpu: 'swiftshader' };
const BOTH_ON_CPU = { browser: 'chromium', gpu: 'swiftshader', webgpu: 'swiftshader' };
const FIREFOX = { browser: 'firefox', gpu: 'nvidia' };
const FIREFOX_WITH_WEBGPU = { ...FIREFOX, webgpu: 'nvidia' };

const onLinux = () => [
  ...withBoth(INTEL, 'intel'),
  ...withCrash(INTEL),
  ['WebGPU on NVIDIA', NVIDIA_BESIDE_INTEL, {}, { ...WEBGPU, log: /^WebGPU on .*nvidia/i }],
  ['no WebGPU adapter', NVIDIA_WITHOUT_WEBGPU, {}, { ...WEBGL, log: /^WebGL2 on .*NVIDIA.*WebGPU: .*adapter/i }],
  ['WebGPU on the CPU, WebGL2 on a GPU', WEBGPU_ON_CPU_ONLY, {}, { ...WEBGL, log: /^WebGL2 on .*NVIDIA.*WebGPU: .*CPU.*swiftshader/i }],
  ['both on the CPU', BOTH_ON_CPU, {}, { ...WEBGPU_ON_CPU, log: /swiftshader/i }],
  ['WebGPU alone, on the CPU', WEBGPU_ON_CPU_ONLY, { sabotage: 'no WebGL2' }, { ...WEBGPU_ON_CPU, log: /WebGL2: .*no .*context/i }],
  ["a kernel of the page's own that WebGPU refuses, on NVIDIA", NVIDIA_BESIDE_INTEL, { own_trial: 'yes' }, { ...WEBGL, log: /WebGPU: .*pass_each_on/ }],
  ['kernels that bind more buffers than WebGPU allows', WEBGPU_ON_CPU_ONLY, { binding_count: 12, runtime: 'WebGPU' }, { log: /WebGPU: .*9 buffers.*12/ }],
  ['WebGPU by name, on the CPU', WEBGPU_ON_CPU_ONLY, { runtime: 'WebGPU' }, { ...WEBGPU_ON_CPU, log: /swiftshader/i }],
  ['no WebGPU', FIREFOX, {}, { ...WEBGL, log: /^WebGL2 on .*NVIDIA.*WebGPU: .*adapter/i }],
  ['WebGPU behind its preference', FIREFOX_WITH_WEBGPU, {}, { ...WEBGPU, log: /^WebGPU on / }],
  ['WebGPU by name, missing', FIREFOX, { runtime: 'WebGPU' }, { log: /WebGPU: .*adapter/ }],
  ['WebGL2 outside of a worker', FIREFOX, { where: 'page' }, { ...WEBGL, log: /^WebGL2 on / }],
  ['WebGL2 lost, then again', FIREFOX, { lose: 'context' }, { ...WEBGL, next: { ...WEBGL, log: /^WebGL2 on/ } }],
];
const CHROME_ON_MAC = { browser: 'chromium', gpu: 'apple', webgpu: 'apple' };
const WEBKIT = { browser: 'webkit', gpu: 'apple', webgpu: 'apple' };
const onMac = () => [...withBoth(CHROME_ON_MAC, 'apple'), ...withCrash(CHROME_ON_MAC), ...withBoth(WEBKIT, 'apple')];

/** How `found` differs from what is expected, or null. */
function whyWrong(found, expected) {
  if (!found) return 'the page reported nothing';
  if (found.runtime !== expected.runtime) return `it opened ${found.runtime ?? 'nothing'}`;
  if (expected.log && !expected.log.test(found.log)) return `its log does not match ${expected.log}`;
  if (!expected.runtime) return null;
  if (found.isOnCpu !== expected.isOnCpu) return `it is ${found.isOnCpu ? '' : 'not '}on the CPU`;
  return found.wrong ? `a kernel is wrong: ${found.wrong}` : null;
}

const situations = (IS_MAC ? onMac() : onLinux())
  .map(([name, card, ...rest]) => [`${card.browser}: ${name}`, card, ...rest])
  .filter(([name, card]) => name.includes(options.filter) && (!options.browser || card.browser === options.browser));
const all = startTask('choice of a runtime', { situations: situations.length });

/** Whether the page of a situation gets what is expected. */
async function check([name, card, query, expected]) {
  const task = startTask(name, card, all);
  const chosen = [];
  let loss;
  const listeners = {
    chosen: (message) => chosen.push(message),
    lost: ({ error }) => { loss = error; },
    broken: ({ message }) => chosen.push({ log: `an error nothing caught: ${message}` }),
    done() {},
  };
  const defaults = { task: 'choose', where: 'worker', sabotage: '', runtime: '', time_limit_ms: 60_000 };
  const how = await drive({ ...card, pages: options.pages, query: { ...defaults, ...query }, silence_s: 90, hear: (message) => listeners[message.kind](message) });
  const reasons = [how !== 'done' && `the browser ${how}`, whyWrong(chosen[0], expected)];
  if (expected.next) reasons.push(loss !== 'lost' && `after the loss a kernel gave ${loss}`, whyWrong(chosen[1], expected.next));
  const reason = reasons.filter(Boolean).join('; ');
  for (const { ms } of chosen) if (ms) task.metric('open', ms, 'ms');
  task.end(reason);
  console.log(reason ? `FAILED ${name}: ${reason}` : name);
  for (const { log, ms, runtime } of chosen) {
    console.log(`    ${runtime ? '' : 'nothing: '}${log.split('\n').slice(0, 4).join('\n      ')} (${ms?.toFixed(0)} ms)`);
  }
  return !reason;
}

const waiting = [...situations];
const results = [];
await Promise.all(Array.from({ length: Number(options.jobs) }, async () => {
  while (waiting.length) results.push(await check(waiting.shift()));
}));
const right = results.filter(Boolean).length;
console.log(`${right} of ${results.length} situations are right`);
if (right < results.length || !results.length) process.exitCode = 1;
all.end(right < results.length && `${results.length - right} are not right`);
