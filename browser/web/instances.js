// Instances of the modules that wasm-bindgen generates, and what these call in the page.

/**
 * Every WebGL2 context the page has opened. A browser allows only a few, so those of an instance
 * that trapped have to be given up.
 */
const contexts = new Set();
for (const Canvas of [globalThis.HTMLCanvasElement, globalThis.OffscreenCanvas]) {
  if (!Canvas) continue;
  const { getContext } = Canvas.prototype;
  Canvas.prototype.getContext = function (...args) {
    const context = getContext.apply(this, args);
    if (context && args[0] === 'webgl2') contexts.add(context);
    return context;
  };
}

/** The unmasked renderer string of a context that is not lost, or null without one. */
export function renderer() {
  const context = [...contexts].find((context) => !context.isContextLost());
  if (!context) return null;
  const info = context.getExtension('WEBGL_debug_renderer_info');
  return context.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : context.RENDERER);
}

export function loseContexts() {
  for (const context of contexts) context.getExtension('WEBGL_lose_context')?.loseContext();
  contexts.clear();
}

// A panic ends in a trap that carries no message, so the module's panic hook passes it here first.
Error.stackTraceLimit = 60;
let panic = null;
let failOnPanic = null;
/** The frames of `stack` that are in wasm, in one format for all browsers. */
function wasmFrames(stack) {
  const lines = stack.split('\n').filter((line) => line.includes('wasm')).slice(0, 25);
  return lines.map((line) => `    at ${line.trim().replace(/^at /, '')}`).join('\n');
}
globalThis.onPanic = (message) => {
  panic = `${message}\n${wasmFrames(new Error().stack)}`;
  failOnPanic?.(new Error(message));
};

/** Rejects on the next panic. A future of the module that panicked never settles by itself. */
export const nextPanic = () => new Promise((_, reject) => { failOnPanic = reject; });

/** The message of the last panic, or else of `error`. */
export function takePanic(error) {
  const message = panic ?? String(error?.stack ?? error);
  panic = null;
  return message;
}

let notes = [];
globalThis.onNote = (message) => { notes.push(message); };

/** What the module has noted since the last call. */
export function takeNotes() {
  const taken = notes;
  notes = [];
  return taken;
}

/** Called by a test: crashes the GPU process and returns true, or false where that is not possible. */
globalThis.endGpuProcess = () => {
  if (!navigator.userAgent.includes('Chrome')) return false;
  const request = new XMLHttpRequest();
  request.open('POST', '/crash', false);
  request.send();
  return true;
};

/**
 * Called by a test: how many milliseconds after an idle GPU finished its fence reads as signaled.
 * Firefox checks its fences at intervals.
 */
globalThis.fenceDelay = () => (navigator.userAgent.includes('Firefox') ? 5 : 1);

/** A module in the directory of built pages. */
export class Module {
  constructor(name) {
    this.base = `${location.origin}/pages/${name}`;
  }

  /** Creates a new instance and runs its `main`. An instance that trapped cannot be used again. */
  async open() {
    this.glue ??= (await (await fetch(`${this.base}/module.js`)).text()).replaceAll("'./snippets/", `'${this.base}/snippets/`);
    this.compiled ??= await WebAssembly.compileStreaming(fetch(`${this.base}/module_bg.wasm`));
    // The glue code keeps one instance per import, and only a new URL is imported again.
    const url = URL.createObjectURL(new Blob([this.glue], { type: 'text/javascript' }));
    const instance = await import(url);
    URL.revokeObjectURL(url);
    await instance.default({ module_or_path: this.compiled });
    return instance;
  }
}
