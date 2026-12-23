// Opens a headless browser with a new profile on a page served from here, and listens to it.
import { execFileSync, spawn } from 'node:child_process';
import { createReadStream, existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { extname, join } from 'node:path';
import { crashGpuProcess } from './devtools.mjs';

const WEB = join(import.meta.dirname, '../web');
export const IS_MAC = process.platform === 'darwin';

/** The environment that selects the GPU, and what its WebGL renderer string contains. */
const GPUS = {
  nvidia: {
    renderer: /NVIDIA/,
    env: {
      __EGL_VENDOR_LIBRARY_FILENAMES: '/usr/share/glvnd/egl_vendor.d/10_nvidia.json',
      __GLX_VENDOR_LIBRARY_NAME: 'nvidia',
      __NV_PRIME_RENDER_OFFLOAD: '1',
    },
  },
  intel: {
    renderer: /Intel/,
    env: { __EGL_VENDOR_LIBRARY_FILENAMES: '/usr/share/glvnd/egl_vendor.d/50_mesa.json' },
  },
  apple: { renderer: /Apple/, env: {} },
  llvmpipe: {
    renderer: /llvmpipe/,
    env: { __EGL_VENDOR_LIBRARY_FILENAMES: '/usr/share/glvnd/egl_vendor.d/50_mesa.json', LIBGL_ALWAYS_SOFTWARE: '1' },
  },
  swiftshader: { renderer: /SwiftShader/, env: {} },
};
const SOFTWARE_GPUS = ['llvmpipe', 'swiftshader'];
const SOFTWARE_RENDERER = /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i;

/** What gives a page a WebGPU adapter on each GPU. On Linux, Chromium offers none by default. */
const VULKAN = ['--enable-unsafe-webgpu', '--enable-features=Vulkan'];
const ADAPTERS = {
  nvidia: { flags: VULKAN, env: {} },
  intel: { flags: VULKAN, env: { VK_DRIVER_FILES: '/usr/share/vulkan/icd.d/intel_icd.json' } },
  apple: { flags: [], env: {} },
  swiftshader: { flags: ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--enable-unsafe-swiftshader'], env: {} },
};

/** The binary itself: the launcher in /usr/bin adds the user's own flags and extensions. */
const CHROMIUM = IS_MAC ? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' : '/usr/lib/chromium/chromium';
const FIREFOX = '/usr/bin/firefox';
const NO_SHADER_CACHE = { __GL_SHADER_DISK_CACHE: '0', MESA_SHADER_CACHE_DISABLE: 'true' };
const FIREFOX_PREFERENCES = {
  'app.normandy.enabled': false,
  'browser.aboutwelcome.enabled': false,
  'browser.shell.checkDefaultBrowser': false,
  'datareporting.policy.dataSubmissionEnabled': false,
  'dom.max_script_run_time': 0,
  'toolkit.telemetry.enabled': false,
  // Report the real renderer, not a generic one.
  'webgl.sanitize-unmasked-renderer': false,
};
const CONTENT_TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm' };

// Exit normally on a signal, so that the exit handlers close the browser.
for (const signal of ['SIGINT', 'SIGTERM', 'SIGHUP']) process.once(signal, () => process.exit(1));
process.stdout.on('error', () => process.exit(1));

/** Whether a WebGL renderer string belongs to `gpu`. A software renderer never passes for a GPU. */
export function isRenderer(renderer, gpu) {
  if (!renderer) return false;
  return GPUS[gpu].renderer.test(renderer) && SOFTWARE_RENDERER.test(renderer) === SOFTWARE_GPUS.includes(gpu);
}

/**
 * The GPUs for a browser that needs WebGPU on `webgpu`, and WebGL2 on `gpu` if it can have both:
 * Chromium offers no adapter on NVIDIA while its WebGL2 runs there too.
 */
export function pairGpus({ browser, gpu, webgpu }) {
  const isEither = browser === 'chromium' && gpu === 'nvidia' && webgpu === 'nvidia';
  return { gpu: isEither ? 'intel' : gpu, webgpu };
}

/** Serves `web/` and, under `/pages`, the built pages. A POST is passed to `receive(path, body)`. */
async function serve(pages, receive) {
  const server = createServer((request, response) => {
    const headers = {
      'Cache-Control': 'no-store',
      'Cross-Origin-Embedder-Policy': 'require-corp',
      'Cross-Origin-Opener-Policy': 'same-origin',
    };
    const { pathname } = new URL(request.url, 'http://localhost');
    if (request.method === 'POST') {
      const chunks = [];
      request.on('data', (chunk) => chunks.push(chunk));
      request.on('end', async () => {
        await receive(pathname, Buffer.concat(chunks).toString());
        response.writeHead(204, headers).end();
      });
      return;
    }
    const isBuilt = pathname.startsWith('/pages/');
    const file = isBuilt ? join(pages, pathname.slice('/pages/'.length)) : join(WEB, pathname === '/' ? 'index.html' : pathname);
    if (!existsSync(file)) {
      response.writeHead(404, headers).end();
      return;
    }
    response.writeHead(200, { ...headers, 'Content-Type': CONTENT_TYPES[extname(file)] ?? 'application/octet-stream' });
    createReadStream(file).pipe(response);
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  return server;
}

/** Compiles the program that shows a page in WebKit, once per script. */
let webkit;
function buildWebkit() {
  if (!webkit) {
    const directory = mkdtempSync(join(tmpdir(), 'cubecl-webgl-webkit-'));
    process.once('exit', () => rmSync(directory, { recursive: true, force: true }));
    webkit = join(directory, 'webkit');
    execFileSync('swiftc', ['-O', join(import.meta.dirname, 'webkit.swift'), '-o', webkit], { stdio: 'inherit' });
  }
  return webkit;
}

/** The command that opens `url` in each browser. */
const COMMANDS = {
  chromium({ gpu, webgpu }, profile, url) {
    const angle = gpu === 'swiftshader' ? 'swiftshader' : IS_MAC ? 'metal' : 'gl-egl';
    const flags = [
      `--user-data-dir=${profile}`,
      '--no-first-run',
      '--headless=new',
      '--ignore-gpu-blocklist',
      '--remote-debugging-port=0',
      `--use-angle=${angle}`,
      ...(gpu === 'swiftshader' ? ['--enable-unsafe-swiftshader'] : []),
      // Keep out of the user's keychain.
      ...(IS_MAC ? ['--use-mock-keychain'] : []),
      ...(webgpu ? ADAPTERS[webgpu].flags : []),
    ];
    return [CHROMIUM, [...flags, url]];
  },
  firefox({ webgpu }, profile, url) {
    const preferences = Object.entries({ ...FIREFOX_PREFERENCES, 'dom.webgpu.enabled': !!webgpu });
    const lines = preferences.map(([name, value]) => `user_pref(${JSON.stringify(name)}, ${JSON.stringify(value)});`);
    writeFileSync(join(profile, 'user.js'), lines.join('\n'));
    return [FIREFOX, ['--headless', '--no-remote', '--profile', profile, url]];
  },
  webkit: (options, profile, url) => [buildWebkit(), [url]],
};

function checkOptions({ browser, gpu, webgpu }) {
  if (!COMMANDS[browser]) throw new Error(`unknown browser ${browser}`);
  if (!GPUS[gpu]) throw new Error(`unknown GPU ${gpu}`);
  if (webgpu && !ADAPTERS[webgpu]) throw new Error(`no WebGPU adapter is known for ${webgpu}`);
}

function start(options, profile, url) {
  const { browser, gpu, webgpu } = options;
  const [program, args] = COMMANDS[browser](options, profile, url);
  const env = { ...process.env, ...GPUS[gpu].env, ...(webgpu && ADAPTERS[webgpu].env), ...NO_SHADER_CACHE };
  // Detached, so that the browser leads a process group that can be killed as a whole.
  return spawn(program, args, { env, stdio: ['ignore', 'ignore', browser === 'webkit' ? 'inherit' : 'ignore'], detached: true });
}

/**
 * Runs the task that `query` names in a browser and passes each message of the page to `hear`.
 *
 * `gpu` is the GPU WebGL has to run on. `webgpu` also gives the page a WebGPU adapter on that GPU.
 *
 * Returns `done`, `exited` if the browser ended first, or `hung` if the page sent nothing for
 * `silence_s` seconds.
 */
export async function drive({ pages, query, silence_s = 120, hear, ...options }) {
  checkOptions(options);
  const profile = mkdtempSync(join(tmpdir(), 'cubecl-webgl-browser-'));
  let end;
  const ended = new Promise((resolve) => { end = resolve; });
  let silence;
  const listen = () => {
    clearTimeout(silence);
    silence = setTimeout(() => end('hung'), silence_s * 1000);
  };
  const server = await serve(pages, async (path, body) => {
    listen();
    if (path === '/crash') return crashGpuProcess(profile);
    const message = JSON.parse(body);
    hear(message);
    if (message.kind === 'done') end('done');
  });
  const browser = start(options, profile, `http://127.0.0.1:${server.address().port}/?${new URLSearchParams(query)}`);
  const signal = (name) => {
    try {
      process.kill(-browser.pid, name);
    } catch {
      // It has already exited.
    }
  };
  // Close the browser even if this script is interrupted.
  const abandon = () => {
    signal('SIGKILL');
    rmSync(profile, { recursive: true, force: true, maxRetries: 5 });
  };
  process.once('exit', abandon);
  const closed = new Promise((resolve) => browser.once('exit', resolve));
  closed.then(() => end('exited'));
  listen();

  const how = await ended;
  clearTimeout(silence);
  signal('SIGTERM');
  const kill = setTimeout(() => signal('SIGKILL'), 5000);
  await closed;
  clearTimeout(kill);
  signal('SIGKILL');
  process.off('exit', abandon);
  server.closeAllConnections();
  server.close();
  rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
  return how;
}
