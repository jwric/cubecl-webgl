// Talks to a Chromium started with `--remote-debugging-port=0`.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';

/** The port Chromium chose, which it writes to its profile once it listens. */
async function readPort(profile) {
  for (;;) {
    try {
      return readFileSync(join(profile, 'DevToolsActivePort'), 'utf8').split('\n')[0];
    } catch {
      await sleep(100);
    }
  }
}

/** Crashes the GPU process, as a driver bug would. */
export async function crashGpuProcess(profile) {
  const response = await fetch(`http://127.0.0.1:${await readPort(profile)}/json/version`);
  const { webSocketDebuggerUrl } = await response.json();
  const socket = new WebSocket(webSocketDebuggerUrl);
  await new Promise((resolve) => { socket.onopen = resolve; });
  const answered = new Promise((resolve) => { socket.onmessage = resolve; });
  socket.send(JSON.stringify({ id: 1, method: 'Browser.crashGpuProcess' }));
  await answered;
  socket.close();
}
