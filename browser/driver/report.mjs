// Writes what a script does to the file that TRACKING_REPORT names, as tasks with metrics and events
// in the format of https://github.com/tracel-ai/tracking/blob/main/FORMAT.md. Without the variable
// nothing is written.
import { randomBytes } from 'node:crypto';
import { appendFileSync } from 'node:fs';

const path = process.env.TRACKING_REPORT;
const origin = randomBytes(8).toString('hex');
/** The shortest time between two progress lines of a task. */
const PROGRESS_INTERVAL_MS = 500;
const open = new Set();
let count = 0;

function write(type, keys) {
  if (path) appendFileSync(path, `${JSON.stringify({ type, ...keys, time: Date.now() / 1000 })}\n`);
}

/** The format spells out NaN and the infinities, which JSON lacks. */
const toNumber = (value) => (Number.isFinite(value) ? value : String(value));

/** Starts a task, under `parent` if there is one. */
export function startTask(name, attributes = {}, parent) {
  const task = `${origin}.${count += 1}`;
  const start = performance.now();
  let written = -Infinity;
  let pending = null;
  const writeProgress = () => {
    if (!pending) return;
    write('task_update', { task, ...pending });
    written = performance.now();
    pending = null;
  };
  write('task_start', { task, parent: parent?.id, name, attributes });
  const self = {
    id: task,
    progress(done, total, message) {
      pending = { done, total, message };
      if (performance.now() - written >= PROGRESS_INTERVAL_MS) writeProgress();
    },
    /** Records a number. A time counts as better when it is lower. */
    metric(name, value, unit) {
      write('metric', { task, name, value: toNumber(value), unit, better: unit === 'ms' ? 'lower' : undefined });
    },
    event(name, attributes) {
      write('event', { task, name, attributes });
    },
    /** Ends the task, as failed if there is a `reason`. */
    end(reason) {
      if (!open.delete(self)) return;
      writeProgress();
      const outcome = reason ? 'failed' : 'succeeded';
      write('task_end', { task, outcome, reason: reason || undefined, duration: (performance.now() - start) / 1000 });
    },
  };
  open.add(self);
  return self;
}

write('process', { version: 1, origin, pid: process.pid, parent: process.env.TRACKING_PARENT, cwd: process.cwd() });
// A task still open when the script exits has failed if the script has.
process.on('exit', (code) => {
  for (const task of [...open].reverse()) task.end(code && `exit ${code}`);
});
