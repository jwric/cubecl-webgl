// The command-line options of the scripts.
import { join } from 'node:path';
import { parseArgs } from 'node:util';

const PAGES = join(import.meta.dirname, '../../target/browser');

/** Which browser to open, the GPU it has to draw on, and whether tasks run in a page or a worker. */
export const BROWSER = {
  browser: { type: 'string', default: 'chromium' },
  gpu: { type: 'string', default: process.platform === 'darwin' ? 'apple' : 'nvidia' },
  where: { type: 'string', default: 'worker' },
};

/** Parses the command line. Every script also takes `--pages`, the directory of the built pages. */
export function readOptions(options) {
  const pages = { type: 'string', default: PAGES };
  return parseArgs({ options: { pages, ...options }, allowNegative: true }).values;
}

/** Turns repeated `--set NAME=value` options into an object. */
export const readSettings = (pairs) => Object.fromEntries(pairs.map((pair) => pair.split(/=(.*)/s, 2)));
