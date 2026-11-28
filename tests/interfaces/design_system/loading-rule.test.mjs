// @ts-check
/**
 * The one look of "this is loading", held across every panel
 * (DESIGN.md §12.3, "States"):
 *   npx vitest run tests/interfaces/design_system/loading-rule.test.mjs
 *
 * A pane that waits for its first data calls `renderState` with
 * `loading: true`. Two things can go around that call without a test in the
 * panel noticing, and both are held here over the source tree:
 *
 *   - a page that must show the state before its first module arrives
 *     writes the markup by hand, and that markup is the helper's;
 *   - a panel draws a spinner of its own, or writes a bare "Loading..." line.
 */

import { readFileSync, readdirSync } from 'node:fs';
import { join, relative } from 'node:path';

import { test, expect, describe } from 'vitest';

import { loadingStateHtml } from '/design-system/js/panel-state.js';

const SRC = join(import.meta.dirname, '../../../src/osprey');

/** The trees that hold panel and shell front-end source. */
const ROOTS = ['interfaces', 'apps/scaffold-app/panel', 'dispatch'];

/**
 * Small marks that stay: each is one row or one control that is busy, inside
 * content that is on view, and not a region that waits for its first data.
 * @type {Record<string, string>}
 */
const ROW_MARKS = {
  'interfaces/health/static/dashboard.css': 'the probe mark of one row that is read again',
  'interfaces/web_terminal/static/css/operator.css':
    'the mark of one tool call that runs in the chat',
};

/**
 * The command palette's "Loading…" rows stay as they are: each is one row of
 * a list of commands that is on view, for a group whose rows are being read.
 */
const PALETTE_ROWS = [
  'interfaces/web_terminal/static/js/canopy-provider.js',
  'interfaces/web_terminal/static/js/palette-registry.js',
  'interfaces/web_terminal/static/js/palette.js',
];

/**
 * @param {string} dir
 * @param {RegExp} wanted
 * @returns {string[]} paths under `dir`, relative to SRC
 */
function files(dir, wanted) {
  /** @type {string[]} */
  const found = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === 'node_modules' || entry.name === 'vendor') continue;
      found.push(...files(path, wanted));
    } else if (wanted.test(entry.name) && !/\.(test|min)\./.test(entry.name)) {
      found.push(relative(SRC, path));
    }
  }
  return found;
}

/** @param {RegExp} wanted */
const sources = (wanted) =>
  ROOTS.flatMap((root) => files(join(SRC, root), wanted)).map((path) => ({
    path,
    text: readFileSync(join(SRC, path), 'utf8'),
  }));

describe('a loading state written in a page is the helper’s markup', () => {
  const block =
    /<div class="osprey-loading osprey-loading--compact osprey-state"[\s\S]*?<div class="osprey-loading-bar"[^>]*><\/div>\s*<\/div>/g;
  const written = sources(/\.html$/).flatMap(({ path, text }) =>
    (text.match(block) ?? []).map((markup) => ({ path, markup }))
  );

  test('the pages that write one are found', () => {
    const pages = sources(/\.html$/).filter(({ text }) => text.includes('osprey-loading--compact'));
    expect(written.length).toBeGreaterThanOrEqual(4);
    expect(new Set(written.map(({ path }) => path)).size).toBe(pages.length);
  });

  test.each(written.map(({ path, markup }) => [path, markup]))('%s', (_path, markup) => {
    const message = />([^<]+)<\/p>/.exec(markup)?.[1] ?? '';
    expect(message).not.toBe('');
    expect(markup).toBe(loadingStateHtml(message));
  });
});

describe('no panel draws a loading mark of its own', () => {
  test('no stylesheet turns a spinner, apart from the row marks', () => {
    const turning = sources(/\.(css|html)$/)
      .filter(({ text }) => /animation(-name)?:[^;]*spin/.test(text))
      .map(({ path }) => path);
    expect(turning.sort()).toEqual(Object.keys(ROW_MARKS).sort());
  });

  test('no source names a spinner class or writes a bare "Loading..." line', () => {
    const bare = /class="[^"]*\b(spinner|loading-spinner)\b|>\s*Loading(\.\.\.|…)?\s*</;
    const quoted = /['"`]Loading( [^'"`]*)?(\.\.\.|…)['"`]/;
    const hits = sources(/\.(js|html)$/)
      .filter(({ text }) => bare.test(text) || quoted.test(text))
      .map(({ path }) => path);
    expect(hits.sort()).toEqual(PALETTE_ROWS);
  });
});
