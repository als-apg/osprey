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
 *   - a panel draws a spinner or a sweep of its own, or writes a progress
 *     line of its own ("Loading...", "Searching…", "Connecting…").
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
 * Animations whose name says "this is working" and which are no loading
 * mark of a pane: stylesheet → name → what it is.
 * @type {Record<string, Record<string, string>>}
 */
const OTHER_SWEEPS = {
  'interfaces/bluesky_web/panels/bluesky/panel.css': {
    'progress-sweep': 'the progress of a running plan whose number of points is not known',
  },
  'interfaces/health/static/dashboard.css': {
    spin: ROW_MARKS['interfaces/health/static/dashboard.css'],
  },
  'interfaces/web_terminal/static/css/operator.css': {
    'op-spin': ROW_MARKS['interfaces/web_terminal/static/css/operator.css'],
  },
};

/**
 * Lines that say something is in progress and are no pane's loading state:
 * source → what the line is. Everything else that waits says so through
 * `renderState` with `loading: true`, in words with no trailing dots.
 * @type {Record<string, string>}
 */
const PROGRESS_LINES = {
  'interfaces/web_terminal/static/js/canopy-provider.js': 'names the command palette row below',
  'interfaces/web_terminal/static/js/palette-registry.js':
    'one row of the command palette, for a group whose rows are being read',
  'interfaces/web_terminal/static/js/palette.js':
    'one row of the command palette, for a group whose rows are being read',
  'interfaces/optimizer_web/panels/optimizer/approval-model.js':
    'why the Start button is held: the reason line of one control',
  'interfaces/channel_finder/static/js/channel-page-sections.js':
    'one slot of a page that is on view, drawn with the shared bar',
  'interfaces/bluesky_web/panels/bluesky/plans-view.js':
    'the detail line of a notice inside content that is on view',
};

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

/** A loading state written by hand in a page. */
const HELPER_MARKUP =
  /<div class="osprey-loading osprey-loading--compact osprey-state"[\s\S]*?<div class="osprey-loading-bar"[^>]*><\/div>\s*<\/div>/g;

describe('a loading state written in a page is the helper’s markup', () => {
  const block = HELPER_MARKUP;
  const written = sources(/\.html$/).flatMap(({ path, text }) =>
    (text.match(block) ?? []).map((markup) => ({ path, markup }))
  );

  test('the pages that write one are found', () => {
    const pages = sources(/\.html$/).filter(({ text }) => text.includes('osprey-loading--compact'));
    // The health and OKF panels each write one, so the scan is never vacuous.
    expect(written.length).toBeGreaterThanOrEqual(2);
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

  test('no stylesheet defines a sweep, spinner or loader of its own', () => {
    const named = /@keyframes\s+([\w-]*(?:spin|sweep|load|progress|busy)[\w-]*)/g;
    /** @type {Record<string, string[]>} */
    const found = {};
    for (const { path, text } of sources(/\.(css|html)$/)) {
      const names = Array.from(text.matchAll(named), (m) => m[1]);
      if (names.length) found[path] = names.sort();
    }
    // The one sweep is the design system's.
    const primitives = 'interfaces/design_system/static/css/primitives.css';
    expect(found[primitives]).toEqual(['osprey-loading-sweep']);
    delete found[primitives];
    expect(found).toEqual(
      Object.fromEntries(
        Object.entries(OTHER_SWEEPS).map(([path, names]) => [path, Object.keys(names).sort()])
      )
    );
  });

  test('no source names a spinner class', () => {
    const spinner = /class(Name)?\s*[=:]\s*["'`][^"'`]*\b(spinner|loading-spinner)\b/;
    const hits = sources(/\.(js|html)$/)
      .filter(({ text }) => spinner.test(text))
      .map(({ path }) => path);
    expect(hits).toEqual([]);
  });

  test('no source writes a progress line of its own', () => {
    const verb = '(?:Loading|Searching|Connecting|Scanning|Reading|Starting|Checking|Fetching)';
    // In a script: a quoted line that trails off in dots. In a page: such a
    // line, or the bare word, as an element's whole text.
    const quoted = new RegExp(`['"\`]${verb}\\b[^'"\`\\n]{0,80}(?:\\.\\.\\.|…)['"\`]`);
    const text = new RegExp(`>\\s*${verb}\\b[^<]{0,80}(?:\\.\\.\\.|…)\\s*<|>\\s*${verb}\\s*<`);
    const hits = sources(/\.(js|html)$/)
      .map((source) => ({ ...source, text: source.text.replace(HELPER_MARKUP, '') }))
      .filter((source) => quoted.test(source.text) || text.test(source.text))
      .map(({ path }) => path);
    expect(hits.sort()).toEqual(Object.keys(PROGRESS_LINES).sort());
  });
});
