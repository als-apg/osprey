// @ts-check
/**
 * The sidebar's control-system block (sidebar-target.js):
 *   npx vitest run tests/interfaces/web_terminal/sidebar-target.test.mjs
 *
 * The block dresses the control-target chip mounted in `#sidebar-target` as
 * one row — glyph, the chip's own name and writes pill (its state dot inside),
 * caret — with the decoration aria-hidden and the chip's own words read from
 * `targetReading()` for its tooltip text. There is no caption, no clock, no
 * meta line and no service-health dot. While programs' write requests wait
 * for this login (`write_requests_waiting` in the chip's reading of the
 * posture route), a count rides the glyph and a second line says it, with
 * Review; both close the chip's popover through its own close and then open
 * the review dialog. Where no chip mounts (the picker is off), the block is
 * empty. The collapsed sidebar keeps the chip's state dot, on the glyph's
 * other corner (terminal.css, read as text).
 *
 * Seams: control-target-chip.js is mocked (the chip element, its state, its
 * subscribers and its reading are what this module reads; the chip's own suite
 * pins how it derives them), and so are write-request-review.js (its own suite
 * pins the dialog) and control-target-popover.js (its close, as this module
 * calls it). `fetch` fails any call: the block reads nothing itself.
 * Module state is isolated by vi.resetModules() + dynamic import per test and
 * the module's own teardown.
 */

import { readFileSync } from 'node:fs';
import { join } from 'node:path';

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

import { byId, qs } from '../_support/dom.mjs';

const MODULE = '../../../src/osprey/interfaces/web_terminal/static/js/sidebar-target.js';

/** The chip as this module sees it: its element, its state, its reading, its subscribers. */
const chip = vi.hoisted(() => ({
  /** @type {HTMLElement | null} */
  el: null,
  /** @type {Record<string, any> | null} */
  state: null,
  /** @type {{name: string, state: string, kind: string, word: string} | null} */
  reading: null,
  /** @type {Set<() => void>} */
  listeners: new Set(),
}));

/** The review dialog's opener and the popover's close, as this module calls them, in order. */
const review = vi.hoisted(() => {
  /** @type {string[]} */
  const calls = [];
  return {
    calls,
    open: vi.fn(() => calls.push('open review')),
    closePopover: vi.fn(() => calls.push('close popover')),
  };
});

vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/control-target-chip.js', () => ({
  getChipElement: () => chip.el,
  getState: () => chip.state,
  targetReading: () => chip.reading,
  subscribe: (/** @type {() => void} */ fn) => {
    chip.listeners.add(fn);
    return () => chip.listeners.delete(fn);
  },
}));

vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/write-request-review.js', () => ({
  openWriteRequestReview: review.open,
}));

vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/control-target-popover.js', () => ({
  closeControlTargetPopover: review.closePopover,
}));

/** What waits on the authorization server, as write-watch.js (its own suite) says it. */
const watched = vi.hoisted(() => ({
  /** @type {object[]} */
  waiting: [],
  /** @type {Set<() => void>} */
  listeners: new Set(),
}));

vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/write-watch.js', () => ({
  watchedWaiting: () => watched.waiting,
  subscribeWriteWatch: (/** @type {() => void} */ fn) => {
    watched.listeners.add(fn);
    return () => watched.listeners.delete(fn);
  },
}));

/** @type {typeof import('../../../src/osprey/interfaces/web_terminal/static/js/sidebar-target.js')} */
let mod;
/** @type {ReturnType<typeof vi.fn>} */
let fetchMock;

/** The block with the chip mounted in it, in control-target-chip.js's shape. */
function mountWithChip() {
  document.body.innerHTML = `
    <nav class="sidebar" id="sidebar" aria-label="Panels">
      <div class="sidebar-target" id="sidebar-target">
        <div class="ctc-anchor">
          <button class="control-target-chip" type="button" aria-haspopup="dialog"
                  aria-expanded="false" aria-label="Control target: Virtual, writes on">
            <span class="ctc-dot"></span><span class="ctc-short">Virtual</span><span class="ctc-sep">·</span><span class="ctc-state">writes on</span><span class="ctc-caret">▾</span>
          </button>
        </div>
      </div>
    </nav>`;
  chip.el = qs(document, '.control-target-chip');
  chip.reading = { name: 'Virtual', state: 'writes on', kind: 'virtual', word: 'on' };
}

/** The block with no chip: the deployment has no picker. */
function mountWithoutChip() {
  document.body.innerHTML = `
    <nav class="sidebar" id="sidebar" aria-label="Panels">
      <div class="sidebar-target" id="sidebar-target"></div>
    </nav>`;
  chip.el = null;
  chip.reading = null;
}

/** A chip read that says *n* requests wait, as the chip's subscribers hear it. */
function waiting(/** @type {unknown} */ n) {
  chip.state = { session_id: null, targets: [], write_requests_waiting: n };
  for (const fn of chip.listeners) fn();
}

const host = () => byId('sidebar-target');
const chipEl = () => /** @type {HTMLElement} */ (chip.el);
const badge = () => qs(document, '.sidebar-target-badge');
const line = () => /** @type {HTMLButtonElement} */ (qs(document, '.sidebar-target-requests'));
const lineText = () => qs(document, '.sidebar-target-requests-text');

beforeEach(async () => {
  vi.resetModules();
  chip.el = null;
  chip.state = null;
  chip.reading = null;
  chip.listeners.clear();
  watched.waiting = [];
  watched.listeners.clear();
  review.open.mockClear();
  review.closePopover.mockClear();
  review.calls.length = 0;
  fetchMock = vi.fn(async (/** @type {string} */ url) => {
    throw new Error(`unexpected fetch: ${url}`);
  });
  vi.stubGlobal('fetch', fetchMock);
  mod = await import(MODULE);
});

afterEach(() => {
  mod.teardownSidebarTarget();
  vi.unstubAllGlobals();
  document.body.innerHTML = '';
});

/* ---- the row ---------------------------------------------------------------- */

describe('with the chip mounted', () => {
  beforeEach(() => {
    mountWithChip();
  });

  test('dresses the chip as one row: glyph and its badge first, caret last', () => {
    mod.initSidebarTarget();
    const button = chipEl();
    const children = [...button.children];

    const [glyph, count] = children;
    const caret = children.at(-1);
    expect(glyph.classList.contains('sidebar-target-glyph')).toBe(true);
    expect(count).toBe(badge());
    expect(caret?.classList.contains('sidebar-target-caret')).toBe(true);
    for (const el of [glyph, count, caret]) expect(el?.getAttribute('aria-hidden')).toBe('true');

    // No caption, no clock and no service-health dot.
    expect(button.querySelector('.sidebar-target-eyebrow')).toBeNull();
    expect(button.querySelector('.sidebar-target-clock')).toBeNull();
    expect(document.querySelector('.sidebar-health, #sidebar-target-health')).toBeNull();
    expect(button.textContent).not.toContain('Control system');

    // The chip's own words, name and state dot are the chip's: the stylesheet
    // moves the dot into the pill, and its shape rules read it as the chip's child.
    expect(qs(button, '.ctc-short').textContent).toBe('Virtual');
    expect(qs(button, '.ctc-state').textContent).toBe('writes on');
    expect(qs(button, '.ctc-dot').parentElement).toBe(button);
    expect(button.getAttribute('aria-label')).toBe('Control target: Virtual, writes on');
    expect(host().dataset.target).toBe('chip');
  });

  test('reads nothing itself: the count is the chip’s reading of the posture route', () => {
    mod.initSidebarTarget();
    waiting(2);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  test("the tooltip text repeats the chip's reading", () => {
    mod.initSidebarTarget();
    expect(chipEl().dataset.tip).toBe('Virtual');
    expect(chipEl().dataset.tipDetail).toBe('Control system: Virtual, writes on');

    // A chip render reaches the tooltip through the chip's subscribers.
    chip.reading = { name: 'Live', state: 'switching…', kind: 'real', word: 'on' };
    for (const fn of chip.listeners) fn();
    expect(chipEl().dataset.tip).toBe('Live');
    expect(chipEl().dataset.tipDetail).toBe('Control system: Live, switching…');

    // Nothing read yet: no tooltip rather than a half one.
    chip.reading = null;
    for (const fn of chip.listeners) fn();
    expect(chipEl().dataset.tip).toBeUndefined();
    expect(chipEl().dataset.tipDetail).toBeUndefined();
  });

  test('the tooltip text stays while the popover is open: the tooltip layer steps aside', () => {
    mod.initSidebarTarget();
    chipEl().setAttribute('aria-expanded', 'true');
    for (const fn of chip.listeners) fn();
    expect(chipEl().dataset.tip).toBe('Virtual');
  });

  test('a chip outside the block is not dressed', () => {
    const elsewhere = document.createElement('div');
    elsewhere.append(chipEl());
    document.body.append(elsewhere);

    mod.initSidebarTarget();

    expect(chipEl().querySelector('.sidebar-target-glyph')).toBeNull();
    expect(document.querySelector('.sidebar-target-requests')).toBeNull();
    expect(host().dataset.target).toBe('none');
  });
});

/* ---- write requests waiting ------------------------------------------------- */

describe('write requests waiting', () => {
  beforeEach(() => {
    mountWithChip();
    mod.initSidebarTarget();
  });

  test('none waiting: no count, no line, no accent and no description', () => {
    waiting(0);
    expect(badge().hidden).toBe(true);
    expect(line().hidden).toBe(true);
    expect(host().dataset.requests).toBe('false');
    expect(chipEl().hasAttribute('aria-describedby')).toBe(false);
    expect(chipEl().dataset.tipDetail).toBe('Control system: Virtual, writes on');
  });

  test('a count on the glyph and a line that says it, read with the chip', () => {
    waiting(2);
    expect(badge().hidden).toBe(false);
    expect(badge().textContent).toBe('2');
    expect(line().hidden).toBe(false);
    expect(lineText().textContent).toBe('2 write requests waiting');
    expect(line().textContent).toBe('2 write requests waitingReview');
    expect(host().dataset.requests).toBe('true');
    // The badge is decoration inside the chip's button: the chip's description
    // names the count in words.
    expect(chipEl().getAttribute('aria-describedby')).toBe(lineText().id);
    expect(chipEl().dataset.tipDetail).toBe(
      'Control system: Virtual, writes on · 2 write requests waiting'
    );
    // The line is a button of its own, below the chip, not inside it.
    expect(line().parentElement).toBe(host());
    expect(chipEl().contains(line())).toBe(false);
  });

  test('one request reads in the singular', () => {
    waiting(1);
    expect(badge().textContent).toBe('1');
    expect(lineText().textContent).toBe('1 write request waiting');
  });

  test('the count follows the chip’s reads: it goes when the requests do', () => {
    waiting(3);
    expect(badge().hidden).toBe(false);
    waiting(0);
    expect(badge().hidden).toBe(true);
    expect(line().hidden).toBe(true);
    expect(chipEl().hasAttribute('aria-describedby')).toBe(false);
  });

  test.each([[undefined], [null], ['2'], [-1], [1.5]])(
    'a count that is not a whole number above zero reads as none (%s)',
    (n) => {
      waiting(n);
      expect(badge().hidden).toBe(true);
      expect(line().hidden).toBe(true);
    }
  );

  test('no reading yet: no count, whatever the state says', () => {
    chip.reading = null;
    waiting(2);
    expect(badge().hidden).toBe(true);
    expect(line().hidden).toBe(true);
  });

  test('more than 99 reads 99+', () => {
    waiting(120);
    expect(badge().textContent).toBe('99+');
    expect(lineText().textContent).toBe('120 write requests waiting');
  });

  test('the line opens the review dialog', () => {
    waiting(2);
    line().click();
    expect(review.open).toHaveBeenCalledTimes(1);
    expect(review.open.mock.calls[0]).toEqual([]);
  });

  test('a press on the count opens the dialog, not the popover', () => {
    const toggled = vi.fn();
    chipEl().addEventListener('click', toggled);
    waiting(2);
    badge().click();
    expect(review.open).toHaveBeenCalledTimes(1);
    expect(toggled).not.toHaveBeenCalled();

    // The rest of the chip still opens its popover.
    qs(chipEl(), '.ctc-short').click();
    expect(toggled).toHaveBeenCalledTimes(1);
    expect(review.open).toHaveBeenCalledTimes(1);
  });

  test('the count and the line close the popover before the dialog opens', () => {
    waiting(2);
    badge().click();
    line().click();
    expect(review.calls).toEqual(['close popover', 'open review', 'close popover', 'open review']);
  });
});

/* ---- the block without a chip ----------------------------------------------- */

describe('without a chip', () => {
  beforeEach(() => {
    mountWithoutChip();
  });

  test('the block stays empty', () => {
    mod.initSidebarTarget();
    expect(host().dataset.target).toBe('none');
    expect(host().children).toHaveLength(0);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  test('a page without the block is left alone', () => {
    document.body.innerHTML = '<div id="elsewhere"></div>';
    mod.initSidebarTarget();
    expect(document.body.innerHTML).toBe('<div id="elsewhere"></div>');
  });
});

/* ---- teardown ---------------------------------------------------------------- */

describe('teardownSidebarTarget', () => {
  test('takes the decoration and the line off and drops its subscription', () => {
    mountWithChip();
    mod.initSidebarTarget();
    waiting(2);
    expect(chip.listeners.size).toBe(1);

    mod.teardownSidebarTarget();

    expect(chipEl().querySelector('.sidebar-target-glyph')).toBeNull();
    expect(chipEl().querySelector('.sidebar-target-badge')).toBeNull();
    expect(chipEl().querySelector('.sidebar-target-caret')).toBeNull();
    expect(document.querySelector('.sidebar-target-requests')).toBeNull();
    expect(chipEl().hasAttribute('aria-describedby')).toBe(false);
    expect(chip.listeners.size).toBe(0);
  });

  test('a second init adds nothing', () => {
    mountWithChip();
    mod.initSidebarTarget();
    mod.initSidebarTarget();
    expect(chipEl().querySelectorAll('.sidebar-target-glyph')).toHaveLength(1);
    expect(document.querySelectorAll('.sidebar-target-requests')).toHaveLength(1);
    expect(chip.listeners.size).toBe(1);
  });
});

/* ---- the sheet ----------------------------------------------------------------- */

describe('terminal.css', () => {
  const CSS = readFileSync(
    join(
      import.meta.dirname,
      '../../../src/osprey/interfaces/web_terminal/static/css/terminal.css'
    ),
    'utf8'
  ).replace(/\/\*[\s\S]*?\*\//g, '');

  /** Every rule the sheet declares: its selector list and its declarations. */
  const rules = () =>
    [...CSS.matchAll(/([^{}]+)\{([^{}]*)\}/g)].map((m) => ({
      selector: m[1].trim().replace(/\s+/g, ' '),
      body: m[2],
    }));
  const COLLAPSED = 'html[data-sidebar="collapsed"] .sidebar-target';

  test('the collapsed sidebar keeps the state dot, on the glyph’s bottom-right corner', () => {
    const hidden = rules().filter(
      (r) => r.selector.startsWith(COLLAPSED) && /display:\s*none/.test(r.body)
    );
    expect(hidden.length).toBeGreaterThan(0);
    for (const rule of hidden) expect(rule.selector).not.toContain('.ctc-dot');

    const dot = rules().find((r) => r.selector === `${COLLAPSED} .ctc-dot`);
    expect(dot?.body).toMatch(/grid-area:\s*glyph/);
    expect(dot?.body).toMatch(/justify-self:\s*end/);
    expect(dot?.body).toMatch(/align-self:\s*end/);
    expect(dot?.body).toMatch(/box-shadow:[^;]*var\(--surface-card\)/);
    // The count keeps the top-right corner.
    const count = rules().find((r) => r.selector === '.sidebar-target-badge');
    expect(count?.body).toMatch(/top:\s*-/);
  });
});

describe('requests on the authorization server', () => {
  /** @param {number} n */
  function watchedWait(n) {
    watched.waiting = Array.from({ length: n }, () => ({}));
    for (const fn of watched.listeners) fn();
  }

  test('they count together with those for this login', () => {
    mountWithChip();
    mod.initSidebarTarget();
    watchedWait(1);
    expect(lineText().textContent).toBe('1 write request waiting');
    waiting(2);
    expect(lineText().textContent).toBe('3 write requests waiting');
    expect(badge().textContent).toBe('3');
  });

  test('the line and the badge open the popover, which lists both kinds', () => {
    mountWithChip();
    mod.initSidebarTarget();
    const opened = vi.fn();
    chipEl().addEventListener('click', opened);
    waiting(1);
    watchedWait(1);
    line().click();
    badge().click();
    expect(opened).toHaveBeenCalledTimes(2);
    expect(review.open).not.toHaveBeenCalled();
    watchedWait(0);
    line().click();
    expect(review.open).toHaveBeenCalledTimes(1);
  });
});
