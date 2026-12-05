/**
 * The sidebar foot's Requests row (requests-boot.js): the count poll, the
 * badge, the availability export of D11 and the click that opens the dialog.
 *
 *   npx vitest run tests/interfaces/web_terminal/requests-boot.test.mjs
 *
 * The row's markup is taken from the shipped index.html, so a template that
 * drifts away from the ids this module reads fails here. The dialog itself is
 * mocked: what this module owes it is "opened, synchronously, from the click".
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

const dialogState = vi.hoisted(() => ({
  /** @type {any[]} */
  opened: [],
}));

vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/requests-dialog.js', () => ({
  openRequestsDialog: (/** @type {any} */ options) => {
    let open = true;
    const handle = {
      options,
      api: {
        isOpen: () => open,
        select: vi.fn(),
      },
      close: () => {
        if (!open) return false;
        open = false;
        options.onClose?.();
        return true;
      },
      reload: async () => {},
    };
    dialogState.opened.push(handle);
    return handle;
  },
}));

const {
  COUNT_PATH,
  COUNT_POLL_MS,
  initRequests,
  isRequestsDialogOpen,
  onRequestsChange,
  openRequests,
  requestsAvailable,
  stopRequests,
} = await import('../../../src/osprey/interfaces/web_terminal/static/js/requests-boot.js');

const STATIC_DIR = join(import.meta.dirname, '../../../src/osprey/interfaces/web_terminal/static');
const indexHtml = readFileSync(join(STATIC_DIR, 'index.html'), 'utf8');

/** The shipped `.sidebar-foot` subtree, Jinja lines dropped. */
function footMarkup() {
  const start = indexHtml.indexOf('<div class="sidebar-foot">');
  expect(start).toBeGreaterThan(-1);
  const end = indexHtml.indexOf('</nav>', start);
  return indexHtml
    .slice(start, end)
    .split('\n')
    .filter((line) => !line.includes('{%'))
    .join('\n');
}

/** @returns {HTMLButtonElement} */
function row() {
  return /** @type {HTMLButtonElement} */ (document.getElementById('panel-requests-btn'));
}

/** @returns {HTMLElement} */
function badge() {
  return /** @type {HTMLElement} */ (document.getElementById('panel-requests-badge'));
}

/**
 * A fetch whose answers are queued per call; the last answer repeats.
 * @param {...(number | [number, any] | Error)} answers
 */
function fetchOf(...answers) {
  let i = 0;
  const calls = /** @type {string[]} */ ([]);
  const impl = vi.fn(async (/** @type {any} */ url) => {
    calls.push(url);
    const answer = answers[Math.min(i++, answers.length - 1)];
    if (answer instanceof Error) throw answer;
    const [status, body] = Array.isArray(answer) ? answer : [answer, { detail: 'x' }];
    return new Response(JSON.stringify(body), {
      status,
      headers: { 'Content-Type': 'application/json' },
    });
  });
  return /** @type {typeof fetch & { calls: string[] }} */ (
    /** @type {unknown} */ (Object.assign(impl, { calls }))
  );
}

/** Let the pending read settle. */
async function settle() {
  for (let k = 0; k < 5; k++) await Promise.resolve();
  await vi.advanceTimersByTimeAsync(0);
}

beforeEach(() => {
  vi.useFakeTimers();
  document.body.innerHTML = `<nav class="sidebar" id="sidebar">${footMarkup()}</nav>`;
  dialogState.opened = [];
});

afterEach(() => {
  stopRequests();
  vi.useRealTimers();
  document.body.innerHTML = '';
});

describe('the shipped row', () => {
  test('ships hidden, with an empty hidden badge, ahead of Docs and Feedback', () => {
    const foot = /** @type {HTMLElement} */ (document.querySelector('.sidebar-foot'));
    const ids = Array.from(foot.children, (child) => child.id);
    expect(ids.indexOf('panel-requests-btn')).toBeLessThan(ids.indexOf('panel-feedback-btn'));
    expect(row().hidden).toBe(true);
    expect(row().getAttribute('type')).toBe('button');
    expect(row().querySelector('.osprey-nav-label')?.textContent).toBe('Requests');
    expect(row().getAttribute('aria-label')).toContain('Requests');
    expect(badge().classList.contains('osprey-nav-badge')).toBe(true);
    expect(badge().hidden).toBe(true);
  });
});

describe('the count poll', () => {
  test('shows the row and the count once the read answers', async () => {
    const fetch = fetchOf([200, { count: 3, newest: { kind: 'access', cause: 'waiting' } }]);
    initRequests({ fetch });
    await settle();

    expect(fetch.calls[0]).toContain(COUNT_PATH);
    expect(row().hidden).toBe(false);
    expect(badge().hidden).toBe(false);
    expect(badge().textContent).toBe('3');
    expect(row().getAttribute('aria-label')).toBe('Requests, 3 open');
    expect(requestsAvailable()).toBe(true);
  });

  test('a count of zero shows the row without a badge', async () => {
    initRequests({ fetch: fetchOf([200, { count: 0, newest: null }]) });
    await settle();

    expect(row().hidden).toBe(false);
    expect(badge().hidden).toBe(true);
    expect(badge().textContent).toBe('');
    expect(row().getAttribute('aria-label')).toBe('Requests');
  });

  test.each([
    ['access', 'answer'],
    ['publish', 'reply'],
    ['notice', 'notice'],
  ])('a %s item counted for cause %s reads "new", not "open"', async (kind, cause) => {
    initRequests({ fetch: fetchOf([200, { count: 2, newest: { kind, cause } }]) });
    await settle();

    expect(row().getAttribute('aria-label')).toBe('Requests, 2 new');
  });

  test('a 404 keeps the row hidden and says Requests are not available', async () => {
    initRequests({ fetch: fetchOf(404) });
    await settle();

    expect(row().hidden).toBe(true);
    expect(requestsAvailable()).toBe(false);
  });

  test('a page stamped data-requests="off" reads nothing and keeps the row hidden', async () => {
    document.documentElement.dataset.requests = 'off';
    try {
      const fetch = fetchOf([200, { count: 3, newest: null }]);
      initRequests({ fetch, pollMs: 1000 });
      await settle();
      await vi.advanceTimersByTimeAsync(3000);

      expect(fetch).not.toHaveBeenCalled();
      expect(row().hidden).toBe(true);
      expect(requestsAvailable()).toBe(false);
    } finally {
      delete document.documentElement.dataset.requests;
    }
  });

  test('a 404 after an answer hides the row again', async () => {
    initRequests({ fetch: fetchOf([200, { count: 1, newest: null }], 404), pollMs: 1000 });
    await settle();
    expect(row().hidden).toBe(false);

    await vi.advanceTimersByTimeAsync(1000);
    await settle();
    expect(row().hidden).toBe(true);
    expect(requestsAvailable()).toBe(false);
  });

  test('a 503 does not hide a row that was showing, and keeps its count', async () => {
    initRequests({ fetch: fetchOf([200, { count: 4, newest: null }], 503), pollMs: 1000 });
    await settle();
    await vi.advanceTimersByTimeAsync(1000);
    await settle();

    expect(row().hidden).toBe(false);
    expect(badge().textContent).toBe('4');
    expect(requestsAvailable()).toBe(true);
  });

  test('a 503 before any answer does not show the row', async () => {
    initRequests({ fetch: fetchOf(503) });
    await settle();

    expect(row().hidden).toBe(true);
    expect(requestsAvailable()).toBe(false);
  });

  test('a failed read keeps what the row shows', async () => {
    initRequests({
      fetch: fetchOf([200, { count: 2, newest: null }], new TypeError('offline')),
      pollMs: 1000,
    });
    await settle();
    await vi.advanceTimersByTimeAsync(1000);
    await settle();

    expect(row().hidden).toBe(false);
    expect(badge().textContent).toBe('2');
  });

  test('polls at the status cadence and follows the count', async () => {
    const fetch = fetchOf([200, { count: 1, newest: null }], [200, { count: 5, newest: null }]);
    initRequests({ fetch });
    await settle();
    expect(fetch.calls).toHaveLength(1);

    await vi.advanceTimersByTimeAsync(COUNT_POLL_MS);
    await settle();
    expect(fetch.calls).toHaveLength(2);
    expect(badge().textContent).toBe('5');
    expect(COUNT_POLL_MS).toBeLessThanOrEqual(5000);
  });

  test('stop ends the poll', async () => {
    const fetch = fetchOf([200, { count: 1, newest: null }]);
    const handle = initRequests({ fetch, pollMs: 1000 });
    await settle();
    handle.stop();
    await vi.advanceTimersByTimeAsync(5000);
    expect(fetch.calls).toHaveLength(1);
  });

  test('tells listeners when availability or the count changes, once per change', async () => {
    const seen = /** @type {any[]} */ ([]);
    const off = onRequestsChange((s) => seen.push(s));
    initRequests({
      fetch: fetchOf([200, { count: 1, newest: null }], [200, { count: 1, newest: null }], 404),
      pollMs: 1000,
    });
    await settle();
    await vi.advanceTimersByTimeAsync(1000);
    await settle();
    await vi.advanceTimersByTimeAsync(1000);
    await settle();
    off();

    expect(seen.map((s) => [s.available, s.count])).toEqual([
      [true, 1],
      [false, 0],
    ]);
  });
});

describe('opening the dialog', () => {
  test('a click opens the dialog in the same turn, with the row as opener', async () => {
    initRequests({ fetch: fetchOf([200, { count: 0, newest: null }]) });
    await settle();

    row().click();

    // Synchronous: nothing was awaited between the click and the open.
    expect(dialogState.opened).toHaveLength(1);
    expect(dialogState.opened[0].options.opener).toBe(row());
    expect(isRequestsDialogOpen()).toBe(true);
  });

  test('the click works before the first count read has answered', () => {
    initRequests({ fetch: vi.fn(() => new Promise(() => {})) });

    row().click();

    expect(dialogState.opened).toHaveLength(1);
  });

  test('a second open reuses the open dialog and selects the request asked for', () => {
    initRequests({ fetch: fetchOf([200, { count: 0, newest: null }]) });
    const first = openRequests();
    const again = openRequests({ select: 'sp:alice:e1' });

    expect(again).toBe(first);
    expect(dialogState.opened).toHaveLength(1);
    expect(first.api.select).toHaveBeenCalledWith('sp:alice:e1');
  });

  test('closing the dialog reads the count again at once', async () => {
    const fetch = fetchOf([200, { count: 2, newest: null }], [200, { count: 0, newest: null }]);
    initRequests({ fetch });
    await settle();
    row().click();

    dialogState.opened[0].close();
    await settle();

    expect(isRequestsDialogOpen()).toBe(false);
    expect(fetch.calls).toHaveLength(2);
    expect(badge().hidden).toBe(true);
  });
});
