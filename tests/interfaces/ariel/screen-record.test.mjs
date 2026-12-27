// @ts-check
/**
 * The ARIEL reader's screen-record sections:
 *   npx vitest run tests/interfaces/ariel/screen-record.test.mjs
 *
 * One card per `screen_records` digest, in order, shown at once from the
 * digest; the writes come from `/entries/{id}/screen-records/{n}` afterwards.
 * An entry without a digest shows nothing and requests nothing. Inside the web
 * terminal the card also shows what `/screen-status/{n}-{id}` says about
 * opening the screen again.
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

vi.mock('../../../src/osprey/interfaces/ariel/static/js/api.js', async (importOriginal) => {
  const actual = /** @type {any} */ (await importOriginal());
  return {
    ...actual,
    api: { ...actual.api, get: vi.fn() },
    entriesApi: { ...actual.entriesApi, get: vi.fn(), thread: vi.fn() },
  };
});

import { api, ApiError, entriesApi } from '../../../src/osprey/interfaces/ariel/static/js/api.js';
import { formatTimestamp } from '../../../src/osprey/interfaces/ariel/static/js/components.js';
import { showInReader } from '../../../src/osprey/interfaces/ariel/static/js/reader.js';
import {
  renderScreenRecord,
  renderWrites,
} from '../../../src/osprey/interfaces/ariel/static/js/screen-record.js';

/**
 * @param {number} n
 * @param {any} [over]
 * @returns {any}
 */
function digest(n, over = {}) {
  return {
    n,
    version: 1,
    attachment: 'att-1',
    screen: { category: 'library', id: `screen-${n}`, rev: null, title: `Screen ${n}` },
    target: { label: 'Simulator', binding: 'sim:1' },
    origin: 'window',
    valueSource: 'live',
    capturedAt: '2026-12-01T10:20:30Z',
    truncated: false,
    channelsTruncated: false,
    channels: ['A:SP'],
    ...over,
  };
}

/**
 * @param {any} [over]
 * @returns {any}
 */
function write(over = {}) {
  return {
    at: '2026-12-01T10:19:05Z',
    channel: 'A:SP',
    old: 1.5,
    new: 2.5,
    outcome: 'confirmed',
    ...over,
  };
}

/**
 * @param {any} [metadata]
 * @returns {any}
 */
function entry(metadata) {
  return {
    entry_id: 'e/1',
    timestamp: '2026-01-01T00:00:00Z',
    author: 'author',
    source_system: 'sys',
    raw_text: 'subject\nbody',
    keywords: [],
    attachments: [],
    metadata,
  };
}

/**
 * @param {string} html
 * @returns {HTMLElement}
 */
function dom(html) {
  const el = document.createElement('div');
  el.innerHTML = html;
  return el;
}

/**
 * @param {ParentNode} root
 * @param {string} selector
 * @returns {string[]}
 */
const texts = (root, selector) =>
  [...root.querySelectorAll(selector)].map((el) => (el.textContent ?? '').trim());

/** @param {any} over */
const notices = (over) =>
  texts(dom(renderScreenRecord(digest(1, over), 1)), '[data-record-notice]');

/** @type {HTMLElement} */
let container;

/** @returns {HTMLElement[]} */
const cards = () =>
  [...container.querySelectorAll('[data-screen-record]')].map(
    (el) => /** @type {HTMLElement} */ (el)
  );

beforeEach(() => {
  document.body.innerHTML = '<div id="reader-body"></div>';
  container = /** @type {HTMLElement} */ (document.getElementById('reader-body'));
  vi.clearAllMocks();
  vi.spyOn(console, 'error').mockImplementation(() => {});
  vi.mocked(entriesApi.thread).mockResolvedValue({ parent_id: null, parent: null, children: [] });
});

afterEach(() => {
  vi.mocked(api.get).mockReset();
  vi.restoreAllMocks();
});

describe('in the reader', () => {
  test('an entry with one record shows its card and its writes', async () => {
    vi.mocked(entriesApi.get).mockResolvedValue(entry({ screen_records: [digest(1)] }));
    vi.mocked(api.get).mockResolvedValue({ writes: [write()], truncated: null });
    await showInReader(container, 'e/1');

    expect(cards()).toHaveLength(1);
    const [card] = cards();
    expect(texts(card, 'h4')).toEqual(['Screen record', 'Writes']);
    expect(texts(card, '[data-record-title]')).toEqual(['Screen 1']);
    expect(texts(card, '[data-record-target]')).toEqual(['Simulator']);
    expect(texts(card, '[data-record-captured]')).toEqual([
      formatTimestamp('2026-12-01T10:20:30Z'),
    ]);
    expect(texts(card, '[data-record-origin]')).toEqual(['Operator window']);
    expect(texts(card, '[data-record-notice]')).toEqual([]);

    await vi.waitFor(() => expect(card.querySelector('tbody tr')).not.toBeNull());
    expect(texts(card, 'tbody td').slice(1)).toEqual(['A:SP', '1.5', '2.5', 'confirmed']);
    expect(vi.mocked(api.get).mock.calls).toEqual([['/entries/e%2F1/screen-records/1']]);
  });

  test('an entry with two records shows two cards in order, each with its own writes', async () => {
    const records = [digest(1), digest(2, { origin: 'headless' })];
    vi.mocked(entriesApi.get).mockResolvedValue(entry({ screen_records: records }));
    vi.mocked(api.get).mockImplementation(async (url) => ({
      writes: String(url).endsWith('/1') ? [write({ channel: 'ONE:SP' })] : [],
      truncated: null,
    }));
    await showInReader(container, 'e/1');

    expect(texts(container, '[data-record-title]')).toEqual(['Screen 1', 'Screen 2']);
    expect(cards().map((c) => texts(c, 'h4')[0])).toEqual([
      'Screen record 1 of 2',
      'Screen record 2 of 2',
    ]);
    expect(texts(container, '[data-record-origin]')).toEqual([
      'Operator window',
      'Headless render',
    ]);

    await vi.waitFor(() =>
      expect(texts(cards()[1], '[data-record-writes]')).toEqual(['No writes recorded'])
    );
    expect(texts(cards()[0], 'tbody td')[1]).toBe('ONE:SP');
  });

  test('a record that fails to load keeps its card and does not stop the next one', async () => {
    vi.mocked(entriesApi.get).mockResolvedValue(entry({ screen_records: [digest(1), digest(2)] }));
    vi.mocked(api.get)
      .mockRejectedValueOnce(new Error('HTTP 404'))
      .mockResolvedValueOnce({ writes: [write()], truncated: null });
    await showInReader(container, 'e/1');
    await vi.waitFor(() => expect(cards()[1].querySelector('tbody tr')).not.toBeNull());
    expect(texts(cards()[0], '[data-record-writes]')).toEqual(['Writes could not be loaded']);
    expect(texts(cards()[0], '[data-record-title]')).toEqual(['Screen 1']);
  });

  test('leaving the entry stops loading its remaining records', async () => {
    vi.mocked(entriesApi.get)
      .mockResolvedValueOnce(entry({ screen_records: [digest(1), digest(2)] }))
      .mockResolvedValueOnce(entry({}));
    /** @type {(record: any) => void} */
    let answer = () => {};
    vi.mocked(api.get).mockReturnValueOnce(new Promise((resolve) => (answer = resolve)));
    await showInReader(container, 'e/1');
    await showInReader(container, 'e/2');
    answer({ writes: [], truncated: null });
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(api.get).toHaveBeenCalledTimes(1);
    expect(cards()).toHaveLength(0);
  });

  test.each([undefined, null, {}, { screen_records: [] }])(
    'an entry without a digest shows nothing (metadata %j)',
    async (metadata) => {
      vi.mocked(entriesApi.get).mockResolvedValue(entry(metadata));
      await showInReader(container, 'e/1');
      expect(container.querySelector('[data-reader-slot="screen-records"]')?.innerHTML).toBe('');
      expect(api.get).not.toHaveBeenCalled();
    }
  );
});

describe('inside the web terminal', () => {
  const REOPEN = '/u/alice/panel/canopy/embed/library/screen-1?_canopyView=%7B%7D';
  const RESTORE = `${REOPEN}&_canopyRestore=1-e%2F1`;
  const post = vi.fn();

  beforeEach(() => {
    post.mockClear();
    vi.spyOn(window, 'parent', 'get').mockReturnValue(/** @type {any} */ ({ postMessage: post }));
  });

  /**
   * @param {any} [over]
   * @returns {any}
   */
  const status = (over = {}) => ({
    source: '1-e/1',
    panel: true,
    screen: 'library',
    changed: false,
    sameTarget: true,
    reopenUrl: REOPEN,
    restoreUrl: RESTORE,
    ...over,
  });

  /**
   * Open an entry whose records answer with `statuses`, by record number, and
   * wait until its last card is complete.
   * @param {any[]} digests
   * @param {any[]} statuses - A status, or the error the request fails with
   */
  async function open(digests, statuses) {
    vi.mocked(entriesApi.get).mockResolvedValue(entry({ screen_records: digests }));
    vi.mocked(api.get).mockImplementation(async (url) => {
      const asked = /^\/screen-status\/(\d+)-e%2F1$/.exec(String(url));
      if (!asked) return { writes: [], truncated: null };
      const answer = statuses[Number(asked[1]) - 1];
      if (answer instanceof Error) throw answer;
      return answer;
    });
    await showInReader(container, 'e/1');
    await vi.waitFor(() =>
      expect(texts(/** @type {any} */ (cards().at(-1)), '[data-record-writes]')).toEqual([
        'No writes recorded',
      ])
    );
  }

  /** @param {ParentNode} [root] */
  const actions = (root = container) => texts(root, '[data-record-action]');
  /** @param {ParentNode} [root] */
  const shown = (root = container) => texts(root, '[data-record-notice]');
  /** @param {ParentNode} root @param {string} action */
  const press = (root, action) =>
    /** @type {HTMLElement} */ (root.querySelector(`[data-record-action="${action}"]`)).click();
  /** @param {string} url */
  const navigate = (url) => [
    { type: 'osprey:navigate', panel: 'canopy', url },
    window.location.origin,
  ];

  test('an unchanged screen on the current target can be reopened and restored', async () => {
    await open([digest(1)], [status()]);
    expect(actions()).toEqual(['Reopen screen', 'Restore setpoints']);
    expect(shown()).toEqual([]);
    expect(post).not.toHaveBeenCalled();
    press(container, 'reopen');
    press(container, 'restore');
    expect(post.mock.calls).toEqual([navigate(REOPEN), navigate(RESTORE)]);
  });

  test('two cards each act on their own record', async () => {
    const own = { reopenUrl: '/panel/canopy/two', restoreUrl: '/panel/canopy/two?r=2-e%2F1' };
    await open([digest(1), digest(2)], [status(), status({ ...own, changed: true })]);
    const [first, second] = cards();
    expect([shown(first), shown(second)]).toEqual([[], ['Screen changed since capture']]);
    press(second, 'restore');
    press(first, 'restore');
    press(second, 'reopen');
    expect(post.mock.calls).toEqual([
      navigate(own.restoreUrl),
      navigate(RESTORE),
      navigate(own.reopenUrl),
    ]);
  });

  test('a changed screen says so and keeps both actions', async () => {
    await open([digest(1)], [status({ changed: true })]);
    expect(shown()).toEqual(['Screen changed since capture']);
    expect(actions()).toEqual(['Reopen screen', 'Restore setpoints']);
  });

  test('a record from another target names it and can only be reopened', async () => {
    await open([digest(1)], [status({ sameTarget: false, restoreUrl: null })]);
    expect(shown()).toEqual(['Recorded on Simulator, not the current control target']);
    expect(actions()).toEqual(['Reopen screen']);
  });

  test.each([null, { label: 'Simulator', binding: null }])(
    'a record whose target is not known says so and can only be reopened (%j)',
    async (target) => {
      await open([digest(1, { target })], [status({ sameTarget: false, restoreUrl: null })]);
      expect(shown()).toEqual(['Recorded without a known control target']);
      expect(actions()).toEqual(['Reopen screen']);
    }
  );

  test('a record whose values were not live can only be reopened', async () => {
    await open([digest(1, { valueSource: 'mock' })], [status({ restoreUrl: null })]);
    expect(shown()).toEqual(['Values not live: mock']);
    expect(actions()).toEqual(['Reopen screen']);
  });

  test('a screen no longer in the library says so and offers no action', async () => {
    const gone = { screen: 'missing', changed: null, reopenUrl: null, restoreUrl: null };
    await open([digest(1)], [status({ ...gone, sameTarget: false })]);
    expect(shown()).toEqual(['Screen no longer in the library']);
    expect(actions()).toEqual([]);
  });

  test('a draft screen says so and offers no action', async () => {
    const screen = { category: 'drafts', id: 'd', rev: null, title: 'D' };
    await open([digest(1, { screen })], [new Error('not asked')]);
    expect(shown()).toEqual(['Personal draft screen']);
    expect(actions()).toEqual([]);
    expect(vi.mocked(api.get).mock.calls).toEqual([['/entries/e%2F1/screen-records/1']]);
  });

  test('a caller without the CANOPY panel is offered no action', async () => {
    const none = { panel: false, screen: null, changed: null, reopenUrl: null, restoreUrl: null };
    await open([digest(1)], [status({ ...none, sameTarget: false })]);
    expect(shown()).toEqual([]);
    expect(actions()).toEqual([]);
  });

  test('a failed check says so, and does not stop the writes or the next card', async () => {
    await open([digest(1), digest(2)], [new ApiError(502, 'HTTP 502'), status()]);
    const [first, second] = cards();
    expect(texts(first, '[data-record-status-failed]')).toEqual([
      'Could not check whether the screen can be reopened',
    ]);
    expect(actions(first)).toEqual([]);
    expect(texts(first, '[data-record-writes]')).toEqual(['No writes recorded']);
    expect(actions(second)).toEqual(['Reopen screen', 'Restore setpoints']);
  });

  test('a host without the status route adds nothing to the card', async () => {
    await open([digest(1)], [new ApiError(404, 'HTTP 404')]);
    expect(container.querySelector('[data-record-status-failed]')).toBeNull();
    expect(actions()).toEqual([]);
  });
});

describe('the card', () => {
  test('shows one notice per limit of the record', () => {
    expect(notices({})).toEqual([]);
    expect(notices({ truncated: true })).toEqual(['Record cut to its size limit']);
    expect(notices({ channelsTruncated: true })).toEqual(['Channel list cut to its size limit']);
    expect(notices({ valueSource: 'mock' })).toEqual(['Values not live: mock']);
    expect(notices({ valueSource: 'fixture' })).toEqual(['Values not live: fixture']);
    expect(notices({ screen: { category: 'drafts', id: 'd', rev: null, title: 'D' } })).toEqual([
      'Personal draft screen',
    ]);
  });

  test('falls back to the screen id, and names a missing target', () => {
    const screen = { category: 'library', id: 'the-id', rev: null, title: null };
    const card = dom(renderScreenRecord(digest(1, { screen, target: null }), 1));
    expect(texts(card, '[data-record-title]')).toEqual(['the-id']);
    expect(texts(card, '[data-record-target]')).toEqual(['none']);
  });

  test('escapes what the screen and the channels are called', () => {
    const evil = '<img src=x>';
    const screen = { category: 'library', id: 'x', rev: null, title: evil };
    const target = { label: evil, binding: null };
    const card = dom(renderScreenRecord(digest(1, { screen, target }), 1));
    const table = dom(renderWrites({ writes: [write({ channel: evil, old: evil, new: evil })] }));
    expect(card.querySelector('img')).toBeNull();
    expect(table.querySelector('img')).toBeNull();
    expect(texts(card, '[data-record-title]')).toEqual([evil]);
    expect(texts(table, 'td')[1]).toBe(evil);
  });
});

describe('the writes', () => {
  /** @param {any} over */
  const cells = (over) => texts(dom(renderWrites({ writes: [write(over)] })), 'td').slice(2);

  test('show old and new values of every kind, and the outcome', () => {
    expect(cells({ old: null, new: 0 })).toEqual(['unknown', '0', 'confirmed']);
    expect(cells({ old: true, new: false })).toEqual(['true', 'false', 'confirmed']);
    expect(cells({ old: '', new: 'ON', outcome: 'target_changed' })).toEqual([
      '""',
      'ON',
      'target changed',
    ]);
  });

  /** @param {any[]} changed @param {number} more */
  const arrayCells = (changed, more) =>
    cells({ old: undefined, new: undefined, array: { length: 500, changed, more } });

  test('show the elements an array write changed, and the length of the array', () => {
    const changed = [
      { index: 3, old: 1.5, new: 2.5 },
      { index: 7, old: null, new: 'NaN' },
    ];
    expect(arrayCells(changed, 0)).toEqual([
      '[3] 1.5, [7] unknown',
      '[3] 2.5, [7] NaN (500 elements)',
      'confirmed',
    ]);
  });

  test('show the first eight changed elements and count all the others', () => {
    const changed = Array.from({ length: 16 }, (_, index) => ({ index, old: 0, new: 1 }));
    expect(arrayCells(changed, 4)).toEqual([
      '[0] 0, [1] 0, [2] 0, [3] 0, [4] 0, [5] 0, [6] 0, [7] 0',
      '[0] 1, [1] 1, [2] 1, [3] 1, [4] 1, [5] 1, [6] 1, [7] 1 (12 more changed, 500 elements)',
      'confirmed',
    ]);
  });

  test('show only the length for an array write that changed nothing', () => {
    expect(arrayCells([], 0)).toEqual(['', '(500 elements)', 'confirmed']);
  });

  test('say how many older writes the record no longer holds', () => {
    const some = dom(renderWrites({ writes: [write()], truncated: { droppedWrites: 7 } }));
    expect(texts(some, '[data-writes-dropped]')).toEqual(['Older writes not kept: 7']);
    expect(some.querySelectorAll('tbody tr')).toHaveLength(1);
    const none = dom(renderWrites({ writes: [], truncated: { droppedWrites: 7 } }));
    expect(none.textContent).toBe('Older writes not kept: 7');
  });
});
