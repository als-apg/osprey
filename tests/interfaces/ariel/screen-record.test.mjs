// @ts-check
/**
 * The ARIEL reader's screen-record sections:
 *   npx vitest run tests/interfaces/ariel/screen-record.test.mjs
 *
 * One card per `screen_records` digest, in order, shown at once from the
 * digest; the writes come from `/entries/{id}/screen-records/{n}` afterwards.
 * An entry without a digest shows nothing and requests nothing. Inside the web
 * terminal the card also shows what `/screen-status/{n}-{id}` says about
 * opening the screen again. A digest of `kind: "tool"` is a plotting tool's
 * view: its card has signals in place of writes, all from the digest.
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
import { formatFacilityTime } from '/design-system/js/facility-time.js';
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

/** @param {any} [over] @returns {any} */
const curve = (over = {}) => ({
  label: 'A:Y',
  channel: 'A:Y',
  xChannel: null,
  role: 'curve',
  connected: true,
  time: { at: '2026-12-21T16:05:12.200Z' },
  counts: { source: 12, drawn: 12, kept: 12 },
  reference: null,
  recorded: null,
  trails: 0,
  ...over,
});

/**
 * @param {number} n
 * @param {any} [over]
 * @returns {any}
 */
function toolDigest(n, over = {}) {
  return {
    n,
    version: 1,
    attachment: 'att-1',
    kind: 'tool',
    tool: { id: 'waveform', title: 'Orbit', settingsVersion: 1 },
    mode: 'live',
    summary: ['X axis: element'],
    stripCharts: false,
    curves: [curve()],
    target: { label: 'Production', binding: 'prod@1' },
    origin: 'window',
    valueSource: 'live',
    capturedAt: '2026-12-21T16:05:12.345Z',
    truncated: false,
    channelsTruncated: false,
    channels: ['A:Y'],
    ...over,
  };
}

/** @param {string} source @param {any} [over] @returns {any} */
const provenance = (source, over = {}) => ({
  source,
  target: { label: 'Production', binding: 'prod' },
  valueSource: 'live',
  capturedAt: '2026-12-20T11:20:05.250Z',
  ...over,
});

const ROLLING = {
  kind: 'rolling',
  channel: null,
  seconds: 60,
  time: { from: '2026-12-21T16:04:12.100Z', to: '2026-12-21T16:05:12.000Z' },
  recorded: null,
};
const SNAPSHOT = {
  kind: 'snapshot',
  channel: null,
  seconds: null,
  time: { at: '2026-12-19T09:28:47.000Z' },
  recorded: provenance('2-entry-17', { capturedAt: '2026-12-19T09:30:00.500Z' }),
};
const LONG = { source: 8192, drawn: 4096, kept: 8 };
const TBT = 'SR01:BPM:TBT:X';

/**
 * The digests of the example records in
 * tests/services/ariel_search/fixtures/tool-records.
 * @type {Record<string, any>}
 */
const EXAMPLES = {
  waveform: toolDigest(1, {
    summary: ['Reference: rolling mean over 60 s, subtracted', 'X axis: SR01:BPM:S', 'Trails: 1'],
    curves: [
      curve({ label: 'Orbit X', channel: 'SR01:BPM:ORBIT:X', reference: ROLLING, trails: 1 }),
      curve({
        label: 'Orbit X, held',
        channel: 'SR01:BPM:ORBIT:X',
        role: 'held',
        time: { at: '2026-12-21T16:01:40.000Z' },
        reference: ROLLING,
      }),
      curve({
        label: 'SR01:BPM:ORBIT:Y',
        channel: 'SR01:BPM:ORBIT:Y',
        connected: false,
        time: null,
        counts: { source: null, drawn: 0, kept: 0 },
      }),
    ],
    target: { label: 'Production', binding: 'prod' },
    channels: ['SR01:BPM:ORBIT:X', 'SR01:BPM:ORBIT:Y', 'SR01:BPM:S'],
  }),
  'waveform-from-record': toolDigest(1, {
    tool: { id: 'waveform', title: 'Turn by turn', settingsVersion: 1 },
    mode: 'recorded',
    summary: ['Reference: snapshot of 2026-12-19 09:28:47 UTC, not subtracted', 'X axis: element'],
    curves: [
      curve({
        label: `${TBT}, 2026-12-20 11:20:05`,
        channel: TBT,
        time: { at: '2026-12-20T11:20:05.100Z' },
        counts: LONG,
        reference: SNAPSHOT,
        recorded: provenance('1-entry-41'),
      }),
      curve({
        label: `${TBT}, snapshot`,
        channel: TBT,
        role: 'reference',
        time: SNAPSHOT.time,
        counts: LONG,
        recorded: SNAPSHOT.recorded,
      }),
      curve({
        label: TBT,
        channel: TBT,
        time: { at: '2026-12-21T17:02:29.900Z' },
        counts: LONG,
        reference: SNAPSHOT,
      }),
    ],
    target: { label: 'Test stand', binding: 'test' },
    capturedAt: '2026-12-21T17:02:30.000Z',
    truncated: true,
    channels: [TBT],
  }),
  trace: toolDigest(1, {
    tool: { id: 'trace', title: 'Beam and cavity', settingsVersion: 1 },
    mode: 'paused',
    summary: [
      'Beam: last 1 h',
      'Cavity: 2026-12-21 15:00 to 16:00 UTC',
      'Archive data binned with min and max',
      'Paused',
    ],
    stripCharts: true,
    curves: [
      curve({
        label: 'Current',
        channel: 'SR01:DCCT:CURRENT',
        time: { from: '2026-12-21T15:00:00.000Z', to: '2026-12-21T15:53:00.000Z' },
        counts: { source: 3598, drawn: 9, kept: 9 },
      }),
      curve({
        label: 'Lifetime',
        channel: 'SR01:DCCT:LIFETIME',
        time: null,
        counts: { source: null, drawn: 0, kept: 0 },
      }),
      curve({
        label: 'I x tau',
        channel: null,
        connected: null,
        time: { from: '2026-12-21T15:00:00.000Z', to: '2026-12-21T15:53:00.000Z' },
        counts: { source: null, drawn: 9, kept: 9 },
      }),
      curve({
        label: 'Cavity temperature',
        channel: 'SR01:RF:CAV:TEMP',
        connected: null,
        time: { from: '2026-12-21T15:00:20.000Z', to: '2026-12-21T15:55:30.000Z' },
        counts: { source: 4, drawn: 4, kept: 4 },
      }),
    ],
    target: { label: 'Production', binding: 'prod' },
    capturedAt: '2026-12-21T15:53:01.500Z',
    channels: ['SR01:DCCT:CURRENT', 'SR01:DCCT:LIFETIME', 'SR01:RF:CAV:TEMP'],
  }),
  correlation: toolDigest(1, {
    tool: { id: 'correlation', title: 'Power against voltage', settingsVersion: 1 },
    summary: [
      'Lookback: 10 min, up to 5000 rows',
      'Trigger: every update of SR01:TIMING:PULSE',
      'Fit line for each curve',
    ],
    curves: ['SR01:RF:FWD:POWER', 'SR01:RF:REFL:POWER'].map((name) =>
      curve({
        label: name,
        channel: name,
        xChannel: 'SR01:RF:VOLTAGE:SP',
        time: { from: '2026-12-21T16:10:00.000Z', to: '2026-12-21T16:18:18.700Z' },
        counts: { source: 4988, drawn: 4988, kept: 8 },
      })
    ),
    target: { label: 'Production', binding: 'prod' },
    capturedAt: '2026-12-21T16:18:20.000Z',
    truncated: true,
    channels: [
      'SR01:RF:VOLTAGE:SP',
      'SR01:TIMING:PULSE',
      'SR01:RF:FWD:POWER',
      'SR01:RF:REFL:POWER',
    ],
  }),
};

/** @type {any} */
const TIME_OF_DAY = { hour: '2-digit', minute: '2-digit', second: '2-digit' };
/** @param {string} time - Date and time to the second */
const at = (time) =>
  formatFacilityTime(time, {
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    ...TIME_OF_DAY,
  });
/** @param {string} from @param {string} to - On the same day */
const span = (from, to) => `${at(from)} to ${formatFacilityTime(to, TIME_OF_DAY)}`;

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
    if (digests.at(-1).kind === 'tool') {
      // Nothing loads after a tool's status, so its request is the last one.
      const last = `/screen-status/${digests.length}-e%2F1`;
      await vi.waitFor(() => expect(api.get).toHaveBeenLastCalledWith(last));
      await new Promise((resolve) => setTimeout(resolve, 0));
      return;
    }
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

  describe("for a tool's view", () => {
    const LIVE = '/u/alice/panel/canopy/embed/@waveform?_canopyRecord=1-e%2F1&_canopyShow=live';
    const SHOW = LIVE.replace('=live', '=recorded');

    /** @param {any} [over] @returns {any} */
    const toolStatus = (over = {}) => ({
      source: '1-e/1',
      panel: true,
      kind: 'tool',
      sameTarget: true,
      reason: null,
      reopenUrl: LIVE,
      showUrl: SHOW,
      ...over,
    });
    const none = { reopenUrl: null, showUrl: null };

    test('it can be opened live and as recorded', async () => {
      await open([toolDigest(1)], [toolStatus()]);
      expect(actions()).toEqual(['Reopen live', 'Show recorded']);
      expect(shown()).toEqual([]);
      press(container, 'reopen');
      press(container, 'show');
      expect(post.mock.calls).toEqual([navigate(LIVE), navigate(SHOW)]);
      // The full record is not needed.
      expect(vi.mocked(api.get).mock.calls).toEqual([['/screen-status/1-e%2F1']]);
    });

    test.each([
      [{}, 'Recorded on Production, not the current control target'],
      [{ target: null }, 'Recorded without a known control target'],
      [
        { curves: [curve({ recorded: provenance('1-e') })], target: null },
        'Recorded on Production, not the current control target',
      ],
      [
        {
          curves: [curve(), curve({ recorded: provenance('1-e') })],
          target: { label: 'Test stand', binding: 'test@1' },
        },
        'Not all data was recorded on the current control target',
      ],
    ])('another target is said beside the buttons (%#)', async (over, said) => {
      await open([toolDigest(1, over)], [toolStatus({ sameTarget: false })]);
      expect(shown()).toEqual([said]);
      expect(actions()).toEqual(['Reopen live', 'Show recorded']);
    });

    test.each([
      [
        'tool_missing',
        'Cannot be opened: CANOPY does not have the tool, or the tool keeps no records',
      ],
      [
        'settings_version',
        'Cannot be opened: the tool cannot read the version of its settings in this record',
      ],
      ['<b>new</b>', 'Cannot be opened: <b>new</b>'],
    ])('the reason %s is said and there is no button', async (reason, said) => {
      await open([toolDigest(1)], [toolStatus({ ...none, reason, sameTarget: false })]);
      expect(shown()).toEqual([said]);
      expect(actions()).toEqual([]);
    });

    test('a caller without the CANOPY panel is offered no action', async () => {
      await open([toolDigest(1)], [toolStatus({ ...none, panel: false, sameTarget: false })]);
      expect(shown()).toEqual([]);
      expect(actions()).toEqual([]);
    });

    test('a failed check says so without naming a screen', async () => {
      await open([toolDigest(1)], [new ApiError(502, 'HTTP 502')]);
      expect(texts(container, '[data-record-status-failed]')).toEqual([
        'Could not check whether the record can be opened',
      ]);
      expect(actions()).toEqual([]);
    });

    test('a host without the status route adds nothing to the card', async () => {
      await open([toolDigest(1)], [new ApiError(404, 'HTTP 404')]);
      expect(container.querySelector('[data-record-status-failed]')).toBeNull();
      expect(actions()).toEqual([]);
    });

    test('an entry with a screen and a tool offers each its own actions', async () => {
      await open([digest(1), toolDigest(2), digest(3)], [status(), toolStatus(), status()]);
      expect(cards().map((c) => actions(c))).toEqual([
        ['Reopen screen', 'Restore setpoints'],
        ['Reopen live', 'Show recorded'],
        ['Reopen screen', 'Restore setpoints'],
      ]);
      expect(cards().map((c) => texts(c, '[data-record-writes]'))).toEqual([
        ['No writes recorded'],
        [],
        ['No writes recorded'],
      ]);
      expect(vi.mocked(api.get).mock.calls.flat()).toEqual([
        '/screen-status/1-e%2F1',
        '/entries/e%2F1/screen-records/1',
        '/screen-status/2-e%2F1',
        '/screen-status/3-e%2F1',
        '/entries/e%2F1/screen-records/3',
      ]);
    });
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

describe("a tool's card", () => {
  /** @param {any} item @param {number} [total] */
  const card = (item, total = 1) => dom(renderScreenRecord(item, total));

  /** @param {ParentNode} root @param {string} fact */
  const fact = (root, fact) => texts(root, `[data-record-${fact}] > div`);

  /**
   * One row per signal: its name, its notes, its time, its three counts.
   * @param {ParentNode} root
   */
  const signals = (root) =>
    [...root.querySelectorAll('[data-record-signals] tbody tr')].map((row) => [
      ...texts(row, '[data-signal-name]'),
      texts(row, '[data-signal-note]'),
      ...texts(row, 'td').slice(1),
    ]);

  /** @param {any} over */
  const toolNotices = (over) => texts(card(toolDigest(1, over)), '[data-record-notice]');

  const REDUCED = 'Data reduced: not every point is in the record';
  const CUT = 'Record cut to its size limit';
  const STRIP = 'Statistics strip charts: only in the picture';

  test('shows the example Waveform view', () => {
    const root = card(EXAMPLES.waveform);
    expect(texts(root, 'h4')).toEqual(['Tool record', 'Signals']);
    expect(texts(root, '[data-record-title]')).toEqual(['Waveform (Orbit)']);
    expect(texts(root, '[data-record-target]')).toEqual(['Production']);
    expect(fact(root, 'data')).toEqual([at('2026-12-21T16:01:40Z'), at('2026-12-21T16:05:12Z')]);
    expect(texts(root, '[data-record-captured]')).toEqual([at('2026-12-21T16:05:12Z')]);
    expect(fact(root, 'settings')).toEqual(EXAMPLES.waveform.summary);
    expect(signals(root)).toEqual([
      ['Orbit X', ['SR01:BPM:ORBIT:X'], at('2026-12-21T16:05:12Z'), '12', '12', '12'],
      [
        'Orbit X, held',
        ['Frozen shot', 'SR01:BPM:ORBIT:X'],
        at('2026-12-21T16:01:40Z'),
        '12',
        '12',
        '12',
      ],
      ['SR01:BPM:ORBIT:Y', ['Disconnected'], 'no data drawn', 'unknown', '0', '0'],
    ]);
    expect(texts(root, '[data-record-notice]')).toEqual([]);
  });

  test('shows the example Waveform view with recorded data', () => {
    const root = card(EXAMPLES['waveform-from-record']);
    expect(texts(root, '[data-record-title]')).toEqual(['Waveform (Turn by turn)']);
    expect(texts(root, '[data-record-target]')).toEqual(['Production, Test stand']);
    // The reference has a time of its own and is not the data's.
    expect(fact(root, 'data')).toEqual([at('2026-12-20T11:20:05Z'), at('2026-12-21T17:02:29Z')]);
    const counts = ['8192', '4096', '8'];
    const shot = at('2026-12-19T09:28:47Z');
    const origin = 'rom record 2 of entry entry-17, control target Production, live values';
    expect(signals(root)).toEqual([
      [
        TBT,
        [
          'From record 1 of entry entry-41, control target Production, live values',
          `Reference: ${shot}, f${origin}`,
        ],
        at('2026-12-20T11:20:05Z'),
        ...counts,
      ],
      [TBT, ['Reference', `F${origin}`], shot, ...counts],
      [
        TBT,
        [
          'Taken in this view, control target Test stand, live values',
          `Reference: ${shot}, f${origin}`,
        ],
        at('2026-12-21T17:02:29Z'),
        ...counts,
      ],
    ]);
    expect(texts(root, '[data-record-notice]')).toEqual([REDUCED, CUT]);
  });

  test('shows the example Data Browser view', () => {
    const root = card(EXAMPLES.trace);
    expect(texts(root, '[data-record-title]')).toEqual(['Data Browser (Beam and cavity)']);
    // Periods that overlap are one.
    expect(fact(root, 'data')).toEqual([span('2026-12-21T15:00:00Z', '2026-12-21T15:55:30Z')]);
    expect(fact(root, 'settings')).toEqual(EXAMPLES.trace.summary);
    const hour = span('2026-12-21T15:00:00Z', '2026-12-21T15:53:00Z');
    expect(signals(root)).toEqual([
      ['Current', ['SR01:DCCT:CURRENT'], hour, '3598', '9', '9'],
      ['Lifetime', ['SR01:DCCT:LIFETIME'], 'no data drawn', 'unknown', '0', '0'],
      ['I x tau', ['Formula'], hour, 'unknown', '9', '9'],
      [
        'Cavity temperature',
        ['SR01:RF:CAV:TEMP'],
        span('2026-12-21T15:00:20Z', '2026-12-21T15:55:30Z'),
        '4',
        '4',
        '4',
      ],
    ]);
    expect(texts(root, '[data-record-notice]')).toEqual([REDUCED, STRIP]);
  });

  test('shows the example Correlation view', () => {
    const root = card(EXAMPLES.correlation);
    expect(texts(root, '[data-record-title]')).toEqual(['Correlation (Power against voltage)']);
    const time = span('2026-12-21T16:10:00Z', '2026-12-21T16:18:18Z');
    expect(fact(root, 'data')).toEqual([time]);
    const against = ['Against SR01:RF:VOLTAGE:SP'];
    expect(signals(root)).toEqual([
      ['SR01:RF:FWD:POWER', against, time, '4988', '4988', '8'],
      ['SR01:RF:REFL:POWER', against, time, '4988', '4988', '8'],
    ]);
    expect(texts(root, '[data-record-notice]')).toEqual([REDUCED, CUT]);
  });

  test('names the X channel of each curve that has one, in a view of any tool', () => {
    // A digest stored by an earlier release does not hold the key.
    const earlier = curve();
    delete earlier.xChannel;
    const recorded = provenance('1-e');
    const curves = [
      curve({ label: 'Power', xChannel: 'A:X' }),
      curve(),
      earlier,
      curve({ channel: null, recorded, xChannel: 'B:X' }),
    ];
    const root = card(toolDigest(1, { curves }));
    expect(signals(root).map((row) => row[1])).toEqual([
      ['A:Y', 'Against A:X'],
      [],
      [],
      [
        'Formula',
        'Against B:X',
        'From record 1 of entry e, control target Production, live values',
      ],
    ]);
    expect(root.textContent).not.toMatch(/undefined|null/);
  });

  test('has no writes and never says "screen"', () => {
    for (const example of Object.values(EXAMPLES)) {
      const root = card(example);
      expect(root.querySelector('[data-record-writes]')).toBeNull();
      expect(root.textContent).not.toMatch(/screen/i);
    }
  });

  test.each([
    ['Waveform', 'Waveform'],
    ['Waveform 2', 'Waveform 2'],
    ['', 'Waveform'],
    ['Orbit', 'Waveform (Orbit)'],
  ])('a tab called %j is titled %j', (title, shown) => {
    const root = card(toolDigest(1, { tool: { id: 'waveform', title, settingsVersion: 1 } }));
    expect(texts(root, '[data-record-title]')).toEqual([shown]);
  });

  test('shows one notice per limit of the record', () => {
    expect(toolNotices({})).toEqual([]);
    expect(toolNotices({ valueSource: 'mock' })).toEqual(['Values not live: mock']);
    expect(toolNotices({ truncated: true })).toEqual([CUT]);
    expect(toolNotices({ channelsTruncated: true })).toEqual([
      'Channel list cut to its size limit',
    ]);
    expect(toolNotices({ stripCharts: true })).toEqual([STRIP]);
  });

  test.each([
    [{ source: 12, drawn: 12, kept: 12 }, []],
    [{ source: null, drawn: 12, kept: 12 }, []],
    [{ source: null, drawn: 0, kept: 0 }, []],
    [{ source: null, drawn: 12, kept: 6 }, [REDUCED]],
    [{ source: 24, drawn: 12, kept: 12 }, [REDUCED]],
  ])('the counts %j give the notices %j', (counts, expected) => {
    expect(toolNotices({ curves: [curve(), curve({ counts })] })).toEqual(expected);
  });

  test('a view of recorded curves alone takes target and live state from them', () => {
    const recorded = provenance('1-e', { valueSource: 'mock' });
    const own = { target: { label: 'Test stand', binding: 'test@1' }, valueSource: 'fixture' };
    const root = card(toolDigest(1, { ...own, curves: [curve({ recorded })] }));
    expect(texts(root, '[data-record-target]')).toEqual(['Production']);
    expect(texts(root, '[data-record-notice]')).toEqual(['Values not live: mock']);
    expect(signals(root)[0][1]).toEqual([
      'From record 1 of entry e, control target Production, values not live (mock)',
    ]);
    expect(root.textContent).not.toMatch(/Test stand|fixture/);
  });

  test('says which values are not live when only some are', () => {
    const recorded = provenance('1-e', { valueSource: 'mock' });
    const root = card(toolDigest(1, { curves: [curve(), curve({ recorded })] }));
    expect(texts(root, '[data-record-notice]')).toEqual(['Some values not live: mock']);
    expect(signals(root).map((row) => row[1])).toEqual([
      ['Taken in this view, control target Production, live values'],
      ['From record 1 of entry e, control target Production, values not live (mock)'],
    ]);
    const reference = { ...SNAPSHOT, recorded };
    expect(toolNotices({ curves: [curve({ reference })] })).toEqual(['Some values not live: mock']);
  });

  test('a recorded curve does not show the present state of its channel', () => {
    const recorded = provenance('1-e');
    const root = card(toolDigest(1, { curves: [curve({ recorded, connected: false })] }));
    expect(signals(root)[0][1]).toEqual([
      'From record 1 of entry e, control target Production, live values',
    ]);
  });

  test('names a missing target, an entry id with hyphens and a source that is no record', () => {
    const curves = [
      curve({ recorded: provenance('12-a-b/c', { target: null }) }),
      curve({ recorded: provenance('odd') }),
    ];
    const root = card(toolDigest(1, { curves }));
    expect(texts(root, '[data-record-target]')).toEqual(['none, Production']);
    expect(signals(root).map((row) => row[1])).toEqual([
      ['From record 12 of entry a-b/c, control target none, live values'],
      ['From record odd, control target Production, live values'],
    ]);
  });

  test('a view without curves says so and keeps its own target', () => {
    const root = card(toolDigest(1, { curves: [], summary: [], valueSource: 'mock' }));
    expect(texts(root, '[data-record-target]')).toEqual(['Production']);
    expect(texts(root, '[data-record-data]')).toEqual(['none drawn']);
    expect(texts(root, '[data-record-signals]')).toEqual(['No signals recorded']);
    expect(root.querySelector('[data-record-settings]')).toBeNull();
    expect(texts(root, '[data-record-notice]')).toEqual(['Values not live: mock']);
  });

  test('a period over midnight has both dates, one within a second is a single time', () => {
    const over = { from: '2026-12-20T01:00:00Z', to: '2026-12-22T02:00:00Z' };
    const short = { from: '2026-12-20T01:00:00.100Z', to: '2026-12-20T01:00:00.900Z' };
    const root = card(toolDigest(1, { curves: [curve({ time: over }), curve({ time: short })] }));
    expect(signals(root).map((row) => row[2])).toEqual([
      `${at(over.from)} to ${at(over.to)}`,
      at(short.from),
    ]);
  });

  test('escapes every text of the record', () => {
    const evil = '<img src=x>"\'';
    const target = { label: evil, binding: evil };
    const recorded = { source: `1-${evil}`, target, valueSource: evil, capturedAt: evil };
    const time = { from: evil, to: evil };
    const counts = { source: evil, drawn: evil, kept: evil };
    const reference = { kind: evil, channel: evil, seconds: evil, time, recorded };
    const all = { label: evil, xChannel: evil, time, counts, reference };
    const root = card(
      toolDigest(/** @type {any} */ (evil), {
        tool: { id: evil, title: evil, settingsVersion: evil },
        summary: [evil],
        curves: [
          curve({ ...all, channel: null }),
          curve({ ...all, channel: `${evil}2`, time: { at: evil } }),
          curve({ ...all, channel: evil, recorded }),
        ],
        target: { label: null, binding: evil },
        valueSource: evil,
        capturedAt: evil,
      }),
      2
    );
    expect(root.querySelector('img')).toBeNull();
    expect(texts(root, 'h4')[0]).toBe(`Tool record ${evil} of 2`);
    expect(texts(root, '[data-record-title]')).toEqual([`${evil}`]);
    expect(fact(root, 'settings')).toEqual([evil]);
    expect(signals(root).map((row) => row[0])).toEqual([evil, evil, evil]);
    for (const [, notes] of signals(root)) expect(notes).toContain(`Against ${evil}`);
  });

  test('stands beside the card of a screen, which keeps its writes', async () => {
    const records = [digest(1), toolDigest(2)];
    vi.mocked(entriesApi.get).mockResolvedValue(entry({ screen_records: records }));
    vi.mocked(api.get).mockResolvedValue({ writes: [write()], truncated: null });
    await showInReader(container, 'e/1');
    await vi.waitFor(() => expect(cards()[0].querySelector('tbody tr')).not.toBeNull());
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(cards().map((c) => texts(c, 'h4'))).toEqual([
      ['Screen record 1 of 2', 'Writes'],
      ['Tool record 2 of 2', 'Signals'],
    ]);
    expect(vi.mocked(api.get).mock.calls).toEqual([['/entries/e%2F1/screen-records/1']]);
  });
});
