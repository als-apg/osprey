// @ts-check
/**
 * What waits on the V2 authorization server (write-watch.js):
 *   npx vitest run tests/interfaces/web_terminal/write-watch.test.mjs
 *
 * Seams: the event stream (api.js), the chip's request helper and the toast
 * layer are mocked; the routes' answers are the test's own.
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

const seams = vi.hoisted(() => ({
  /** @type {any} */
  handlers: null,
  request: vi.fn(),
  toast: vi.fn(),
}));

vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/api.js', () => ({
  pageEventsUrl: () => '/api/files/events?client_id=x',
  createEventSource: (/** @type {string} */ _url, /** @type {any} */ handlers) => {
    seams.handlers = handlers;
    return { stop: () => {} };
  },
}));
vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/control-target-chip.js', () => ({
  targetRequest: seams.request,
}));
vi.mock('/design-system/js/toast.js', () => ({ showToast: seams.toast }));

import {
  channelsText,
  initWriteWatch,
  periodText,
  subscribeWriteWatch,
  teardownWriteWatch,
  watchedWaiting,
  writeWatchSection,
} from '../../../src/osprey/interfaces/web_terminal/static/js/write-watch.js';

const PAGE = 'https://auth.example.org';
const MINE = {
  id: 'a'.repeat(32),
  channels: { MAGNET: { low: 0, high: 8 }, STATE: ['Off', 'On'] },
  writes: null,
  period_s: 600,
  asked_by: 'operator7',
  purpose: 'a beam study',
};
const THEIRS = { ...MINE, id: 'b'.repeat(32), asked_by: 'somebody', purpose: 'their study' };
const GRANTED = {
  id: 'c'.repeat(32),
  channels: MINE.channels,
  writes: 5,
  until: '2026-12-24T20:00:00Z',
  asked_by: 'operator7',
  purpose: 'a beam study',
  approved_by: 'alice',
};

const answer = (/** @type {object} */ state = {}) => ({
  login: 'operator7',
  page: PAGE,
  state: { page: PAGE, waiting: [], answered: [], in_force: [], ...state },
  problem: null,
});

/** The server says *said*, and the stream says that it changed. */
async function hears(/** @type {object} */ said) {
  seams.request.mockResolvedValueOnce(said);
  seams.handlers.onMessage({ type: 'write_watch' });
  await vi.waitFor(() => expect(changed).toHaveBeenCalled());
  changed.mockClear();
}

const changed = vi.fn();
let unsubscribe = () => {};
const text = () => writeWatchSection()?.textContent ?? '';
const buttonOf = (/** @type {string} */ words) =>
  /** @type {HTMLButtonElement} */ (
    [...(writeWatchSection()?.querySelectorAll('button') ?? [])].find(
      (b) => b.textContent === words
    )
  );
const said = () => seams.toast.mock.calls.map(([message]) => message);

beforeEach(async () => {
  changed.mockReset();
  seams.request.mockReset();
  seams.toast.mockReset();
  unsubscribe = subscribeWriteWatch(changed);
  initWriteWatch();
});
afterEach(() => {
  unsubscribe();
  teardownWriteWatch();
  vi.unstubAllGlobals();
});

describe('what is shown', () => {
  test('nothing, where no server is configured or nothing goes on', async () => {
    expect(writeWatchSection()).toBeNull();
    await hears({ login: 'operator7', page: null, state: null, problem: null });
    expect(writeWatchSection()).toBeNull();
    await hears(answer());
    expect(writeWatchSection()).toBeNull();
  });

  test('every request, this login first, and only the words the server sent as text', async () => {
    const markup = { ...THEIRS, purpose: '<img src=x>' };
    await hears(answer({ waiting: [markup, MINE] }));
    expect(watchedWaiting().map((r) => r.id)).toEqual([MINE.id, THEIRS.id]);
    expect(text()).toContain('operator7 asks for 2 channels, for 10 min');
    expect(text()).toContain('MAGNET 0 to 8, STATE Off or On');
    expect(text()).toContain('<img src=x>');
    expect(writeWatchSection()?.querySelector('img')).toBeNull();
  });

  test('what is in force, with who allowed it', async () => {
    await hears(answer({ in_force: [GRANTED] }));
    expect(text()).toContain('operator7 may write 2 channels, 5 writes until');
    expect(text()).toContain('allowed by alice');
  });

  test('what the broker does not say is said to be unknown', async () => {
    await hears(answer({ waiting: [MINE], in_force: { reason: 'no route' } }));
    expect(text()).toContain('The authorizations in force are not known: no route');
    expect(watchedWaiting()).toHaveLength(1);
  });

  test('the names of a few channels, and how many more', () => {
    const many = Object.fromEntries([1, 2, 3, 4, 5, 6].map((n) => [`C${n}`, { low: 0, high: n }]));
    expect(channelsText(many)).toBe('C1 0 to 1, C2 0 to 2, C3 0 to 3, C4 0 to 4, 2 more');
  });

  test.each([
    [45, '45 s'],
    [600, '10 min'],
    [5400, '1 h 30 min'],
    [3601, '1 h 1 s'],
  ])('%i s is %s', (seconds, words) => expect(periodText(seconds)).toBe(words));
});

describe('no old list', () => {
  test('a server that does not answer', async () => {
    await hears(answer({ waiting: [MINE] }));
    await hears({ login: 'operator7', page: PAGE, state: null, problem: 'refused' });
    expect(watchedWaiting()).toEqual([]);
    expect(text()).toContain('The write requests are not known: refused');
    expect(buttonOf('Open the server page')).toBeTruthy();
  });

  test('a stream that broke, until it is open again', async () => {
    await hears(answer({ waiting: [MINE] }));
    seams.handlers.onError();
    expect(watchedWaiting()).toEqual([]);
    expect(text()).toContain('OSPREY does not answer');
    seams.request.mockResolvedValueOnce(answer({ waiting: [MINE] }));
    seams.handlers.onOpen();
    await vi.waitFor(() => expect(watchedWaiting()).toHaveLength(1));
  });

  test('a read that fails', async () => {
    await hears(answer({ waiting: [MINE] }));
    seams.request.mockRejectedValueOnce(new Error('HTTP 500'));
    seams.handlers.onMessage({ type: 'write_watch' });
    await vi.waitFor(() => expect(watchedWaiting()).toEqual([]));
    expect(text()).toContain('HTTP 500');
  });

  test('other frames are not about this', () => {
    seams.handlers.onMessage({ type: 'panel_op' });
    expect(seams.request).not.toHaveBeenCalled();
  });
});

describe('notices', () => {
  test('one for a new request of this login, none for others or for what waited before', async () => {
    await hears(answer({ waiting: [MINE] }));
    expect(said()).toEqual([]);
    const next = { ...MINE, id: 'd'.repeat(32), purpose: 'a second one' };
    await hears(answer({ waiting: [MINE, THEIRS, next] }));
    await hears(answer({ waiting: [MINE, THEIRS, next] }));
    expect(said()).toEqual(['A program of yours asks to write: a second one']);
  });

  test('how a request of this login was answered, and by whom', async () => {
    const other = { ...MINE, id: 'd'.repeat(32), purpose: 'a second one' };
    await hears(answer({ waiting: [MINE, other, THEIRS] }));
    await hears(
      answer({
        answered: [
          { request: MINE.id, answer: GRANTED },
          { request: other.id, answer: { by: 'bob' } },
          { request: THEIRS.id, answer: { by: 'bob' } },
        ],
      })
    );
    expect(said()).toEqual(['Allowed by alice: a beam study', 'Declined by bob: a second one']);
  });
});

describe('what a person can do', () => {
  test('open the page of one request, without a handle on it', async () => {
    const open = vi.fn();
    vi.stubGlobal('open', open);
    await hears(answer({ waiting: [MINE] }));
    buttonOf('Review and allow').click();
    const [url, target, features] = open.mock.calls[0];
    expect([url, target]).toEqual([`${PAGE}/requests/${MINE.id}`, '_blank']);
    expect(features.split(',')).toContain('noopener');
    expect(seams.request).toHaveBeenCalledTimes(1); // the read: opening asks this server nothing
  });

  test('stop everything', async () => {
    await hears(answer({ in_force: [GRANTED] }));
    seams.request.mockResolvedValueOnce({ stopped: true });
    buttonOf('Stop all writes').click();
    expect(buttonOf('Stopping…').disabled).toBe(true);
    expect(seams.request).toHaveBeenLastCalledWith('/api/terminal/write-watch/stop', {
      method: 'POST',
    });
    await vi.waitFor(() => expect(said()).toEqual(['All writes are stopped.']));
    expect(buttonOf('Stop all writes').disabled).toBe(false);
  });

  test('a stop that may not have taken stays on screen, with the page to do it on', async () => {
    await hears(answer({ in_force: [GRANTED] }));
    seams.request.mockRejectedValueOnce(new Error('no answer in 15 s'));
    buttonOf('Stop all writes').click();
    await vi.waitFor(() =>
      expect(text()).toContain('Writes may NOT be stopped: no answer in 15 s')
    );
    expect(buttonOf('Open the server page')).toBeTruthy();
  });
});
