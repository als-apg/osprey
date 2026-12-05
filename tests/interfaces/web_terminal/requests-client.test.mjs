/**
 * Unit tests for the Requests transport (`requests-client.js`): the request
 * routes, the failure frames, and the times and fact names the dialog shows.
 *
 * happy-dom environment (vitest.config.js):
 *   npx vitest run tests/interfaces/web_terminal/requests-client.test.mjs
 */

import { test, expect, describe, afterEach, vi } from 'vitest';

import {
  ACCEPT_SAYS,
  CHANGE_NEXT_RECEIVER,
  CHANGE_PREPARED,
  LIVE_SAYS,
  REQUESTS_PATH,
  SAY_LIVE,
  SAY_MINE_WAITING,
  SAY_MINE_WAITING_CHANGE,
  callerMay,
  changeOpen,
  changeUrl,
  changeWhat,
  createRequestsClient,
  factLabel,
  stamp,
  when,
} from '../../../src/osprey/interfaces/web_terminal/static/js/requests-client.js';

afterEach(() => {
  document.documentElement.removeAttribute('data-facility-timezone');
});

describe('times', () => {
  // Local wall-clock dates, so the cases hold in every time zone.
  const now = new Date(2026, 11, 3, 12, 0);
  const at = (/** @type {number[]} */ ...p) =>
    new Date(p[0], p[1], p[2], p[3] ?? 0, p[4] ?? 0).toISOString();

  test('a row: the clock today, the weekday this week, else day and month', () => {
    expect(when(at(2026, 11, 3, 9, 12), now)).toBe('09:12');
    expect(when(at(2026, 11, 3, 0, 5), now)).toBe('00:05');
    expect(when(at(2026, 11, 1, 16, 20), now)).toBe('Tue');
    expect(when(at(2026, 10, 27, 8, 0), now)).toBe('Fri');
    expect(when(at(2026, 10, 24, 15, 40), now)).toBe('24 Nov');
    expect(when(at(2025, 10, 24, 15, 40), now)).toBe('24 Nov 2025');
    expect(when(null, now)).toBe('');
    expect(when('not a time', now)).toBe('');
  });

  test('a thread line: the clock, after the day when it is not today', () => {
    expect(stamp(at(2026, 11, 3, 9, 12), now)).toBe('09:12');
    expect(stamp(at(2026, 11, 1, 16, 20), now)).toBe('Tue 16:20');
    expect(stamp(at(2026, 10, 24, 15, 40), now)).toBe('24 Nov 15:40');
    expect(stamp(undefined, now)).toBe('');
  });

  test('a fact name reads as words', () => {
    expect(factLabel('attempted_value')).toBe('Attempted value');
    expect(factLabel('channel')).toBe('Channel');
    expect(factLabel('Panel')).toBe('Panel');
  });
});

describe('requests-client', () => {
  /**
   * @param {number} status @param {string} body
   * @returns {any}
   */
  const answer = (status, body) =>
    vi.fn(
      async () => new Response(body, { status, headers: { 'Content-Type': 'application/json' } })
    );

  test('reads the list and posts writes to the request routes', async () => {
    const fetch = answer(200, JSON.stringify({ requests: [] }));
    const client = createRequestsClient({ fetch });
    expect(await client.list()).toEqual({ ok: true, status: 200, data: { requests: [] } });
    expect(fetch.mock.calls[0][0]).toBe(REQUESTS_PATH);
    await client.decide('sp:alice:e1', 'declined', 'Not now.');
    const [url, init] = fetch.mock.calls[1];
    expect(url).toBe(`${REQUESTS_PATH}/sp%3Aalice%3Ae1/decision`);
    expect(init.method).toBe('POST');
    expect(JSON.parse(init.body)).toEqual({ outcome: 'declined', reason: 'Not now.' });
    await client.seen('r1', 'r1');
    expect(fetch.mock.calls[2][0]).toBe(`${REQUESTS_PATH}/r1/seen`);
    expect(JSON.parse(fetch.mock.calls[2][1].body)).toEqual({ upto: 'r1' });
    await client.reply('r1', 'hi');
    await client.live('r1');
    await client.withdraw('r1');
    await client.get('r1');
    expect(fetch.mock.calls.slice(3).map((/** @type {any} */ c) => c[0])).toEqual([
      `${REQUESTS_PATH}/r1/reply`,
      `${REQUESTS_PATH}/r1/live`,
      `${REQUESTS_PATH}/r1/withdraw`,
      `${REQUESTS_PATH}/r1`,
    ]);
  });

  test('a lost decision carries the standing request', async () => {
    const standing = { id: 'r1', state: 'accepted', decided_by: 'frank' };
    const client = createRequestsClient({
      fetch: answer(
        409,
        JSON.stringify({ detail: { reason: 'already_answered', request: standing } })
      ),
    });
    const result = await client.decide('r1', 'accepted', '');
    expect(result).toMatchObject({
      ok: false,
      status: 409,
      reason: 'already_answered',
      request: standing,
    });
  });

  test('a refusal reason becomes one line', async () => {
    const client = createRequestsClient({
      fetch: answer(409, JSON.stringify({ detail: { reason: 'reason_required', detail: '' } })),
    });
    const result = await client.decide('r1', 'declined', '');
    expect(result).toMatchObject({
      ok: false,
      reason: 'reason_required',
      message: 'A decline needs a reason.',
    });
  });

  test("a refused accept on a prepared change shows the server's detail", async () => {
    const detail = {
      reason: 'change_prepared',
      detail: 'this request is answered by merging its prepared change',
      change: { prepared: 'https://github.com/acme/machine/pull/1' },
    };
    const client = createRequestsClient({ fetch: answer(409, JSON.stringify({ detail })) });
    const result = await client.decide('r1', 'accepted', '');
    expect(result).toMatchObject({
      ok: false,
      status: 409,
      reason: CHANGE_PREPARED,
      message: 'This request is answered by merging its prepared change.',
    });
  });

  test('nothing throws: a non-JSON error page and a network failure', async () => {
    const html = createRequestsClient({ fetch: answer(502, '<html>Bad gateway</html>') });
    expect(await html.list()).toMatchObject({
      ok: false,
      status: 502,
      reason: null,
      request: null,
    });
    const down = createRequestsClient({
      fetch: vi.fn(async () => {
        throw new TypeError('Failed to fetch');
      }),
    });
    expect(await down.list()).toMatchObject({ ok: false, status: 0 });
    const gone = createRequestsClient({
      fetch: answer(404, JSON.stringify({ detail: 'Not Found' })),
    });
    expect(await gone.list()).toMatchObject({
      ok: false,
      status: 404,
      message: 'Requests are not available in this terminal.',
    });
  });
});

describe('times on the facility clock', () => {
  test('a stamped zone decides the clock and the day, not the viewer', () => {
    document.documentElement.setAttribute('data-facility-timezone', 'Asia/Tokyo');
    // 12:00 UTC is 21:00 in Tokyo; 16:30 UTC the same day is 01:30 the next day there.
    const now = new Date('2026-12-03T12:00:00Z');
    expect(when('2026-12-03T11:00:00Z', now)).toBe('20:00');
    expect(stamp('2026-12-02T16:30:00Z', now)).toBe('01:30');
    expect(stamp('2026-12-02T14:30:00Z', now)).toBe('Wed 23:30');
    expect(when('2026-11-20T16:00:00Z', now)).toBe('21 Nov');
  });
});

describe('a prepared change', () => {
  const URL_ = 'https://github.com/acme/machine/pull/1';
  /** @param {object} change @param {object} [over] */
  const machine = (change, over = {}) => ({
    id: 'r1',
    kind: 'machine_data',
    sender: 'dave',
    state: 'waiting',
    subject_key: 'SR:HCM1:SP',
    change: {
      prepared: null,
      field: null,
      old: null,
      new: null,
      skipped: null,
      closed: null,
      error: null,
      ...change,
    },
    ...over,
  });
  const prepared = { prepared: URL_, field: 'max_value', old: 12, new: 14 };
  const receiver = { receiver: true, login: 'carol' };

  test('what it edits reads field, channel and both values', () => {
    expect(changeWhat(machine(prepared))).toBe('max_value of SR:HCM1:SP: 12 → 14');
    expect(changeWhat(machine({ ...prepared, field: 'min_value', old: -1.5, new: -2 }))).toBe(
      'min_value of SR:HCM1:SP: -1.5 → -2'
    );
  });

  test('only an http(s) URL is a link', () => {
    expect(changeUrl(machine(prepared))).toBe(URL_);
    expect(changeUrl(machine({ prepared: 'http://gitlab.local/g/p/-/merge_requests/3' }))).toBe(
      'http://gitlab.local/g/p/-/merge_requests/3'
    );
    for (const bad of ['javascript:alert(1)', 'data:text/html,x', 'not a url', '']) {
      expect(changeUrl(machine({ prepared: bad }))).toBe('');
    }
    expect(changeUrl({ change: null })).toBe('');
  });

  test('open until closed; none without a prepared change', () => {
    expect(changeOpen(machine(prepared))).toBe(true);
    expect(changeOpen(machine({ ...prepared, closed: 'closed' }))).toBe(false);
    expect(changeOpen(machine({ skipped: 'the channel is not in the limits' }))).toBe(false);
    expect(changeOpen({ change: null })).toBe(false);
  });

  test('a receiver on a waiting request gets reply, decline and Open; no accept', () => {
    expect(callerMay(machine(prepared), receiver).actions).toEqual(['reply', 'decline', 'open']);
  });

  test('a receiver on an accepted request with the change open gets no Mark live', () => {
    const accepted = machine(prepared, { state: 'accepted' });
    expect(callerMay(accepted, receiver).actions).toEqual(['reply', 'open']);
  });

  test('an unsafe URL drops Open but still offers no accept', () => {
    const request = machine({ ...prepared, prepared: 'javascript:alert(1)' });
    expect(callerMay(request, receiver).actions).toEqual(['reply', 'decline']);
  });

  test('a closed, skipped or failed change keeps the usual actions', () => {
    for (const change of [
      { ...prepared, closed: 'was_merged' },
      { skipped: 'the value lies inside the bounds' },
      { error: 'the repository could not be read' },
    ]) {
      expect(callerMay(machine(change), receiver).actions).toEqual(['reply', 'decline', 'accept']);
    }
  });

  test('the sender keeps reply and withdraw', () => {
    const request = machine(prepared, { sender: 'alice' });
    expect(callerMay(request, { receiver: false, login: 'alice' }).actions).toEqual([
      'reply',
      'withdraw',
    ]);
  });

  test('the sender is told Withdraw closes the open change', () => {
    const sender = { receiver: false, login: 'alice' };
    const open = machine(prepared, { sender: 'alice' });
    expect(callerMay(open, sender).say).toBe(SAY_MINE_WAITING_CHANGE);
    expect(SAY_MINE_WAITING_CHANGE).toBe(
      'Waiting for an answer. Withdraw takes it back and closes the prepared change.'
    );
    const closed = machine({ ...prepared, closed: 'closed' }, { sender: 'alice' });
    expect(callerMay(closed, sender).say).toBe(SAY_MINE_WAITING);
    const none = machine({ skipped: 'the value lies inside the bounds' }, { sender: 'alice' });
    expect(callerMay(none, sender).say).toBe(SAY_MINE_WAITING);
  });

  test('the receiver next step starts the deployment detached', () => {
    expect(CHANGE_NEXT_RECEIVER).toBe(
      'Merge it, then run osprey build and osprey up -d on the host. The start marks this request live.'
    );
  });
});

describe('what an answer tells the sender, per kind', () => {
  const receiver = { receiver: true, login: 'ops' };
  /** @param {string} kind */
  const accepted = (kind) => ({ kind, state: 'accepted', sender: 'alice', change: null });

  test('Mark live says what it means for each kind', () => {
    expect(callerMay(accepted('problem'), receiver).say).toBe(
      'Mark live tells the sender the problem is fixed.'
    );
    expect(callerMay(accepted('agent'), receiver).say).toBe(
      'Mark live tells the sender the cause is fixed.'
    );
    expect(callerMay(accepted('publish'), receiver).say).toBe(
      'Mark live tells the sender the screen is in the library. Use it after the rebuild.'
    );
    for (const kind of ['access', 'machine_data', 'environment']) {
      expect(LIVE_SAYS[kind]).toBeUndefined();
      expect(callerMay(accepted(kind), receiver).say).toBe(SAY_LIVE);
    }
    expect(SAY_LIVE).toBe('Mark live tells the sender it works now. Use it after the rebuild.');
  });

  test('Accept on a publish request claims no merge request', () => {
    expect(ACCEPT_SAYS.publish).toBe(
      'Accept tells the sender it will be shared. The CANOPY review on the host adds the screen to the library.'
    );
  });
});
