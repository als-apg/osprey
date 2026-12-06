/**
 * Unit tests for the Requests transport (`requests-client.js`): the request
 * routes, the failure lines, the caller's actions on a two-state thread, the
 * cause and issue lines, and the times and fact names the dialog shows.
 *
 * happy-dom environment (vitest.config.js):
 *   npx vitest run tests/interfaces/web_terminal/requests-client.test.mjs
 */

import { test, expect, describe, afterEach, vi } from 'vitest';

import * as client from '../../../src/osprey/interfaces/web_terminal/static/js/requests-client.js';
import {
  ACTION_LABELS,
  ATTACHED_SAYS,
  ATTACH_LABEL,
  ATTACH_SAYS,
  CANOPY_CLOSES,
  CHANGE_NEXT_RECEIVER,
  REASON_LINES,
  REQUESTS_PATH,
  SAY_CLOSE,
  SAY_CLOSED,
  SAY_DECLINE,
  SAY_MINE_OPEN,
  SAY_MINE_OPEN_CHANGE,
  SAY_NOTHING_CLOSES,
  SAY_RECEIVER_CLOSES,
  START_CLOSES_LIMIT,
  START_HOW,
  callerMay,
  causeLine,
  changeOpen,
  changeUrl,
  changeWhat,
  createRequestsClient,
  factLabel,
  hasLiveIssue,
  issueLine,
  issueUrl,
  stamp,
  startCloses,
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
    expect(factLabel('attempted_value')).toBe('Requested value');
    expect(factLabel('channel')).toBe('Channel');
    expect(factLabel('reason')).toBe('Refused because');
    expect(factLabel('violation_type')).toBe('Refused because');
    expect(factLabel('tool')).toBe('Tool');
    expect(factLabel('Panel')).toBe('Panel');
    expect(factLabel('beam_line')).toBe('Beam line');
  });

  test('a refusal code reads as words; any other value as it is', () => {
    expect(client.factValue('reason', 'tier_never')).toBe(
      'Write tier of the login allows no writes'
    );
    expect(client.factValue('reason', 'readonly_run')).toBe('Deployment runs read-only');
    expect(client.factValue('reason', 'owner_unknown')).toBe('Write tier of the login not known');
    expect(client.factValue('violation_type', 'MAX_EXCEEDED')).toBe('Above the upper limit');
    expect(client.factValue('reason', 'something_new')).toBe('something_new');
    expect(client.factValue('channel', 'tier_never')).toBe('tier_never');
    expect(client.factValue('attempted_value', 14)).toBe('14');
  });

  test('the write access subject reads as words, a channel as it is', () => {
    expect(client.subjectText('write_access')).toBe('Write access');
    expect(client.subjectText('SR:HCM1:SP')).toBe('SR:HCM1:SP');
    expect(client.subjectText(null)).toBe('');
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
    const api = createRequestsClient({ fetch });
    expect(await api.list()).toEqual({ ok: true, status: 200, data: { requests: [] } });
    expect(fetch.mock.calls[0][0]).toBe(REQUESTS_PATH);

    await api.close('sp:alice:e1', 'declined', 'Not now.');
    const [url, init] = fetch.mock.calls[1];
    expect(url).toBe(`${REQUESTS_PATH}/sp%3Aalice%3Ae1/close`);
    expect(init.method).toBe('POST');
    expect(JSON.parse(init.body)).toEqual({ cause: 'declined', text: 'Not now.' });

    await api.close('r1', 'closed', 'Done by hand.');
    expect(JSON.parse(fetch.mock.calls[2][1].body)).toEqual({
      cause: 'closed',
      text: 'Done by hand.',
    });

    await api.seen('r1', 'r1');
    expect(fetch.mock.calls[3][0]).toBe(`${REQUESTS_PATH}/r1/seen`);
    expect(JSON.parse(fetch.mock.calls[3][1].body)).toEqual({ upto: 'r1' });

    await api.reply('r1', 'hi');
    await api.withdraw('r1');
    await api.get('r1');
    await api.session('r1');
    await api.duplicates('r1');
    expect(fetch.mock.calls.slice(4).map((/** @type {any} */ c) => [c[0], c[1].method])).toEqual([
      [`${REQUESTS_PATH}/r1/reply`, 'POST'],
      [`${REQUESTS_PATH}/r1/withdraw`, 'POST'],
      [`${REQUESTS_PATH}/r1`, 'GET'],
      [`${REQUESTS_PATH}/r1/session`, 'GET'],
      [`${REQUESTS_PATH}/r1/duplicates`, 'GET'],
    ]);
  });

  test('a draft posts the admin note, and none when it is blank', async () => {
    const fetch = answer(
      200,
      JSON.stringify({ title: 'T', body: 'B', labels: ['x'], duplicate_of: null })
    );
    const api = createRequestsClient({ fetch });
    const result = await api.draft('r1', '  Mention the beamline.  ');
    expect(result).toEqual({
      ok: true,
      status: 200,
      data: { title: 'T', body: 'B', labels: ['x'], duplicate_of: null },
    });
    expect(fetch.mock.calls[0][0]).toBe(`${REQUESTS_PATH}/r1/draft`);
    expect(fetch.mock.calls[0][1].method).toBe('POST');
    expect(JSON.parse(fetch.mock.calls[0][1].body)).toEqual({ note: 'Mention the beamline.' });

    await api.draft('r1', '   ');
    await api.draft('r1');
    expect(JSON.parse(fetch.mock.calls[1][1].body)).toEqual({});
    expect(JSON.parse(fetch.mock.calls[2][1].body)).toEqual({});
  });

  test('a draft passes its abort signal through, so Discard can drop it', async () => {
    const fetch = answer(200, '{}');
    const api = createRequestsClient({ fetch });
    const controller = new AbortController();
    await api.draft('r1', '', { signal: controller.signal });
    expect(fetch.mock.calls[0][1].signal).toBe(controller.signal);
  });

  test('confirming posts exactly the title, body and labels', async () => {
    const fetch = answer(200, JSON.stringify({ id: 'r1' }));
    const api = createRequestsClient({ fetch });
    await api.issue('r1', { title: 'Add SR:HCM1', body: 'Why.', labels: ['limits'] });
    const [url, init] = fetch.mock.calls[0];
    expect(url).toBe(`${REQUESTS_PATH}/r1/issue`);
    expect(init.method).toBe('POST');
    expect(JSON.parse(init.body)).toEqual({
      title: 'Add SR:HCM1',
      body: 'Why.',
      labels: ['limits'],
    });
  });

  test('no Accept or Mark live transport is left', () => {
    const api = /** @type {Record<string, any>} */ (
      createRequestsClient({ fetch: answer(200, '') })
    );
    expect(api.decide).toBeUndefined();
    expect(api.live).toBeUndefined();
    expect(Object.keys(api).sort()).toEqual(
      [
        'close',
        'draft',
        'duplicates',
        'get',
        'issue',
        'list',
        'reply',
        'seen',
        'session',
        'withdraw',
      ].sort()
    );
  });

  test('a lost close carries the standing request', async () => {
    const standing = { id: 'r1', state: 'closed', cause: 'declined', closed_by: 'frank' };
    const api = createRequestsClient({
      fetch: answer(
        409,
        JSON.stringify({ detail: { reason: 'already_answered', request: standing } })
      ),
    });
    const result = await api.close('r1', 'declined', 'No.');
    expect(result).toMatchObject({
      ok: false,
      status: 409,
      reason: 'already_answered',
      message: 'Someone else answered first.',
      request: standing,
    });
  });

  /** @type {Array<[number, string, string]>} */
  const REFUSALS = [
    [422, 'reason_required', 'A decline needs a reason.'],
    [422, 'note_required', 'A close needs a note.'],
    [409, 'closed', 'This request is closed.'],
    [409, 'already_answered', 'Someone else answered first.'],
    [409, 'no_tracker', 'No tracker is configured.'],
    [409, 'has_issue', 'This request already has an issue.'],
    [503, 'model_failed', 'The model did not answer. Nothing was posted.'],
    [503, 'unparsable', 'The model answered with no usable draft. Nothing was posted.'],
    [503, 'timeout', 'No draft within 2 minutes. Nothing was posted.'],
  ];

  test.each(REFUSALS)('HTTP %i %s becomes its own line', async (status, reason, line) => {
    const api = createRequestsClient({
      fetch: answer(status, JSON.stringify({ detail: { reason, detail: 'server words' } })),
    });
    const result = await api.draft('r1');
    expect(result).toMatchObject({ ok: false, status, reason, message: line });
    expect(REASON_LINES[reason]).toBe(line);
  });

  test('a draft that failed at the model is not read as the record being down', async () => {
    const api = createRequestsClient({
      fetch: answer(503, JSON.stringify({ detail: { reason: 'timeout', detail: 'x' } })),
    });
    const result = await api.draft('r1');
    expect(result.ok).toBe(false);
    expect(/** @type {any} */ (result).message).not.toBe(REASON_LINES.record_unavailable);
  });

  test("a reason with no line shows the server's detail as a sentence", async () => {
    const api = createRequestsClient({
      fetch: answer(
        409,
        JSON.stringify({ detail: { reason: 'something_new', detail: 'the thread moved on' } })
      ),
    });
    expect(await api.reply('r1', 'x')).toMatchObject({
      ok: false,
      reason: 'something_new',
      message: 'The thread moved on.',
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

describe('the caller on a two-state thread', () => {
  /** @param {Record<string, any>} [over] */
  const thread = (over = {}) => ({
    id: 'r1',
    kind: 'environment',
    sender: 'dave',
    state: 'open',
    checkable: null,
    stale: null,
    issue: null,
    posted: null,
    change: null,
    ...over,
  });
  const carol = { receiver: true, login: 'carol', tracker_configured: true };
  const carolNoTracker = { receiver: true, login: 'carol', tracker_configured: false };
  const dave = { receiver: false, login: 'dave' };
  const erin = { receiver: false, login: 'erin' };

  test('a receiver closes a thread nothing checks, with a note, and may draft', () => {
    expect(callerMay(thread(), carol)).toEqual({
      lines: [SAY_NOTHING_CLOSES, SAY_RECEIVER_CLOSES],
      actions: ['reply', 'close', 'draft'],
      reply: true,
    });
  });

  test('a receiver declines a start-checked limit thread, and is told which start', () => {
    const may = callerMay(thread({ kind: 'machine_data', checkable: 'start' }), carol);
    expect(may.actions).toEqual(['reply', 'decline', 'draft']);
    expect(may.lines).toEqual([START_CLOSES_LIMIT, START_HOW]);
    expect(START_HOW).toContain('osprey up -d --build');
    expect(START_HOW).toContain('osprey requests answered');
  });

  test('a start-checked access thread says, in plain words, which login must write', () => {
    const may = callerMay(thread({ kind: 'access', checkable: 'start' }), carol);
    expect(may.lines[0]).toBe('A start closes this when login dave may write.');
    expect(may.lines[0]).toBe(startCloses({ kind: 'access', sender: 'dave' }));
    expect(may.lines.join(' ')).not.toContain('roster');
    expect(may.actions).toContain('decline');
  });

  test('a CANOPY-checked thread is declined, and says the host review closes it', () => {
    const may = callerMay(thread({ kind: 'publish', checkable: 'canopy' }), carol);
    expect(may.actions).toEqual(['reply', 'decline', 'draft']);
    expect(may.lines).toEqual([CANOPY_CLOSES]);
  });

  test('a stale thread says why and is closed with a note, not declined', () => {
    const may = callerMay(
      thread({ kind: 'access', checkable: 'start', stale: 'dave is off the roster' }),
      carol
    );
    expect(may.actions).toEqual(['reply', 'close', 'draft']);
    expect(may.lines).toEqual([
      'A start no longer checks this: dave is off the roster.',
      SAY_RECEIVER_CLOSES,
    ]);
  });

  test('obligation: with tracker_configured false, Draft is never offered', () => {
    for (const over of [
      {},
      { checkable: 'start', kind: 'machine_data' },
      { checkable: 'canopy', kind: 'publish' },
      { stale: 'gone' },
      { issue: { key: 'k1', title: 'T' }, posted: { error: 'gone', permanent: true } },
    ]) {
      expect(callerMay(thread(over), carolNoTracker).actions).not.toContain('draft');
    }
    expect(callerMay(thread(), { receiver: true, login: 'carol' }).actions).not.toContain('draft');
  });

  test('Draft is offered while there is no live issue, mirroring has_live_issue', () => {
    const issue = { key: 'k1', title: 'T', by: 'carol', at: '2026-12-05T10:00:00Z' };
    /** @type {Array<[Record<string, any>, boolean]>} */
    const cases = [
      [{ issue: null, posted: null }, true],
      [{ issue, posted: null }, false],
      [{ issue, posted: { url: 'https://github.com/a/b/issues/1' } }, false],
      [{ issue, posted: { error: '503 from the forge', permanent: false } }, false],
      [{ issue, posted: { error: '422 label missing', permanent: true } }, true],
    ];
    for (const [over, offered] of cases) {
      expect(hasLiveIssue(thread(over))).toBe(!offered);
      expect(callerMay(thread(over), carol).actions.includes('draft')).toBe(offered);
    }
  });

  test('the sender replies and withdraws while open, and is told what closes it', () => {
    expect(callerMay(thread(), dave)).toEqual({
      lines: [SAY_NOTHING_CLOSES, SAY_RECEIVER_CLOSES, SAY_MINE_OPEN],
      actions: ['reply', 'withdraw'],
      reply: true,
    });
    const limit = callerMay(thread({ kind: 'machine_data', checkable: 'start' }), dave);
    expect(limit.lines).toEqual([START_CLOSES_LIMIT, SAY_MINE_OPEN]);
    expect(limit.actions).not.toContain('draft');
  });

  test('a stranger gets nothing', () => {
    expect(callerMay(thread(), erin)).toEqual({ lines: [], actions: [], reply: false });
  });

  test('a closed thread is read-only, and its foot does not repeat how it closed', () => {
    const closed = thread({
      state: 'closed',
      cause: 'declined',
      closed_by: 'carol',
      text: 'Not on this run.',
    });
    for (const caller of [carol, dave]) {
      const may = callerMay(closed, caller);
      expect(may.actions).toEqual([]);
      expect(may.reply).toBe(false);
      // The thread says how it closed, once; the foot says only what is left.
      expect(may.lines).toEqual([SAY_CLOSED]);
    }
    expect(callerMay(closed, erin).lines).toEqual([]);
  });

  test('a Notice takes no reply, decline or close; a receiver withdraws it', () => {
    const notice = thread({ kind: 'notice', sender: 'carol' });
    expect(callerMay(notice, carol).actions).toEqual(['withdraw']);
    expect(callerMay(notice, carol).reply).toBe(false);
    expect(callerMay(notice, dave)).toMatchObject({ actions: [], reply: false });
    const ended = callerMay(
      { ...notice, state: 'closed', cause: 'withdrawn', closed_by: 'carol' },
      carol
    );
    expect(ended).toEqual({ lines: ['Withdrawn by carol'], actions: [], reply: false });
  });

  test('what Decline or Close request needs is never a standing line', () => {
    for (const over of [{}, { checkable: 'start', kind: 'machine_data' }, { stale: 'gone' }]) {
      const { lines } = callerMay(thread(over), carol);
      expect(lines).not.toContain(SAY_DECLINE);
      expect(lines).not.toContain(SAY_CLOSE);
    }
  });

  test('no Accept or Mark live anywhere in the vocabulary', () => {
    const names = Object.keys(client);
    for (const gone of ['ACCEPT_SAYS', 'SAY_LIVE', 'LIVE_SAYS', 'ACCEPTED']) {
      expect(names).not.toContain(gone);
    }
    expect(ACTION_LABELS.accept).toBeUndefined();
    expect(ACTION_LABELS.live).toBeUndefined();
    // Never a second "Close" beside the dialog's own.
    expect(ACTION_LABELS.close).toBe('Close request');
    expect(ACTION_LABELS.draft).toBe('Draft with agent');
    const text = JSON.stringify(
      Object.values(client).filter((v) => typeof v === 'string' || (v && typeof v === 'object'))
    );
    expect(text).not.toMatch(/Mark live|marked live|Accept tells/);
  });
});

describe('how a thread closed', () => {
  const now = new Date('2026-12-05T12:00:00Z');
  /** @type {Array<[Record<string, any>, string]>} */
  const CAUSES = [
    [
      { cause: 'lifted', closed_by: 'host', text: 'limits admit 14 on SR:HCM1:SP' },
      'Lifted by a start: limits admit 14 on SR:HCM1:SP',
    ],
    [{ cause: 'library_added', closed_by: 'host' }, 'Added to the library in the host review'],
    [
      { cause: 'library_rejected', closed_by: 'host', text: 'duplicate panel' },
      'Rejected in the host review: duplicate panel',
    ],
    [
      { cause: 'declined', closed_by: 'carol', text: 'Not on this run.' },
      'Declined by carol: Not on this run.',
    ],
    [
      { cause: 'closed', closed_by: 'frank', text: 'Done by hand.' },
      'Closed by frank: Done by hand.',
    ],
    [{ cause: 'withdrawn', closed_by: 'dave' }, 'Withdrawn by dave'],
  ];

  test.each(CAUSES)('%o reads %s', (fields, line) => {
    expect(causeLine({ state: 'closed', ...fields }, now)).toBe(line);
  });

  test('an expired Notice reads Ended and its date', () => {
    document.documentElement.setAttribute('data-facility-timezone', 'UTC');
    expect(causeLine({ cause: 'expired', closed_at: '2026-11-20T09:00:00Z' }, now)).toBe(
      'Ended 20 Nov'
    );
  });
});

describe('the thread issue', () => {
  const now = new Date('2026-12-05T12:00:00Z');
  const issue = {
    key: 'k1',
    title: 'T',
    body: 'B',
    labels: [],
    by: 'carol',
    at: '2026-12-05T10:30:00Z',
  };

  test('none, nothing to say', () => {
    expect(issueLine({ issue: null }, now)).toBe('');
  });

  test('posted: the link, who and when', () => {
    document.documentElement.setAttribute('data-facility-timezone', 'UTC');
    const url = 'https://github.com/acme/ops/issues/7';
    const request = { issue, posted: { url } };
    expect(issueLine(request, now)).toBe(`Issue ${url} · posted by carol 10:30`);
    expect(issueUrl(request)).toBe(url);
    expect(issueUrl({ issue, posted: { url: 'javascript:alert(1)' } })).toBe('');
  });

  test('a permanent posted error says the tracker refused it', () => {
    expect(issueLine({ issue, posted: { error: '422 label missing', permanent: true } }, now)).toBe(
      'The tracker refused the issue: 422 label missing'
    );
  });

  test('a transient posted error says it is retried', () => {
    expect(
      issueLine({ issue, posted: { error: '503 from the forge', permanent: false } }, now)
    ).toBe('Issue not posted yet: 503 from the forge. Retried on the next pass.');
  });

  test('confirmed, not posted yet', () => {
    expect(issueLine({ issue, posted: null }, now)).toBe(
      "Issue confirmed by carol. Posted on the record service's next pass."
    );
  });
});

describe('the attached session (D22)', () => {
  test('the form and the dialog make the same promise', () => {
    expect(ATTACH_LABEL).toBe('Attach this session (recommended)');
    expect(ATTACH_SAYS).toBe('Admins can read this session up to now.');
    expect(ATTACHED_SAYS).toBe('Admins can read this session up to the filing.');
    // Same grant, same readers, read before and after filing.
    expect(ATTACH_SAYS.replace('up to now', '')).toBe(
      ATTACHED_SAYS.replace('up to the filing', '')
    );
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
    state: 'open',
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
  const receiver = { receiver: true, login: 'carol', tracker_configured: false };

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

  test('a receiver on an open limit thread with the change open gets Open', () => {
    const may = callerMay(machine(prepared, { checkable: 'start' }), receiver);
    expect(may.actions).toEqual(['reply', 'decline', 'open']);
  });

  test('an unsafe URL drops Open; a closed change has none', () => {
    expect(
      callerMay(machine({ ...prepared, prepared: 'javascript:alert(1)' }), receiver).actions
    ).not.toContain('open');
    expect(callerMay(machine({ ...prepared, closed: 'closed' }), receiver).actions).not.toContain(
      'open'
    );
  });

  test('the sender is told Withdraw closes the open change', () => {
    const sender = { receiver: false, login: 'dave' };
    expect(callerMay(machine(prepared), sender).lines).toContain(SAY_MINE_OPEN_CHANGE);
    expect(callerMay(machine({ skipped: 'no repository' }), sender).lines).not.toContain(
      SAY_MINE_OPEN_CHANGE
    );
  });

  test('the receiver next step is a detached start after a build', () => {
    expect(CHANGE_NEXT_RECEIVER).toContain('osprey up -d --build');
    expect(CHANGE_NEXT_RECEIVER).not.toMatch(/live/i);
  });
});

describe('who closed and who wrote, as a reader sees it', () => {
  test('a close or message written on the host reads as the host', () => {
    const host = { closed_by: 'thellert', closed_via: 'host' };
    expect(client.closerName(host)).toBe(client.HOST_AUTHOR);
    expect(client.closerName({ closed_by: 'carol', closed_via: null })).toBe('carol');
    expect(client.closerName({ closed_by: null })).toBe('');
    expect(client.authorName({ author: 'thellert', via: 'host' })).toBe('the host');
    expect(client.authorName({ author: 'carol', via: null })).toBe('carol');
    expect(causeLine({ cause: 'declined', text: 'No.', ...host })).toBe(
      'Declined by the host: No.'
    );
    expect(causeLine({ cause: 'closed', text: 'Done.', ...host })).toBe(
      'Closed by the host: Done.'
    );
  });

  test("only a person's decline, close or withdrawal is an answer", () => {
    for (const cause of ['declined', 'closed', 'withdrawn']) {
      expect(client.closedByAnswer({ cause, closed_by: 'carol' })).toBe(true);
      expect(client.closedByAnswer({ cause, closed_by: 'thellert', closed_via: 'host' })).toBe(
        true
      );
    }
    for (const cause of ['lifted', 'library_added', 'library_rejected']) {
      expect(client.closedByAnswer({ cause, closed_by: 'thellert', closed_via: 'host' })).toBe(
        false
      );
    }
    expect(client.closedByAnswer({ cause: 'expired', closed_by: null })).toBe(false);
  });
});
