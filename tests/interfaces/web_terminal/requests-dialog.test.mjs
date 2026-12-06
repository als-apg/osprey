/**
 * Unit tests for the Requests dialog (`requests-dialog.js`). Its transport,
 * `requests-client.js`, has its own file.
 *
 * happy-dom environment (vitest.config.js):
 *   npx vitest run tests/interfaces/web_terminal/requests-dialog.test.mjs
 *
 * The dialog is driven with a fake client whose answers are the route shapes
 * (`GET /api/terminal/requests` list answer, `GET /{id}`, `GET /{id}/session`,
 * the write answers, and the 409 `already_answered` frame). The 200-row test holds no time budget.
 */

import { test, expect, describe, afterEach, vi } from 'vitest';

import {
  ATTACHED_LABEL,
  ATTACHED_SAYS,
  CHANGE_ENDED,
  CHANGE_NEEDS_ACCESS,
  CHANGE_NEXT_RECEIVER,
  CHANGE_NEXT_SENDER,
  NOT_ATTACHED,
  SAY_CLOSE,
  SAY_CLOSED,
  SAY_DECLINE,
  SAY_MINE_OPEN,
  SAY_NOTHING_CLOSES,
  SAY_NOTICE,
  SAY_NOTICE_RECEIVER,
  SAY_RECEIVER_CLOSES,
  START_CLOSES_LIMIT,
  START_HOW,
  when,
} from '../../../src/osprey/interfaces/web_terminal/static/js/requests-client.js';
import { openRequestsDialog } from '../../../src/osprey/interfaces/web_terminal/static/js/requests-dialog.js';
import {
  POSTING,
  POST_LATE,
  POST_POLL_MS,
  POST_WAIT_MS,
} from '../../../src/osprey/interfaces/web_terminal/static/js/requests-draft.js';
import { qs } from '../_support/dom.mjs';

const NOW = new Date('2026-12-03T12:00:00Z');

/** @param {object} over */
function request(over = {}) {
  return {
    id: 'sp:alice:e1',
    kind: 'access',
    title: 'Logbook panel for login alice',
    text: 'I am on owl shift this week.',
    sender: 'alice',
    filed_at: '2026-12-03T11:00:00Z',
    origin: 'form',
    facts: { Panel: 'Logbook' },
    subject_key: null,
    client_token: null,
    state: 'open',
    cause: null,
    closed_by: null,
    closed_at: null,
    close_text: null,
    checkable: null,
    stale: null,
    session_attached: false,
    thread: [],
    issue: null,
    posted: null,
    seeded: false,
    change: null,
    unread: false,
    ...over,
  };
}

/** @param {any[]} requests @param {object} over */
function listing(requests, over = {}) {
  return {
    requests,
    caller_is_person: true,
    caller_is_receiver: false,
    receiver_posture: 'present',
    tracker_configured: false,
    ...over,
  };
}

/** @param {any} data */
const ok = (data) => ({ ok: true, status: 200, data });

/**
 * A fake client. `list` answers each call from `answers` in turn (the last
 * one repeats); every other method answers `ok(<the request>)` from the list
 * answer last handed out, unless set.
 *
 * @param {any[]} answers list answers
 * @returns {any}
 */
function fakeClient(answers) {
  let at = 0;
  const current = () => answers[Math.min(at, answers.length - 1)];
  // `get` and the writes answer from the list answer last handed out.
  /** @param {string} id */
  const find = (id) =>
    answers[Math.min(Math.max(at - 1, 0), answers.length - 1)].requests.find(
      (/** @type {any} */ r) => r.id === id
    );
  return {
    list: vi.fn(async () => {
      const answer = current();
      at += 1;
      return ok(answer);
    }),
    get: vi.fn(async (id) => ok(find(id))),
    session: vi.fn(async () => ok({ turns: [], truncated: false, steps: 0 })),
    reply: vi.fn(async (id) => ok(find(id))),
    close: vi.fn(async (id) => ok(find(id))),
    withdraw: vi.fn(async (id) => ok(find(id))),
    seen: vi.fn(async () => ok({ ok: true })),
  };
}

/** Let every pending promise and its follow-ups run. */
async function settle() {
  for (let i = 0; i < 6; i += 1) await new Promise((resolve) => setTimeout(resolve, 0));
}

/** @type {Array<{close: () => boolean}>} */
let opened = [];

/**
 * @param {any} client
 * @param {object} [extra]
 */
async function open(client, extra = {}) {
  const dialog = openRequestsDialog({ client, login: 'alice', now: () => NOW, ...extra });
  opened.push(dialog);
  await settle();
  return dialog;
}

/** @param {any} dialog */
function rows(dialog) {
  return /** @type {HTMLElement[]} */ (
    Array.from(dialog.api.dialog.querySelectorAll('[role="option"]'))
  );
}

/** @param {any} dialog @param {string} id */
async function pick(dialog, id) {
  dialog.api.select(id);
  await settle();
}

/** @param {any} dialog */
function actions(dialog) {
  return Array.from(dialog.api.dialog.querySelectorAll('.osprey-detail-foot [data-action]')).map(
    (b) => /** @type {HTMLElement} */ (b).dataset.action
  );
}

/** The foot's first line. @param {any} dialog */
function say(dialog) {
  return qs(dialog.api.dialog, '.osprey-detail-foot .rq-say').textContent;
}

/** Every line of the foot. @param {any} dialog */
function lines(dialog) {
  return Array.from(dialog.api.dialog.querySelectorAll('.osprey-detail-foot .rq-say')).map(
    (l) => l.textContent
  );
}

/** @param {any} dialog */
function heads(dialog) {
  return Array.from(dialog.api.dialog.querySelectorAll('.osprey-list-head')).map(
    (h) => h.textContent
  );
}

/** @param {any} dialog @param {string} action */
function press(dialog, action) {
  qs(dialog.api.dialog, `.osprey-detail-foot [data-action="${action}"]`).click();
}

/** @param {any} dialog @param {string} text */
function type(dialog, text) {
  const input = qs(dialog.api.dialog, '.rq-reply', HTMLInputElement);
  input.value = text;
  input.dispatchEvent(new Event('input'));
}

afterEach(() => {
  for (const dialog of opened) dialog.close();
  opened = [];
  document.body.replaceChildren();
});

/** A thread closed by `by` with `cause` and its reason or note. */
const closed = (/** @type {object} */ over = {}) =>
  request({
    state: 'closed',
    cause: 'declined',
    closed_by: 'carol',
    closed_at: '2026-12-03T11:40:00Z',
    close_text: 'Not this run.',
    ...over,
  });

describe('the list', () => {
  test('rows carry kind, title, sender, time, state and the unread mark', async () => {
    const answer = listing(
      [
        request({
          id: 'r1',
          sender: 'dave',
          kind: 'machine_data',
          title: 'Add SR01C:HCM2:SP',
          unread: true,
        }),
        closed({ id: 'r2', title: 'Write tier', filed_at: '2026-11-24T10:00:00Z' }),
      ],
      { caller_is_receiver: true }
    );
    const dialog = await open(fakeClient([answer]));
    const [first, second] = rows(dialog);
    expect(first.dataset.id).toBe('r1');
    expect(first.classList.contains('unread')).toBe(true);
    expect(first.querySelector('.osprey-list-title')?.textContent).toBe('Add SR01C:HCM2:SP');
    expect(first.querySelector('time')?.textContent).toBe(when('2026-12-03T11:00:00Z', NOW));
    expect(first.querySelector('.rq-state')?.textContent).toBe('open');
    expect(first.querySelector('.rq-state')?.getAttribute('data-s')).toBe('open');
    expect(first.querySelector('.osprey-list-meta')?.textContent).toContain('dave · Machine data');
    expect(first.querySelector('svg, .osprey-ic')).not.toBeNull();
    // The caller's own request names no sender.
    expect(second.querySelector('.osprey-list-meta')?.textContent).toBe('closedAccess');
    expect(second.querySelector('.rq-state')?.getAttribute('data-s')).toBe('closed');
    expect(second.classList.contains('unread')).toBe(false);
    expect(second.querySelector('time')?.textContent).toBe(when('2026-11-24T10:00:00Z', NOW));
    expect(heads(dialog)).toEqual(['Open · 1', 'Closed']);
    expect(qs(dialog.api.dialog, '.osprey-list-detail-sub').textContent).toBe('1 open');
  });

  test('renders 200 rows', async () => {
    const many = Array.from({ length: 200 }, (_, i) =>
      i % 2 ? request({ id: `r${i}`, title: `Request ${i}` }) : closed({ id: `r${i}` })
    );
    const dialog = await open(fakeClient([listing(many)]));
    expect(rows(dialog)).toHaveLength(200);
    expect(heads(dialog)).toEqual(['Open · 100', 'Closed']);
  });

  test('Notices sit in their own group, open or closed', async () => {
    const answer = listing([
      request({ id: 'n1', kind: 'notice', sender: 'carol', title: 'Rebuild Thursday' }),
      request({ id: 'n2', kind: 'notice', sender: 'carol', state: 'closed', cause: 'expired' }),
    ]);
    const dialog = await open(fakeClient([answer]));
    expect(heads(dialog)).toEqual(['Open · 0', 'Closed', 'Notices']);
    expect(rows(dialog).map((r) => r.dataset.id)).toEqual(['n1', 'n2']);
  });

  test('a list that cannot be read shows an error state', async () => {
    const client = fakeClient([listing([])]);
    client.list.mockResolvedValue({
      ok: false,
      status: 503,
      reason: 'record_unavailable',
      message: 'The record cannot be reached. Try again shortly.',
      request: null,
    });
    const dialog = await open(client);
    expect(dialog.api.dialog.querySelector('.osprey-list-detail-rows')?.textContent).toContain(
      'The record cannot be reached'
    );
  });

  test('a sender with no receiver in the deployment is told so', async () => {
    const dialog = await open(fakeClient([listing([], { receiver_posture: 'none' })]));
    expect(qs(dialog.api.dialog, '.osprey-list-detail-sub').textContent).toContain('host operator');
  });

  test('the caller named by the list answer wins over the option', async () => {
    const answer = listing([request({ id: 'r1', sender: 'bob' })], { caller: 'bob' });
    const dialog = await open(fakeClient([answer]));
    await pick(dialog, 'r1');
    expect(actions(dialog)).toEqual(['reply', 'withdraw']);
  });
});

describe('the detail', () => {
  test('shows the origin line, facts and thread', async () => {
    const answer = listing([
      request({
        id: 'r1',
        origin: 'limits',
        facts: { Channel: 'SR01C:HCM2:SP', Turn: { text: 'hi' } },
        thread: [
          { author: 'carol', at: '2026-12-03T11:31:00Z', text: 'In Thursday rebuild.', via: null },
        ],
      }),
    ]);
    const dialog = await open(fakeClient([answer]));
    await pick(dialog, 'r1');
    const detail = qs(dialog.api.dialog, '.osprey-detail');
    expect(qs(detail, '.rq-detail-title').textContent).toBe('Logbook panel for login alice');
    expect(qs(detail, '.rq-meta .rq-state').textContent).toBe('open');
    expect(qs(detail, '.rq-origin').textContent).toBe('Filed from a refused write');
    expect(qs(detail, '.rq-facts').textContent).toContain('ChannelSR01C:HCM2:SP');
    expect(qs(detail, '.rq-facts').textContent).toContain('{"text":"hi"}');
    const thread = qs(detail, '.rq-thread');
    const items = Array.from(thread.children).map((c) => c.textContent);
    expect(items[0]).toContain('alice filed the request');
    expect(items[1]).toContain('I am on owl shift');
    expect(items[2]).toContain('In Thursday rebuild.');
    expect(thread.querySelector('.rq-msg.mine')?.textContent).toContain('owl shift');
  });

  test('an open thread nothing checks says nothing closes it on its own', async () => {
    const answer = listing([request({ id: 'r1', sender: 'dave' })], { caller_is_receiver: true });
    const dialog = await open(fakeClient([answer]), { login: 'carol' });
    await pick(dialog, 'r1');
    // What Close request needs is not said before it is clicked.
    expect(lines(dialog)).toEqual([SAY_NOTHING_CLOSES, SAY_RECEIVER_CLOSES]);
    expect(qs(dialog.api.dialog, '.osprey-detail-foot .rq-say').getAttribute('role')).toBe(
      'status'
    );
    expect(qs(dialog.api.dialog, '.rq-reply', HTMLInputElement).placeholder).toBe(
      'Reply, or the note that goes with Close request'
    );
  });

  test("the request action reads Close request, beside the dialog's own Close", async () => {
    const answer = listing([request({ id: 'r1', sender: 'dave' })], { caller_is_receiver: true });
    const dialog = await open(fakeClient([answer]), { login: 'carol' });
    await pick(dialog, 'r1');
    expect(qs(dialog.api.dialog, '.osprey-detail-foot [data-action="close"]').textContent).toBe(
      'Close request'
    );
  });

  test("a person's decline is one entry: who, the verb and the reason together", async () => {
    const answer = listing([closed({ id: 'r1' })]);
    const dialog = await open(fakeClient([answer]));
    await pick(dialog, 'r1');
    // The foot does not repeat how it closed.
    expect(lines(dialog)).toEqual([SAY_CLOSED]);
    const thread = qs(dialog.api.dialog, '.rq-thread');
    const events = [...thread.querySelectorAll('.rq-ev')].map((e) => e.textContent);
    expect(events.join(' ')).not.toContain('Declined');
    const answerMsg = [...thread.querySelectorAll('.rq-msg')].at(-1);
    expect(answerMsg?.querySelector('.rq-msg-who')?.textContent).toBe(
      `Declined by carol · ${when('2026-12-03T11:40:00Z', NOW)}`
    );
    expect(answerMsg?.querySelector('.rq-msg-text')?.textContent).toBe('Not this run.');
    expect(dialog.api.dialog.textContent.split('Declined').length - 1).toBe(1);
    // The filing text is never read as the reason.
    expect(answerMsg?.textContent).not.toContain('owl shift');
  });

  test('a withdrawal is one event line, and the foot does not repeat it', async () => {
    const answer = listing([
      closed({ id: 'r1', cause: 'withdrawn', closed_by: 'bob', close_text: null }),
    ]);
    const dialog = await open(fakeClient([answer]));
    await pick(dialog, 'r1');
    expect(lines(dialog)).toEqual([SAY_CLOSED]);
    const thread = qs(dialog.api.dialog, '.rq-thread');
    expect([...thread.querySelectorAll('.rq-ev')].at(-1)?.textContent).toBe(
      `Withdrawn by bob · ${when('2026-12-03T11:40:00Z', NOW)}`
    );
    expect(dialog.api.dialog.textContent.split('Withdrawn').length - 1).toBe(1);
  });

  test("a start's close is one event line with its reason, and no one's message", async () => {
    for (const closer of [null, 'thellert']) {
      const answer = listing([
        closed({
          id: 'r1',
          cause: 'lifted',
          closed_by: closer,
          closed_via: 'host',
          close_text: 'login bob may now write',
        }),
      ]);
      const dialog = await open(fakeClient([answer]));
      await pick(dialog, 'r1');
      expect(lines(dialog)).toEqual([SAY_CLOSED]);
      const thread = qs(dialog.api.dialog, '.rq-thread');
      const events = [...thread.querySelectorAll('.rq-ev')];
      expect(events.at(-1)?.textContent).toBe(
        `Lifted by a start · login bob may now write · ${when('2026-12-03T11:40:00Z', NOW)}`
      );
      expect(dialog.api.dialog.textContent.split('Lifted').length - 1).toBe(1);
      // Only the filing text is a message; the host account is named nowhere.
      expect(thread.querySelectorAll('.rq-msg')).toHaveLength(1);
      expect(dialog.api.dialog.textContent).not.toContain('thellert');
      dialog.close();
    }
  });

  test("the CANOPY review's close is one event line, never a message", async () => {
    const answer = listing([
      closed({
        id: 'r1',
        kind: 'publish',
        cause: 'library_rejected',
        closed_by: 'thellert',
        closed_via: 'host',
        close_text: 'duplicate',
      }),
    ]);
    const dialog = await open(fakeClient([answer]));
    await pick(dialog, 'r1');
    const thread = qs(dialog.api.dialog, '.rq-thread');
    expect([...thread.querySelectorAll('.rq-ev')].at(-1)?.textContent).toContain(
      'Rejected in the host review · duplicate'
    );
    expect(thread.querySelectorAll('.rq-msg')).toHaveLength(1);
    expect(dialog.api.dialog.textContent).not.toContain('thellert');
  });

  test('a decline and a reply written on the host read as the host', async () => {
    const answer = listing([
      closed({
        id: 'r1',
        closed_by: 'thellert',
        closed_via: 'host',
        thread: [{ author: 'thellert', at: '2026-12-03T11:30:00Z', text: 'Looking.', via: 'host' }],
      }),
    ]);
    const dialog = await open(fakeClient([answer]), { login: 'thellert' });
    await pick(dialog, 'r1');
    // Neither sender nor receiver: the foot says nothing; the thread says it once.
    expect(lines(dialog)).toEqual([]);
    const thread = qs(dialog.api.dialog, '.rq-thread');
    const who = [...thread.querySelectorAll('.rq-msg-who')].map((w) => w.textContent);
    expect(who[1]?.startsWith('the host ·')).toBe(true);
    expect(who.at(-1)?.startsWith('Declined by the host ·')).toBe(true);
    expect(thread.querySelectorAll('.rq-msg.mine')).toHaveLength(0);
    expect(dialog.api.dialog.textContent).not.toContain('thellert');
  });

  test('a closed thread is read-only for its sender and a receiver', async () => {
    const mine = await open(fakeClient([listing([closed({ id: 'r1' })])]));
    await pick(mine, 'r1');
    expect(actions(mine)).toEqual([]);
    expect(mine.api.dialog.querySelector('.rq-reply')).toBeNull();
    mine.close();
    const theirs = await open(
      fakeClient([listing([closed({ id: 'r1', sender: 'dave' })], { caller_is_receiver: true })]),
      { login: 'carol' }
    );
    await pick(theirs, 'r1');
    expect(actions(theirs)).toEqual([]);
    expect(theirs.api.dialog.querySelector('.rq-reply')).toBeNull();
  });

  test('a posted issue shows its link in a new tab', async () => {
    const answer = listing([
      request({
        id: 'r1',
        issue: {
          key: 'k',
          title: 't',
          body: 'b',
          labels: [],
          by: 'carol',
          at: '2026-12-03T11:50:00Z',
        },
        posted: { url: 'https://tracker.example/issues/88' },
      }),
    ]);
    const dialog = await open(fakeClient([answer]));
    await pick(dialog, 'r1');
    const line = qs(dialog.api.dialog, '.rq-issue');
    const link = qs(line, 'a', HTMLAnchorElement);
    expect(link.href).toBe('https://tracker.example/issues/88');
    expect(link.target).toBe('_blank');
    expect(link.rel).toBe('noopener noreferrer');
    expect(line.textContent).toContain('posted by carol');
  });

  test('an issue the tracker refused says so, with no link', async () => {
    const answer = listing([
      request({
        id: 'r1',
        issue: { key: 'k', title: 't', body: 'b', labels: [], by: 'carol', at: null },
        posted: { error: 'token expired', permanent: true },
      }),
    ]);
    const dialog = await open(fakeClient([answer]));
    await pick(dialog, 'r1');
    const line = qs(dialog.api.dialog, '.rq-issue.failed');
    expect(line.textContent).toContain('The tracker refused the issue: token expired');
    expect(line.querySelector('a')).toBeNull();
  });

  test('a non-http issue URL draws no link', async () => {
    const answer = listing([
      request({
        id: 'r1',
        issue: { key: 'k', title: 't', body: 'b', labels: [], by: 'carol', at: null },
        posted: { url: 'javascript:alert(1)' },
      }),
    ]);
    const dialog = await open(fakeClient([answer]));
    await pick(dialog, 'r1');
    expect(dialog.api.dialog.querySelector('.osprey-detail a')).toBeNull();
  });

  test('no issue draws no issue line', async () => {
    const dialog = await open(fakeClient([listing([request({ id: 'r1' })])]));
    await pick(dialog, 'r1');
    expect(dialog.api.dialog.querySelector('.rq-issue')).toBeNull();
  });

  test('opening an unread request marks it seen; a read one is not posted', async () => {
    const answer = listing([request({ id: 'r1', unread: true }), request({ id: 'r2' })]);
    const client = fakeClient([answer]);
    const dialog = await open(client);
    await pick(dialog, 'r1');
    expect(client.seen).toHaveBeenCalledWith('r1', 'r1');
    expect(rows(dialog)[0].classList.contains('unread')).toBe(false);
    await pick(dialog, 'r2');
    expect(client.seen).toHaveBeenCalledTimes(1);
  });

  test('a seen the server refused keeps the mark', async () => {
    const client = fakeClient([listing([request({ id: 'r1', unread: true })])]);
    client.seen.mockResolvedValue({
      ok: false,
      status: 503,
      reason: null,
      message: 'x',
      request: null,
    });
    const dialog = await open(client);
    await pick(dialog, 'r1');
    expect(rows(dialog)[0].classList.contains('unread')).toBe(true);
  });

  test('the select option opens a request once the list is in', async () => {
    const dialog = await open(
      fakeClient([listing([request({ id: 'r1' }), request({ id: 'r2' })])]),
      { select: 'r2' }
    );
    expect(dialog.api.selected()).toBe('r2');
  });
});

describe('the attached session', () => {
  const SESSION = {
    turns: [
      { role: 'user', text: 'Why is the archiver plot empty?', at: '2026-12-03T10:58:00Z' },
      { role: 'assistant', text: 'The trace stops at 05:58.', at: '2026-12-03T10:59:00Z' },
    ],
    truncated: true,
    steps: 14,
  };

  /** @param {object} over */
  async function problem(over = {}) {
    const p = request({ id: 'p1', kind: 'problem', session_attached: true, ...over });
    const client = fakeClient([listing([p], { caller_is_receiver: true })]);
    client.session.mockResolvedValue(ok(SESSION));
    const dialog = await open(client, { login: 'carol' });
    await pick(dialog, 'p1');
    return { dialog, client };
  }

  test('is read on demand and rendered as the turns up to the filing', async () => {
    const { dialog, client } = await problem();
    expect(client.session).toHaveBeenCalledWith('p1');
    const detail = qs(dialog.api.dialog, '.osprey-detail');
    const block = qs(detail, 'details.rq-session', HTMLDetailsElement);
    // Collapsed to one line, so the thread stays in view.
    expect(block.open).toBe(false);
    expect(qs(block, 'summary').textContent).toBe(`${ATTACHED_LABEL} · 1 turn · read-only`);
    expect(qs(block, '.rq-session-says').textContent).toBe(ATTACHED_SAYS);
    expect(block.textContent).toContain('Earlier turns are not shown.');
    const turns = [...block.querySelectorAll('.rq-turn')];
    expect(turns.map((t) => /** @type {HTMLElement} */ (t).dataset.role)).toEqual([
      'user',
      'assistant',
    ]);
    expect(qs(turns[0], '.rq-turn-who').textContent).toContain('alice');
    expect(qs(turns[0], '.rq-turn-text').textContent).toBe('Why is the archiver plot empty?');
    expect(qs(turns[1], '.rq-turn-who').textContent).toContain('Agent');
  });

  test('sits after the facts and before the thread, and stays open across a redraw', async () => {
    const { dialog } = await problem({ facts: { Panel: 'Archiver' } });
    const body = qs(dialog.api.dialog, '.osprey-detail-body');
    const order = [...body.children].map((c) => c.className.split(' ')[0]);
    expect(order.indexOf('rq-session')).toBe(order.indexOf('rq-facts') + 1);
    expect(order.indexOf('rq-session')).toBeLessThan(order.indexOf('rq-thread'));
    const block = qs(body, 'details.rq-session', HTMLDetailsElement);
    block.open = true;
    block.dispatchEvent(new Event('toggle'));
    dialog.api.refresh();
    await settle();
    expect(qs(dialog.api.dialog, 'details.rq-session', HTMLDetailsElement).open).toBe(true);
  });

  test('is read once per request, not on every redraw', async () => {
    const { dialog, client } = await problem();
    dialog.api.refresh();
    await settle();
    await dialog.reload();
    await settle();
    expect(client.session).toHaveBeenCalledTimes(1);
  });

  test('a session the server refuses says so in the block', async () => {
    const p = request({ id: 'p1', kind: 'problem', session_attached: true });
    const client = fakeClient([listing([p])]);
    client.session.mockResolvedValue({
      ok: false,
      status: 503,
      reason: 'record_unavailable',
      message: 'The record cannot be reached. Try again shortly.',
      request: null,
    });
    const dialog = await open(client);
    await pick(dialog, 'p1');
    expect(qs(dialog.api.dialog, '.rq-session.failed').textContent).toContain(
      'The record cannot be reached'
    );
  });

  test('a thread without an attached session shows no session block and reads none', async () => {
    const p = request({ id: 'p1', kind: 'problem', session_attached: false });
    const client = fakeClient([listing([p])]);
    const dialog = await open(client);
    await pick(dialog, 'p1');
    expect(client.session).not.toHaveBeenCalled();
    expect(dialog.api.dialog.querySelector('.rq-session, .rq-turn')).toBeNull();
    const heads_ = [...dialog.api.dialog.querySelectorAll('.osprey-detail .rq-section')].map(
      (s) => s.textContent
    );
    expect(heads_).not.toContain(ATTACHED_LABEL);
    expect(qs(dialog.api.dialog, '.rq-session-none').textContent).toBe(NOT_ATTACHED);
  });
});

describe('actions follow standing and sender', () => {
  test('a receiver on an open thread nothing checks: reply, close', async () => {
    const answer = listing([request({ id: 'r1', sender: 'dave' })], { caller_is_receiver: true });
    const dialog = await open(fakeClient([answer]), { login: 'carol' });
    await pick(dialog, 'r1');
    expect(actions(dialog)).toEqual(['reply', 'close']);
  });

  test('a receiver on a thread a start checks: reply, decline', async () => {
    const answer = listing(
      [request({ id: 'r1', sender: 'dave', kind: 'machine_data', checkable: 'start' })],
      { caller_is_receiver: true }
    );
    const dialog = await open(fakeClient([answer]), { login: 'carol' });
    await pick(dialog, 'r1');
    expect(actions(dialog)).toEqual(['reply', 'decline']);
    expect(lines(dialog)).toEqual([START_CLOSES_LIMIT, START_HOW]);
  });

  test('Draft with agent is never a foot button', async () => {
    const answer = listing([request({ id: 'r1', sender: 'dave' })], {
      caller_is_receiver: true,
      tracker_configured: true,
    });
    const dialog = await open(fakeClient([answer]), { login: 'carol' });
    await pick(dialog, 'r1');
    expect(actions(dialog)).toEqual(['reply', 'close']);
  });

  test("a receiver's own request gets the sender's actions", async () => {
    const answer = listing([request({ id: 'r1', sender: 'carol' })], { caller_is_receiver: true });
    const dialog = await open(fakeClient([answer]), { login: 'carol' });
    await pick(dialog, 'r1');
    expect(actions(dialog)).toEqual(['reply', 'withdraw']);
  });

  test('the sender of an open thread: reply, withdraw', async () => {
    const dialog = await open(fakeClient([listing([request({ id: 'r1' })])]));
    await pick(dialog, 'r1');
    expect(actions(dialog)).toEqual(['reply', 'withdraw']);
    expect(lines(dialog)).toEqual([SAY_NOTHING_CLOSES, SAY_RECEIVER_CLOSES, SAY_MINE_OPEN]);
  });

  test('a non-receiver never sees an answer, even on a request not theirs', async () => {
    const answer = listing([request({ id: 'r1', sender: 'dave' })], { caller_is_receiver: false });
    const dialog = await open(fakeClient([answer]));
    await pick(dialog, 'r1');
    expect(actions(dialog)).toEqual([]);
  });

  test('a Notice: a receiver may withdraw it, a person may only read it', async () => {
    const notice = request({ id: 'n1', kind: 'notice', sender: 'frank' });
    const carol = await open(fakeClient([listing([notice], { caller_is_receiver: true })]), {
      login: 'carol',
    });
    await pick(carol, 'n1');
    expect(actions(carol)).toEqual(['withdraw']);
    expect(say(carol)).toBe(SAY_NOTICE_RECEIVER);
    carol.close();
    const alice = await open(fakeClient([listing([notice])]));
    await pick(alice, 'n1');
    expect(actions(alice)).toEqual([]);
    expect(say(alice)).toBe(SAY_NOTICE);
    expect(alice.api.dialog.querySelector('.rq-reply')).toBeNull();
  });

  test('a Notice reads as its text: no state, no thread, no session, to every login', async () => {
    const notice = request({
      id: 'n1',
      kind: 'notice',
      sender: 'frank',
      text: 'Rebuild at 07:00.',
    });
    const dialog = await open(fakeClient([listing([notice])]));
    const [row] = rows(dialog);
    expect(row.querySelector('.rq-state')).toBeNull();
    await pick(dialog, 'n1');
    const detail = qs(dialog.api.dialog, '.osprey-detail');
    expect(detail.querySelector('.rq-state')).toBeNull();
    expect(detail.querySelector('.rq-thread')).toBeNull();
    expect(detail.querySelector('.rq-session, .rq-session-none')).toBeNull();
    expect(qs(detail, '.rq-meta').textContent).toContain('to every login');
    expect(qs(detail, '.rq-notice-text').textContent).toBe('Rebuild at 07:00.');
  });

  test('a withdrawn Notice shows that it closed and how', async () => {
    const notice = request({
      id: 'n1',
      kind: 'notice',
      sender: 'frank',
      state: 'closed',
      cause: 'withdrawn',
      closed_by: 'frank',
      closed_at: '2026-12-03T11:30:00Z',
    });
    const dialog = await open(fakeClient([listing([notice])]));
    await pick(dialog, 'n1');
    expect(qs(dialog.api.dialog, '.osprey-detail .rq-state').textContent).toBe('closed');
    expect(say(dialog)).toBe('Withdrawn by frank');
  });

  test('a fact name reads as words in the detail', async () => {
    const answer = listing([request({ id: 'r1', facts: { attempted_value: 14 } })]);
    const dialog = await open(fakeClient([answer]));
    await pick(dialog, 'r1');
    expect(qs(dialog.api.dialog, '.rq-facts dt').textContent).toBe('Requested value');
  });

  test('an Access offer from a refused call shows no internal word but the tool id', async () => {
    const offer = request({
      id: 'r1',
      kind: 'access',
      facts: { tool: 'mcp__control__channel_write', reason: 'tier_never' },
    });
    const dialog = await open(fakeClient([listing([offer], { caller_is_receiver: true })]), {
      login: 'carol',
    });
    await pick(dialog, 'r1');
    const text = qs(dialog.api.dialog, '.rq-facts').textContent ?? '';
    expect(text).not.toContain('tier_never');
    expect(text).not.toMatch(/\breason\b/);
    expect(text).toContain('Write tier of the login allows no writes');
    expect(qs(dialog.api.dialog, '.rq-facts code').textContent).toBe('mcp__control__channel_write');
  });
});

describe('writes', () => {
  test('close sends the typed note and redraws read-only from the answer', async () => {
    const open_ = request({ id: 'r1', sender: 'dave' });
    const done = closed({
      id: 'r1',
      sender: 'dave',
      cause: 'closed',
      closed_by: 'carol',
      close_text: 'Fixed in the rebuild.',
    });
    const client = fakeClient([
      listing([open_], { caller_is_receiver: true }),
      listing([done], { caller_is_receiver: true }),
    ]);
    client.close.mockResolvedValue(ok(done));
    const dialog = await open(client, { login: 'carol' });
    await pick(dialog, 'r1');
    type(dialog, 'Fixed in the rebuild.');
    press(dialog, 'close');
    await settle();
    expect(client.close).toHaveBeenCalledWith('r1', 'closed', 'Fixed in the rebuild.');
    expect(actions(dialog)).toEqual([]);
    expect(dialog.api.dialog.querySelector('.rq-reply')).toBeNull();
    expect(say(dialog)).toBe(SAY_CLOSED);
    const note = [...dialog.api.dialog.querySelectorAll('.rq-thread .rq-msg')].at(-1);
    expect(note?.querySelector('.rq-msg-who')?.textContent).toContain('Closed by carol ·');
    expect(note?.querySelector('.rq-msg-text')?.textContent).toBe('Fixed in the rebuild.');
    expect(rows(dialog)[0].querySelector('.rq-state')?.textContent).toBe('closed');
    expect(heads(dialog)).toEqual(['Open · 0', 'Closed']);
  });

  test('close without a note sends nothing and says why', async () => {
    const client = fakeClient([
      listing([request({ id: 'r1', sender: 'dave' })], { caller_is_receiver: true }),
    ]);
    const dialog = await open(client, { login: 'carol' });
    await pick(dialog, 'r1');
    type(dialog, '   ');
    press(dialog, 'close');
    await settle();
    expect(client.close).not.toHaveBeenCalled();
    expect(say(dialog)).toBe(SAY_CLOSE);
    expect(lines(dialog)).toEqual([SAY_CLOSE]);
  });

  test('decline sends the typed reason', async () => {
    const client = fakeClient([
      listing([request({ id: 'r1', sender: 'dave', checkable: 'start' })], {
        caller_is_receiver: true,
      }),
    ]);
    const dialog = await open(client, { login: 'carol' });
    await pick(dialog, 'r1');
    type(dialog, 'Not this run.');
    press(dialog, 'decline');
    await settle();
    expect(client.close).toHaveBeenCalledWith('r1', 'declined', 'Not this run.');
  });

  test('decline without a reason sends nothing and says why', async () => {
    const client = fakeClient([
      listing([request({ id: 'r1', sender: 'dave', checkable: 'canopy' })], {
        caller_is_receiver: true,
      }),
    ]);
    const dialog = await open(client, { login: 'carol' });
    await pick(dialog, 'r1');
    press(dialog, 'decline');
    await settle();
    expect(client.close).not.toHaveBeenCalled();
    expect(say(dialog)).toBe(SAY_DECLINE);
  });

  test('a lost answer shows it was already answered and redraws', async () => {
    const open_ = request({ id: 'r1', sender: 'dave' });
    const standing = closed({
      id: 'r1',
      sender: 'dave',
      closed_by: 'frank',
      close_text: 'Not now.',
    });
    const client = fakeClient([
      listing([open_], { caller_is_receiver: true }),
      listing([standing], { caller_is_receiver: true }),
    ]);
    client.close.mockResolvedValue({
      ok: false,
      status: 409,
      reason: 'already_answered',
      message: 'Someone else answered first.',
      request: standing,
    });
    const dialog = await open(client, { login: 'carol' });
    await pick(dialog, 'r1');
    type(dialog, 'Fine by me.');
    press(dialog, 'close');
    await settle();
    expect(say(dialog)).toBe('Already answered: Declined by frank.');
    expect(actions(dialog)).toEqual([]);
    expect(qs(dialog.api.dialog, '.osprey-detail .rq-state').textContent).toBe('closed');
    const answer = [...dialog.api.dialog.querySelectorAll('.rq-thread .rq-msg')].at(-1);
    expect(answer?.querySelector('.rq-msg-who')?.textContent).toContain('Declined by frank ·');
    expect(answer?.querySelector('.rq-msg-text')?.textContent).toBe('Not now.');
    expect(client.list).toHaveBeenCalledTimes(2);
  });

  test('a failed reply keeps the typed text and shows the error', async () => {
    const client = fakeClient([listing([request({ id: 'r1' })])]);
    client.reply.mockResolvedValue({
      ok: false,
      status: 503,
      reason: 'record_unavailable',
      message: 'The record cannot be reached. Try again shortly.',
      request: null,
    });
    const dialog = await open(client);
    await pick(dialog, 'r1');
    type(dialog, 'Still needed.');
    press(dialog, 'reply');
    await settle();
    expect(client.reply).toHaveBeenCalledWith('r1', 'Still needed.');
    expect(say(dialog)).toContain('The record cannot be reached');
    expect(qs(dialog.api.dialog, '.rq-reply', HTMLInputElement).value).toBe('Still needed.');
  });

  test('an empty reply sends nothing', async () => {
    const client = fakeClient([listing([request({ id: 'r1' })])]);
    const dialog = await open(client);
    await pick(dialog, 'r1');
    press(dialog, 'reply');
    await settle();
    expect(client.reply).not.toHaveBeenCalled();
  });

  test('withdraw reaches the client', async () => {
    const client = fakeClient([listing([request({ id: 'r1' })])]);
    const alice = await open(client);
    await pick(alice, 'r1');
    press(alice, 'withdraw');
    await settle();
    expect(client.withdraw).toHaveBeenCalledWith('r1');
  });
});

describe('a prepared limit change', () => {
  const URL_ = 'https://github.com/acme/machine/pull/1';
  /** @param {object} over */
  const change = (over) => ({
    prepared: null,
    field: null,
    old: null,
    new: null,
    skipped: null,
    closed: null,
    error: null,
    ...over,
  });
  const PREPARED = change({ prepared: URL_, field: 'max_value', old: 12, new: 14 });
  /** @param {object} over */
  const machine = (over = {}) =>
    request({
      id: 'r1',
      kind: 'machine_data',
      sender: 'dave',
      origin: 'limits',
      subject_key: 'SR:HCM1:SP',
      checkable: 'start',
      facts: { channel: 'SR:HCM1:SP', attempted_value: 14 },
      change: PREPARED,
      ...over,
    });

  /** @param {any} dialog @returns {HTMLElement} */
  const block = (dialog) => dialog.api.dialog.querySelector('.osprey-detail .rq-change');
  /** @param {any} dialog */
  const facts = (dialog) =>
    Object.fromEntries(
      [...block(dialog).querySelectorAll('dt')].map((dt) => [
        dt.textContent,
        /** @type {HTMLElement} */ (dt.nextElementSibling).textContent,
      ])
    );

  /** @param {object} over */
  async function asReceiver(over = {}) {
    const client = fakeClient([listing([machine(over)], { caller_is_receiver: true })]);
    const dialog = await open(client, { login: 'carol' });
    await pick(dialog, 'r1');
    return { dialog, client };
  }

  test('a receiver sees the edit and the next step; Open is the primary action', async () => {
    const { dialog } = await asReceiver();
    expect(facts(dialog)).toEqual({
      Edit: 'max_value of SR:HCM1:SP: 12 → 14',
      Next: CHANGE_NEXT_RECEIVER,
    });
    expect(actions(dialog)).toEqual(['reply', 'decline', 'open']);
    const link = qs(
      dialog.api.dialog,
      '.osprey-detail-foot [data-action="open"]',
      HTMLAnchorElement
    );
    expect(link.getAttribute('href')).toBe(URL_);
    expect(link.target).toBe('_blank');
    expect(link.rel).toBe('noopener noreferrer');
    expect(link.classList.contains('primary')).toBe(true);
    expect(link.textContent).toBe('Open');
    // One Open per view: the block does not repeat the foot's.
    expect(block(dialog).querySelector('a')).toBeNull();
  });

  test('the sender sees the edit, the next step and Open, which needs repository access', async () => {
    const dialog = await open(fakeClient([listing([machine({ sender: 'alice' })])]));
    await pick(dialog, 'r1');
    expect(facts(dialog)).toEqual({
      Edit: 'max_value of SR:HCM1:SP: 12 → 14',
      Next: CHANGE_NEXT_SENDER,
      Review: `Open${CHANGE_NEEDS_ACCESS}`,
    });
    const link = qs(block(dialog), 'a', HTMLAnchorElement);
    expect(link.getAttribute('href')).toBe(URL_);
    expect(actions(dialog)).toEqual(['reply', 'withdraw']);
  });

  test('a closed thread keeps its change block, read-only', async () => {
    const { dialog } = await asReceiver({
      state: 'closed',
      cause: 'declined',
      closed_by: 'carol',
      closed_at: '2026-12-03T11:40:00Z',
      close_text: 'Not this run.',
      change: { ...PREPARED, closed: 'closed' },
    });
    expect(facts(dialog).State).toBe('The prepared change was closed.');
    expect(actions(dialog)).toEqual([]);
  });

  test('right after Decline, the change reads as ending, never as a step to merge', async () => {
    const open_ = machine();
    const done = machine({
      state: 'closed',
      cause: 'declined',
      closed_by: 'carol',
      closed_at: '2026-12-03T11:40:00Z',
      close_text: 'Not this run.',
    });
    const client = fakeClient([
      listing([open_], { caller_is_receiver: true }),
      listing([done], { caller_is_receiver: true }),
    ]);
    client.close.mockResolvedValue(ok(done));
    const dialog = await open(client, { login: 'carol' });
    await pick(dialog, 'r1');
    expect(facts(dialog).Next).toBe(CHANGE_NEXT_RECEIVER);
    type(dialog, 'Not this run.');
    press(dialog, 'decline');
    await settle();
    expect(facts(dialog)).toEqual({
      Edit: 'max_value of SR:HCM1:SP: 12 → 14',
      State: CHANGE_ENDED,
      Review: 'Open',
    });
    expect(block(dialog).textContent).not.toContain('Merge');
  });

  test('no change event draws no block', async () => {
    const { dialog } = await asReceiver({ change: null });
    expect(block(dialog)).toBeNull();
  });

  test('a javascript: URL draws no link anywhere', async () => {
    for (const sender of ['dave', 'carol']) {
      const { dialog } = await asReceiver({
        sender,
        change: { ...PREPARED, prepared: 'javascript:alert(1)' },
      });
      expect(dialog.api.dialog.querySelector('.osprey-detail a')).toBeNull();
      expect(actions(dialog)).not.toContain('open');
      expect(facts(dialog).Edit).toBe('max_value of SR:HCM1:SP: 12 → 14');
      dialog.close();
    }
  });

  test('the list marks an open request whose change is prepared', async () => {
    const answer = listing(
      [
        machine({ id: 'r1' }),
        machine({ id: 'r2', change: null }),
        machine({ id: 'r3', change: { ...PREPARED, closed: 'closed' } }),
      ],
      { caller_is_receiver: true }
    );
    const dialog = await open(fakeClient([answer]), { login: 'carol' });
    const metas = rows(dialog).map((r) => r.querySelector('.rq-row-meta')?.textContent);
    expect(metas).toEqual([
      'opendave · Machine data · change prepared',
      'opendave · Machine data',
      'opendave · Machine data',
    ]);
  });
});

describe('a confirmed issue, until it is posted', () => {
  const ISSUE = {
    key: 'k',
    title: 't',
    body: 'b',
    labels: [],
    by: 'carol',
    at: '2026-12-03T11:50:00Z',
  };
  const URL_ = 'https://tracker.example/issues/9';

  afterEach(() => {
    vi.useRealTimers();
  });

  /** @param {any} dialog */
  const posting = (dialog) => dialog.api.dialog.querySelector('.rq-thread .rq-posting');

  /** @param {number} ms */
  async function advance(ms) {
    await vi.advanceTimersByTimeAsync(ms);
  }

  test('the open thread reads itself again and shows the link once posted', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'] });
    const pending = request({ id: 'r1', sender: 'dave', issue: ISSUE });
    const client = fakeClient([listing([pending], { caller_is_receiver: true })]);
    const dialog = openRequestsDialog({ client, login: 'carol', now: () => NOW });
    opened.push(dialog);
    await advance(0);
    dialog.api.select('r1');
    await advance(0);
    expect(posting(dialog)?.textContent).toBe(POSTING);
    expect(dialog.api.dialog.querySelector('.rq-issue a')).toBeNull();
    const reads = client.get.mock.calls.length;

    await advance(POST_POLL_MS);
    expect(client.get.mock.calls.length).toBe(reads + 1);
    expect(posting(dialog)?.textContent).toBe(POSTING);

    client.get.mockResolvedValue(ok({ ...pending, posted: { url: URL_ } }));
    await advance(POST_POLL_MS);
    expect(qs(dialog.api.dialog, '.rq-issue a', HTMLAnchorElement).href).toBe(URL_);
    expect(posting(dialog)).toBeNull();

    // Posted: no more reads.
    const settled = client.get.mock.calls.length;
    await advance(POST_POLL_MS * 5);
    expect(client.get.mock.calls.length).toBe(settled);
  });

  test("a refusal for good stops the wait and shows the tracker's reason", async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'] });
    const pending = request({ id: 'r1', sender: 'dave', issue: ISSUE });
    const client = fakeClient([listing([pending], { caller_is_receiver: true })]);
    const dialog = openRequestsDialog({ client, login: 'carol', now: () => NOW });
    opened.push(dialog);
    await advance(0);
    dialog.api.select('r1');
    await advance(0);
    client.get.mockResolvedValue(
      ok({ ...pending, posted: { error: 'token expired', permanent: true } })
    );
    await advance(POST_POLL_MS);
    expect(qs(dialog.api.dialog, '.rq-issue.failed').textContent).toContain('token expired');
    expect(posting(dialog)).toBeNull();
  });

  test('the wait is bounded, and past it the thread says the post has not come', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'] });
    const pending = request({ id: 'r1', sender: 'dave', issue: ISSUE });
    const client = fakeClient([listing([pending], { caller_is_receiver: true })]);
    const dialog = openRequestsDialog({ client, login: 'carol', now: () => NOW });
    opened.push(dialog);
    await advance(0);
    dialog.api.select('r1');
    await advance(0);
    await advance(POST_WAIT_MS + POST_POLL_MS);
    expect(posting(dialog)?.textContent).toBe(POST_LATE);
    const reads = client.get.mock.calls.length;
    await advance(POST_POLL_MS * 5);
    expect(client.get.mock.calls.length).toBe(reads);
  });

  test('closing the dialog stops the reads', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'] });
    const pending = request({ id: 'r1', sender: 'dave', issue: ISSUE });
    const client = fakeClient([listing([pending], { caller_is_receiver: true })]);
    const dialog = openRequestsDialog({ client, login: 'carol', now: () => NOW });
    await advance(0);
    dialog.api.select('r1');
    await advance(0);
    const reads = client.get.mock.calls.length;
    dialog.close();
    await advance(POST_POLL_MS * 3);
    expect(client.get.mock.calls.length).toBe(reads);
  });
});
