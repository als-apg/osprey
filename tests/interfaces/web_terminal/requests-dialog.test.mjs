/**
 * Unit tests for the Requests dialog (`requests-dialog.js`). Its transport,
 * `requests-client.js`, has its own file.
 *
 * happy-dom environment (vitest.config.js):
 *   npx vitest run tests/interfaces/web_terminal/requests-dialog.test.mjs
 *
 * The dialog is driven with a fake client whose answers are the route shapes
 * (`GET /api/terminal/requests` list answer, `GET /{id}`, the write answers,
 * and the 409 `already_answered` frame). The 200-row test holds no time budget.
 */

import { test, expect, describe, afterEach, vi } from 'vitest';

import {
  ACCEPT_SAYS,
  SAY_DECLINE_CLOSES_CHANGE,
  SAY_DECLINE_NEEDS_REASON,
  SAY_LIVE,
  SAY_MINE_WAITING,
  SAY_NOTICE,
  SAY_NOTICE_RECEIVER,
  when,
} from '../../../src/osprey/interfaces/web_terminal/static/js/requests-client.js';
import { openRequestsDialog } from '../../../src/osprey/interfaces/web_terminal/static/js/requests-dialog.js';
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
    state: 'waiting',
    decided_by: null,
    decided_at: null,
    reason: null,
    closed_at: null,
    thread: [],
    mirror: null,
    seeded: false,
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
    mirror_tracker: null,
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
    get: vi.fn(async (id) => ok({ ...find(id), context: null })),
    reply: vi.fn(async (id) => ok(find(id))),
    decide: vi.fn(async (id) => ok(find(id))),
    live: vi.fn(async (id) => ok(find(id))),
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

/** @param {any} dialog */
function say(dialog) {
  return qs(dialog.api.dialog, '.osprey-detail-foot .rq-say').textContent;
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
        request({
          id: 'r2',
          state: 'declined',
          title: 'Write tier',
          filed_at: '2026-11-24T10:00:00Z',
        }),
      ],
      { caller_is_receiver: true }
    );
    const dialog = await open(fakeClient([answer]));
    const [first, second] = rows(dialog);
    expect(first.dataset.id).toBe('r1');
    expect(first.classList.contains('unread')).toBe(true);
    expect(first.querySelector('.osprey-list-title')?.textContent).toBe('Add SR01C:HCM2:SP');
    expect(first.querySelector('time')?.textContent).toBe(when('2026-12-03T11:00:00Z', NOW));
    expect(first.querySelector('.rq-state')?.textContent).toBe('waiting');
    expect(first.querySelector('.osprey-list-meta')?.textContent).toContain('dave · Machine data');
    expect(first.querySelector('svg, .osprey-ic')).not.toBeNull();
    // The caller's own request names no sender.
    expect(second.querySelector('.osprey-list-meta')?.textContent).toBe('declinedAccess');
    expect(second.classList.contains('unread')).toBe(false);
    expect(second.querySelector('time')?.textContent).toBe(when('2026-11-24T10:00:00Z', NOW));
    const heads = Array.from(dialog.api.dialog.querySelectorAll('.osprey-list-head')).map(
      (h) => h.textContent
    );
    expect(heads).toEqual(['Waiting · 1', 'Answered']);
    expect(qs(dialog.api.dialog, '.osprey-list-detail-sub').textContent).toBe('1 waiting');
  });

  test('renders 200 rows', async () => {
    const many = Array.from({ length: 200 }, (_, i) =>
      request({ id: `r${i}`, title: `Request ${i}`, state: i % 2 ? 'waiting' : 'accepted' })
    );
    const dialog = await open(fakeClient([listing(many)]));
    expect(rows(dialog)).toHaveLength(200);
  });

  test('Notices sit in their own group', async () => {
    const answer = listing([
      request({ id: 'n1', kind: 'notice', sender: 'carol', title: 'Rebuild Thursday' }),
    ]);
    const dialog = await open(fakeClient([answer]));
    const heads = Array.from(dialog.api.dialog.querySelectorAll('.osprey-list-head')).map(
      (h) => h.textContent
    );
    expect(heads).toEqual(['Waiting · 0', 'Answered', 'Notices']);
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
  test('shows the origin line, facts, thread and mirror link', async () => {
    const answer = listing(
      [
        request({
          id: 'r1',
          state: 'accepted',
          origin: 'limits',
          facts: { Channel: 'SR01C:HCM2:SP', Turn: { text: 'hi' } },
          decided_by: 'carol',
          decided_at: '2026-12-03T11:30:00Z',
          thread: [
            {
              author: 'carol',
              at: '2026-12-03T11:31:00Z',
              text: 'In Thursday rebuild.',
              via: null,
            },
          ],
          mirror: { status: 'ok', url: 'https://example.org/issues/88', error: null, noted: [] },
        }),
      ],
      { mirror_tracker: 'als/osprey-deployment' }
    );
    const dialog = await open(fakeClient([answer]));
    await pick(dialog, 'r1');
    const detail = qs(dialog.api.dialog, '.osprey-detail');
    expect(qs(detail, '.rq-detail-title').textContent).toBe('Logbook panel for login alice');
    expect(qs(detail, '.rq-origin').textContent).toBe('Filed from a refused write');
    expect(qs(detail, '.rq-facts').textContent).toContain('ChannelSR01C:HCM2:SP');
    expect(qs(detail, '.rq-facts').textContent).toContain('{"text":"hi"}');
    const link = qs(detail, '.rq-mirror a', HTMLAnchorElement);
    expect(link.href).toBe('https://example.org/issues/88');
    expect(qs(detail, '.rq-mirror').textContent).toContain('in als/osprey-deployment');
    const thread = qs(detail, '.rq-thread');
    const lines = Array.from(thread.children).map((c) => c.textContent);
    expect(lines[0]).toContain('alice filed the request');
    expect(lines[1]).toContain('I am on owl shift');
    expect(lines[2]).toContain('carol accepted');
    expect(lines[3]).toContain('In Thursday rebuild.');
    expect(thread.querySelector('.rq-msg.mine')?.textContent).toContain('owl shift');
  });

  test('a mirror that failed says so', async () => {
    const answer = listing(
      [
        request({
          id: 'r1',
          mirror: { status: 'failed', url: null, error: 'token expired', noted: [] },
        }),
      ],
      { mirror_tracker: 'als/osprey-deployment' }
    );
    const dialog = await open(fakeClient([answer]));
    await pick(dialog, 'r1');
    const line = qs(dialog.api.dialog, '.rq-mirror.failed');
    expect(line.textContent).toContain('Not copied to als/osprey-deployment: token expired');
    expect(line.querySelector('a')).toBeNull();
  });

  test('a Problem shows the session context the request read answers', async () => {
    const problem = request({ id: 'p1', kind: 'problem', origin: 'feedback', sender: 'erin' });
    const client = fakeClient([listing([problem], { caller_is_receiver: true })]);
    client.get.mockResolvedValue(
      ok({
        ...problem,
        context: [
          { key: 'k', kind: 'feedback', body: { context: 'cell 3 failed', scrollback: '$ ls' } },
        ],
      })
    );
    const dialog = await open(client);
    await pick(dialog, 'p1');
    expect(client.get).toHaveBeenCalledWith('p1');
    const blocks = Array.from(dialog.api.dialog.querySelectorAll('.rq-context')).map(
      (b) => b.textContent
    );
    expect(blocks).toEqual(['cell 3 failed', '$ ls']);
    expect(dialog.api.dialog.querySelector('.osprey-detail')?.textContent).toContain(
      'Session context'
    );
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
      {
        select: 'r2',
      }
    );
    expect(dialog.api.selected()).toBe('r2');
  });
});

describe('actions follow standing and sender', () => {
  test('a receiver on a waiting request by someone else: reply, decline, accept', async () => {
    const answer = listing([request({ id: 'r1', sender: 'dave', kind: 'machine_data' })], {
      caller_is_receiver: true,
    });
    const dialog = await open(fakeClient([answer]), { login: 'carol' });
    await pick(dialog, 'r1');
    expect(actions(dialog)).toEqual(['reply', 'decline', 'accept']);
    expect(say(dialog)).toBe(ACCEPT_SAYS.machine_data);
  });

  test('a receiver on an accepted request: reply, mark live', async () => {
    const answer = listing([request({ id: 'r1', sender: 'dave', state: 'accepted' })], {
      caller_is_receiver: true,
    });
    const dialog = await open(fakeClient([answer]), { login: 'carol' });
    await pick(dialog, 'r1');
    expect(actions(dialog)).toEqual(['reply', 'live']);
    expect(say(dialog)).toBe(SAY_LIVE);
  });

  test("a receiver's own request gets the sender's actions", async () => {
    const answer = listing([request({ id: 'r1', sender: 'carol' })], { caller_is_receiver: true });
    const dialog = await open(fakeClient([answer]), { login: 'carol' });
    await pick(dialog, 'r1');
    expect(actions(dialog)).toEqual(['reply', 'withdraw']);
  });

  test('the sender of a waiting request: reply, withdraw', async () => {
    const dialog = await open(fakeClient([listing([request({ id: 'r1' })])]));
    await pick(dialog, 'r1');
    expect(actions(dialog)).toEqual(['reply', 'withdraw']);
    expect(say(dialog)).toBe(SAY_MINE_WAITING);
  });

  test('the sender of an answered request: reply only', async () => {
    const dialog = await open(fakeClient([listing([request({ id: 'r1', state: 'declined' })])]));
    await pick(dialog, 'r1');
    expect(actions(dialog)).toEqual(['reply']);
  });

  test('a non-receiver never sees a decision, even on a request not theirs', async () => {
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

  test('a Notice reads as its text: no state, no thread, to every login', async () => {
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
    expect(qs(detail, '.rq-meta').textContent).toContain('to every login');
    expect(qs(detail, '.rq-notice-text').textContent).toBe('Rebuild at 07:00.');
  });

  test('a withdrawn Notice shows that it was withdrawn', async () => {
    const notice = request({ id: 'n1', kind: 'notice', sender: 'frank', state: 'withdrawn' });
    const dialog = await open(fakeClient([listing([notice])]));
    await pick(dialog, 'n1');
    expect(qs(dialog.api.dialog, '.osprey-detail .rq-state').textContent).toBe('withdrawn');
  });

  test('a fact name reads as words in the detail', async () => {
    const answer = listing([request({ id: 'r1', facts: { attempted_value: 14 } })]);
    const dialog = await open(fakeClient([answer]));
    await pick(dialog, 'r1');
    expect(qs(dialog.api.dialog, '.rq-facts dt').textContent).toBe('Attempted value');
  });
});

describe('writes', () => {
  test('accept sends the decision with the typed reason and redraws from the answer', async () => {
    const waiting = request({ id: 'r1', sender: 'dave' });
    const accepted = {
      ...waiting,
      state: 'accepted',
      decided_by: 'carol',
      decided_at: '2026-12-03T11:59:00Z',
    };
    const client = fakeClient([
      listing([waiting], { caller_is_receiver: true }),
      listing([accepted], { caller_is_receiver: true }),
    ]);
    client.decide.mockResolvedValue(ok(accepted));
    const dialog = await open(client, { login: 'carol' });
    await pick(dialog, 'r1');
    type(dialog, 'In the rebuild.');
    press(dialog, 'accept');
    await settle();
    expect(client.decide).toHaveBeenCalledWith('r1', 'accepted', 'In the rebuild.');
    expect(actions(dialog)).toEqual(['reply', 'live']);
    expect(qs(dialog.api.dialog, '.rq-reply', HTMLInputElement).value).toBe('');
    expect(rows(dialog)[0].querySelector('.rq-state')?.textContent).toBe('accepted');
  });

  test('decline without a reason sends nothing and says why', async () => {
    const client = fakeClient([
      listing([request({ id: 'r1', sender: 'dave' })], { caller_is_receiver: true }),
    ]);
    const dialog = await open(client, { login: 'carol' });
    await pick(dialog, 'r1');
    press(dialog, 'decline');
    await settle();
    expect(client.decide).not.toHaveBeenCalled();
    expect(say(dialog)).toBe(SAY_DECLINE_NEEDS_REASON);
  });

  test('a lost decision shows it was already answered and redraws', async () => {
    const waiting = request({ id: 'r1', sender: 'dave' });
    const standing = {
      ...waiting,
      state: 'declined',
      decided_by: 'frank',
      decided_at: '2026-12-03T11:58:00Z',
      reason: 'Not now.',
    };
    const client = fakeClient([
      listing([waiting], { caller_is_receiver: true }),
      listing([standing], { caller_is_receiver: true }),
    ]);
    client.decide.mockResolvedValue({
      ok: false,
      status: 409,
      reason: 'already_answered',
      message: 'Already answered.',
      request: standing,
    });
    const dialog = await open(client, { login: 'carol' });
    await pick(dialog, 'r1');
    type(dialog, 'Fine by me.');
    press(dialog, 'accept');
    await settle();
    expect(say(dialog)).toBe('Already answered: frank declined it first.');
    expect(actions(dialog)).toEqual(['reply']);
    expect(qs(dialog.api.dialog, '.osprey-detail .rq-state').textContent).toBe('declined');
    const decided = [...dialog.api.dialog.querySelectorAll('.rq-thread .rq-ev')].at(-1);
    expect(decided?.textContent).toContain('frank declined');
    const answer = [...dialog.api.dialog.querySelectorAll('.rq-thread .rq-msg')].at(-1);
    expect(answer?.querySelector('.rq-msg-who')?.textContent).toContain('frank');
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

  test('withdraw and mark live reach the client', async () => {
    const client = fakeClient([listing([request({ id: 'r1' })])]);
    const alice = await open(client);
    await pick(alice, 'r1');
    press(alice, 'withdraw');
    await settle();
    expect(client.withdraw).toHaveBeenCalledWith('r1');
    alice.close();

    const accepted = request({ id: 'r2', sender: 'dave', state: 'accepted' });
    const carolClient = fakeClient([listing([accepted], { caller_is_receiver: true })]);
    const carol = await open(carolClient, { login: 'carol' });
    await pick(carol, 'r2');
    press(carol, 'live');
    await settle();
    expect(carolClient.live).toHaveBeenCalledWith('r2');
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
      Next: 'Merge it, then run osprey build and osprey up on the host. The start marks this request live.',
    });
    expect(actions(dialog)).toEqual(['reply', 'decline', 'open']);
    expect(say(dialog)).toBe(SAY_DECLINE_CLOSES_CHANGE);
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

  test('the sender sees the edit, the next step and Open in the block', async () => {
    const dialog = await open(fakeClient([listing([machine({ sender: 'alice' })])]));
    await pick(dialog, 'r1');
    expect(facts(dialog)).toEqual({
      Edit: 'max_value of SR:HCM1:SP: 12 → 14',
      Next: 'A change is prepared for the admins to review.',
      Review: 'Open',
    });
    const link = qs(block(dialog), 'a', HTMLAnchorElement);
    expect(link.getAttribute('href')).toBe(URL_);
    expect(link.target).toBe('_blank');
    expect(link.rel).toBe('noopener noreferrer');
    expect(actions(dialog)).toEqual(['reply', 'withdraw']);
  });

  test('a closed change says so and keeps the usual actions', async () => {
    for (const [closed, line] of [
      ['closed', 'The prepared change was closed.'],
      ['was_closed', 'The prepared change was already closed.'],
      ['was_merged', 'The prepared change was already merged.'],
    ]) {
      const { dialog } = await asReceiver({
        state: 'declined',
        decided_by: 'carol',
        decided_at: '2026-12-03T11:30:00Z',
        reason: 'Not this run.',
        change: { ...PREPARED, closed },
      });
      expect(facts(dialog)).toEqual({
        Edit: 'max_value of SR:HCM1:SP: 12 → 14',
        State: line,
        Review: 'Open',
      });
      expect(actions(dialog)).toEqual(['reply']);
      dialog.close();
    }
  });

  test('a skipped request says why and keeps accept', async () => {
    const { dialog } = await asReceiver({
      change: change({ skipped: 'SR:HCM1:SP is not in the limits' }),
    });
    expect(qs(block(dialog), '.rq-change-note').textContent).toBe(
      'No change prepared: SR:HCM1:SP is not in the limits'
    );
    expect(block(dialog).querySelector('a')).toBeNull();
    expect(actions(dialog)).toEqual(['reply', 'decline', 'accept']);
  });

  test('a failure before anything was prepared says it is retried', async () => {
    const { dialog } = await asReceiver({
      change: change({ error: 'the repository could not be read' }),
    });
    expect(qs(block(dialog), '.rq-change-note').textContent).toBe(
      'No change prepared yet: the repository could not be read. Retried every minute.'
    );
    expect(actions(dialog)).toEqual(['reply', 'decline', 'accept']);
  });

  test('a failure after the change was prepared is shown beside it', async () => {
    const { dialog } = await asReceiver({
      change: { ...PREPARED, error: 'the forge did not answer' },
    });
    expect(facts(dialog)['Last attempt']).toBe('the forge did not answer. Retried every minute.');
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
      expect(actions(dialog)).not.toContain('accept');
      expect(facts(dialog).Edit).toBe('max_value of SR:HCM1:SP: 12 → 14');
      dialog.close();
    }
  });

  test('the list marks a waiting request whose change is prepared', async () => {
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
      'waitingdave · Machine data · change prepared',
      'waitingdave · Machine data',
      'waitingdave · Machine data',
    ]);
  });

  test('a stale page: a refused accept shows the detail and redraws with the change', async () => {
    const client = fakeClient([
      listing([machine({ change: null })], { caller_is_receiver: true }),
      listing([machine()], { caller_is_receiver: true }),
    ]);
    client.decide.mockResolvedValue({
      ok: false,
      status: 409,
      reason: 'change_prepared',
      message: 'This request is answered by merging its prepared change.',
      request: null,
    });
    const dialog = await open(client, { login: 'carol' });
    await pick(dialog, 'r1');
    expect(actions(dialog)).toEqual(['reply', 'decline', 'accept']);
    press(dialog, 'accept');
    await settle();
    expect(client.decide).toHaveBeenCalledWith('r1', 'accepted', '');
    expect(say(dialog)).toBe('This request is answered by merging its prepared change.');
    expect(actions(dialog)).toEqual(['reply', 'decline', 'open']);
    expect(block(dialog)).not.toBeNull();
  });

  test('declining with a reason sends the decision', async () => {
    const { dialog, client } = await asReceiver();
    type(dialog, 'Not this run.');
    press(dialog, 'decline');
    await settle();
    expect(client.decide).toHaveBeenCalledWith('r1', 'declined', 'Not this run.');
  });
});
