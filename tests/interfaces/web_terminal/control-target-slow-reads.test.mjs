// @ts-check
/**
 * The control-target chip and its popover while the posture route is slow,
 * hung or failing:
 *   npx vitest run tests/interfaces/web_terminal/control-target-slow-reads.test.mjs
 *
 * What an operator is owed then: an answer slower than the poll is still used;
 * a route that stops answering leaves the last view on screen, marked as not
 * confirmed since a time; every stop stays one click away whatever that view
 * said; and nothing that gives the agent more reach is offered from it.
 *
 * Only `fetch` and `EventSource` are stubbed. Every timer is fake, so a read
 * takes exactly the `latency` a test gives it, and an aborted one rejects as
 * the browser's does.
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

import { stubEventSource } from '../_support/event-source.mjs';

const JS = '../../../src/osprey/interfaces/web_terminal/static/js';

/** @type {typeof import('../../../src/osprey/interfaces/web_terminal/static/js/control-target-chip.js')} */
let chip;
/** @type {typeof import('../../../src/osprey/interfaces/web_terminal/static/js/control-target-popover.js')} */
let popover;

/** @param {string} target @param {string} kind @param {object} [o] */
const rowOf = (target, kind, o = {}) => ({
  target,
  target_kind: kind,
  label: target,
  short_label: target,
  endpoint: '127.0.0.1:10064',
  active: false,
  is_baseline: false,
  available_now: true,
  reason: null,
  reason_detail: null,
  switch: 'asked',
  prompt: true,
  write_allowed: true,
  write_reason: null,
  write_phrase: null,
  reachability: { state: 'reached' },
  ...o,
});

const OFF = { switch: 'off', write_allowed: false, write_reason: 'switch_off' };

/** @param {object} [o] */
const viewOf = (o = {}) => ({
  session_id: null,
  control_target: 'standin',
  generation: 3,
  owner: { kind: 'web_terminal', pid: 1, port: 1, self: true },
  servers: [],
  store_available: true,
  switch_epoch: '12',
  any_armed: true,
  locks: { readonly_run: false, tier: 'allowed' },
  execution_in_flight: [],
  last_switch: null,
  last_posture_realign: null,
  targets: [
    rowOf('live', 'real', OFF),
    rowOf('standin', 'rehearsal', { active: true, available_now: false }),
    rowOf('va', 'virtual'),
  ],
  ...o,
});

/** The deployment after it moved to the simulator, for request `r1`. */
const moved = () =>
  viewOf({
    control_target: 'va',
    generation: 4,
    last_switch: { request_id: 'r1', target: 'va', status: 'applied', generation: 4, age_s: 0 },
    targets: [rowOf('live', 'real', OFF), rowOf('va', 'virtual', { active: true })],
  });

/** What the posture route answers, how long it takes, and whether it fails. */
/** @type {any} */
let served;
/** What the programs' listing answers. @type {any} */
let listing;
let latency = 0;
let failing = false;
/** Reads of the posture route: how many were sent, are out now, were ever out together. */
let sent = 0;
let out = 0;
let most = 0;
/** @type {{url: string, body: any}[]} */
let posts;
/** @type {ReturnType<typeof stubEventSource>} */
let stream;

/** @param {any} url @param {any} init */
function answer(url, init) {
  if (init?.method === 'POST') {
    posts.push({ url: String(url), body: JSON.parse(init.body) });
    return Promise.resolve({ ok: true, status: 200, json: async () => ({ revoked: true }) });
  }
  const posture = String(url).endsWith('/api/terminal/posture');
  const body = structuredClone(posture ? served : listing);
  const fails = failing;
  if (posture) {
    sent += 1;
    out += 1;
    most = Math.max(most, out);
  }
  const read = new Promise((resolve, reject) => {
    init?.signal?.addEventListener('abort', () =>
      reject(new DOMException('The operation was aborted.', 'AbortError'))
    );
    if (latency === Infinity) return;
    setTimeout(() => {
      if (fails) reject(new TypeError('Failed to fetch'));
      else resolve({ ok: true, status: 200, json: async () => body });
    }, latency);
  });
  const done = () => {
    if (posture) out -= 1;
  };
  read.then(done, done);
  return read;
}

/** @param {number} ms */
const pass = (ms) => vi.advanceTimersByTimeAsync(ms);

/** @template {HTMLElement} [T=HTMLElement] @param {string} selector */
const q = (selector) => /** @type {T|null} */ (document.querySelector(selector));
const chipEl = () => /** @type {HTMLElement} */ (q('.control-target-chip'));
const name = () => q('.ctc-short')?.textContent;
const mark = () => q('.ctc-unconfirmed');
const panel = () => /** @type {HTMLElement} */ (q('#control-target-popover'));
const allOff = () => /** @type {HTMLButtonElement} */ (q('.ctc-all-off'));
/** @param {string} target @param {string} position */
const option = (target, position) =>
  /** @type {HTMLButtonElement} */ (
    q(`.ctc-position[data-target="${target}"][data-position="${position}"]`)
  );
const confirmBtn = () =>
  /** @type {HTMLButtonElement|null} */ (
    q('.posture-modal-overlay:not([data-closing]) .posture-modal-confirm')
  );

const openPopover = async () => {
  chipEl().click();
  await pass(10);
};

/** One read fails and the next does not come yet. */
const failOnce = async () => {
  failing = true;
  await pass(chip.IDLE_POLL_MS);
};

beforeEach(async () => {
  vi.resetModules();
  vi.useFakeTimers();
  vi.setSystemTime(new Date('2026-08-30T21:32:10Z'));
  vi.spyOn(console, 'error').mockImplementation(() => {});
  localStorage.clear();
  document.documentElement.setAttribute('data-facility-timezone', 'UTC');
  document.body.innerHTML = '<div id="sidebar-target"></div>';
  stream = stubEventSource({ open: true });
  served = viewOf();
  listing = { requests: [], authorizations: [] };
  latency = 0;
  failing = false;
  sent = out = most = 0;
  posts = [];
  vi.stubGlobal('fetch', vi.fn(answer));
  chip = await import(`${JS}/control-target-chip.js`);
  popover = await import(`${JS}/control-target-popover.js`);
  chip.initControlTargetChip({ host: q('#sidebar-target') });
  popover.initControlTargetPopover();
  await pass(10);
});

afterEach(() => {
  popover.teardownControlTargetPopover();
  chip.teardownControlTargetChip();
  document.documentElement.removeAttribute('data-facility-timezone');
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe('a slow route', () => {
  test('an answer slower than the poll is used', async () => {
    served = moved();
    latency = 6000;
    await pass(chip.IDLE_POLL_MS + latency);
    expect(name()).toBe('Virtual');
    expect(mark()?.hidden).toBe(true);
  });

  test('a landed switch settles on an answer slower than the fast poll', async () => {
    served = moved();
    latency = 700;
    chip.markPending('r1', 'va', 4);
    await pass(2000);
    expect(chip.isPending()).toBe(false);
    expect(chip.getState()?.last_switch?.status).toBe('applied');
    expect(name()).toBe('Virtual');
  });

  test.each([
    ['slow', 6000],
    ['hung', Infinity],
  ])('a %s route never has more than one read out', async (_word, ms) => {
    latency = ms;
    await pass(120_000);
    expect(sent).toBeGreaterThan(5);
    expect(most).toBe(1);
  });

  test('a push during a read is read once that one ends, and only once', async () => {
    latency = 1000;
    await pass(chip.IDLE_POLL_MS);
    const before = sent;
    served = moved();
    for (let i = 0; i < 5; i += 1) stream.emit({ type: 'control_context' });
    expect(sent).toBe(before);
    await pass(2010);
    expect(sent).toBe(before + 1);
    expect(name()).toBe('Virtual');
  });

  test("a gesture's re-read does not wait for the read that is out", async () => {
    latency = Infinity;
    await pass(chip.IDLE_POLL_MS);
    served = moved();
    latency = 0;
    await openPopover();
    allOff().click();
    await pass(10);
    expect(name()).toBe('Virtual');
  });

  test('a switch nothing answers still expires after 30 s', async () => {
    latency = Infinity;
    chip.markPending('r1', 'va', 4);
    await pass(29_000);
    expect(chip.isPending()).toBe(true);
    await pass(1500);
    expect(chip.isPending()).toBe(false);
    expect(chip.getState()?.last_switch?.status).toBe('expired');
  });
});

describe('a view the server no longer confirms', () => {
  test('one failed read keeps the chip and says since when, in words and as an attribute', async () => {
    await failOnce();
    expect(q('.ctc-anchor')?.hidden).toBe(false);
    expect(name()).toBe('Rehearsal');
    expect(mark()?.hidden).toBe(false);
    expect(mark()?.textContent).toMatch(/^not confirmed since 0?9:32/);
    expect(chipEl().dataset.unconfirmed).toBe('true');
    expect(chipEl().getAttribute('aria-label')).toMatch(/not confirmed since 0?9:32/);
  });

  test('the time is on the facility clock and stays that of the last good read', async () => {
    document.documentElement.setAttribute('data-facility-timezone', 'Asia/Tokyo');
    failing = true;
    await pass(5 * 60_000);
    expect(mark()?.textContent).toMatch(/since 0?6:32/);
  });

  test('a view from another day names the day', async () => {
    failing = true;
    await pass(3 * 3600_000);
    expect(mark()?.textContent).toMatch(/Aug 30/);
  });

  test('a read that hangs is a failed read at its deadline', async () => {
    latency = Infinity;
    await pass(chip.IDLE_POLL_MS);
    expect(mark()?.hidden).toBe(true);
    await pass(8000);
    expect(mark()?.hidden).toBe(false);
    expect(name()).toBe('Rehearsal');
  });

  test('an answer with no readable body is a failed read', async () => {
    served = null;
    await pass(chip.IDLE_POLL_MS + 10);
    expect(name()).toBe('Rehearsal');
    expect(mark()?.hidden).toBe(false);
  });

  test('the next good read clears the mark, here and in the popover', async () => {
    await openPopover();
    await failOnce();
    expect(q('.ctc-banner[data-unconfirmed]')).not.toBeNull();
    failing = false;
    await pass(chip.IDLE_POLL_MS + 10);
    expect(mark()?.hidden).toBe(true);
    expect(chipEl().dataset.unconfirmed).toBeUndefined();
    expect(chipEl().getAttribute('aria-label')).not.toMatch(/confirmed/);
    expect(q('.ctc-banner')).toBeNull();
    expect(option('live', 'asked').disabled).toBe(false);
    expect(q('.ctc-switch')).not.toBeNull();
  });

  test('with nothing ever read the chip says nothing', async () => {
    chip.teardownControlTargetChip();
    failing = true;
    chip.initControlTargetChip({ host: q('#sidebar-target') });
    await pass(chip.IDLE_POLL_MS * 3);
    expect(q('.ctc-anchor')?.hidden).toBe(true);
    expect(chip.getState()).toBeNull();
  });

  test('the popover says it over the last view, beside what that view said', async () => {
    served = viewOf({ locks: { readonly_run: true } });
    await openPopover();
    await pass(chip.IDLE_POLL_MS);
    await failOnce();
    const banners = [...panel().querySelectorAll('.ctc-banner')].map((n) => n.textContent);
    expect(banners[0]).toMatch(/^Not confirmed since 0?9:32/);
    expect(banners[1]).toMatch(/read-only/);
    expect(q('.ctc-card .ctc-name')?.textContent).toBe('Rehearsal');
  });
});

describe('stops from an unconfirmed view', () => {
  test('all-off is sent while every read hangs, though the old view had nothing on', async () => {
    served = viewOf({ any_armed: false });
    await openPopover();
    await pass(chip.IDLE_POLL_MS + 10);
    expect(allOff().disabled).toBe(true);
    latency = Infinity;
    await pass(chip.IDLE_POLL_MS + 8000);
    expect(allOff().disabled).toBe(false);
    allOff().click();
    await pass(0);
    expect(posts).toHaveLength(1);
    expect(posts[0].body).toMatchObject({ target: 'all', state: 'off' });
  });

  test('off is sent for a machine the old view already had off', async () => {
    await openPopover();
    await failOnce();
    expect(option('live', 'off').disabled).toBe(false);
    expect(option('live', 'off').title).toMatch(/applies now/);
    option('live', 'off').click();
    await pass(0);
    expect(posts[0]?.body).toMatchObject({ target: 'live', state: 'off' });
  });

  test("a program's Revoke stays when its listing cannot be read either, and says so", async () => {
    const grant = { id: 'g1', holder: 'optimizer', target: 'va', label: '', steps: 5 };
    listing = { requests: [], authorizations: [{ ...grant, expires_at: 'later', in_force: true }] };
    await openPopover();
    await failOnce();
    await pass(10);
    const revoke = /** @type {HTMLButtonElement|null} */ (q('.wa-revoke'));
    expect(revoke?.disabled).toBe(false);
    expect(q('.wa-status')?.textContent).toMatch(/not confirmed/);
    revoke?.click();
    await pass(0);
    expect(posts[0]?.url).toContain('/g1/revoke');

    failing = false;
    listing = { requests: [], authorizations: [] };
    await pass(chip.IDLE_POLL_MS + 10);
    expect(q('.wa-revoke')).toBeNull();
  });
});

describe('reach from an unconfirmed view', () => {
  test('no armed position and no Switch to, each with the reason', async () => {
    await openPopover();
    await failOnce();
    for (const position of ['asked', 'allowed']) {
      expect(option('live', position).disabled).toBe(true);
      expect(option('live', position).title).toMatch(/not confirmed since/);
      option('live', position).click();
    }
    expect(q('.ctc-switch')).toBeNull();
    const reason = q('.ctc-row[data-target="va"] .ctc-reason');
    expect(reason?.textContent).toBe('not confirmed');
    expect(reason?.title).toMatch(/not confirmed since/);
    await pass(0);
    expect(confirmBtn()).toBeNull();
    expect(posts).toHaveLength(0);
  });

  test.each([
    ['a turn-on', () => option('live', 'asked').click()],
    ['a Switch to', () => /** @type {HTMLElement} */ (q('.ctc-switch')).click()],
  ])('%s confirmed after the view went stale is not sent until a good read', async (_w, ask) => {
    await openPopover();
    ask();
    expect(confirmBtn()).not.toBeNull();
    await failOnce();
    confirmBtn()?.click();
    await pass(0);
    expect(posts).toHaveLength(0);
    const said = q('.posture-modal-overlay:not([data-closing]) .posture-modal-error');
    expect(said?.hidden).toBe(false);
    expect(said?.textContent).toMatch(/not confirmed since/);

    failing = false;
    await pass(chip.IDLE_POLL_MS + 10);
    confirmBtn()?.click();
    await pass(0);
    expect(posts).toHaveLength(1);
  });
});
