// @ts-check
/**
 * Terminal sentences that send the person to the deployment admin offer a
 * request (origin `interface`) while Requests are available:
 *   npx vitest run tests/interfaces/web_terminal/admin-sentences-request.test.mjs
 *
 * The places: the Review tab's ask-your-admin foot, the Review tab's locked
 * code review bar, and a safety switch locked to the admin tier (Safety tab,
 * and the Review tab where it draws the same row). The failed-stop sentence,
 * the chat's sign-in notice and every retry text stay exactly as they are and
 * offer nothing.
 */

import { test, expect, beforeEach, afterEach, vi } from 'vitest';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

const requests = vi.hoisted(() => ({
  available: false,
  /** @type {Set<(state: any) => void>} */
  listeners: new Set(),
  /** @type {any[]} */
  opened: [],
}));

vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/requests-boot.js', () => ({
  requestsAvailable: () => requests.available,
  onRequestsChange: (/** @type {(state: any) => void} */ listener) => {
    requests.listeners.add(listener);
    return () => requests.listeners.delete(listener);
  },
}));

vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/requests-form.js', () => ({
  openRequestForm: (/** @type {any} */ prefill) => {
    requests.opened.push(prefill);
    return {};
  },
}));

const JS = '../../../src/osprey/interfaces/web_terminal/static/js';
const { _resetCodeReviewTabForTest, initCodeReviewTab, refreshCodeReviewTab } = await import(
  `${JS}/code-review-tab.js`
);
const {
  ADMIN_REQUEST_LABEL,
  _resetSafetySwitchesForTest,
  initSafetySwitches,
  refreshSafetySwitches,
} = await import(`${JS}/safety-switches.js`);
const { STOP_NOT_TAKEN_SENTENCE } = await import(`${JS}/control-target-facts.js`);
const { transportNotice, handoffRefusal, HANDOFF_FALLBACK } = await import(`${JS}/chat-notices.js`);
const { SAY_NOTHING_CLOSES, SAY_RECEIVER_CLOSES, callerMay } = await import(
  `${JS}/requests-client.js`
);

const WEB_TERMINAL = join(import.meta.dirname, '../../../src/osprey/interfaces/web_terminal');
const source = (/** @type {string} */ rel) => readFileSync(join(WEB_TERMINAL, rel), 'utf8');

const FAILED_STOP =
  'The stop did not take effect — writes are still on. Retry; if it fails again, ask the deployment admin.';

/** Set availability and tell the listeners, as requests-boot does. */
function setAvailable(/** @type {boolean} */ on) {
  requests.available = on;
  for (const listener of [...requests.listeners])
    listener({ available: on, count: 0, newest: null });
}

const REVIEW = {
  enabled: true,
  level: 'block',
  time_limit: 60,
  prompt: 'data/code_review/reviewer.md',
  rules: '## Rules\n\n- Read SR:BEAM:USER_MODE first.\n',
  warning: null,
  can_change: false,
  switch: null,
};

const WATCHDOG = {
  name: 'watchdog',
  label: 'Safety watchdog',
  note: 'Open holds stay open.',
  on: true,
  off_by: null,
  off_at: null,
};

/** @type {any} */
let payload;

beforeEach(() => {
  requests.available = false;
  requests.listeners.clear();
  requests.opened = [];
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => ({ ok: true, status: 200, statusText: 'OK', json: async () => payload }))
  );
  _resetSafetySwitchesForTest();
  _resetCodeReviewTabForTest();
});

afterEach(() => {
  vi.unstubAllGlobals();
  document.body.innerHTML = '';
});

/** @returns {HTMLButtonElement[]} every offer button on the page */
function offerButtons() {
  return /** @type {HTMLButtonElement[]} */ ([
    ...document.querySelectorAll('.admin-request-offer button'),
  ]);
}

/** @returns {boolean[]} whether each offer is shown */
function shown() {
  return [...document.querySelectorAll('.admin-request-offer')].map(
    (el) => !(/** @type {HTMLElement} */ (el).hidden)
  );
}

async function mountReview() {
  document.body.innerHTML = `
    <div id="settings-drawer">
      <div id="tab-review"><div id="code-review-section"></div></div>
    </div>`;
  initCodeReviewTab();
  await refreshCodeReviewTab();
}

async function mountSafety() {
  document.body.innerHTML = '<div id="tab-safety"><div id="safety-switch-section"></div></div>';
  initSafetySwitches();
  await refreshSafetySwitches();
}

// --- the Review tab ---------------------------------------------------------

test('the Review tab foot keeps its sentence and offers a rules request while Requests are available', async () => {
  payload = { ...REVIEW };
  await mountReview();
  expect(document.querySelector('.code-review-foot')?.textContent).toBe(
    'Ask your deployment admin to change these rules.'
  );
  const foot = /** @type {HTMLElement} */ (document.querySelector('.code-review-foot'));
  const offer = /** @type {HTMLElement} */ (foot.nextElementSibling);
  expect(offer.className).toBe('admin-request-offer');
  expect(offer.hidden).toBe(true);

  setAvailable(true);
  expect(offer.hidden).toBe(false);
  const button = /** @type {HTMLButtonElement} */ (offer.querySelector('button'));
  expect(button.textContent).toBe(ADMIN_REQUEST_LABEL);
  button.click();
  expect(requests.opened).toEqual([
    {
      kind: 'environment',
      title: 'Change the code review rules',
      facts: { rules_file: 'data/code_review/reviewer.md' },
      subject_key: 'code_review:rules',
      origin: 'interface',
    },
  ]);

  setAvailable(false);
  expect(offer.hidden).toBe(true);
});

test('the locked code review bar offers turning review off or on, or fixing the section', async () => {
  payload = { ...REVIEW };
  await mountReview();
  setAvailable(true);
  const barOffer = /** @type {HTMLButtonElement} */ (
    document.querySelector('.safety-switch-text .admin-request-offer button')
  );
  barOffer.click();
  expect(requests.opened[0]).toMatchObject({
    kind: 'environment',
    title: 'Turn code review off',
    origin: 'interface',
    subject_key: 'code_review:off',
  });

  payload = { ...REVIEW, enabled: false, switch: null };
  await refreshCodeReviewTab();
  /** @type {HTMLButtonElement} */ (
    document.querySelector('.safety-switch-text .admin-request-offer button')
  ).click();
  expect(requests.opened[1]).toMatchObject({ title: 'Turn code review on', origin: 'interface' });

  payload = { ...REVIEW, enabled: null };
  await refreshCodeReviewTab();
  /** @type {HTMLButtonElement} */ (
    document.querySelector('.safety-switch-text .admin-request-offer button')
  ).click();
  expect(requests.opened[2]).toMatchObject({
    title: 'Fix the code review section',
    origin: 'interface',
  });
  // The lock line itself is unchanged.
  expect(document.querySelector('.safety-switch-lock')?.textContent).toBe(
    '🔒 Set by your deployment admin'
  );
});

test('the admin tier, who is told to edit the profile, is offered no request', async () => {
  payload = { ...REVIEW, can_change: true, switch: { ...WATCHDOG, name: 'code_review' } };
  await mountReview();
  setAvailable(true);
  expect(offerButtons()).toHaveLength(0);
});

test('a re-render drops the old offers and the new ones follow availability', async () => {
  payload = { ...REVIEW };
  await mountReview();
  await refreshCodeReviewTab();
  expect(offerButtons()).toHaveLength(2);
  setAvailable(true);
  expect(shown()).toEqual([true, true]);
});

// --- safety switches --------------------------------------------------------

test('a switch locked to the admin tier offers its move, in the Safety tab', async () => {
  payload = {
    switches: [WATCHDOG, { ...WATCHDOG, name: 'review', label: 'Code review', on: false }],
    can_change: false,
  };
  await mountSafety();
  expect(shown()).toEqual([false, false]);
  setAvailable(true);
  expect(shown()).toEqual([true, true]);
  const [first, second] = offerButtons();
  first.click();
  second.click();
  expect(requests.opened).toEqual([
    {
      kind: 'environment',
      title: 'Turn Safety watchdog off',
      facts: { safety_feature: 'Safety watchdog', asked: 'off' },
      subject_key: 'safety_switch:watchdog:off',
      origin: 'interface',
    },
    {
      kind: 'environment',
      title: 'Turn Code review back on',
      facts: { safety_feature: 'Code review', asked: 'on' },
      subject_key: 'safety_switch:review:on',
      origin: 'interface',
    },
  ]);
  expect(document.querySelector('.safety-switch-lock')?.textContent).toBe(
    '🔒 Set by your deployment admin'
  );
});

test('a switch this tier may move offers no request', async () => {
  payload = { switches: [WATCHDOG], can_change: true };
  await mountSafety();
  setAvailable(true);
  expect(offerButtons()).toHaveLength(0);
});

test('a click while Requests are unavailable opens nothing', async () => {
  payload = { switches: [WATCHDOG], can_change: false };
  await mountSafety();
  offerButtons()[0].click();
  expect(requests.opened).toEqual([]);
});

// --- what stays as it is ----------------------------------------------------

test('the failed-stop message stays exactly as it is and offers nothing', () => {
  expect(STOP_NOT_TAKEN_SENTENCE).toBe(FAILED_STOP);
  const pyLiteral = source('routes/websocket.py').match(
    /STOP_NOT_TAKEN_PHRASE = \(\s*"([^"]*)"\s*"([^"]*)"\s*\)/
  );
  expect(pyLiteral && pyLiteral[1] + pyLiteral[2]).toBe(FAILED_STOP);
  for (const rel of ['static/js/control-target-facts.js', 'static/js/control-target-chip.js']) {
    const js = source(rel);
    expect(js).not.toMatch(/requests-(boot|form)\.js/);
    expect(js).not.toContain('adminRequestOffer');
  }
});

test('the chat notices, sign-in and retry texts alike, stay plain strings with no offer', () => {
  expect(transportNotice({ slug: 'command_not_available', command: 'login' })).toBe(
    '/login is not available in this chat. Your administrator sets sign-in.'
  );
  expect(transportNotice({ slug: 'chat_terminated' })).toBe(
    'The session restarted with the new posture. Send your message again.'
  );
  expect(transportNotice({ slug: 'chat_capacity' })).toBe(
    'The server is busy. Try again in a moment.'
  );
  expect(transportNotice({ status: 429 })).toBe('The server is busy. Try again in a moment.');
  expect(handoffRefusal({ slug: 'handoff_superseded' })).toEqual({
    message: 'Another request took over this session.',
    action: 'retry',
  });
  expect(handoffRefusal({ slug: 'chat_capacity' })).toEqual({
    message: 'No chat capacity right now.',
    action: 'retry',
  });
  expect(HANDOFF_FALLBACK).toEqual({ message: 'The switch failed.', action: 'retry' });
  const js = source('static/js/chat-notices.js');
  expect(js).not.toMatch(/requests-(boot|form)\.js/);
});

// --- the thread these offers file -------------------------------------------

test('a thread filed from an admin sentence says nothing closes it, and a receiver closes it with a note', async () => {
  payload = { ...REVIEW };
  await mountReview();
  setAvailable(true);
  const button = /** @type {HTMLButtonElement} */ (
    document.querySelector('.code-review-foot + .admin-request-offer button')
  );
  button.click();
  const [prefill] = requests.opened;
  // The server answers a safety-switch or code-review wish as checked by nothing.
  const thread = {
    ...prefill,
    id: 'r1',
    sender: 'dave',
    state: 'open',
    checkable: null,
    stale: null,
  };

  const sender = callerMay(thread, { receiver: false, login: 'dave' });
  expect(sender.lines.slice(0, 2)).toEqual([SAY_NOTHING_CLOSES, SAY_RECEIVER_CLOSES]);
  expect(sender.actions).toEqual(['reply', 'withdraw']);

  const receiver = callerMay(thread, { receiver: true, login: 'carol', tracker_configured: false });
  expect(receiver.lines.slice(0, 2)).toEqual([SAY_NOTHING_CLOSES, SAY_RECEIVER_CLOSES]);
  expect(receiver.actions).toEqual(['reply', 'close']);
  expect(receiver.actions).not.toContain('decline');
  expect(receiver.actions).not.toContain('accept');
});
