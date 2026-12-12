// @ts-check
/**
 * The Safety tab's runtime safety-switch rows (safety-switches.js):
 *   npx vitest run tests/interfaces/web_terminal/safety-switches.test.mjs
 *
 * Every operator sees the rows; only `can_change: true` enables the toggle. A
 * feature newly seen off raises a notice naming who turned it off, once.
 */

import { test, expect, beforeEach, afterEach, vi } from 'vitest';

import {
  _resetSafetySwitchesForTest,
  isSafetySwitchFrame,
  offSentence,
  refreshSafetySwitches,
  rulesSpans,
  switchRow,
  watchSafetySwitches,
} from '../../../src/osprey/interfaces/web_terminal/static/js/safety-switches.js';
import { setChatNoticeSink } from '../../../src/osprey/interfaces/web_terminal/static/js/chat-events.js';

const ON = {
  name: 'watchdog',
  label: 'Safety watchdog',
  on: true,
  off_by: null,
  off_at: null,
};
const OFF = { ...ON, on: false, off_by: 'alice', off_at: 1_700_000_000 };

/** @type {{switches: object[], can_change: boolean}} */
let payload;
/** @type {Array<{url: string, init: any}>} */
let posts;
/** The switches handed to the switch-off dialog. @type {object[]} */
let dialogs;

beforeEach(() => {
  document.body.innerHTML = '<div id="safety-switch-section"></div>';
  payload = { switches: [ON], can_change: true };
  posts = [];
  dialogs = [];
  vi.stubGlobal(
    'fetch',
    vi.fn(async (/** @type {string} */ url, /** @type {any} */ init) => {
      if (init?.method === 'POST') posts.push({ url, init });
      return { ok: true, status: 200, statusText: 'OK', json: async () => payload };
    })
  );
  _resetSafetySwitchesForTest();
  // The settings page's Checks detail draws the rows from every re-read.
  watchSafetySwitches(({ switches, canChange }) => {
    document
      .getElementById('safety-switch-section')
      ?.replaceChildren(
        ...switches.map((sw) =>
          switchRow(sw, canChange, refreshSafetySwitches, { offDialog: (s) => dialogs.push(s) })
        )
      );
  });
});

afterEach(() => {
  setChatNoticeSink(null);
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

/** @returns {HTMLInputElement} */
function toggle() {
  return /** @type {HTMLInputElement} */ (document.querySelector('[data-switch="watchdog"] input'));
}

function notice() {
  return document.querySelector('.undo-notice-text')?.textContent ?? '';
}

function switchOff() {
  toggle().checked = false;
  toggle().dispatchEvent(new Event('change'));
}

test('the frame type is recognised', () => {
  expect(isSafetySwitchFrame({ type: 'safety_switch' })).toBe(true);
  expect(isSafetySwitchFrame({ type: 'watchdog_flag' })).toBe(false);
});

test('an admin tier gets a live toggle that reflects the state', async () => {
  await refreshSafetySwitches();
  expect(toggle().checked).toBe(true);
  expect(toggle().disabled).toBe(false);
});

test('a non-admin tier sees the state but cannot move it', async () => {
  payload = { switches: [OFF], can_change: false };
  await refreshSafetySwitches();
  expect(toggle().checked).toBe(false);
  expect(toggle().disabled).toBe(true);
  expect(document.querySelector('.safety-switch-state')?.textContent).toContain('alice');
  expect(document.querySelector('.safety-switch-lock')?.textContent).toBe(
    '🔒 Set by your deployment admin'
  );
});

test('an admin tier has no lock line beside its live toggle', async () => {
  await refreshSafetySwitches();
  expect(document.querySelector('.safety-switch-lock')?.textContent).toBe('');
});

test('a feature newly seen off is announced once, naming who turned it off', async () => {
  payload = { switches: [OFF], can_change: false };
  await refreshSafetySwitches();
  expect(notice()).toContain('Safety watchdog is off in this terminal by alice');

  document.querySelector('.undo-notice')?.remove();
  await refreshSafetySwitches();
  expect(notice()).toBe('');
});

test('turning it off opens the switch-off dialog and posts nothing itself', async () => {
  await refreshSafetySwitches();
  switchOff();
  expect(dialogs).toEqual([expect.objectContaining({ name: 'watchdog' })]);
  expect(toggle().checked).toBe(true);
  expect(posts).toHaveLength(0);
  // No second, older confirm competes with the dialog.
  expect(document.querySelector('.posture-modal')).toBeNull();
});

test('a row given no switch-off dialog offers no toggle to move', () => {
  const row = switchRow(ON, true);
  const input = /** @type {HTMLInputElement} */ (row.querySelector('input'));
  expect(input.disabled).toBe(true);
});

test('a refused on reverts the toggle and shows the server detail', async () => {
  payload = { switches: [OFF], can_change: true };
  await refreshSafetySwitches();
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => ({
      ok: false,
      status: 403,
      statusText: 'Forbidden',
      json: async () => ({ detail: 'the Config panel is disabled' }),
    }))
  );
  toggle().checked = true;
  toggle().dispatchEvent(new Event('change'));
  await vi.waitFor(() => expect(notice()).toContain('the Config panel is disabled'));
  expect(toggle().checked).toBe(false);
});

test('with the chat on screen the notice goes in the chat, not a toast', async () => {
  /** @type {string[]} */
  const chat = [];
  setChatNoticeSink((text) => (chat.push(text), true));
  payload = { switches: [OFF], can_change: false };
  await refreshSafetySwitches();
  expect(chat).toEqual([
    expect.stringContaining('Safety watchdog is off in this terminal by alice'),
  ]);
  expect(notice()).toBe('');
});

test('with the chat off screen the notice is a toast', async () => {
  setChatNoticeSink(() => false);
  payload = { switches: [OFF], can_change: false };
  await refreshSafetySwitches();
  expect(notice()).toContain('Safety watchdog is off in this terminal by alice');
  expect(notice()).not.toContain('restart');
});

test('the off sentence names the end time of a timed switch-off and never a restart', () => {
  const timed = offSentence({ ...OFF, until: 1_700_007_200 });
  expect(timed).toMatch(
    /^Safety watchdog is off in this terminal by alice at \d\d:\d\d[^.]*\. It comes back on at \d\d:\d\d[^.]*\.$/
  );
  expect(offSentence(OFF)).toMatch(
    /^Safety watchdog is off in this terminal by alice at \d\d:\d\d[^.]*\.$/
  );
});

test('a feature seen back on is announced', async () => {
  payload = { switches: [OFF], can_change: true };
  await refreshSafetySwitches();
  payload = { switches: [ON], can_change: true };
  await refreshSafetySwitches();
  expect(notice()).toBe('Safety watchdog is back on.');
});

test('a rule and the indented lines that continue it are one span', () => {
  expect(rulesSpans('## Rules\n\n- writes a corrector\n  must read USER_MODE\nTail\n')).toEqual([
    ['code-review-rules-heading', '## Rules'],
    ['', ''],
    ['code-review-rule', '- writes a corrector\n  must read USER_MODE'],
    ['', 'Tail'],
  ]);
});
