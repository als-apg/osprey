// @ts-check
/**
 * The runtime safety switches' live state (safety-switches.js):
 *   npx vitest run tests/interfaces/web_terminal/safety-switches.test.mjs
 *
 * A feature newly seen off raises a notice naming who turned it off, once.
 */

import { test, expect, beforeEach, afterEach, vi } from 'vitest';

import {
  _resetSafetySwitchesForTest,
  isSafetySwitchFrame,
  offSentence,
  refreshSafetySwitches,
  rulesSpans,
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

beforeEach(() => {
  document.body.innerHTML = '';
  payload = { switches: [ON], can_change: true };
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => ({ ok: true, status: 200, statusText: 'OK', json: async () => payload }))
  );
  _resetSafetySwitchesForTest();
});

afterEach(() => {
  setChatNoticeSink(null);
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

function notice() {
  return document.querySelector('.undo-notice-text')?.textContent ?? '';
}

test('the frame type is recognised', () => {
  expect(isSafetySwitchFrame({ type: 'safety_switch' })).toBe(true);
  expect(isSafetySwitchFrame({ type: 'watchdog_flag' })).toBe(false);
});

test('a feature newly seen off is announced once, naming who turned it off', async () => {
  payload = { switches: [OFF], can_change: false };
  await refreshSafetySwitches();
  expect(notice()).toContain('Safety watchdog is off in this terminal by alice');

  document.querySelector('.undo-notice')?.remove();
  await refreshSafetySwitches();
  expect(notice()).toBe('');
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
