// @ts-check
/**
 * One program's write request as a person reads it (write-request-card.js):
 *   npx vitest run tests/interfaces/web_terminal/write-request-card.test.mjs
 *
 * Every function is pure. These tests hand them the routes' payloads and check
 * what a person is shown before answering: the card's channels, ranges, the
 * limits bound of each range, current values, steps, expiry, holder,
 * completion, the limits note and a refusal; a request's line in a list; and
 * the sentence of what approving allows.
 */

import { describe, expect, test } from 'vitest';

import {
  ANSWER_WORDS,
  approveSentence,
  limitsText,
  refusalSentence,
  relativeTime,
  renderRequestCard,
  requestLine,
  tidyLabel,
  valueText,
} from '../../../src/osprey/interfaces/web_terminal/static/js/write-request-card.js';

const ID = '0123456789abcdef0123456789abcdef';

/** A request card as GET /api/terminal/write-authorizations/requests/{id} answers it. */
const cardOf = (/** @type {object} */ o = {}) => ({
  id: ID,
  holder: 'optimizer',
  owner: 'alice',
  target: 'standin',
  label: 'run-42',
  completion: 'apply_best',
  steps: 12,
  lease_s: 30,
  expires_at: '2026-11-03T08:00:00+00:00',
  expires_in_s: 7080,
  channels: [
    { address: 'SR:A', min: 1, max: 9, limit_min: 0, limit_max: 10, problem: null, current: 4.5 },
    { address: 'SR:B', min: -1, max: 1, limit_min: -5, limit_max: 5, problem: null, current: null },
  ],
  approvable: true,
  refusal: null,
  limits_note: 'A write the limits database refuses still costs its step.',
  ...o,
});

describe('the card', () => {
  test('shows every channel with its range, limits and current value', () => {
    const node = renderRequestCard(/** @type {any} */ (cardOf()));
    const rows = [...node.querySelectorAll('.wa-channel')];
    expect(rows.map((r) => r.querySelector('.wa-address')?.textContent)).toEqual(['SR:A', 'SR:B']);
    expect(rows[0].querySelector('.wa-range')?.textContent).toBe('[1, 9]');
    expect(rows[0].querySelector('.wa-limits')?.textContent).toBe('[0, 10]');
    expect(rows[0].querySelector('.wa-current')?.textContent).toBe('4.5');
    expect(rows[1].querySelector('.wa-current')?.textContent).toBe('not read');
    const text = node.textContent ?? '';
    for (const fact of [
      'Optimizer asks to write on standin — run-42',
      '12 write calls',
      'applies the best point found',
      'in 1 h 58 min',
      '30 s',
    ]) {
      expect(text).toContain(fact);
    }
    expect(node.querySelector('.wa-note')?.textContent).toContain('still costs its step');
    const expires = [...node.querySelectorAll('dd')].find(
      (dd) => dd.textContent === 'in 1 h 58 min'
    );
    expect(expires?.title).toBe('2026-11-03T08:00:00+00:00');
  });

  test('marks a channel with no known limits, which can be approved', () => {
    const channels = [
      {
        address: 'SR:NOPE',
        min: 0,
        max: 1,
        limit_min: null,
        limit_max: null,
        limits_state: 'none',
        problem: null,
        current: 0.5,
      },
    ];
    const node = renderRequestCard(/** @type {any} */ (cardOf({ channels })));
    expect(node.querySelector('.wa-limits')?.textContent).toBe('no known limits');
    expect(node.querySelector('.wa-channel')?.hasAttribute('data-problem')).toBe(false);
    expect(node.querySelector('.wa-refusal')).toBeNull();
  });

  test('has no buttons: the dialog around it answers', () => {
    expect(renderRequestCard(/** @type {any} */ (cardOf())).querySelector('button')).toBeNull();
  });

  test("a card the server refuses says why, in the route's sentence", () => {
    const refused = cardOf({
      approvable: false,
      refusal: { reason: 'outside_limits', phrase: 'SR:A asks for a range outside its limits.' },
      channels: [
        {
          address: 'SR:A',
          min: -1,
          max: 9,
          limit_min: 0,
          limit_max: 10,
          problem: 'outside_limits',
        },
      ],
    });
    const node = renderRequestCard(/** @type {any} */ (refused));
    const why = /** @type {HTMLElement} */ (node.querySelector('.wa-refusal'));
    expect(why.textContent).toBe('SR:A asks for a range outside its limits.');
    expect(why.dataset.reason).toBe('outside_limits');
    expect(node.querySelector('.wa-channel')?.getAttribute('data-problem')).toBe('outside_limits');
  });

  test('a ceiling refusal names the tier', () => {
    const node = renderRequestCard(
      /** @type {any} */ (
        cardOf({ approvable: false, refusal: { reason: 'tier_caps', ceiling: 'never' } })
      )
    );
    expect(node.querySelector('.wa-refusal')?.textContent).toContain('(never)');
  });
});

describe('the words', () => {
  test('an expiry reads as the time left', () => {
    expect(relativeTime(7080)).toBe('in 1 h 58 min');
    expect(relativeTime(7200)).toBe('in 2 h');
    expect(relativeTime(240)).toBe('in 4 min');
    expect(relativeTime(30)).toBe('in 30 s');
    expect(relativeTime(0)).toBe('now');
    expect(relativeTime(undefined)).toBe('at an unknown time');
  });

  test('values and limits read as they are', () => {
    expect(valueText('OPEN')).toBe('"OPEN"');
    expect(valueText(0)).toBe('0');
    expect(limitsText({ address: 'x', min: 0, max: 1, limit_min: null, limit_max: null })).toBe(
      'no numeric limits'
    );
  });

  test('a limit on one side shows the other side as open', () => {
    const channel = { address: 'x', min: 0, max: 1, limits_state: 'known' };
    expect(limitsText({ ...channel, limit_min: null, limit_max: 10 })).toBe('[−∞, 10]');
    expect(limitsText({ ...channel, limit_min: 0, limit_max: null })).toBe('[0, +∞]');
  });

  test('a channel without a range says why: unlisted, refused or unreadable', () => {
    const channel = { address: 'x', min: 0, max: 1, limit_min: null, limit_max: null };
    expect(limitsText({ ...channel, limits_state: 'none' })).toBe('no known limits');
    expect(limitsText({ ...channel, limits_state: 'refused' })).toBe('writes refused');
    expect(limitsText({ ...channel, limits_state: 'unreadable' })).toBe('cannot be read');
    expect(limitsText({ ...channel, limits_state: 'known' })).toBe('no numeric limits');
  });

  test('a channel marked not writable says so in place of its range', () => {
    const channel = { address: 'x', min: 0, max: 1, limit_min: 0, limit_max: 1 };
    const known = { ...channel, limits_state: 'known' };
    expect(limitsText({ ...known, problem: 'not_writable' })).toBe('not writable');
    expect(limitsText({ ...known, problem: 'outside_limits' })).toBe('[0, 1]');
  });

  test('a refusal: the route’s phrase first, then the tier, then the reason in words', () => {
    expect(refusalSentence({ reason: 'auth_overlap', phrase: 'Held by run-41.' })).toBe(
      'Held by run-41.'
    );
    expect(refusalSentence({ reason: 'tier_caps', ceiling: 'never' })).toBe(
      "This login's write tier (never) does not allow it."
    );
    expect(refusalSentence({ reason: 'already_answered' })).toBe(ANSWER_WORDS.already_answered);
    expect(refusalSentence({ reason: 'request_missing' })).toBe(ANSWER_WORDS.request_missing);
  });

  test("a request's line: its label, channel count, steps and time left", () => {
    expect(requestLine(/** @type {any} */ (cardOf({ expires_in_s: 480 })))).toEqual({
      title: 'run-42',
      facts: 'optimizer · 2 channels · 12 writes',
      left: 'expires in 8 min',
    });
    const one = cardOf({ label: '', steps: 1, channels: [cardOf().channels[0]] });
    expect(requestLine(/** @type {any} */ (one))).toMatchObject({
      title: 'Optimizer',
      facts: 'optimizer · 1 channel · 1 write',
    });
  });

  test('a label loses the ids in it and keeps its words', () => {
    const uuid = 'f05ba78b-41ff-4fac-9b59-d92d09d4376c';
    expect(tidyLabel(`va_horizontal_orbit optimization (${uuid})`)).toBe(
      'va_horizontal_orbit optimization'
    );
    expect(tidyLabel(`${uuid} restore`)).toBe('restore');
    expect(tidyLabel(`run [${ID}] again`)).toBe('run again');
    expect(tidyLabel(`(${uuid})`)).toBe('');
    expect(tidyLabel('restore va_orbit/2026-12-03_22-22-41')).toBe(
      'restore va_orbit/2026-12-03_22-22-41'
    );
    expect(tidyLabel(null)).toBe('');
    // A request whose label is only an id is named by its holder.
    expect(requestLine(/** @type {any} */ (cardOf({ label: uuid }))).title).toBe('Optimizer');
  });

  test('what approving allows, in one sentence', () => {
    expect(approveSentence(/** @type {any} */ (cardOf()))).toBe(
      'Approving lets optimizer write these channels on standin, inside the ranges shown, ' +
        'in at most 12 write calls.'
    );
    const one = cardOf({ steps: 1, channels: [cardOf().channels[0]] });
    expect(approveSentence(/** @type {any} */ (one))).toBe(
      'Approving lets optimizer write this channel on standin, inside the ranges shown, ' +
        'in at most 1 write call.'
    );
  });
});
