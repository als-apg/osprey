/**
 * Tests for asking the service about channels (channel-answers.js): each channel
 * once and many in parts, the reason in place of an answer that did not come,
 * and what is picked from the two kinds of answer.
 */

import { expect, test, vi } from 'vitest';

import { flush } from './_views.mjs';
import {
  askMissing,
  pickLimits,
  pickReading,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/channel-answers.js';

/** @param {Record<string, any>} over  @returns {any} */
const answer = (over) => ({ ok: true, status: 200, data: {}, error: null, ...over });

test('a channel is asked for once, and many of them in parts', async () => {
  const held = new Map([['K0', { error: 'known already' }]]);
  const request = vi.fn(async (/** @type {string[]} */ names) =>
    answer({ data: Object.fromEntries(names.map((n) => [n, { state: 'none' }])) })
  );
  const onAnswer = vi.fn();
  const names = Array.from({ length: 121 }, (_, i) => `K${i}`);
  const ask = () =>
    askMissing(/** @type {any} */ (held), names, { request, pick: pickLimits, onAnswer });
  ask();
  expect(held.get('K1')).toBeNull();
  ask();
  await flush();
  ask();
  expect(request.mock.calls.map(([part]) => part.length)).toEqual([50, 50, 20]);
  expect(onAnswer).toHaveBeenCalledTimes(3);
  expect(held.get('K0')).toEqual({ error: 'known already' });
  expect(held.get('K120')).toEqual({ verdict: { state: 'none' } });
});

test('a channel without an answer gets the reason, under the key it was asked with', async () => {
  const held = new Map();
  let target = 'va';
  const options = {
    pick: pickLimits,
    onAnswer: () => {},
    key: (/** @type {string} */ n) => `${target} ${n}`,
  };
  askMissing(held, ['A'], { ...options, request: async () => answer({ data: {} }) });
  askMissing(held, ['B'], {
    ...options,
    request: async () =>
      answer({ ok: false, data: { B: { state: 'none' } }, error: 'service away' }),
  });
  target = 'live';
  await flush();
  expect([...held]).toEqual([
    ['va A', { error: 'the service gave no answer for it' }],
    ['va B', { error: 'service away' }],
  ]);
});

test('a reading is picked, or the reason the channel did not answer', () => {
  const read = answer({ data: { readings: { A: { value: 0 } }, unanswered: { B: 'timed out' } } });
  expect(pickReading(read, 'A')).toEqual({ reading: { value: 0 } });
  expect(pickReading(read, 'B')).toEqual({ error: 'timed out' });
  expect(pickReading(read, 'C')).toBeNull();
});
