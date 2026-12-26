/**
 * Tests for the words and the chip of a channel's limits (channel-limits.js).
 * The chip in each state is tested where it is drawn: environment-fields.test.mjs
 * and knob-limits.test.mjs.
 */

import { describe, expect, test } from 'vitest';

import {
  limitsNode,
  limitsWords,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/channel-limits.js';

/** @typedef {import('../../../src/osprey/interfaces/optimizer_web/panels/optimizer/channel-limits.js').LimitsVerdict} LimitsVerdict */

/** @param {Partial<LimitsVerdict>} [over]  @returns {LimitsVerdict} */
const limits = (over = {}) => ({
  state: 'known',
  low: 0,
  high: 10,
  largest_step: null,
  writable: true,
  reason: null,
  ...over,
});

describe('the words of a channel’s limits', () => {
  test('a side without a limit is said to have none', () => {
    expect(limitsWords(limits({ low: null })).text).toContain('low side is not limited');
    expect(limitsWords(limits({ high: null })).text).toContain('high side is not limited');
  });

  test('a largest step alone does not make a channel a knob', () => {
    const step = limitsWords(limits({ low: null, high: null, largest_step: 0.5 }));
    expect(step.kind).toBe('not-a-number');
    expect(step.text).toContain('without a low or high limit');
  });

  test('a largest step is named; without one, a write may cross the whole range', () => {
    expect(limitsWords(limits({ largest_step: 0.5 })).text).toContain('0.5');
    expect(limitsWords(limits()).text).toContain('whole range');
    expect(limitsWords(limits({ state: 'none', low: null, high: null })).text).toContain(
      'whole range'
    );
  });
});

test('limits do not apply to a channel that is only read', () => {
  expect(limitsNode(null).dataset.limits).toBe('read-only');
  expect(limitsNode(null).textContent).toContain('do not apply');
});
