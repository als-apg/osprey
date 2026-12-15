/**
 * Unit tests for the knob history (knob-history.js): what the panel keeps of
 * the sidecar's answer, and how a channel's histogram lands on the bars of a
 * knob bar's track.
 */

import { describe, test, expect } from 'vitest';

import {
  HISTORY_BARS,
  HISTORY_RETRY_MS,
  historyBars,
  historyEntries,
  historyKey,
  historyText,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/knob-history.js';

/** @param {any} data @param {boolean} [ok] */
const answer = (data, ok = true) =>
  /** @type {any} */ ({ ok, status: ok ? 200 : 502, data, error: ok ? null : 'unreachable' });

describe('what the panel keeps of an answer', () => {
  test('a channel with a histogram keeps it; one the archive holds nothing for keeps none', () => {
    const h = { min: 0, max: 1, counts: [3, 1], samples: 4 };
    const kept = historyEntries(
      ['A', 'B'],
      answer({ available: true, channels: { A: h, B: null } })
    );
    expect(kept.A).toEqual({ loading: false, histogram: h, reason: null });
    expect(kept.B.histogram).toBeNull();
  });

  test('a target with no archive and a failed read keep no histogram, and say why', () => {
    const none = historyEntries(['A'], answer({ available: false, reason: 'no history of va' }));
    expect(none.A).toEqual({ loading: false, histogram: null, reason: 'no history of va' });
    expect(historyEntries(['A'], answer(null, false)).A.reason).toBe('unreachable');
  });

  test('a read that failed says when to read again; a target with no archive does not', () => {
    const failed = answer({ available: false, reason: 'timed out', retry: true });
    expect(historyEntries(['A'], failed, { at: 100 }).A).toMatchObject({
      tries: 1,
      retryAt: 100 + HISTORY_RETRY_MS[0],
    });
    // No answer at all is a failed read too.
    expect(historyEntries(['A'], answer(null, false), { at: 100 }).A.retryAt).toBeDefined();
    const last = historyEntries(['A'], failed, {
      at: 100,
      tried: { A: HISTORY_RETRY_MS.length },
    }).A;
    expect(last.tries).toBe(HISTORY_RETRY_MS.length + 1);
    expect(last.retryAt).toBeUndefined();
    const none = historyEntries(['A'], answer({ available: false, reason: 'no history of va' }));
    expect(none.A.retryAt).toBeUndefined();
  });

  test('a histogram with no counts or no range is not kept', () => {
    const kept = historyEntries(
      ['A', 'B'],
      answer({
        available: true,
        channels: { A: { min: 0, max: 1, counts: [] }, B: { min: null, max: 1, counts: [1] } },
      })
    );
    expect(kept.A.histogram).toBeNull();
    expect(kept.B.histogram).toBeNull();
  });

  test('the same channel on two targets has two keys', () => {
    expect(historyKey('va', 'A')).not.toBe(historyKey('live', 'A'));
  });
});

describe('the bars of a track', () => {
  test('a histogram over the whole track keeps its shape, tallest bar 1', () => {
    const bars = historyBars({ min: 0, max: 4, counts: [1, 4, 2, 0], samples: 7 }, 0, 4, 4);
    expect(bars).toEqual([0.25, 1, 0.5, 0]);
  });

  test('a count wider than a bar is shared between the bars it covers', () => {
    const bars = historyBars({ min: 0, max: 4, counts: [8, 0], samples: 8 }, 0, 4, 4);
    expect(bars).toEqual([1, 1, 0, 0]);
  });

  test('history outside the track is left out, and the rest keeps its place', () => {
    // The channel sat near 0 mostly and near 10 sometimes; the track is 8 to 12.
    const bars = historyBars(
      { min: 0, max: 12, counts: [90, 0, 0, 0, 0, 10], samples: 100 },
      8,
      12,
      4
    );
    expect(bars).toEqual([0, 0, 1, 1]);
  });

  test('a channel that never moved is one bar, where its value is', () => {
    const bars = /** @type {number[]} */ (
      historyBars({ min: 2.5, max: 2.5, counts: [40], samples: 40 }, 0, 10, 10)
    );
    expect(bars.indexOf(1)).toBe(2);
    expect(bars.filter((v) => v > 0)).toHaveLength(1);
  });

  test('no histogram, an empty track, and a history wholly outside the track draw nothing', () => {
    expect(historyBars(null, 0, 1)).toBeNull();
    expect(historyBars({ min: 0, max: 1, counts: [1], samples: 1 }, 3, 3)).toBeNull();
    expect(historyBars({ min: 0, max: 1, counts: [5, 5], samples: 10 }, 2, 3)).toBeNull();
  });

  test('a track has the default number of bars', () => {
    expect(historyBars({ min: 0, max: 1, counts: [1, 2], samples: 3 }, 0, 1)).toHaveLength(
      HISTORY_BARS
    );
  });
});

test('the history in words names the period, the range and the unit', () => {
  const text = historyText({ min: 0, max: 0.97, counts: [1, 1], samples: 2 }, 'A', 30);
  expect(text).toBe('Setpoint over the last 30 days: 0 to 0.97\u00a0A');
  expect(historyText({ min: 2, max: 2, counts: [9], samples: 9 }, '', 7)).toBe(
    'Setpoint over the last 7 days: at 2'
  );
  expect(historyText(null)).toBe('');
});
