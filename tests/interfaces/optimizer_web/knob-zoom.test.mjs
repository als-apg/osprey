/**
 * Unit tests for the part of a knob's range that a knob bar shows
 * (knob-zoom.js): a bar whose window, marks and history fill a quarter of the
 * range or more shows the whole range; a smaller part is shown with a margin
 * on each side and round ends, inside the range, at least a twentieth of it
 * wide; and a view's memory keeps what it showed while the values stay
 * inside, widens when one leaves, and starts again for another run or
 * set-up.
 */

import { describe, test, expect } from 'vitest';

import {
  createZoomMemory,
  interestOf,
  roundStep,
  shownRange,
  widenRange,
  zoomRange,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/knob-zoom.js';

/** A safe range of -12 to 12 A. */
const SAFE = { lo: -12, hi: 12 };

describe('the range a bar shows', () => {
  test('what fills a quarter of the range or more: the whole range, as before', () => {
    expect(zoomRange(SAFE, { window: { min: -5, max: 5 }, values: [0] })).toEqual(SAFE);
    // Exactly a quarter.
    expect(zoomRange(SAFE, { window: { min: 0, max: 6 } })).toEqual(SAFE);
    expect(zoomRange(SAFE, { values: [-11], history: { min: 0, max: 1 } })).toEqual(SAFE);
  });

  test('nothing given, or an empty range: the whole range', () => {
    expect(zoomRange(SAFE, {})).toEqual(SAFE);
    expect(zoomRange(SAFE, { values: [null, undefined, Number.NaN] })).toEqual(SAFE);
    expect(zoomRange({ lo: 2, hi: 2 }, { values: [2] })).toEqual({ lo: 2, hi: 2 });
  });

  test('a small part is shown with a margin on each side and round ends', () => {
    // A window 2 A wide around the value now, a history of 0 to 0.97 A.
    const shown = zoomRange(SAFE, {
      window: { min: -0.5, max: 1.5 },
      values: [0.5, 0.6, 0.62],
      history: { min: 0, max: 0.97 },
    });
    expect(shown).toEqual({ lo: -1, hi: 2 });
  });

  test('no window: the marks and the history decide', () => {
    const shown = zoomRange(SAFE, { values: [0.4, 0.55], history: { min: 0, max: 0.97 } });
    expect(shown).toEqual({ lo: -0.4, hi: 1.4 });
    // Nothing of interest sits on an end.
    expect(shown.lo).toBeLessThan(0);
    expect(shown.hi).toBeGreaterThan(0.97);
  });

  test('no history: the window and the value now decide', () => {
    expect(zoomRange(SAFE, { window: { min: 1, max: 2 }, values: [1.5] })).toEqual({
      lo: 0.6,
      hi: 2.4,
    });
  });

  test('one value still gets a width: a twentieth of the range at least, with the value inside', () => {
    const shown = zoomRange(SAFE, { values: [0.5] });
    expect(shown).toEqual({ lo: -0.2, hi: 1.2 });
    expect(shown.hi - shown.lo).toBeGreaterThanOrEqual((SAFE.hi - SAFE.lo) / 20);
  });

  test('near a limit: the part is moved inside, and that end is the limit itself', () => {
    const safe = { lo: -12.37, hi: 12.37 };
    expect(zoomRange(safe, { values: [12, 12.3] })).toEqual({ lo: 11, hi: 12.37 });
    expect(zoomRange({ lo: 0, hi: 10 }, { values: [9.6, 9.9] })).toEqual({ lo: 9.5, hi: 10 });
  });

  test('a window that is incomplete or turned round is not what matters', () => {
    expect(zoomRange(SAFE, { window: { min: -11, max: null }, values: [0.5] })).toEqual(
      zoomRange(SAFE, { values: [0.5] })
    );
    expect(zoomRange(SAFE, { window: { min: 11, max: -11 }, values: [0.5] })).toEqual(
      zoomRange(SAFE, { values: [0.5] })
    );
  });

  test('values outside the range count at its limit', () => {
    expect(interestOf(SAFE, { values: [-40, -11.5] })).toEqual({ lo: -12, hi: -11.5 });
    expect(zoomRange(SAFE, { values: [-40, -11.5] }).lo).toBe(-12);
  });

  test('round steps are 1, 2 or 5 times a power of ten', () => {
    expect([0.12, 0.2, 0.3, 4, 7.5, 10].map(roundStep)).toEqual([0.2, 0.2, 0.5, 5, 10, 10]);
  });

  test('a range that would not double the scale is the whole range', () => {
    expect(widenRange({ lo: 0, hi: 100 }, { lo: 0, hi: 30 }, { lo: 40, hi: 60 })).toEqual({
      lo: 0,
      hi: 100,
    });
    expect(widenRange({ lo: 0, hi: 100 }, { lo: 0, hi: 30 }, { lo: 20, hi: 40 })).toEqual({
      lo: 0,
      hi: 40,
    });
    expect(shownRange(SAFE, null)).toEqual(SAFE);
  });
});

describe("a view's memory of what it showed", () => {
  const part = (/** @type {number} */ lo, /** @type {number} */ hi) => ({ lo, hi });

  test('stays while what matters lies inside, widens when it leaves, never narrows', () => {
    const memory = createZoomMemory();
    memory.begin('run 1');
    const keep = memory.keeper('phase');
    const first = keep(SAFE, part(0.4, 0.97));
    expect(first).toEqual(shownRange(SAFE, part(0.4, 0.97)));
    // Inside: the same range, though the rule alone would give another.
    expect(keep(SAFE, part(0.5, 0.6))).toEqual(first);
    // Out of it: wider, and covering both.
    const wider = keep(SAFE, part(0.4, 3));
    expect(wider.lo).toBeLessThanOrEqual(first.lo);
    expect(wider.hi).toBeGreaterThan(3);
    // Back inside: no narrower.
    expect(keep(SAFE, part(0.5, 0.6))).toEqual(wider);
  });

  test('a value near a cut end widens the range before it reaches the break; at a limit it may sit at the end', () => {
    const memory = createZoomMemory();
    const keep = memory.keeper('phase');
    const first = keep(SAFE, part(0.4, 0.97));
    expect(first).toEqual({ lo: 0, hi: 1.4 });
    // 1.35 is inside, but within a twentieth of the width of the cut end at 1.4.
    expect(keep(SAFE, part(0.4, 1.35))).toEqual({ lo: 0, hi: 1.6 });
    // 9.5 to 10 of 0 to 10: the upper end is the limit, a value can be at it.
    const limit = memory.keeper('near');
    const range = { lo: 0, hi: 10 };
    expect(limit(range, part(9.6, 9.9))).toEqual({ lo: 9.5, hi: 10 });
    expect(limit(range, part(9.6, 10))).toEqual({ lo: 9.5, hi: 10 });
  });

  test('another life, and another whole range, start again', () => {
    const memory = createZoomMemory();
    memory.begin('run 1');
    memory.keeper('phase')(SAFE, part(0.4, 6));
    memory.begin('run 1');
    expect(memory.keeper('phase')(SAFE, part(0.5, 0.6))).not.toEqual(
      shownRange(SAFE, part(0.5, 0.6))
    );
    memory.begin('run 2');
    expect(memory.life).toBe('run 2');
    expect(memory.keeper('phase')(SAFE, part(0.5, 0.6))).toEqual(shownRange(SAFE, part(0.5, 0.6)));
    // Each knob, and each whole range of one knob, has its own.
    memory.keeper('phase')(SAFE, part(0.4, 6));
    expect(memory.keeper('other')(SAFE, part(0.5, 0.6))).toEqual(shownRange(SAFE, part(0.5, 0.6)));
    const other = { lo: -20, hi: 20 };
    expect(memory.keeper('phase')(other, part(0.5, 0.6))).toEqual(
      shownRange(other, part(0.5, 0.6))
    );
  });
});
