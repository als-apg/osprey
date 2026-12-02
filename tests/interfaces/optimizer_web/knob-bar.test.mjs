/**
 * Unit tests for the knob bar (knob-bar.js): where it puts each drawing for a
 * given range, which drawings it leaves out, how an ended run's marks of one
 * value become one mark, that the live run's bar is drawn as it was, and how
 * it names a knob.
 */

import { describe, test, expect } from 'vitest';

import {
  KNOB_KEYS,
  knobBar,
  knobLabel,
  knobLegend,
  knobName,
  markGroups,
  position,
  updateKnobBar,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/knob-bar.js';

/**
 * The left offset (percent) of each drawing on a bar, by its mark.
 *
 * @param {HTMLElement} bar
 * @returns {Record<string, number>}
 */
function marks(bar) {
  return Object.fromEntries(
    Array.from(bar.querySelectorAll('[data-mark]')).map((node) => [
      /** @type {HTMLElement} */ (node).dataset.mark,
      parseFloat(/** @type {HTMLElement} */ (node).style.left),
    ])
  );
}

describe('position', () => {
  test('is the share of the track, clamped to it', () => {
    expect(position(5, 0, 10)).toBe(50);
    expect(position(-3, 0, 10)).toBe(0);
    expect(position(42, 0, 10)).toBe(100);
  });

  test('an empty track puts every value in the middle; no value has no position', () => {
    expect(position(1, 2, 2)).toBe(50);
    expect(position(null, 0, 1)).toBeNull();
    expect(position(Number.NaN, 0, 1)).toBeNull();
  });
});

describe('knobBar', () => {
  test('draws the window, the value before the run and each mark it is given', () => {
    const bar = knobBar({
      lo: -10,
      hi: 10,
      window: { min: -5, max: 5 },
      now: 0,
      marks: { start: -10, best: 5, current: 10 },
      units: 'A',
      label: 'phase',
    });
    expect(marks(bar)).toEqual({ window: 25, now: 50, start: 0, best: 75, current: 100 });
    const band = /** @type {HTMLElement} */ (bar.querySelector('[data-mark="window"]'));
    expect(parseFloat(band.style.width)).toBe(50);
    expect(bar.getAttribute('aria-label')).toBe('phase');
    expect(bar.querySelector('.opt-kbar-ends')?.textContent).toBe('-1010\u00a0A');
  });

  test('a value it does not have is not drawn', () => {
    const bar = knobBar({ lo: 0, hi: 1, marks: { start: null, best: undefined } });
    expect(marks(bar)).toEqual({});
  });

  test('a window with a missing or inverted bound is not drawn', () => {
    expect(marks(knobBar({ lo: 0, hi: 1, window: { min: 0.2, max: null } }))).toEqual({});
    expect(marks(knobBar({ lo: 0, hi: 1, window: { min: 0.8, max: 0.2 } }))).toEqual({});
  });

  test('a problem or a clamped window says so in its class', () => {
    const bar = knobBar({ lo: 0, hi: 1, window: { min: 0, max: 1 }, tone: 'clamped' });
    expect(bar.querySelector('[data-mark="window"]')?.classList.contains('is-clamped')).toBe(true);
  });

  test('ends can be left off', () => {
    expect(knobBar({ lo: 0, hi: 1, ends: false }).querySelector('.opt-kbar-ends')).toBeNull();
  });

  test('updateKnobBar moves the marks in place', () => {
    const bar = knobBar({ lo: 0, hi: 10, marks: { current: 1 } });
    const track = bar.querySelector('.opt-kbar-track');
    updateKnobBar(bar, { lo: 0, hi: 10, marks: { current: 9, best: 5 }, label: 'now 9' });
    expect(bar.querySelector('.opt-kbar-track')).toBe(track);
    expect(marks(bar)).toEqual({ best: 50, current: 90 });
    expect(bar.getAttribute('aria-label')).toBe('now 9');
  });
});

describe('the name of a knob', () => {
  test('its description first, its identifier second', () => {
    expect(knobLabel('LN:MASTPH', { description: 'Linac master phase' })).toEqual({
      title: 'Linac master phase',
      channel: 'LN:MASTPH',
    });
    const node = knobName('LN:MASTPH', { description: 'Linac master phase' });
    expect(node.querySelector('.opt-knob-title')?.textContent).toBe('Linac master phase');
    expect(node.querySelector('.opt-knob-channel')?.textContent).toBe('LN:MASTPH');
  });

  test('no description: the identifier is the only line', () => {
    expect(knobLabel('SR:VCM:01', { description: '  ' })).toEqual({
      title: 'SR:VCM:01',
      channel: null,
    });
    expect(knobLabel('SR:VCM:01', null)).toEqual({ title: 'SR:VCM:01', channel: null });
    expect(knobName('SR:VCM:01', undefined).querySelector('.opt-knob-channel')).toBeNull();
  });
});

test('the legend names the drawings it is asked for, in order', () => {
  const legend = knobLegend(['start', 'best', 'current']);
  expect(Array.from(legend.children).map((n) => n.textContent)).toEqual(
    /** @type {(keyof typeof KNOB_KEYS)[]} */ (['start', 'best', 'current']).map(
      (k) => KNOB_KEYS[k]
    )
  );
});

test('the last evaluation recorded has its own key, apart from what is on the machine', () => {
  const legend = knobLegend(['recorded']);
  expect(legend.textContent).toBe(KNOB_KEYS.recorded);
  expect(KNOB_KEYS.recorded).not.toBe(KNOB_KEYS.current);
});

test("a view's own word for a drawing replaces the key's word; the others keep theirs", () => {
  const legend = knobLegend(['start', 'best', 'final'], { best: 'best' });
  expect(Array.from(legend.children).map((n) => n.textContent)).toEqual([
    KNOB_KEYS.start,
    'best',
    KNOB_KEYS.final,
  ]);
  expect(knobLegend(['best']).textContent).toBe(KNOB_KEYS.best);
});

describe('the marks of an ended run (merge)', () => {
  test('start, best and final at three values are three marks, each at its value', () => {
    const bar = knobBar({ lo: 0, hi: 10, marks: { start: 1, best: 5, final: 9 }, merge: true });
    expect(marks(bar)).toEqual({ start: 10, best: 50, final: 90 });
    expect(bar.querySelector('[data-mark="final"]')?.className).toBe(
      'opt-kbar-mark opt-kbar-final'
    );
  });

  test('marks of one value are one mark that shows the shape of each and names each', () => {
    const bar = knobBar({ lo: 0, hi: 10, marks: { start: 1, best: 5, final: 5 }, merge: true });
    expect(marks(bar)).toEqual({ start: 10, 'best final': 50 });
    const one = /** @type {HTMLElement} */ (bar.querySelector('[data-mark~="final"]'));
    expect(Array.from(one.children).map((n) => n.className)).toEqual([
      'opt-kbar-best',
      'opt-kbar-final',
    ]);
    const all = knobBar({ lo: 0, hi: 10, marks: { start: 5, best: 5, final: 5 }, merge: true });
    expect(marks(all)).toEqual({ 'start best final': 50 });
  });

  test('a start or a final it is not given is left out', () => {
    const noStart = { start: null, best: 5, final: 9 };
    expect(marks(knobBar({ lo: 0, hi: 10, marks: noStart, merge: true }))).toEqual({
      best: 50,
      final: 90,
    });
    const noFinal = { start: 1, best: 5, final: undefined };
    expect(marks(knobBar({ lo: 0, hi: 10, marks: noFinal, merge: true }))).toEqual({
      start: 10,
      best: 50,
    });
  });

  test('markGroups groups the marks by value, in the order they are drawn', () => {
    expect(markGroups({ start: 0, best: 9, final: 0 })).toEqual([
      { kinds: ['start', 'final'], value: 0 },
      { kinds: ['best'], value: 9 },
    ]);
    expect(markGroups({ start: null, best: Number.NaN })).toEqual([]);
  });
});

describe("the live run's bar", () => {
  // A spec as the run page's knob cards build it: no `merge`, so each mark is its own drawing.
  test('draws each mark apart, also where they coincide', () => {
    const live = knobBar({
      lo: -18,
      hi: 18,
      units: 'deg',
      history: [0, 0.5, 1],
      historyNote: 'Setpoint over the last 30 days: 1 to 2 deg',
      marks: { start: 1, best: 9, current: -9 },
      label: 'Buncher phase: last recorded -9, best so far 9, start 1',
    });
    expect(live.outerHTML).toBe(
      '<div class="opt-kbar" role="img" aria-label="Buncher phase: last recorded -9, best so far 9, start 1">' +
        '<div class="opt-kbar-hist" data-mark="history" data-tip="Where this knob has been" data-tip-detail="Setpoint over the last 30 days: 1 to 2 deg" data-tip-place="above">' +
        '<i style="height: 0.0%;"></i><i style="height: 50.0%;"></i><i style="height: 100.0%;"></i></div>' +
        '<div class="opt-kbar-track">' +
        '<div class="opt-kbar-mark opt-kbar-start" data-mark="start" style="left: 52.78%;"></div>' +
        '<div class="opt-kbar-mark opt-kbar-best" data-mark="best" style="left: 75.00%;"></div>' +
        '<div class="opt-kbar-mark opt-kbar-current" data-mark="current" style="left: 25.00%;"></div>' +
        '</div>' +
        '<div class="opt-kbar-ends"><span>-18</span><span>18&nbsp;deg</span></div></div>'
    );
    const same = knobBar({ lo: 0, hi: 10, units: 'A', marks: { start: 5, best: 5, current: 5 } });
    expect(marks(same)).toEqual({ start: 50, best: 50, current: 50 });
  });
});

describe('the history of a knob', () => {
  const hist = (/** @type {HTMLElement} */ bar) => bar.querySelector('[data-mark="history"]');

  test('is one bar per height above the track, with its words on hover; none is drawn when none is given', () => {
    const bar = knobBar({
      lo: 0,
      hi: 10,
      history: [0, 0.01, 1],
      historyNote: 'Setpoint over 30 days',
    });
    const heights = Array.from(hist(bar)?.children || []).map(
      (n) => /** @type {HTMLElement} */ (n).style.height
    );
    // A place the knob was at for 1 % of the time is still drawn.
    expect(heights).toEqual(['0.0%', '8.0%', '100.0%']);
    expect(hist(bar)?.nextElementSibling?.className).toBe('opt-kbar-track');
    expect(hist(bar)?.getAttribute('data-tip-detail')).toBe('Setpoint over 30 days');
    expect(hist(knobBar({ lo: 0, hi: 10 }))).toBeNull();
  });

  test('moving the marks keeps, adds and removes the history with the spec', () => {
    const bar = knobBar({ lo: 0, hi: 10 });
    updateKnobBar(bar, { lo: 0, hi: 10, history: [1, 0.2], marks: { start: 5 } });
    expect(hist(bar)?.children).toHaveLength(2);
    expect(hist(bar)?.nextElementSibling?.className).toBe('opt-kbar-track');
    updateKnobBar(bar, { lo: 0, hi: 10, history: [1, 0.2, 0.1], marks: { start: 6 } });
    expect(bar.querySelectorAll('[data-mark="history"]')).toHaveLength(1);
    expect(hist(bar)?.children).toHaveLength(3);
    updateKnobBar(bar, { lo: 0, hi: 10, marks: { start: 6 } });
    expect(hist(bar)).toBeNull();
  });
});
