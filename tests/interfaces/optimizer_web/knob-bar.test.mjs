/**
 * Unit tests for the knob bar (knob-bar.js): where it puts each drawing for a
 * given range, which drawings it leaves out, how an ended run's marks of one
 * value become one mark, that the live run's bar is drawn as it was, how a
 * bar that shows part of its range places its drawings and says so, and how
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
import { historyBars } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/knob-history.js';
import { createZoomMemory } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/knob-zoom.js';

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

describe('a bar that shows part of its range (zoom)', () => {
  /** The knob was between 0 and 0.97 A over the last 30 days. */
  const HIST = { min: 0, max: 0.97, counts: [5, 0, 3, 8], samples: 16 };
  /**
   * A safe range of -12 to 12 A, a window 2 A wide around the value now.
   *
   * @param {Record<string, unknown>} [over]
   * @returns {import('../../../src/osprey/interfaces/optimizer_web/panels/optimizer/knob-bar.js').KnobBarSpec}
   */
  const narrow = (over = {}) => ({
    lo: -12,
    hi: 12,
    window: { min: -0.5, max: 1.5 },
    now: 0.5,
    marks: { start: 0.5, best: 0.62 },
    units: 'A',
    label: 'Corrector',
    zoom: { history: HIST },
    ...over,
  });
  /** @param {HTMLElement} bar */
  const ends = (bar) =>
    Array.from(bar.querySelectorAll('.opt-kbar-ends span'), (n) => n.textContent);
  /** @param {HTMLElement} bar */
  const cut = (bar) => bar.querySelector('.opt-kbar-track')?.className;
  const WORDS = 'Shown -1 to 2\u00a0A of the safe range -12 to 12\u00a0A';

  test('places the window, the marks and the history on the part shown, and its ends are that part', () => {
    const bar = knobBar(narrow());
    // The window, the marks and the history span -0.5 to 1.5; with a margin, -1 to 2.
    expect(ends(bar)).toEqual(['-1', '2\u00a0A']);
    const band = /** @type {HTMLElement} */ (bar.querySelector('[data-mark="window"]'));
    expect(band.style.left).toBe(`${position(-0.5, -1, 2)?.toFixed(2)}%`);
    // Every drawing sits where a bar of -1 to 2 puts it.
    const plain = knobBar({
      ...narrow(),
      lo: -1,
      hi: 2,
      zoom: null,
      history: historyBars(HIST, -1, 2),
    });
    expect(bar.querySelector('.opt-kbar-track')?.innerHTML).toBe(
      plain.querySelector('.opt-kbar-track')?.innerHTML
    );
    expect(bar.querySelector('.opt-kbar-hist')?.outerHTML).toBe(
      plain.querySelector('.opt-kbar-hist')?.outerHTML
    );
  });

  test('says that it shows a part: a break at each cut end, a line and its text alternative', () => {
    const bar = knobBar(narrow());
    expect(bar.className).toBe('opt-kbar is-zoomed');
    expect(cut(bar)).toBe('opt-kbar-track is-cut-lo is-cut-hi');
    expect(bar.querySelector('[data-zoom]')?.textContent).toBe(WORDS);
    expect(bar.getAttribute('aria-label')).toBe(`Corrector. ${WORDS}`);
    // The words name the whole range the view gives.
    const run = knobBar(narrow({ zoom: { history: HIST, of: KNOB_KEYS.window } }));
    expect(run.querySelector('[data-zoom]')?.textContent).toBe(
      'Shown -1 to 2\u00a0A of the search window -12 to 12\u00a0A'
    );
  });

  test('a bar whose drawings fill a quarter of its range or more is the bar drawn without zoom', () => {
    const spec = narrow({ window: { min: -8, max: 8 } });
    const wide = knobBar(spec);
    const plain = knobBar({ ...spec, zoom: null, history: historyBars(HIST, -12, 12) });
    expect(wide.outerHTML).toBe(plain.outerHTML);
    expect(ends(wide)).toEqual(['-12', '12\u00a0A']);
    expect(wide.querySelector('[data-zoom]')).toBeNull();
    expect(wide.getAttribute('aria-label')).toBe('Corrector');
  });

  test('a limit of the range in the part shown is the end of the track, not a cut', () => {
    const bar = knobBar({ lo: 0, hi: 10, units: 'A', marks: { start: 9.6, best: 9.9 }, zoom: {} });
    expect(ends(bar)).toEqual(['9.5', '10\u00a0A']);
    expect(cut(bar)).toBe('opt-kbar-track is-cut-lo');
    expect(bar.querySelector('[data-zoom]')?.textContent).toBe(
      'Shown 9.5 to 10\u00a0A of the safe range 0 to 10\u00a0A'
    );
  });

  test('moving the marks moves the part shown, its ends and its words; a memory keeps it from narrowing', () => {
    const keep = createZoomMemory().keeper('corrector');
    const bar = knobBar(narrow({ zoom: { history: HIST, keep } }));
    expect(ends(bar)).toEqual(['-1', '2\u00a0A']);
    // The best leaves the part shown: it widens.
    updateKnobBar(bar, narrow({ marks: { start: 0.5, best: 4 }, zoom: { history: HIST, keep } }));
    expect(ends(bar)).toEqual(['-2', '6\u00a0A']);
    expect(bar.querySelectorAll('.opt-kbar-ends')).toHaveLength(1);
    expect(bar.querySelectorAll('[data-zoom]')).toHaveLength(1);
    expect(bar.querySelector('[data-zoom]')?.textContent).toContain('Shown -2 to 6\u00a0A');
    expect(bar.getAttribute('aria-label')).toContain('Shown -2 to 6\u00a0A');
    // Back inside: no narrower.
    updateKnobBar(bar, narrow({ zoom: { history: HIST, keep } }));
    expect(ends(bar)).toEqual(['-2', '6\u00a0A']);
    // Across the whole range: no break, no line.
    updateKnobBar(bar, narrow({ marks: { start: -11, best: 11 }, zoom: { history: HIST, keep } }));
    expect(ends(bar)).toEqual(['-12', '12\u00a0A']);
    expect(bar.className).toBe('opt-kbar');
    expect(cut(bar)).toBe('opt-kbar-track');
    expect(bar.querySelector('[data-zoom]')).toBeNull();
    expect(bar.getAttribute('aria-label')).toBe('Corrector');
  });
});
