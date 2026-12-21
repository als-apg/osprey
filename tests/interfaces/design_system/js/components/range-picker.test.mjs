// @ts-check
/**
 * Unit tests for design_system/static/js/components/range-picker.js
 * (`.osprey-range`).
 *
 *   npx vitest run tests/interfaces/design_system/js/components/range-picker.test.mjs
 *   TZ=Asia/Tokyo npx vitest run tests/interfaces/design_system/js/components/range-picker.test.mjs
 *
 * The facility clock is stamped on <html> and the system clock is faked, so
 * "now" is a fixed facility reading whatever the runner's zone. Expected
 * labels are computed with Intl directly, never with the module under test.
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

import { attachRangePicker, DEFAULT_PRESETS } from '/design-system/js/components/range-picker.js';
import { closeAllPopovers } from '/design-system/js/popover.js';
import { FACILITY_ZONE, stampFacilityZone } from '../../../_support/facility-zone.mjs';

const LA = 'America/Los_Angeles';
/** 2026-12-20 11:47 on the Los Angeles clock (PST). */
const NOW = Date.UTC(2026, 11, 20, 19, 47, 30);

/** @type {HTMLButtonElement} */
let trigger;
/** @type {import('/design-system/js/components/range-picker.js').RangePickerHandle | null} */
let picker = null;
/** @type {import('/design-system/js/components/range-picker.js').RangeValue[]} */
let changes = [];

/**
 * @param {import('/design-system/js/components/range-picker.js').RangePickerOptions} [options]
 */
function attach(options) {
  picker = attachRangePicker(trigger, options);
  return picker;
}

/** @returns {HTMLElement} */
const pop = () => /** @type {HTMLElement} */ (document.querySelector('.osprey-range'));

/** @param {string} key  `YYYY-MM-DD` @returns {HTMLButtonElement} */
function day(key) {
  const number = Date.UTC(+key.slice(0, 4), +key.slice(5, 7) - 1, +key.slice(8, 10)) / 86400000;
  return /** @type {HTMLButtonElement} */ (
    pop().querySelector(`.osprey-range-day[data-day="${number}"]`)
  );
}

/** @param {string} label @returns {HTMLButtonElement} */
function button(label) {
  const found = [...pop().querySelectorAll('button')].find((b) => b.textContent === label);
  if (!found) throw new Error(`no button ${label}`);
  return /** @type {HTMLButtonElement} */ (found);
}

/** @param {string} label @returns {HTMLInputElement} */
const field = (label) =>
  /** @type {HTMLInputElement} */ (pop().querySelector(`input[aria-label="${label}"]`));

const nowBox = () =>
  /** @type {HTMLInputElement} */ (pop().querySelector('.osprey-range-now input'));

/** @param {Element} target */
function hover(target) {
  target.dispatchEvent(new MouseEvent('mouseover', { bubbles: true }));
}

/**
 * Press *key* on the focused element.
 * @param {string} key
 */
function press(key) {
  const target = document.activeElement ?? document.body;
  target.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }));
}

/**
 * Type *text* into *input* and commit it as a change.
 * @param {HTMLInputElement} input
 * @param {string} text
 */
function type(input, text) {
  input.value = text;
  input.dispatchEvent(new Event('change', { bubbles: true }));
}

/** @param {HTMLElement} el @returns {string[]} the `is-*` state classes */
const states = (el) => [...el.classList].filter((c) => c.startsWith('is-')).sort();

/** The "Dec 14" label of a date, in the runner's locale. @param {number} y @param {number} m @param {number} d */
function shortDate(y, m, d) {
  return new Intl.DateTimeFormat(undefined, {
    month: 'short',
    day: 'numeric',
    timeZone: 'UTC',
  }).format(Date.UTC(y, m - 1, d, 12));
}

/**
 * The facility clock `YYYY-MM-DD HH:MM:00` at *ms* in *zone*, computed with Intl.
 * @param {number} ms
 * @param {string} zone
 */
function wallIn(ms, zone) {
  const parts = Object.fromEntries(
    new Intl.DateTimeFormat('en-US', {
      timeZone: zone,
      hourCycle: 'h23',
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
    })
      .formatToParts(ms)
      .map((p) => [p.type, p.value])
  );
  return `${parts.year}-${parts.month}-${parts.day} ${parts.hour}:${parts.minute}:00`;
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ['Date'] });
  vi.setSystemTime(NOW);
  stampFacilityZone(LA);
  document.body.innerHTML =
    '<button id="window" type="button" class="osprey-field-input"></button>';
  trigger = /** @type {HTMLButtonElement} */ (document.getElementById('window'));
  changes = [];
  trigger.addEventListener('range-picker:change', (event) =>
    changes.push(/** @type {CustomEvent} */ (event).detail)
  );
});

afterEach(() => {
  picker?.destroy();
  picker = null;
  closeAllPopovers();
  stampFacilityZone(null);
  vi.useRealTimers();
  document.body.innerHTML = '';
});

describe('the trigger', () => {
  test('starts at the last 24 h on the facility clock and shows the window', () => {
    attach();

    expect(picker?.getValue()).toEqual({ from: '2026-12-19 11:47:00', to: null });
    expect(trigger.querySelector('.osprey-range-text')?.textContent).toBe(
      `${shortDate(2026, 12, 19)}, 11:47 → now`
    );
    expect(trigger.querySelector('.osprey-range-length')?.textContent).toBe('1 d');
    expect(trigger.getAttribute('aria-haspopup')).toBe('dialog');
  });

  test('an end at midnight reads as 24:00 of the last day', () => {
    attach({ value: { from: '2026-12-14 00:00:00', to: '2026-12-18 00:00:00' } });

    expect(trigger.querySelector('.osprey-range-text')?.textContent).toBe(
      `${shortDate(2026, 12, 14)}, 00:00 → ${shortDate(2026, 12, 17)}, 24:00`
    );
    expect(trigger.querySelector('.osprey-range-length')?.textContent).toBe('4 d');
  });

  test('a click opens the popover and a second click closes it', () => {
    attach();
    trigger.click();
    expect(pop().hidden).toBe(false);
    expect(trigger.getAttribute('aria-expanded')).toBe('true');

    trigger.click();
    expect(pop().hidden).toBe(true);
    expect(trigger.getAttribute('aria-expanded')).toBe('false');
  });
});

describe('the calendar', () => {
  test('shows the previous and the current month; days after today are off', () => {
    attach();
    trigger.click();

    const names = [...pop().querySelectorAll('.osprey-range-month-name')].map((n) => n.textContent);
    const month = (/** @type {number} */ m) =>
      new Intl.DateTimeFormat(undefined, {
        month: 'long',
        year: 'numeric',
        timeZone: 'UTC',
      }).format(Date.UTC(2026, m - 1, 15));
    expect(names).toEqual([month(11), month(12)]);
    expect(day('2026-12-20').disabled).toBe(false);
    expect(day('2026-12-20').getAttribute('aria-current')).toBe('date');
    expect(day('2026-12-21').disabled).toBe(true);
    expect(day('2026-12-31').disabled).toBe(true);
    const later = /** @type {HTMLButtonElement} */ (pop().querySelector('[data-nav="1"]'));
    expect(later.disabled).toBe(true);
  });

  test('a week starts on Monday', () => {
    attach();
    trigger.click();
    // 2026-12-01 is a Tuesday: one blank before it.
    const grid = /** @type {HTMLElement} */ (day('2026-12-01').parentElement);
    expect(grid.querySelectorAll('.osprey-range-blank')).toHaveLength(1);
  });

  test('the earlier-month button pages back a month', () => {
    attach();
    trigger.click();
    /** @type {HTMLButtonElement} */ (pop().querySelector('[data-nav="-1"]')).click();

    expect(day('2026-10-01')).not.toBeNull();
    expect(day('2026-12-01')).toBeNull();
    const later = /** @type {HTMLButtonElement} */ (pop().querySelector('[data-nav="1"]'));
    expect(later.disabled).toBe(false);
  });

  test('click a start, hover a later day, click the end: the window is those days', () => {
    attach();
    trigger.click();

    day('2026-12-14').click();
    expect(pop().querySelector('.osprey-range-step')?.textContent).toContain('last');
    expect(states(day('2026-12-14'))).toEqual(['is-start']);

    hover(day('2026-12-16'));
    expect(states(day('2026-12-14'))).toEqual(['is-band', 'is-preview', 'is-start']);
    expect(states(day('2026-12-15'))).toEqual(['is-band', 'is-preview']);
    expect(states(day('2026-12-16'))).toEqual(['is-band', 'is-end', 'is-preview']);
    expect(states(day('2026-12-17'))).toEqual([]);
    expect(button('Apply').disabled).toBe(true);

    day('2026-12-17').click();
    expect(states(day('2026-12-17'))).toEqual(['is-band', 'is-end']);
    expect(field('From date').value).toBe('2026-12-14');
    expect(field('From time').value).toBe('00:00');
    expect(field('To date').value).toBe('2026-12-17');
    expect(field('To time').value).toBe('24:00');
    expect(pop().querySelector('.osprey-range-summary .osprey-range-length')?.textContent).toBe(
      '4 d'
    );

    button('Apply').click();
    const window = { from: '2026-12-14 00:00:00', to: '2026-12-18 00:00:00' };
    expect(picker?.getValue()).toEqual(window);
    expect(changes).toEqual([window]);
    expect(pop().hidden).toBe(true);
  });

  test('a click before the start starts again from that day', () => {
    attach();
    trigger.click();
    day('2026-12-14').click();
    day('2026-12-10').click();

    expect(states(day('2026-12-10'))).toEqual(['is-start']);
    expect(states(day('2026-12-14'))).toEqual([]);
    expect(pop().querySelector('.osprey-range-step')?.textContent).toContain('last');

    day('2026-12-11').click();
    button('Apply').click();
    expect(picker?.getValue()).toEqual({ from: '2026-12-10 00:00:00', to: '2026-12-12 00:00:00' });
  });

  test('one day is a window of that day', () => {
    attach();
    trigger.click();
    day('2026-12-14').click();
    day('2026-12-14').click();

    expect(states(day('2026-12-14'))).toEqual(['is-end', 'is-start']);
    button('Apply').click();
    expect(picker?.getValue()).toEqual({ from: '2026-12-14 00:00:00', to: '2026-12-15 00:00:00' });
  });

  test('today as the end means now', () => {
    attach({ value: { from: '2026-12-01 00:00:00', to: '2026-12-02 00:00:00' } });
    trigger.click();
    day('2026-12-18').click();
    day('2026-12-20').click();

    expect(nowBox().checked).toBe(true);
    expect(field('To date').value).toBe('');
    expect(field('To date').disabled).toBe(true);
    button('Apply').click();
    expect(picker?.getValue()).toEqual({ from: '2026-12-18 00:00:00', to: null });
  });

  test('a click on a day after today does nothing', () => {
    attach();
    trigger.click();
    day('2026-12-14').click();
    day('2026-12-22').dispatchEvent(new MouseEvent('click', { bubbles: true }));

    expect(states(day('2026-12-22'))).toEqual([]);
    expect(pop().querySelector('.osprey-range-step')?.textContent).toContain('last');
  });
});

describe('presets', () => {
  test('the defaults are listed and each applies at once', () => {
    attach();
    trigger.click();
    const labels = [...pop().querySelectorAll('[data-preset]')].map((b) => b.textContent);
    expect(labels).toEqual(DEFAULT_PRESETS.map((p) => p.label));

    button('Last 6 h').click();
    expect(picker?.getValue()).toEqual({ from: '2026-12-20 05:47:00', to: null });
    expect(changes).toHaveLength(1);
    expect(pop().hidden).toBe(true);
  });

  test('Today and Yesterday are calendar days on the facility clock', () => {
    attach();
    trigger.click();
    button('Yesterday').click();
    expect(picker?.getValue()).toEqual({ from: '2026-12-19 00:00:00', to: '2026-12-20 00:00:00' });

    trigger.click();
    button('Today').click();
    expect(picker?.getValue()).toEqual({ from: '2026-12-20 00:00:00', to: null });
  });

  test('the preset that set the window is marked when the popover opens again', () => {
    attach();
    trigger.click();
    button('Last 7 d').click();
    trigger.click();

    expect(button('Last 7 d').getAttribute('aria-pressed')).toBe('true');
    expect(button('Last 6 h').getAttribute('aria-pressed')).toBe('false');
  });

  test('an app supplies its own, or none', () => {
    attach({ presets: [{ label: 'Last hour', last: 3600_000 }] });
    trigger.click();
    button('Last hour').click();
    expect(picker?.getValue()).toEqual({ from: '2026-12-20 10:47:00', to: null });
    picker?.destroy();

    attach({ presets: [] });
    trigger.click();
    expect(/** @type {HTMLElement} */ (pop().querySelector('.osprey-range-presets')).hidden).toBe(
      true
    );
  });

  test('a preset that gives the same window fires no change', () => {
    attach({ value: { from: '2026-12-19 00:00:00', to: '2026-12-20 00:00:00' } });
    trigger.click();
    button('Yesterday').click();
    expect(changes).toEqual([]);
  });
});

describe('the typed fields', () => {
  test('typed times and Enter apply the window', () => {
    attach();
    trigger.click();
    type(field('From date'), '2026-12-03');
    type(field('From time'), '06:30');
    nowBox().click();
    field('To date').value = '2026-12-04';
    field('To time').value = '18:15';
    field('To time').focus();
    press('Enter');

    expect(picker?.getValue()).toEqual({ from: '2026-12-03 06:30:00', to: '2026-12-04 18:15:00' });
    expect(changes).toHaveLength(1);
    expect(pop().hidden).toBe(true);
    expect(trigger.querySelector('.osprey-range-length')?.textContent).toBe('1 d 11 h');
  });

  test('24:00 is the end of the day typed, and an empty To is now', () => {
    attach();
    trigger.click();
    nowBox().click();
    type(field('To date'), '2026-12-05');
    type(field('To time'), '24:00');
    expect(picker && button('Apply').disabled).toBe(true); // ends before the start
    type(field('From date'), '2026-12-01');
    button('Apply').click();
    expect(picker?.getValue()).toEqual({ from: '2026-12-01 11:47:00', to: '2026-12-06 00:00:00' });

    trigger.click();
    expect(nowBox().checked).toBe(false);
    type(field('To date'), '');
    expect(nowBox().checked).toBe(true);
    button('Apply').click();
    expect(picker?.getValue().to).toBeNull();
  });

  test('a typed day shows in the calendar', () => {
    attach();
    trigger.click();
    type(field('From date'), '2026-08-02');

    expect(states(day('2026-08-02'))).toContain('is-start');
  });

  test('text that is no time is marked and blocks Apply', () => {
    attach();
    trigger.click();
    type(field('From date'), '2026-02-30');

    expect(field('From date').getAttribute('aria-invalid')).toBe('true');
    expect(button('Apply').disabled).toBe(true);
    expect(pop().querySelector('.osprey-range-summary')?.classList.contains('is-error')).toBe(true);

    type(field('From date'), '2026-12-01');
    type(field('From time'), '25:00');
    expect(field('From time').getAttribute('aria-invalid')).toBe('true');
    expect(field('From date').hasAttribute('aria-invalid')).toBe(false);
  });

  test('a window past now is refused', () => {
    attach();
    trigger.click();
    nowBox().click();
    type(field('To date'), '2026-12-20');
    type(field('To time'), '13:00');

    expect(button('Apply').disabled).toBe(true);
    expect(pop().querySelector('.osprey-range-summary')?.textContent).toBe('After now');
  });

  test('clearing "now" ends the window at the current minute', () => {
    attach();
    trigger.click();
    nowBox().click();

    expect(field('To date').value).toBe('2026-12-20');
    expect(field('To time').value).toBe('11:47');
    button('Apply').click();
    expect(picker?.getValue().to).toBe('2026-12-20 11:47:00');
  });
});

describe('keyboard', () => {
  test('focus starts on the last day of the window and arrows move it', () => {
    attach();
    trigger.click();
    expect(document.activeElement).toBe(day('2026-12-20'));

    press('ArrowLeft');
    expect(document.activeElement).toBe(day('2026-12-19'));
    press('ArrowUp');
    expect(document.activeElement).toBe(day('2026-12-12'));
    expect(day('2026-12-12').tabIndex).toBe(0);
    expect(day('2026-12-19').tabIndex).toBe(-1);
  });

  test('arrows stop at today', () => {
    attach();
    trigger.click();
    press('ArrowRight');
    expect(document.activeElement).toBe(day('2026-12-20'));
    press('ArrowDown');
    expect(document.activeElement).toBe(day('2026-12-20'));
  });

  test('arrows and PageUp cross into earlier months, which come into view', () => {
    attach();
    trigger.click();
    press('PageUp');
    expect(document.activeElement).toBe(day('2026-11-20'));
    press('PageUp');
    expect(document.activeElement).toBe(day('2026-10-20'));
    expect(day('2026-12-01')).toBeNull();

    for (let i = 0; i < 3; i++) press('ArrowUp');
    expect(document.activeElement).toBe(day('2026-09-29'));
    press('PageDown');
    expect(document.activeElement).toBe(day('2026-10-29'));
  });

  test('PageUp keeps the day of the month where it can', () => {
    attach({ value: { from: '2026-10-31 00:00:00', to: '2026-11-01 00:00:00' } });
    trigger.click();
    expect(document.activeElement).toBe(day('2026-10-31'));
    press('PageUp');
    expect(document.activeElement).toBe(day('2026-09-30'));
  });

  test('Enter and Space pick; the keyboard previews the end like the pointer', () => {
    attach();
    trigger.click();
    press('ArrowLeft');
    press('ArrowLeft');
    press('Enter');
    press('ArrowRight');
    expect(states(day('2026-12-19'))).toEqual(['is-band', 'is-end', 'is-preview']);
    press(' ');
    button('Apply').click();
    expect(picker?.getValue()).toEqual({ from: '2026-12-18 00:00:00', to: '2026-12-20 00:00:00' });
  });
});

describe('leaving without applying', () => {
  /** @param {() => void} leave */
  function leaveAfterPicking(leave) {
    attach();
    const before = picker?.getValue();
    trigger.click();
    day('2026-12-14').click();
    day('2026-12-15').click();
    leave();
    expect(pop().hidden).toBe(true);
    expect(picker?.getValue()).toEqual(before);
    expect(changes).toEqual([]);
    trigger.click();
    expect(states(day('2026-12-14'))).toEqual([]);
  }

  test('Escape', () => {
    leaveAfterPicking(() => {
      press('Escape');
      expect(document.activeElement).toBe(trigger);
    });
  });

  test('Cancel', () => {
    leaveAfterPicking(() => button('Cancel').click());
  });

  test('a press outside', () => {
    leaveAfterPicking(() =>
      document.body.dispatchEvent(new Event('pointerdown', { bubbles: true }))
    );
  });
});

describe('max', () => {
  test('a fixed max disables later days, has no now box and ends a window at max', () => {
    attach({
      max: '2026-12-10 15:00:00',
      value: { from: '2026-12-09 00:00:00', to: '2026-12-10 00:00:00' },
    });
    trigger.click();

    expect(day('2026-12-10').disabled).toBe(false);
    expect(day('2026-12-11').disabled).toBe(true);
    expect(/** @type {HTMLElement} */ (pop().querySelector('.osprey-range-now')).hidden).toBe(true);

    day('2026-12-08').click();
    day('2026-12-10').click();
    button('Apply').click();
    expect(picker?.getValue()).toEqual({ from: '2026-12-08 00:00:00', to: '2026-12-10 15:00:00' });

    trigger.click();
    button('Last 6 h').click();
    expect(picker?.getValue()).toEqual({ from: '2026-12-10 09:00:00', to: '2026-12-10 15:00:00' });
  });

  test('text that is no reading is refused', () => {
    expect(() => attach({ max: 'tomorrow' })).toThrow(RangeError);
  });
});

describe('the value', () => {
  test('setValue changes the window without an event; seconds are dropped', () => {
    attach();
    picker?.setValue({ from: '2026-12-01 08:15:59', to: null });

    expect(picker?.getValue()).toEqual({ from: '2026-12-01 08:15:00', to: null });
    expect(changes).toEqual([]);
  });

  test('a value that is no reading is refused', () => {
    attach();
    expect(() => picker?.setValue({ from: '12/01/2026', to: null })).toThrow(RangeError);
    expect(() =>
      picker?.setValue({ from: '2026-12-01 00:00:00', to: '2026-12-01 24:00:00' })
    ).toThrow(RangeError);
  });

  test('destroy removes the popover', () => {
    attach();
    picker?.destroy();
    picker = null;
    expect(document.querySelector('.osprey-range')).toBeNull();
    expect(trigger.hasAttribute('aria-haspopup')).toBe(false);
  });
});

describe('the facility clock, not the viewer clock', () => {
  test('now, today and the presets follow the stamped zone', () => {
    stampFacilityZone(FACILITY_ZONE);
    const now = Date.UTC(2026, 0, 15, 20, 4, 5);
    vi.setSystemTime(now);
    attach();

    expect(picker?.getValue().from).toBe(wallIn(now - 86400000, FACILITY_ZONE));
    trigger.click();
    button('Today').click();
    expect(picker?.getValue().from).toBe(`${wallIn(now, FACILITY_ZONE).slice(0, 10)} 00:00:00`);
    trigger.click();
    expect(day(wallIn(now, FACILITY_ZONE).slice(0, 10)).getAttribute('aria-current')).toBe('date');
    expect(pop().querySelector('.osprey-range-zone')?.textContent).toContain('facility time');
  });

  test('with no stamp the trigger names the viewer zone', () => {
    stampFacilityZone(null);
    attach();
    expect(trigger.querySelector('.osprey-range-text')?.textContent).toMatch(/now \(.+\)$/);
  });

  test('a window across the spring-forward night is an hour short', () => {
    vi.setSystemTime(Date.UTC(2026, 2, 10, 20)); // Mar 10 13:00 PDT
    attach({ value: { from: '2026-03-07 00:00:00', to: '2026-03-10 00:00:00' } });
    expect(trigger.querySelector('.osprey-range-length')?.textContent).toBe('2 d 23 h');
  });

  test('Last 24 h across the spring-forward night is 24 real hours', () => {
    vi.setSystemTime(Date.UTC(2026, 2, 8, 19)); // Mar 8 12:00 PDT
    attach();
    trigger.click();
    button('Last 24 h').click();
    expect(picker?.getValue()).toEqual({ from: '2026-03-07 11:00:00', to: null });
  });

  test('a window across the fall-back night is an hour long', () => {
    vi.setSystemTime(Date.UTC(2026, 10, 3, 20)); // Nov 3 12:00 PST
    attach();
    trigger.click();
    day('2026-11-01').click();
    day('2026-11-01').click();
    expect(pop().querySelector('.osprey-range-summary .osprey-range-length')?.textContent).toBe(
      '1 d 1 h'
    );
  });
});
