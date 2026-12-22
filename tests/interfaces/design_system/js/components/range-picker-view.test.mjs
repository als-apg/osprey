// @ts-check
/**
 * Unit tests for design_system/static/js/components/range-picker-view.js,
 * the range picker's DOM: the popover skeleton, the step line and the months.
 *
 *   npx vitest run tests/interfaces/design_system/js/components/range-picker-view.test.mjs
 *
 * The behaviour on top of this DOM is range-picker.test.mjs's.
 */

import { test, expect, describe, beforeEach, afterEach } from 'vitest';

import { DAY_MS } from '/design-system/js/components/range-picker-clock.js';
import {
  buildPopover,
  make,
  renderMonths,
  stepText,
} from '/design-system/js/components/range-picker-view.js';
import { stampFacilityZone } from '../../../_support/facility-zone.mjs';

const LA = 'America/Los_Angeles';
/** December 2026, as year x 12 + month index. */
const DEC_2026 = 2026 * 12 + 11;
/** 2026-12-20 as a day number. */
const DEC_20 = Date.UTC(2026, 11, 20) / DAY_MS;

beforeEach(() => stampFacilityZone(LA));
afterEach(() => {
  stampFacilityZone(null);
  document.body.innerHTML = '';
});

test('make builds an element with a class and text', () => {
  const el = make(document, 'span', 'osprey-range-arrow', '→');
  expect(el.tagName).toBe('SPAN');
  expect(el.className).toBe('osprey-range-arrow');
  expect(el.textContent).toBe('→');
  expect(make(document, 'div').className).toBe('');
});

describe('buildPopover', () => {
  const presets = [
    { label: 'Last 6 h', last: 6 * 3600 * 1000 },
    { label: 'Today', day: 0 },
  ];

  test('a hidden dialog on the body with one button per preset', () => {
    const parts = buildPopover(document, presets, true);
    expect(parts.pop.parentElement).toBe(document.body);
    expect(parts.pop.hidden).toBe(true);
    expect(parts.pop.getAttribute('role')).toBe('dialog');
    expect(parts.pop.classList.contains('osprey-popover')).toBe(true);
    expect(parts.presetButtons.map((b) => b.textContent)).toEqual(['Last 6 h', 'Today']);
    expect(parts.presetButtons.map((b) => b.dataset.preset)).toEqual(['0', '1']);
    expect(parts.presetBox.hidden).toBe(false);
  });

  test('no presets hides the preset column', () => {
    expect(buildPopover(document, [], true).presetBox.hidden).toBe(true);
  });

  test('the date and time fields are named for screen readers', () => {
    const { pop } = buildPopover(document, presets, true);
    const labels = [...pop.querySelectorAll('input.osprey-field-input')].map((i) =>
      i.getAttribute('aria-label')
    );
    expect(labels).toEqual(['From date', 'From time', 'To date', 'To time']);
  });

  test('the now box exists only for a live window', () => {
    expect(buildPopover(document, presets, true).nowBox.closest('label')?.hidden).toBe(false);
    expect(buildPopover(document, presets, false).nowBox.closest('label')?.hidden).toBe(true);
  });
});

test('the step line names the click that comes next', () => {
  const text = (/** @type {'start' | 'end'} */ phase) => {
    const box = document.createElement('div');
    box.append(...stepText(document, phase));
    return [box.textContent, box.querySelector('b')?.textContent];
  };
  expect(text('start')).toEqual(['Click the first day of the window.', 'first']);
  expect(text('end')).toEqual([
    'Now click the last day, or an earlier one to start again.',
    'last',
  ]);
});

describe('renderMonths', () => {
  /** @type {HTMLElement} */
  let months;
  beforeEach(() => {
    months = document.createElement('div');
    document.body.append(months);
  });

  const days = (/** @type {number} */ i) => [
    ...months.querySelectorAll('.osprey-range-month')[i].querySelectorAll('.osprey-range-day'),
  ];

  test('the month before the view and the view, each day once', () => {
    renderMonths(months, DEC_2026, DEC_2026, DEC_20);
    expect(months.querySelectorAll('.osprey-range-month')).toHaveLength(2);
    expect(days(0)).toHaveLength(30);
    expect(days(1)).toHaveLength(31);
    const first = /** @type {HTMLElement} */ (days(1)[0]);
    expect(Number(first.dataset.day)).toBe(Date.UTC(2026, 11, 1) / DAY_MS);
    expect(first.textContent).toBe('1');
  });

  test('blanks put the first day under its weekday, Monday first', () => {
    renderMonths(months, DEC_2026, DEC_2026, DEC_20);
    const blanks = (/** @type {number} */ i) =>
      months.querySelectorAll('.osprey-range-month')[i].querySelectorAll('.osprey-range-blank')
        .length;
    expect(blanks(0)).toBe(6); // 2026-11-01 is a Sunday
    expect(blanks(1)).toBe(1); // 2026-12-01 is a Tuesday
    expect(months.querySelectorAll('.osprey-range-dow')).toHaveLength(14);
  });

  test('today is marked and named as the current date', () => {
    renderMonths(months, DEC_2026, DEC_2026, DEC_20);
    const today = months.querySelectorAll('.osprey-range-day.is-today');
    expect(today).toHaveLength(1);
    expect(/** @type {HTMLElement} */ (today[0]).dataset.day).toBe(String(DEC_20));
    expect(today[0].getAttribute('aria-current')).toBe('date');
  });

  test('the later-month button stops at the top month', () => {
    const later = () => /** @type {HTMLButtonElement} */ (months.querySelector('[data-nav="1"]'));
    renderMonths(months, DEC_2026, DEC_2026, DEC_20);
    expect(later().disabled).toBe(true);
    expect(
      /** @type {HTMLButtonElement} */ (months.querySelector('[data-nav="-1"]')).disabled
    ).toBe(false);
    renderMonths(months, DEC_2026 - 1, DEC_2026, DEC_20);
    expect(later().disabled).toBe(false);
    expect(months.querySelectorAll('[data-nav]')).toHaveLength(2);
  });

  test('a render replaces the months before it', () => {
    renderMonths(months, DEC_2026, DEC_2026, DEC_20);
    renderMonths(months, DEC_2026 - 1, DEC_2026, DEC_20);
    expect(months.querySelectorAll('.osprey-range-month')).toHaveLength(2);
    expect(days(1)).toHaveLength(30);
  });
});
