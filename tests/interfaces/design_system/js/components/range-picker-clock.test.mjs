// @ts-check
/**
 * Unit tests for design_system/static/js/components/range-picker-clock.js,
 * the range picker's minute arithmetic and labels.
 *
 *   npx vitest run tests/interfaces/design_system/js/components/range-picker-clock.test.mjs
 *
 * Minutes count from 1970-01-01 00:00 on the facility clock. Expected labels
 * are computed with Intl directly, never with the module under test.
 */

import { test, expect, describe, beforeEach, afterEach } from 'vitest';

import {
  DAY_MIN,
  DAY_MS,
  HOUR_MS,
  MINUTE_MS,
  dayKey,
  dayOf,
  formatDay,
  instantOf,
  lengthLabel,
  monthOf,
  monthStart,
  parseParts,
  parseWall,
  pointLabel,
  timeText,
  wallAt,
  wallText,
  weekdayColumn,
} from '/design-system/js/components/range-picker-clock.js';
import { stampFacilityZone } from '../../../_support/facility-zone.mjs';

const LA = 'America/Los_Angeles';
/** 2026-12-14, a Monday, as a day number. */
const DEC_14 = Date.UTC(2026, 11, 14) / DAY_MS;

/**
 * *options* rendered at noon of *day* in *zone*, by Intl directly.
 * @param {string} zone
 * @param {number} day
 * @param {Intl.DateTimeFormatOptions} options
 * @param {number} [offset]  The zone's UTC offset that day, in hours.
 */
const intlDay = (zone, day, options, offset = -8) =>
  new Intl.DateTimeFormat(undefined, { ...options, timeZone: zone }).format(
    day * DAY_MS + (12 - offset) * HOUR_MS
  );

beforeEach(() => stampFacilityZone(LA));
afterEach(() => stampFacilityZone(null));

describe('parsing', () => {
  test('a date and a time are minutes since 1970-01-01 00:00', () => {
    expect(parseParts('2026-12-14', '09:30')).toBe(DEC_14 * DAY_MIN + 9 * 60 + 30);
    expect(parseParts(' 2026-12-14 ', ' 9:05 ')).toBe(DEC_14 * DAY_MIN + 9 * 60 + 5);
  });

  test('24:00 in a field is the next midnight', () => {
    expect(parseParts('2026-12-14', '24:00')).toBe((DEC_14 + 1) * DAY_MIN);
  });

  test.each([
    ['2026-12-14', '24:01'],
    ['2026-12-14', '25:00'],
    ['2026-12-14', '09:60'],
    ['2026-02-30', '00:00'],
    ['2026-13-01', '00:00'],
    ['14.12.2026', '00:00'],
    ['2026-12-14', '9h'],
    ['', ''],
  ])('%s %s is not a reading', (date, time) => {
    expect(parseParts(date, time)).toBeNaN();
  });

  test('wall-clock text drops seconds and takes a T for the space', () => {
    const minutes = DEC_14 * DAY_MIN + 9 * 60 + 30;
    expect(parseWall('2026-12-14 09:30')).toBe(minutes);
    expect(parseWall('2026-12-14 09:30:15.500')).toBe(minutes);
    expect(parseWall('2026-12-14T09:30:15')).toBe(minutes);
  });

  test('wall-clock text never reads 24:00', () => {
    expect(parseWall('2026-12-14 24:00')).toBeNaN();
    expect(parseWall('2026-12-14')).toBeNaN();
    expect(parseWall(null)).toBeNaN();
  });
});

describe('text', () => {
  test('day keys, times and wall-clock text round-trip', () => {
    const minutes = DEC_14 * DAY_MIN + 23 * 60 + 59;
    expect(dayKey(DEC_14)).toBe('2026-12-14');
    expect(timeText(minutes)).toBe('23:59');
    expect(wallText(minutes)).toBe('2026-12-14 23:59:00');
    expect(parseWall(wallText(minutes))).toBe(minutes);
  });

  test('a day before 1970 still has its own number', () => {
    expect(dayOf(-1)).toBe(-1);
    expect(dayKey(-1)).toBe('1969-12-31');
  });
});

describe('calendar', () => {
  test('a month is year x 12 + month index', () => {
    expect(monthOf(DEC_14)).toBe(2026 * 12 + 11);
    expect(monthStart(2026 * 12 + 11)).toBe(Date.UTC(2026, 11, 1) / DAY_MS);
    expect(monthStart(2026 * 12 + 12)).toBe(Date.UTC(2027, 0, 1) / DAY_MS);
  });

  test('columns start on Monday', () => {
    expect(weekdayColumn(DEC_14)).toBe(0);
    expect(weekdayColumn(DEC_14 + 6)).toBe(6);
    expect(weekdayColumn(0)).toBe(3); // 1970-01-01, a Thursday
    expect(weekdayColumn(-1)).toBe(2);
  });
});

describe('the facility clock', () => {
  test('minutes name the instant the facility clock reads them', () => {
    expect(instantOf(DEC_14 * DAY_MIN)).toBe(Date.UTC(2026, 11, 14, 8));
    expect(wallAt(Date.UTC(2026, 11, 20, 19, 47, 30))).toBe(parseWall('2026-12-20 11:47'));
  });

  test('a reading the clock skips lands past the jump', () => {
    // 2026-03-08 02:30 does not exist in Los Angeles: it is 03:30 PDT.
    expect(instantOf(parseWall('2026-03-08 02:30'))).toBe(Date.UTC(2026, 2, 8, 10, 30));
  });

  test.each([
    [LA, -8],
    ['Pacific/Kiritimati', 14],
    ['Pacific/Pago_Pago', -11],
  ])('days are named on the %s clock', (zone, offset) => {
    stampFacilityZone(zone);
    const options = /** @type {const} */ ({ month: 'long', day: 'numeric', weekday: 'long' });
    expect(formatDay(DEC_14, options)).toBe(intlDay(zone, DEC_14, options, offset));
    expect(formatDay(DEC_14, options)).toContain('14');
  });
});

describe('labels', () => {
  const short = (day = DEC_14) => intlDay(LA, day, { month: 'short', day: 'numeric' });

  test('a point reads date, time', () => {
    expect(pointLabel(DEC_14 * DAY_MIN + 9 * 60, false)).toBe(`${short()}, 09:00`);
    expect(pointLabel((DEC_14 + 1) * DAY_MIN, false)).toBe(`${short(DEC_14 + 1)}, 00:00`);
  });

  test('an end at midnight reads 24:00 of the day before', () => {
    expect(pointLabel((DEC_14 + 1) * DAY_MIN, true)).toBe(`${short()}, 24:00`);
    expect(pointLabel(DEC_14 * DAY_MIN + 60, true)).toBe(`${short()}, 01:00`);
  });

  test.each([
    [4 * DAY_MS, '4 d'],
    [DAY_MS + 6 * HOUR_MS, '1 d 6 h'],
    [DAY_MS + 30 * MINUTE_MS, '1 d'],
    [6 * HOUR_MS + 30 * MINUTE_MS, '6 h 30 min'],
    [45 * MINUTE_MS, '45 min'],
    [29 * 1000, '0 min'],
    [0, '0 min'],
  ])('%i ms is "%s"', (ms, label) => {
    expect(lengthLabel(ms)).toBe(label);
  });
});
