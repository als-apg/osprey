// @ts-check
/**
 * The facility wall clock as whole minutes, and the labels drawn from it: the
 * arithmetic and text behind components/range-picker.js, kept apart so the
 * picker file holds the interaction alone.
 *
 * A reading of the facility clock is the number of minutes from 1970-01-01
 * 00:00 on that clock: a plain count with no zone in it, so a calendar day is
 * `Math.floor(m / DAY_MIN)` and the day after is `+ DAY_MIN`. Only an instant
 * (a length, a preset, now) goes through facility-time.js, which also renders
 * every label.
 *
 * @module components/range-picker-clock
 */

import {
  facilityInstant,
  facilityWallClock,
  formatFacilityTime,
} from '/design-system/js/facility-time.js';

export const MINUTE_MS = 60 * 1000;
export const HOUR_MS = 60 * MINUTE_MS;
export const DAY_MS = 24 * HOUR_MS;
export const DAY_MIN = 24 * 60;

/** `YYYY-MM-DD`. */
export const DATE_TEXT = /^(\d{4})-(\d{2})-(\d{2})$/;
/** `H:MM` or `HH:MM`, seconds allowed and dropped. */
const TIME_TEXT = /^(\d{1,2}):(\d{2})(?::\d{2}(?:\.\d+)?)?$/;

/**
 * Minutes for a date and a time of day, or `NaN` when either is not one.
 * `24:00` is the next midnight.
 * @param {string} date  `YYYY-MM-DD`
 * @param {string} time  `HH:MM`
 * @returns {number}
 */
export function parseParts(date, time) {
  const d = DATE_TEXT.exec(date.trim());
  const t = TIME_TEXT.exec(time.trim());
  if (!d || !t) return Number.NaN;
  const [year, month, day] = [Number(d[1]), Number(d[2]), Number(d[3])];
  const [hour, minute] = [Number(t[1]), Number(t[2])];
  if (minute > 59 || hour > 24 || (hour === 24 && minute > 0)) return Number.NaN;
  const ms = Date.UTC(year, month - 1, day);
  if (Number.isNaN(ms) || dayKey(ms / DAY_MS) !== `${d[1]}-${d[2]}-${d[3]}`) return Number.NaN;
  return ms / MINUTE_MS + hour * 60 + minute;
}

/**
 * Minutes for wall-clock text, or `NaN`.
 * @param {string | null | undefined} text  `YYYY-MM-DD HH:MM[:SS[.mmm]]`, a `T` allowed for the space.
 * @returns {number}
 */
export function parseWall(text) {
  const [date = '', time = ''] = String(text ?? '')
    .trim()
    .split(/[ T]/);
  const minutes = parseParts(date, time);
  // 24:00 is a field's spelling of an end, not a reading the backend sends.
  return /^24/.test(time) ? Number.NaN : minutes;
}

/**
 * `YYYY-MM-DD` of day number *day* (days from 1970-01-01).
 * @param {number} day
 * @returns {string}
 */
export function dayKey(day) {
  return new Date(day * DAY_MS).toISOString().slice(0, 10);
}

/**
 * `HH:MM` of minutes *m*.
 * @param {number} m
 * @returns {string}
 */
export function timeText(m) {
  return new Date(m * MINUTE_MS).toISOString().slice(11, 16);
}

/**
 * Wall-clock text of minutes *m*.
 * @param {number} m
 * @returns {string}
 */
export function wallText(m) {
  return `${dayKey(Math.floor(m / DAY_MIN))} ${timeText(m)}:00`;
}

/** @param {number} m @returns {number} the day number of minutes *m* */
export const dayOf = (m) => Math.floor(m / DAY_MIN);

/**
 * The instant minutes *m* name on the facility clock, in epoch ms.
 * @param {number} m
 * @returns {number}
 */
export function instantOf(m) {
  return facilityInstant(wallText(m));
}

/**
 * The facility clock at the instant *ms*, to the minute.
 * @param {number} ms
 * @returns {number}
 */
export function wallAt(ms) {
  return parseWall(facilityWallClock(ms).slice(0, 16));
}

/**
 * A month as one number: year × 12 + month index.
 * @param {number} day  A day number in the month.
 * @returns {number}
 */
export function monthOf(day) {
  const [year, month] = dayKey(day).split('-').map(Number);
  return year * 12 + month - 1;
}

/**
 * Day number of the first day of month *month*.
 * @param {number} month
 * @returns {number}
 */
export function monthStart(month) {
  return Date.UTC(Math.floor(month / 12), month % 12, 1) / DAY_MS;
}

/**
 * Monday-first column (0–6) of day number *day*; 1970-01-01 was a Thursday.
 * @param {number} day
 * @returns {number}
 */
export function weekdayColumn(day) {
  return (((day + 3) % 7) + 7) % 7;
}

/**
 * Format the facility day *day* through facility-time.js. Noon is a reading
 * every day has, whatever the zone does to its clock that day.
 * @param {number} day
 * @param {import('/design-system/js/facility-time.js').FacilityTimeOptions} options
 * @returns {string}
 */
export function formatDay(day, options) {
  return formatFacilityTime(facilityInstant(`${dayKey(day)} 12:00`), options);
}

/**
 * "Dec 14, 09:00", or "Dec 17, 24:00" for an end at midnight: the end of the
 * last day picked reads as that day, not as the next one at 00:00.
 * @param {number} m
 * @param {boolean} isEnd
 * @returns {string}
 */
export function pointLabel(m, isEnd) {
  const atMidnight = isEnd && m % DAY_MIN === 0;
  const day = atMidnight ? dayOf(m) - 1 : dayOf(m);
  const date = formatDay(day, { month: 'short', day: 'numeric' });
  return `${date}, ${atMidnight ? '24:00' : timeText(m)}`;
}

/**
 * "4 d", "1 d 6 h", "6 h 30 min", "45 min".
 * @param {number} ms
 * @returns {string}
 */
export function lengthLabel(ms) {
  const minutes = Math.round(ms / MINUTE_MS);
  const days = Math.floor(minutes / DAY_MIN);
  const hours = Math.floor((minutes % DAY_MIN) / 60);
  const rest = minutes % 60;
  const parts = [];
  if (days) parts.push(`${days} d`);
  if (hours) parts.push(`${hours} h`);
  if (rest && !days) parts.push(`${rest} min`);
  return parts.join(' ') || '0 min';
}
