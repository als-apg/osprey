// @ts-check
/**
 * Where a knob has been: the archived setpoint of a knob over a past period,
 * as the heights of the histogram a knob bar draws above its track.
 *
 * The sidecar answers one histogram per channel (`GET knob-history`): its
 * `min`, its `max` and equal-width `counts` between them. A knob bar's track
 * is another range (the search window on the run page), so the counts are
 * put onto the bars of the track here: each count goes to the bars its range
 * overlaps, in proportion, and the part outside the track is left out. The
 * tallest bar is 1.
 *
 * A target with no archive, an archive that could not be read and a channel
 * with no history all draw nothing: the bar never shows a history it was not
 * given. A read that failed is tried again a few times ({@link HISTORY_RETRY_MS}):
 * a first read of a cold archive can pass the archive's own time limit, and
 * the next one does not. A target with no archive is not asked again.
 *
 * @module knob-history
 */

import { fmt } from './hyperscript.js';

/** The period the panel asks for, days. */
export const HISTORY_DAYS = 30;

/** How many bars the histogram of one knob bar has. */
export const HISTORY_BARS = 48;

/** The waits before a failed read is tried again, milliseconds; after the last it is left. */
export const HISTORY_RETRY_MS = Object.freeze([5000, 15000, 45000]);

/**
 * One channel's histogram as the sidecar sends it.
 * @typedef {{ min: number, max: number, counts: number[], samples: number }} Histogram
 *
 * What the panel holds for one channel on one target: `histogram` is null
 * while loading, when the target has no archive, when the read failed
 * (`reason` says which) and when the archive holds nothing for the channel.
 * A failed read also holds `tries`, the reads that failed so far, and, while
 * another is due, `retryAt`, the time from which it is read again.
 * @typedef {{ loading: boolean, histogram: Histogram|null, reason: string|null,
 *   tries?: number, retryAt?: number }} HistoryEntry
 */

/**
 * The key of one channel's history on one target.
 *
 * @param {string} target
 * @param {string} channel
 */
export const historyKey = (target, channel) => `${target}|${channel}`;

/**
 * The entries of one answer of `GET knob-history`, per channel asked for.
 * An answer that says to try again (`retry`), and a request that got no
 * answer, are failed reads: `at` and the reads that failed before (`tried`,
 * per channel) give when the next one is due.
 *
 * @param {string[]} channels
 * @param {import('./api-client.js').ApiResult} result
 * @param {{ at?: number, tried?: Record<string, number> }} [again]
 * @returns {Record<string, HistoryEntry>}
 */
export function historyEntries(channels, result, { at = 0, tried = {} } = {}) {
  const data = result.ok ? result.data : null;
  const reason =
    data?.available === true ? null : data?.reason || result.error || 'no history was read';
  const failed = data?.available !== true && (!result.ok || data?.retry === true);
  /** @type {Record<string, HistoryEntry>} */
  const entries = {};
  for (const channel of channels) {
    const h = data?.available === true ? data.channels?.[channel] : null;
    const sound =
      h &&
      Number.isFinite(h.min) &&
      Number.isFinite(h.max) &&
      Array.isArray(h.counts) &&
      h.counts.length > 0;
    /** @type {HistoryEntry} */
    const entry = { loading: false, histogram: sound ? h : null, reason };
    if (failed) {
      entry.tries = (tried[channel] ?? 0) + 1;
      const wait = HISTORY_RETRY_MS[entry.tries - 1];
      if (wait !== undefined) entry.retryAt = at + wait;
    }
    entries[channel] = entry;
  }
  return entries;
}

/**
 * The heights of the bars of a track `[lo, hi]`, each 0 to 1, tallest 1.
 * Null when there is no histogram, no track, or no history inside the track.
 *
 * @param {Histogram|null|undefined} histogram
 * @param {number} lo
 * @param {number} hi
 * @param {number} [bars]
 * @returns {number[]|null}
 */
export function historyBars(histogram, lo, hi, bars = HISTORY_BARS) {
  if (!histogram || !(hi > lo)) return null;
  const { min, max, counts } = histogram;
  const width = (hi - lo) / bars;
  const out = new Array(bars).fill(0);
  const step = (max - min) / counts.length;
  counts.forEach((count, i) => {
    if (!(count > 0)) return;
    // A histogram of one value is a point: it goes to the bar that holds it.
    const from = step > 0 ? min + i * step : min;
    const to = step > 0 ? from + step : min;
    if (to < lo || from > hi) return;
    if (!(to > from)) {
      out[Math.min(bars - 1, Math.max(0, Math.floor((from - lo) / width)))] += count;
      return;
    }
    const first = Math.max(0, Math.floor((from - lo) / width));
    const last = Math.min(bars - 1, Math.floor((to - lo) / width));
    for (let b = first; b <= last; b += 1) {
      const a = Math.max(from, lo + b * width);
      const z = Math.min(to, lo + (b + 1) * width);
      if (z > a) out[b] += (count * (z - a)) / (to - from);
    }
  });
  const top = Math.max(...out);
  return top > 0 ? out.map((v) => v / top) : null;
}

/**
 * The history in words, for the bar's text alternative and its hover text.
 * Empty for no histogram.
 *
 * @param {Histogram|null|undefined} histogram
 * @param {string} [units]
 * @param {number} [days]
 */
export function historyText(histogram, units = '', days = HISTORY_DAYS) {
  if (!histogram) return '';
  const unit = units ? `\u00a0${units}` : '';
  const { min, max } = histogram;
  const range =
    min === max ? `at ${fmt(min, 5)}${unit}` : `${fmt(min, 5)} to ${fmt(max, 5)}${unit}`;
  return `Setpoint over the last ${days} days: ${range}`;
}
