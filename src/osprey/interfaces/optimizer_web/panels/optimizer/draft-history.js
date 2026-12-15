// @ts-check
/**
 * Where the knobs of a draft have been, in set-up and in review: each knob's
 * range drawn on the knob bar over the archived setpoint of the last
 * {@link HISTORY_DAYS} days (knob-history.js), and the lines that say when
 * the range goes beyond those values or the value now lies outside it.
 *
 * The bar's track is the knob's safe range (`VariableMetadata.min_value`/
 * `max_value`); the draft's range (its `min` and `max`) is the band on it.
 * A range that is empty or turned round draws no band and says nothing about
 * it; the history is still drawn on the safe range. A knob with no safe range
 * gets no bar. When the range, the value now and the history lie in a small
 * part of the safe range, the bar shows that part (knob-zoom.js). In set-up
 * that part is kept for the life of the set-up ({@link setupZoom}): it widens
 * when a typed range leaves it and does not narrow, so a keystroke does not
 * move the track under the cursor.
 *
 * The history is read once per target and channel through
 * `actions.loadKnobHistory` (its cache); a range typed afresh is drawn again
 * from what is held, with no new read. A target whose archive holds nothing
 * or could not be read gives one quiet note for the screen.
 *
 * @module draft-history
 */

import { fmt, h } from './hyperscript.js';
import { knobBar } from './knob-bar.js';
import { HISTORY_DAYS, historyKey, historyText } from './knob-history.js';
import { createZoomMemory } from './knob-zoom.js';
import { knobHistories } from './outcome-knobs.js';

/**
 * @typedef {import('./knob-history.js').Histogram} Histogram
 * @typedef {import('./approval-model.js').EnvironmentDetails} EnvironmentDetails
 * @typedef {import('./approval-model.js').VariableMetadata} VariableMetadata
 * @typedef {import('./approval-model.js').OptimizationConfig} OptimizationConfig
 *
 * The history of a draft's knobs: its target, the setpoint channel of each
 * knob, each knob's histogram by name, the note for the screen when the
 * archive gave none (null otherwise), and, in set-up, the range each knob's
 * bar shows ({@link setupZoom}; null in review).
 * @typedef {{ target: string, channels: string[], histories: Record<string, Histogram|null>,
 *   historyNote: string|null, zoom: import('./knob-zoom.js').ZoomMemory|null }} DraftHistory
 */

/**
 * The range each knob's bar shows in the set-up that is open, by knob: the
 * stage and the knob picker draw from it. One set-up is open at a time;
 * {@link draftHistory} starts it again for another set-up.
 */
export const setupZoom = createZoomMemory();

/** The line under a bar whose range goes beyond the values of the knob's history. */
export const RANGE_BEYOND_HISTORY = `The range goes beyond the values of the last ${HISTORY_DAYS} days`;

/** The line under a bar whose value now lies outside its range. */
export const NOW_OUTSIDE_RANGE = 'The value now is outside the range';

/**
 * The note for a screen whose knobs have no history: why.
 *
 * @param {string} reason  the sidecar's or the client's reason
 */
export const historyMissing = (reason) =>
  `The setpoint history of the last ${HISTORY_DAYS} days is not shown: ${reason.replace(/\.$/, '')}.`;

/**
 * The history of the knobs of `config` on its control target, as the panel
 * holds it. Given `actions`, what is not held yet is asked for: once the
 * environment is known (it names each knob's setpoint channel) and a target
 * is picked.
 *
 * @param {import('./store.js').State} state
 * @param {OptimizationConfig|null|undefined} config
 * @param {EnvironmentDetails|null|undefined} env
 * @param {{ loadKnobHistory: (target: string, channels: string[]) => Promise<void> }} [actions]
 * @returns {DraftHistory}
 */
export function draftHistory(state, config, env, actions) {
  const target = config?.control_target || '';
  const names = config?.variables || [];
  const past = knobHistories(state, target, names, env || null);
  const entries = target ? past.channels.map((c) => state.knobHistory[historyKey(target, c)]) : [];
  const reason = entries.find((e) => e && !e.loading && e.reason)?.reason ?? null;
  if (actions && env && target && past.channels.length) {
    void actions.loadKnobHistory(target, past.channels);
  }
  // One set-up is open at a time: another one keeps no range of the last.
  if (state.setup) setupZoom.begin(`setup ${state.setup.id}`);
  return {
    target,
    channels: past.channels,
    histories: past.byName,
    historyNote: reason ? historyMissing(reason) : null,
    zoom: state.setup ? setupZoom : null,
  };
}

/**
 * How many histories the panel has finished reading, of any target: it only
 * grows, so a view that holds it in a key draws again when one arrives.
 *
 * @param {import('./store.js').State} state
 */
export function historySettled(state) {
  return Object.values(state.knobHistory).filter((e) => !e.loading).length;
}

/**
 * @param {unknown} v
 * @returns {v is number}
 */
const finite = (v) => typeof v === 'number' && Number.isFinite(v);

/**
 * The lines under a knob's bar: the range goes beyond the values of its
 * history (only with a history), the value now lies outside the range. None
 * without a range. The slack keeps an archive's rounding of the same value,
 * and a reading's last digit, inside.
 *
 * @param {{ min: number|null|undefined, max: number|null|undefined, now?: number|null,
 *   history?: Histogram|null }} knob
 * @returns {string[]}
 */
export function rangeNotes({ min, max, now = null, history = null }) {
  if (!finite(min) || !finite(max) || max < min) return [];
  const slack = (/** @type {number} */ a, /** @type {number} */ b) =>
    1e-6 * Math.max(Math.abs(a), Math.abs(b));
  const notes = [];
  if (history) {
    const s = slack(history.min, history.max);
    if (min < history.min - s || max > history.max + s) notes.push(RANGE_BEYOND_HISTORY);
  }
  if (finite(now)) {
    const s = slack(min, max);
    if (now < min - s || now > max + s) notes.push(NOW_OUTSIDE_RANGE);
  }
  return notes;
}

/**
 * A knob's range on its bar, over its history, with the lines under it.
 * Null for a knob with no safe range. The bar shows the part of the safe
 * range where the range, the value now and the history lie, when that part
 * is small; `keep` is the memory of the range it showed (knob-zoom.js).
 *
 * @param {{
 *   title: string,
 *   meta: VariableMetadata|null|undefined,
 *   min: number|null|undefined,
 *   max: number|null|undefined,
 *   now?: number|null,
 *   history?: Histogram|null,
 *   tone?: 'problem'|'clamped'|null,
 *   keep?: import('./knob-zoom.js').KeepRange|null,
 * }} knob  `title`: the knob's name in the bar's words
 * @returns {HTMLElement|null}
 */
export function rangeBar({
  title,
  meta,
  min,
  max,
  now = null,
  history = null,
  tone = null,
  keep = null,
}) {
  const lo = meta?.min_value;
  const hi = meta?.max_value;
  if (!finite(lo) || !finite(hi)) return null;
  const units = meta?.units || '';
  const unit = units ? ` ${units}` : '';
  const notes = rangeNotes({ min, max, now, history });
  const said = historyText(history, units);
  const label = [
    `${title}: safe range ${fmt(lo)} to ${fmt(hi)}${unit}`,
    finite(min) && finite(max) ? `range ${fmt(min)} to ${fmt(max)}${unit}` : 'no range',
    finite(now) ? `now ${fmt(now)}` : null,
    said,
    ...notes,
  ]
    .filter(Boolean)
    .join(', ');
  return h(
    'div',
    { class: 'opt-knob-range' },
    knobBar({
      lo,
      hi,
      window: { min, max },
      now,
      tone,
      units,
      label,
      zoom: { history, keep },
      historyNote: said,
    }),
    ...notes.map((text) => h('p', { class: 'opt-kbar-note', 'data-note': '', text }))
  );
}
