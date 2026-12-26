// @ts-check
/**
 * A comparison of two runs on the objective chart of an ended run: was it
 * better than last time? Under the chart of an ended or stored run, "Compare
 * with…" lists the other stored runs of the same environment (by its id, so
 * not those of an earlier environment of that name) and objective that have ended, newest first, each named as the runs list names it (its
 * day and start time). The run picked is drawn behind this one
 * (objective-chart.js `overlay`), a key names both runs, and one sentence
 * gives each run's best and evaluation count and the difference of the bests
 * in the objective's direction. One run at a time; "Remove comparison" takes
 * it off.
 *
 * The choice is the store's (`state.compare`, read by actions.js
 * `compareWith`) and goes when another run is opened. A stored run's listing
 * names its environment and objective, not its direction: a run whose
 * direction the panel has read and that is not this run's is not offered, and
 * one picked before its direction was known is read, found to differ, and
 * not drawn.
 *
 * @module compare-runs
 */

import { renderState } from '/design-system/js/panel-state.js';
import { TERMINAL_STATUSES, recordedEnvironmentId } from './approval-model.js';
import { fmt, h } from './hyperscript.js';
import { compareLegend } from './objective-chart.js';
import { resultFigures } from './run-model.js';
import { dayLabel, runTime } from './runs-list.js';
import { directionWords } from './words.js';

/**
 * @typedef {import('./store.js').State} State
 * @typedef {import('./outcome-inspector.js').Source} Source
 * @typedef {ReturnType<typeof import('./objective-chart.js').mountObjectiveChart>} Chart
 * @typedef {import('./objective-chart.js').ChartOther} ChartOther
 * @typedef {{ runId: string|null, jobId: string|null, environmentId: string|null,
 *   objective: string|null, direction: string|null }} RunOnScreen
 * @typedef {{ best: number|null, done: number }} RunBest
 */

/** What the control says when no run can be compared. */
export const NONE_TO_COMPARE = 'No other ended run with this objective';

/** What the control says when the past runs could not be read. */
const LIST_UNREAD = 'The past runs could not be read';

/**
 * @param {unknown} a
 * @param {unknown} b
 */
function sameDirection(a, b) {
  return String(a || '').toUpperCase() === String(b || '').toUpperCase();
}

/**
 * The stored runs the run on screen can be compared with: those of its
 * environment and objective that have ended, newest first, without the run
 * itself. A run whose job is still open (the current or the active job, or
 * one `GET jobs` lists) or whose job the service reports under way has not
 * ended. A run whose direction the panel has read is offered only when it is
 * the direction of the run on screen. A run removed from the history
 * (hidden-runs.js) is not offered, even while the removed runs are shown.
 *
 * @param {State} state
 * @param {RunOnScreen} run
 * @returns {any[]}  `GET results` entries
 */
export function compareCandidates(state, run) {
  const { environmentId, objective } = run;
  if (!environmentId || !objective) return [];
  const open = [state.job, state.activeJob, ...(state.openJobs.list || [])]
    .filter((j) => j?.job_id && !TERMINAL_STATUSES.includes(j.status))
    .map((j) => j.job_id);
  const hidden = new Set(state.hidden.ids);
  return (state.results.list || [])
    .filter((r) => {
      if (hidden.has(r.run_id)) return false;
      if (recordedEnvironmentId(r.environment_id, r.environment) !== environmentId) return false;
      if (r.objective_name !== objective) return false;
      if (r.run_id === run.runId || (run.jobId && r.job_id === run.jobId)) return false;
      if (r.job_id && open.includes(r.job_id)) return false;
      const held = state.past[r.run_id];
      const status = held?.job?.status;
      if (status && !TERMINAL_STATUSES.includes(status)) return false;
      const direction = held?.details?.config?.objective_direction;
      return !direction || sameDirection(direction, run.direction);
    })
    .sort((a, b) => String(b.timestamp).localeCompare(String(a.timestamp)));
}

/**
 * A stored run's name as the runs list shows it: its day heading and its
 * start time ("Today 09:15", "14 Nov 17:44"); its timestamp as written when
 * that has another shape.
 *
 * @param {any} info  a `GET results` entry
 * @param {number} now  ms, for the day heading
 * @returns {string}
 */
export function runName(info, now) {
  const when = runTime(info?.timestamp);
  if (!when) return String(info?.timestamp || info?.run_id || '');
  return `${dayLabel(when.day, now)} ${when.clock}`;
}

/**
 * The sentence under a comparison: the best and the evaluation count of each
 * run, and the difference of the bests in the objective's direction. Without
 * a direction or without both bests, nothing is called better or worse.
 *
 * @param {RunBest} mine  the run on screen
 * @param {RunBest} other  the run compared with
 * @param {string|null} direction  the objective's, the same for both runs
 * @param {string} units
 * @returns {string}
 */
export function compareVerdict(mine, other, direction, units) {
  const unit = units ? `\u00a0${units}` : '';
  const evaluations = `${mine.done} evaluation${mine.done === 1 ? '' : 's'}`;
  const first =
    mine.best === null
      ? `No best value after ${evaluations}`
      : `Best ${fmt(mine.best)}${unit} after ${evaluations}`;
  const second =
    other.best === null
      ? `the other run has none after ${other.done}`
      : `the other run reached ${fmt(other.best)}${unit} after ${other.done}`;
  const said = `${first}; ${second}.`;
  const words = directionWords(direction);
  if (mine.best === null || other.best === null || !words) return said;
  if (fmt(mine.best) === fmt(other.best)) return `${said} Both runs reached the same best.`;
  const higher = mine.best > other.best;
  const better = higher === (String(direction).toUpperCase() === 'MAXIMIZE');
  const by = `${fmt(Math.abs(mine.best - other.best))}${unit}`;
  return `${said} This run did ${better ? 'better' : 'worse'} by ${by} (${words.better}).`;
}

/**
 * The comparison under the objective chart of an ended run: the control, the
 * key of the two runs, the state of the read and the sentence. It sits right
 * after the chart's box, and goes when no chart shows.
 *
 * @param {{ actions: import('./actions.js').Actions, now?: () => number }} options
 * @returns {{ update: (state: State, source: Source, chart: Chart|null,
 *   objective: { units: string }) => void }}
 */
export function mountCompare({ actions, now = Date.now }) {
  /** The key of the run on screen, for a pick. */
  let forKey = '';
  const select = /** @type {HTMLSelectElement} */ (
    h('select', {
      class: 'osprey-field-input sm opt-cmp-pick',
      'aria-label': 'Compare with another run',
      onchange: () => {
        if (select.value) void actions.compareWith(forKey, select.value);
        else actions.stopComparing();
      },
    })
  );
  const remove = h('button', {
    type: 'button',
    class: 'osprey-btn ghost sm',
    'data-compare': 'remove',
    text: 'Remove comparison',
    onclick: () => actions.stopComparing(),
  });
  const key = h('span', { class: 'opt-cmp-key' });
  const status = h('div', { class: 'opt-cmp-state' });
  const verdict = h('p', { class: 'opt-cmp-verdict', 'aria-live': 'polite' });
  const row = h(
    'div',
    { class: 'opt-cmp', 'data-part': 'compare' },
    h('div', { class: 'opt-cmp-bar' }, select, remove, key),
    status,
    verdict
  );
  let drawn = '';
  /** @type {Chart|null} */
  let drawnOn = null;
  /** @type {unknown} */
  let drawnDetails = null;

  /**
   * The state of the read, the key, the sentence, and what the chart draws
   * behind this run.
   *
   * @param {import('./store.js').Compare|null} held
   * @param {Source} source
   * @param {string} name  the name of the run compared with
   * @param {string} units
   * @returns {ChartOther|null}
   */
  function drawComparison(held, source, name, units) {
    status.replaceChildren();
    key.replaceChildren();
    verdict.textContent = '';
    const f = source.figures;
    if (!held || !f) return null;
    if (held.loading) {
      renderState(status, { loading: true, message: 'Reading the other run' });
      return null;
    }
    if (held.error || !held.details) {
      const { runId } = held;
      renderState(status, {
        icon: 'triangle-alert',
        message: 'The other run could not be read',
        detail: held.error || undefined,
        action: { label: 'Retry', onClick: () => void actions.compareWith(forKey, runId) },
      });
      return null;
    }
    const of = resultFigures(held.details);
    if (of.objective !== f.objective || !sameDirection(of.direction, f.direction)) {
      renderState(status, {
        icon: 'triangle-alert',
        message: 'The two runs are not compared',
        detail: 'They do not seek the same objective in the same direction.',
      });
      return null;
    }
    if (!of.done) {
      verdict.textContent = 'No evaluation was stored for the other run.';
      return null;
    }
    key.append(compareLegend(name));
    verdict.textContent = compareVerdict(f, of, f.direction, units);
    const { bestIndex, best } = of;
    return {
      records: held.details.data_records,
      name,
      bests: of.bests,
      best: bestIndex === null || best === null ? null : { index: bestIndex, value: best },
    };
  }

  return {
    update(state, source, chart, objective) {
      const f = source.figures;
      if (!chart || !f) {
        row.remove();
        drawn = '';
        drawnOn = null;
        return;
      }
      if (row.previousElementSibling !== chart.box) chart.box.after(row);
      forKey = source.key;
      const t = now();
      const listed = state.results.list;
      const offered = compareCandidates(state, {
        runId: source.runId,
        jobId: source.job?.job_id || source.info?.job_id || null,
        environmentId: source.environmentId,
        objective: f.objective,
        direction: f.direction,
      }).map((r) => ({ value: String(r.run_id), text: runName(r, t) }));
      const held = state.compare?.for === source.key ? state.compare : null;
      if (held && !offered.some((o) => o.value === held.runId)) {
        const info = (listed || []).find((r) => r.run_id === held.runId);
        offered.unshift({ value: held.runId, text: info ? runName(info, t) : held.runId });
      }
      const details = held?.details ?? null;
      const next = JSON.stringify([
        source.key,
        listed === null,
        state.results.error,
        offered,
        held && [held.runId, held.loading, held.error],
        [f.objective, f.direction, f.best, f.done],
        objective.units,
      ]);
      if (next === drawn && chart === drawnOn && details === drawnDetails) return;
      drawn = next;
      drawnOn = chart;
      drawnDetails = details;

      // Nothing to offer while the past runs are being read the first time.
      const reason = state.results.error ? LIST_UNREAD : NONE_TO_COMPARE;
      row.hidden = listed === null && !state.results.error && !held;
      const first = held ? 'No comparison' : 'Compare with…';
      const options = offered.length ? [{ value: '', text: first }, ...offered] : [];
      select.replaceChildren(
        ...(options.length ? options : [{ value: '', text: reason }]).map((o) =>
          h('option', { value: o.value, text: o.text })
        )
      );
      select.value = held?.runId || '';
      select.disabled = !options.length;
      if (options.length) select.removeAttribute('title');
      else select.title = reason;
      remove.hidden = !held;
      const name = offered.find((o) => o.value === held?.runId)?.text || '';
      chart.overlay(drawComparison(held, source, name, objective.units));
    },
  };
}
