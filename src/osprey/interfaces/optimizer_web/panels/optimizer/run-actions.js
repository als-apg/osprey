// @ts-check
/**
 * What the operator can do with a stored run besides opening it: remove it
 * from the history of runs and put it back, list the removed runs again, read
 * it for an action that needs its details (Run again, Download data), and say
 * why such an action failed. actions.js adds these to its own.
 *
 * Removing writes to the sidecar's list of this account
 * (`relay/hidden-runs`, hidden-runs.js), never to the optimizer service,
 * which keeps every stored run: nothing is deleted, and the agent's tools
 * still read the run. One change at a time. The answer is the list after the
 * change. A refusal changes nothing, and its reason shows where the runs are
 * listed (`state.hidden.note`). When the run on the stage leaves the list,
 * the stage shows the present.
 *
 * @module run-actions
 */

import { hiddenIds } from './hidden-runs.js';

/**
 * @typedef {import('./store.js').Selection} Selection
 * @typedef {import('./approval-model.js').OptimizationConfig} OptimizationConfig
 * @typedef {{ ok: boolean, error: string|null }} Changed
 */

/** What a change says when another one is still under way. */
export const CHANGE_BUSY = 'Another change to the history is still being saved.';

/**
 * @param {{
 *   api: import('./api-client.js').Api,
 *   store: import('./store.js').Store,
 *   loadResult: (runId: string) => Promise<void>,
 *   runAgain: (config: OptimizationConfig|null) => Promise<void>,
 *   select: (selection: Selection) => void,
 * }} options  `loadResult`, `runAgain` and `select` are the actions of the same names
 */
export function createRunActions({ api, store, loadResult, runAgain, select }) {
  const { dispatch } = store;

  /**
   * Put the runs `hide` on the list and take the runs `show` off it.
   *
   * @param {string[]} hide
   * @param {string[]} show
   * @returns {Promise<Changed>}
   */
  async function change(hide, show) {
    if (!hide.length && !show.length) return { ok: true, error: null };
    if (store.state.hidden.pending) return { ok: false, error: CHANGE_BUSY };
    dispatch({ type: 'hidden/sent' });
    const res = await api.setHiddenRuns({ hide, show });
    const ids = res.ok ? hiddenIds(res.data) : null;
    const reason = res.ok ? (ids ? null : 'the sidecar answered no list') : res.error;
    const what = hide.length ? 'Not removed from the history' : 'Not put back in the history';
    const error = reason ? `${what}: ${reason}` : null;
    dispatch({ type: 'hidden/answered', ids, error });
    // The run on the stage has left the list: the stage shows the present.
    const { selection, hidden } = store.state;
    const shown = selection.kind === 'run' ? selection.runId : null;
    if (ids && !hidden.show && shown && hide.includes(shown) && ids.includes(shown)) {
      select({ kind: 'present' });
    }
    return { ok: !error, error };
  }

  /**
   * The details of the stored run `runId` (`HistoricalRunDetails`): those the
   * store holds, else read into the store as when the run is opened.
   *
   * @param {string} runId
   * @returns {Promise<{ details: any, error: string|null }>}
   */
  async function readRun(runId) {
    if (!store.state.past[runId]?.details) await loadResult(runId);
    const entry = store.state.past[runId];
    if (entry?.details) return { details: entry.details, error: null };
    return { details: null, error: entry?.error || 'the run could not be read' };
  }

  /**
   * Say why an action on a stored run failed; null takes the note away.
   *
   * @param {string|null} text
   */
  function noteRuns(text) {
    dispatch({ type: 'hidden/note', text });
  }

  return {
    /**
     * Remove the stored runs `runIds` from the history of this account. They
     * stay on the optimizer service.
     *
     * @param {string[]} runIds
     */
    removeRuns: (runIds) => change(runIds, []),
    /**
     * Put the stored runs `runIds` back in the history.
     *
     * @param {string[]} runIds
     */
    putBackRuns: (runIds) => change([], runIds),
    /**
     * List the removed runs again (marked), or leave them out.
     *
     * @param {boolean} show
     */
    setShowRemoved(show) {
      dispatch({ type: 'hidden/show', show });
    },
    readRun,
    /**
     * "Run again" from a stored run: its stored config, read first when the
     * store does not hold it, makes a new draft (`runAgain`).
     *
     * @param {string} runId
     */
    async runAgainFrom(runId) {
      const { details, error } = await readRun(runId);
      if (!details) return noteRuns(`The run ${runId} could not be read: ${error}`);
      if (!details.config) return noteRuns(`The run ${runId} stored no settings to run again.`);
      await runAgain(details.config);
    },
    noteRuns,
  };
}
