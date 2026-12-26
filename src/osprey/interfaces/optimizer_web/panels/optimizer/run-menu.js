// @ts-check
/**
 * The menu of a stored run, in the runs list and in the table of stored runs.
 * A right click on the row opens it (the `contextmenu` event, also fired by
 * the menu key and Shift+F10 on Windows and Linux), and so do the menu key and
 * Shift+F10 on a focused row (macOS fires no `contextmenu` for them) and the
 * row's "more" button (runs-list.js `moreButton`). It is the design system's
 * context menu (`/design-system/js/context-menu.js`): Shift+right click and a
 * right click in a text field keep the browser's menu.
 *
 *   Open · Run again · Compare with the run on the stage · Copy run id ·
 *   Download data · ─ · Remove from history (Put back in history)
 *
 * - Open does what a click on the row does.
 * - Run again makes a new draft from the run's stored config, as the Run
 *   again of an outcome does; it reads the run first when the store does not
 *   hold it. It starts nothing.
 * - Compare is in the menu while the stage shows an ended run; it is enabled
 *   when compare-runs.js offers this run for it, and draws this run behind the
 *   one on the stage.
 * - Copy run id copies `<environment>/<timestamp>`.
 * - Download data saves the run's details (`HistoricalRunDetails`) as
 *   `<environment>_<timestamp>.json`.
 * - Remove from history puts the run on this account's list of removed runs
 *   (hidden-runs.js): the run stays on the optimizer service. It needs no
 *   confirmation: Put back undoes it.
 *
 * The items are built from the state when the menu opens. An action that
 * fails says why at the foot of the runs list (`state.hidden.note`).
 *
 * @module run-menu
 */

import { copyText } from '/design-system/js/clipboard.js';
import {
  declinesToBrowser,
  isContextMenuKey,
  openContextMenu,
  openContextMenuAt,
} from '/design-system/js/context-menu.js';
import { TERMINAL_STATUSES, recordedEnvironmentId } from './approval-model.js';
import { compareCandidates } from './compare-runs.js';
import { h } from './hyperscript.js';
import { NO_CONFIG_WHY } from './outcome-inspector.js';
import { outcomeSource } from './outcome-view.js';
import { CHANGE_BUSY } from './run-actions.js';
import { RUN_MENU_LABEL } from './runs-list.js';
import { deriveScreen } from './store.js';

/**
 * @typedef {import('./store.js').State} State
 * @typedef {import('./actions.js').Actions} Actions
 * @typedef {import('/design-system/js/context-menu.js').MenuItem} MenuItem
 * @typedef {(text: string) => Promise<boolean>} CopyText
 * @typedef {(name: string, text: string) => void} SaveFile
 * @typedef {{ actions: Actions, open: () => void, copy?: CopyText, save?: SaveFile }} MenuParts
 *   `open`: what Open does; `copy` and `save` reach the clipboard and save a file
 */

/** The label of the comparison item. */
export const COMPARE_LABEL = 'Compare with the run on the stage';

/** Screens of an ended run (outcome-view.js). */
const ENDED_SCREENS = Object.freeze(['completed', 'failed', 'cancelled', 'result']);

/**
 * The name of a run's data file: `<environment>_<timestamp>.json`.
 *
 * @param {string} runId  `<environment>/<timestamp>`
 * @returns {string}
 */
export function fileName(runId) {
  const cut = runId.lastIndexOf('/');
  const name = cut < 0 ? runId : `${runId.slice(0, cut)}_${runId.slice(cut + 1)}`;
  return `${name}.json`;
}

/**
 * Save `text` as the JSON file `name`, through a Blob URL and a link that
 * is clicked and removed at once.
 *
 * @type {SaveFile}
 */
export function saveFile(name, text) {
  const url = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
  const link = h('a', { href: url, download: name, hidden: true });
  document.body.append(link);
  link.click();
  link.remove();
  // The download has taken the URL once this task is over.
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

/**
 * The ended run that the stage shows, as the outcome view reads it; null when
 * the stage shows no ended run (a draft, a run under way, the table of stored
 * runs, a job that is still open).
 *
 * @param {State} state
 * @returns {import('./outcome-inspector.js').Source|null}
 */
export function stageRun(state) {
  const screen = deriveScreen(state);
  if (!ENDED_SCREENS.includes(screen.id)) return null;
  const source = outcomeSource(state, screen);
  if (!source.stored && !TERMINAL_STATUSES.includes(source.status ?? '')) return null;
  return source;
}

/**
 * The comparison item for the stored run `runId`: enabled when compare-runs.js
 * offers it for the ended run on the stage, disabled with the reason when
 * not; null (no item) when the stage shows no ended run.
 *
 * @param {State} state
 * @param {string} runId
 * @param {Actions} actions
 * @returns {MenuItem|null}
 */
function compareItem(state, runId, actions) {
  const stage = stageRun(state);
  if (!stage) return null;
  /** @param {string} tip @returns {MenuItem} */
  const held = (tip) => ({ label: COMPARE_LABEL, disabled: true, tip });
  const info = (state.results.list || []).find((r) => r.run_id === runId);
  const stageJob = stage.job?.job_id || stage.info?.job_id || null;
  if (stage.runId === runId || (stageJob && info?.job_id === stageJob)) {
    return held('This run is on the stage.');
  }
  const f = stage.figures;
  if (!f) return held('The run on the stage is still being read.');
  if (state.hidden.ids.includes(runId)) return held('Put it back in the history to compare it.');
  if (!stage.environmentId) return held('The environment of the run on the stage is not known.');
  const offered = compareCandidates(state, {
    runId: stage.runId,
    jobId: stageJob,
    environmentId: stage.environmentId,
    objective: f.objective,
    direction: f.direction,
  });
  if (offered.some((r) => r.run_id === runId)) {
    return { label: COMPARE_LABEL, run: () => void actions.compareWith(stage.key, runId) };
  }
  const same =
    recordedEnvironmentId(info?.environment_id, info?.environment) === stage.environmentId &&
    info?.objective_name === f.objective;
  return held(
    same
      ? 'It has not ended, or it seeks its objective in the other direction.'
      : 'It does not seek the same objective in the same environment.'
  );
}

/**
 * Copy the run id; a clipboard that refuses says so, with the id.
 *
 * @param {string} runId
 * @param {Actions} actions
 * @param {CopyText} copy
 */
async function copyRunId(runId, actions, copy) {
  if (!(await copy(runId))) actions.noteRuns(`The run id could not be copied: ${runId}`);
}

/**
 * Save the run's details as the service answered them; read them first when
 * the store does not hold them.
 *
 * @param {string} runId
 * @param {Actions} actions
 * @param {SaveFile} save
 */
async function downloadRun(runId, actions, save) {
  const { details, error } = await actions.readRun(runId);
  if (!details) return actions.noteRuns(`The data of ${runId} could not be read: ${error}`);
  save(fileName(runId), JSON.stringify(details, null, 2));
}

/**
 * The items of the menu of the stored run `runId`, for `state`.
 *
 * @param {State} state
 * @param {string} runId
 * @param {MenuParts} parts
 * @returns {MenuItem[]}
 */
export function runMenuItems(state, runId, { actions, open, copy = copyText, save = saveFile }) {
  const removed = state.hidden.ids.includes(runId);
  const details = state.past[runId]?.details;
  const noConfig = !!details && !details.config;
  const compare = compareItem(state, runId, actions);
  const busy = state.hidden.pending ? CHANGE_BUSY : null;
  /** @type {MenuItem[]} */
  const items = [
    { label: 'Open', run: open },
    {
      label: 'Run again',
      disabled: noConfig,
      tip: noConfig
        ? NO_CONFIG_WHY
        : 'Makes a new draft from its settings for review. Starts nothing.',
      run: () => void actions.runAgainFrom(runId),
    },
  ];
  if (compare) items.push(compare);
  items.push(
    { label: 'Copy run id', run: () => void copyRunId(runId, actions, copy) },
    {
      label: 'Download data',
      tip: `Saves ${fileName(runId)}`,
      run: () => void downloadRun(runId, actions, save),
    },
    { divider: true },
    removed
      ? {
          label: 'Put back in history',
          disabled: !!busy,
          tip: busy || 'Lists the run again.',
          run: () => void actions.putBackRuns([runId]),
        }
      : {
          label: 'Remove from history',
          disabled: !!busy,
          tip: busy || 'Leaves the list for your account. The run stays on the optimizer service.',
          run: () => void actions.removeRuns([runId]),
        }
  );
  return items;
}

/**
 * Open the menu of a stored run from its row in `host`. A row names its run
 * in `data-run`; its "more" button has the class `opt-run-more`. The menu
 * opens at the pointer for a right click, under the focused row for the menu
 * key and Shift+F10, and under the "more" button for a press on it (a second
 * press closes it).
 *
 * @param {{
 *   host: HTMLElement,
 *   actions: Actions,
 *   state: () => State,
 *   open?: (runId: string) => void,
 *   copy?: CopyText,
 *   save?: SaveFile,
 * }} options  `state` gives the state when the menu opens; `open` is what Open does
 *   (by default it selects the run)
 */
export function wireRunMenu({ host, actions, state, open, copy, save }) {
  /** @param {string} runId */
  const menu = (runId) => ({
    ariaLabel: RUN_MENU_LABEL,
    items: runMenuItems(state(), runId, {
      actions,
      open: () => (open ? open(runId) : actions.select({ kind: 'run', runId })),
      copy,
      save,
    }),
  });
  /**
   * @param {EventTarget|null} target
   * @param {string} selector
   * @returns {HTMLElement|null}
   */
  const closest = (target, selector) => /** @type {any} */ (target)?.closest?.(selector) ?? null;

  host.addEventListener('contextmenu', (event) => {
    const row = closest(event.target, '[data-run]');
    if (!row?.dataset.run || declinesToBrowser(event)) return;
    event.preventDefault();
    openContextMenu({
      x: event.clientX,
      y: event.clientY,
      anchorEl: row,
      ...menu(row.dataset.run),
    });
  });
  host.addEventListener('keydown', (event) => {
    const row = closest(event.target, '[data-run]');
    if (!row?.dataset.run || event.defaultPrevented || !isContextMenuKey(event)) return;
    if (declinesToBrowser(event)) return;
    // Keeps the browser's own menu, which the key opens next, from stacking on this one.
    event.preventDefault();
    const at = /** @type {HTMLElement} */ (event.target);
    openContextMenuAt(at, { anchorEl: row, ...menu(row.dataset.run) });
  });
  // Capture: before the row's own click, so a table row does not open its run.
  host.addEventListener(
    'click',
    (event) => {
      const more = closest(event.target, '.opt-run-more');
      const row = closest(more, '[data-run]');
      if (!more || !row?.dataset.run) return;
      event.stopPropagation();
      openContextMenu({ x: 0, y: 0, triggerEl: more, anchorEl: row, ...menu(row.dataset.run) });
    },
    true
  );
}
