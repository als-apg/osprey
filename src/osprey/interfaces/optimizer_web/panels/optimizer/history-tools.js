// @ts-check
/**
 * The tools of the history of runs: the line that counts the stored runs
 * removed from the history (Show or Hide, and Put all back while they are
 * shown), the note of an action on stored runs that failed, and "Clear
 * history…" with its dialog. The foot of the runs list holds them
 * (`createHistoryFoot`); the table of stored runs shows the line and the note
 * too.
 *
 * Removing a run hides it for this account only (hidden-runs.js): its data
 * stays on the optimizer service, the agent's tools still read it, and Show
 * lists it again. The dialog says so.
 *
 * Clear history offers every stored run listed; the runs the filter shows,
 * while the filter is in use (then that choice comes first); and the runs
 * known to have failed or stopped. A stored run carries no status: the panel
 * knows how a run ended only from its job (`GET jobs/{id}`, which the service
 * keeps for about an hour after the end), read when the run was opened, or
 * from the current or the active job. The dialog counts the runs it knows to
 * have failed or stopped and says that the ending of the others is not known;
 * when it knows the ending of no run, it leaves that choice out. The job of now
 * and the open jobs are never part of a clear. A clear is one change with
 * every run of the choice.
 *
 * @module history-tools
 */

import { icon } from '/design-system/js/icons.js';
import { h, replaceChildren } from './hyperscript.js';
import { pastRuns, storedRuns } from './runs-list.js';
import { endingOf } from './words.js';

/**
 * @typedef {import('./store.js').State} State
 * @typedef {import('./actions.js').Actions} Actions
 * @typedef {{ id: 'all'|'filter'|'stopped', label: string, ids: string[], note: string|null }} ClearChoice
 */

/**
 * The jobs a clear leaves alone: the job of now and every open job.
 *
 * @param {State} state
 * @returns {Set<string>}
 */
function heldJobs(state) {
  const jobs = [state.job, state.activeJob, ...(state.openJobs.list || [])];
  return new Set(jobs.map((j) => j?.job_id).filter(Boolean));
}

/**
 * The runs of `runs` that a clear may remove: not removed already, and not
 * the stored run of the job of now or of an open job.
 *
 * @param {State} state
 * @param {any[]} runs  `GET results` entries
 * @returns {any[]}
 */
function clearable(state, runs) {
  const held = heldJobs(state);
  const hidden = new Set(state.hidden.ids);
  return runs.filter((r) => !hidden.has(r.run_id) && !(r.job_id && held.has(r.job_id)));
}

/**
 * The stored runs on the list of removed runs that the history would list.
 *
 * @param {State} state
 * @returns {any[]}  `GET results` entries
 */
export function removedRuns(state) {
  const hidden = new Set(state.hidden.ids);
  const all = storedRuns({ ...state, hidden: { ...state.hidden, show: true } });
  return all.filter((r) => hidden.has(r.run_id));
}

/**
 * How the stored run `info` ended, when the panel knows: from the job it
 * read when the run was opened, or from the current or the active job.
 *
 * @param {State} state
 * @param {any} info  a `GET results` entry
 * @returns {import('./words.js').Ending|null}
 */
export function knownEnding(state, info) {
  const own = [state.job, state.activeJob].filter((j) => info.job_id && j?.job_id === info.job_id);
  for (const job of [state.past[info.run_id]?.job, ...own]) {
    const ending = endingOf(job?.status);
    if (ending) return ending;
  }
  return null;
}

/**
 * The choices of "Clear history…", each with the runs it removes.
 *
 * @param {State} state
 * @returns {ClearChoice[]}
 */
export function clearChoices(state) {
  const ids = (/** @type {any[]} */ runs) => runs.map((r) => String(r.run_id));
  const all = clearable(state, storedRuns(state));
  /** @type {ClearChoice[]} */
  const choices = [
    { id: 'all', label: `All stored runs (${all.length})`, ids: ids(all), note: null },
  ];
  if (state.filter.trim()) {
    const shown = clearable(state, pastRuns(state));
    const label = `Only the runs the filter shows (${shown.length})`;
    choices.push({ id: 'filter', label, ids: ids(shown), note: null });
  }
  const known = all.filter((r) => knownEnding(state, r));
  if (known.length) {
    const stopped = known.filter((r) => knownEnding(state, r)?.kind !== 'completed');
    choices.push({
      id: 'stopped',
      label: `Only failed and stopped runs (${stopped.length})`,
      ids: ids(stopped),
      note:
        known.length < all.length
          ? `How ${known.length} of the ${all.length} runs ended is known; the ending of the others is not known.`
          : null,
    });
  }
  return choices;
}

/**
 * The note of an action on stored runs that failed, with a button that takes
 * it away; null when there is none.
 *
 * @param {State} state
 * @param {Actions} actions
 * @returns {HTMLElement|null}
 */
export function noteLine(state, actions) {
  const { note } = state.hidden;
  if (!note) return null;
  return h(
    'div',
    { class: 'osprey-banner osprey-banner--err opt-runs-note', role: 'alert', 'data-note': 'runs' },
    h('span', { class: 'osprey-banner-text', text: note }),
    h(
      'button',
      {
        type: 'button',
        class: 'osprey-mini',
        'data-tool': 'dismiss',
        'aria-label': 'Dismiss',
        title: 'Dismiss',
        onclick: () => actions.noteRuns(null),
      },
      icon('x')
    )
  );
}

/**
 * "3 removed", with Show or Hide, and Put all back while they are shown; null
 * when no listed run is removed.
 *
 * @param {State} state
 * @param {Actions} actions
 * @returns {HTMLElement|null}
 */
export function removedLine(state, actions) {
  const count = removedRuns(state).length;
  if (!count) return null;
  const { show, pending, ids } = state.hidden;
  return h(
    'div',
    { class: 'opt-removed', 'data-part': 'removed' },
    h('span', {
      class: 'opt-removed-count',
      title: 'Removed from the history of your account. Their data stays on the optimizer service.',
      text: `${count} removed`,
    }),
    h('button', {
      type: 'button',
      class: 'osprey-btn ghost sm',
      'data-tool': 'show',
      'aria-label': show ? 'Hide the removed runs' : 'Show the removed runs',
      text: show ? 'Hide' : 'Show',
      onclick: () => actions.setShowRemoved(!show),
    }),
    show
      ? h('button', {
          type: 'button',
          class: 'osprey-btn ghost sm',
          'data-tool': 'put-back',
          text: 'Put all back',
          disabled: pending,
          onclick: () => void actions.putBackRuns([...ids]),
        })
      : null
  );
}

/**
 * Open the dialog of "Clear history…" for `state`: the choices with their
 * counts and what removing does. Confirm sends one change with every run of
 * the choice and closes the dialog once it is saved; a refusal keeps the
 * dialog open with the reason. Escape and Cancel close it.
 *
 * @param {{ state: State, actions: Actions, opener?: HTMLElement|null }} options
 *   `opener` takes the focus back when the dialog closes
 * @returns {HTMLDialogElement}
 */
export function openClearHistory({ state, actions, opener = null }) {
  const choices = clearChoices(state);
  let picked = choices.find((c) => c.id === 'filter') || choices[0];
  const held = heldJobs(state);
  const kept = storedRuns(state).some((r) => r.job_id && held.has(r.job_id));
  const whose =
    state.ownerKnown === false ? 'for every session that names no account' : 'for your account';
  const confirm = /** @type {HTMLButtonElement} */ (
    h('button', { type: 'button', class: 'osprey-btn primary', 'data-clear': 'confirm' })
  );
  const refusal = h('span', { class: 'osprey-banner-text' });
  const refused = h(
    'div',
    { class: 'osprey-banner osprey-banner--err', role: 'alert', hidden: true },
    refusal
  );
  const counted = () => {
    const n = picked.ids.length;
    confirm.textContent = `Remove ${n} run${n === 1 ? '' : 's'}`;
    confirm.disabled = !n;
  };
  const dialog = /** @type {HTMLDialogElement} */ (
    h(
      'dialog',
      { class: 'opt-dialog', 'aria-labelledby': 'opt-clear-title', 'data-dialog': 'clear' },
      h(
        'div',
        { class: 'opt-dialog-body' },
        h('h2', { class: 'opt-dialog-title', id: 'opt-clear-title', text: 'Clear history' }),
        h('p', {
          class: 'opt-note',
          text: `The runs you pick leave this list ${whose}. Their data stays on the optimizer service, and “Show” at the foot of the list brings them back.`,
        }),
        kept
          ? h('p', { class: 'opt-note', text: 'The job of now and the open jobs stay listed.' })
          : null,
        h(
          'fieldset',
          { class: 'opt-clear-choices' },
          h('legend', { class: 'osprey-section-label opt-flush', text: 'Which runs' }),
          ...choices.map((c) =>
            h(
              'label',
              { class: 'opt-clear-choice' },
              h('input', {
                type: 'radio',
                name: 'opt-clear',
                value: c.id,
                checked: c === picked,
                onchange: () => {
                  picked = c;
                  counted();
                },
              }),
              h(
                'span',
                { class: 'opt-clear-text' },
                h('span', { text: c.label }),
                c.note ? h('span', { class: 'opt-clear-note', text: c.note }) : null
              )
            )
          )
        ),
        refused,
        h(
          'div',
          { class: 'opt-dialog-foot' },
          h('button', {
            type: 'button',
            class: 'osprey-btn ghost',
            'data-clear': 'cancel',
            text: 'Cancel',
            onclick: () => close(),
          }),
          confirm
        )
      )
    )
  );
  let closed = false;
  function close() {
    if (closed) return;
    closed = true;
    if (dialog.open) dialog.close();
    dialog.remove();
    if (opener?.isConnected) opener.focus();
  }
  confirm.addEventListener('click', async () => {
    confirm.disabled = true;
    confirm.textContent = 'Removing…';
    refused.hidden = true;
    const { ok, error } = await actions.removeRuns(picked.ids);
    if (ok) return close();
    if (closed) return;
    refusal.textContent = error || '';
    refused.hidden = !error;
    counted();
  });
  // Escape: the browser asks the dialog to cancel; a keydown is heard too.
  dialog.addEventListener('cancel', (event) => {
    event.preventDefault();
    close();
  });
  dialog.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape') return;
    event.preventDefault();
    close();
  });
  counted();
  (opener?.ownerDocument ?? document).body.append(dialog);
  dialog.showModal();
  /** @type {HTMLElement|null} */ (dialog.querySelector('input:checked'))?.focus();
  return dialog;
}

/**
 * The foot of the runs list: the note of a failed action, the line of the
 * removed runs, and "Clear history…" while a stored run that a clear may
 * remove is listed. Hidden when it has nothing to show. A redraw keeps the
 * focus on the tool it was on.
 *
 * @param {{ host: HTMLElement, actions: Actions }} options
 */
export function createHistoryFoot({ host, actions }) {
  let drawn = '';
  /** @type {State|null} */
  let latest = null;
  /** @type {HTMLElement} */
  const clear = h('button', {
    type: 'button',
    class: 'osprey-btn ghost sm opt-clear-btn',
    'data-tool': 'clear',
    text: 'Clear history…',
    onclick: () => latest && openClearHistory({ state: latest, actions, opener: clear }),
  });
  return {
    /** @param {State} state */
    update(state) {
      latest = state;
      const removed = removedRuns(state).length;
      const any = clearable(state, storedRuns(state)).length > 0;
      const { show, pending, note, ids } = state.hidden;
      const key = JSON.stringify([removed, show, pending, note, ids, any]);
      if (key === drawn) return;
      drawn = key;
      const active = /** @type {HTMLElement|null} */ (host.ownerDocument.activeElement);
      const tool = active && host.contains(active) ? active.dataset.tool : null;
      const notice = noteLine(state, actions);
      const line = removedLine(state, actions);
      const row =
        line || any ? h('div', { class: 'opt-foot-row' }, line, any ? clear : null) : null;
      replaceChildren(host, notice || row ? h('div', { class: 'opt-foot' }, notice, row) : null);
      host.hidden = !host.childElementCount;
      const back = /** @type {HTMLElement|null} */ (
        tool ? host.querySelector(`[data-tool="${tool}"]`) : null
      );
      if (back && back !== host.ownerDocument.activeElement) back.focus();
    },
  };
}
