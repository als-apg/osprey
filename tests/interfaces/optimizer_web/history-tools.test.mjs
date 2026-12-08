/**
 * Tests for the tools of the history of runs (history-tools.js): the choices
 * of Clear history and their counts, the dialog that asks, and the foot of
 * the runs list (the removed runs, Show and Hide, Put all back, the note of a
 * failed action, Clear history).
 */

import { afterEach, describe, test, expect, vi } from 'vitest';

import { runningJob } from './_fixtures.mjs';
import {
  clearChoices,
  createHistoryFoot,
  knownEnding,
  openClearHistory,
  removedRuns,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/history-tools.js';
import {
  initialState,
  reduce,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/store.js';

/** @typedef {import('../../../src/osprey/interfaces/optimizer_web/panels/optimizer/store.js').StoreEvent} StoreEvent */

/**
 * @param {string} timestamp
 * @param {Record<string, unknown>} [overrides]
 */
const listed = (timestamp, overrides = {}) => ({
  run_id: `injector/${timestamp}`,
  environment: 'injector',
  timestamp,
  objective_name: 'charge',
  has_model: false,
  job_id: `job-${timestamp}`,
  ...overrides,
});

const FAILED = listed('2026-11-16_14-00-00');
const DONE = listed('2026-11-16_13-00-00');
const STOPPED = listed('2026-11-16_12-00-00', { objective_name: 'loss' });
const UNKNOWN = listed('2026-11-16_11-00-00');
const RESULTS = [FAILED, DONE, STOPPED, UNKNOWN];

/**
 * The service answered for the job of the stored run `info`.
 *
 * @param {any} info
 * @param {string} status
 * @returns {StoreEvent}
 */
const ended = (info, status) => ({
  type: 'past/loaded',
  runId: info.run_id,
  details: null,
  job: { job_id: info.job_id, status },
  error: null,
});

/** @type {StoreEvent[]} */
const LISTS = [
  { type: 'poll/job', job: null, at: 0 },
  { type: 'results', list: RESULTS, error: null },
  ended(FAILED, 'error'),
  ended(DONE, 'completed'),
  ended(STOPPED, 'cancelled'),
];

/** @param {StoreEvent[]} events */
const at = (events) => events.reduce(reduce, initialState());

/** @param {ReturnType<typeof clearChoices>} choices */
const counts = (choices) => Object.fromEntries(choices.map((c) => [c.id, c.ids.length]));

/** @typedef {{ ok: boolean, error: string|null }} Changed */

function fakeActions() {
  /** @type {(runIds: string[]) => Promise<Changed>} */
  const change = async () => ({ ok: true, error: null });
  return {
    removeRuns: vi.fn(change),
    putBackRuns: vi.fn(change),
    setShowRemoved: vi.fn(),
    noteRuns: vi.fn(),
  };
}

describe('the choices of Clear history', () => {
  test('every stored run, and the runs known to have failed or stopped, with what is not known', () => {
    const choices = clearChoices(at(LISTS));
    expect(choices.map((c) => c.id)).toEqual(['all', 'stopped']);
    expect(counts(choices)).toEqual({ all: 4, stopped: 2 });
    expect(choices[0].label).toBe('All stored runs (4)');
    const stopped = choices[1];
    expect(stopped.label).toBe('Only failed and stopped runs (2)');
    expect(stopped.ids).toEqual([FAILED.run_id, STOPPED.run_id]);
    expect(stopped.note).toContain('3 of the 4');
    expect(stopped.note).toContain('not known');
  });

  test('with every ending known, nothing is said about the unknown', () => {
    const choices = clearChoices(at([...LISTS, ended(UNKNOWN, 'completed')]));
    expect(choices.find((c) => c.id === 'stopped')?.note).toBeNull();
  });

  test('with no ending known, the choice of failed and stopped runs is left out', () => {
    const choices = clearChoices(
      at([
        { type: 'poll/job', job: null, at: 0 },
        { type: 'results', list: RESULTS, error: null },
      ])
    );
    expect(choices.map((c) => c.id)).toEqual(['all']);
  });

  test('while the filter is in use, the runs it shows are a choice, and it comes first', () => {
    const state = at([...LISTS, { type: 'filter', text: 'loss' }]);
    const choices = clearChoices(state);
    expect(choices.map((c) => c.id)).toEqual(['all', 'filter', 'stopped']);
    expect(counts(choices)).toEqual({ all: 4, filter: 1, stopped: 2 });
    expect(choices[1].label).toBe('Only the runs the filter shows (1)');
  });

  test('the job of now, an open job and a run removed already are never part of a clear', () => {
    const now = runningJob({ job_id: DONE.job_id, status: 'completed' });
    const state = at([
      ...LISTS,
      { type: 'poll/job', job: now, at: 1 },
      { type: 'jobs', list: [{ job_id: STOPPED.job_id, status: 'paused' }], error: null },
      { type: 'hidden/read', ids: [FAILED.run_id], version: 0 },
      { type: 'hidden/show', show: true },
    ]);
    const all = clearChoices(state)[0];
    expect(all.ids).toEqual([UNKNOWN.run_id]);
  });

  test("a stored run's ending is known from its own job, or from the job of now", () => {
    expect(knownEnding(at(LISTS), FAILED)?.kind).toBe('failed');
    expect(knownEnding(at(LISTS), UNKNOWN)).toBeNull();
    const now = runningJob({ job_id: UNKNOWN.job_id, status: 'cancelled' });
    expect(knownEnding(at([...LISTS, { type: 'poll/job', job: now, at: 1 }]), UNKNOWN)?.kind).toBe(
      'cancelled'
    );
  });
});

describe('the dialog of Clear history', () => {
  afterEach(() => document.body.replaceChildren());

  /** @param {StoreEvent[]} events */
  function open(events) {
    const actions = fakeActions();
    const opener = document.createElement('button');
    document.body.append(opener);
    const dialog = openClearHistory({
      state: at(events),
      actions: /** @type {any} */ (actions),
      opener,
    });
    const confirm = /** @type {HTMLButtonElement} */ (
      dialog.querySelector('[data-clear="confirm"]')
    );
    const radio = (/** @type {string} */ id) =>
      /** @type {HTMLInputElement} */ (dialog.querySelector(`input[value="${id}"]`));
    return { dialog, confirm, radio, actions, opener };
  }

  test('says what removing does, offers each choice with its count, and starts on every run', () => {
    const { dialog, confirm, radio } = open(LISTS);
    expect(dialog.open).toBe(true);
    const text = dialog.textContent || '';
    expect(text).toContain('for your account');
    expect(text).toContain('stays on the optimizer service');
    expect(text).toContain('“Show” at the foot of the list');
    expect(text).toContain('All stored runs (4)');
    expect(text).toContain('Only failed and stopped runs (2)');
    expect(text).not.toContain('filter');
    expect(radio('all').checked).toBe(true);
    expect(confirm.textContent).toBe('Remove 4 runs');
    radio('stopped').click();
    expect(confirm.textContent).toBe('Remove 2 runs');
  });

  test('while the filter is in use, its choice is picked first', () => {
    const { radio, confirm } = open([...LISTS, { type: 'filter', text: 'loss' }]);
    expect(radio('filter').checked).toBe(true);
    expect(confirm.textContent).toBe('Remove 1 run');
  });

  test('a choice of no run cannot be confirmed', () => {
    const { confirm, radio } = open([...LISTS, { type: 'filter', text: 'nothing like this' }]);
    expect(radio('filter').checked).toBe(true);
    expect(confirm.disabled).toBe(true);
    expect(confirm.textContent).toBe('Remove 0 runs');
  });

  test('confirm removes every run of the choice in one change, then closes and gives the focus back', async () => {
    const { dialog, confirm, radio, actions, opener } = open(LISTS);
    radio('stopped').click();
    confirm.click();
    await vi.waitFor(() => expect(dialog.isConnected).toBe(false));
    expect(actions.removeRuns).toHaveBeenCalledTimes(1);
    expect(actions.removeRuns).toHaveBeenCalledWith([FAILED.run_id, STOPPED.run_id]);
    expect(document.activeElement).toBe(opener);
  });

  test('a refused change keeps the dialog open with the reason', async () => {
    const { dialog, confirm, actions } = open(LISTS);
    const error = 'Not removed from the history: no state directory';
    actions.removeRuns.mockResolvedValueOnce({ ok: false, error });
    confirm.click();
    await vi.waitFor(() => expect(dialog.querySelector('[role="alert"]')?.textContent).toBe(error));
    expect(dialog.isConnected).toBe(true);
    expect(confirm.disabled).toBe(false);
  });

  test('Escape and Cancel close it and remove nothing', () => {
    const first = open(LISTS);
    first.dialog.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
    expect(first.dialog.isConnected).toBe(false);
    const second = open(LISTS);
    /** @type {HTMLElement} */ (second.dialog.querySelector('[data-clear="cancel"]')).click();
    expect(second.dialog.isConnected).toBe(false);
    expect(first.actions.removeRuns).not.toHaveBeenCalled();
    expect(second.actions.removeRuns).not.toHaveBeenCalled();
  });

  test('a session that names no account is told the list is shared', () => {
    const { dialog } = open([...LISTS, { type: 'session', owner: null, ownerKnown: false }]);
    expect(dialog.textContent).toContain('every session that names no account');
  });
});

describe('the foot of the runs list', () => {
  afterEach(() => document.body.replaceChildren());

  function mount() {
    const host = document.createElement('div');
    host.hidden = true;
    document.body.append(host);
    const actions = fakeActions();
    const foot = createHistoryFoot({ host, actions: /** @type {any} */ (actions) });
    const tool = (/** @type {string} */ name) =>
      /** @type {HTMLButtonElement|null} */ (host.querySelector(`[data-tool="${name}"]`));
    return { host, actions, foot, tool };
  }

  test('with stored runs, it offers Clear history; with none, it is hidden', () => {
    const { host, foot, tool } = mount();
    foot.update(at([{ type: 'results', list: [], error: null }]));
    expect(host.hidden).toBe(true);
    foot.update(at(LISTS));
    expect(host.hidden).toBe(false);
    expect(tool('clear')?.textContent).toBe('Clear history…');
    expect(host.textContent).not.toContain('removed');
  });

  test('counts the removed runs; Show lists them, Hide and Put all back follow', () => {
    const { host, foot, tool, actions } = mount();
    const removed = [
      ...LISTS,
      { type: 'hidden/read', ids: [FAILED.run_id, DONE.run_id, 'injector/gone'], version: 0 },
    ];
    const state = at(/** @type {StoreEvent[]} */ (removed));
    // A run that the service no longer lists is not counted.
    expect(removedRuns(state)).toHaveLength(2);
    foot.update(state);
    expect(host.querySelector('[data-part="removed"]')?.textContent).toContain('2 removed');
    expect(tool('show')?.textContent).toBe('Show');
    expect(tool('put-back')).toBeNull();
    tool('show')?.click();
    expect(actions.setShowRemoved).toHaveBeenCalledWith(true);
    foot.update(reduce(state, { type: 'hidden/show', show: true }));
    expect(tool('show')?.textContent).toBe('Hide');
    tool('put-back')?.click();
    expect(actions.putBackRuns).toHaveBeenCalledWith([FAILED.run_id, DONE.run_id, 'injector/gone']);
  });

  test('every run removed: the count and Show stay, Clear history goes', () => {
    const { host, foot, tool } = mount();
    const ids = RESULTS.map((r) => r.run_id);
    foot.update(at([...LISTS, { type: 'hidden/read', ids, version: 0 }]));
    expect(host.hidden).toBe(false);
    expect(host.textContent).toContain('4 removed');
    expect(tool('clear')).toBeNull();
  });

  test('the note of a failed action shows until dismissed', () => {
    const { host, foot, tool, actions } = mount();
    foot.update(at([...LISTS, { type: 'hidden/note', text: 'Not put back in the history: x' }]));
    expect(host.querySelector('[role="alert"]')?.textContent).toContain('Not put back');
    tool('dismiss')?.click();
    expect(actions.noteRuns).toHaveBeenCalledWith(null);
  });

  test('a redraw keeps the focus on the tool it was on', () => {
    const { foot, tool } = mount();
    const state = at([...LISTS, { type: 'hidden/read', ids: [FAILED.run_id], version: 0 }]);
    foot.update(state);
    tool('show')?.focus();
    foot.update(reduce(state, { type: 'hidden/show', show: true }));
    expect(document.activeElement).toBe(tool('show'));
    tool('clear')?.focus();
    foot.update(reduce(state, { type: 'hidden/read', ids: [], version: 0 }));
    expect(document.activeElement).toBe(tool('clear'));
  });

  test('Clear history opens the dialog for the state the foot last drew', () => {
    const { foot, tool } = mount();
    foot.update(at(LISTS));
    tool('clear')?.click();
    const dialog = document.querySelector('dialog[data-dialog="clear"]');
    expect(dialog?.textContent).toContain('All stored runs (4)');
  });
});
