/**
 * Tests for the menu of a stored run (run-menu.js): its items for a plain
 * run, a removed run and a stage with or without an ended run to compare
 * with; the action and the run id each item hands on; Copy run id and
 * Download data; and the gestures that open it on the runs list.
 */

import { afterEach, describe, test, expect, vi } from 'vitest';

import { closeContextMenu } from '/design-system/js/context-menu.js';

import { envDetails, runningJob, storedConfig } from './_fixtures.mjs';
import { NO_CONFIG_WHY } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/outcome-inspector.js';
import { CHANGE_BUSY } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/run-actions.js';
import {
  COMPARE_LABEL,
  fileName,
  runMenuItems,
  saveFile,
  stageRun,
  wireRunMenu,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/run-menu.js';
import { createRunsList } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/runs-list.js';
import {
  initialState,
  reduce,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/store.js';

/**
 * @typedef {import('../../../src/osprey/interfaces/optimizer_web/panels/optimizer/store.js').StoreEvent} StoreEvent
 * @typedef {import('/design-system/js/context-menu.js').MenuItem} MenuItem
 */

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

const A = listed('2026-11-16_14-12-00');
const B = listed('2026-11-15_10-00-00');
const OTHER = listed('2026-11-14_09-00-00', { objective_name: 'loss' });

/** A stored run's details (`HistoricalRunDetails`). */
const details = (config = storedConfig({ objective_direction: 'MAXIMIZE' })) => ({
  timestamp: 'x',
  config,
  best_point: {},
  initial_point: { phase_a: 0, sol_b: 3, charge: 0.8 },
  data_records: [{ phase_a: 1, sol_b: 3, charge: 2 }],
});

/** @type {StoreEvent[]} */
const LISTS = [
  { type: 'poll/job', job: null, at: 0 },
  { type: 'env/loaded', name: 'injector', details: envDetails(), presets: {}, error: null },
  { type: 'results', list: [A, B, OTHER], error: null },
];

/** The stored run A on the stage, read. */
/** @type {StoreEvent[]} */
const A_ON_STAGE = [
  ...LISTS,
  { type: 'select', selection: { kind: 'run', runId: A.run_id } },
  { type: 'past/loaded', runId: A.run_id, details: details(), job: null, error: null },
];

/** @param {StoreEvent[]} events */
const at = (events) => events.reduce(reduce, initialState());

function fakeActions() {
  /** @type {(runIds: string[]) => Promise<{ ok: boolean, error: string|null }>} */
  const change = async () => ({ ok: true, error: null });
  /** @type {(runId: string) => Promise<{ details: any, error: string|null }>} */
  const read = async () => ({ details: { config: { a: 1 } }, error: null });
  /** @type {(...ids: string[]) => Promise<void>} */
  const done = async () => {};
  return {
    select: vi.fn(),
    runAgainFrom: vi.fn(done),
    compareWith: vi.fn(done),
    removeRuns: vi.fn(change),
    putBackRuns: vi.fn(change),
    readRun: vi.fn(read),
    noteRuns: vi.fn(),
  };
}

/**
 * The items of the menu of `runId` for the state after `events`.
 *
 * @param {StoreEvent[]} events
 * @param {string} runId
 */
function menuOf(events, runId) {
  const actions = fakeActions();
  const open = vi.fn();
  const copy = vi.fn(async () => true);
  const save = vi.fn();
  const items = runMenuItems(at(events), runId, {
    actions: /** @type {any} */ (actions),
    open,
    copy,
    save,
  });
  /** @param {string} label @returns {MenuItem} */
  const item = (label) => {
    const found = items.find((i) => i.label === label);
    if (!found) throw new Error(`no item ${label}`);
    return found;
  };
  const labels = items.map((i) => (i.divider ? '—' : i.label));
  return { items, item, labels, actions, open, copy, save };
}

/** Let pending promises settle. */
const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

describe('the items', () => {
  test('a plain stored run, with no ended run on the stage: no comparison', () => {
    const { labels, item } = menuOf(LISTS, A.run_id);
    expect(labels).toEqual([
      'Open',
      'Run again',
      'Copy run id',
      'Download data',
      '—',
      'Remove from history',
    ]);
    expect(item('Run again').disabled).toBeFalsy();
    expect(item('Remove from history').disabled).toBeFalsy();
    expect(item('Remove from history').tip).toContain('stays on the optimizer service');
  });

  test('a removed run, shown again: Put back in history in place of Remove', () => {
    const { labels, item } = menuOf(
      [...LISTS, { type: 'hidden/read', ids: [A.run_id], version: 0 }],
      A.run_id
    );
    expect(labels.at(-1)).toBe('Put back in history');
    expect(labels).not.toContain('Remove from history');
    for (const label of ['Open', 'Copy run id', 'Download data', 'Put back in history']) {
      expect(item(label).disabled).toBeFalsy();
    }
  });

  test('while a change to the history is under way, Remove and Put back wait, and say why', () => {
    const { item } = menuOf([...LISTS, { type: 'hidden/sent' }], A.run_id);
    expect(item('Remove from history')).toMatchObject({ disabled: true, tip: CHANGE_BUSY });
  });

  test('Run again is held, with the reason, for a run read without its settings', () => {
    const { item } = menuOf(
      [
        ...LISTS,
        {
          type: 'past/loaded',
          runId: B.run_id,
          details: details(/** @type {any} */ (null)),
          job: null,
          error: null,
        },
      ],
      B.run_id
    );
    expect(item('Run again')).toMatchObject({ disabled: true, tip: NO_CONFIG_WHY });
  });

  test('the stage shows an ended stored run: Compare is enabled for a run it can be compared with', () => {
    const { item, labels, actions } = menuOf(A_ON_STAGE, B.run_id);
    expect(labels.indexOf(COMPARE_LABEL)).toBe(2);
    const compare = item(COMPARE_LABEL);
    expect(compare.disabled).toBeFalsy();
    compare.run?.();
    expect(actions.compareWith).toHaveBeenCalledWith(`run:${A.run_id}`, B.run_id);
  });

  test('Compare is held, with a reason, for the run on the stage, another objective, a removed run', () => {
    expect(menuOf(A_ON_STAGE, A.run_id).item(COMPARE_LABEL)).toMatchObject({
      disabled: true,
      tip: 'This run is on the stage.',
    });
    const other = menuOf(A_ON_STAGE, OTHER.run_id).item(COMPARE_LABEL);
    expect(other.disabled).toBe(true);
    expect(other.tip).toContain('same objective');
    const removed = menuOf(
      [...A_ON_STAGE, { type: 'hidden/read', ids: [B.run_id], version: 0 }],
      B.run_id
    ).item(COMPARE_LABEL);
    expect(removed.disabled).toBe(true);
    expect(removed.tip).toContain('Put it back');
  });

  test('Compare is held for a run of an earlier environment of the same name', () => {
    const earlier = { ...B, environment_id: 'ab12' };
    const { item } = menuOf(
      [...A_ON_STAGE, { type: 'results', list: [A, earlier], error: null }],
      B.run_id
    );
    expect(item(COMPARE_LABEL)).toMatchObject({
      disabled: true,
      tip: 'It does not seek the same objective in the same environment.',
    });
  });

  test('Compare is held while the environment of the run on the stage is not known', () => {
    const job = { job_id: 'j7', status: 'completed', data: [{ phase_a: 1, sol_b: 3, charge: 2 }] };
    const { item } = menuOf([...LISTS, { type: 'poll/job', job, at: 0 }], B.run_id);
    expect(item(COMPARE_LABEL)).toMatchObject({
      disabled: true,
      tip: 'The environment of the run on the stage is not known.',
    });
  });

  test('a run on the stage that is still being read holds Compare', () => {
    const reading = [...LISTS, { type: 'select', selection: { kind: 'run', runId: A.run_id } }];
    expect(
      menuOf(/** @type {StoreEvent[]} */ (reading), B.run_id).item(COMPARE_LABEL)
    ).toMatchObject({ disabled: true, tip: 'The run on the stage is still being read.' });
  });

  test('an ended job of now on the stage: Compare draws the run behind it, by its key', () => {
    const job = runningJob({ job_id: 'jdone', status: 'completed' });
    const config = storedConfig({ objective_direction: 'MAXIMIZE' });
    const { item, actions } = menuOf(
      [
        ...LISTS,
        { type: 'poll/job', job, at: 1 },
        { type: 'poll/config', jobId: 'jdone', revision: 'r1', config },
      ],
      B.run_id
    );
    item(COMPARE_LABEL).run?.();
    expect(actions.compareWith).toHaveBeenCalledWith('job:jdone', B.run_id);
  });

  test('no Compare while the stage shows a run under way, a draft or the table of stored runs', () => {
    const running = runningJob({ job_id: 'jrun' });
    for (const events of [
      [...LISTS, { type: 'poll/job', job: running, at: 1 }],
      [...LISTS, { type: 'select', selection: { kind: 'history' } }],
    ]) {
      const state = at(/** @type {StoreEvent[]} */ (events));
      expect(stageRun(state)).toBeNull();
      expect(menuOf(/** @type {StoreEvent[]} */ (events), B.run_id).labels).not.toContain(
        COMPARE_LABEL
      );
    }
  });
});

describe('what each item does', () => {
  test('Open, Run again, Remove from history and Put back hand on the run id', () => {
    const { item, open, actions } = menuOf(LISTS, A.run_id);
    item('Open').run?.();
    expect(open).toHaveBeenCalledTimes(1);
    item('Run again').run?.();
    expect(actions.runAgainFrom).toHaveBeenCalledWith(A.run_id);
    item('Remove from history').run?.();
    expect(actions.removeRuns).toHaveBeenCalledWith([A.run_id]);
    const removed = menuOf(
      [...LISTS, { type: 'hidden/read', ids: [A.run_id], version: 0 }],
      A.run_id
    );
    removed.item('Put back in history').run?.();
    expect(removed.actions.putBackRuns).toHaveBeenCalledWith([A.run_id]);
  });

  test('Copy run id copies the id; a clipboard that refuses says so, with the id', async () => {
    const { item, copy, actions } = menuOf(LISTS, A.run_id);
    item('Copy run id').run?.();
    await flush();
    expect(copy).toHaveBeenCalledWith(A.run_id);
    expect(actions.noteRuns).not.toHaveBeenCalled();
    copy.mockResolvedValueOnce(false);
    item('Copy run id').run?.();
    await flush();
    expect(actions.noteRuns).toHaveBeenCalledWith(expect.stringContaining(A.run_id));
  });

  test('Download data saves the details the service answered as <environment>_<timestamp>.json', async () => {
    const { item, save, actions } = menuOf(LISTS, A.run_id);
    item('Download data').run?.();
    await flush();
    expect(actions.readRun).toHaveBeenCalledWith(A.run_id);
    expect(save).toHaveBeenCalledWith('injector_2026-11-16_14-12-00.json', expect.any(String));
    expect(JSON.parse(save.mock.calls[0][1])).toEqual({ config: { a: 1 } });
  });

  test('Download data of a run that cannot be read saves nothing and says why', async () => {
    const { item, save, actions } = menuOf(LISTS, A.run_id);
    actions.readRun.mockResolvedValueOnce({ details: null, error: 'no such run' });
    item('Download data').run?.();
    await flush();
    expect(save).not.toHaveBeenCalled();
    expect(actions.noteRuns).toHaveBeenCalledWith(expect.stringContaining('no such run'));
  });

  test('the file name and the save through a Blob URL and a link', () => {
    expect(fileName('va orbit/2026-11-16_21-15-04')).toBe('va orbit_2026-11-16_21-15-04.json');
    const created = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:run');
    const revoked = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
    vi.useFakeTimers();
    /** @type {HTMLAnchorElement[]} */
    const clicked = [];
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(
      /** @this {HTMLAnchorElement} */
      function () {
        clicked.push(this);
      }
    );
    try {
      saveFile('injector_x.json', '{"a":1}');
      expect(created).toHaveBeenCalledTimes(1);
      expect(clicked).toHaveLength(1);
      expect(clicked[0].download).toBe('injector_x.json');
      expect(clicked[0].getAttribute('href')).toBe('blob:run');
      expect(clicked[0].isConnected).toBe(false);
      vi.runAllTimers();
      expect(revoked).toHaveBeenCalledWith('blob:run');
    } finally {
      vi.useRealTimers();
      click.mockRestore();
      created.mockRestore();
      revoked.mockRestore();
    }
  });
});

describe('opening the menu on the runs list', () => {
  afterEach(() => closeContextMenu());

  function mount() {
    const host = document.createElement('div');
    document.body.replaceChildren(host);
    const actions = fakeActions();
    const list = createRunsList({ host, actions: /** @type {any} */ (actions), now: () => 0 });
    const state = at(LISTS);
    list.update(state);
    const open = vi.fn();
    wireRunMenu({ host, actions: /** @type {any} */ (actions), state: () => state, open });
    const row = /** @type {HTMLElement} */ (host.querySelector(`[data-row="run:${A.run_id}"]`));
    const menu = () => document.querySelector('.osprey-context-menu');
    return { host, actions, open, row, menu };
  }

  test('a right click on a stored run opens its menu; Open does what the row does', () => {
    const { row, menu, open } = mount();
    const event = new MouseEvent('contextmenu', { bubbles: true, cancelable: true, button: 2 });
    row.dispatchEvent(event);
    expect(event.defaultPrevented).toBe(true);
    expect(menu()?.getAttribute('aria-label')).toBe('Actions for this run');
    /** @type {HTMLElement} */ (
      document.querySelector('.osprey-context-menu [role="menuitem"]')
    ).click();
    expect(open).toHaveBeenCalledWith(A.run_id);
  });

  test('Shift with a right click keeps the browser menu', () => {
    const { row, menu } = mount();
    const event = new MouseEvent('contextmenu', {
      bubbles: true,
      cancelable: true,
      button: 2,
      shiftKey: true,
    });
    row.dispatchEvent(event);
    expect(event.defaultPrevented).toBe(false);
    expect(menu()).toBeNull();
  });

  test('the menu key and Shift+F10 on a focused row open the menu', () => {
    const { row, menu } = mount();
    for (const init of [{ key: 'ContextMenu' }, { key: 'F10', shiftKey: true }]) {
      closeContextMenu();
      const key = new KeyboardEvent('keydown', { ...init, bubbles: true, cancelable: true });
      row.dispatchEvent(key);
      expect(key.defaultPrevented).toBe(true);
      expect(menu()).not.toBeNull();
    }
  });

  test('the more button beside the row opens the same menu and does not select the run', () => {
    const { row, menu, actions } = mount();
    const more = /** @type {HTMLButtonElement} */ (
      row.parentElement?.querySelector('.opt-run-more')
    );
    expect(more.parentElement?.contains(row)).toBe(true);
    expect(row.contains(more)).toBe(false);
    more.click();
    expect(menu()).not.toBeNull();
    expect(more.getAttribute('aria-expanded')).toBe('true');
    expect(actions.select).not.toHaveBeenCalled();
    // A second press closes it.
    more.click();
    expect(menu()).toBeNull();
  });

  test('a job of now has no menu: its right click is left to the browser', () => {
    const host = document.createElement('div');
    document.body.replaceChildren(host);
    const actions = fakeActions();
    const list = createRunsList({ host, actions: /** @type {any} */ (actions), now: () => 0 });
    const state = at([...LISTS, { type: 'poll/job', job: runningJob({ job_id: 'j1' }), at: 1 }]);
    list.update(state);
    wireRunMenu({ host, actions: /** @type {any} */ (actions), state: () => state });
    const event = new MouseEvent('contextmenu', { bubbles: true, cancelable: true, button: 2 });
    /** @type {HTMLElement} */ (host.querySelector('[data-row="job:j1"]')).dispatchEvent(event);
    expect(event.defaultPrevented).toBe(false);
    expect(host.querySelector('[data-row="job:j1"] .opt-run-more')).toBeNull();
  });
});
