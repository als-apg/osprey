/**
 * Tests for the table of stored runs (history-view.js): the rows it shows
 * under the runs list's filter, newest first, the run a row opens, the runs
 * removed from the history, and the menu of a row.
 */

import { afterEach, describe, test, expect, vi } from 'vitest';

import { closeContextMenu } from '/design-system/js/context-menu.js';

import { envDetails } from './_fixtures.mjs';
import {
  historyRows,
  mountHistoryView,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/history-view.js';
import { inspectorFrame } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/shell.js';
import {
  deriveScreen,
  initialState,
  reduce,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/store.js';

/** @typedef {import('../../../src/osprey/interfaces/optimizer_web/panels/optimizer/store.js').StoreEvent} StoreEvent */

/** @param {string} timestamp @param {Record<string, unknown>} [overrides] */
const stored = (timestamp, overrides = {}) => ({
  run_id: `injector/${timestamp}`,
  environment: 'injector',
  timestamp,
  objective_name: 'charge',
  has_model: false,
  job_id: `job-${timestamp}`,
  ...overrides,
});

const RESULTS = [
  stored('2026-11-15_09-00-00', { objective_name: 'loss' }),
  stored('2026-11-16_14-12-00', { has_model: true }),
  stored('2026-11-16_10-34-00', { environment: 'other', objective_name: 'rms' }),
];

function context() {
  const stage = document.createElement('section');
  const inspector = document.createElement('aside');
  const setPrimary = vi.fn();
  const actions = {
    select: vi.fn(),
    setFilter: vi.fn(),
    newRun: vi.fn(),
    setShowRemoved: vi.fn(),
    putBackRuns: vi.fn(async () => ({ ok: true, error: null })),
    noteRuns: vi.fn(),
  };
  const ctx = /** @type {any} */ ({
    stage,
    inspector,
    actions,
    shell: {
      setPrimary,
      fillInspector: (/** @type {any} */ parts) =>
        inspector.replaceChildren(...inspectorFrame(parts, () => {})),
      setDrawer: vi.fn(),
      setDrawerTop: vi.fn(),
    },
  });
  return { ctx, stage, inspector, setPrimary, actions };
}

/** @param {StoreEvent[]} events */
const at = (events) => {
  /** @type {StoreEvent[]} */
  const all = [{ type: 'select', selection: { kind: 'history' } }, ...events];
  const state = all.reduce(reduce, initialState());
  return { state, screen: deriveScreen(state) };
};

/** @param {StoreEvent[]} events */
function show(events) {
  const c = context();
  const view = mountHistoryView(c.ctx);
  const { state, screen } = at(events);
  view.update(state, screen);
  return { ...c, view, state, screen };
}

/** @param {HTMLElement} stage */
const rowIds = (stage) =>
  Array.from(stage.querySelectorAll('tbody tr')).map(
    (r) => /** @type {HTMLElement} */ (r).dataset.run
  );

describe('the table of stored runs', () => {
  test('lists every stored run, newest first, with the names the panel has read', () => {
    const { stage, screen } = show([
      { type: 'results', list: RESULTS, error: null },
      { type: 'env/loaded', name: 'injector', details: envDetails(), presets: {}, error: null },
    ]);
    expect(screen.id).toBe('history');
    expect(rowIds(stage)).toEqual([
      'injector/2026-11-16_14-12-00',
      'injector/2026-11-16_10-34-00',
      'injector/2026-11-15_09-00-00',
    ]);
    const first = stage.querySelector('tbody tr');
    // The objective's display name, with its identifier second.
    expect(first?.textContent).toContain('Charge');
    expect(first?.textContent).toContain('charge');
  });

  test('a run of an earlier environment shows its recorded names, not those of the new one', () => {
    const environments = [{ id: 'new1', name: 'injector', display_name: 'New injector' }];
    const details = { ...envDetails(), id: 'new1' };
    const { stage } = show([
      {
        type: 'results',
        list: [
          stored('2026-11-16_14-12-00', { environment_id: 'new1' }),
          stored('2026-11-15_09-00-00', { environment_id: 'old1' }),
        ],
        error: null,
      },
      { type: 'environments', list: environments, error: null },
      { type: 'env/loaded', name: 'injector', details, presets: {}, error: null },
    ]);
    const [mine, earlier] = [...stage.querySelectorAll('tbody tr')].map((r) => r.textContent);
    expect(mine).toContain('New injector');
    expect(mine).toContain('Charge');
    expect(earlier).toContain('injector');
    expect(earlier).not.toContain('New injector');
    expect(earlier).not.toContain('Charge');
  });

  test('shows only the runs the runs list filter lets through', () => {
    const { stage } = show([
      { type: 'results', list: RESULTS, error: null },
      { type: 'filter', text: 'rms' },
    ]);
    expect(rowIds(stage)).toEqual(['injector/2026-11-16_10-34-00']);
  });

  test('a filter that matches nothing says so and clears through the shared filter', () => {
    const { stage, actions } = show([
      { type: 'results', list: RESULTS, error: null },
      { type: 'filter', text: 'nothing like this' },
    ]);
    expect(rowIds(stage)).toEqual([]);
    expect(stage.textContent).toContain('No past run matches the filter');
    /** @type {HTMLElement} */ (stage.querySelector('#clear-filter-btn')).click();
    expect(actions.setFilter).toHaveBeenCalledWith('');
  });

  test('a click or Enter on a row opens that run', () => {
    const { stage, actions } = show([{ type: 'results', list: RESULTS, error: null }]);
    const rows = /** @type {HTMLElement[]} */ (Array.from(stage.querySelectorAll('tbody tr')));
    rows[1].click();
    expect(actions.select).toHaveBeenLastCalledWith({
      kind: 'run',
      runId: 'injector/2026-11-16_10-34-00',
    });
    rows[0].dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
    expect(actions.select).toHaveBeenLastCalledWith({
      kind: 'run',
      runId: 'injector/2026-11-16_14-12-00',
    });
    expect(rows[0].tabIndex).toBe(0);
  });

  test('shows no column the stored-run list does not supply', () => {
    const rows = historyRows(at([{ type: 'results', list: RESULTS, error: null }]).state, 0);
    // `removed` is the panel's own: the list of runs this account removed.
    expect(Object.keys(rows[0]).sort()).toEqual(
      [
        'clock',
        'day',
        'environment',
        'job',
        'model',
        'objective',
        'objectiveRaw',
        'removed',
        'runId',
      ].sort()
    );
  });

  test('says when the list is being read, failed, or empty', () => {
    expect(show([]).stage.textContent).toContain('Reading past runs');
    expect(show([{ type: 'results', list: null, error: 'boom' }]).stage.textContent).toContain(
      'boom'
    );
    expect(show([{ type: 'results', list: [], error: null }]).stage.textContent).toContain(
      'No stored run yet'
    );
  });

  test('offers a new run as the primary action, and a poll with nothing new redraws nothing', () => {
    const { stage, setPrimary, actions, view, state, screen } = show([
      { type: 'results', list: RESULTS, error: null },
    ]);
    setPrimary.mock.calls.at(-1)?.[0].onClick();
    expect(actions.newRun).toHaveBeenCalledTimes(1);
    const table = stage.querySelector('table');
    view.update({ ...state }, { ...screen });
    expect(stage.querySelector('table')).toBe(table);
  });
});

describe('the runs removed from the history', () => {
  const REMOVED = RESULTS[1].run_id;
  /** @type {StoreEvent[]} */
  const HIDDEN = [
    { type: 'results', list: RESULTS, error: null },
    { type: 'hidden/read', ids: [REMOVED], version: 0 },
  ];

  test('are left out, and the count says how many runs the table lists', () => {
    const { stage } = show(HIDDEN);
    expect(rowIds(stage)).not.toContain(REMOVED);
    expect(rowIds(stage)).toHaveLength(2);
    expect(stage.querySelector('.opt-hist-head')?.textContent).toContain('2 runs');
    expect(stage.querySelector('[data-part="removed"]')?.textContent).toContain('1 removed');
  });

  test('shown again, they are dimmed and marked in words; Hide and Put all back are offered', () => {
    const { stage, actions } = show([...HIDDEN, { type: 'hidden/show', show: true }]);
    const row = /** @type {HTMLElement} */ (stage.querySelector(`tr[data-run="${REMOVED}"]`));
    expect(row.classList.contains('is-removed')).toBe(true);
    expect(row.textContent).toContain('removed');
    expect(row.getAttribute('aria-label')).toContain('removed from the history');
    /** @type {HTMLElement} */ (stage.querySelector('[data-tool="show"]')).click();
    expect(actions.setShowRemoved).toHaveBeenCalledWith(false);
    /** @type {HTMLElement} */ (stage.querySelector('[data-tool="put-back"]')).click();
    expect(actions.putBackRuns).toHaveBeenCalledWith([REMOVED]);
  });

  test('with every run removed, the table says so and offers to show them', () => {
    const ids = RESULTS.map((r) => r.run_id);
    const { stage, actions } = show([
      { type: 'results', list: RESULTS, error: null },
      { type: 'hidden/read', ids, version: 0 },
    ]);
    expect(stage.textContent).toContain('Every stored run is removed from the history');
    expect(stage.textContent).not.toContain('No stored run yet');
    /** @type {HTMLElement} */ (stage.querySelector('.osprey-state .osprey-btn')).click();
    expect(actions.setShowRemoved).toHaveBeenCalledWith(true);
  });

  test('the note of a failed action shows above the table and can be dismissed', () => {
    const { stage, actions } = show([
      { type: 'results', list: RESULTS, error: null },
      { type: 'hidden/note', text: 'Not removed from the history: no state directory' },
    ]);
    const note = stage.querySelector('[data-note="runs"]');
    expect(note?.getAttribute('role')).toBe('alert');
    expect(note?.textContent).toContain('no state directory');
    /** @type {HTMLElement} */ (
      stage.querySelector('[data-note="runs"] [data-tool="dismiss"]')
    ).click();
    expect(actions.noteRuns).toHaveBeenCalledWith(null);
  });
});

describe('the menu of a row', () => {
  afterEach(() => closeContextMenu());

  /** The labels of the open menu's items. */
  const menuLabels = () =>
    Array.from(document.querySelectorAll('.osprey-context-menu [role="menuitem"]')).map(
      (n) => n.textContent
    );

  test('a right click on a row opens the menu of its run, and keeps the row from opening', () => {
    const { stage, actions } = show([{ type: 'results', list: RESULTS, error: null }]);
    const row = /** @type {HTMLElement} */ (stage.querySelector('tbody tr'));
    const event = new MouseEvent('contextmenu', { bubbles: true, cancelable: true, button: 2 });
    row.dispatchEvent(event);
    expect(event.defaultPrevented).toBe(true);
    expect(document.querySelector('.osprey-context-menu')?.getAttribute('aria-label')).toBe(
      'Actions for this run'
    );
    expect(menuLabels()).toContain('Remove from history');
    expect(actions.select).not.toHaveBeenCalled();
  });

  test("the row's more button opens the menu and does not open the run, by click or by key", () => {
    const { stage, actions } = show([{ type: 'results', list: RESULTS, error: null }]);
    const more = /** @type {HTMLButtonElement} */ (stage.querySelector('tbody tr .opt-run-more'));
    expect(more.getAttribute('aria-label')).toBe('Actions for this run');
    more.click();
    expect(document.querySelector('.osprey-context-menu')).not.toBeNull();
    expect(more.getAttribute('aria-expanded')).toBe('true');
    more.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
    expect(actions.select).not.toHaveBeenCalled();
    // The row keeps its own name: the button is not part of it.
    expect(more.closest('tr')?.getAttribute('aria-label')).not.toContain('Actions');
  });

  test('the menu key on a focused row opens the menu under it', () => {
    const { stage } = show([{ type: 'results', list: RESULTS, error: null }]);
    const row = /** @type {HTMLElement} */ (stage.querySelector('tbody tr'));
    const key = new KeyboardEvent('keydown', {
      key: 'ContextMenu',
      bubbles: true,
      cancelable: true,
    });
    row.dispatchEvent(key);
    expect(key.defaultPrevented).toBe(true);
    expect(menuLabels()[0]).toBe('Open');
  });
});
