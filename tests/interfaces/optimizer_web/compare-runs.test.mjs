/**
 * Tests for the comparison of two runs (compare-runs.js, and its parts in
 * objective-chart.js, store.js and actions.js): which runs the Objective view
 * of an ended run offers, the chart with the second run behind the first on
 * one y-range, the sentence under it, removing it, the state of its read, and
 * that only the newest pick's answer lands.
 */

import { describe, test, expect, vi } from 'vitest';

import { envDetails, runningJob, storedConfig } from './_fixtures.mjs';
import { createActions } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/actions.js';
import {
  NONE_TO_COMPARE,
  compareCandidates,
  compareVerdict,
  runName,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/compare-runs.js';
import {
  chartModel,
  mountObjectiveChart,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/objective-chart.js';
import { mountOutcomeView } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/outcome-view.js';
import { dayLabel } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/runs-list.js';
import {
  createStore,
  deriveScreen,
  initialState,
  reduce,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/store.js';

/**
 * @typedef {import('../../../src/osprey/interfaces/optimizer_web/panels/optimizer/store.js').StoreEvent} StoreEvent
 * @typedef {import('../../../src/osprey/interfaces/optimizer_web/panels/optimizer/view-host.js').ViewContext} ViewContext
 */

/** Noon, 17 Nov 2026, local time. */
const NOW = new Date(2026, 10, 17, 12, 0, 0).getTime();

/**
 * A `GET results` entry of the injector.
 *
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

/** The stored run on screen: charge 1, 2.5, 2, maximised. */
const SHOWN = listed('2026-11-16_14-12-00');
const OLDER = listed('2026-11-15_10-00-00');
const NEWER = listed('2026-11-17_09-15-00');
const KEY = `run:${SHOWN.run_id}`;

/**
 * A stored run's details (`HistoricalRunDetails`).
 *
 * @param {Record<string, unknown>[]} records
 * @param {string} [direction]
 */
const details = (records, direction = 'MAXIMIZE') => ({
  timestamp: 'x',
  config: storedConfig({ objective_direction: direction }),
  best_point: {},
  initial_point: { phase_a: 0, sol_b: 3, charge: 0.8 },
  data_records: records,
});

/** The run compared with: four evaluations, best 3 at the second. */
const OTHER_RECORDS = [
  { phase_a: 1, sol_b: 3, charge: 0.5 },
  { phase_a: 2, sol_b: 3, charge: 3 },
  { phase_a: 3, sol_b: 3, charge: 1 },
  { phase_a: 4, sol_b: 3, charge: 2 },
];

/**
 * The events of the stored run SHOWN on screen, with `results` listed.
 *
 * @param {any[]} results
 * @returns {StoreEvent[]}
 */
const onScreen = (results) => [
  { type: 'poll/job', job: null, at: 0 },
  { type: 'results', list: results, error: null },
  { type: 'env/loaded', name: 'injector', details: envDetails(), presets: {}, error: null },
  { type: 'select', selection: { kind: 'run', runId: SHOWN.run_id } },
  {
    type: 'past/loaded',
    runId: SHOWN.run_id,
    details: details(runningJob().data),
    job: null,
    error: null,
  },
];

/** @param {StoreEvent[]} events */
const run = (events) => events.reduce(reduce, initialState());

function context() {
  const stage = document.createElement('section');
  document.body.append(stage);
  const actions = {
    compareWith: vi.fn(async () => {}),
    stopComparing: vi.fn(),
    loadKnobHistory: vi.fn(async () => {}),
    loadEnvironment: vi.fn(async () => {}),
    loadResult: vi.fn(async () => {}),
    runAgain: vi.fn(),
    select: vi.fn(),
  };
  /** @type {ViewContext} */
  const ctx = {
    stage,
    inspector: document.createElement('aside'),
    actions: /** @type {any} */ (actions),
    shell: /** @type {any} */ ({
      setPrimary: vi.fn(),
      fillInspector: vi.fn(),
      setDrawer: vi.fn(),
      setDrawerTop: vi.fn(),
    }),
  };
  const view = mountOutcomeView(ctx);
  /** @param {StoreEvent[]} events */
  const show = (events) => {
    const state = run(events);
    view.update(state, deriveScreen(state));
    return state;
  };
  /** @param {string} sel */
  const q = (sel) => /** @type {HTMLElement|null} */ (stage.querySelector(sel));
  const select = () => /** @type {HTMLSelectElement} */ (q('[data-part="compare"] select'));
  return { stage, actions, show, q, select };
}

describe('the runs offered for a comparison', () => {
  const others = [
    OLDER,
    NEWER,
    listed('2026-11-14_17-44-10', { objective_name: 'loss' }),
    listed('2026-11-15_08-00-00', { run_id: 'linac/2026-11-15_08-00-00', environment: 'linac' }),
    listed('2026-11-17_11-00-00', { job_id: 'job-open' }),
    listed('2026-11-13_08-00-00', { job_id: 'job-running' }),
    listed('2026-11-12_08-00-00', { job_id: 'job-min' }),
    listed('2026-11-11_08-00-00', { job_id: null }),
  ];
  const state = run([
    ...onScreen([SHOWN, ...others]),
    { type: 'jobs', list: [{ job_id: 'job-open', status: 'running' }], error: null },
    {
      type: 'past/loaded',
      runId: 'injector/2026-11-13_08-00-00',
      details: null,
      job: { job_id: 'job-running', status: 'paused' },
      error: null,
    },
    {
      type: 'past/loaded',
      runId: 'injector/2026-11-12_08-00-00',
      details: details(OTHER_RECORDS, 'MINIMIZE'),
      job: null,
      error: null,
    },
  ]);
  const shown = {
    runId: SHOWN.run_id,
    jobId: SHOWN.job_id,
    environmentId: 'injector',
    objective: 'charge',
    direction: 'MAXIMIZE',
  };

  test('the ended runs of the same environment and objective, newest first, without the run itself', () => {
    expect(compareCandidates(state, shown).map((r) => r.run_id)).toEqual([
      NEWER.run_id,
      OLDER.run_id,
      'injector/2026-11-11_08-00-00',
    ]);
  });

  test('a new environment under a used name is offered no run of the old one', () => {
    const mine = listed('2026-11-17_09-15-00', { environment_id: 'new1' });
    const twin = listed('2026-11-15_10-00-00', { environment_id: 'new1' });
    const earlier = listed('2026-11-14_10-00-00', { environment_id: 'old1' });
    const unmarked = listed('2026-11-13_10-00-00', { environment_id: null });
    const all = run(onScreen([mine, twin, earlier, unmarked]));
    /** @param {string} environmentId */
    const offered = (environmentId) =>
      compareCandidates(all, { ...shown, runId: null, jobId: mine.job_id, environmentId }).map(
        (r) => r.run_id
      );
    expect(offered('new1')).toEqual([twin.run_id]);
    // A run that recorded no id belongs to the file or plugin of its name.
    expect(offered('injector')).toEqual([unmarked.run_id]);
  });

  test('a run still open, or read as going the other way, is not offered', () => {
    const ids = compareCandidates(state, shown).map((r) => r.run_id);
    expect(ids).not.toContain('injector/2026-11-17_11-00-00');
    expect(ids).not.toContain('injector/2026-11-13_08-00-00');
    expect(ids).not.toContain('injector/2026-11-12_08-00-00');
  });

  test('an ended job of now leaves out its own stored run', () => {
    expect(
      compareCandidates(state, { ...shown, runId: null, jobId: NEWER.job_id }).map((r) => r.run_id)
    ).not.toContain(NEWER.run_id);
  });

  test('a run removed from the history is not offered, also while the removed runs are shown', () => {
    for (const show of [false, true]) {
      const hidden = /** @type {StoreEvent[]} */ ([
        { type: 'hidden/read', ids: [OLDER.run_id], version: 0 },
        { type: 'hidden/show', show },
      ]).reduce(reduce, state);
      const ids = compareCandidates(hidden, shown).map((r) => r.run_id);
      expect(ids).not.toContain(OLDER.run_id);
      expect(ids).toContain(NEWER.run_id);
    }
  });

  test('each run is named as the runs list names it: its day heading and its start', () => {
    expect(runName(NEWER, NOW)).toBe('Today 09:15');
    expect(runName(SHOWN, NOW)).toBe('Yesterday 14:12');
    expect(runName(OLDER, NOW)).toBe(`${dayLabel('2026-11-15', NOW)} 10:00`);
    expect(runName({ timestamp: 'legacy' }, NOW)).toBe('legacy');
  });
});

describe('the sentence under a comparison', () => {
  test('minimise: a lower best is better', () => {
    expect(
      compareVerdict({ best: 0.118, done: 15 }, { best: 0.142, done: 20 }, 'MINIMIZE', 'mm')
    ).toBe(
      'Best 0.118\u00a0mm after 15 evaluations; the other run reached 0.142\u00a0mm after 20. ' +
        'This run did better by 0.024\u00a0mm (lower is better).'
    );
  });

  test('maximise: a lower best is worse', () => {
    expect(compareVerdict({ best: 2.5, done: 3 }, { best: 3, done: 4 }, 'MAXIMIZE', '')).toBe(
      'Best 2.5 after 3 evaluations; the other run reached 3 after 4. ' +
        'This run did worse by 0.5 (higher is better).'
    );
    expect(compareVerdict({ best: 3, done: 1 }, { best: 2.5, done: 4 }, 'MAXIMIZE', '')).toBe(
      'Best 3 after 1 evaluation; the other run reached 2.5 after 4. ' +
        'This run did better by 0.5 (higher is better).'
    );
  });

  test('the same best, or no direction or no best, makes no better or worse claim', () => {
    const same = compareVerdict({ best: 2, done: 3 }, { best: 2, done: 5 }, 'MAXIMIZE', '');
    expect(same).toContain('Both runs reached the same best.');
    const none = compareVerdict({ best: 2, done: 3 }, { best: 1, done: 5 }, null, '');
    expect(none).toBe('Best 2 after 3 evaluations; the other run reached 1 after 5.');
    const empty = compareVerdict({ best: 2, done: 3 }, { best: null, done: 5 }, 'MAXIMIZE', '');
    expect(empty).toBe('Best 2 after 3 evaluations; the other run has none after 5.');
    expect(`${same}${none}${empty}`).not.toMatch(/better|worse/);
  });
});

describe('the chart of two runs', () => {
  const input = { records: runningJob().data, objective: 'charge', direction: 'MAXIMIZE' };
  const other = { records: OTHER_RECORDS, name: 'Today 09:15' };

  test('one y-range covers both runs; x runs to the longer; the own range stays', () => {
    const alone = chartModel(input);
    const both = chartModel(input, other);
    expect(alone.hi).toBeLessThan(3);
    expect(both.lo).toBeLessThan(0.5);
    expect(both.hi).toBeGreaterThan(3);
    expect(both.xMax).toBe(4);
    expect(both.own).toBe(3);
    expect(both.other?.best).toEqual({ index: 1, value: 3 });
  });

  test('draws the second run behind the first, names each point by its run, and takes it off again', () => {
    const host = document.createElement('div');
    document.body.append(host);
    const chart = mountObjectiveChart(host);
    const svg = /** @type {SVGElement} */ (host.querySelector('svg'));
    chart.update({ ...input, label: 'Charge' });
    chart.overlay(other);
    expect(svg.querySelectorAll('.opt-ch-pt')).toHaveLength(3);
    expect(svg.querySelectorAll('.opt-ch-other-pt')).toHaveLength(4);
    expect(svg.querySelector('.opt-ch-other-line')?.getAttribute('display')).not.toBe('none');
    // Behind this run: its marks come before this run's best line.
    const order = Array.from(svg.children);
    const line = /** @type {Element} */ (svg.querySelector('.opt-ch-bestline'));
    expect(
      order.indexOf(/** @type {Element} */ (svg.querySelector('.opt-ch-other-line')))
    ).toBeLessThan(order.indexOf(line));
    const tips = (/** @type {string} */ layer) =>
      Array.from(svg.querySelectorAll(`[data-layer="${layer}"] .opt-ch-hit`)).map((n) =>
        n.getAttribute('data-tip')
      );
    expect(tips('hits')[0]).toBe('Evaluation 1 · this run');
    expect(tips('other-hits')).toEqual([
      'Evaluation 1 · Today 09:15',
      'Evaluation 2 · Today 09:15',
      'Evaluation 3 · Today 09:15',
      'Evaluation 4 · Today 09:15',
    ]);
    expect(svg.getAttribute('aria-label')).toContain(
      'compared with Today 09:15: 4 evaluations, best so far 3 at evaluation 2'
    );
    chart.overlay(null);
    expect(svg.querySelectorAll('.opt-ch-other-pt')).toHaveLength(0);
    expect(svg.querySelector('.opt-ch-other-line')?.getAttribute('display')).toBe('none');
    expect(tips('hits')[0]).toBe('Evaluation 1');
    expect(svg.getAttribute('aria-label')).not.toContain('compared with');
    chart.destroy();
  });
});

describe('a comparison in the Objective view of an ended run', () => {
  const results = [SHOWN, OLDER, NEWER];
  const picked = /** @type {StoreEvent} */ ({
    type: 'compare/pick',
    for: KEY,
    runId: OLDER.run_id,
  });
  /** @param {any} detailsOrNull @param {string|null} [error] @returns {StoreEvent} */
  const loaded = (detailsOrNull, error = null) => ({
    type: 'compare/loaded',
    runId: OLDER.run_id,
    details: detailsOrNull,
    error,
  });

  test('offers the other runs by name and asks for the one picked, for the run on screen', () => {
    const c = context();
    c.show(onScreen(results));
    const options = Array.from(c.select().options).map((o) => [o.value, o.text]);
    expect(options).toEqual([
      ['', 'Compare with…'],
      [NEWER.run_id, runName(NEWER, Date.now())],
      [OLDER.run_id, runName(OLDER, Date.now())],
    ]);
    expect(c.select().disabled).toBe(false);
    expect(/** @type {HTMLElement} */ (c.q('[data-compare="remove"]')).hidden).toBe(true);
    c.select().value = OLDER.run_id;
    c.select().dispatchEvent(new Event('change'));
    expect(c.actions.compareWith).toHaveBeenCalledWith(KEY, OLDER.run_id);
  });

  test('with no other run of this objective the control is held and says why', () => {
    const c = context();
    c.show(onScreen([SHOWN, listed('2026-11-14_17-44-10', { objective_name: 'loss' })]));
    expect(c.select().disabled).toBe(true);
    expect(Array.from(c.select().options).map((o) => o.text)).toEqual([NONE_TO_COMPARE]);
    expect(c.select().title).toBe(NONE_TO_COMPARE);
  });

  test('draws the run picked behind this one, with a key naming both and the sentence', () => {
    const c = context();
    c.show([...onScreen(results), picked, loaded(details(OTHER_RECORDS))]);
    const name = runName(OLDER, Date.now());
    expect(c.stage.querySelectorAll('svg .opt-ch-pt')).toHaveLength(3);
    expect(c.stage.querySelectorAll('svg .opt-ch-other-pt')).toHaveLength(4);
    const key = c.q('[data-part="compare-legend"]')?.textContent || '';
    expect(key).toContain('this run');
    expect(key).toContain(name);
    expect(c.q('.opt-cmp-verdict')?.textContent).toBe(
      'Best 2.5 after 3 evaluations; the other run reached 3 after 4. ' +
        'This run did worse by 0.5 (higher is better).'
    );
    expect(c.select().value).toBe(OLDER.run_id);
    const remove = /** @type {HTMLElement} */ (c.q('[data-compare="remove"]'));
    expect(remove.hidden).toBe(false);
    remove.click();
    expect(c.actions.stopComparing).toHaveBeenCalledTimes(1);
  });

  test('removing the comparison takes the run, the key and the sentence off', () => {
    const c = context();
    c.show([...onScreen(results), picked, loaded(details(OTHER_RECORDS))]);
    c.show([
      ...onScreen(results),
      picked,
      loaded(details(OTHER_RECORDS)),
      { type: 'compare/clear' },
    ]);
    expect(c.stage.querySelectorAll('svg .opt-ch-other-pt')).toHaveLength(0);
    expect(c.stage.querySelectorAll('svg .opt-ch-pt')).toHaveLength(3);
    expect(c.q('[data-part="compare-legend"]')).toBeNull();
    expect(c.q('.opt-cmp-verdict')?.textContent).toBe('');
    expect(c.select().value).toBe('');
    expect(/** @type {HTMLElement} */ (c.q('[data-compare="remove"]')).hidden).toBe(true);
  });

  test('while the other run is read, a loading state shows under the chart', () => {
    const c = context();
    c.show([...onScreen(results), picked]);
    const state = c.q('.opt-cmp-state .osprey-state');
    expect(state?.getAttribute('role')).toBe('status');
    expect(state?.textContent).toContain('Reading the other run');
    expect(c.stage.querySelectorAll('svg .opt-ch-pt')).toHaveLength(3);
  });

  test("a failed read shows a state and leaves this run's chart as it was", () => {
    const c = context();
    c.show(onScreen(results));
    const svg = c.stage.querySelector('svg');
    const label = svg?.getAttribute('aria-label');
    c.show([...onScreen(results), picked, loaded(null, 'request failed (HTTP 500)')]);
    expect(c.stage.querySelector('svg')).toBe(svg);
    expect(svg?.getAttribute('aria-label')).toBe(label);
    expect(c.stage.querySelectorAll('svg .opt-ch-pt')).toHaveLength(3);
    expect(c.stage.querySelectorAll('svg .opt-ch-other-pt')).toHaveLength(0);
    const state = c.q('.opt-cmp-state .osprey-state');
    expect(state?.textContent).toContain('The other run could not be read');
    expect(state?.textContent).toContain('request failed (HTTP 500)');
    expect(c.q('.opt-cmp-verdict')?.textContent).toBe('');
    /** @type {HTMLElement} */ (c.q('.opt-cmp-state .osprey-state button')).click();
    expect(c.actions.compareWith).toHaveBeenCalledWith(KEY, OLDER.run_id);
  });

  test('a run read as going the other way is not drawn', () => {
    const c = context();
    c.show([...onScreen(results), picked, loaded(details(OTHER_RECORDS, 'MINIMIZE'))]);
    expect(c.stage.querySelectorAll('svg .opt-ch-other-pt')).toHaveLength(0);
    expect(c.q('.opt-cmp-state')?.textContent).toContain('not compared');
    expect(c.q('.opt-cmp-verdict')?.textContent).toBe('');
  });

  test('a comparison made on another run is not drawn here', () => {
    const c = context();
    const elsewhere = /** @type {StoreEvent} */ ({ ...picked, for: 'job:another' });
    c.show([...onScreen(results), elsewhere, loaded(details(OTHER_RECORDS))]);
    expect(c.stage.querySelectorAll('svg .opt-ch-other-pt')).toHaveLength(0);
    expect(c.select().value).toBe('');
  });

  test('the comparison goes with the Objective view and comes back with it', () => {
    const c = context();
    c.show([...onScreen(results), picked, loaded(details(OTHER_RECORDS))]);
    /** @type {HTMLElement} */ (c.q('[data-view="evaluations"]')).click();
    expect(c.q('[data-part="compare"]')).toBeNull();
    /** @type {HTMLElement} */ (c.q('[data-view="objective"]')).click();
    expect(c.stage.querySelectorAll('svg .opt-ch-other-pt')).toHaveLength(4);
  });
});

describe('the comparison in the store', () => {
  const base = onScreen([SHOWN, OLDER]);
  const picked = /** @type {StoreEvent} */ ({
    type: 'compare/pick',
    for: KEY,
    runId: OLDER.run_id,
  });

  test('opening another run drops it; the same run again keeps it', () => {
    const same = run([...base, picked, base[3]]);
    expect(same.compare?.runId).toBe(OLDER.run_id);
    const other = run([...base, picked, { type: 'select', selection: { kind: 'present' } }]);
    expect(other.compare).toBeNull();
  });

  test('an answer after the comparison was taken off fills nothing', () => {
    const state = run([
      ...base,
      picked,
      { type: 'compare/clear' },
      { type: 'compare/loaded', runId: OLDER.run_id, details: {}, error: null },
    ]);
    expect(state.compare).toBeNull();
  });
});

describe('the read of the run compared with', () => {
  /** @returns {{ resolve: (v: any) => void, promise: Promise<any> }} */
  const deferred = () => {
    /** @type {(v: any) => void} */
    let resolve = () => {};
    const promise = new Promise((r) => (resolve = r));
    return { resolve, promise };
  };

  function setup() {
    /** @type {Map<string, ReturnType<typeof deferred>>} */
    const reads = new Map();
    const api = {
      result: vi.fn((/** @type {string} */ runId) => {
        const d = deferred();
        reads.set(runId, d);
        return d.promise;
      }),
    };
    const store = createStore();
    const actions = createActions({
      api: /** @type {any} */ (api),
      store,
      refresh: vi.fn(async () => {}),
    });
    /** @param {string} runId @param {any} data */
    const answer = (runId, data) => reads.get(runId)?.resolve({ ok: true, data, error: null });
    return { store, actions, answer };
  }

  test('only the newest pick lands: an older answer that comes late is dropped', async () => {
    const { store, actions, answer } = setup();
    const first = actions.compareWith(KEY, 'injector/a');
    const second = actions.compareWith(KEY, 'injector/b');
    answer('injector/b', { which: 'b' });
    await second;
    answer('injector/a', { which: 'a' });
    await first;
    expect(store.state.compare).toMatchObject({
      runId: 'injector/b',
      loading: false,
      details: { which: 'b' },
    });
  });

  test('a removal or another run opened drops the read in flight', async () => {
    const { store, actions, answer } = setup();
    const removed = actions.compareWith(KEY, 'injector/a');
    actions.stopComparing();
    answer('injector/a', { which: 'a' });
    await removed;
    expect(store.state.compare).toBeNull();
    const left = actions.compareWith(KEY, 'injector/b');
    actions.select({ kind: 'history' });
    answer('injector/b', { which: 'b' });
    await left;
    expect(store.state.compare).toBeNull();
  });
});
