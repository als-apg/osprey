/**
 * Behaviour tests for the panel's actions (actions.js): what a call sends to
 * the sidecar and what the store learns from the answer.
 */

import { test, expect, vi } from 'vitest';

import { storedConfig } from './_fixtures.mjs';
import { createActions } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/actions.js';
import { createApi } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/api-client.js';
import { createStore } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/store.js';

/**
 * Actions on a fresh store over a sidecar whose stored draft j1 has
 * `revision` and whose write answers wait for `hold`.
 *
 * @param {{ revision?: string, hold?: Promise<void> }} [options]
 */
function setup({ revision = 'rev-after-save', hold = Promise.resolve() } = {}) {
  /** @type {{ method: string, url: string, body: any }[]} */
  const calls = [];
  /** @type {typeof fetch} */
  const fetchImpl = async (input, init) => {
    const method = init?.method || 'GET';
    const url = String(input);
    calls.push({ method, url, body: init?.body ? JSON.parse(String(init.body)) : null });
    if (method !== 'GET') {
      await hold;
      return new Response(JSON.stringify({ job_id: 'j1', status: 'created' }), { status: 200 });
    }
    return new Response(JSON.stringify(storedConfig({ n_iterations: 50 })), {
      status: 200,
      headers: { 'X-Config-Revision': revision },
    });
  };
  const store = createStore();
  const actions = createActions({
    api: createApi({ prefix: '', fetchImpl }),
    store,
    refresh: vi.fn(async () => {}),
  });
  const writes = () => calls.filter((c) => c.method !== 'GET');
  return { store, actions, calls, writes };
}

test('run again makes a draft from a stored run, with only fields the service accepts', async () => {
  const { store, actions, writes } = setup();
  // A stored run's config carries the initial point the service added to it.
  const stored = /** @type {any} */ ({ ...storedConfig(), snapshots: { initial: { phase_a: 0 } } });
  await actions.runAgain(stored);
  expect(writes().map((w) => [w.method, w.url])).toEqual([['POST', '/relay/optimizations']]);
  expect(Object.keys(writes()[0].body)).not.toContain('snapshots');
  // No set-up opens: the draft is read back for its review.
  expect(store.state.setup).toBeNull();
  expect(store.state.approval).toMatchObject({ jobId: 'j1', revision: 'rev-after-save' });
  expect(store.state.saveNote).toMatchObject({ jobId: 'j1' });
  await actions.runAgain(null);
  expect(writes()).toHaveLength(1);
});

test('a second run again while one is in flight sends nothing', async () => {
  /** @type {() => void} */
  let release = () => {};
  const hold = new Promise((resolve) => (release = () => resolve(undefined)));
  const { actions, writes } = setup({ hold });
  const first = actions.runAgain(storedConfig());
  await actions.runAgain(storedConfig());
  release();
  await first;
  expect(writes()).toHaveLength(1);
});

test('a run again the service refuses opens the set-up seeded with the config, holding each reason', async () => {
  const detail = [{ loc: ['body', 'n_iterations'], msg: 'Input should be greater than 0' }];
  /** @type {typeof fetch} */
  const fetchImpl = async () => new Response(JSON.stringify({ detail }), { status: 422 });
  const store = createStore();
  const actions = createActions({
    api: createApi({ prefix: '', fetchImpl }),
    store,
    refresh: vi.fn(async () => {}),
  });
  await actions.runAgain(storedConfig({ control_target: 'standin' }));
  expect(store.state.setup).toMatchObject({
    jobId: null,
    target: 'standin',
    issues: ['n_iterations: Input should be greater than 0'],
  });
  expect(store.state.setup?.from?.control_target).toBe('standin');
});

test('setting a run up again from a stored config opens a seeded set-up and writes nothing', () => {
  const { store, actions, writes } = setup();
  const stored = /** @type {any} */ ({ ...storedConfig(), snapshots: { initial: { phase_a: 0 } } });
  actions.setUpFrom(stored);
  expect(store.state.setup).toMatchObject({ jobId: null, environment: 'injector' });
  const from = /** @type {Record<string, unknown>} */ (store.state.setup?.from ?? {});
  expect(from.environment_name).toBe('injector');
  expect('snapshots' in from).toBe(false);
  expect(writes()).toHaveLength(0);
});

test('a second save while one is in flight sends nothing', async () => {
  /** @type {() => void} */
  let release = () => {};
  const hold = new Promise((resolve) => (release = () => resolve(undefined)));
  const { actions, writes } = setup({ hold });
  actions.newRun();
  const first = actions.saveDraft(storedConfig(), 'create');
  expect(await actions.saveDraft(storedConfig(), 'create')).toBe(false);
  release();
  expect(await first).toBe(true);
  expect(writes()).toHaveLength(1);
});

test('after an update the store holds the revision the service stored, before the next poll', async () => {
  const { store, actions } = setup({ revision: 'rev-after-save' });
  store.dispatch({ type: 'poll/job', job: { job_id: 'j1', status: 'created' }, at: 0 });
  store.dispatch({
    type: 'poll/config',
    jobId: 'j1',
    revision: 'rev-before',
    config: storedConfig(),
  });
  actions.editDraft();
  expect(await actions.saveDraft(storedConfig({ n_iterations: 50 }), 'update')).toBe(true);
  expect(store.state.approval).toMatchObject({ jobId: 'j1', revision: 'rev-after-save' });
  // The operator's own change must be looked at again before Start.
  expect(store.state.approval.needsReview).toBe(true);
});

/**
 * Actions over a sidecar that answers each GET path from `answers` (a
 * status and a body; each path answers the next of its list, then the last).
 *
 * @param {Record<string, [number, unknown][]>} answers
 * @param {() => number} [now]  the clock the actions read
 */
function routed(answers, now) {
  /** @type {string[]} */
  const reads = [];
  /** @type {typeof fetch} */
  const fetchImpl = async (input) => {
    const path = String(input).replace(/^\//, '').split('?')[0];
    reads.push(path);
    const list = answers[path] || [[404, { detail: 'not found' }]];
    const [status, body] = list.length > 1 ? /** @type {any} */ (list.shift()) : list[0];
    return new Response(JSON.stringify(body), { status });
  };
  const store = createStore();
  const actions = createActions({
    api: createApi({ prefix: '', fetchImpl }),
    store,
    refresh: vi.fn(async () => {}),
    ...(now ? { now } : {}),
  });
  return { store, actions, reads };
}

test('an environment that could not be read is read again when asked; one that was read is kept', async () => {
  const { store, actions, reads } = routed({
    'environments/injector': [
      [503, { detail: 'timed out' }],
      [200, { name: 'injector', variables: {} }],
    ],
    'environments/injector/presets': [[200, {}]],
  });
  await actions.loadEnvironment('injector');
  expect(store.state.envs.injector).toMatchObject({ details: null, error: 'timed out' });
  await actions.loadEnvironment('injector');
  expect(store.state.envs.injector).toMatchObject({ details: { name: 'injector' }, error: null });
  const count = reads.length;
  await actions.loadEnvironment('injector');
  expect(reads).toHaveLength(count);
});

test('a set-up that opens reads the catalogue again, after a failed read and a good one', async () => {
  const { store, actions, reads } = routed({
    environments: [
      [503, { detail: 'down' }],
      [200, [{ name: 'injector' }]],
    ],
    models: [[200, []]],
  });
  await actions.loadCatalog();
  expect(store.state.environments).toEqual({ list: null, error: 'down' });
  actions.newRun();
  await vi.waitFor(() => expect(store.state.environments.list).toEqual([{ name: 'injector' }]));
  expect(store.state.environments.error).toBeNull();
  expect(reads.filter((p) => p === 'environments')).toHaveLength(2);
  // A set-up after a read that answered reads it once more: it may have changed.
  actions.closeSetup();
  actions.newRun();
  await vi.waitFor(() => expect(reads.filter((p) => p === 'environments')).toHaveLength(3));
});

test('a save refused with a 422 list holds one issue per item', async () => {
  const detail = [
    { loc: ['body', 'n_iterations'], msg: 'Input should be greater than 0' },
    { loc: ['body', 'objective_name'], msg: 'Field required' },
  ];
  /** @type {typeof fetch} */
  const fetchImpl = async () => new Response(JSON.stringify({ detail }), { status: 422 });
  const store = createStore();
  const actions = createActions({
    api: createApi({ prefix: '', fetchImpl }),
    store,
    refresh: vi.fn(async () => {}),
  });
  actions.newRun();
  expect(await actions.saveDraft(storedConfig(), 'create')).toBe(false);
  expect(store.state.setup?.issues).toEqual([
    'n_iterations: Input should be greater than 0',
    'objective_name: Field required',
  ]);
});

test("a knob's history is read once per target and channel; a refusal is kept, not asked again", async () => {
  const histogram = { min: 0, max: 1, counts: [2, 1], samples: 3 };
  const { store, actions, reads } = routed({
    'knob-history': [
      [200, { available: true, days: 30, channels: { 'A:SP': histogram, 'B:SP': null } }],
      [200, { available: false, reason: 'no history of the live target' }],
    ],
  });
  await actions.loadKnobHistory('va', ['A:SP', 'B:SP']);
  expect(store.state.knobHistory['va|A:SP']).toEqual({ loading: false, histogram, reason: null });
  expect(store.state.knobHistory['va|B:SP'].histogram).toBeNull();
  await actions.loadKnobHistory('va', ['A:SP', 'B:SP']);
  expect(reads).toHaveLength(1);
  await actions.loadKnobHistory('live', ['A:SP']);
  expect(store.state.knobHistory['live|A:SP'].reason).toBe('no history of the live target');
  await actions.loadKnobHistory('live', ['A:SP']);
  expect(reads).toHaveLength(2);
  await actions.loadKnobHistory('', ['A:SP']);
  expect(reads).toHaveLength(2);
});

test("a knob's history that could not be read is read again when due, a few times, then left", async () => {
  const histogram = { min: 0, max: 1, counts: [2, 1], samples: 3 };
  /** @type {[number, unknown]} */
  const failed = [200, { available: false, reason: 'timed out', retry: true }];
  let clock = 1000;
  const { store, actions, reads } = routed({ 'knob-history': [failed, failed] }, () => clock);
  const entry = () => store.state.knobHistory['va|A:SP'];

  await actions.loadKnobHistory('va', ['A:SP']);
  expect(entry()).toMatchObject({ histogram: null, reason: 'timed out', tries: 1 });
  const first = /** @type {number} */ (entry().retryAt);
  // Not before its time: a poll tick asks for nothing.
  clock = first - 1;
  await actions.loadKnobHistory('va', ['A:SP']);
  expect(reads).toHaveLength(1);

  // Each failure waits longer; after the last wait the reason stays and no read follows.
  for (let tries = 2; entry().retryAt !== undefined; tries++) {
    const waited = /** @type {number} */ (entry().retryAt) - clock;
    clock = /** @type {number} */ (entry().retryAt);
    await actions.loadKnobHistory('va', ['A:SP']);
    expect(entry().tries).toBe(tries);
    const next = entry().retryAt;
    if (next !== undefined) expect(next - clock).toBeGreaterThan(waited);
  }
  const asked = reads.length;
  expect(asked).toBeGreaterThan(2);
  clock += 3_600_000;
  await actions.loadKnobHistory('va', ['A:SP']);
  expect(reads).toHaveLength(asked);
  expect(entry().reason).toBe('timed out');

  // A read that passes on the second try is kept like a first answer.
  const again = routed(
    { 'knob-history': [failed, [200, { available: true, channels: { 'A:SP': histogram } }]] },
    () => clock
  );
  await again.actions.loadKnobHistory('va', ['A:SP']);
  clock = /** @type {number} */ (again.store.state.knobHistory['va|A:SP'].retryAt);
  await again.actions.loadKnobHistory('va', ['A:SP']);
  expect(again.store.state.knobHistory['va|A:SP']).toEqual({
    loading: false,
    histogram,
    reason: null,
  });
});
