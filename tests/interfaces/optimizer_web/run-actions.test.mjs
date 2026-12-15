/**
 * Behaviour tests for the actions on stored runs (run-actions.js, through
 * actions.js): what removing, putting back and clearing send to the sidecar,
 * what the store takes from the answer, a refusal, the stage when its run
 * leaves the list, and the reads behind Run again and Download data.
 */

import { describe, test, expect, vi } from 'vitest';

import { storedConfig } from './_fixtures.mjs';
import { createActions } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/actions.js';
import { createApi } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/api-client.js';
import { CHANGE_BUSY } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/run-actions.js';
import { createStore } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/store.js';

/** @param {string} timestamp */
const listed = (timestamp) => ({
  run_id: `injector/${timestamp}`,
  environment: 'injector',
  timestamp,
  objective_name: 'charge',
  has_model: false,
  job_id: `job-${timestamp}`,
});

const A = listed('2026-11-16_14-12-00');
const B = listed('2026-11-15_10-00-00');

/**
 * Actions on a store that lists A and B, over a sidecar that keeps the list of
 * removed runs in `world.hidden` and answers each change with the list after it.
 */
function setup() {
  const world = {
    /** @type {string[]} */
    hidden: ['injector/older'],
    /** What `POST relay/hidden-runs` answers instead, when set. */
    /** @type {{ status: number, body: any }|null} */
    refuse: null,
    /** @type {Record<string, any>} */
    stored: { [A.run_id]: { config: storedConfig(), data_records: [] } },
    /** A change held until the test lets it answer. */
    /** @type {Promise<void>|null} */
    hold: null,
  };
  /** @type {{ method: string, url: string, body: any }[]} */
  const calls = [];
  /** @param {unknown} body @param {number} [status] @param {Record<string, string>} [headers] */
  const reply = (body, status = 200, headers = {}) =>
    new Response(JSON.stringify(body), { status, headers });
  /** @type {typeof fetch} */
  const fetchImpl = async (input, init) => {
    const method = init?.method || 'GET';
    const url = String(input);
    const body = init?.body ? JSON.parse(String(init.body)) : null;
    calls.push({ method, url, body });
    if (url === '/relay/hidden-runs' && method === 'POST') {
      if (world.hold) await world.hold;
      if (world.refuse) return reply(world.refuse.body, world.refuse.status);
      const next = new Set([...world.hidden, ...(body.hide || [])]);
      for (const id of body.show || []) next.delete(id);
      world.hidden = [...next].sort();
      return reply({ hidden: world.hidden });
    }
    const result = url.match(/^\/results\/([^/]+)\/([^/]+)$/);
    if (result) {
      const details = world.stored[`${result[1]}/${result[2]}`];
      return details ? reply(details) : reply({ detail: 'no such run' }, 404);
    }
    if (url === '/relay/optimizations') return reply({ job_id: 'j9', status: 'created' });
    if (url === '/jobs/j9/config') {
      return reply(storedConfig(), 200, { 'X-Config-Revision': 'rev-j9' });
    }
    return reply({ detail: 'no route' }, 404);
  };
  const store = createStore();
  store.dispatch({ type: 'results', list: [A, B], error: null });
  const actions = createActions({
    api: createApi({ prefix: '', fetchImpl }),
    store,
    refresh: vi.fn(async () => {}),
  });
  const writes = () => calls.filter((c) => c.method !== 'GET');
  return { world, calls, writes, store, actions };
}

describe('remove from history and put back', () => {
  test('remove posts the run under relay/ and takes the list the sidecar answers', async () => {
    const { actions, writes, store } = setup();
    expect(await actions.removeRuns([A.run_id])).toEqual({ ok: true, error: null });
    expect(writes()).toEqual([
      { method: 'POST', url: '/relay/hidden-runs', body: { hide: [A.run_id] } },
    ]);
    // The answer is the whole list, also the runs removed before.
    expect(store.state.hidden).toMatchObject({
      ids: ['injector/2026-11-16_14-12-00', 'injector/older'],
      pending: false,
      note: null,
    });
  });

  test('put back posts the runs to show', async () => {
    const { actions, writes, store } = setup();
    await actions.putBackRuns(['injector/older']);
    expect(writes()).toEqual([
      { method: 'POST', url: '/relay/hidden-runs', body: { show: ['injector/older'] } },
    ]);
    expect(store.state.hidden.ids).toEqual([]);
  });

  test('a clear of many runs is one post with every id', async () => {
    const { actions, writes } = setup();
    await actions.removeRuns([A.run_id, B.run_id]);
    expect(writes()).toHaveLength(1);
    expect(writes()[0].body).toEqual({ hide: [A.run_id, B.run_id] });
  });

  test.each([
    [503, 'No state directory is set for the panel: removed runs cannot be kept.'],
    [422, 'A run id is "<environment>/<timestamp>".'],
  ])('a refusal (%i) changes nothing and says why', async (status, detail) => {
    const { actions, world, store } = setup();
    world.refuse = { status, body: { detail } };
    const answer = await actions.removeRuns([A.run_id]);
    expect(answer.ok).toBe(false);
    expect(answer.error).toContain(detail);
    expect(store.state.hidden).toMatchObject({ ids: [], pending: false, version: 0 });
    expect(store.state.hidden.note).toBe(`Not removed from the history: ${detail}`);
  });

  test('one change at a time: a second while one is under way sends nothing', async () => {
    const { actions, world, writes } = setup();
    /** @type {() => void} */
    let release = () => {};
    world.hold = new Promise((resolve) => (release = () => resolve(undefined)));
    const first = actions.removeRuns([A.run_id]);
    expect(await actions.removeRuns([B.run_id])).toEqual({ ok: false, error: CHANGE_BUSY });
    release();
    await first;
    expect(writes()).toHaveLength(1);
  });

  test('removing the run on the stage brings the stage back to the present', async () => {
    const { actions, store } = setup();
    actions.select({ kind: 'run', runId: A.run_id });
    await actions.removeRuns([A.run_id]);
    expect(store.state.selection).toEqual({ kind: 'present' });
  });

  test('the stage stays on its run when another run is removed, or when the removed runs are shown', async () => {
    const { actions, store } = setup();
    actions.select({ kind: 'run', runId: A.run_id });
    await actions.removeRuns([B.run_id]);
    expect(store.state.selection).toEqual({ kind: 'run', runId: A.run_id });
    actions.setShowRemoved(true);
    await actions.removeRuns([A.run_id]);
    expect(store.state.selection).toEqual({ kind: 'run', runId: A.run_id });
  });

  test('a refused removal of the run on the stage leaves the stage where it is', async () => {
    const { actions, world, store } = setup();
    world.refuse = { status: 503, body: { detail: 'no state directory' } };
    actions.select({ kind: 'run', runId: A.run_id });
    await actions.removeRuns([A.run_id]);
    expect(store.state.selection).toEqual({ kind: 'run', runId: A.run_id });
  });

  test('Show and the note are the store’s', () => {
    const { actions, store } = setup();
    actions.setShowRemoved(true);
    expect(store.state.hidden.show).toBe(true);
    actions.noteRuns('x');
    expect(store.state.hidden.note).toBe('x');
    actions.noteRuns(null);
    expect(store.state.hidden.note).toBeNull();
  });
});

describe('the reads behind Run again and Download data', () => {
  test('readRun reads a run the store does not hold, once, into the store', async () => {
    const { actions, calls, store } = setup();
    const [one, two] = await Promise.all([actions.readRun(A.run_id), actions.readRun(A.run_id)]);
    expect(one.details?.config?.environment_name).toBe('injector');
    expect(two.details).toBe(one.details);
    const reads = calls.filter((c) => c.url === `/results/${A.run_id}`);
    expect(reads).toHaveLength(1);
    expect(store.state.past[A.run_id]?.details).toBe(one.details);
    // Held now: no read again.
    await actions.readRun(A.run_id);
    expect(calls.filter((c) => c.url === `/results/${A.run_id}`)).toHaveLength(1);
  });

  test('a run that cannot be read says why', async () => {
    const { actions } = setup();
    expect(await actions.readRun(B.run_id)).toEqual({ details: null, error: 'no such run' });
  });

  test('Run again from a stored run makes a draft from its stored config through the relay', async () => {
    const { actions, writes, store } = setup();
    await actions.runAgainFrom(A.run_id);
    expect(writes().map((w) => [w.method, w.url])).toEqual([['POST', '/relay/optimizations']]);
    expect(writes()[0].body.environment_name).toBe('injector');
    expect(store.state.approval).toMatchObject({ jobId: 'j9', revision: 'rev-j9' });
  });

  test('Run again from a run that cannot be read, or that stored no settings, says so and sends nothing', async () => {
    const { actions, writes, store, world } = setup();
    await actions.runAgainFrom(B.run_id);
    expect(store.state.hidden.note).toContain('could not be read');
    world.stored[B.run_id] = { config: null, data_records: [] };
    await actions.runAgainFrom(B.run_id);
    expect(store.state.hidden.note).toContain('stored no settings');
    expect(writes()).toEqual([]);
  });
});
