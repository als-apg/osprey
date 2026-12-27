/**
 * A harness for the view tests: a view mounted on a stage and an inspector,
 * with mocked actions and shell, driven by store events; or with the real store,
 * reads and actions over a stubbed service ({@link mountOver}).
 */

import { vi } from 'vitest';

import { createActions } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/actions.js';
import { createApi } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/api-client.js';
import { inspectorFrame } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/shell.js';
import {
  createStore,
  deriveScreen,
  initialState,
  reduce,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/store.js';
import {
  createSync,
  readCatalog,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/sync.js';

/** A `LimitsVerdict` of a channel with limits on both sides. */
export const KNOWN_LIMITS = Object.freeze({
  state: 'known',
  low: -200,
  high: 200,
  largest_step: 20,
  writable: true,
  reason: null,
});

/** Let pending promises settle. */
export const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

/**
 * @param {import('../../../src/osprey/interfaces/optimizer_web/panels/optimizer/view-host.js').MountView} mount
 * @param {import('../../../src/osprey/interfaces/optimizer_web/panels/optimizer/store.js').StoreEvent[]} events
 * @param {Record<string, any>} [actionsOver]
 */
export function mountWith(mount, events, actionsOver = {}) {
  const stage = document.createElement('section');
  const inspector = document.createElement('aside');
  document.body.replaceChildren(stage, inspector);
  const setPrimary = vi.fn();
  /** @type {Record<string, import('vitest').Mock>} */
  const actions = {
    setSetupWhere: vi.fn(),
    loadEnvironment: vi.fn(async () => {}),
    initialBounds: vi.fn(async () => ({ bounds: null, error: null })),
    read: vi.fn(async () => {}),
    loadKnobHistory: vi.fn(async () => {}),
    channelStates: vi.fn(async (_target, names) => ({
      ok: true,
      data: Object.fromEntries(names.map((/** @type {string} */ n) => [n, KNOWN_LIMITS])),
      error: null,
    })),
    refuseSetup: vi.fn(),
    saveDraft: vi.fn(async () => true),
    closeSetup: vi.fn(),
    start: vi.fn(async () => true),
    markReviewed: vi.fn(),
    editDraft: vi.fn(),
    loadCatalog: vi.fn(async () => {}),
    refresh: vi.fn(async () => {}),
    ...actionsOver,
  };
  const ctx = {
    stage,
    inspector,
    actions: /** @type {any} */ (actions),
    shell: {
      setPrimary,
      fillInspector: (/** @type {any} */ parts) =>
        inspector.replaceChildren(...inspectorFrame(parts, () => {})),
      setDrawer: vi.fn(),
      setDrawerTop: vi.fn(),
    },
  };
  let state = events.reduce(reduce, initialState());
  const view = mount(ctx);
  view.update(state, deriveScreen(state));
  return {
    stage,
    inspector,
    actions,
    setPrimary,
    view,
    get state() {
      return state;
    },
    screen: () => deriveScreen(state),
    /** The last spec the view gave the toolbar's primary slot. */
    primary: () => setPrimary.mock.calls.at(-1)?.[0],
    /** @param {import('../../../src/osprey/interfaces/optimizer_web/panels/optimizer/store.js').StoreEvent[]} more */
    apply(...more) {
      state = more.reduce(reduce, state);
      view.update(state, deriveScreen(state));
    },
  };
}

/**
 * A view over the panel's own store, reads and actions, so what lies between a
 * change on the service and the screen is tested as it runs. `routes` answers
 * each `<method> <path>` with a body, or with `{ status, body, headers }`; an
 * unknown path is a 404.
 *
 * @param {import('../../../src/osprey/interfaces/optimizer_web/panels/optimizer/view-host.js').MountView} mount
 * @param {Record<string, (query: URLSearchParams) => any>} routes
 */
export async function mountOver(mount, routes) {
  const stage = document.createElement('section');
  const inspector = document.createElement('aside');
  document.body.replaceChildren(stage, inspector);
  /** @type {typeof fetch} */
  const fetchImpl = async (input, init) => {
    const url = new URL(String(input), 'http://panel');
    const route = routes[`${init?.method || 'GET'} ${url.pathname}`];
    const answer = route
      ? await route(url.searchParams)
      : { status: 404, body: { detail: `${url.pathname} not found` } };
    // A job has a status too, but as a word.
    const full = typeof answer?.status === 'number';
    const { status, body, headers } = full ? answer : { status: 200, body: answer };
    return new Response(JSON.stringify(body), { status, headers });
  };
  const api = createApi({ prefix: '', fetchImpl });
  const store = createStore();
  const sync = createSync({ api, store });
  const poll = async () => {
    await sync.tick();
    await flush();
  };
  const actions = createActions({ api, store, refresh: poll });
  const view = mount({
    stage,
    inspector,
    actions,
    shell: /** @type {any} */ ({
      setPrimary: vi.fn(),
      fillInspector: (/** @type {any} */ parts) =>
        inspector.replaceChildren(...inspectorFrame(parts, () => {})),
      setDrawer: vi.fn(),
      setDrawerTop: vi.fn(),
    }),
  });
  store.subscribe((state) => view.update(state, deriveScreen(state)));
  await readCatalog(api, store);
  await poll();
  return { stage, inspector, store, actions, poll };
}

/**
 * @param {Element|null} el
 * @param {string} value
 */
export function type(el, value) {
  const input = /** @type {HTMLInputElement} */ (el);
  input.value = value;
  input.dispatchEvent(new Event('input'));
}

/**
 * @param {Element|null} el
 * @param {string} value
 */
export function choose(el, value) {
  const select = /** @type {HTMLSelectElement} */ (el);
  select.value = value;
  select.dispatchEvent(new Event('change'));
}
