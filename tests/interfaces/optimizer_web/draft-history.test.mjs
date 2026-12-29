/**
 * Tests for where a draft's knobs have been (draft-history.js), in review and
 * in set-up: each knob's bar shows the draft's range over the history of the
 * last 30 days; the line on a range beyond that history shows only when it is
 * true and only with a history; the line on a value now outside the range
 * needs no history; the set-up draws a typed range again with no new read; a
 * keystroke that stays inside the part of the safe range a bar shows does
 * not move that part, and one that leaves it widens it; a knob added later
 * gets its history read; a target with no archive gives one note and
 * screens that work as before.
 *
 * The views run on a real store and the real `loadKnobHistory`, over a fake
 * `GET knob-history`, so a read the cache spares is a read the test sees not
 * happen.
 */

import { describe, test, expect, vi } from 'vitest';

import { envDetails, storedConfig } from './_fixtures.mjs';
import { flush, type } from './_views.mjs';
import { createActions } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/actions.js';
import { approvalEnvKey } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/approval-model.js';
import {
  NOW_OUTSIDE_RANGE,
  RANGE_BEYOND_HISTORY,
  draftHistory,
  rangeNotes,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/draft-history.js';
import { position } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/knob-bar.js';
import { mountReviewView } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/review-view.js';
import { mountSetupView } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/setup-view.js';
import { inspectorFrame } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/shell.js';
import {
  createStore,
  deriveScreen,
  initialState,
  reduce,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/store.js';

const KEY = approvalEnvKey(storedConfig());
const NO_ARCHIVE = "this deployment's archive holds no history of the 'va' target";

/** @param {number} min @param {number} max */
const hist = (min, max) => ({ min, max, counts: [1, 2, 3, 4], samples: 10 });

/** An archive that holds `channels` (the others: nothing). @param {Record<string, any>} channels */
const archive = (channels) => () => ({ ok: true, data: { available: true, days: 30, channels } });
const noArchive = () => ({ ok: true, data: { available: false, reason: NO_ARCHIVE } });

/**
 * A view on a real store and the real history action, drawn as the panel
 * draws it: an event dispatched while drawing is drawn after.
 *
 * @param {import('../../../src/osprey/interfaces/optimizer_web/panels/optimizer/view-host.js').MountView} mount
 * @param {any[]} events
 * @param {(channels: string[]) => any} answer  the answer of `GET knob-history`
 * @param {Record<string, any>} [over]  actions besides the history
 */
function live(mount, events, answer, over = {}) {
  const stage = document.createElement('section');
  const inspector = document.createElement('aside');
  document.body.replaceChildren(stage, inspector);
  const store = createStore(events.reduce(reduce, initialState()));
  const knobHistory = vi.fn(async (/** @type {string} */ _t, /** @type {string[]} */ channels) =>
    answer(channels)
  );
  const real = createActions({
    api: /** @type {any} */ ({ knobHistory }),
    store,
    refresh: async () => {},
  });
  const actions = {
    setSetupWhere: vi.fn(),
    loadEnvironment: vi.fn(async () => {}),
    initialBounds: vi.fn(async () => ({ bounds: null, error: null })),
    read: vi.fn(async () => {}),
    refuseSetup: vi.fn(),
    saveDraft: vi.fn(async () => true),
    closeSetup: vi.fn(),
    start: vi.fn(async () => true),
    markReviewed: vi.fn(),
    editDraft: vi.fn(),
    loadKnobHistory: real.loadKnobHistory,
    channelStates: vi.fn(async () => ({ ok: true, data: {}, error: null })),
    ...over,
  };
  const view = mount({
    stage,
    inspector,
    actions: /** @type {any} */ (actions),
    shell: /** @type {any} */ ({
      setPrimary: vi.fn(),
      fillInspector: (/** @type {any} */ parts) =>
        inspector.replaceChildren(...inspectorFrame(parts, () => {})),
      setDrawer: vi.fn(),
      setDrawerTop: vi.fn(),
    }),
  });
  let drawing = false;
  let again = false;
  const draw = () => {
    if (drawing) {
      again = true;
      return;
    }
    drawing = true;
    try {
      do {
        again = false;
        view.update(store.state, deriveScreen(store.state));
      } while (again);
    } finally {
      drawing = false;
    }
  };
  store.subscribe(draw);
  draw();
  return { stage, inspector, store, knobHistory, view };
}

/** @param {ParentNode} root @param {string} knob */
const row = (root, knob) =>
  /** @type {HTMLElement} */ (root.querySelector(`.opt-knob-row[data-knob="${knob}"]`));
/** @param {Element|null} el */
const notes = (el) => Array.from(el?.querySelectorAll('[data-note]') || [], (n) => n.textContent);
/** @param {Element|null} el  the end labels of the bar in `el` */
const ends = (el) =>
  Array.from(el?.querySelectorAll('.opt-kbar-ends span') || [], (n) => n.textContent);

describe('the lines under a bar', () => {
  test('a range beyond the history is said only when it is, and only with a history', () => {
    expect(rangeNotes({ min: -10, max: 10, history: hist(-5, 5) })).toEqual([RANGE_BEYOND_HISTORY]);
    expect(rangeNotes({ min: -5, max: 4, history: hist(-6, 5) })).toEqual([]);
    expect(rangeNotes({ min: -10, max: 10, history: null })).toEqual([]);
    // The archive's rounding of the same value is inside.
    expect(rangeNotes({ min: 1, max: 2, history: hist(1 + 1e-9, 2) })).toEqual([]);
  });

  test('a value now outside the range is said with or without a history; no range, no line', () => {
    expect(rangeNotes({ min: 2, max: 4, now: 9 })).toEqual([NOW_OUTSIDE_RANGE]);
    expect(rangeNotes({ min: 2, max: 4, now: 3 })).toEqual([]);
    expect(rangeNotes({ min: null, max: 4, now: 9, history: hist(0, 1) })).toEqual([]);
    expect(rangeNotes({ min: 4, max: 2, now: 9, history: hist(0, 1) })).toEqual([]);
  });

  test("a draft's history is looked up by setpoint channel on its target; no archive, one note", () => {
    const config = /** @type {any} */ (storedConfig());
    const env = /** @type {any} */ (envDetails());
    const state = {
      ...initialState(),
      knobHistory: {
        'va|A:SP': { loading: false, histogram: null, reason: NO_ARCHIVE },
        'va|B:SP': { loading: false, histogram: null, reason: NO_ARCHIVE },
      },
    };
    const past = draftHistory(state, config, env);
    expect(past.channels).toEqual(['A:SP', 'B:SP']);
    expect(past.histories).toEqual({ phase_a: null, sol_b: null });
    expect(past.historyNote).toContain(NO_ARCHIVE);
    expect(draftHistory(initialState(), config, env).historyNote).toBeNull();
  });
});

describe('the review', () => {
  /** The events of a stored draft on the `va` target. @param {Record<string, number>} readbacks */
  const draft = (readbacks = { phase_a: 1 }) => [
    {
      type: 'poll/job',
      job: { job_id: 'j1', status: 'created', environment_name: 'injector' },
      at: 0,
    },
    { type: 'poll/config', jobId: 'j1', revision: 'rev-1', config: storedConfig() },
    { type: 'approvalEnv/reset', key: KEY },
    {
      type: 'approvalEnv/loaded',
      env: { key: KEY, details: envDetails(), readbacks, models: [], error: null },
    },
    { type: 'session', owner: 'op1', ownerKnown: true },
  ];

  test("each knob's bar has the draft's range, its value now and its history", async () => {
    // phase_a: window -18 to 18 over a history of -5 to 5; sol_b: 2 to 4 over 1 to 6.
    const t = live(mountReviewView, draft(), archive({ 'A:SP': hist(-5, 5), 'B:SP': hist(1, 6) }));
    expect(t.knobHistory).toHaveBeenCalledTimes(1);
    expect(t.knobHistory).toHaveBeenCalledWith('va', ['A:SP', 'B:SP'], 30);
    await flush();
    for (const knob of ['phase_a', 'sol_b']) {
      const bar = row(t.stage, knob).querySelector('.opt-kbar');
      expect(bar?.querySelector('[data-mark="history"]')?.children.length).toBeGreaterThan(0);
      expect(bar?.querySelector('[data-mark="window"]')).not.toBeNull();
      expect(bar?.getAttribute('aria-label')).toContain('Setpoint over the last 30 days');
    }
    expect(row(t.stage, 'phase_a').querySelector('[data-mark="now"]')).not.toBeNull();
    expect(
      row(t.stage, 'phase_a').querySelector('.opt-kbar')?.getAttribute('aria-label')
    ).toContain('range -18 to 18 deg');
    expect(t.stage.querySelector('.opt-legend [data-key="history"]')).not.toBeNull();
    // Only phase_a's range goes beyond what the knob held.
    expect(notes(row(t.stage, 'phase_a'))).toEqual([RANGE_BEYOND_HISTORY]);
    expect(notes(row(t.stage, 'sol_b'))).toEqual([]);
    expect(t.stage.querySelector('[data-history-note]')).toBeNull();
  });

  test('a value now outside the range is said also with no archive', async () => {
    const t = live(mountReviewView, draft({ phase_a: 1, sol_b: 9 }), noArchive);
    await flush();
    expect(notes(row(t.stage, 'sol_b'))).toEqual([NOW_OUTSIDE_RANGE]);
    expect(notes(row(t.stage, 'phase_a'))).toEqual([]);
  });

  test('no archive: one note for the screen, no histogram, and Start as before', async () => {
    const t = live(mountReviewView, draft(), noArchive);
    await flush();
    const said = t.stage.querySelectorAll('[data-history-note]');
    expect(said).toHaveLength(1);
    expect(said[0].textContent).toContain(NO_ARCHIVE);
    expect(t.stage.querySelector('[data-mark="history"]')).toBeNull();
    expect(t.stage.querySelector('.opt-legend [data-key="history"]')).toBeNull();
    expect(t.stage.querySelectorAll('.opt-knob-row[data-knob] .opt-kbar')).toHaveLength(2);
    const start = /** @type {HTMLButtonElement} */ (t.inspector.querySelector('#start-btn'));
    expect(start.disabled).toBe(false);
    // Asked once: a later poll does not ask again.
    t.store.dispatch({
      type: 'poll/job',
      job: { job_id: 'j1', status: 'created', environment_name: 'injector' },
      at: 1,
    });
    expect(t.knobHistory).toHaveBeenCalledTimes(1);
  });
});

describe('the set-up', () => {
  /**
   * A set-up of the stored draft `config` on the `va` target.
   *
   * @param {any} config
   * @param {number} [id]  the set-up's id
   */
  const editing = (config, id = 1) => [
    { type: 'poll/job', job: { job_id: 'j1', status: 'created' }, at: 0 },
    { type: 'poll/config', jobId: 'j1', revision: 'r1', config },
    { type: 'models', list: [], error: null },
    {
      type: 'setup/open',
      jobId: 'j1',
      environment: 'injector',
      target: 'va',
      from: config,
      revision: 'r1',
      id,
    },
    { type: 'env/loaded', name: 'injector', details: envDetails(), presets: {}, error: null },
  ];

  /** @param {ParentNode} root @param {string} id */
  const click = (root, id) => /** @type {HTMLElement} */ (root.querySelector(`#${id}`)).click();

  test('a typed range is drawn again under the fields and on the stage, with no new read', async () => {
    const t = live(
      mountSetupView,
      editing(storedConfig()),
      archive({ 'A:SP': hist(-20, 20), 'B:SP': hist(0, 5) })
    );
    await flush();
    expect(t.knobHistory).toHaveBeenCalledTimes(1);
    click(t.inspector, 'opt-su-knob-0-window');
    const opts = /** @type {HTMLElement} */ (t.inspector.querySelector('#opt-su-knob-0-opts'));
    const under = () => /** @type {HTMLElement} */ (opts.querySelector('.opt-knob-range'));
    expect(under().querySelector('[data-mark="history"]')).not.toBeNull();
    expect(notes(under())).toEqual([]);

    // -18 to 18 becomes -30 to 18: beyond the history of -20 to 20. It leaves
    // the part of the safe range the bars showed (-30 to 30), which widens.
    type(opts.querySelector('#opt-su-knob-0-min'), '-30');
    expect(ends(under())).toEqual(['-50', '40\u00a0deg']);
    const band = under().querySelector('[data-mark="window"]');
    expect(band?.getAttribute('style')).toContain(`left: ${position(-30, -50, 40)?.toFixed(2)}%`);
    expect(notes(under())).toEqual([RANGE_BEYOND_HISTORY]);
    expect(notes(row(t.stage, 'phase_a'))).toEqual([RANGE_BEYOND_HISTORY]);
    expect(ends(row(t.stage, 'phase_a'))).toEqual(['-50', '40\u00a0deg']);
    expect(
      row(t.stage, 'phase_a').querySelector('[data-mark="window"]')?.getAttribute('style')
    ).toContain(`left: ${position(-30, -50, 40)?.toFixed(2)}%`);
    // An empty field draws the history on the safe range, with no band and no line.
    type(opts.querySelector('#opt-su-knob-0-min'), '');
    expect(under().querySelector('[data-mark="window"]')).toBeNull();
    expect(under().querySelector('[data-mark="history"]')).not.toBeNull();
    expect(notes(under())).toEqual([]);
    await flush();
    expect(t.knobHistory).toHaveBeenCalledTimes(1);
  });

  test('a keystroke that keeps the range inside the part shown does not move that part; one that leaves it widens it for the set-up', async () => {
    const t = live(
      mountSetupView,
      editing(storedConfig(), 7),
      archive({ 'A:SP': hist(-20, 20), 'B:SP': hist(0, 5) })
    );
    await flush();
    click(t.inspector, 'opt-su-knob-0-window');
    const opts = /** @type {HTMLElement} */ (t.inspector.querySelector('#opt-su-knob-0-opts'));
    const under = () => /** @type {HTMLElement} */ (opts.querySelector('.opt-knob-range'));
    const stage = () => row(t.stage, 'phase_a');
    const min = opts.querySelector('#opt-su-knob-0-min');
    // The window -18 to 18 and the history -20 to 20, with a margin.
    expect(ends(under())).toEqual(['-30', '30\u00a0deg']);
    expect(ends(stage())).toEqual(['-30', '30\u00a0deg']);
    expect(under().querySelector('[data-zoom]')?.textContent).toBe(
      'Shown -30 to 30\u00a0deg of the safe range -180 to 180\u00a0deg'
    );
    // Each keystroke of -25 stays inside: the part stays, the band moves.
    for (const typed of ['-', '-2', '-25']) {
      type(min, typed);
      expect(ends(under())).toEqual(['-30', '30\u00a0deg']);
      expect(ends(stage())).toEqual(['-30', '30\u00a0deg']);
    }
    expect(under().querySelector('[data-mark="window"]')?.getAttribute('style')).toContain(
      `left: ${position(-25, -30, 30)?.toFixed(2)}%`
    );
    // -40 leaves it: it widens on both bars.
    type(min, '-40');
    expect(ends(under())).toEqual(['-60', '40\u00a0deg']);
    expect(ends(stage())).toEqual(['-60', '40\u00a0deg']);
    // Back to -25: no narrower.
    type(min, '-25');
    expect(ends(under())).toEqual(['-60', '40\u00a0deg']);
    expect(ends(stage())).toEqual(['-60', '40\u00a0deg']);
  });

  test('a knob added later gets its history read, and drawn', async () => {
    const t = live(
      mountSetupView,
      editing(storedConfig({ variables: ['phase_a'] })),
      archive({ 'A:SP': hist(-20, 20), 'B:SP': hist(0, 5) })
    );
    await flush();
    expect(t.knobHistory).toHaveBeenLastCalledWith('va', ['A:SP'], 30);
    const add = /** @type {HTMLInputElement} */ (
      t.inspector.querySelector('.opt-pick[data-knob="sol_b"] input[type="checkbox"]')
    );
    add.checked = true;
    add.dispatchEvent(new Event('change'));
    expect(t.knobHistory).toHaveBeenCalledTimes(2);
    expect(t.knobHistory).toHaveBeenLastCalledWith('va', ['B:SP'], 30);
    await flush();
    expect(row(t.stage, 'sol_b').querySelector('[data-mark="history"]')).not.toBeNull();
    expect(row(t.stage, 'phase_a').querySelector('[data-mark="history"]')).not.toBeNull();
  });

  test('no archive: one note, bars without history, and Save as before', async () => {
    const t = live(mountSetupView, editing(storedConfig()), noArchive);
    await flush();
    expect(t.stage.querySelectorAll('[data-history-note]')).toHaveLength(1);
    expect(t.stage.querySelectorAll('.opt-knob-row[data-knob] .opt-kbar')).toHaveLength(2);
    expect(t.stage.querySelector('[data-mark="history"]')).toBeNull();
    click(t.inspector, 'opt-su-knob-0-window');
    const opts = /** @type {HTMLElement} */ (t.inspector.querySelector('#opt-su-knob-0-opts'));
    expect(opts.querySelector('.opt-kbar')).not.toBeNull();
    expect(opts.querySelector('[data-history-note]')).toBeNull();
    const save = /** @type {HTMLButtonElement} */ (t.inspector.querySelector('#opt-su-save'));
    expect(save.disabled).toBe(false);
  });
});
