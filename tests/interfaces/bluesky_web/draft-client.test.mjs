/**
 * Unit tests for the plan panel's live draft client (draft-client.js).
 *
 * happy-dom environment (configured globally in vitest.config.js):
 *   npx vitest run tests/interfaces/bluesky_web/draft-client.test.mjs
 *
 * Two layers are exercised:
 *  - The pure reducers (`reduceFrame`, `reduceReset`, `computeDelta`,
 *    `shouldShowAffordance`, `shouldAutoSwitch`, `shouldShowAgentDraftBanner`,
 *    `resolvePinnedRevision`) with plain frame objects — no DOM, no network,
 *    no `EventSource` (happy-dom has none).
 *  - `createDraftClient(deps)`, driven with a fake `sseFactory` (captures the
 *    `onFrame` callback so a test can push frames as plain objects) and a
 *    real `renderSchemaForm` collector over a small ORM-shaped schema, so the
 *    pending-key/flash/apply logic runs against real DOM without ever
 *    constructing a real `EventSource`.
 */

import { readFileSync } from 'node:fs';
import { cwd } from 'node:process';

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

import {
  createInitialState,
  reduceFrame,
  reduceReset,
  computeDelta,
  shouldShowAffordance,
  shouldAutoSwitch,
  shouldShowAgentDraftBanner,
  resolvePinnedRevision,
  createDraftClient,
  createSSEConnection,
  generateClientId,
  buildQueueAddBody,
  buildDraftReplaceBody,
  describeDraftReplaceFailure,
  classifyQueueAddResponse,
  queueOutcomeBanner,
  queueRefusalDetail,
  classifyCapability,
  capabilityBanner,
  resetNoticeMessage,
  DISCARD_CONFIRM_NOTICE,
  REASON_BRIDGE_UNREACHABLE,
  buildLaunchBanner,
  buildAgentDraftBanner,
} from '../../../src/osprey/interfaces/bluesky_web/panels/bluesky/draft-client.js';
import { renderSchemaForm } from '../../../src/osprey/interfaces/bluesky_web/panels/bluesky/schema-form.js';
import { fakeEventSourceClass } from '../_support/event-source.mjs';

// A small ORM-shaped fixture: one channel-list (container widget, exercises
// whole-value-replacement flash) and two plain scalars (exercise the
// pending-key rule via a real native `input` event).
const ORM_SCHEMA = {
  properties: {
    correctors: {
      items: { type: 'string' },
      minItems: 1,
      title: 'Correctors',
      type: 'array',
      'x-widget': 'channel-list',
    },
    span: {
      exclusiveMinimum: 0,
      maximum: 10.0,
      title: 'Max kick',
      type: 'number',
    },
    num: {
      minimum: 3,
      title: 'Number of steps',
      type: 'integer',
    },
  },
  required: ['correctors', 'span', 'num'],
  title: 'PARAMS',
  type: 'object',
};

// ORM_SCHEMA plus a segmented control — kept separate from ORM_SCHEMA so the
// many existing `.toEqual({num: ...})`-style collector assertions above don't
// have to also account for a segmented field's always-contributing value.
const SEGMENTED_SCHEMA = {
  properties: {
    ...ORM_SCHEMA.properties,
    sweep: {
      default: 'bidirectional',
      enum: ['bidirectional', 'monodirectional'],
      title: 'Sweep direction',
      type: 'string',
      'x-widget': 'segmented',
    },
  },
  required: ORM_SCHEMA.required,
  title: 'PARAMS',
  type: 'object',
};

// A minimal grid_scan-shaped fixture: one array-of-flat-objects field,
// rendered as schema-form.js's editable table (`.table-add` / `.row-x`).
const TABLE_SCHEMA = {
  $defs: {
    Axis: {
      properties: {
        setpoint: { title: 'Setpoint', type: 'string' },
        num_points: { minimum: 2, title: 'Num Points', type: 'integer' },
      },
      required: ['setpoint', 'num_points'],
      title: 'Axis',
      type: 'object',
    },
  },
  properties: {
    axes: { items: { $ref: '#/$defs/Axis' }, minItems: 1, title: 'Axes', type: 'array' },
  },
  required: ['axes'],
  title: 'PARAMS',
  type: 'object',
};

// ---------------------------------------------------------------------------
// Pure reducers
// ---------------------------------------------------------------------------

describe('createInitialState / reduceReset', () => {
  test('starts with a null baseline and no draft', () => {
    const state = createInitialState('tab-1');
    expect(state.lastAppliedRevision).toBeNull();
    expect(state.draftPlanName).toBeNull();
    expect(state.bound).toBe(false);
  });

  test('reduceReset sets baseline/draft from a snapshot, including a null draft', () => {
    const state = createInitialState('tab-1');
    const next = reduceReset(state, { draft: null, revision: 7 });
    expect(next.lastAppliedRevision).toBe(7);
    expect(next.draftPlanName).toBeNull();
    expect(next.draftArgs).toBeNull();
  });
});

describe('reduceFrame — revision rules', () => {
  test('revision <= last applied is dropped', () => {
    let state = createInitialState('tab-1');
    state = reduceReset(state, { draft: null, revision: 5 });
    const { state: next, action } = reduceFrame(state, {
      type: 'change',
      draft: { plan_name: 'orm', plan_args: {} },
      changed: [],
      revision: 5,
      origin: 'mcp-agent',
    });
    expect(action).toEqual({ type: 'drop' });
    expect(next.lastAppliedRevision).toBe(5);
  });

  test('revision === last applied + 1 applies', () => {
    let state = createInitialState('tab-1');
    state = reduceReset(state, { draft: null, revision: 5 });
    const draft = { plan_name: 'orm', plan_args: { num: 4 } };
    const { state: next, action } = reduceFrame(state, {
      type: 'change',
      draft,
      changed: ['num'],
      revision: 6,
      origin: 'mcp-agent',
    });
    expect(action.type).toBe('apply');
    expect(next.lastAppliedRevision).toBe(6);
    expect(next.draftArgs).toEqual({ num: 4 });
  });

  test('revision gap (> last + 1) triggers resync', () => {
    let state = createInitialState('tab-1');
    state = reduceReset(state, { draft: null, revision: 5 });
    const { state: next, action } = reduceFrame(state, {
      type: 'change',
      draft: { plan_name: 'orm', plan_args: {} },
      changed: [],
      revision: 8,
      origin: 'mcp-agent',
    });
    expect(action).toEqual({ type: 'resync' });
    // A resync doesn't mutate state itself — the caller must GET /draft and
    // feed the result through reduceReset.
    expect(next.lastAppliedRevision).toBe(5);
  });

  test('no baseline yet (pre-hello) is treated as a gap -> resync', () => {
    const state = createInitialState('tab-1');
    const { action } = reduceFrame(state, {
      type: 'change',
      draft: { plan_name: 'orm', plan_args: {} },
      changed: [],
      revision: 1,
      origin: 'mcp-agent',
    });
    expect(action).toEqual({ type: 'resync' });
  });

  test('a hello frame resets the baseline unconditionally, including backward', () => {
    let state = createInitialState('tab-1');
    state = reduceReset(state, { draft: null, revision: 42 });
    const { state: next, action } = reduceFrame(state, {
      type: 'hello',
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 2, // lower than the prior baseline — a bridge restart.
    });
    expect(action).toEqual({ type: 'reset' });
    expect(next.lastAppliedRevision).toBe(2);
    expect(next.draftPlanName).toBe('orm');
  });

  test('an own-origin frame advances the baseline but is reported as echo', () => {
    let state = createInitialState('tab-1');
    state = reduceReset(state, { draft: null, revision: 5 });
    const { state: next, action } = reduceFrame(state, {
      type: 'change',
      draft: { plan_name: 'orm', plan_args: { num: 9 } },
      changed: ['num'],
      revision: 6,
      origin: 'tab-1',
    });
    expect(action.type).toBe('echo');
    expect(next.lastAppliedRevision).toBe(6);
    expect(next.draftArgs).toEqual({ num: 9 });
  });

  test('a launched frame records the banner without touching the revision baseline', () => {
    let state = createInitialState('tab-1');
    state = reduceReset(state, { draft: { plan_name: 'orm', plan_args: { num: 3 } }, revision: 5 });
    const { state: next, action } = reduceFrame(state, {
      type: 'launched',
      draft: null,
      revision: 5,
      run_id: 'run-abc',
    });
    expect(action).toEqual({
      type: 'launched',
      frame: expect.objectContaining({ run_id: 'run-abc' }),
    });
    expect(next.launchBanner).toEqual({ runId: 'run-abc', revision: 5 });
    // A launch is an event, not a draft mutation: baseline and draft are
    // untouched, so a later change frame still applies against revision 5.
    expect(next.lastAppliedRevision).toBe(5);
    expect(next.draftPlanName).toBe('orm');
    expect(next.draftArgs).toEqual({ num: 3 });
  });

  test('a launched frame with a missing/blank run_id is dropped (no banner, no crash)', () => {
    let state = createInitialState('tab-1');
    state = reduceReset(state, { draft: null, revision: 5 });
    for (const bad of [
      { type: 'launched', draft: null, revision: 6 },
      { type: 'launched', draft: null, revision: 6, run_id: '' },
      { type: 'launched', draft: null, revision: 6, run_id: 42 },
      { type: 'launched', draft: null },
    ]) {
      const { state: next, action } = reduceFrame(state, /** @type {any} */ (bad));
      expect(action).toEqual({ type: 'drop' });
      expect(next.launchBanner).toBeNull();
      expect(next.lastAppliedRevision).toBe(5);
    }
  });
});

describe('shouldShowAffordance', () => {
  test('false while bound', () => {
    const state = {
      ...createInitialState('t'),
      bound: true,
      draftPlanName: 'orm',
      selectedName: 'orm',
    };
    expect(shouldShowAffordance(state)).toBe(false);
  });

  test('false with no draft', () => {
    const state = { ...createInitialState('t'), draftPlanName: null, selectedName: 'orm' };
    expect(shouldShowAffordance(state)).toBe(false);
  });

  test('false when the draft names a different plan than the one selected', () => {
    const state = { ...createInitialState('t'), draftPlanName: 'grid_scan', selectedName: 'orm' };
    expect(shouldShowAffordance(state)).toBe(false);
  });

  test('true when unbound and the draft matches the selected plan', () => {
    const state = { ...createInitialState('t'), draftPlanName: 'orm', selectedName: 'orm' };
    expect(shouldShowAffordance(state)).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// Auto-switch / agent-draft banner (agent-activity highlighting)
// ---------------------------------------------------------------------------

const T1 = '2026-07-23T10:00:00+00:00';
const T2 = '2026-07-23T10:05:00+00:00';

/**
 * @param {string} updatedAt
 * @param {string} [updatedBy]
 */
function agentDraft(updatedAt, updatedBy = 'mcp-agent') {
  return { plan_name: 'orm', plan_args: { num: 4 }, updated_by: updatedBy, updated_at: updatedAt };
}

describe('lastUpdatedBy/lastUpdatedAt maintenance', () => {
  test('reduceReset copies the pair from the snapshot draft, null when the draft is null', () => {
    let state = createInitialState('tab-1');
    state = reduceReset(state, { draft: agentDraft(T1), revision: 1 });
    expect(state.lastUpdatedBy).toBe('mcp-agent');
    expect(state.lastUpdatedAt).toBe(T1);
    state = reduceReset(state, { draft: null, revision: 2 });
    expect(state.lastUpdatedBy).toBeNull();
    expect(state.lastUpdatedAt).toBeNull();
  });

  test('reduceFrame maintains the pair on both the apply and echo paths', () => {
    let state = createInitialState('tab-1');
    state = reduceReset(state, { draft: null, revision: 5 });
    const applied = reduceFrame(state, {
      type: 'change',
      draft: agentDraft(T1),
      changed: ['num'],
      revision: 6,
      origin: 'mcp-agent',
    });
    expect(applied.action.type).toBe('apply');
    expect(applied.state.lastUpdatedBy).toBe('mcp-agent');
    expect(applied.state.lastUpdatedAt).toBe(T1);

    const echoed = reduceFrame(applied.state, {
      type: 'change',
      draft: agentDraft(T2, 'tab-1'),
      changed: ['num'],
      revision: 7,
      origin: 'tab-1',
    });
    expect(echoed.action.type).toBe('echo');
    expect(echoed.state.lastUpdatedBy).toBe('tab-1');
    expect(echoed.state.lastUpdatedAt).toBe(T2);
  });
});

describe('shouldAutoSwitch / shouldShowAgentDraftBanner', () => {
  test('a reconnect hello with unchanged updated_at never switches', () => {
    let prev = createInitialState('tab-1');
    prev = reduceReset(prev, { draft: agentDraft(T1), revision: 3 });
    const reduced = reduceFrame(prev, { type: 'hello', draft: agentDraft(T1), revision: 3 });
    expect(shouldAutoSwitch(prev, reduced)).toEqual({ switch: false, banner: false });
  });

  test('a hello repeating an updated_at already seen via a live frame never switches', () => {
    let prev = createInitialState('tab-1');
    prev = reduceReset(prev, { draft: null, revision: 5 });
    const live = reduceFrame(prev, {
      type: 'change',
      draft: agentDraft(T1),
      changed: ['num'],
      revision: 6,
      origin: 'mcp-agent',
    });
    // The live agent frame itself does switch (unbound, clean form)...
    expect(shouldAutoSwitch(prev, live)).toEqual({ switch: true, banner: false });
    // ...but a subsequent hello re-carrying the same updated_at does not.
    prev = live.state;
    const hello = reduceFrame(prev, { type: 'hello', draft: agentDraft(T1), revision: 6 });
    expect(shouldAutoSwitch(prev, hello)).toEqual({ switch: false, banner: false });
  });

  test('first-open (lastAppliedRevision === null) with an agent draft present switches', () => {
    const prev = createInitialState('tab-1');
    const reduced = reduceFrame(prev, { type: 'hello', draft: agentDraft(T1), revision: 4 });
    expect(shouldAutoSwitch(prev, reduced)).toEqual({ switch: true, banner: false });
  });

  test('formDirty suppresses the switch and raises the banner instead', () => {
    let prev = createInitialState('tab-1');
    prev = { ...prev, formDirty: true, selectedName: 'grid_scan' };
    prev = reduceReset(prev, { draft: null, revision: 5 });
    const reduced = reduceFrame(prev, {
      type: 'change',
      draft: agentDraft(T1),
      changed: ['num'],
      revision: 6,
      origin: 'mcp-agent',
    });
    expect(shouldAutoSwitch(prev, reduced)).toEqual({ switch: false, banner: true });
  });

  test('an operator-tab origin (non-agent UUID) neither switches nor banners', () => {
    const otherTab = 'b1c2d3e4-0000-4000-8000-000000000000';
    let prev = createInitialState('tab-1');
    prev = { ...prev, formDirty: true, selectedName: 'grid_scan' };
    prev = reduceReset(prev, { draft: null, revision: 5 });
    const reduced = reduceFrame(prev, {
      type: 'change',
      draft: agentDraft(T1, otherTab),
      changed: ['num'],
      revision: 6,
      origin: otherTab,
    });
    expect(shouldAutoSwitch(prev, reduced)).toEqual({ switch: false, banner: false });
  });

  test('clear / plan-change while bannered recomputes the banner to false', () => {
    let prev = createInitialState('tab-1');
    prev = { ...prev, formDirty: true, selectedName: 'grid_scan' };
    prev = reduceReset(prev, { draft: agentDraft(T1), revision: 6 });
    expect(shouldShowAgentDraftBanner(prev)).toBe(true);

    const cleared = reduceFrame(prev, {
      type: 'clear',
      draft: null,
      revision: 7,
      origin: 'mcp-agent',
    });
    expect(shouldShowAgentDraftBanner(cleared.state)).toBe(false);
    expect(shouldAutoSwitch(prev, cleared)).toEqual({ switch: false, banner: false });

    const moved = reduceFrame(prev, {
      type: 'plan-change',
      draft: { plan_name: 'grid_scan', plan_args: {}, updated_by: 'mcp-agent', updated_at: T2 },
      changed: [],
      revision: 7,
      origin: 'mcp-agent',
    });
    // The draft now names the very plan being viewed — nothing to banner.
    expect(shouldShowAgentDraftBanner(moved.state)).toBe(false);
  });

  test('a null last-seen updated_at compares as always-in-the-past: an agent reset after a no-draft baseline switches', () => {
    let prev = createInitialState('tab-1');
    prev = reduceReset(prev, { draft: null, revision: 3 });
    expect(prev.lastUpdatedAt).toBeNull();
    const next = reduceReset(prev, { draft: agentDraft(T1), revision: 4 });
    expect(shouldAutoSwitch(prev, { state: next, action: { type: 'reset' } })).toEqual({
      switch: true,
      banner: false,
    });
  });

  test('a reset with a null draft never switches, even first-ever', () => {
    const prev = createInitialState('tab-1');
    const reduced = reduceFrame(prev, { type: 'hello', draft: null, revision: 1 });
    expect(shouldAutoSwitch(prev, reduced)).toEqual({ switch: false, banner: false });

    const later = reduceReset(reduced.state, { draft: null, revision: 2 });
    expect(shouldAutoSwitch(reduced.state, { state: later, action: { type: 'reset' } })).toEqual({
      switch: false,
      banner: false,
    });
  });
});

describe('computeDelta', () => {
  test('a present key goes into plan_args_patch', () => {
    const { plan_args_patch, remove } = computeDelta({ num: 4, span: 1.5 }, ['num']);
    expect(plan_args_patch).toEqual({ num: 4 });
    expect(remove).toEqual([]);
  });

  test('a blanked (absent/OMIT-dropped) key goes into remove[]', () => {
    const { plan_args_patch, remove } = computeDelta({ num: 4 }, ['num', 'span']);
    expect(plan_args_patch).toEqual({ num: 4 });
    expect(remove).toEqual(['span']);
  });
});

describe('resolvePinnedRevision', () => {
  test('a successful flush pins its own response revision', () => {
    expect(resolvePinnedRevision({ patched: true, revision: 12 }, 3)).toBe(12);
  });

  test('nothing pending falls back to the last-applied baseline', () => {
    expect(resolvePinnedRevision({ patched: false, revision: null }, 3)).toBe(3);
  });
});

// ---------------------------------------------------------------------------
// createDraftClient orchestrator — fake SSE + HTTP, real schema-form DOM.
// ---------------------------------------------------------------------------

/**
 * @param {any} [overrides]
 * @param {any} [schema]
 * @returns {any}
 */
function makeHarness(overrides = {}, schema = ORM_SCHEMA) {
  const formEl = /** @type {HTMLFormElement} */ (document.createElement('form'));
  document.body.appendChild(formEl);
  const collector = renderSchemaForm(formEl, schema, {});

  /** @type {(frame: any) => void} */
  let pushFrame = () => {
    throw new Error('sseFactory not yet wired');
  };
  const sseFactory = vi.fn((/** @type {any} */ _url, /** @type {any} */ { onFrame }) => {
    pushFrame = onFrame;
    return { close: vi.fn() };
  });

  /** @type {string[]} */
  let knownPlanNames = ['orm', 'grid_scan'];

  const deps = {
    formEl,
    api: (/** @type {string} */ path) => path,
    clientId: 'tab-1',
    getCollector: () => collector,
    getPlanNames: () => knownPlanNames,
    selectPlan: vi.fn(async () => {}),
    refetchPlans: vi.fn(async () => {}),
    getDraft: vi.fn(async () => /** @type {any} */ ({ draft: null, revision: 0 })),
    patchDraft: vi.fn(
      async () =>
        /** @type {any} */ ({
          ok: true,
          status: 200,
          body: { revision: 1, changed: [], plan_name: 'orm' },
        })
    ),
    deleteDraft: vi.fn(async () => {}),
    onBoundChange: vi.fn(),
    onAffordance: vi.fn(),
    onAgentDraftBanner: vi.fn(),
    onUnknownPlanBanner: vi.fn(),
    onAgentEditNote: vi.fn(),
    onPatchRejected: vi.fn(),
    onLaunchBanner: vi.fn(),
    sseFactory,
    ...overrides,
  };

  const client = createDraftClient(deps);

  return {
    client,
    deps,
    formEl,
    getCollector: () => collector,
    setKnownPlanNames: (/** @type {string[]} */ names) => {
      knownPlanNames = names;
    },
    push: (/** @type {any} */ frame) => pushFrame(frame),
  };
}

describe('createDraftClient — binding transitions', () => {
  /** @type {any} */
  let harness;

  beforeEach(() => {
    harness = makeHarness();
  });

  afterEach(() => {
    harness.client.destroy();
    document.body.replaceChildren();
  });

  test('selecting a plan that matches the existing draft binds and seeds from GET /draft', async () => {
    // hello establishes the draft's plan_name/args before any selection.
    harness.push({
      type: 'hello',
      draft: { plan_name: 'orm', plan_args: { num: 5 } },
      revision: 1,
    });

    harness.deps.getDraft.mockResolvedValueOnce({
      draft: { plan_name: 'orm', plan_args: { num: 7, span: 2.5 } },
      revision: 1,
    });

    await harness.client.onPlanSelected('orm');

    expect(harness.client.isBound()).toBe(true);
    expect(harness.deps.onBoundChange).toHaveBeenCalledWith(true);
    // Seeded from the fresh GET /draft snapshot, not bare schema defaults.
    expect(harness.getCollector()()).toEqual({ num: 7, span: 2.5 });
  });

  test('selecting a plan that does not match the draft stays unbound, no affordance', async () => {
    harness.push({ type: 'hello', draft: { plan_name: 'grid_scan', plan_args: {} }, revision: 1 });

    await harness.client.onPlanSelected('orm');

    expect(harness.client.isBound()).toBe(false);
    expect(harness.deps.onAffordance).toHaveBeenLastCalledWith(null);
  });

  test('a plan-change frame landing on the locally-selected-but-unbound plan shows the affordance only', async () => {
    // Establish a baseline (no draft yet) before selecting -> unbound, no affordance.
    harness.push({ type: 'hello', draft: null, revision: 0 });
    await harness.client.onPlanSelected('orm');
    expect(harness.deps.onAffordance).toHaveBeenLastCalledWith(null);

    const applyValuesSpy = vi.spyOn(harness.getCollector(), 'applyValues');

    // Now a plan-change frame arrives naming the very plan the operator is
    // already looking at, while still unbound.
    harness.push({
      type: 'plan-change',
      draft: { plan_name: 'orm', plan_args: { num: 3 } },
      changed: ['num'],
      revision: 1,
      origin: 'mcp-agent',
    });
    await flushMicrotasks();

    expect(harness.client.isBound()).toBe(false);
    expect(harness.deps.onBoundChange).not.toHaveBeenCalledWith(true);
    expect(harness.deps.onAffordance).toHaveBeenLastCalledWith('orm');
    // Unbound: no value application, no PATCH-worthy side effect.
    expect(applyValuesSpy).not.toHaveBeenCalled();
  });

  test('clicking the affordance binds, seeds from GET /draft, and clears pending', async () => {
    harness.push({ type: 'hello', draft: null, revision: 0 });
    await harness.client.onPlanSelected('orm');
    harness.push({
      type: 'plan-change',
      draft: { plan_name: 'orm', plan_args: { num: 3 } },
      changed: ['num'],
      revision: 1,
      origin: 'mcp-agent',
    });
    await flushMicrotasks();
    expect(harness.deps.onAffordance).toHaveBeenLastCalledWith('orm');

    harness.deps.getDraft.mockResolvedValueOnce({
      draft: { plan_name: 'orm', plan_args: { num: 9 } },
      revision: 1,
    });
    await harness.client.onAffordanceClick();

    expect(harness.client.isBound()).toBe(true);
    expect(harness.getCollector()()).toEqual({ num: 9 });
    // No pending edit survives a fresh bind.
    const flushResult = await harness.client.flushNow();
    expect(flushResult).toEqual({ patched: false, revision: null });
    expect(harness.deps.patchDraft).not.toHaveBeenCalled();
  });

  test('a frame while already bound applies changed[] and flashes only those fields', async () => {
    harness.push({
      type: 'hello',
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 1,
    });
    harness.deps.getDraft.mockResolvedValueOnce({
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 1,
    });
    await harness.client.onPlanSelected('orm');
    expect(harness.client.isBound()).toBe(true);

    const numEl = harness.getCollector().fields.num.el;
    expect(numEl.classList.contains('agent-flash')).toBe(false);

    harness.push({
      type: 'change',
      draft: { plan_name: 'orm', plan_args: { num: 4 } },
      changed: ['num'],
      revision: 2,
      origin: 'mcp-agent',
    });
    await flushMicrotasks();

    expect(harness.getCollector()()).toEqual({ num: 4 });
    expect(numEl.classList.contains('agent-flash')).toBe(true);
    expect(harness.deps.onAgentEditNote).toHaveBeenCalledWith(['num']);
  });

  test('own-origin (echo) frames advance the baseline but skip apply and flash', async () => {
    harness.push({
      type: 'hello',
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 1,
    });
    harness.deps.getDraft.mockResolvedValueOnce({
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 1,
    });
    await harness.client.onPlanSelected('orm');

    const numEl = harness.getCollector().fields.num.el;
    const applyValuesSpy = vi.spyOn(harness.getCollector(), 'applyValues');

    harness.push({
      type: 'change',
      draft: { plan_name: 'orm', plan_args: { num: 99 } },
      changed: ['num'],
      revision: 2,
      origin: 'tab-1', // this tab's own PATCH echoing back.
    });
    await flushMicrotasks();

    expect(applyValuesSpy).not.toHaveBeenCalled();
    expect(numEl.classList.contains('agent-flash')).toBe(false);
    expect(harness.deps.onAgentEditNote).not.toHaveBeenCalled();
  });

  test('a clear frame while bound unbinds the form', async () => {
    harness.push({
      type: 'hello',
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 1,
    });
    harness.deps.getDraft.mockResolvedValueOnce({
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 1,
    });
    await harness.client.onPlanSelected('orm');
    expect(harness.client.isBound()).toBe(true);

    harness.push({
      type: 'clear',
      draft: null,
      changed: ['num'],
      revision: 2,
      origin: 'mcp-agent',
    });
    await flushMicrotasks();

    expect(harness.client.isBound()).toBe(false);
    expect(harness.deps.onBoundChange).toHaveBeenLastCalledWith(false);
  });

  test('discard-draft unbinds and calls DELETE /draft', async () => {
    harness.push({
      type: 'hello',
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 1,
    });
    harness.deps.getDraft.mockResolvedValueOnce({
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 1,
    });
    await harness.client.onPlanSelected('orm');
    expect(harness.client.isBound()).toBe(true);

    await harness.client.onDiscardClick();

    expect(harness.deps.deleteDraft).toHaveBeenCalledTimes(1);
    expect(harness.client.isBound()).toBe(false);
  });

  test('a failed DELETE /draft (sidecar-unreachable) leaves bound state consistent and surfaces the failure', async () => {
    harness.push({
      type: 'hello',
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 1,
    });
    harness.deps.getDraft.mockResolvedValueOnce({
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 1,
    });
    await harness.client.onPlanSelected('orm');
    expect(harness.client.isBound()).toBe(true);

    harness.deps.deleteDraft.mockRejectedValueOnce(new Error('sidecar unreachable'));

    await harness.client.onDiscardClick();

    // Still bound: the discard never actually happened server-side, so the
    // panel must not optimistically show an unbound (manual) form.
    expect(harness.client.isBound()).toBe(true);
    expect(harness.deps.onPatchRejected).toHaveBeenCalled();
  });
});

describe('createDraftClient — unknown-plan banner', () => {
  test('an unknown draft plan_name triggers exactly one /plans refetch, then a banner if still missing', async () => {
    const harness = makeHarness();
    harness.setKnownPlanNames(['orm']); // 'phantom' is not (yet) known.

    harness.push({ type: 'hello', draft: { plan_name: 'phantom', plan_args: {} }, revision: 1 });
    await flushMicrotasks();

    expect(harness.deps.refetchPlans).toHaveBeenCalledTimes(1);
    expect(harness.deps.onUnknownPlanBanner).toHaveBeenLastCalledWith('phantom');

    harness.client.destroy();
  });

  test('the banner clears once the plan becomes known after a refetch', async () => {
    const harness = makeHarness();
    harness.setKnownPlanNames(['orm']);
    harness.deps.refetchPlans.mockImplementation(async () => {
      harness.setKnownPlanNames(['orm', 'phantom']);
    });

    harness.push({ type: 'hello', draft: { plan_name: 'phantom', plan_args: {} }, revision: 1 });
    await flushMicrotasks();

    expect(harness.deps.onUnknownPlanBanner).toHaveBeenLastCalledWith(null);

    harness.client.destroy();
  });
});

describe('createDraftClient — pending-key rule and PATCH-back', () => {
  /** @type {any} */
  let harness;

  beforeEach(async () => {
    vi.useFakeTimers();
    harness = makeHarness();
    harness.push({
      type: 'hello',
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 1,
    });
    harness.deps.getDraft.mockResolvedValueOnce({
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 1,
    });
    await harness.client.onPlanSelected('orm');
  });

  afterEach(() => {
    harness.client.destroy();
    document.body.replaceChildren();
    vi.useRealTimers();
  });

  test('a real user input event marks the field pending and debounces a PATCH', async () => {
    const numInput = /** @type {HTMLInputElement} */ (
      harness.getCollector().fields.num.el.querySelector('input')
    );
    numInput.value = '9';
    numInput.dispatchEvent(new Event('input', { bubbles: true }));

    await vi.advanceTimersByTimeAsync(500);

    expect(harness.deps.patchDraft).toHaveBeenCalledTimes(1);
    const body = harness.deps.patchDraft.mock.calls[0][0];
    expect(body.client_id).toBe('tab-1');
    expect(body.expected_plan_name).toBe('orm');
    expect(body.plan_args_patch).toEqual({ num: 9 });
    expect(body.remove).toEqual([]);
  });

  test('applyValues (programmatic) never marks a field pending', async () => {
    harness.getCollector().applyValues({ num: 42 });

    await vi.advanceTimersByTimeAsync(1000);

    expect(harness.deps.patchDraft).not.toHaveBeenCalled();
  });

  test('blanking a field marks it pending and PATCHes it into remove[]', async () => {
    const spanInput = /** @type {HTMLInputElement} */ (
      harness.getCollector().fields.span.el.querySelector('input')
    );
    spanInput.value = '';
    spanInput.dispatchEvent(new Event('input', { bubbles: true }));

    await vi.advanceTimersByTimeAsync(500);

    expect(harness.deps.patchDraft).toHaveBeenCalledTimes(1);
    const body = harness.deps.patchDraft.mock.calls[0][0];
    expect(body.remove).toEqual(['span']);
    expect(body.plan_args_patch).toEqual({});
  });

  test('rapid successive edits to the same field debounce into a single PATCH', async () => {
    const numInput = /** @type {HTMLInputElement} */ (
      harness.getCollector().fields.num.el.querySelector('input')
    );
    for (const v of ['2', '3', '4']) {
      numInput.value = v;
      numInput.dispatchEvent(new Event('input', { bubbles: true }));
      await vi.advanceTimersByTimeAsync(100); // less than the debounce window
    }
    await vi.advanceTimersByTimeAsync(500);

    expect(harness.deps.patchDraft).toHaveBeenCalledTimes(1);
    expect(harness.deps.patchDraft.mock.calls[0][0].plan_args_patch).toEqual({ num: 4 });
  });

  test('a 409 from the flush PATCH drops the edit and resyncs', async () => {
    harness.deps.patchDraft.mockResolvedValueOnce({
      ok: false,
      status: 409,
      body: { code: 'plan_name_mismatch', detail: 'stale' },
    });
    harness.deps.getDraft.mockResolvedValueOnce({
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 2,
    });

    const numInput = /** @type {HTMLInputElement} */ (
      harness.getCollector().fields.num.el.querySelector('input')
    );
    numInput.value = '5';
    numInput.dispatchEvent(new Event('input', { bubbles: true }));

    const result = await harness.client.flushNow();

    expect(result).toEqual({ patched: false, revision: null });
    // Resynced to the fresh snapshot's value, discarding the dropped edit.
    expect(harness.getCollector()()).toEqual({ num: 1 });
    expect(harness.client.getLastAppliedRevision()).toBe(2);
  });

  test('a remote change frame on a still-pending key clears its pending status (no redundant echo PATCH)', async () => {
    const numInput = /** @type {HTMLInputElement} */ (
      harness.getCollector().fields.num.el.querySelector('input')
    );
    numInput.value = '2';
    numInput.dispatchEvent(new Event('input', { bubbles: true })); // marks 'num' pending; debounce scheduled.

    // Before the debounce fires, a remote edit lands on the SAME field.
    harness.push({
      type: 'change',
      draft: { plan_name: 'orm', plan_args: { num: 99 } },
      changed: ['num'],
      revision: 2,
      origin: 'mcp-agent',
    });
    await flushMicrotasks();
    expect(harness.getCollector()()).toEqual({ num: 99 }); // remote value wins.

    await vi.advanceTimersByTimeAsync(500); // let the (now-stale) debounce timer fire.

    expect(harness.deps.patchDraft).not.toHaveBeenCalled();
  });
});

describe('createDraftClient — launch pin resolution via flushNow', () => {
  test('a flush with pending edits pins the PATCH response revision', async () => {
    vi.useFakeTimers();
    const harness = makeHarness();
    harness.push({
      type: 'hello',
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 1,
    });
    harness.deps.getDraft.mockResolvedValueOnce({
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 1,
    });
    await harness.client.onPlanSelected('orm');

    harness.deps.patchDraft.mockResolvedValueOnce({
      ok: true,
      status: 200,
      body: { revision: 55, changed: ['num'], plan_name: 'orm' },
    });
    const numInput = /** @type {HTMLInputElement} */ (
      harness.getCollector().fields.num.el.querySelector('input')
    );
    numInput.value = '2';
    numInput.dispatchEvent(new Event('input', { bubbles: true }));

    const flushResult = await harness.client.flushNow();
    expect(flushResult).toEqual({ patched: true, revision: 55 });
    expect(resolvePinnedRevision(flushResult, harness.client.getLastAppliedRevision())).toBe(55);

    harness.client.destroy();
    vi.useRealTimers();
  });

  test('a flush with nothing pending falls back to the last-applied baseline', async () => {
    const harness = makeHarness();
    harness.push({
      type: 'hello',
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 7,
    });
    harness.deps.getDraft.mockResolvedValueOnce({
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 7,
    });
    await harness.client.onPlanSelected('orm');

    const flushResult = await harness.client.flushNow();
    expect(flushResult).toEqual({ patched: false, revision: null });
    expect(resolvePinnedRevision(flushResult, harness.client.getLastAppliedRevision())).toBe(7);

    harness.client.destroy();
  });
});

describe('createDraftClient — structural edits (form-change) mark pending, applyValues does not', () => {
  test('removing a channel-list chip marks it pending and PATCHes the removal', async () => {
    vi.useFakeTimers();
    const harness = makeHarness();
    harness.push({
      type: 'hello',
      draft: { plan_name: 'orm', plan_args: { correctors: ['HCM1'], num: 5 } },
      revision: 1,
    });
    harness.deps.getDraft.mockResolvedValueOnce({
      draft: { plan_name: 'orm', plan_args: { correctors: ['HCM1'], num: 5 } },
      revision: 1,
    });
    await harness.client.onPlanSelected('orm');
    expect(harness.client.isBound()).toBe(true);

    const listEl = harness.getCollector().fields.correctors.el.querySelector('.channel-list');
    listEl.querySelector('.chan-x').click();

    await vi.advanceTimersByTimeAsync(500);

    expect(harness.deps.patchDraft).toHaveBeenCalledTimes(1);
    const body = harness.deps.patchDraft.mock.calls[0][0];
    expect(body.remove).toEqual(['correctors']);

    harness.client.destroy();
    vi.useRealTimers();
  });

  test('clicking a segmented option marks it pending and PATCHes the new value', async () => {
    vi.useFakeTimers();
    const harness = makeHarness({}, SEGMENTED_SCHEMA);
    harness.push({
      type: 'hello',
      draft: { plan_name: 'orm', plan_args: { sweep: 'bidirectional' } },
      revision: 1,
    });
    harness.deps.getDraft.mockResolvedValueOnce({
      draft: { plan_name: 'orm', plan_args: { sweep: 'bidirectional' } },
      revision: 1,
    });
    await harness.client.onPlanSelected('orm');
    expect(harness.client.isBound()).toBe(true);

    const options = harness.getCollector().fields.sweep.el.querySelectorAll('.segmented-option');
    options[1].click(); // monodirectional

    await vi.advanceTimersByTimeAsync(500);

    expect(harness.deps.patchDraft).toHaveBeenCalledTimes(1);
    const body = harness.deps.patchDraft.mock.calls[0][0];
    expect(body.plan_args_patch).toEqual({ sweep: 'monodirectional' });

    harness.client.destroy();
    vi.useRealTimers();
  });

  test('adding then removing a table row marks it pending and PATCHes each time', async () => {
    vi.useFakeTimers();
    const harness = makeHarness({}, TABLE_SCHEMA);
    harness.push({ type: 'hello', draft: { plan_name: 'orm', plan_args: {} }, revision: 1 });
    harness.deps.getDraft.mockResolvedValueOnce({
      draft: { plan_name: 'orm', plan_args: {} },
      revision: 1,
    });
    await harness.client.onPlanSelected('orm');
    expect(harness.client.isBound()).toBe(true);

    const axesEl = harness.getCollector().fields.axes.el;
    axesEl.querySelector('.table-add').click(); // second (now two) blank rows
    const rows = axesEl.querySelectorAll('.obj-table tbody tr');
    const inputs = rows[0].querySelectorAll('input');
    inputs[0].value = 'QF1';
    inputs[0].dispatchEvent(new Event('input', { bubbles: true }));
    inputs[1].value = '5';
    inputs[1].dispatchEvent(new Event('input', { bubbles: true }));

    await vi.advanceTimersByTimeAsync(500);

    expect(harness.deps.patchDraft).toHaveBeenCalledTimes(1);
    expect(harness.deps.patchDraft.mock.calls[0][0].plan_args_patch).toEqual({
      axes: [{ setpoint: 'QF1', num_points: 5 }],
    });

    // Now remove that row -- another structural form-change, another PATCH.
    axesEl.querySelector('.row-x').click();
    await vi.advanceTimersByTimeAsync(500);

    expect(harness.deps.patchDraft).toHaveBeenCalledTimes(2);
    expect(harness.deps.patchDraft.mock.calls[1][0].remove).toEqual(['axes']);

    harness.client.destroy();
    vi.useRealTimers();
  });

  test('a programmatic applyValues on a container field never marks it pending', async () => {
    vi.useFakeTimers();
    const harness = makeHarness({}, TABLE_SCHEMA);
    harness.push({ type: 'hello', draft: { plan_name: 'orm', plan_args: {} }, revision: 1 });
    harness.deps.getDraft.mockResolvedValueOnce({
      draft: { plan_name: 'orm', plan_args: {} },
      revision: 1,
    });
    await harness.client.onPlanSelected('orm');

    harness.getCollector().applyValues({ axes: [{ setpoint: 'QD1', num_points: 3 }] });

    await vi.advanceTimersByTimeAsync(1000);

    expect(harness.deps.patchDraft).not.toHaveBeenCalled();

    harness.client.destroy();
    vi.useRealTimers();
  });
});

describe('createDraftClient — removed keys clear on apply (not just added/changed)', () => {
  test('a change frame whose changed[] key is no longer in draftArgs blanks that field', async () => {
    const harness = makeHarness();
    harness.push({
      type: 'hello',
      draft: { plan_name: 'orm', plan_args: { num: 5, span: 2 } },
      revision: 1,
    });
    harness.deps.getDraft.mockResolvedValueOnce({
      draft: { plan_name: 'orm', plan_args: { num: 5, span: 2 } },
      revision: 1,
    });
    await harness.client.onPlanSelected('orm');
    expect(harness.getCollector()()).toEqual({ num: 5, span: 2 });

    // The agent removed span: the new draft no longer carries it, but it's
    // still named in changed[].
    harness.push({
      type: 'change',
      draft: { plan_name: 'orm', plan_args: { num: 5 } },
      changed: ['span'],
      revision: 2,
      origin: 'mcp-agent',
    });
    await flushMicrotasks();

    expect(harness.getCollector()()).toEqual({ num: 5 });
  });

  test('a resync (e.g. after a 409) clears a field absent from the fresh snapshot', async () => {
    vi.useFakeTimers();
    const harness = makeHarness();
    harness.push({
      type: 'hello',
      draft: { plan_name: 'orm', plan_args: { num: 5, span: 2 } },
      revision: 1,
    });
    harness.deps.getDraft.mockResolvedValueOnce({
      draft: { plan_name: 'orm', plan_args: { num: 5, span: 2 } },
      revision: 1,
    });
    await harness.client.onPlanSelected('orm');
    expect(harness.getCollector()()).toEqual({ num: 5, span: 2 });

    // 409 on the next flush -> resync to a snapshot that no longer has span.
    harness.deps.patchDraft.mockResolvedValueOnce({
      ok: false,
      status: 409,
      body: { code: 'plan_name_mismatch' },
    });
    harness.deps.getDraft.mockResolvedValueOnce({
      draft: { plan_name: 'orm', plan_args: { num: 5 } },
      revision: 2,
    });

    const numInput = /** @type {HTMLInputElement} */ (
      harness.getCollector().fields.num.el.querySelector('input')
    );
    numInput.value = '6';
    numInput.dispatchEvent(new Event('input', { bubbles: true }));

    await harness.client.flushNow();

    // span is gone from the resynced snapshot -- it must be cleared, not
    // left showing its stale prior value.
    expect(harness.getCollector()()).toEqual({ num: 5 });

    harness.client.destroy();
    vi.useRealTimers();
  });
});

describe('createDraftClient — flush coalesces edits added mid-flight', () => {
  test('an edit landing while a PATCH is in flight is drained by the same flush, and pins its revision', async () => {
    const harness = makeHarness();
    harness.push({
      type: 'hello',
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 1,
    });
    harness.deps.getDraft.mockResolvedValueOnce({
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 1,
    });
    await harness.client.onPlanSelected('orm');

    /** @type {(value: any) => void} */
    let resolveFirstPatch = () => {};
    const firstPatch = new Promise((resolve) => {
      resolveFirstPatch = resolve;
    });
    harness.deps.patchDraft.mockReturnValueOnce(firstPatch).mockResolvedValueOnce({
      ok: true,
      status: 200,
      body: { revision: 20, changed: ['span'], plan_name: 'orm' },
    });

    const numInput = /** @type {HTMLInputElement} */ (
      harness.getCollector().fields.num.el.querySelector('input')
    );
    numInput.value = '2';
    numInput.dispatchEvent(new Event('input', { bubbles: true }));

    const flushPromise = harness.client.flushNow();
    // A second edit lands on a DIFFERENT field while the first PATCH is
    // still in flight (its promise hasn't resolved yet).
    const spanInput = /** @type {HTMLInputElement} */ (
      harness.getCollector().fields.span.el.querySelector('input')
    );
    spanInput.value = '3';
    spanInput.dispatchEvent(new Event('input', { bubbles: true }));

    resolveFirstPatch({
      ok: true,
      status: 200,
      body: { revision: 10, changed: ['num'], plan_name: 'orm' },
    });
    const result = await flushPromise;

    expect(harness.deps.patchDraft).toHaveBeenCalledTimes(2);
    expect(harness.deps.patchDraft.mock.calls[0][0].plan_args_patch).toEqual({ num: 2 });
    expect(harness.deps.patchDraft.mock.calls[1][0].plan_args_patch).toEqual({ span: 3 });
    // The mid-flight edit's own PATCH revision is what gets pinned.
    expect(result).toEqual({ patched: true, revision: 20 });

    harness.client.destroy();
  });
});

describe('createDraftClient — 422 keeps the value and surfaces the rejection, no resync', () => {
  test('a 422 does not resync and reports the field-scoped detail', async () => {
    vi.useFakeTimers();
    const harness = makeHarness();
    harness.push({
      type: 'hello',
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 1,
    });
    harness.deps.getDraft.mockResolvedValueOnce({
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 1,
    });
    await harness.client.onPlanSelected('orm');

    harness.deps.patchDraft.mockResolvedValueOnce({
      ok: false,
      status: 422,
      body: { detail: { field: 'num', error: 'value is not a valid integer' } },
    });

    const numInput = /** @type {HTMLInputElement} */ (
      harness.getCollector().fields.num.el.querySelector('input')
    );
    numInput.value = '999';
    numInput.dispatchEvent(new Event('input', { bubbles: true }));

    await vi.advanceTimersByTimeAsync(500);

    expect(harness.deps.onPatchRejected).toHaveBeenCalledWith({
      field: 'num',
      error: 'value is not a valid integer',
    });
    // No resync: getDraft was only ever called once, for the initial bind.
    expect(harness.deps.getDraft).toHaveBeenCalledTimes(1);
    // The operator's typed value is left exactly as-is.
    expect(numInput.value).toBe('999');

    harness.client.destroy();
    vi.useRealTimers();
  });

  test('a refused edit is held until a later PATCH of it lands, and is never re-sent on its own', async () => {
    vi.useFakeTimers();
    const harness = makeHarness();
    harness.push({
      type: 'hello',
      draft: { plan_name: 'orm', plan_args: { num: 4 } },
      revision: 1,
    });
    harness.deps.getDraft.mockResolvedValueOnce({
      draft: { plan_name: 'orm', plan_args: { num: 4 } },
      revision: 1,
    });
    await harness.client.onPlanSelected('orm');
    expect(harness.client.getRefusedEdit()).toBeNull();

    harness.deps.patchDraft.mockResolvedValueOnce({
      ok: false,
      status: 422,
      body: { detail: { field: 'num', error: 'Input should be less than or equal to 50' } },
    });
    const numInput = /** @type {HTMLInputElement} */ (
      harness.getCollector().fields.num.el.querySelector('input')
    );
    numInput.value = '999';
    numInput.dispatchEvent(new Event('input', { bubbles: true }));
    await vi.advanceTimersByTimeAsync(500);

    // What an enqueue does next: flush (nothing is pending), then ask.
    const flushResult = await harness.client.flushNow();
    expect(flushResult).toEqual({ patched: false, revision: null });
    expect(harness.deps.patchDraft).toHaveBeenCalledTimes(1);
    expect(harness.client.getRefusedEdit()).toBe('num: Input should be less than or equal to 50');

    // The operator corrects the value; the bridge takes it.
    numInput.value = '6';
    numInput.dispatchEvent(new Event('input', { bubbles: true }));
    const corrected = await harness.client.flushNow();
    expect(corrected.patched).toBe(true);
    expect(harness.client.getRefusedEdit()).toBeNull();

    harness.client.destroy();
    vi.useRealTimers();
  });
});

describe('createDraftClient — cross-plan rebind reuses selectPlan (reentrancy)', () => {
  test('a plan-change frame while bound calls selectPlan exactly once, which re-enters onPlanSelected and binds', async () => {
    let renderedName = /** @type {string|null} */ (null);
    // `ref` sidesteps the forward-reference: `selectPlan` is only ever
    // *invoked* after `makeHarness` returns and `ref.harness` is set, but it
    // must close over something already in scope at definition time.
    const ref = /** @type {{ harness?: any }} */ ({});
    const harness = makeHarness({
      selectPlan: vi.fn(async (/** @type {string} */ name) => {
        renderedName = name;
        await ref.harness.client.onPlanSelected(name);
      }),
    });
    ref.harness = harness;

    // Not a once-mock: the first-open hello below legitimately auto-switches
    // (shouldAutoSwitch's first-ever-reset rule), whose re-entrant selectPlan
    // performs its own bind fetch alongside the explicit selection's.
    harness.deps.getDraft.mockResolvedValue({
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 1,
    });
    harness.push({
      type: 'hello',
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 1,
    });
    await settleAsyncWork();
    await harness.client.onPlanSelected('orm');
    expect(harness.client.isBound()).toBe(true);
    harness.deps.selectPlan.mockClear();

    harness.deps.getDraft.mockResolvedValue({
      draft: { plan_name: 'grid_scan', plan_args: { num: 2 } },
      revision: 2,
    });
    harness.push({
      type: 'plan-change',
      draft: { plan_name: 'grid_scan', plan_args: { num: 2 } },
      changed: ['num'],
      revision: 2,
      origin: 'mcp-agent',
    });
    await settleAsyncWork();

    expect(harness.deps.selectPlan).toHaveBeenCalledTimes(1);
    expect(harness.deps.selectPlan).toHaveBeenCalledWith('grid_scan');
    expect(renderedName).toBe('grid_scan');
    expect(harness.client.isBound()).toBe(true);
    expect(harness.getCollector()()).toEqual({ num: 2 });

    harness.client.destroy();
  });
});

describe('createDraftClient — agent auto-switch wiring', () => {
  afterEach(() => {
    document.body.replaceChildren();
  });

  /** A harness whose selectPlan re-enters onPlanSelected, like the real panel. */
  function makeReentrantHarness() {
    const ref = /** @type {{ harness?: any }} */ ({});
    const harness = makeHarness({
      selectPlan: vi.fn(async (/** @type {string} */ name) => {
        await ref.harness.client.onPlanSelected(name);
      }),
    });
    ref.harness = harness;
    return harness;
  }

  test('an unbound agent frame auto-switches via deps.selectPlan and flashes ALL applied keys (not changed[])', async () => {
    const harness = makeReentrantHarness();
    harness.push({ type: 'hello', draft: null, revision: 0 });
    await harness.client.onPlanSelected('grid_scan');
    expect(harness.deps.selectPlan).not.toHaveBeenCalled();

    const draft = {
      plan_name: 'orm',
      plan_args: { num: 4, span: 1.5 },
      updated_by: 'mcp-agent',
      updated_at: T1,
    };
    harness.deps.getDraft.mockResolvedValue({ draft, revision: 1 });
    harness.push({ type: 'change', draft, changed: ['num'], revision: 1, origin: 'mcp-agent' });
    await settleAsyncWork();

    expect(harness.deps.selectPlan).toHaveBeenCalledTimes(1);
    expect(harness.deps.selectPlan).toHaveBeenCalledWith('orm');
    expect(harness.client.isBound()).toBe(true);
    // The whole applied arg set flashes — the frame's changed[] named only
    // 'num', but span is agent-authored content newly on screen too.
    expect(harness.getCollector().fields.num.el.classList.contains('agent-flash')).toBe(true);
    expect(harness.getCollector().fields.span.el.classList.contains('agent-flash')).toBe(true);

    harness.client.destroy();
  });

  test('an operator-tab-origin frame never auto-switches (echo or foreign UUID)', async () => {
    const harness = makeReentrantHarness();
    harness.push({ type: 'hello', draft: null, revision: 0 });
    await harness.client.onPlanSelected('grid_scan');

    const otherTab = 'b1c2d3e4-0000-4000-8000-000000000000';
    harness.push({
      type: 'change',
      draft: { plan_name: 'orm', plan_args: { num: 4 }, updated_by: otherTab, updated_at: T1 },
      changed: ['num'],
      revision: 1,
      origin: otherTab,
    });
    await settleAsyncWork();
    expect(harness.deps.selectPlan).not.toHaveBeenCalled();

    // Own-origin echo likewise never switches.
    harness.push({
      type: 'change',
      draft: { plan_name: 'orm', plan_args: { num: 5 }, updated_by: 'tab-1', updated_at: T2 },
      changed: ['num'],
      revision: 2,
      origin: 'tab-1',
    });
    await settleAsyncWork();
    expect(harness.deps.selectPlan).not.toHaveBeenCalled();

    harness.client.destroy();
  });

  test('an unbound manual edit sets formDirty: no PATCH, no switch, banner decision exposed; re-selection clears it', async () => {
    const harness = makeReentrantHarness();
    harness.push({ type: 'hello', draft: null, revision: 0 });
    await harness.client.onPlanSelected('grid_scan');
    expect(harness.client.getAgentDraftBannerPlan()).toBeNull();

    // Unbound manual edit: dirties the form, never schedules a PATCH.
    const numInput = /** @type {HTMLInputElement} */ (
      harness.getCollector().fields.num.el.querySelector('input')
    );
    numInput.value = '7';
    numInput.dispatchEvent(new Event('input', { bubbles: true }));
    await settleAsyncWork();
    expect(harness.deps.patchDraft).not.toHaveBeenCalled();

    const draft = {
      plan_name: 'orm',
      plan_args: { num: 4 },
      updated_by: 'mcp-agent',
      updated_at: T1,
    };
    harness.push({ type: 'change', draft, changed: ['num'], revision: 1, origin: 'mcp-agent' });
    await settleAsyncWork();

    // Dirty form: the switch is suppressed, the banner decision is exposed.
    expect(harness.deps.selectPlan).not.toHaveBeenCalled();
    expect(harness.client.getAgentDraftBannerPlan()).toBe('orm');

    // Re-selecting a plan abandons the manual edits and clears formDirty, so
    // the next agent frame switches again.
    harness.deps.getDraft.mockResolvedValue({ draft: null, revision: 1 });
    await harness.client.onPlanSelected('grid_scan');
    expect(harness.client.getAgentDraftBannerPlan()).toBeNull();
    const draft2 = {
      plan_name: 'orm',
      plan_args: { num: 5 },
      updated_by: 'mcp-agent',
      updated_at: T2,
    };
    harness.deps.getDraft.mockResolvedValue({ draft: draft2, revision: 2 });
    harness.push({
      type: 'change',
      draft: draft2,
      changed: ['num'],
      revision: 2,
      origin: 'mcp-agent',
    });
    await settleAsyncWork();
    expect(harness.deps.selectPlan).toHaveBeenCalledWith('orm');
    expect(harness.client.isBound()).toBe(true);

    harness.client.destroy();
  });

  test('a first-open hello with a draft present auto-switches and flashes the applied args', async () => {
    const harness = makeReentrantHarness();
    const draft = {
      plan_name: 'orm',
      plan_args: { num: 3 },
      updated_by: 'mcp-agent',
      updated_at: T1,
    };
    harness.deps.getDraft.mockResolvedValue({ draft, revision: 2 });
    harness.push({ type: 'hello', draft, revision: 2 });
    await settleAsyncWork();

    expect(harness.deps.selectPlan).toHaveBeenCalledTimes(1);
    expect(harness.deps.selectPlan).toHaveBeenCalledWith('orm');
    expect(harness.client.isBound()).toBe(true);
    expect(harness.getCollector().fields.num.el.classList.contains('agent-flash')).toBe(true);

    harness.client.destroy();
  });

  test('a reconnect hello repeating an already-seen updated_at does not re-switch', async () => {
    const harness = makeReentrantHarness();
    const draft = {
      plan_name: 'orm',
      plan_args: { num: 3 },
      updated_by: 'mcp-agent',
      updated_at: T1,
    };
    harness.deps.getDraft.mockResolvedValue({ draft, revision: 2 });
    harness.push({ type: 'hello', draft, revision: 2 });
    await settleAsyncWork();
    expect(harness.deps.selectPlan).toHaveBeenCalledTimes(1);

    // The operator navigates away; a reconnect hello re-carries the SAME
    // updated_at — a routine reconnect, not new agent work: no switch-back.
    harness.deps.getDraft.mockResolvedValue({ draft: null, revision: 2 });
    await harness.client.onPlanSelected('grid_scan');
    harness.deps.selectPlan.mockClear();
    harness.deps.getDraft.mockResolvedValue({ draft, revision: 2 });
    harness.push({ type: 'hello', draft, revision: 2 });
    await settleAsyncWork();
    expect(harness.deps.selectPlan).not.toHaveBeenCalled();

    harness.client.destroy();
  });

  test('an unknown draft plan never switches (banner path instead)', async () => {
    const harness = makeReentrantHarness();
    harness.setKnownPlanNames(['orm']);
    harness.push({
      type: 'hello',
      draft: { plan_name: 'phantom', plan_args: {}, updated_by: 'mcp-agent', updated_at: T1 },
      revision: 1,
    });
    await settleAsyncWork();
    expect(harness.deps.selectPlan).not.toHaveBeenCalled();
    expect(harness.deps.onUnknownPlanBanner).toHaveBeenLastCalledWith('phantom');

    harness.client.destroy();
  });
});

describe('createDraftClient — agent-draft banner (declarative UI)', () => {
  afterEach(() => {
    document.body.replaceChildren();
  });

  /**
   * A harness whose onAgentDraftBanner renders the real banner DOM into a
   * live container via buildAgentDraftBanner, wired exactly like panel.js:
   * removed on null, rebuilt from the plan name otherwise, with the view
   * action re-entering deps.selectPlan (which re-enters onPlanSelected, like
   * the real panel's selectPlan).
   */
  function makeBannerHarness() {
    const bannerEl = document.createElement('div');
    bannerEl.hidden = true;
    document.body.appendChild(bannerEl);
    const ref = /** @type {{ harness?: any }} */ ({});
    const harness = makeHarness({
      selectPlan: vi.fn(async (/** @type {string} */ name) => {
        await ref.harness.client.onPlanSelected(name);
      }),
      onAgentDraftBanner: vi.fn((/** @type {string|null} */ planName) => {
        if (planName === null) {
          bannerEl.hidden = true;
          bannerEl.replaceChildren();
          return;
        }
        bannerEl.replaceChildren(
          buildAgentDraftBanner(document, planName, (/** @type {string} */ name) => {
            void ref.harness.deps.selectPlan(name);
          })
        );
        bannerEl.hidden = false;
      }),
    });
    ref.harness = harness;
    return { harness, bannerEl };
  }

  /**
   * Arm the banner predicate: viewing grid_scan with a dirty (unbound) form
   * when an agent draft lands on orm.
   *
   * @param {any} harness
   */
  async function armBanner(harness) {
    harness.push({ type: 'hello', draft: null, revision: 0 });
    await harness.client.onPlanSelected('grid_scan');
    const numInput = /** @type {HTMLInputElement} */ (
      harness.getCollector().fields.num.el.querySelector('input')
    );
    numInput.value = '7';
    numInput.dispatchEvent(new Event('input', { bubbles: true })); // formDirty
    const draft = {
      plan_name: 'orm',
      plan_args: { num: 4 },
      updated_by: 'mcp-agent',
      updated_at: T1,
    };
    harness.deps.getDraft.mockResolvedValue({ draft, revision: 1 });
    harness.push({ type: 'change', draft, changed: ['num'], revision: 1, origin: 'mcp-agent' });
    await settleAsyncWork();
  }

  test('dirty form + agent draft on another plan → banner appears with the plan name', async () => {
    const { harness, bannerEl } = makeBannerHarness();
    await armBanner(harness);

    expect(harness.deps.onAgentDraftBanner).toHaveBeenLastCalledWith('orm');
    expect(bannerEl.hidden).toBe(false);
    expect(bannerEl.textContent).toContain('agent drafted orm');
    const viewBtn = /** @type {HTMLButtonElement|null} */ (
      bannerEl.querySelector('button.agent-draft-banner-view')
    );
    expect(viewBtn).not.toBeNull();
    if (!viewBtn) throw new Error('unreachable: view button asserted non-null');
    expect(viewBtn.dataset.planName).toBe('orm');
    // No auto-switch happened — the banner is precisely its dirty-form complement.
    expect(harness.deps.selectPlan).not.toHaveBeenCalled();

    harness.client.destroy();
  });

  test('the banner survives a re-render: another unbound frame apply with the predicate still true', async () => {
    const { harness, bannerEl } = makeBannerHarness();
    await armBanner(harness);

    const draft2 = {
      plan_name: 'orm',
      plan_args: { num: 5 },
      updated_by: 'mcp-agent',
      updated_at: T2,
    };
    harness.deps.getDraft.mockResolvedValue({ draft: draft2, revision: 2 });
    harness.push({
      type: 'change',
      draft: draft2,
      changed: ['num'],
      revision: 2,
      origin: 'mcp-agent',
    });
    await settleAsyncWork();

    expect(harness.deps.onAgentDraftBanner).toHaveBeenLastCalledWith('orm');
    expect(bannerEl.hidden).toBe(false);
    expect(bannerEl.textContent).toContain('agent drafted orm');

    harness.client.destroy();
  });

  test('the banner disappears when the draft is cleared (null draft frame)', async () => {
    const { harness, bannerEl } = makeBannerHarness();
    await armBanner(harness);
    expect(bannerEl.hidden).toBe(false);

    harness.push({ type: 'clear', draft: null, revision: 2, origin: 'mcp-agent' });
    await settleAsyncWork();

    expect(harness.deps.onAgentDraftBanner).toHaveBeenLastCalledWith(null);
    expect(bannerEl.hidden).toBe(true);
    expect(bannerEl.childNodes).toHaveLength(0);

    harness.client.destroy();
  });

  test('the banner disappears on navigate-to-draft (onPlanSelected to the drafted plan)', async () => {
    const { harness, bannerEl } = makeBannerHarness();
    await armBanner(harness);
    expect(bannerEl.hidden).toBe(false);

    await harness.client.onPlanSelected('orm');

    expect(harness.deps.onAgentDraftBanner).toHaveBeenLastCalledWith(null);
    expect(bannerEl.hidden).toBe(true);
    // Selecting the drafted plan binds (the draft names it), which is what
    // makes the predicate — and hence the banner — go false for good.
    expect(harness.client.isBound()).toBe(true);
    expect(harness.client.getAgentDraftBannerPlan()).toBeNull();

    harness.client.destroy();
  });

  test('clicking the view action calls selectPlan with the draft plan name and self-clears', async () => {
    const { harness, bannerEl } = makeBannerHarness();
    await armBanner(harness);

    const viewBtn = /** @type {HTMLButtonElement} */ (
      bannerEl.querySelector('button.agent-draft-banner-view')
    );
    viewBtn.click();
    await settleAsyncWork();

    expect(harness.deps.selectPlan).toHaveBeenCalledTimes(1);
    expect(harness.deps.selectPlan).toHaveBeenCalledWith('orm');
    // selectPlan → onPlanSelected('orm') binds and clears formDirty, so the
    // banner predicate goes false and the banner removes itself.
    expect(harness.client.isBound()).toBe(true);
    expect(harness.deps.onAgentDraftBanner).toHaveBeenLastCalledWith(null);
    expect(bannerEl.hidden).toBe(true);

    harness.client.destroy();
  });

  test('the passive affordance is suppressed while the banner is active', async () => {
    const { harness } = makeBannerHarness();
    await armBanner(harness);

    expect(harness.deps.onAgentDraftBanner).toHaveBeenLastCalledWith('orm');
    expect(harness.deps.onAffordance).toHaveBeenLastCalledWith(null);
    expect(harness.deps.onAffordance).not.toHaveBeenCalledWith('orm');

    harness.client.destroy();
  });

  test('dirtying the form AFTER the agent draft landed surfaces the banner immediately', async () => {
    const { harness, bannerEl } = makeBannerHarness();
    // Agent draft exists on orm, but the operator navigates to grid_scan
    // with a clean form (a navigate-away after the auto-switch already
    // happened) — no banner yet.
    const draft = {
      plan_name: 'orm',
      plan_args: { num: 4 },
      updated_by: 'mcp-agent',
      updated_at: T1,
    };
    harness.deps.getDraft.mockResolvedValue({ draft, revision: 1 });
    harness.push({ type: 'hello', draft, revision: 1 });
    await settleAsyncWork();
    await harness.client.onPlanSelected('grid_scan');
    expect(harness.deps.onAgentDraftBanner).toHaveBeenLastCalledWith(null);

    // The operator's first manual edit arms formDirty — the banner must
    // appear at the flip, not wait for the next frame.
    const numInput = /** @type {HTMLInputElement} */ (
      harness.getCollector().fields.num.el.querySelector('input')
    );
    numInput.value = '7';
    numInput.dispatchEvent(new Event('input', { bubbles: true }));

    expect(harness.deps.onAgentDraftBanner).toHaveBeenLastCalledWith('orm');
    expect(bannerEl.hidden).toBe(false);

    harness.client.destroy();
  });
});

describe('buildAgentDraftBanner', () => {
  test('renders the note and view action; the click callback receives the plan name', () => {
    const onView = vi.fn();
    const frag = buildAgentDraftBanner(document, 'orm', onView);
    const host = document.createElement('div');
    host.appendChild(frag);

    expect(host.textContent).toContain('agent drafted orm');
    const btn = /** @type {HTMLButtonElement|null} */ (
      host.querySelector('button.agent-draft-banner-view')
    );
    expect(btn).not.toBeNull();
    if (!btn) throw new Error('unreachable: button asserted non-null');
    expect(btn.dataset.planName).toBe('orm');
    btn.click();
    expect(onView).toHaveBeenCalledWith('orm');
  });

  test('an HTML-bearing plan name never becomes markup — text node only', () => {
    const evil = '<img src=x onerror=alert(1)>';
    const frag = buildAgentDraftBanner(document, evil, vi.fn());
    const host = document.createElement('div');
    host.appendChild(frag);

    expect(host.querySelector('img')).toBeNull();
    expect(host.textContent).toContain(`agent drafted ${evil}`);
    const btn = /** @type {HTMLButtonElement|null} */ (
      host.querySelector('button.agent-draft-banner-view')
    );
    expect(btn).not.toBeNull();
    if (!btn) throw new Error('unreachable: button asserted non-null');
    expect(btn.dataset.planName).toBe(evil);
  });
});

describe('createDraftClient — orchestrator-level revision gap', () => {
  test('a frame arriving at last+3 triggers a GET /draft resync and resets the baseline to the snapshot', async () => {
    const harness = makeHarness();
    harness.push({
      type: 'hello',
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 1,
    });
    harness.deps.getDraft.mockResolvedValueOnce({
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 1,
    });
    await harness.client.onPlanSelected('orm');
    expect(harness.deps.getDraft).toHaveBeenCalledTimes(1);

    harness.deps.getDraft.mockResolvedValueOnce({
      draft: { plan_name: 'orm', plan_args: { num: 9 } },
      revision: 4,
    });
    harness.push({
      type: 'change',
      draft: { plan_name: 'orm', plan_args: { num: 9 } },
      changed: ['num'],
      revision: 4, // last applied is 1; 4 > 1 + 1 -> gap.
      origin: 'mcp-agent',
    });
    await flushMicrotasks();

    expect(harness.deps.getDraft).toHaveBeenCalledTimes(2);
    expect(harness.client.getLastAppliedRevision()).toBe(4);
    expect(harness.getCollector()()).toEqual({ num: 9 });

    harness.client.destroy();
  });
});

describe('createDraftClient — resync epoch guards a late-resolving fetch', () => {
  test('a slow resync that resolves after a newer one does not clobber the newer state', async () => {
    const harness = makeHarness();
    harness.push({
      type: 'hello',
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 1,
    });
    harness.deps.getDraft.mockResolvedValueOnce({
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 1,
    });
    await harness.client.onPlanSelected('orm');
    expect(harness.client.isBound()).toBe(true);

    /** @type {(value: any) => void} */
    let resolveFirst = () => {};
    const firstPromise = new Promise((resolve) => {
      resolveFirst = resolve;
    });
    harness.deps.getDraft
      .mockReturnValueOnce(firstPromise)
      .mockResolvedValueOnce({ draft: { plan_name: 'orm', plan_args: { num: 2 } }, revision: 5 });

    const firstResyncPromise = harness.client.resync(); // epoch N, stays pending
    const secondResyncPromise = harness.client.resync(); // epoch N+1, resolves immediately

    await secondResyncPromise;
    expect(harness.client.getLastAppliedRevision()).toBe(5);
    expect(harness.getCollector()()).toEqual({ num: 2 });

    // The first (now-superseded) fetch finally resolves, with an OLDER
    // revision than the one already applied -- it must be discarded, not
    // reset the baseline backward.
    resolveFirst({ draft: { plan_name: 'orm', plan_args: { num: 99 } }, revision: 3 });
    await firstResyncPromise;

    expect(harness.client.getLastAppliedRevision()).toBe(5);
    expect(harness.getCollector()()).toEqual({ num: 2 });

    harness.client.destroy();
  });

  test('a hello frame arriving mid-fetch invalidates an in-flight fetch (bridge-restart-safe)', async () => {
    const harness = makeHarness();
    harness.push({
      type: 'hello',
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 1,
    });
    harness.deps.getDraft.mockResolvedValueOnce({
      draft: { plan_name: 'orm', plan_args: { num: 1 } },
      revision: 1,
    });
    await harness.client.onPlanSelected('orm');
    expect(harness.client.isBound()).toBe(true);

    /** @type {(value: any) => void} */
    let resolveSlowFetch = () => {};
    const slowFetch = new Promise((resolve) => {
      resolveSlowFetch = resolve;
    });
    harness.deps.getDraft.mockReturnValueOnce(slowFetch);

    // Start a resync whose GET /draft never resolves yet.
    const resyncPromise = harness.client.resync();

    // While that fetch is still in flight, the bridge restarts: a hello
    // frame arrives with a LOW revision (the process-lifetime counter reset).
    // A hello is itself a baseline reset and must invalidate the earlier
    // in-flight fetch's epoch, even though that fetch was never routed
    // through reduceFrame at all.
    harness.push({
      type: 'hello',
      draft: { plan_name: 'orm', plan_args: { num: 7 } },
      revision: 2,
    });
    await flushMicrotasks();

    expect(harness.client.getLastAppliedRevision()).toBe(2);
    expect(harness.getCollector()()).toEqual({ num: 7 });

    // The slow fetch that started BEFORE the hello finally resolves,
    // carrying a revision that would look "newer" than the post-restart
    // counter -- it must be discarded, not clobber the hello's baseline.
    resolveSlowFetch({ draft: { plan_name: 'orm', plan_args: { num: 999 } }, revision: 50 });
    await resyncPromise;

    expect(harness.client.getLastAppliedRevision()).toBe(2);
    expect(harness.getCollector()()).toEqual({ num: 7 });

    harness.client.destroy();
  });
});

describe('createSSEConnection', () => {
  /** @returns {{FakeES: any, instances: any[]}} */
  function makeFakeEventSource() {
    const FakeES = fakeEventSourceClass();
    return { FakeES, instances: FakeES.opened };
  }

  test('reconnects with capped exponential backoff on repeated errors', () => {
    vi.useFakeTimers();
    const { FakeES, instances } = makeFakeEventSource();
    const conn = createSSEConnection('/draft/events', {
      onFrame: vi.fn(),
      EventSourceCtor: FakeES,
    });

    expect(instances).toHaveLength(1);
    instances[0].onerror();
    expect(instances[0].closed).toBe(true);

    vi.advanceTimersByTime(999);
    expect(instances).toHaveLength(1);
    vi.advanceTimersByTime(1);
    expect(instances).toHaveLength(2); // first backoff: 1000ms

    instances[1].onerror();
    vi.advanceTimersByTime(1999);
    expect(instances).toHaveLength(2);
    vi.advanceTimersByTime(1);
    expect(instances).toHaveLength(3); // second backoff: 2000ms

    instances[2].onerror();
    vi.advanceTimersByTime(3999);
    expect(instances).toHaveLength(3);
    vi.advanceTimersByTime(1);
    expect(instances).toHaveLength(4); // third backoff: 4000ms

    conn.close();
    vi.useRealTimers();
  });

  test('backoff caps at 15s', () => {
    vi.useFakeTimers();
    const { FakeES, instances } = makeFakeEventSource();
    const conn = createSSEConnection('/draft/events', {
      onFrame: vi.fn(),
      EventSourceCtor: FakeES,
    });

    // Walk the uncapped doubling sequence (1s, 2s, 4s, 8s) — each iteration
    // errors the latest instance and advances exactly that step's delay so
    // the next `connect()` actually fires before erroring again.
    for (const delay of [1000, 2000, 4000, 8000]) {
      instances[instances.length - 1].onerror();
      vi.advanceTimersByTime(delay);
    }
    expect(instances).toHaveLength(5); // one initial connection + four reconnects

    // The next backoff would double 8000 -> 16000ms uncapped; it must cap at 15000.
    instances[4].onerror();
    vi.advanceTimersByTime(14999);
    expect(instances).toHaveLength(5);
    vi.advanceTimersByTime(1);
    expect(instances).toHaveLength(6);

    conn.close();
    vi.useRealTimers();
  });

  test('backoff resets after a successful frame', () => {
    vi.useFakeTimers();
    const { FakeES, instances } = makeFakeEventSource();
    const conn = createSSEConnection('/draft/events', {
      onFrame: vi.fn(),
      EventSourceCtor: FakeES,
    });

    instances[0].onerror();
    vi.advanceTimersByTime(1000);
    expect(instances).toHaveLength(2); // reconnected after 1000ms

    instances[1].onmessage({ data: JSON.stringify({ type: 'hello', draft: null, revision: 0 }) });
    instances[1].onerror();
    vi.advanceTimersByTime(999);
    expect(instances).toHaveLength(2);
    vi.advanceTimersByTime(1);
    expect(instances).toHaveLength(3); // reset to 1000ms again, not 2000ms

    conn.close();
    vi.useRealTimers();
  });

  test('close() during a pending retry cancels the reconnect', () => {
    vi.useFakeTimers();
    const { FakeES, instances } = makeFakeEventSource();
    const conn = createSSEConnection('/draft/events', {
      onFrame: vi.fn(),
      EventSourceCtor: FakeES,
    });

    instances[0].onerror();
    conn.close();
    vi.advanceTimersByTime(20000);
    expect(instances).toHaveLength(1); // no reconnect after close()

    vi.useRealTimers();
  });

  test('a well-formed frame is forwarded to onFrame', () => {
    const { FakeES, instances } = makeFakeEventSource();
    const onFrame = vi.fn();
    const conn = createSSEConnection('/draft/events', { onFrame, EventSourceCtor: FakeES });

    const frame = { type: 'hello', draft: null, revision: 0 };
    instances[0].onmessage({ data: JSON.stringify(frame) });

    expect(onFrame).toHaveBeenCalledWith(frame);
    conn.close();
  });
});

describe('generateClientId', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  test('uses crypto.randomUUID when available', () => {
    vi.stubGlobal('crypto', { randomUUID: () => '11111111-1111-1111-1111-111111111111' });
    expect(generateClientId()).toBe('11111111-1111-1111-1111-111111111111');
  });

  test('still mints a v4-shaped id when crypto.randomUUID is unavailable', () => {
    // A non-secure-context deployment has no randomUUID. The id was a
    // `tab-<base36>` stand-in there; it is now the same UUID grammar every
    // other surface mints, so one shape reaches the server from every
    // topology.
    vi.stubGlobal('crypto', {});
    const id = generateClientId();
    expect(id).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/);
  });

  test('two ids in a row differ', () => {
    vi.stubGlobal('crypto', {});
    expect(generateClientId()).not.toBe(generateClientId());
  });
});

describe('buildQueueAddBody', () => {
  test('sends only the pinned draft revision', () => {
    expect(buildQueueAddBody({ revision: 7 })).toEqual({ draft_revision: 7 });
  });

  test('a null revision still goes on the wire — the bridge, not the panel, refuses it', () => {
    expect(buildQueueAddBody({ revision: null })).toEqual({ draft_revision: null });
  });
});

describe('buildDraftReplaceBody', () => {
  test('always carries plan_name, so an absent draft is created rather than 409ing', () => {
    const body = buildDraftReplaceBody({
      planName: 'orm',
      planArgs: { num: 5 },
      draftArgKeys: [],
      clientId: 'tab-1',
    });
    expect(body).toEqual({
      plan_name: 'orm',
      plan_args_patch: { num: 5 },
      remove: [],
      client_id: 'tab-1',
    });
  });

  // THE safety property. The bridge merges plan_args_patch over the existing
  // args when the draft is already on this plan, and the collector omits blank
  // fields — so without `remove`, a field the operator cleared silently keeps
  // the previous writer's value and gets enqueued.
  test('a same-plan replace CLEARS a key the form left blank', () => {
    const body = buildDraftReplaceBody({
      planName: 'orm',
      // The operator emptied `correctors` and `readbacks`; the collector omits
      // both, so only `num` survives the read.
      planArgs: { num: 5 },
      draftArgKeys: ['correctors', 'readbacks', 'num'],
      clientId: 'tab-1',
    });
    expect(body.remove).toEqual(['correctors', 'readbacks']);
    // Never expressed as a null value — a removal is a removal.
    expect(body.plan_args_patch).toEqual({ num: 5 });
  });

  test('a key the form still supplies is never removed', () => {
    const body = buildDraftReplaceBody({
      planName: 'orm',
      planArgs: { correctors: [], num: 5 },
      draftArgKeys: ['correctors', 'num'],
      clientId: 'tab-1',
    });
    // An explicitly-present empty array is a VALUE, not an omission.
    expect(body.remove).toEqual([]);
  });

  test('with no draft yet, there is nothing to remove', () => {
    expect(
      buildDraftReplaceBody({
        planName: 'orm',
        planArgs: { num: 5 },
        draftArgKeys: [],
        clientId: 'tab-1',
      }).remove
    ).toEqual([]);
  });
});

describe('describeDraftReplaceFailure', () => {
  test('a 409 refusal reads its sentence out of the nested detail', () => {
    expect(
      describeDraftReplaceFailure(409, {
        detail: { code: 'plan_name_mismatch', detail: 'the draft is on grid_scan' },
      })
    ).toBe('the draft is on grid_scan');
  });

  test('a 422 field rejection has no sentence — the field and error are composed instead', () => {
    expect(
      describeDraftReplaceFailure(422, { detail: { field: 'num', error: 'must be >= 3' } })
    ).toBe('num: must be >= 3');
  });

  test('a bare string detail (the sidecar 502) passes through', () => {
    expect(describeDraftReplaceFailure(502, { detail: 'bluesky bridge unreachable' })).toBe(
      'bluesky bridge unreachable'
    );
  });

  test('an unrecognizable body falls back to the status', () => {
    expect(describeDraftReplaceFailure(500, null)).toBe('HTTP 500');
  });
});

describe('queueRefusalDetail', () => {
  test('reads the nested refusal record the queue relay does NOT unwrap', () => {
    expect(queueRefusalDetail({ detail: { code: 'stale_draft_revision', detail: 'x' } })).toEqual({
      code: 'stale_draft_revision',
      detail: 'x',
    });
  });

  test('a bare-string detail (the sidecar unreachable body) is not a refusal record', () => {
    expect(queueRefusalDetail({ detail: 'bluesky bridge unreachable' })).toBeNull();
    expect(queueRefusalDetail(null)).toBeNull();
    expect(queueRefusalDetail({ detail: ['nope'] })).toBeNull();
  });
});

describe('classifyQueueAddResponse', () => {
  test('any 2xx with a run_id is a queued outcome carrying the pinned revision', () => {
    for (const status of [200, 201, 202]) {
      expect(
        classifyQueueAddResponse(status, { run_id: 'run-123', revision: 4, item: {} })
      ).toEqual({
        type: 'queued',
        runId: 'run-123',
        revision: 4,
      });
    }
  });

  test('a 2xx without a run_id is NOT a success — run_id is the discriminator', () => {
    expect(classifyQueueAddResponse(200, { revision: 4 })).toEqual({
      type: 'error',
      detail: 'HTTP 200',
    });
  });

  // The binding contract: the queue relay leaves the bridge's envelope intact,
  // so the discriminator lives at detail.code. A panel that read a TOP-LEVEL
  // `code` (as the legacy launch relay exposed) would match nothing and send
  // every refusal down the generic error branch — silently.
  test('a top-level code is NOT a refusal discriminator on the queue surface', () => {
    expect(classifyQueueAddResponse(409, { code: 'stale_draft_revision' })).toEqual({
      type: 'error',
      detail: 'HTTP 409',
    });
  });

  test('detail.code stale_draft_revision', () => {
    expect(
      classifyQueueAddResponse(409, {
        detail: { code: 'stale_draft_revision', detail: 'x', revision: 3 },
      })
    ).toEqual({ type: 'stale_draft_revision' });
  });

  test('detail.code draft_revision_already_launched is its own outcome, distinct from stale', () => {
    expect(
      classifyQueueAddResponse(409, {
        detail: { code: 'draft_revision_already_launched', detail: 'x', revision: 3 },
      })
    ).toEqual({ type: 'draft_revision_already_launched' });
    // The two 409 discriminators must never collapse into each other.
    expect(
      classifyQueueAddResponse(409, { detail: { code: 'stale_draft_revision', detail: 'x' } })
    ).toEqual({ type: 'stale_draft_revision' });
  });

  test('both launch-token codes are one outcome: invalid (403) and required (503)', () => {
    /** @param {string} code */
    const body = (code) => ({
      detail: {
        code,
        detail: 'the queue is running…',
        manager_state: 'executing_queue',
      },
    });
    const expected = {
      type: 'not_armed',
      detail: 'the queue is running…',
      managerState: 'executing_queue',
      itemLeftBehind: false,
    };
    expect(classifyQueueAddResponse(403, body('launch_token_invalid'))).toEqual(expected);
    expect(classifyQueueAddResponse(503, body('launch_token_required'))).toEqual(expected);
  });

  test('a stranded item is reported, not swallowed', () => {
    expect(
      classifyQueueAddResponse(403, {
        detail: {
          code: 'launch_token_invalid',
          detail: 'nope',
          manager_state: 'executing_queue',
          item_left_behind: true,
          item_uid: 'uid-9',
        },
      })
    ).toEqual({
      type: 'not_armed',
      detail: 'nope',
      managerState: 'executing_queue',
      itemLeftBehind: true,
    });
  });

  test('every refusal that carries a capability record is cannot_execute, retryable as the body says', () => {
    // The classifier branches on the status only at 2xx and 502, so every row
    // is posted as a 409; `retryable` is the input under test.
    for (const [reason, retryable] of /** @type {Array<[string, boolean]>} */ ([
      ['browse_only_connector', false],
      ['unsupported_connector', false],
      ['config_unreadable', false],
      ['manager_not_configured', false],
      ['manager_unreachable', true],
    ])) {
      expect(
        classifyQueueAddResponse(409, {
          detail: {
            code: reason,
            detail: 'refused',
            retryable,
            capability: {
              can_execute: false,
              reason,
              detail: 'run `osprey config …`',
              retryable,
              lane: 'bluesky_live',
              lane_target: 'live',
            },
          },
        })
      ).toEqual({
        type: 'cannot_execute',
        reason,
        detail: 'run `osprey config …`',
        retryable,
        lane: 'bluesky_live',
        laneTarget: 'live',
      });
    }
  });

  test('a capability refusal with no retryable field is not retryable', () => {
    const outcome = classifyQueueAddResponse(503, {
      detail: {
        code: 'manager_unreachable',
        detail: 'refused',
        capability: { can_execute: false, reason: 'manager_unreachable', detail: 'no manager' },
      },
    });
    expect(outcome.type).toBe('cannot_execute');
    expect(outcome).toHaveProperty('retryable', false);
  });

  test('a refusal with no capability record is never cannot_execute, whatever its code', () => {
    const sentence =
      'This deployment serves the simulator in process, which speaks no Channel Access';
    expect(
      classifyQueueAddResponse(409, {
        detail: { code: 'browse_only_connector', detail: sentence },
      })
    ).toEqual({ type: 'error', detail: sentence });
  });

  test('both session-plan codes classify together and name the plan', () => {
    for (const code of ['session_plan_unvalidated', 'session_plan_not_in_namespace']) {
      expect(
        classifyQueueAddResponse(409, {
          detail: { code, reason: code, detail: 'validate it again', plan: 'my_scan' },
        })
      ).toEqual({ type: 'session_plan_not_ready', detail: 'validate it again', plan: 'my_scan' });
    }
  });

  test('queue_request_rejected and environment_unavailable share the rejected outcome', () => {
    expect(
      classifyQueueAddResponse(409, {
        detail: { code: 'queue_request_rejected', detail: 'manager said no' },
      })
    ).toEqual({ type: 'queue_rejected', detail: 'manager said no' });
    expect(
      classifyQueueAddResponse(503, {
        detail: { code: 'environment_unavailable', detail: 'no worker' },
      })
    ).toEqual({ type: 'queue_rejected', detail: 'no worker' });
  });

  test('502 is bridge_unreachable, ahead of any detail parsing', () => {
    expect(classifyQueueAddResponse(502, { detail: 'bluesky bridge unreachable' })).toEqual({
      type: 'bridge_unreachable',
    });
  });

  test("a gate refusal's bare-string detail is surfaced, not flattened to the status", () => {
    // The sidecar's own web gate answers `403 {"detail": "cross-origin request
    // refused"}` — a string, not a refusal record. That sentence is the whole
    // clue the operator gets; "HTTP 403" throws it away.
    expect(classifyQueueAddResponse(403, { detail: 'cross-origin request refused' })).toEqual({
      type: 'error',
      detail: 'cross-origin request refused',
    });
  });

  test('an unknown code is a generic error carrying the sentence, else the status', () => {
    expect(
      classifyQueueAddResponse(500, { detail: { code: 'something_new', detail: 'boom' } })
    ).toEqual({ type: 'error', detail: 'boom' });
    expect(classifyQueueAddResponse(500, null)).toEqual({ type: 'error', detail: 'HTTP 500' });
  });
});

describe('queueOutcomeBanner', () => {
  test('only a queued outcome reads as success — no refusal may', () => {
    /** @type {import('../../../src/osprey/interfaces/bluesky_web/panels/bluesky/draft-client.js').QueueAddOutcome[]} */
    const refusals = [
      { type: 'stale_draft_revision' },
      { type: 'draft_revision_already_launched' },
      { type: 'not_armed', detail: '', managerState: null, itemLeftBehind: false },
      {
        type: 'cannot_execute',
        reason: 'browse_only_connector',
        detail: '',
        retryable: false,
        lane: 'bluesky',
        laneTarget: 'live',
      },
      { type: 'session_plan_not_ready', detail: '', plan: null },
      { type: 'queue_rejected', detail: '' },
      { type: 'bridge_unreachable' },
      { type: 'error', detail: 'boom' },
    ];
    expect(queueOutcomeBanner({ type: 'queued', runId: 'r1', revision: 2 }).kind).toBe('ok');
    for (const outcome of refusals) {
      const banner = queueOutcomeBanner(outcome);
      expect(banner.kind).not.toBe('ok');
      // Every refusal says something; a silent banner would read as success.
      expect(banner.message.length).toBeGreaterThan(0);
    }
  });

  test('the queued banner names the run and promises nothing about a start', () => {
    // What happens next depends on the queue's state, which the strip badge
    // and the footnote beside the button already say; the banner must not
    // claim a start is still required when an armed queue is already running
    // the item.
    const banner = queueOutcomeBanner({ type: 'queued', runId: 'run-5', revision: 2 });
    expect(banner.message).toContain('run-5');
    expect(banner.message).not.toMatch(/start/i);
  });

  test('stale and already-queued give DIFFERENT remedies', () => {
    const stale = queueOutcomeBanner({ type: 'stale_draft_revision' }).message;
    const already = queueOutcomeBanner({ type: 'draft_revision_already_launched' }).message;
    expect(stale).not.toBe(already);
    expect(already).toContain('edit the draft');
  });

  test('a bridge sentence is shown verbatim, and a stranded item is called out', () => {
    expect(
      queueOutcomeBanner({
        type: 'not_armed',
        detail: 'the queue is running…',
        managerState: 'executing_queue',
        itemLeftBehind: false,
      }).message
    ).toBe('the queue is running…');
    const stranded = queueOutcomeBanner({
      type: 'not_armed',
      detail: 'the queue is running…',
      managerState: 'executing_queue',
      itemLeftBehind: true,
    }).message;
    expect(stranded).toContain('the queue is running…');
    expect(stranded).toContain('could not withdraw');
  });

  test('the cannot-execute banner carries the capability detail verbatim (it holds the flip command)', () => {
    const detail =
      'This deployment serves the simulator in process, which speaks no Channel Access, ' +
      'so plans can be composed and validated but not executed. To execute plans, ' +
      'serve it from its container ' +
      '(`osprey set config.control_system.connector.virtual_accelerator.serving=container`) ' +
      'and redeploy.';
    expect(
      queueOutcomeBanner({
        type: 'cannot_execute',
        reason: 'browse_only_connector',
        detail,
        retryable: false,
        lane: 'bluesky',
        laneTarget: 'live',
      }).message
    ).toBe(detail);
  });

  test('a detail-less session refusal still names the plan', () => {
    expect(
      queueOutcomeBanner({ type: 'session_plan_not_ready', detail: '', plan: 'my_scan' }).message
    ).toContain('my_scan');
  });
});

describe('classifyCapability', () => {
  test('an executable deployment', () => {
    expect(
      classifyCapability(200, {
        status: 'ok',
        capability: {
          can_execute: true,
          reason: 'executable',
          detail: "Plans execute against the 'virtual_accelerator' connector.",
          retryable: false,
          lane: 'bluesky_va',
          lane_target: 'va',
        },
      })
    ).toEqual({
      canExecute: true,
      reason: 'executable',
      detail: "Plans execute against the 'virtual_accelerator' connector.",
      retryable: false,
      lane: 'bluesky_va',
      laneTarget: 'va',
    });
  });

  test('a browse-only deployment keeps the flip command verbatim', () => {
    const detail =
      'This deployment serves the simulator in process, which speaks no Channel Access, ' +
      'so plans can be composed and validated but not executed. To execute plans, ' +
      'serve it from its container ' +
      '(`osprey set config.control_system.connector.virtual_accelerator.serving=container`) ' +
      'and redeploy.';
    expect(
      classifyCapability(200, {
        status: 'ok',
        capability: {
          can_execute: false,
          reason: 'browse_only_connector',
          detail,
          retryable: false,
          lane: 'bluesky',
          lane_target: 'live',
        },
      })
    ).toEqual({
      canExecute: false,
      reason: 'browse_only_connector',
      detail,
      retryable: false,
      lane: 'bluesky',
      laneTarget: 'live',
    });
  });

  // A record from a bridge that publishes no lane fields — and the
  // unreadable-health record, which no lane spoke for. Both read as UNKNOWN,
  // never as "the single lane": labelling a two-lane deployment's record with
  // a lane nobody reported is exactly the confusion the fields exist to end.
  test('missing lane fields are unknown, not assumed', () => {
    const record = classifyCapability(200, {
      capability: { can_execute: false, reason: 'manager_unreachable', detail: 'no manager' },
    });
    expect(record.lane).toBe(null);
    expect(record.laneTarget).toBe(null);

    const unreachable = classifyCapability(502, null);
    expect(unreachable.lane).toBe(null);
    expect(unreachable.laneTarget).toBe(null);
  });

  // Invariant (a) of the capability wire contract: liveness and executability
  // are independent, so `status: "ok"` must never be read as permission.
  test('status "ok" alongside can_execute false is still cannot-execute', () => {
    const record = classifyCapability(200, {
      status: 'ok',
      capability: { can_execute: false, reason: 'manager_unreachable', detail: 'no manager' },
    });
    expect(record.canExecute).toBe(false);
  });

  // Invariant (b): a non-200 — including the sidecar's own 502 — is
  // cannot-execute, never "unknown, proceed".
  test('a non-200 (incl. the sidecar 502) is cannot-execute', () => {
    for (const status of [0, 404, 500, 502, 503]) {
      const record = classifyCapability(status, { detail: 'bluesky bridge unreachable' });
      expect(record.canExecute).toBe(false);
      expect(record.reason).toBe(REASON_BRIDGE_UNREACHABLE);
      expect(record.detail).not.toBe('');
    }
  });

  test('a 200 with no usable capability object is cannot-execute too', () => {
    expect(classifyCapability(200, { status: 'ok' }).canExecute).toBe(false);
    expect(classifyCapability(200, { status: 'ok', capability: 'nope' }).canExecute).toBe(false);
    expect(classifyCapability(200, null).canExecute).toBe(false);
  });

  test('retryable is read from the record, and a missing or truthy-but-not-true field is false', () => {
    const read = (/** @type {unknown} */ retryable) =>
      classifyCapability(200, {
        capability: { can_execute: false, reason: 'manager_unreachable', detail: 'x', retryable },
      }).retryable;
    expect(read(true)).toBe(true);
    expect(read(false)).toBe(false);
    expect(read(undefined)).toBe(false);
    expect(read('yes')).toBe(false);
  });

  test('an unreadable health surface is retryable — the panel re-reads it on its own', () => {
    expect(classifyCapability(502, null).retryable).toBe(true);
  });

  test('a truthy-but-not-true can_execute is not permission', () => {
    expect(
      classifyCapability(200, { capability: { can_execute: 'yes', reason: 'executable' } })
        .canExecute
    ).toBe(false);
  });
});

describe('capabilityBanner', () => {
  /**
   * @param {string} reason
   * @param {string} [detail]
   * @param {boolean} [retryable]
   * @returns {import('../../../src/osprey/interfaces/bluesky_web/panels/bluesky/draft-client.js').CapabilityRecord}
   */
  const cannot = (reason, detail = 'because', retryable = false) => ({
    canExecute: false,
    reason,
    detail,
    retryable,
    lane: 'bluesky',
    laneTarget: 'live',
  });

  test('an executable deployment says nothing at all', () => {
    expect(
      capabilityBanner({
        canExecute: true,
        reason: 'executable',
        detail: 'all good',
        retryable: false,
        lane: 'bluesky',
        laneTarget: 'live',
      })
    ).toBeNull();
  });

  test('a reason that retrying cannot clear reads as information', () => {
    expect(capabilityBanner(cannot('any_reason', 'because', false))?.kind).toBe('info');
  });

  test('a reason that can clear on its own warns', () => {
    expect(capabilityBanner(cannot('any_reason', 'because', true))?.kind).toBe('warn');
  });

  test('the unreadable-health sentinel warns', () => {
    expect(capabilityBanner(classifyCapability(502, null))?.kind).toBe('warn');
  });

  test('the bridge sentence is shown verbatim — it carries the flip command', () => {
    const detail =
      'This deployment serves the simulator in process, which speaks no Channel Access, ' +
      'so plans can be composed and validated but not executed. To execute plans, ' +
      'serve it from its container ' +
      '(`osprey set config.control_system.connector.virtual_accelerator.serving=container`) ' +
      'and redeploy.';
    expect(capabilityBanner(cannot('browse_only_connector', detail))?.message).toBe(detail);
  });

  test('a record with no detail still explains the disabled button', () => {
    const banner = capabilityBanner(cannot('browse_only_connector', ''));
    expect(banner?.message.length).toBeGreaterThan(0);
  });
});

describe('DISCARD_CONFIRM_NOTICE', () => {
  // Item 2's whole point is that the consequence is unmistakable, so the copy
  // itself is pinned: "Discard" next to a form otherwise reads as "clear my
  // form", and the mistake cannot be undone.
  test('names the bridge, the agent, and the fact that this form is kept', () => {
    expect(DISCARD_CONFIRM_NOTICE).toContain('shared draft');
    expect(DISCARD_CONFIRM_NOTICE).toContain('bridge');
    expect(DISCARD_CONFIRM_NOTICE).toContain('agent');
    expect(DISCARD_CONFIRM_NOTICE).toMatch(/form stay as they are|form stay/);
  });

  test('never describes itself as local or reversible', () => {
    expect(DISCARD_CONFIRM_NOTICE.toLowerCase()).not.toContain('local');
    expect(DISCARD_CONFIRM_NOTICE.toLowerCase()).not.toContain('undo');
  });
});

describe('resetNoticeMessage', () => {
  test('the bound notice names the enqueue, not the Reset, as what overwrites the draft', () => {
    const message = resetNoticeMessage(true);
    expect(message).toContain('shared draft still holds the old values');
    expect(message).toContain('adding to the queue will replace it');
  });

  test('the unbound notice states that nothing left the panel', () => {
    expect(resetNoticeMessage(false)).toContain('nothing was sent to the bridge');
  });

  test('the two cases never collapse into one sentence', () => {
    expect(resetNoticeMessage(true)).not.toBe(resetNoticeMessage(false));
  });
});

describe('buildLaunchBanner', () => {
  test('renders the queued fact and an action that opens the run', () => {
    const onOpen = vi.fn();
    const frag = buildLaunchBanner(document, { runId: 'run-77', revision: 9 }, onOpen);
    const host = document.createElement('div');
    host.appendChild(frag);
    expect(host.textContent).toBe('revision 9 queued → run run-77Open results');
    const open = /** @type {HTMLButtonElement|null} */ (
      host.querySelector('button.launch-run-link')
    );
    expect(open).not.toBeNull();
    if (!open) throw new Error('unreachable: button asserted non-null');
    expect(open.dataset.runId).toBe('run-77');
    open.click();
    expect(onOpen).toHaveBeenCalledWith('run-77');
  });

  test('no href/anchor survives — opening a run is a view switch, not a URL', () => {
    const frag = buildLaunchBanner(document, { runId: 'run-77', revision: 9 }, () => {});
    const host = document.createElement('div');
    host.appendChild(frag);
    expect(host.querySelector('a')).toBeNull();
    expect(host.querySelector('[href]')).toBeNull();
  });

  test('an HTML-bearing run_id never becomes markup — only a text node', () => {
    const evil = '<img src=x onerror=alert(1)>';
    const frag = buildLaunchBanner(document, { runId: evil, revision: 1 }, () => {});
    const host = document.createElement('div');
    host.appendChild(frag);
    // Nothing was parsed from the payload; it survives verbatim as text.
    expect(host.querySelector('img')).toBeNull();
    const text = host.querySelector('.launch-banner-text');
    expect(text).not.toBeNull();
    if (!text) throw new Error('unreachable: text asserted non-null');
    expect(text.textContent).toBe(`revision 1 queued → run ${evil}`);
  });
});

// ---------------------------------------------------------------------------
// Plans-view bundle integrity
//
// plans-view.js cannot be imported here: it is a factory, but everything it
// drives needs the shipped markup, which the panel-level suite boots. This
// drift-net covers the failure that costs the most for the least — a renamed
// element id — by reading the two files as text.
// ---------------------------------------------------------------------------

describe('plans-view bundle wiring', () => {
  // Resolved from the repo root rather than from `import.meta.url`: under
  // happy-dom the document's origin is `http://localhost`, so a URL relative
  // to this module is not a file path at all. Vitest always runs from the
  // repo root.
  const BUNDLE = `${cwd()}/src/osprey/interfaces/bluesky_web/panels/bluesky/`;

  test('every element id plans-view.js looks up exists in index.html', () => {
    // The bundle has no build step and is served as authored, so a renamed id
    // fails only at runtime, in the operator's browser, as a silently dead
    // control. This is the drift-net for that.
    const source = readFileSync(`${BUNDLE}plans-view.js`, 'utf-8');
    const html = readFileSync(`${BUNDLE}index.html`, 'utf-8');

    const referenced = [...source.matchAll(/(?:byId|getElementById)\(\s*'([^']+)'/g)].map(
      (match) => match[1]
    );
    const declared = new Set([...html.matchAll(/\bid="([^"]+)"/g)].map((match) => match[1]));

    expect(referenced.length).toBeGreaterThan(10);
    expect(referenced.filter((id) => !declared.has(id))).toEqual([]);
  });

  test('the retired direct-launch surface is gone from the bundle', () => {
    // The panel now reaches the queue relay only; a reintroduced /runs/launch
    // call would bypass the whole queue contract silently.
    const source = readFileSync(`${BUNDLE}plans-view.js`, 'utf-8');
    expect(source).not.toContain('/runs/launch');
    expect(source).toContain('/queue/items');
  });

  test('the cross-panel handoff is gone — a run opens in this panel now', () => {
    // PLAN and BLUESKY are one panel; asking the host to switch to a sibling
    // would be asking it to switch to itself.
    const source = readFileSync(`${BUNDLE}plans-view.js`, 'utf-8');
    expect(source).not.toContain('panel-focus');
    expect(source).toContain('onOpenRun');
  });
});

/** Let queued microtasks (chained promises inside onFrame's async handling) settle. */
async function flushMicrotasks() {
  await Promise.resolve();
  await Promise.resolve();
  await Promise.resolve();
}

/**
 * Drain the WHOLE microtask queue (a macrotask hop — real timers only): the
 * auto-switch chain re-enters selectPlan -> onPlanSelected -> bind, which is
 * deeper than flushMicrotasks' fixed three ticks can interleave through.
 */
async function settleAsyncWork() {
  await new Promise((resolve) => setTimeout(resolve, 0));
}
