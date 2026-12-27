/**
 * Tests for what the limits say of each knob (knob-limits.js), in the review
 * before a start and in the set-up: one rendered assertion per state; an
 * answer that is missing, failed or still awaited is never drawn as "no known
 * limits"; the largest change per write is the draft's in the review and the
 * smaller of the environment's and the limits' in the set-up; a changed target, a saved draft and a refused start ask again, and
 * a late answer to an earlier question is dropped; the reasons of a refused
 * start stand at the knobs they name; an environment that changed, is gone or
 * cannot be used is said.
 */

import { describe, test, expect, vi } from 'vitest';

import { envDetails, storedConfig } from './_fixtures.mjs';
import { KNOWN_LIMITS, flush, mountWith, type } from './_views.mjs';
import { approvalEnvKey } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/approval-model.js';
import { refusalReasons } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/knob-limits.js';
import { mountReviewView } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/review-view.js';
import { mountSetupView } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/setup-view.js';

/** @param {Record<string, any>} [over]  a `LimitsVerdict` */
const verdict = (over = {}) => ({ ...KNOWN_LIMITS, ...over });
const NO_LIMITS = verdict({ state: 'none', low: null, high: null, largest_step: null });
/** How the panel says that a channel has no known limits. */
const NONE_KNOWN = /no known limits/i;

/**
 * One per state: its verdict, its kind, and what the line says of phase_a, for
 * which the environment names a largest change per write of 20.
 */
/** @type {[string, any, string, string[]][]} */
const STATES = [
  [
    'known limits with a largest step',
    verdict({ low: 0, high: 10, largest_step: 0.5 }),
    'known',
    ['limits known', '0 to 10', 'Largest change per write: 0.5, from the channel limits'],
  ],
  [
    'known limits that name no largest step',
    verdict({ largest_step: null }),
    'known',
    ['limits known', 'Largest change per write: 20.'],
  ],
  [
    'no known limits',
    NO_LIMITS,
    'none',
    ['no known limits', 'Writes are allowed', 'Largest change per write: 20.'],
  ],
  [
    'writes refused',
    verdict({ state: 'refused', low: null, high: null, writable: null, reason: 'not listed' }),
    'refused',
    ['writes refused', 'not listed', 'Pick another channel'],
  ],
  [
    'limits that cannot be read',
    verdict({ state: 'unreadable', low: null, high: null, writable: null, reason: 'bad file' }),
    'unreadable',
    ['limits cannot be read', 'bad file', 'Writes are refused until they can be read'],
  ],
  [
    'known limits that name a largest step alone',
    verdict({ low: null, high: null, largest_step: 0.5 }),
    'not-a-number',
    ['no numeric limits', 'cannot be a knob'],
  ],
  [
    'limits without a number',
    verdict({ low: null, high: null, largest_step: null }),
    'not-a-number',
    ['no numeric limits', 'cannot be a knob'],
  ],
];

/**
 * `channelStates` over a table of verdicts by channel; one it does not hold is
 * left out of the answer.
 *
 * @param {Record<string, any>} table
 */
const answering = (table) =>
  vi.fn(async (/** @type {string} */ _target, /** @type {string[]} */ names) => ({
    ok: true,
    data: Object.fromEntries(names.filter((n) => n in table).map((n) => [n, table[n]])),
    error: null,
  }));
const failing = () => vi.fn(async () => ({ ok: false, data: null, error: 'service away' }));

/** @param {Record<string, any>} [config] @param {any} [details] @returns {any[]} */
function draft(config = {}, details = envDetails()) {
  const stored = storedConfig(config);
  const key = approvalEnvKey(stored);
  return [
    { type: 'poll/job', job: { job_id: 'j1', status: 'created' }, at: 0 },
    { type: 'poll/config', jobId: 'j1', revision: 'rev-1', config: stored },
    { type: 'approvalEnv/reset', key },
    {
      type: 'approvalEnv/loaded',
      env: { key, details, readbacks: {}, models: [], error: null },
    },
    { type: 'session', owner: 'op1', ownerKnown: true },
  ];
}

/** @param {HTMLElement} root @param {string} knob */
const rowOf = (root, knob) =>
  /** @type {HTMLElement} */ (root.querySelector(`[data-limits-of="${knob}"]`));
/** @param {HTMLElement} row */
const kindOf = (row) => row.querySelector('[data-limits]')?.getAttribute('data-limits');
/** @param {HTMLElement} root @param {string} id */
const click = (root, id) => /** @type {HTMLElement} */ (root.querySelector(`#${id}`)).click();

describe('the limits in the review', () => {
  test.each(STATES)('%s', async (_name, answer, kind, words) => {
    const channelStates = answering({ 'A:SP': answer, 'B:SP': KNOWN_LIMITS });
    // As the service stores it for this state.
    const max_steps = { phase_a: answer.largest_step ?? 20, sol_b: 20 };
    const t = mountWith(mountReviewView, draft({ max_steps }), { channelStates });
    await flush();
    const row = rowOf(t.inspector, 'phase_a');
    expect(kindOf(row)).toBe(kind);
    for (const text of words) expect(row.textContent).toContain(text);
    expect(row.textContent).toContain('A:SP');
    if (kind !== 'none') expect(row.textContent).not.toMatch(NONE_KNOWN);
    expect(channelStates).toHaveBeenCalledExactlyOnceWith('va', ['A:SP', 'B:SP']);
  });

  /** What the review says of phase_a on `answer`. @param {any} config @param {any} answer */
  async function saysOf(config, answer, details = envDetails()) {
    const channelStates = answering({ 'A:SP': answer, 'B:SP': answer });
    const t = mountWith(mountReviewView, draft(config, details), { channelStates });
    await flush();
    return rowOf(t.inspector, 'phase_a').textContent;
  }
  const WHOLE = 'One write may cross the whole range';

  test("the largest change per write is the draft's, not what the sources say today", async () => {
    const config = { max_steps: { phase_a: 7, sol_b: null } };
    expect(await saysOf(config, KNOWN_LIMITS)).toContain('Largest change per write: 7.');
    expect(await saysOf({ max_steps: { phase_a: null, sol_b: null } }, NO_LIMITS)).toContain(WHOLE);
  });

  test('a run that only reads, and a draft without the field, never claim "whole range" for a knob with a largest change', async () => {
    const readonly = { execution_mode: 'readonly', max_steps: { phase_a: null, sol_b: null } };
    for (const config of [readonly, { max_steps: null }, { max_steps: undefined }]) {
      expect(await saysOf(config, NO_LIMITS)).toContain('Largest change per write: 20.');
      expect(await saysOf(config, verdict({ largest_step: 5 }))).toContain(
        'Largest change per write: 5, from the channel limits.'
      );
    }
  });

  test('an answer still awaited, failed or without the channel is not "no known limits"', async () => {
    const t = mountWith(mountReviewView, draft(), { channelStates: failing() });
    const section = () => /** @type {HTMLElement} */ (t.inspector.querySelector('.opt-lim'));
    expect(section().textContent).toContain('Reading its limits');
    expect(section().textContent).not.toMatch(NONE_KNOWN);
    await flush();
    expect(kindOf(rowOf(t.inspector, 'phase_a'))).toBe('unanswered');
    expect(section().textContent).toContain('service away');
    expect(section().textContent).not.toMatch(NONE_KNOWN);

    const partly = mountWith(mountReviewView, draft(), {
      channelStates: answering({ 'A:SP': KNOWN_LIMITS }),
    });
    await flush();
    expect(kindOf(rowOf(partly.inspector, 'phase_a'))).toBe('known');
    expect(kindOf(rowOf(partly.inspector, 'sol_b'))).toBe('unanswered');
  });

  test('without its environment or its target the limits are said to be not known', () => {
    const events = draft();
    const key = approvalEnvKey(storedConfig());
    const lost = { key, details: null, readbacks: {}, models: [], error: 'no such environment' };
    const t = mountWith(mountReviewView, [
      ...events.slice(0, 3),
      { type: 'approvalEnv/loaded', env: lost },
    ]);
    const section = () => t.inspector.querySelector('.opt-lim')?.textContent;
    expect(section()).toContain('The limits are not known');
    expect(t.actions.channelStates).not.toHaveBeenCalled();

    const untargeted = mountWith(mountReviewView, draft({ control_target: null }));
    expect(untargeted.inspector.querySelector('.opt-lim')?.textContent).toContain(
      'The limits are not known'
    );
    expect(untargeted.actions.channelStates).not.toHaveBeenCalled();
  });

  test('a knob the environment has no more is not drawn as one without limits', async () => {
    const t = mountWith(mountReviewView, draft({ variables: ['phase_a', 'gone'] }));
    await flush();
    const row = rowOf(t.inspector, 'gone');
    expect(kindOf(row)).toBe('unanswered');
    expect(row.textContent).toContain('does not name its channel');
  });

  test('a knob the model holds is listed with its setpoint and its limits', async () => {
    const channelStates = answering({ 'A:SP': KNOWN_LIMITS, 'B:SP': NO_LIMITS });
    const config = { variables: ['phase_a'], held_variables: { sol_b: 3.25 } };
    const t = mountWith(mountReviewView, draft(config), { channelStates });
    await flush();
    const row = rowOf(t.inspector, 'sol_b');
    expect(row.textContent).toContain('The model holds it at 3.25 A.');
    expect(kindOf(row)).toBe('none');
  });

  test('a run that only reads says that no state stops it', async () => {
    const t = mountWith(mountReviewView, draft({ execution_mode: 'readonly' }));
    await flush();
    expect(t.inspector.querySelector('[data-readonly]')?.textContent).toContain('only reads');
    expect(mountWith(mountReviewView, draft()).inspector.querySelector('[data-readonly]')).toBe(
      null
    );
  });

  test('a late answer draws the limits and leaves Start as it is', async () => {
    const t = mountWith(mountReviewView, draft());
    const start = t.inspector.querySelector('#start-btn');
    await flush();
    expect(kindOf(rowOf(t.inspector, 'phase_a'))).toBe('known');
    expect(t.inspector.querySelector('#start-btn')).toBe(start);
  });

  test('Check again and a new version of the draft ask again; a poll does not', async () => {
    const table = {
      'A:SP': verdict({ state: 'unreadable', reason: 'bad file' }),
      'B:SP': NO_LIMITS,
    };
    const channelStates = answering(table);
    const t = mountWith(mountReviewView, draft(), { channelStates });
    await flush();
    t.apply({ type: 'poll/job', job: { job_id: 'j1', status: 'created' }, at: 5 });
    expect(channelStates).toHaveBeenCalledTimes(1);
    table['A:SP'] = KNOWN_LIMITS;
    click(t.inspector, 'opt-limits-again');
    await flush();
    expect(channelStates).toHaveBeenCalledTimes(2);
    expect(kindOf(rowOf(t.inspector, 'phase_a'))).toBe('known');
    t.apply({ type: 'poll/config', jobId: 'j1', revision: 'rev-2', config: storedConfig() });
    expect(channelStates).toHaveBeenCalledTimes(3);
  });

  test('an answer to an earlier question is dropped', async () => {
    /** @type {((value: any) => void)[]} */
    const settle = [];
    const channelStates = vi.fn(() => new Promise((resolve) => settle.push(resolve)));
    const t = mountWith(mountReviewView, draft(), { channelStates });
    click(t.inspector, 'opt-limits-again');
    await flush();
    const all = (/** @type {any} */ v) => ({ ok: true, data: { 'A:SP': v, 'B:SP': v } });
    settle[1](all(verdict({ state: 'refused', reason: 'not listed' })));
    await flush();
    settle[0](all(NO_LIMITS));
    await flush();
    expect(kindOf(rowOf(t.inspector, 'phase_a'))).toBe('refused');
  });
});

test('Check again reads the environments first, and shows no earlier answer meanwhile', async () => {
  /** @type {() => void} */
  let read = () => {};
  const loadCatalog = vi.fn(() => new Promise((resolve) => (read = () => resolve(undefined))));
  const t = mountWith(mountReviewView, draft(), { loadCatalog });
  await flush();
  expect(kindOf(rowOf(t.inspector, 'phase_a'))).toBe('known');
  click(t.inspector, 'opt-limits-again');
  await flush();
  expect(kindOf(rowOf(t.inspector, 'phase_a'))).toBe('asking');
  expect(t.actions.channelStates).toHaveBeenCalledTimes(1);
  read();
  await flush();
  expect(kindOf(rowOf(t.inspector, 'phase_a'))).toBe('known');
  expect(t.actions.channelStates).toHaveBeenCalledTimes(2);
});

describe('a refused start', () => {
  const RANGE =
    "knob 'phase_a': its range -180.0 to 180.0 goes beyond the limits of A:SP, -10.0 to 10.0";
  const REFUSAL =
    `Machine not ready to start: ${RANGE}; sol_b: setpoint unavailable; ` +
    "Environment 'injector' is not reachable on 'va'; pass override_unhealthy to proceed.";

  test('shows each reason at the knob it names, all of them at the top, and asks again', async () => {
    const channelStates = answering({ 'A:SP': KNOWN_LIMITS, 'B:SP': KNOWN_LIMITS });
    const t = mountWith(mountReviewView, draft(), { channelStates });
    await flush();
    t.apply({ type: 'start/answered', error: REFUSAL });
    await flush();
    expect(rowOf(t.inspector, 'phase_a').textContent).toContain(RANGE);
    expect(rowOf(t.inspector, 'phase_a').textContent).not.toContain('setpoint unavailable');
    expect(rowOf(t.inspector, 'sol_b').textContent).toContain('sol_b: setpoint unavailable');
    const notice = t.inspector.querySelector('[data-notice="refused"]');
    expect([...(notice?.querySelectorAll('div') || [])].map((d) => d.textContent)).toEqual([
      RANGE,
      'sol_b: setpoint unavailable',
      "Environment 'injector' is not reachable on 'va'; pass override_unhealthy to proceed.",
    ]);
    // The limits may have changed since they were read.
    expect(channelStates).toHaveBeenCalledTimes(2);
  });

  test('a largest change or a write count that differs from the draft is shown as the service says it', async () => {
    const step =
      "Variable 'phase_a': its largest change per write is now 5.0, the draft shows 20.0; " +
      'update the draft and review again';
    const writes =
      'The run needs up to 40000 writes; one authorization for its channels allows at most 9000. ' +
      'Run fewer evaluations, or narrow the windows of the variables with a largest change per write.';
    const t = mountWith(mountReviewView, draft());
    await flush();
    t.apply({
      type: 'start/answered',
      error: `Machine not ready to start: ${step}; ${writes}; sol_b: setpoint unavailable`,
    });
    await flush();
    const notice = t.inspector.querySelector('[data-notice="refused"]');
    expect([...(notice?.querySelectorAll('div') || [])].map((d) => d.textContent)).toEqual([
      step,
      writes,
      'sol_b: setpoint unavailable',
    ]);
    expect(rowOf(t.inspector, 'phase_a').textContent).toContain(step);
    expect(rowOf(t.inspector, 'phase_a').textContent).not.toContain('40000');
  });

  test('its reasons are split where one begins, and other refusals are left whole', () => {
    expect(refusalReasons('write authorization refused: a; b', ['b'])).toEqual([
      'write authorization refused: a; b',
    ]);
    expect(
      refusalReasons(
        "Cannot resolve draft against current machine state: knob 'k': K cannot be written: " +
          "no file; see the log; Variable 'k2': too wide; could not check the machine: x",
        ['k', 'k2']
      )
    ).toEqual([
      "knob 'k': K cannot be written: no file; see the log",
      "Variable 'k2': too wide",
      'could not check the machine: x',
    ]);
  });
});

describe('an environment that changed after the draft', () => {
  /** @param {any} config @param {any} [details] */
  const notice = (config, details) =>
    mountWith(mountReviewView, draft(config, details)).inspector.querySelector(
      '[data-notice="environment-changed"]'
    );

  test('is said, with what to do; the same content is not', () => {
    expect(notice({ environment_revision: 'env-0' })?.textContent).toContain('review it again');
    expect(notice({ environment_revision: 'env-1' })).toBeNull();
  });

  test('a plugin, whose details name no revision, is not called changed', () => {
    const details = { ...envDetails(), revision: null };
    expect(notice({ environment_revision: 'digest' }, details)).toBeNull();
  });

  test('the environment is read again for a draft made from another version of it', () => {
    const key = (/** @type {string|null} */ revision) =>
      approvalEnvKey(storedConfig({ environment_revision: revision }));
    expect(key('env-1')).not.toBe(key('env-2'));
  });
});

/** The events of a new set-up on the injector. */
function setUp(target = 'va', details = /** @type {any} */ (envDetails())) {
  return /** @type {any[]} */ ([
    { type: 'poll/job', job: null, at: 0 },
    { type: 'environments', list: [{ id: 'injector', name: 'injector' }], error: null },
    { type: 'setup/open', jobId: null, environment: 'injector', target, id: 7 },
    { type: 'env/loaded', name: 'injector', details, presets: {}, error: null },
  ]);
}

describe('the limits in the set-up', () => {
  test.each(STATES)('%s', async (_name, answer, kind, words) => {
    const channelStates = answering({ 'A:SP': answer, 'B:SP': KNOWN_LIMITS });
    const t = mountWith(mountSetupView, setUp(), { channelStates });
    await flush();
    const row = rowOf(t.inspector, 'phase_a');
    expect(kindOf(row)).toBe(kind);
    for (const text of words) expect(row.textContent).toContain(text);
    if (kind !== 'none') expect(row.textContent).not.toMatch(NONE_KNOWN);
  });

  test('one write may cross the whole range only when neither source names a largest change', async () => {
    const channelStates = answering({ 'A:SP': NO_LIMITS, 'B:SP': NO_LIMITS });
    const t = mountWith(mountSetupView, setUp(), { channelStates });
    await flush();
    const whole = 'One write may cross the whole range';
    expect(rowOf(t.inspector, 'phase_a').textContent).not.toContain(whole);
    expect(rowOf(t.inspector, 'sol_b').textContent).toContain(whole);
  });

  test('without a target nothing is asked, and the set-up says why', () => {
    const t = mountWith(mountSetupView, setUp(''));
    expect(t.actions.channelStates).not.toHaveBeenCalled();
    expect(t.inspector.textContent).toContain('Pick a control target to see the limits');
    expect(t.inspector.querySelector('[data-limits]')).toBeNull();
  });

  test('another target shows its own limits, never those of the one before', async () => {
    const refused = verdict({ state: 'refused', reason: 'not here' });
    const channelStates = vi.fn(
      async (/** @type {string} */ target, /** @type {string[]} */ names) => ({
        ok: true,
        data: Object.fromEntries(names.map((n) => [n, target === 'va' ? NO_LIMITS : refused])),
        error: null,
      })
    );
    const t = mountWith(mountSetupView, setUp(), { channelStates });
    await flush();
    expect(kindOf(rowOf(t.inspector, 'phase_a'))).toBe('none');
    t.apply({ type: 'setup/where', environment: 'injector', target: 'live' });
    expect(kindOf(rowOf(t.inspector, 'phase_a'))).toBe('asking');
    await flush();
    expect(kindOf(rowOf(t.inspector, 'phase_a'))).toBe('refused');
  });

  test('a failed answer is said at each knob; Check again asks again', async () => {
    const channelStates = failing();
    const t = mountWith(mountSetupView, setUp(), { channelStates });
    await flush();
    expect(rowOf(t.inspector, 'phase_a').textContent).toContain('service away');
    expect(t.inspector.textContent).not.toMatch(NONE_KNOWN);
    channelStates.mockResolvedValue(/** @type {any} */ ({ ok: true, data: { 'A:SP': NO_LIMITS } }));
    click(t.inspector, 'opt-limits-again');
    await flush();
    expect(kindOf(rowOf(t.inspector, 'phase_a'))).toBe('none');
  });

  test('a knob not in the run shows its state; the words only when no run can set it', async () => {
    const refused = verdict({ state: 'refused', reason: 'not listed' });
    const channelStates = answering({ 'A:SP': refused, 'B:SP': NO_LIMITS });
    const t = mountWith(mountSetupView, setUp(), { channelStates });
    await flush();
    click(t.inspector, 'opt-su-knob-clear');
    expect(rowOf(t.inspector, 'sol_b').textContent).toBe('no known limits');
    expect(rowOf(t.inspector, 'phase_a').textContent).toContain('not listed');
  });

  test('an environment of many knobs is asked for in parts', async () => {
    const variables = Object.fromEntries(
      Array.from({ length: 120 }, (_, i) => [
        `k${i}`,
        { min_value: 0, max_value: 1, step_size: 0.1, setpoint_pv: `K${i}` },
      ])
    );
    const t = mountWith(mountSetupView, setUp('va', { ...envDetails(), variables }));
    await flush();
    const asked = t.actions.channelStates.mock.calls.map(([, names]) => names.length);
    expect(asked).toEqual([50, 50, 20]);
    expect(kindOf(rowOf(t.inspector, 'k119'))).toBe('known');
  });
});

describe('an environment that changes while a set-up is open', () => {
  const changed = () => {
    const details = /** @type {any} */ ({ ...envDetails(), revision: 'env-2' });
    details.variables.new_c = { ...details.variables.sol_b, setpoint_pv: 'C:SP' };
    delete details.variables.sol_b;
    return {
      type: /** @type {const} */ ('env/loaded'),
      name: 'injector',
      details,
      presets: {},
      error: null,
    };
  };
  /** @param {HTMLElement} root */
  const notice = (root) => root.querySelector('[data-notice="environment-changed"]');
  /** @param {HTMLElement} root */
  const knobs = (root) =>
    [...root.querySelectorAll('.opt-pick.is-in')].map((n) => n.getAttribute('data-knob'));

  test('a form nobody touched starts again from it', async () => {
    const t = mountWith(mountSetupView, setUp());
    await flush();
    expect(knobs(t.inspector)).toEqual(['phase_a', 'sol_b']);
    t.apply(changed());
    await flush();
    expect(notice(t.inspector)).toBeNull();
    expect(knobs(t.inspector)).toEqual(['phase_a', 'new_c']);
  });

  test('edits are kept until the operator decides, then over the knobs it has now', async () => {
    const t = mountWith(mountSetupView, setUp());
    await flush();
    type(t.inspector.querySelector('#opt-su-knob-0-max'), '5');
    t.apply(changed());
    await flush();
    expect(notice(t.inspector)).not.toBeNull();
    click(t.inspector, 'opt-su-env-keep');
    expect(notice(t.inspector)).toBeNull();
    // A new knob waits to be added; the one that went is gone.
    expect(knobs(t.inspector)).toEqual(['phase_a']);
    click(t.inspector, 'opt-su-save');
    const [config] = t.actions.saveDraft.mock.calls[0];
    expect(config.variables).toEqual(['phase_a']);
    expect(config.variable_overrides.phase_a.max).toBe(5);
  });

  test('Set up again drops the edits', async () => {
    const t = mountWith(mountSetupView, setUp());
    await flush();
    type(t.inspector.querySelector('#opt-su-knob-0-max'), '5');
    t.apply(changed());
    click(t.inspector, 'opt-su-env-again');
    await flush();
    expect(notice(t.inspector)).toBeNull();
    expect(knobs(t.inspector)).toEqual(['phase_a', 'new_c']);
  });
});

describe('no environment at all', () => {
  /** @param {any} rights */
  const empty = (rights) => [
    { type: 'poll/job', job: null, at: 0 },
    { type: 'environments', list: [], error: null },
    { type: 'session', owner: 'op', ownerKnown: true, rights },
    { type: 'setup/open', jobId: null, environment: '', target: '' },
  ];

  test('an admin can make one from the set-up; anyone else reads who can', () => {
    const openEnvironments = vi.fn();
    const admin = mountWith(
      mountSetupView,
      /** @type {any} */ (empty({ admin: true, admins: ['op'], reason: null })),
      { openEnvironments }
    );
    expect(admin.stage.textContent).toContain('No environment exists yet');
    /** @type {HTMLElement} */ (admin.stage.querySelector('button')).click();
    expect(openEnvironments).toHaveBeenCalledWith('new');

    const other = mountWith(
      mountSetupView,
      /** @type {any} */ (empty({ admin: false, admins: ['alice'], reason: null }))
    );
    expect(other.stage.textContent).toContain('alice');
    expect(other.stage.querySelector('button')).toBeNull();
  });
});
