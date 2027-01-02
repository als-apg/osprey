/**
 * Tests for the review screens (review-view.js) and the rules of Start that
 * hold on them: Start starts only on a click, and only the job and revision
 * the view drew; a draft that changed while on screen holds Start until it is
 * acknowledged; a session with no account warns and leaves Start enabled; a
 * refused Start shows its reason and is not sent again; a reading of the
 * machine never rebuilds Start. The inspector opens on a summary of the draft,
 * one row per fact, over a folder of every stored value that stays as the
 * operator left it; Edit draft sits beside Start. The line on how long the
 * service keeps the draft follows the clock and rewrites only itself; a draft
 * that is no longer kept holds Start and offers to set it up again.
 */

import { afterEach, beforeEach, describe, test, expect, vi } from 'vitest';

import { envDetails, storedConfig } from './_fixtures.mjs';
import { KNOWN_LIMITS, flush, mountOver, mountWith } from './_views.mjs';
import {
  OWNER_UNKNOWN_NOTICE,
  approvalEnvKey,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/approval-model.js';
import {
  DRAFT_GONE,
  KEEP_RULE,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/draft-keep.js';
import { MOVED_WINDOW } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/config-sections.js';
import { mountReviewView } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/review-view.js';

const KEY = approvalEnvKey(storedConfig());

/**
 * @param {any[]} more
 * @param {Record<string, any>} [job]  more fields of the draft the poll read
 * @param {number} [at]  when the poll read it
 */
function draft(more = /** @type {any[]} */ ([]), job = {}, at = 0) {
  return [
    {
      type: 'poll/job',
      job: { job_id: 'j1', status: 'created', environment_name: 'injector', ...job },
      at,
    },
    { type: 'poll/config', jobId: 'j1', revision: 'rev-1', config: storedConfig() },
    { type: 'approvalEnv/reset', key: KEY },
    {
      type: 'approvalEnv/loaded',
      env: { key: KEY, details: envDetails(), readbacks: { phase_a: 1 }, models: [], error: null },
    },
    { type: 'session', owner: 'op1', ownerKnown: true },
    ...more,
  ];
}

/** @param {HTMLElement} root */
const startBtn = (root) => /** @type {HTMLButtonElement} */ (root.querySelector('#start-btn'));

describe('Start on the review', () => {
  test('starts only on a click, and only the job and revision that were drawn', () => {
    const t = mountWith(mountReviewView, draft());
    expect(t.screen().id).toBe('review');
    t.apply({
      type: 'poll/job',
      job: { job_id: 'j1', status: 'created', environment_name: 'injector' },
      at: 1,
    });
    expect(t.actions.start).not.toHaveBeenCalled();
    expect(startBtn(t.inspector).disabled).toBe(false);
    startBtn(t.inspector).click();
    expect(t.actions.start).toHaveBeenLastCalledWith({ jobId: 'j1', revision: 'rev-1' });
    const primary = t.primary();
    expect(primary).toMatchObject({ disabled: false, key: expect.stringContaining('rev-1') });
    primary.onClick();
    expect(t.actions.start).toHaveBeenLastCalledWith({ jobId: 'j1', revision: 'rev-1' });
  });

  test('a draft that changed on screen holds Start until it is acknowledged', () => {
    const t = mountWith(mountReviewView, draft());
    t.apply({
      type: 'poll/config',
      jobId: 'j1',
      revision: 'rev-2',
      config: storedConfig({ n_iterations: 99 }),
    });
    expect(t.screen().id).toBe('review-changed');
    expect(startBtn(t.inspector).disabled).toBe(true);
    expect(t.primary()).toMatchObject({ disabled: true });
    expect(t.inspector.querySelector('[data-notice="changed"]')).not.toBeNull();
    // The new values are the ones on screen.
    expect(t.inspector.querySelector('[data-field="iterations"]')?.textContent).toBe('99');
    expect(t.inspector.querySelector('[data-row="evaluations"] .opt-gl-val')?.textContent).toBe(
      '102'
    );

    const ack = /** @type {HTMLInputElement} */ (t.inspector.querySelector('#reviewed-check'));
    ack.checked = true;
    ack.dispatchEvent(new Event('change'));
    expect(t.actions.markReviewed).toHaveBeenCalledTimes(1);
    expect(t.actions.start).not.toHaveBeenCalled();

    t.apply({ type: 'approval/reviewed' });
    expect(startBtn(t.inspector).disabled).toBe(false);
    startBtn(t.inspector).click();
    expect(t.actions.start).toHaveBeenLastCalledWith({ jobId: 'j1', revision: 'rev-2' });
  });

  test('with no account the review warns beside Start, and Start stays enabled', () => {
    const t = mountWith(
      mountReviewView,
      draft([{ type: 'session', owner: null, ownerKnown: false }])
    );
    expect(t.screen().id).toBe('review-no-owner');
    const warning = t.inspector.querySelector('.opt-insp-foot [data-notice="start-warning"]');
    expect(warning?.textContent).toBe(OWNER_UNKNOWN_NOTICE);
    expect(startBtn(t.inspector).disabled).toBe(false);
    expect(t.primary()).toMatchObject({ disabled: false });
    expect(t.inspector.querySelector('.opt-foot-note')?.textContent).toContain('no account');
  });

  test('a refused Start shows the reason and is not sent again', () => {
    const t = mountWith(mountReviewView, draft());
    t.apply(
      { type: 'start/sent' },
      { type: 'start/answered', error: 'write authorization refused: owner_unknown' }
    );
    const refusal = t.inspector.querySelector('[data-notice="refused"]');
    expect(refusal?.getAttribute('role')).toBe('alert');
    expect(refusal?.textContent).toContain('owner_unknown');
    t.apply({
      type: 'poll/job',
      job: { job_id: 'j1', status: 'created', environment_name: 'injector' },
      at: 2,
    });
    expect(t.actions.start).not.toHaveBeenCalled();
  });

  test('a new reading of the machine moves the stage, never Start', () => {
    const t = mountWith(mountReviewView, draft());
    const before = startBtn(t.inspector);
    const primaryKey = t.primary().key;
    t.apply({ type: 'approvalEnv/readbacks', key: KEY, readbacks: { phase_a: 5, sol_b: 3 } });
    expect(startBtn(t.inspector)).toBe(before);
    expect(t.primary().key).toBe(primaryKey);
    expect(t.stage.querySelector('[data-knob="sol_b"] [data-mark="now"]')).not.toBeNull();
  });

  test('Start is held while the draft is still loading', () => {
    const t = mountWith(mountReviewView, [
      { type: 'poll/job', job: { job_id: 'j1', status: 'created' }, at: 0 },
    ]);
    expect(startBtn(t.inspector).disabled).toBe(true);
    expect(t.primary()).toMatchObject({ disabled: true });
  });

  test('Start stays the last control of the foot, with Edit draft beside it', () => {
    const t = mountWith(mountReviewView, draft());
    const last = () =>
      [...(t.inspector.querySelector('.opt-review-foot')?.lastElementChild?.children || [])].map(
        (b) => b.id
      );
    expect(last()).toEqual(['edit-draft-btn', 'start-btn']);
    // A notice that arrives late, then a changed draft: both go above Start.
    t.apply({ type: 'session', owner: null, ownerKnown: false });
    expect(t.inspector.querySelector('[data-notice="start-warning"]')).not.toBeNull();
    expect(last()).toEqual(['edit-draft-btn', 'start-btn']);
    t.apply({ type: 'poll/config', jobId: 'j1', revision: 'rev-2', config: storedConfig() });
    expect(t.inspector.querySelector('#reviewed-check')).not.toBeNull();
    expect(last()).toEqual(['edit-draft-btn', 'start-btn']);
  });
});

describe('what the review shows', () => {
  test('windows the service moved on save are marked, on the stage and in the settings', () => {
    const t = mountWith(
      mountReviewView,
      draft([
        {
          type: 'setup/saved',
          note: { jobId: 'j1', tone: 'warn', text: 'Draft created — moved.', moved: ['phase_a'] },
        },
      ])
    );
    expect(t.inspector.querySelector('[data-notice="saved"]')?.textContent).toContain('moved');
    expect(
      t.stage.querySelector('.opt-knob-row[data-knob="phase_a"]')?.classList.contains('is-warn')
    ).toBe(true);
    expect(
      t.inspector.querySelector('.opt-cfg-knob[data-knob="phase_a"]')?.classList.contains('is-warn')
    ).toBe(true);
    // The summary carries the same flag on the knob's row, outside the folder.
    const row = t.inspector.querySelector('[data-part="glance"] [data-name="phase_a"]');
    expect(row?.getAttribute('data-tone')).toBe('warn');
    expect(row?.querySelector('.opt-gl-flag')?.textContent).toBe(MOVED_WINDOW);
    expect(
      t.stage.querySelector('.opt-knob-row[data-knob="sol_b"]')?.classList.contains('is-warn')
    ).toBe(false);
  });

  test('the summary comes first under the notices, its stored values folded under it', () => {
    const t = mountWith(
      mountReviewView,
      draft([
        {
          type: 'setup/saved',
          note: { jobId: 'j1', tone: 'ok', text: 'Draft created.', moved: [] },
        },
      ])
    );
    const body = /** @type {HTMLElement} */ (t.inspector.querySelector('.opt-insp-body'));
    expect(
      [...body.children].map((c) => /** @type {HTMLElement} */ (c).dataset.notice || c.tagName)
    ).toEqual(['saved', 'DL', 'SECTION', 'DETAILS']);
    expect(
      [...body.querySelectorAll('[data-part="glance"] > dd')].map(
        (d) => /** @type {HTMLElement} */ (d).dataset.row
      )
    ).toEqual([
      'machine',
      'environment',
      'objective',
      'knob',
      'knob',
      'method',
      'evaluations',
      'end',
    ]);
    const fold = /** @type {HTMLDetailsElement} */ (body.querySelector('details'));
    expect(fold.open).toBe(false);
    expect(fold.querySelector('summary')?.textContent).toBe('All stored values');
    expect(
      [...fold.querySelectorAll('[data-section]')].map((s) => s.getAttribute('data-section'))
    ).toEqual(['where', 'goal', 'knobs', 'search', 'end', 'advanced']);
  });

  test('the folder stays open or closed across the redraws, and closes for another draft', () => {
    const t = mountWith(mountReviewView, draft());
    const fold = () =>
      /** @type {HTMLDetailsElement} */ (t.inspector.querySelector('[data-part="all-values"]'));
    const summary = () => /** @type {HTMLElement} */ (fold().querySelector('summary'));
    expect(fold().open).toBe(false);
    summary().click();
    expect(fold().open).toBe(true);

    // A refused Start, then a new revision: each draws the inspector again.
    let start = startBtn(t.inspector);
    t.apply({ type: 'start/sent' }, { type: 'start/answered', error: 'refused' });
    expect(startBtn(t.inspector)).not.toBe(start);
    expect(fold().open).toBe(true);
    start = startBtn(t.inspector);
    t.apply({
      type: 'poll/config',
      jobId: 'j1',
      revision: 'rev-2',
      config: storedConfig({ n_iterations: 99 }),
    });
    expect(startBtn(t.inspector)).not.toBe(start);
    expect(fold().open).toBe(true);
    expect(fold().querySelector('[data-field="iterations"]')?.textContent).toBe('99');

    // Closed by the operator, it stays closed.
    summary().click();
    t.apply({ type: 'approval/reviewed' });
    expect(fold().open).toBe(false);

    // Another draft opens with the folder closed.
    summary().click();
    t.apply(
      {
        type: 'poll/job',
        job: { job_id: 'j2', status: 'created', environment_name: 'injector' },
        at: 3,
      },
      { type: 'poll/config', jobId: 'j2', revision: 'rev-9', config: storedConfig() }
    );
    expect(t.state.approval.jobId).toBe('j2');
    expect(fold().open).toBe(false);
  });

  test('the objective is read on the draft target, and Edit draft opens the set-up', () => {
    const t = mountWith(mountReviewView, draft());
    expect(t.actions.read).toHaveBeenCalledWith('observables', 'injector', 'va', ['charge']);
    const edit = /** @type {HTMLButtonElement} */ (t.inspector.querySelector('#edit-draft-btn'));
    // A labelled button in the foot, beside Start; the head has none.
    expect(edit.textContent).toBe('Edit draft');
    expect(edit.closest('.opt-insp-foot')).not.toBeNull();
    expect(edit.nextElementSibling).toBe(startBtn(t.inspector));
    expect(t.inspector.querySelector('.opt-insp-head #edit-draft-btn')).toBeNull();
    expect(edit.disabled).toBe(false);
    edit.click();
    expect(t.actions.editDraft).toHaveBeenCalledTimes(1);
    expect(t.inspector.querySelector('.opt-foot-note')?.textContent).toContain('op1');
  });
});

describe('an environment that changes while its draft is reviewed', () => {
  const REFUSED = {
    state: 'refused',
    low: null,
    high: null,
    largest_step: null,
    writable: null,
    reason: 'NEW:SP is not in the limits file',
  };

  /**
   * A service whose draft j1 was made from `injector` at env-1, on screen.
   * `change` puts phase_a on NEW:SP, which the limits refuse.
   */
  async function reviewed() {
    const world = {
      revision: 'env-1',
      channel: 'A:SP',
      listDown: false,
      /** Holds the next read of the environment, answered as it was asked. */
      hold: /** @type {Promise<void>|null} */ (null),
      change() {
        world.revision = 'env-2';
        world.channel = 'NEW:SP';
      },
    };
    const config = storedConfig({ environment_id: 'injector', environment_revision: 'env-1' });
    const t = await mountOver(mountReviewView, {
      'GET /environments': () =>
        world.listDown
          ? { status: 503, body: { detail: 'service away' } }
          : [{ id: 'injector', name: 'injector', revision: world.revision }],
      'GET /environments/injector': async () => {
        const details = /** @type {any} */ ({ ...envDetails(), revision: world.revision });
        details.variables.phase_a.setpoint_pv = world.channel;
        const { hold } = world;
        world.hold = null;
        await hold;
        return details;
      },
      'GET /environments/injector/variables': () => ({}),
      'GET /environments/injector/observables': () => ({}),
      'GET /environments/channels/states': (query) =>
        Object.fromEntries(
          query.getAll('names').map((n) => [n, n === 'NEW:SP' ? REFUSED : KNOWN_LIMITS])
        ),
      'GET /models': () => [],
      'GET /jobs/current': () => ({ job_id: 'j1' }),
      'GET /jobs/j1': () => ({ job_id: 'j1', status: 'created' }),
      'GET /jobs/j1/config': () => ({
        status: 200,
        body: config,
        headers: { 'X-Config-Revision': 'rev-1' },
      }),
      'GET /jobs': () => [],
      'GET /results': () => [],
      'PUT /relay/environments/injector': () => {
        world.change();
        return {};
      },
      'POST /relay/jobs/j1/start': () => ({
        status: 409,
        body: { detail: "This draft was not made from environment 'injector' as it is now." },
      }),
    });
    const row = () =>
      /** @type {HTMLElement} */ (t.inspector.querySelector('[data-limits-of="phase_a"]'));
    const changed = () => t.inspector.querySelector('[data-notice="environment-changed"]');
    await vi.waitFor(() => expect(row().textContent).toContain('limits known'));
    expect(changed()).toBeNull();
    const saysChanged = () =>
      vi.waitFor(() => {
        expect(changed()?.textContent).toContain('review it again');
        expect(row().textContent).toContain('NEW:SP');
        expect(row().textContent).toContain('writes refused');
        expect(t.inspector.textContent).not.toContain('A:SP');
      });
    return { ...t, world, row, changed, saysChanged };
  }

  test('saved in this panel: the old limits go at once, then the review says so', async () => {
    const t = await reviewed();
    await t.actions.saveEnvironment({}, 'va', { id: 'injector', revision: 'env-1' });
    expect(t.inspector.querySelector('.opt-lim')?.textContent).toContain('Reading the environment');
    expect(t.inspector.textContent).not.toContain('limits known');
    expect(startBtn(t.inspector).disabled).toBe(true);
    await t.poll();
    await t.saysChanged();
  });

  test('changed by someone else: Check again finds it', async () => {
    const t = await reviewed();
    t.world.change();
    /** @type {HTMLElement} */ (t.inspector.querySelector('#opt-limits-again')).click();
    expect(t.row().textContent).not.toContain('limits known');
    await t.saysChanged();
  });

  test('changed by someone else: a refused start finds it', async () => {
    const t = await reviewed();
    t.world.change();
    startBtn(t.inspector).click();
    await t.saysChanged();
    expect(t.inspector.querySelector('[data-notice="refused"]')?.textContent).toContain(
      'as it is now'
    );
  });

  test('a list that cannot be read again is said beside the limits', async () => {
    const t = await reviewed();
    t.world.change();
    t.world.listDown = true;
    /** @type {HTMLElement} */ (t.inspector.querySelector('#opt-limits-again')).click();
    await vi.waitFor(() =>
      expect(t.inspector.querySelector('[data-notice="environments"]')?.textContent).toContain(
        'may not show here'
      )
    );
  });

  test('a late answer with the old content does not take the place of the new one', async () => {
    const t = await reviewed();
    let open = () => {};
    t.world.hold = new Promise((resolve) => (open = () => resolve(undefined)));
    // A read under way, then the change, then the read that follows it.
    t.store.dispatch({ type: 'env/forget', names: ['injector'] });
    await t.poll();
    await t.actions.saveEnvironment({}, 'va', { id: 'injector', revision: 'env-1' });
    await t.poll();
    await t.saysChanged();
    open();
    await flush();
    await t.saysChanged();
  });

  test('once started, the run keeps the environment it was reviewed with', () => {
    const t = mountWith(mountReviewView, draft());
    t.apply({ type: 'poll/job', job: { job_id: 'j1', status: 'running' }, at: 1 });
    t.apply({ type: 'env/forget', names: ['injector'] });
    expect(t.state.approvalEnv.details?.name).toBe('injector');
  });
});

describe('how long the draft is kept', () => {
  const T0 = Date.parse('2026-12-01T10:00:00Z');
  const MIN = 60_000;

  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(T0);
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  /**
   * A draft the service made `age` ms before now, read by the poll now.
   *
   * @param {number} age
   * @param {any[]} [more]
   */
  const aged = (age, more = []) =>
    draft(more, { created_at: new Date(T0 - age).toISOString() }, T0);

  /** @param {HTMLElement} root */
  const keepLine = (root) => /** @type {HTMLElement} */ (root.querySelector('[data-keep]'));

  test('counts down in minutes, then seconds, rewriting only its own line', () => {
    const t = mountWith(mountReviewView, aged(3.5 * MIN));
    const line = keepLine(t.inspector);
    expect(line.textContent).toBe('This draft is kept for 6 more minutes.');
    expect(line.classList.contains('is-warn')).toBe(false);
    const start = startBtn(t.inspector);
    const stage = t.stage.firstElementChild?.firstElementChild;
    const primaryKey = t.primary().key;

    vi.advanceTimersByTime(31_000);
    expect(line.textContent).toBe('This draft is kept for 5 more minutes.');
    vi.advanceTimersByTime(4 * MIN);
    expect(line.textContent).toBe('This draft is kept for 1 more minute.');
    vi.advanceTimersByTime(MIN);
    expect(line.textContent).toBe('This draft is kept for 59 more seconds.');
    vi.advanceTimersByTime(1000);
    expect(line.textContent).toBe('This draft is kept for 58 more seconds.');

    // The same line, the same Start, the same stage: nothing else was drawn.
    expect(keepLine(t.inspector)).toBe(line);
    expect(startBtn(t.inspector)).toBe(start);
    expect(startBtn(t.inspector).disabled).toBe(false);
    expect(t.stage.firstElementChild?.firstElementChild).toBe(stage);
    expect(t.primary().key).toBe(primaryKey);
    expect(t.primary()).toMatchObject({ disabled: false });
    expect(vi.getTimerCount()).toBe(1);
  });

  test('is a warning under two minutes left', () => {
    const t = mountWith(mountReviewView, aged(8 * MIN));
    const line = keepLine(t.inspector);
    expect(line.textContent).toBe('This draft is kept for 2 more minutes.');
    expect(line.classList.contains('is-warn')).toBe(false);
    vi.advanceTimersByTime(1000);
    expect(line.textContent).toBe('This draft is kept for 1 more minute.');
    expect(line.classList.contains('is-warn')).toBe(true);
    expect(startBtn(t.inspector).disabled).toBe(false);
  });

  test('when the time is over, Start is held and the screen says so', () => {
    const setUpFrom = vi.fn();
    const t = mountWith(mountReviewView, aged(10 * MIN - 2000), { setUpFrom });
    expect(startBtn(t.inspector).disabled).toBe(false);
    vi.advanceTimersByTime(2000);

    const line = keepLine(t.inspector);
    expect(line.textContent).toBe(DRAFT_GONE);
    expect(line.classList.contains('is-warn')).toBe(true);
    expect(startBtn(t.inspector).disabled).toBe(true);
    expect(startBtn(t.inspector).title).toBe(DRAFT_GONE);
    expect(t.primary()).toMatchObject({ disabled: true, why: DRAFT_GONE });
    // Edit draft is held where the pencil was, and stays beside Start.
    expect(t.inspector.querySelector('#edit-draft-btn')?.hasAttribute('disabled')).toBe(true);
    expect(startBtn(t.inspector).previousElementSibling?.id).toBe('edit-draft-btn');
    expect(t.stage.textContent).toContain('This draft is no longer kept');
    expect(vi.getTimerCount()).toBe(0);

    startBtn(t.inspector).click();
    expect(t.actions.start).not.toHaveBeenCalled();
    const again = /** @type {HTMLButtonElement} */ (t.stage.querySelector('button'));
    expect(again.textContent).toBe('Set it up again');
    again.click();
    expect(setUpFrom).toHaveBeenCalledWith(storedConfig());
  });

  test('when the poll finds the draft gone, the review says so in place of a raw refusal', () => {
    const t = mountWith(mountReviewView, aged(MIN));
    expect(keepLine(t.inspector).textContent).toBe('This draft is kept for 9 more minutes.');
    t.apply(
      { type: 'start/sent' },
      { type: 'start/answered', error: 'Job j1 not found' },
      { type: 'poll/job', job: null, at: T0 + 1000 }
    );
    expect(t.screen().id).toBe('review');
    expect(keepLine(t.inspector).textContent).toBe(DRAFT_GONE);
    expect(startBtn(t.inspector).disabled).toBe(true);
    expect(t.primary()).toMatchObject({ disabled: true, why: DRAFT_GONE });
    expect(t.stage.textContent).toContain('This draft is no longer kept');
    expect(t.inspector.textContent).not.toContain('not found');
    expect(t.inspector.querySelector('[data-notice="refused"]')).toBeNull();
    // Its values go to the set-up, not to a half-read list here.
    expect(t.inspector.querySelector('[data-field]')).toBeNull();
    expect(t.inspector.querySelector('[data-gone]')?.textContent).toBe(
      'Set it up again opens a new set-up with the values of this draft.'
    );
  });

  test('a draft read again well after the count ended states the rule, and Start comes back', () => {
    const t = mountWith(mountReviewView, aged(10 * MIN - 1000));
    vi.advanceTimersByTime(1000);
    expect(startBtn(t.inspector).disabled).toBe(true);
    vi.advanceTimersByTime(6000);
    t.apply({
      type: 'poll/job',
      job: {
        job_id: 'j1',
        status: 'created',
        environment_name: 'injector',
        created_at: new Date(T0 - 10 * MIN + 1000).toISOString(),
      },
      at: Date.now(),
    });
    expect(keepLine(t.inspector).textContent).toBe(KEEP_RULE);
    expect(startBtn(t.inspector).disabled).toBe(false);
  });

  test('with no creation time it states the rule, with no timer', () => {
    const t = mountWith(mountReviewView, draft());
    const line = keepLine(t.inspector);
    expect(line.textContent).toBe(KEEP_RULE);
    expect(line.textContent).toBe('An unstarted draft is kept for 10 minutes after its last save.');
    expect(line.classList.contains('is-warn')).toBe(false);
    expect(startBtn(t.inspector).disabled).toBe(false);
    expect(vi.getTimerCount()).toBe(0);
  });

  test('the timer stops when the screen leaves', () => {
    const t = mountWith(mountReviewView, aged(MIN));
    expect(vi.getTimerCount()).toBe(1);
    const line = keepLine(t.inspector);
    t.view.unmount?.();
    expect(vi.getTimerCount()).toBe(0);
    vi.advanceTimersByTime(10 * MIN);
    expect(line.textContent).toBe('This draft is kept for 9 more minutes.');
  });
});
