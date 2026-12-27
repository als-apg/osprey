/**
 * Unit tests for outcome-model.js: what the panel says a run left on the
 * machine follows from the fields the service sent, and from nothing else.
 */

import { describe, test, expect } from 'vitest';

import { envDetails, runningJob, storedConfig } from './_fixtures.mjs';
import {
  endReasons,
  knobChanges,
  leftOnMachine,
  outcomeOf,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/outcome-model.js';
import { STOP_WORDS } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/words.js';
import { jobFigures } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/run-model.js';

const INITIAL = { phase_a: 0, sol_b: 3, charge: 0.8 };
const VARIABLES = ['phase_a', 'sol_b'];

/** @param {string} status @param {Record<string, unknown>} [overrides] */
function ended(status, overrides = {}) {
  return runningJob({ status, snapshots: { initial: INITIAL }, ...overrides });
}

/**
 * @param {string} status
 * @param {Record<string, unknown>} [config]
 * @param {Record<string, unknown>} [job]
 */
function machine(status, config = {}, job = {}) {
  const j = ended(status, job);
  // The service fills objective_direction into every stored config.
  const c = storedConfig({ objective_direction: 'MAXIMIZE', ...config });
  return outcomeOf({ status, job: j, config: c, figures: jobFigures(j, c) }).machine;
}

describe('what a completed run left on the machine', () => {
  test('apply_best: the best point, with its values', () => {
    const m = machine('completed', { on_complete: 'apply_best' });
    expect(m.text).toMatch(/best point \(evaluation 2\) was applied/);
    expect(m.values).toEqual({ phase_a: 9, sol_b: 2 });
  });

  test('apply_best of a stored run: the knob values are the best point the service stored', () => {
    // The service applies its best FEASIBLE row and stores it as best_point;
    // here the unconstrained best record (evaluation 2) is not that row.
    const records = runningJob().data;
    const applied = { ...records[2] };
    const config = storedConfig({ objective_direction: 'MAXIMIZE', on_complete: 'apply_best' });
    const figures = jobFigures(ended('completed'), config);
    const m = outcomeOf({ status: 'completed', job: null, config, figures, applied }).machine;
    expect(m.values).toEqual({ phase_a: -9, sol_b: 4 });
    expect(m.written).toBe(true);
  });

  test('restore: the starting setpoints, never "applied"', () => {
    const m = machine('completed', { on_complete: 'restore' });
    expect(m.text).not.toMatch(/applied/);
    expect(m.values).toEqual({ phase_a: 0, sol_b: 3 });
  });

  test('hold: the last point tried, never "applied"', () => {
    const m = machine('completed', { on_complete: 'hold' });
    expect(m.text).not.toMatch(/applied/);
    expect(m.values).toEqual({ phase_a: -9, sol_b: 4 });
  });

  test('without a config read, no end action is claimed and no values are given', () => {
    const j = ended('completed');
    const m = outcomeOf({
      status: 'completed',
      job: j,
      config: null,
      figures: jobFigures(j, null),
    }).machine;
    expect(m.text).not.toMatch(/applied|written back|holds/);
    expect(m.values).toBeNull();
  });
});

describe('what a stopped run left on the machine', () => {
  test('cancelled: the last setpoints written, nothing restored, the best not applied', () => {
    const m = machine('cancelled');
    expect(m.text).toContain(STOP_WORDS.after);
    expect(m.text).toMatch(/best point \(evaluation 2\) was not applied/);
    // A stop can land inside an evaluation after its write: no recorded point
    // is given as the machine's state.
    expect(m.values).toBeNull();
  });

  test('a failed run whose end action writes the start back: what the machine holds is not known', () => {
    const m = machine('error', { on_complete: 'restore' });
    expect(m.written).toBeNull();
    expect(m.values).toBeNull();
    expect(machine('error', { on_complete: 'apply_best' }).written).toBe(true);
  });

  test('a cancelled run leaves the best point unapplied only when its end action would apply it', () => {
    expect(machine('cancelled', { on_complete: 'apply_best' }).unapplied).toBe(2);
    expect(machine('cancelled', { on_complete: 'hold' }).unapplied).toBeNull();
    expect(machine('cancelled', { on_complete: 'restore' }).unapplied).toBeNull();
  });

  test('a stop before any evaluation names no point', () => {
    const m = machine('cancelled', {}, { data: [] });
    expect(m.text).toMatch(/No evaluation was recorded/);
    expect(m.values).toBeNull();
  });
});

/** A run of the simulator that stopped on the way of phase_a. */
const REPORT = {
  known: true,
  between_points: true,
  cause: 'cancelled',
  knobs: [
    { name: 'phase_a', last_written: 3.96, uncertain: false },
    { name: 'sol_b', last_written: null, uncertain: false },
  ],
  detail: 'The move stopped with the knobs between the two points: cancelled.',
};

/** The service's report of a run whose worker ended without an outcome. */
const LOST = { known: false, between_points: false, cause: 'worker_ended', knobs: [], detail: '' };

describe('a run that stopped inside a move', () => {
  /** @param {string|null} status @param {any} report @param {Record<string, unknown>} [config] @param {Record<string, unknown>} [job] */
  function stopped(status, report, config = {}, job = {}) {
    const j = ended(status ?? 'cancelled', { interrupted_move: report, ...job });
    const c = storedConfig({ objective_direction: 'MAXIMIZE', ...config });
    const figures = jobFigures(j, c);
    return status
      ? outcomeOf({ status, job: j, config: c, figures, knobMeta: envDetails().variables })
      : outcomeOf({
          status,
          job: null,
          config: c,
          figures,
          details: { interrupted_move: report },
          knobMeta: envDetails().variables,
        });
  }

  test('says so for every end action and with no evaluation recorded, in place of the usual words', () => {
    for (const [status, config, job] of /** @type {[string, any, any][]} */ ([
      ['cancelled', {}, {}],
      ['error', { on_complete: 'restore' }, {}],
      ['cancelled', {}, { data: [] }],
    ])) {
      const out = stopped(status, REPORT, config, job);
      expect(out.machine.text).toMatch(/left the knobs between two points/);
      expect(out.machine.text).not.toContain(STOP_WORDS.after);
      expect(out.machine.values).toBeNull();
      expect(out.knobsLeft).toHaveLength(2);
      expect(out.knobsLeft[0]).toMatch(/^Buncher phase: last written 3\.96\sdeg\.$/);
    }
  });

  test('the best point is said not to be applied only when the knobs stand between two points', () => {
    expect(stopped('cancelled', REPORT).machine.unapplied).toBe(2);
    // The cancel can have come after the write that applied it.
    const arrived = stopped('cancelled', { ...REPORT, between_points: false });
    expect(arrived.machine.unapplied).toBeNull();
    expect(arrived.machine.text).not.toMatch(/between|not applied/);
    // A write that may have landed can have been the one that applied it.
    const unsure = stopped('cancelled', {
      ...REPORT,
      cause: 'write_failed',
      knobs: [{ name: 'phase_a', last_written: 3.96, uncertain: true }],
    });
    expect(unsure.machine.unapplied).toBeNull();
    expect(unsure.machine.text).not.toMatch(/not applied/);
  });

  test('a stored run the service no longer holds a job of takes it from its results', () => {
    const out = stopped(null, REPORT);
    expect(out.kind).toBe('unknown');
    expect(out.machine.text).toMatch(/no longer holds the status/);
    expect(out.machine.text).toMatch(/between two points/);
    expect(out.knobsLeft[0]).toMatch(/3\.96/);
    expect(out.tone).toBe('warn');
  });

  test('a report that does not know: no setpoint, and to check the machine', () => {
    const out = stopped('error', LOST);
    expect(out.machine.text).toMatch(/Check the machine/);
    expect(out.machine.text).not.toMatch(/last setpoints|between/);
    expect(out.machine.written).toBeNull();
    expect(out.knobsLeft).toEqual([]);
  });
});

describe('runs that wrote nothing', () => {
  test('a readonly run', () => {
    const m = machine('completed', { execution_mode: 'readonly' });
    expect(m.text).toMatch(/Nothing was written/);
    expect(m.written).toBe(false);
    expect(m.values).toBeNull();
  });

  test('a run whose write request ended before anyone approved it', () => {
    const auth = { state: 'ended', reason: 'released', detail: 'The request is withdrawn.' };
    const m = machine('cancelled', {}, { data: [], write_authorization: auth });
    expect(m.text).toMatch(/Nothing was written/);
  });
});

describe('a stored run without its status', () => {
  test('says that how it ended and what it left are not known', () => {
    const out = outcomeOf({ status: null, job: null, config: storedConfig(), figures: null });
    expect(out.kind).toBe('unknown');
    expect(out.machine.text).toMatch(/not known/);
    expect(out.machine.values).toBeNull();
    expect(
      leftOnMachine({ kind: 'unknown', config: null, figures: null, variables: [] }).written
    ).toBeNull();
  });
});

describe('the reasons for the end', () => {
  test('any other failure keeps its words: the job error and the reason the authorization ended', () => {
    const job = ended('error', {
      error_message: 'A write was outside the approved range',
      write_authorization: {
        state: 'ended',
        reason: 'auth_lease_lapsed',
        detail: 'The lease lapsed.',
      },
    });
    const reasons = endReasons(job);
    expect(reasons[0]).toBe('A write was outside the approved range');
    expect(reasons[1]).toMatch(/auth_lease_lapsed/);
    expect(reasons[1]).toMatch(/The lease lapsed/);
    const c = storedConfig();
    expect(outcomeOf({ status: 'error', job, config: c, figures: jobFigures(job, c) }).lead).toBe(
      'Stopped at evaluation 3.'
    );
    const none = { ...job, data: [] };
    expect(outcomeOf({ status: 'error', job: none, config: c, figures: null }).lead).toBe(
      'Failed.'
    );
  });

  test('the chart marks where a stopped run ended', () => {
    const j = ended('cancelled');
    const c = storedConfig();
    const out = outcomeOf({ status: 'cancelled', job: j, config: c, figures: jobFigures(j, c) });
    expect(out.end).toEqual({ index: 2, label: 'cancelled', tone: 'warning' });
  });
});

describe('an approval a person or the clock ended', () => {
  /**
   * The service's error for an approval that ended for `reason`, with its detail.
   * @param {string} reason @param {string|null} detail
   */
  const serviceError = (reason, detail) =>
    `The run's write authorization ended [${reason}]: Writes are refused because the ` +
    "program's write authorization has ended; ask the operator to approve a new " +
    `authorization.${detail ? ` ${detail}` : ''}`;

  /**
   * The outcome of a failed run whose approval ended for `reason` with `detail`.
   * @param {string} reason @param {string|null} detail @param {Record<string, unknown>} [job]
   */
  function endedBy(reason, detail, job = {}) {
    const j = ended('error', {
      error_message: serviceError(reason, detail),
      write_authorization: {
        state: 'ended',
        owner: 'carol',
        id: 'req-0123456789',
        steps: 11,
        approver: null,
        reason,
        detail,
      },
      ...job,
    });
    const c = storedConfig({ objective_direction: 'MAXIMIZE' });
    return outcomeOf({ status: 'error', job: j, config: c, figures: jobFigures(j, c) });
  }

  test('a declined request: who declined it is the reason, and nothing was written', () => {
    const out = endedBy('auth_revoked', 'Declined by dave.', { data: [] });
    expect(out.reasons).toEqual(['Declined by dave.']);
    expect(out.lead).toBe('Not approved.');
    expect(out.machine.text).toMatch(/Nothing was written/);
    expect(out.machine.written).toBe(false);
  });

  test('a declined request of a run whose end action restores still wrote nothing', () => {
    const j = ended('error', {
      data: [],
      write_authorization: { state: 'ended', reason: 'auth_revoked', detail: 'Declined by dave.' },
    });
    const c = storedConfig({ on_complete: 'restore' });
    const out = outcomeOf({ status: 'error', job: j, config: c, figures: jobFigures(j, c) });
    expect(out.machine.written).toBe(false);
  });

  test('a withdrawn approval names who stopped it, and where the run stopped', () => {
    const out = endedBy('auth_revoked', 'Stopped by dave.');
    expect(out.reasons).toEqual(['Its write approval was withdrawn. Stopped by dave.']);
    expect(out.lead).toBe('Stopped at evaluation 3.');
    expect(out.machine.text).toContain(STOP_WORDS.after);
  });

  test('a refused write that names who stopped it names them too', () => {
    const detail =
      "Writes are refused because the program's write authorization has ended. " +
      'Stopped by d.smith.\n[osprey-refusal: auth_revoked]';
    expect(endedBy('auth_revoked', detail).reasons).toEqual([
      'Its write approval was withdrawn. Stopped by d.smith.',
    ]);
  });

  test('a withdrawn approval that names nobody says it was withdrawn, and nothing else', () => {
    const lease = 'The lease could not be renewed; the run makes no further write.';
    expect(endedBy('auth_revoked', lease).reasons).toEqual(['Its write approval was withdrawn.']);
    expect(endedBy('auth_revoked', null).reasons).toEqual(['Its write approval was withdrawn.']);
  });

  test('an expired approval has words of its own', () => {
    const out = endedBy('auth_expired', null, { data: [] });
    expect(out.reasons).toEqual(['Its write approval expired.']);
    expect(out.lead).toBe('Stopped before any evaluation was recorded.');
    expect(out.machine.written).not.toBe(false);
  });
});

test('knob changes need a value before and after', () => {
  expect(knobChanges(VARIABLES, { phase_a: 0 }, { phase_a: 9, sol_b: 2 })).toEqual([
    { name: 'phase_a', from: 0, to: 9, delta: 9 },
  ]);
  expect(knobChanges(VARIABLES, null, { phase_a: 9 })).toEqual([]);
});
