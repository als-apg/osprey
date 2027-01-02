/**
 * Tests for the review's summary of a stored draft (draft-glance.js): one row
 * per fact, in order, from the stored config; every flag of the settings on
 * the row of its field, so none is only inside the folder; a flag of a field
 * with no row on the folder's summary; the folder closed, holding the
 * settings by section unchanged.
 */

import { describe, test, expect } from 'vitest';

import { envDetails, storedConfig } from './_fixtures.mjs';
import {
  MOVED_WINDOW,
  configFlags,
  configSections,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/config-sections.js';
import {
  draftGlance,
  fillFold,
  glanceFold,
  placeFlags,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/draft-glance.js';

const ENV = /** @type {any} */ (envDetails());
const MODELS = [{ label: 'm', path: 'm.joblib', variables: ['phase_a', 'sol_b', 'kick_c'] }];

/**
 * The summary and the folder of `config`, as the review draws them.
 *
 * @param {Record<string, any>} config
 * @param {{ env?: any, models?: any[]|null, moved?: string[], environmentLabel?: string|null }} [o]
 */
function glance(
  config,
  { env = ENV, models = [], moved = [], environmentLabel = 'Injector' } = {}
) {
  const [table, fold] = draftGlance(
    /** @type {any} */ (config),
    env,
    models,
    { environmentLabel, moved },
    glanceFold()
  );
  return { table, fold: /** @type {HTMLDetailsElement} */ (fold) };
}

/** @param {HTMLElement} table */
const rowKeys = (table) => [...table.querySelectorAll('dd')].map((d) => d.dataset.row);
/** @param {HTMLElement} table */
const terms = (table) => [...table.querySelectorAll('dt')].map((d) => d.textContent);
/** @param {HTMLElement} table @param {string} row */
const value = (table, row) =>
  table.querySelector(`dd[data-row="${row}"] > .opt-gl-val`)?.textContent ?? null;

/**
 * The flags a row shows: text and tone.
 *
 * @param {HTMLElement} table
 * @param {string} selector  the row
 */
const flagsOn = (table, selector) =>
  [...table.querySelectorAll(`${selector} > .opt-gl-flag`)].map((f) => ({
    text: f.textContent,
    tone: f.classList.contains('is-err') ? 'err' : 'warn',
  }));

/** The quieter line of a row. @param {HTMLElement} table @param {string} row */
const more = (table, row) =>
  table.querySelector(`dd[data-row="${row}"] > .opt-gl-more`)?.textContent;

describe('the rows of the summary', () => {
  test('two knobs, no preset, no stored first tries, no constraint', () => {
    const { table } = glance(storedConfig());
    expect(rowKeys(table)).toEqual([
      'machine',
      'environment',
      'objective',
      'knob',
      'knob',
      'method',
      'evaluations',
      'end',
    ]);
    // One term over the rows of the knobs.
    expect(terms(table)).toEqual([
      'Machine',
      'Environment',
      'Objective',
      'Knobs',
      'Method',
      'Evaluations',
      'At the end',
    ]);
    expect(value(table, 'machine')).toBe('Virtual');
    expect(value(table, 'environment')).toBe('Injector');
    expect(value(table, 'objective')).toBe('Maximise Charge');
    const knobs = [...table.querySelectorAll('dd[data-row="knob"]')];
    expect(knobs.map((k) => /** @type {HTMLElement} */ (k).dataset.name)).toEqual([
      'phase_a',
      'sol_b',
    ]);
    expect(knobs.map((k) => k.querySelector('.opt-gl-val')?.textContent)).toEqual([
      'Buncher phase',
      'sol_b',
    ]);
    expect(knobs.map((k) => k.querySelector('.opt-gl-range')?.textContent)).toEqual([
      '-18 to 18 deg · step 0.5',
      '2 to 4 A · step 0.01',
    ]);
    // Only a knob that has a largest change says one.
    expect(knobs.map((k) => k.querySelector('.opt-gl-more')?.textContent)).toEqual([
      'Largest change per write: 20 deg',
      undefined,
    ]);
    // The channel of a knob with a description is in its tip.
    expect(knobs[0].querySelector('.opt-gl-val')?.getAttribute('title')).toContain('phase_a');
    expect(value(table, 'method')).toBe('Bayesian (UCB)');
    expect(table.querySelector('dd[data-row="method"] .opt-gl-more')).toBeNull();
    // 30 iterations and the first tries the service derives, max(2, 2 + 1).
    expect(value(table, 'evaluations')).toBe('33');
    expect(more(table, 'evaluations')).toBe('Up to 102 writes');
    expect(value(table, 'end')).toBe('Apply best');
    expect(table.querySelector('dd[data-row="end"] > .opt-gl-val')?.getAttribute('title')).toBe(
      'At the end the knobs are set to the best point found.'
    );
    expect(table.querySelector('[data-tone]')).toBeNull();
  });

  test('one knob, a preset, stored first tries and constraints', () => {
    const { table } = glance(
      storedConfig({
        variables: ['phase_a'],
        preset: 'phases',
        n_initial_samples: 4,
        on_complete: 'hold',
        objective_name: 'loss',
        constraints: {
          charge: { type: 'GREATER_THAN', value: 1.2 },
          plain: { type: 'LESS_THAN', value: 3 },
        },
      })
    );
    expect(rowKeys(table)).toEqual([
      'machine',
      'environment',
      'objective',
      'knob',
      'method',
      'evaluations',
      'end',
      'constraints',
    ]);
    expect(terms(table)).toContain('Knob');
    expect(terms(table).at(-1)).toBe('Must hold');
    expect(value(table, 'environment')).toBe('Injector · preset phases');
    // An observable with no display name and no direction of its own.
    expect(value(table, 'objective')).toBe('Minimise loss');
    expect(value(table, 'evaluations')).toBe('34, including 4 first tries');
    expect(value(table, 'end')).toBe('Hold last');
    expect(
      [...table.querySelectorAll('dd[data-row="constraints"] .opt-gl-stack > span')].map(
        (s) => s.textContent
      )
    ).toEqual(['Charge stays above 1.2', 'plain stays below 3']);
  });

  test('one stored first try reads as one; the environment falls back to its name', () => {
    const { table } = glance(storedConfig({ n_initial_samples: 1 }), { environmentLabel: null });
    expect(value(table, 'evaluations')).toBe('31, including 1 first try');
    expect(value(table, 'environment')).toBe('injector');
  });

  test('a model file shows under the method, with the channels it holds fixed', () => {
    const { table } = glance(storedConfig({ model_file: 'm.joblib' }), { models: MODELS });
    expect(table.querySelector('dd[data-row="method"] .opt-gl-more')?.textContent).toBe(
      'Model m.joblib (fixed at their values now: kick_c)'
    );
    // A Bayesian run on a pre-trained model: one first try, not stored.
    expect(value(table, 'evaluations')).toBe('31');
  });

  test('the largest change and the writes are those of the draft, or not shown', () => {
    const draft = glance(storedConfig({ max_steps: { phase_a: 5, sol_b: 0.1 }, writes: 1 }));
    expect(more(draft.table, 'knob')).toBe('Largest change per write: 5 deg');
    expect(more(draft.table, 'evaluations')).toBe('Up to 1 write');
    // One stored before the service recorded them: today's value is not its own.
    const old = glance(storedConfig({ max_steps: undefined, writes: undefined }));
    expect(more(old.table, 'knob')).toBeUndefined();
    expect(more(old.table, 'evaluations')).toBeUndefined();
    const reads = glance(
      storedConfig({
        execution_mode: 'readonly',
        max_steps: { phase_a: null, sol_b: null },
        writes: 0,
      })
    );
    expect(more(reads.table, 'knob')).toBeUndefined();
    expect(more(reads.table, 'evaluations')).toBe('No writes');
  });

  test('a draft with no knob says so on one row', () => {
    const { table } = glance(storedConfig({ variables: [] }));
    expect(value(table, 'knob')).toBe('none');
  });
});

describe('the flags of the settings, on the summary', () => {
  /**
   * Each flag the settings can raise, with the row that must carry it.
   * @type {[string, Record<string, any>, { env?: any, models?: any[]|null, moved?: string[] }, string][]}
   */
  const CASES = [
    ['the real machine', { control_target: 'live' }, {}, 'dd[data-row="machine"]'],
    ['no target', { control_target: null }, {}, 'dd[data-row="machine"]'],
    ['a read-only run', { execution_mode: 'readonly' }, {}, 'dd[data-row="machine"]'],
    ['no objective', { objective_name: null }, {}, 'dd[data-row="objective"]'],
    ['the environment not read', {}, { env: null }, 'dd[data-row="objective"]'],
    [
      "a direction against the observable's own",
      { objective_direction: 'MINIMIZE' },
      {},
      'dd[data-row="objective"]',
    ],
    [
      'a model the service does not list',
      { model_file: 'gone.joblib' },
      {},
      'dd[data-row="method"]',
    ],
    [
      'a window that is not resolved',
      {
        variable_overrides: {
          phase_a: { min: -18, max: 18, step_size: 0.5 },
          sol_b: { min: null, max: 4, step_size: 0.01 },
        },
      },
      {},
      'dd[data-name="sol_b"]',
    ],
    ['a window the service moved', {}, { moved: ['phase_a'] }, 'dd[data-name="phase_a"]'],
  ];

  test.each(CASES)('%s shows on its row, in its tone', (_name, over, o, selector) => {
    const config = /** @type {any} */ (storedConfig(over));
    const env = 'env' in o ? o.env : ENV;
    const flags = configFlags(config, env, o.models ?? [], o.moved ?? []);
    const raised = [...Object.values(flags.fields), ...Object.values(flags.knobs)];
    expect(raised).toHaveLength(1);
    const { table, fold } = glance(config, { ...o, env });
    expect(flagsOn(table, selector)).toEqual(raised);
    expect(table.querySelector(selector)?.getAttribute('data-tone')).toBe(raised[0].tone);
    // Nothing flagged is left to the folder alone.
    expect(fold.querySelector('summary .opt-gl-flag')).toBeNull();
  });

  test('every flag of a config that raises many is on the summary, none only in the folder', () => {
    const config = /** @type {any} */ (
      storedConfig({
        control_target: 'live',
        execution_mode: 'readonly',
        objective_direction: 'MINIMIZE',
        model_file: 'gone.joblib',
        variable_overrides: {
          phase_a: { min: -18, max: 18, step_size: 0.5 },
          sol_b: { min: 2, max: 4, step_size: null },
        },
      })
    );
    const flags = configFlags(config, ENV, [], ['phase_a']);
    expect(placeFlags(flags.fields).rest).toEqual([]);
    const { table } = glance(config, { moved: ['phase_a'] });
    const shown = [...table.querySelectorAll('.opt-gl-flag')].map((f) => f.textContent);
    for (const flag of [...Object.values(flags.fields), ...Object.values(flags.knobs)]) {
      expect(shown).toContain(flag.text);
    }
    expect(shown).toHaveLength(Object.keys(flags.fields).length + Object.keys(flags.knobs).length);
    expect(flagsOn(table, 'dd[data-row="machine"]').map((f) => f.tone)).toEqual(['err', 'warn']);
    // The worse tone marks the row.
    expect(table.querySelector('dd[data-row="machine"]')?.getAttribute('data-tone')).toBe('err');
    expect(flagsOn(table, 'dd[data-name="phase_a"]')).toEqual([
      { text: MOVED_WINDOW, tone: 'warn' },
    ]);
  });

  test('a flag on a field with no row goes to the summary of the folder', () => {
    const rest = { tone: /** @type {const} */ ('warn'), text: 'Method settings changed.' };
    const placed = placeFlags({
      target: { tone: 'err', text: 'The real machine.' },
      'algorithm-params': rest,
    });
    expect(placed.rows).toEqual({ machine: [{ tone: 'err', text: 'The real machine.' }] });
    expect(placed.rest).toEqual([rest]);
    const fold = fillFold(glanceFold(), [], placed.rest);
    const summary = /** @type {HTMLElement} */ (fold.querySelector('summary'));
    expect(summary.textContent).toBe('All stored valuesMethod settings changed.');
    expect(summary.querySelector('[data-tone="warn"] .opt-gl-flag')?.textContent).toBe(rest.text);
  });
});

describe('the folder of every stored value', () => {
  test('is closed, and holds the settings by section as they are drawn elsewhere', () => {
    const config = /** @type {any} */ (storedConfig({ preset: 'phases' }));
    const { fold } = glance(config, { moved: ['phase_a'] });
    expect(fold.tagName).toBe('DETAILS');
    expect(fold.open).toBe(false);
    expect(fold.querySelector('summary')?.textContent).toBe('All stored values');
    const sections = [...fold.children].slice(1);
    const expected = configSections(config, ENV, [], {
      environmentLabel: 'Injector',
      moved: ['phase_a'],
    });
    expect(sections.map((s) => s.outerHTML)).toEqual(expected.map((s) => s.outerHTML));
  });

  test('keeps its element and its state when it is filled again', () => {
    const fold = glanceFold();
    const config = /** @type {any} */ (storedConfig());
    draftGlance(config, ENV, [], {}, fold);
    fold.open = true;
    const [, again] = draftGlance(storedConfig({ n_iterations: 99 }), ENV, [], {}, fold);
    expect(again).toBe(fold);
    expect(fold.open).toBe(true);
    expect(fold.querySelector('[data-field="iterations"]')?.textContent).toBe('99');
  });
});
