/**
 * Tests for the stage of a draft (draft-stage.js): the sentence of what a run
 * does names every knob it writes, the fixed knobs of a model file included,
 * and the stage says when a run may write in terms that hold also when the
 * owner's write switch allows writes by itself; each knob's bar shows the
 * part of its safe range that matters and says so, and with the memory of a
 * set-up that part does not narrow.
 */

import { describe, test, expect } from 'vitest';

import { envDetails, storedConfig } from './_fixtures.mjs';
import {
  draftStage,
  leadParts,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/draft-stage.js';
import { createZoomMemory } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/knob-zoom.js';
import { BEFORE_A_WRITE } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/words.js';

/** @param {(Node|string)[]} parts */
const text = (parts) =>
  parts.map((p) => (typeof p === 'string' ? p : p.textContent || '')).join('');

describe('what a run does to the machine', () => {
  const env = /** @type {any} */ (envDetails());
  const model = { label: 'm', path: '/results/models/m.joblib', variables: ['phase_a', 'kick_c'] };

  test('a model file that fixes more knobs makes the sentence name them', () => {
    // The draft tunes phase_a and sol_b; the model also holds kick_c, which
    // the run writes at its value at the start.
    const plain = text(leadParts(storedConfig({ objective_direction: 'MAXIMIZE' }), env, [model]));
    const fixed = storedConfig({ objective_direction: 'MAXIMIZE', model_file: model.path });
    const withModel = text(leadParts(fixed, env, [model]));
    expect(withModel).not.toBe(plain);
    expect(withModel).toContain('1');
    // A model the service does not list: the sentence says more knobs may be written.
    const unknown = text(leadParts(fixed, env, []));
    expect(unknown).not.toBe(plain);
    expect(unknown).not.toBe(withModel);
  });

  test('a model that fixes no knob beyond the tuned ones changes nothing', () => {
    // A method that is not Bayesian, so the model does not change the evaluations.
    const config = storedConfig({ algorithm: 'random', model_file: '/results/models/n.joblib' });
    const none = { label: 'n', path: '/results/models/n.joblib', variables: ['phase_a'] };
    const plain = storedConfig({ algorithm: 'random' });
    expect(text(leadParts(config, env, [none]))).toBe(text(leadParts(plain, env, [])));
  });

  test('it settles and reads once at each point, not after each write', () => {
    const said = text(leadParts(storedConfig(), env, []));
    expect(said).toContain('At each point it lets the machine settle and reads Charge');
    expect(said).not.toMatch(/each write/i);
  });

  test('when a run may write is said for a grant by the switch as well as by a person', () => {
    // A run writes its own grant while the owner's switch stands at "allowed".
    expect(BEFORE_A_WRITE).toMatch(/switch/);
    const stage = draftStage({
      config: storedConfig(),
      env,
      models: [],
      values: {},
      objectiveNow: null,
    });
    const root = document.createElement('div');
    root.append(...stage);
    expect(root.textContent).toContain(BEFORE_A_WRITE);
  });
});

describe('the knob bars of a draft', () => {
  const env = /** @type {any} */ (envDetails());
  /** @param {Record<string, any>} [over] */
  const stage = (over = {}) => {
    const root = document.createElement('div');
    root.append(
      ...draftStage({
        config: storedConfig(),
        env,
        models: [],
        values: { phase_a: 1 },
        objectiveNow: null,
        histories: { phase_a: { min: -20, max: 20, counts: [1, 2], samples: 3 } },
        ...over,
      })
    );
    return root;
  };
  /** @param {HTMLElement} root @param {string} knob */
  const ends = (root, knob) =>
    Array.from(
      root.querySelectorAll(`.opt-knob-row[data-knob="${knob}"] .opt-kbar-ends span`),
      (n) => n.textContent
    );

  test('a bar shows the part of the safe range where its window, its value now and its history lie, and says so', () => {
    const root = stage();
    // phase_a: the window -18 to 18, now 1 and a history of -20 to 20, of -180 to 180.
    expect(ends(root, 'phase_a')).toEqual(['-30', '30\u00a0deg']);
    const bar = root.querySelector('.opt-knob-row[data-knob="phase_a"] .opt-kbar');
    const words = 'Shown -30 to 30\u00a0deg of the safe range -180 to 180\u00a0deg';
    expect(bar?.querySelector('[data-zoom]')?.textContent).toBe(words);
    expect(bar?.getAttribute('aria-label')).toContain('safe range -180 to 180 deg');
    expect(bar?.getAttribute('aria-label')).toContain(words);
    // The row still names the window in words.
    expect(
      root.querySelector('.opt-knob-row[data-knob="phase_a"] .opt-knob-vals')?.textContent
    ).toContain('-18 to 18 deg');
  });

  test('without a memory (review) the part follows the draft; with the memory of a set-up it does not narrow', () => {
    const overrides = storedConfig().variable_overrides;
    const narrow = storedConfig({
      variable_overrides: { ...overrides, phase_a: { ...overrides.phase_a, min: -2, max: 2 } },
    });
    expect(ends(stage({ config: narrow, histories: {} }), 'phase_a')).toEqual([
      '-10',
      '10\u00a0deg',
    ]);
    const memory = createZoomMemory();
    memory.begin('setup 1');
    expect(ends(stage({ histories: {}, zoom: memory }), 'phase_a')).toEqual(['-30', '30\u00a0deg']);
    expect(ends(stage({ config: narrow, histories: {}, zoom: memory }), 'phase_a')).toEqual([
      '-30',
      '30\u00a0deg',
    ]);
  });
});
