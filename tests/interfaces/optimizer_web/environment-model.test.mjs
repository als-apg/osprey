/**
 * Tests for the environments without the DOM (environment-model.js): the form
 * and the content it stands for, the checks before a save, the field a refusal
 * belongs to, the range offered, and the store's slice.
 */

import { describe, test, expect } from 'vitest';

import {
  addKnob,
  addMeasurement,
  changedNames,
  checkForm,
  contentOf,
  formOf,
  offerRange,
  readChannels,
  refusalIssues,
  whoCanChange,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/environment-model.js';
import {
  initialState,
  reduce,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/store.js';

/** @typedef {import('../../../src/osprey/interfaces/optimizer_web/panels/optimizer/channel-limits.js').LimitsVerdict} LimitsVerdict */

/** @param {Partial<LimitsVerdict>} [over]  @returns {LimitsVerdict} */
const limits = (over = {}) => ({
  state: 'known',
  low: 0,
  high: 10,
  largest_step: null,
  writable: true,
  reason: null,
  ...over,
});

/** A form that can be sent: two knobs and one measurement. */
function filled() {
  const form = formOf(null, 'va');
  form.name = 'steering';
  Object.assign(form.knobs[0], { channel: 'H:SP', min: '-1', max: '1', step: '0.1' });
  Object.assign(addKnob(form), { channel: 'V:SP', min: '0', max: '2', step: '0.5' });
  form.measurements[0].channels = ['CHARGE'];
  return form;
}

/** @param {any} detail  @param {number} [status] */
const refusal = (detail, status = 422) => ({
  ok: false,
  status,
  data: { detail },
  revision: null,
  error: typeof detail === 'string' ? detail : 'refused',
  issues: [],
});

const fields = (/** @type {{ field: string|null }[]} */ issues) => issues.map((i) => i.field);

describe('the content of a form', () => {
  test('a new form names each knob and measurement by its channel', () => {
    expect(contentOf(filled())).toEqual({
      name: 'steering',
      variables: {
        'H:SP': { min: -1, max: 1, step_size: 0.1 },
        'V:SP': { min: 0, max: 2, step_size: 0.5 },
      },
      observables: { CHARGE: { channel: 'CHARGE', direction: 'MAXIMIZE' } },
      default_objective: 'CHARGE',
    });
  });

  test('a stored environment comes back whole, also what the form does not show', () => {
    const content = {
      name: 'injector',
      display_name: 'Injector',
      description: 'Buncher and solenoid',
      variables: {
        phase: { setpoint: 'A:SP', readback: 'A:RB', min: -5, max: 5, step_size: 0.5 },
        'B:SP': {
          min: 0,
          max: 1,
          step_size: 0.01,
          max_step: 0.05,
          units: 'A',
          readback_tolerance: 0.2,
        },
      },
      observables: {
        orbit: { reduce: 'rms', channels: ['BPM:{01..72}:X'], direction: 'MINIMIZE' },
        CHARGE: { channel: 'CHARGE', direction: 'MAXIMIZE', target_value: 3 },
      },
      default_objective: 'orbit',
      settle_seconds: 2,
      presets: { fine: { variables: ['phase'] } },
    };
    expect(contentOf(formOf(content, 'va'))).toEqual(content);
  });

  test('a largest change per write is sent as a number, and not at all once it is empty', () => {
    const form = filled();
    form.knobs[0].maxStep = ' 0.25 ';
    form.knobs[1].maxStep = ' ';
    const { variables } = contentOf(form);
    expect(variables['H:SP'].max_step).toBe(0.25);
    expect(variables['V:SP']).not.toHaveProperty('max_step');
    const stored = formOf(contentOf(form), 'va');
    expect(stored.knobs.map((k) => k.maxStep)).toEqual(['0.25', '']);
    stored.knobs[0].maxStep = '';
    expect(contentOf(stored).variables['H:SP']).not.toHaveProperty('max_step');
  });

  test('a stored null is an empty largest change', () => {
    const knob = { min: 0, max: 1, step_size: 0.1, max_step: null };
    const form = formOf({ name: 'x', variables: { A: knob } }, 'va');
    expect(form.knobs[0].maxStep).toBe('');
    expect(contentOf(form).variables.A).not.toHaveProperty('max_step');
  });

  test('another channel for a knob with its own name keeps the name', () => {
    const form = formOf(
      { name: 'x', variables: { phase: { setpoint: 'A:SP', min: 0, max: 1, step_size: 0.1 } } },
      'va'
    );
    form.knobs[0].channel = 'C:SP';
    expect(contentOf(form).variables.phase).toMatchObject({ setpoint: 'C:SP' });
  });

  test('a channel range is not read by its name', () => {
    const form = filled();
    form.measurements[0].channels = ['BPM:{01..72}:X', 'Q'];
    expect(readChannels(form)).toEqual(['H:SP', 'V:SP', 'Q']);
  });
});

describe('the checks before a save', () => {
  test('a filled form has nothing to say', () => {
    expect(checkForm(filled())).toEqual([]);
  });

  test('an empty form names every field it lacks, the target too', () => {
    const form = formOf(null, '');
    const [knob] = form.knobs;
    const [row] = form.measurements;
    expect(fields(checkForm(form))).toEqual([
      'target',
      'name',
      `${knob.id}:channel`,
      `${knob.id}:min`,
      `${knob.id}:max`,
      `${knob.id}:step`,
      `${row.id}:channel`,
    ]);
  });

  test.each([
    ['ca://H:SP', 'a protocol prefix'],
    ['H:SP.VAL', 'the value field'],
    [' H:SP ', 'spaces round it'],
  ])('%s is the channel of the first knob again (%s)', (channel) => {
    const form = filled();
    form.knobs[1].channel = channel;
    expect(fields(checkForm(form))).toEqual([`${form.knobs[1].id}:channel`]);
  });

  test.each([
    [{ min: 'NaN' }, 'min'],
    [{ max: 'ten' }, 'max'],
    [{ step: '0' }, 'step'],
    [{ min: '1' }, 'range'],
    [{ step: '5' }, 'step'],
    [{ maxStep: 'small' }, 'max_step'],
    [{ maxStep: '0' }, 'max_step'],
    [{ maxStep: '-1' }, 'max_step'],
  ])('a knob with %o is marked at its %s', (over, field) => {
    const form = filled();
    Object.assign(form.knobs[0], over);
    expect(fields(checkForm(form))).toEqual([`${form.knobs[0].id}:${field}`]);
  });

  test('a largest change below the step or above the range is accepted', () => {
    const form = filled();
    form.knobs[0].maxStep = '0.01';
    form.knobs[1].maxStep = '50';
    expect(checkForm(form)).toEqual([]);
  });

  test('a step as large as the range fits, whatever the rounding', () => {
    const form = filled();
    Object.assign(form.knobs[0], { min: '0.1', max: '0.3', step: '0.2' });
    expect(checkForm(form)).toEqual([]);
  });

  test('several channels need a reduction, and a reduction a name', () => {
    const form = filled();
    const [row] = form.measurements;
    row.channels = ['A', 'B'];
    expect(fields(checkForm(form))).toEqual([`${row.id}:channel`]);
    row.reduce = 'rms';
    expect(fields(checkForm(form))).toEqual([`${row.id}:name`]);
    row.name = 'orbit';
    expect(checkForm(form)).toEqual([]);
  });

  test('two measurements of one name are refused: the content would hold one', () => {
    const form = filled();
    const second = addMeasurement(form);
    second.channels = ['CHARGE'];
    expect(fields(checkForm(form))).toEqual([`${second.id}:name`]);
  });

  test('a form whose goal was removed asks for another', () => {
    const form = filled();
    addMeasurement(form).channels = ['LOSS'];
    form.measurements.shift();
    expect(fields(checkForm(form))).toEqual(['goal']);
  });
});

describe('the field a refusal belongs to', () => {
  const RANGE = (/** @type {string} */ name) =>
    `knob '${name}': its range 0.0 to 9.0 goes beyond the limits of ${name}, 0.0 to 5.0`;

  test('ranges beyond the limits: one sentence per knob, each at its own', () => {
    const form = filled();
    const answer = refusal(`${RANGE('H:SP')}; ${RANGE('V:SP')}`);
    expect(refusalIssues(form, answer)).toEqual([
      { field: `${form.knobs[0].id}:range`, text: RANGE('H:SP') },
      { field: `${form.knobs[1].id}:range`, text: RANGE('V:SP') },
    ]);
  });

  /** @type {[any, (form: ReturnType<typeof filled>) => string|null][]} */
  const CASES = [
    [
      [{ loc: ['body', 'variables', 'H:SP', 'step_size'], msg: 'Input should be greater than 0' }],
      (f) => `${f.knobs[0].id}:step`,
    ],
    [
      [
        {
          loc: ['body'],
          msg: "Value error, variable 'V:SP': max_step must be a finite positive number, got 0.0",
        },
      ],
      (f) => `${f.knobs[1].id}:max_step`,
    ],
    [
      [{ loc: ['body', 'variables', 'H:SP', 'max_step'], msg: 'Input should be a valid number' }],
      (f) => `${f.knobs[0].id}:max_step`,
    ],
    [[{ loc: ['body', 'name'], msg: 'String should match pattern' }], () => 'name'],
    [[{ loc: ['query', 'target'], msg: 'Field required' }], () => 'target'],
    [
      [{ loc: ['body', 'observables', 'CHARGE'], msg: 'Value error, an observable names either' }],
      (f) => `${f.measurements[0].id}:channel`,
    ],
    [
      [{ loc: ['body'], msg: "Value error, variable 'V:SP': the range is empty (min 2, max 1)" }],
      (f) => `${f.knobs[1].id}:range`,
    ],
    [
      [
        {
          loc: ['body'],
          msg: "Value error, variables 'H:SP' and 'V:SP' write the same setpoint ('V:SP')",
        },
      ],
      (f) => `${f.knobs[1].id}:channel`,
    ],
    ["The name 'steering' is already used by a stored environment", () => 'name'],
    [
      "knob 'H:SP': the limits file lists H:SP without a low or high limit, so it cannot be a knob",
      (f) => `${f.knobs[0].id}:channel`,
    ],
    [[{ loc: ['body'], msg: "Value error, preset 'fine' names unknown variable(s)" }], () => null],
  ];

  test.each(CASES)('%j', (detail, field) => {
    const form = filled();
    const issues = refusalIssues(form, refusal(detail));
    expect(fields(issues)).toEqual([field(form)]);
    expect(issues[0].text).not.toContain('Value error');
  });

  test('a save that got no answer may have been made, and says so', () => {
    const issues = refusalIssues(filled(), refusal('the optimizer service timed out', 504));
    expect(fields(issues)).toEqual([null, null]);
    expect(issues[1].text).toContain('may have been made');
  });
});

describe('the range offered round the current value', () => {
  test.each([
    [100, limits({ high: 1000 }), { min: 95, max: 105, step: 0.5 }],
    [-0.0123, null, { min: -0.0128, max: -0.0118, step: 0.00005 }],
    [10, limits(), { min: 9.5, max: 10, step: 0.05 }],
    [0, limits({ low: -5, high: 5 }), { min: -0.1, max: 0.1, step: 0.01 }],
    [100, limits({ high: null, largest_step: 2 }), { min: 95, max: 105, step: 0.5 }],
  ])('%d within %o', (value, verdict, range) => {
    const offered = offerRange(value, verdict).range;
    // One step of slack: the ends lie on the grid of the step.
    expect(Math.abs((offered?.min ?? NaN) - range.min)).toBeLessThanOrEqual(range.step);
    expect(Math.abs((offered?.max ?? NaN) - range.max)).toBeLessThanOrEqual(range.step);
    expect(offered?.step).toBeCloseTo(range.step, 9);
  });

  test('every offer is a range the checks accept, inside the limits, with no rounding noise', () => {
    for (const value of [1e-9, 0.1, 0.3, 2.675, 9.99, 1234.5678, 8.7e6, -42.42]) {
      const low = value - 0.7 * Math.abs(value);
      const high = value + 0.01 * Math.abs(value);
      const { range } = offerRange(value, limits({ low, high }));
      if (!range) throw new Error(`no offer for ${value}`);
      const form = filled();
      const { min, max, step } = range;
      Object.assign(form.knobs[0], { min: `${min}`, max: `${max}`, step: `${step}` });
      expect(checkForm(form)).toEqual([]);
      expect(min).toBeGreaterThanOrEqual(low);
      expect(max).toBeLessThanOrEqual(high);
      expect(min).toBeLessThanOrEqual(value);
      expect(max).toBeGreaterThanOrEqual(value);
      expect(`${step}`.replace(/e.*/, '').length).toBeLessThan(10);
    }
  });

  test.each([
    ['OPEN', limits()],
    [null, limits()],
    [0, null],
    [20, limits()],
  ])('%j within %o offers none and says why', (value, verdict) => {
    const { range, why } = offerRange(value, verdict);
    expect(range).toBeNull();
    expect(why).toBeTruthy();
  });
});

describe('who can change environments', () => {
  test('is said to a session that cannot, with the names or why there is none', () => {
    expect(whoCanChange({ admin: true, admins: ['ann'], reason: null })).toBeNull();
    expect(whoCanChange({ admin: null, admins: [], reason: null })).toBeNull();
    expect(whoCanChange({ admin: false, admins: ['ann', 'bo'], reason: null })).toContain(
      'ann, bo'
    );
    const reason = 'no login on the roster is an admin';
    expect(whoCanChange({ admin: false, admins: [], reason })).toContain(reason);
  });
});

test('names whose content changed, moved to another id, went or are new are found', () => {
  const before = [
    { name: 'same', id: '1', revision: 'a' },
    { name: 'changed', id: '2', revision: 'a' },
    { name: 'made again', id: '3', revision: 'a' },
    { name: 'gone', id: '4', revision: 'a' },
  ];
  const after = [
    before[0],
    { name: 'changed', id: '2', revision: 'b' },
    { name: 'made again', id: '9', revision: 'a' },
    { name: 'new', id: '10', revision: 'a' },
  ];
  expect(changedNames(before, after)).toEqual(['changed', 'made again', 'gone', 'new']);
});

test('what the panel held of a changed environment is dropped, the rest kept', () => {
  const load = (/** @type {string} */ name) =>
    /** @type {const} */ ({
      type: 'env/loaded',
      name,
      details: null,
      presets: {},
      error: null,
    });
  const state = [load('a'), load('b')].reduce(reduce, initialState());
  expect(Object.keys(reduce(state, { type: 'env/forget', names: ['a'] }).envs)).toEqual(['b']);
});
