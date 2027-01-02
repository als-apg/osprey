/**
 * Tests for the rows of an environment's form (environment-fields.js), drawn on
 * a form of environment-model.js with the service's answers given by hand. One
 * rendered assertion per state of a channel's limits; what a channel reads; the
 * range offered for a knob; what each row changes in the form, and when it asks
 * for a redraw; the goal; and the parts the pages share.
 */

import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest';

import { DEFAULT_DEBOUNCE_MS } from '../../../src/osprey/interfaces/design_system/static/js/channel-combobox.js';
import {
  createRows,
  noteNode,
} from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/environment-fields.js';
import { formOf } from '../../../src/osprey/interfaces/optimizer_web/panels/optimizer/environment-model.js';

/** @param {Record<string, unknown>} [over] */
const limits = (over = {}) => ({
  state: 'known',
  low: 0,
  high: 1000,
  largest_step: null,
  writable: true,
  reason: null,
  ...over,
});

const NO_LIMITS = limits({ state: 'none', low: null, high: null });

const $ = (/** @type {string} */ sel) => {
  const node = document.querySelector(sel);
  if (!node) throw new Error(`nothing at ${sel}`);
  return /** @type {HTMLElement & HTMLInputElement} */ (node);
};

/** @param {string} sel  @param {string} value */
function type(sel, value) {
  $(sel).value = value;
  $(sel).dispatchEvent(new Event('input', { bubbles: true }));
}

/**
 * The rows of a form on the page: a new one, or the one of `content`. `limits`
 * and `reads` hold the answers by channel; `issues` the reasons by field.
 *
 * @param {Record<string, any>|null} [content]
 */
function mount(content = null) {
  const form = formOf(content, 'va');
  const limitAnswers = /** @type {Record<string, any>} */ ({});
  const reads = /** @type {Record<string, any>} */ ({});
  const issues = /** @type {Record<string, string[]>} */ ({});
  const touch = vi.fn();
  const asked = vi.fn();
  const rebuild = vi.fn(() => draw());
  const rows = createRows({
    form: () => form,
    limits: (channel) => limitAnswers[channel],
    read: (channel) => reads[channel],
    issuesAt: (field) => issues[field] || [],
    suggestions: () => ['SR:H1:SP', 'SR:V1:SP'],
    touch,
    asked,
    rebuild,
  });
  function draw() {
    rows.clear();
    document.body.replaceChildren(
      ...form.knobs.map(rows.knob),
      ...form.measurements.map(rows.measurement),
      ...rows.goal().filter((node) => node !== null)
    );
    rows.refresh();
  }
  draw();
  return { form, limits: limitAnswers, reads, issues, touch, asked, rebuild, rows, draw };
}

/** A stored environment with two measurements that can be a goal and one that cannot. */
const STORED = {
  name: 'injector',
  variables: { 'H:SP': { min: 0, max: 1, step_size: 0.1 } },
  observables: {
    CHARGE: { channel: 'CHARGE', direction: 'MAXIMIZE' },
    loss: { channel: 'LOSS', direction: 'MINIMIZE' },
    watched: { channel: 'VAC', direction: 'MINIMIZE', selectable_as_objective: false },
  },
  default_objective: 'loss',
};

beforeEach(() => {
  vi.useFakeTimers();
});

afterEach(() => {
  vi.useRealTimers();
  document.body.replaceChildren();
});

describe('the limits of a channel', () => {
  /** One per state: its limits, its kind, the chip's tone, and what the line must say. */
  /** @type {[string, any, string, string, string[]][]} */
  const STATES = [
    ['known limits', limits({ high: 10 }), 'known', 'ok', ['0 to 10', 'whole range']],
    [
      'known limits with a largest step',
      limits({ largest_step: 0.5 }),
      'known',
      'ok',
      ['Largest change per write: 0.5, from the channel limits.'],
    ],
    ['no known limits', NO_LIMITS, 'none', 'warn', ['Writes are allowed', 'whole range']],
    [
      'writes refused',
      limits({ state: 'refused', low: null, high: null, reason: 'X is not listed' }),
      'refused',
      'err',
      ['X is not listed', 'Pick another channel'],
    ],
    [
      'marked not writable',
      limits({ writable: false, reason: 'marked not writable' }),
      'refused',
      'err',
      ['marked not writable', 'Pick another channel'],
    ],
    [
      'limits that cannot be read',
      limits({ state: 'unreadable', low: null, high: null, reason: 'no such file' }),
      'unreadable',
      'err',
      ['no such file', 'Writes are refused until', 'check again'],
    ],
    [
      'listed without a number',
      limits({ low: null, high: null }),
      'not-a-number',
      'err',
      ['cannot be a knob'],
    ],
  ];

  test.each(STATES)('at a knob: %s', (_name, verdict, kind, tone, words) => {
    const { limits: answers } = mount();
    answers.X = { verdict };
    type('#opt-env-k1-channel', 'X');
    const node = $('[data-row="k1"] [data-limits]');
    expect(node.dataset.limits).toBe(kind);
    expect(
      node.querySelector(`.osprey-chip--${tone} .osprey-chip-label`)?.textContent
    ).toBeTruthy();
    for (const word of words) expect(node.textContent).toContain(word);
  });

  test('that could not be asked for are said to be so, without a chip', () => {
    const { limits: answers } = mount();
    answers.X = { error: 'service down' };
    type('#opt-env-k1-channel', 'X');
    expect(document.querySelector('[data-row="k1"] [data-limits]')).toBeNull();
    expect($('[data-row="k1"] .opt-env-status').textContent).toContain('service down');
  });
});

describe('what a channel reads', () => {
  /** @param {string} channel  @param {any} [answer] */
  function shown(channel, answer) {
    const { reads, form, rows } = mount();
    if (answer !== undefined) reads[channel] = answer;
    type('#opt-env-m2-channel-0', channel);
    return { text: () => $('[data-row="m2"] .opt-env-status').textContent, form, rows };
  }

  test('is its value with units, on the target picked', () => {
    expect(shown('CHARGE', { reading: { value: 4.2, units: 'nC' } }).text()).toContain(
      'Reads 4.2 nC on Virtual'
    );
  });

  test('is shown as it came when it is no number', () => {
    expect(shown('MODE', { reading: { value: 'top-up', units: '' } }).text()).toContain(
      'Reads "top-up" on'
    );
  });

  test('is the reason when it does not answer', () => {
    shown('GONE', { error: 'timed out' });
    expect($('[data-row="m2"] [data-read="none"]').textContent).toContain('timed out');
  });

  test('is awaited while it is asked, and not mentioned before', () => {
    expect(shown('CHARGE', null).text()).toContain('Waiting');
    shown('CHARGE');
    expect(document.querySelector('[data-row="m2"] [data-read]')).toBeNull();
    expect($('[data-row="m2"] .opt-env-status').textContent).not.toContain('Waiting');
  });

  test('is left to the save for a text that stands for several channels', () => {
    expect(shown('BPM:{01..72}:X').text()).toContain('when you save');
  });

  test('is not said without a target', () => {
    const { text, form, rows } = shown('CHARGE', { reading: { value: 1, units: '' } });
    expect(text()).toContain('Reads 1');
    form.target = '';
    rows.refresh();
    expect(text()).not.toContain('Reads');
  });
});

describe('the range of a knob', () => {
  const range = () => ['min', 'max', 'step'].map((k) => $(`#opt-env-k1-${k}`).value);
  const reading = (/** @type {unknown} */ value) => ({ reading: { value, units: 'A' } });

  test('starts as a small window round the value read, once the limits are known', () => {
    const { form, limits: answers, reads, rows } = mount();
    reads['H:SP'] = reading(100);
    type('#opt-env-k1-channel', 'H:SP');
    expect(range()).toEqual(['', '', '']);
    answers['H:SP'] = { verdict: limits() };
    rows.refresh();
    expect(range()).toEqual(['95', '105', '0.5']);
    expect(form.knobs[0]).toMatchObject({ min: '95', max: '105', step: '0.5', units: 'A' });
  });

  test('that was typed is not replaced by a reading', () => {
    const { limits: answers, reads } = mount();
    answers['H:SP'] = { verdict: limits() };
    reads['H:SP'] = reading(100);
    type('#opt-env-k1-min', '7');
    type('#opt-env-k1-channel', 'H:SP');
    expect(range()).toEqual(['7', '', '']);
  });

  test('that was offered follows the channel: the old one leaves at once', () => {
    const { limits: answers, reads, rows } = mount();
    answers['H:SP'] = { verdict: limits() };
    reads['H:SP'] = reading(100);
    type('#opt-env-k1-channel', 'H:SP');
    type('#opt-env-k1-channel', 'V:SP');
    expect(range()).toEqual(['', '', '']);
    answers['V:SP'] = { verdict: limits() };
    reads['V:SP'] = reading(10);
    rows.refresh();
    expect(range()).toEqual(['9.5', '10.5', '0.05']);
  });

  test('that cannot be offered stays empty, and the row says why', () => {
    const { limits: answers, reads } = mount();
    answers['H:SP'] = { verdict: limits({ high: 10 }) };
    reads['H:SP'] = reading(100);
    type('#opt-env-k1-channel', 'H:SP');
    expect(range()).toEqual(['', '', '']);
    expect($('[data-row="k1"]').textContent).toContain('outside the limits');
  });
});

describe('the largest change per write', () => {
  const fold = () =>
    /** @type {HTMLDetailsElement} */ (/** @type {unknown} */ ($('[data-row="k1"] details')));
  const status = () => $('[data-row="k1"] > .opt-env-status').textContent;
  /** A stored knob with this largest change. @param {number} [max_step] */
  const stored = (max_step) => ({
    ...STORED,
    variables: { 'H:SP': { min: 0, max: 1, step_size: 0.1, max_step } },
  });

  test('is behind a closed fold; a value or a reason opens it', () => {
    expect(mount(stored()).form.knobs[0].maxStep).toBe('');
    expect(fold().open).toBe(false);
    expect(fold().querySelector('summary')?.textContent).toBe('Largest change per write');
    expect(fold().contains($('#opt-env-k1-max_step'))).toBe(true);
    const { issues, draw } = mount(stored());
    issues['k1:max_step'] = ['Enter a number above 0.'];
    draw();
    expect(fold().open).toBe(true);
    expect($('[data-field="k1:max_step"] .opt-field-issue').textContent).toContain('above 0');
    mount(stored(0.2));
    expect(fold().open).toBe(true);
    expect($('#opt-env-k1-max_step').value).toBe('0.2');
  });

  test('a fold the operator opened or closed stays so when the rows are drawn again', () => {
    const { draw } = mount(stored());
    for (const open of [true, false]) {
      fold().open = open;
      fold().dispatchEvent(new Event('toggle'));
      draw();
      expect(fold().open).toBe(open);
    }
  });

  test('typed, it is in the form, marks it changed and leaves the offered range alone', () => {
    const { form, touch, asked } = mount();
    type('#opt-env-k1-max_step', '0.2');
    expect(form.knobs[0]).toMatchObject({ maxStep: '0.2', offered: true });
    expect(touch).toHaveBeenCalledOnce();
    expect(asked).not.toHaveBeenCalled();
  });

  /** The limits' largest step, what is typed, the lines of the fold, the line under the channel. */
  /** @type {[number|null, string, string[], string][]} */
  const APPLIES = [
    [null, '', ['channel limits: none', 'whole range'], 'whole range'],
    [null, '0.2', ['channel limits: none', 'The environment’s value applies'], 'per write: 0.2.'],
    [
      0.5,
      '',
      ['channel limits: 0.5', 'The channel limits’ value applies'],
      'per write: 0.5, from the channel limits.',
    ],
    [0.5, '0.2', ['channel limits: 0.5', 'The environment’s value applies'], 'per write: 0.2.'],
    [
      0.5,
      '0.8',
      ['channel limits: 0.5', 'The channel limits’ value applies'],
      'per write: 0.5, from the channel limits.',
    ],
    [0.5, '0.5', ['channel limits: 0.5', 'The two are equal'], 'per write: 0.5'],
    [0.5, '-1', ['channel limits: 0.5', 'The smaller'], 'per write: 0.5'],
  ];

  test.each(APPLIES)(
    'limits %j, typed %j: the fold says which applies',
    (step, typed, lines, line) => {
      const { limits: answers, rows } = mount(stored());
      answers['H:SP'] = { verdict: limits({ largest_step: step }) };
      rows.refresh();
      type('#opt-env-k1-max_step', typed);
      for (const words of lines) expect(fold().textContent).toContain(words);
      expect(status()).toContain(line);
    }
  );

  test.each([
    ['not asked for', undefined],
    ['awaited', null],
    ['not answered', { error: 'service down' }],
    ['unreadable', { verdict: limits({ state: 'unreadable', low: null, high: null }) }],
  ])('limits %s: no value is stated for them, only the rule', (_name, answer) => {
    const { limits: answers, rows } = mount(stored(0.2));
    answers['H:SP'] = answer;
    rows.refresh();
    expect(fold().textContent).not.toContain('In the channel limits');
    expect(fold().textContent).toContain(
      'The smaller of this value and the channel limits applies'
    );
  });
});

describe('what a row changes', () => {
  test('a channel name asks for the channel, a number only marks the form changed', () => {
    const { form, touch, asked, rebuild } = mount();
    type('#opt-env-k1-max', '2');
    expect([touch, asked, rebuild].map((f) => f.mock.calls.length)).toEqual([1, 0, 0]);
    type('#opt-env-k1-channel', 'H:SP');
    expect([touch, asked, rebuild].map((f) => f.mock.calls.length)).toEqual([2, 1, 0]);
    expect(form.knobs[0]).toMatchObject({ channel: 'H:SP', max: '2' });
  });

  test('a suggestion is taken as if it was typed', async () => {
    const { form, asked } = mount();
    type('#opt-env-k1-channel', 'H1');
    await vi.advanceTimersByTimeAsync(DEFAULT_DEBOUNCE_MS);
    $('[data-row="k1"] .channel-combobox-item').click();
    expect(form.knobs[0].channel).toBe('SR:H1:SP');
    expect(asked).toHaveBeenCalledTimes(2);
  });

  test('a removed knob leaves the form, which is drawn again', () => {
    const { form, touch, rebuild } = mount();
    $('#opt-env-k1-remove').click();
    expect(form.knobs).toEqual([]);
    expect(touch).toHaveBeenCalledOnce();
    expect(rebuild).toHaveBeenCalledOnce();
    expect(document.querySelector('[data-row="k1"]')).toBeNull();
  });

  test('a measurement takes more channels once they are reduced, and keeps one', () => {
    const { form } = mount();
    expect(document.querySelector('#opt-env-m2-add')).toBeNull();
    $('#opt-env-m2-reduce-rms').click();
    type('#opt-env-m2-channel-0', 'BPM1');
    $('#opt-env-m2-add').click();
    type('#opt-env-m2-channel-1', 'BPM2');
    expect(form.measurements[0]).toMatchObject({ reduce: 'rms', channels: ['BPM1', 'BPM2'] });
    $('#opt-env-m2-drop-0').click();
    expect(form.measurements[0].channels).toEqual(['BPM2']);
    expect(document.querySelector('#opt-env-m2-drop-0')).toBeNull();
  });

  test('a measurement without a name of its own is offered its channel as one', () => {
    mount();
    type('#opt-env-m2-channel-0', 'CHARGE');
    expect($('#opt-env-m2-name').placeholder).toBe('CHARGE');
    expect($('#opt-env-goal option:last-child').textContent).toBe('CHARGE');
    type('#opt-env-m2-name', 'charge');
    expect($('#opt-env-goal option:last-child').textContent).toBe('charge');
  });
});

describe('the goal', () => {
  test('is one of the measurements a run may optimize', () => {
    mount(STORED);
    const offered = Array.from($('#opt-env-goal').querySelectorAll('option'), (o) => o.textContent);
    expect(offered).toEqual(['Pick a measurement', 'CHARGE', 'loss']);
  });

  test('another one shows its own direction, and a direction is set on it alone', () => {
    const { form } = mount(STORED);
    const pressed = () => $('#opt-env-direction [aria-pressed="true"]').dataset.value;
    expect(pressed()).toBe('MINIMIZE');
    $('#opt-env-goal').value = form.measurements[0].id;
    $('#opt-env-goal').dispatchEvent(new Event('change'));
    expect(form.goal).toBe(form.measurements[0].id);
    expect(pressed()).toBe('MAXIMIZE');
    $('#opt-env-direction-MINIMIZE').click();
    $('#opt-env-direction-MAXIMIZE').click();
    expect(form.measurements.map((m) => m.direction)).toEqual(['MAXIMIZE', 'MINIMIZE', 'MINIMIZE']);
  });

  test('has no direction while none is picked', () => {
    const { form, draw } = mount(STORED);
    form.goal = null;
    draw();
    expect($('#opt-env-goal').value).toBe('');
    expect(document.querySelector('#opt-env-direction')).toBeNull();
  });
});

test('a refusal shows at the field it names, and one of the range at its knob', () => {
  const { issues, draw } = mount();
  issues['k1:min'] = ['enter a number'];
  issues['k1:range'] = ['its range goes beyond the limits'];
  draw();
  expect($('[data-field="k1:min"]').classList).toContain('is-err');
  expect($('[data-field="k1:min"] .opt-field-issue').textContent).toBe('enter a number');
  expect($('[data-field="k1:max"]').classList).not.toContain('is-err');
  expect($('[data-row="k1"] > .opt-field-issue').textContent).toContain('beyond the limits');
});

test('rows that were cleared are no longer refreshed', () => {
  const { limits: answers, rows } = mount();
  type('#opt-env-k1-channel', 'X');
  rows.clear();
  answers.X = { verdict: limits() };
  rows.refresh();
  expect(document.querySelector('[data-limits]')).toBeNull();
});

test('a note is a banner in its tone, with a line for each fact', () => {
  expect(noteNode(undefined)).toBeNull();
  const node = /** @type {HTMLElement} */ (
    noteNode({ tone: 'warn', text: 'Saved.', lines: ['X did not answer', 'Y did not answer'] })
  );
  expect(node.classList).toContain('osprey-banner--warn');
  expect(Array.from(node.querySelectorAll('b, div'), (n) => n.textContent)).toEqual([
    'Saved.',
    'X did not answer',
    'Y did not answer',
  ]);
});
