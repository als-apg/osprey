// @ts-check
/**
 * Environments made in the panel, without the DOM: the form and the content it
 * stands for, the checks before a save, the field a refusal belongs to, and
 * the range offered round the current value. Also the slice of the store that
 * says whether the environments are open and whether this session may change
 * them.
 *
 * The form keeps what the operator typed as text, so an entry that is no number
 * stays in its field. What a loaded environment holds and the form does not
 * show (presets, tolerances, settling times) is kept in `rest` and sent back
 * with a save.
 *
 * @module environment-model
 */

import { emptyApprovalEnv } from './approval-model.js';
import { parseNumber } from './draft-model.js';

/** @typedef {import('./channel-limits.js').LimitsVerdict} LimitsVerdict */

/**
 * One knob. `key`: its own name when that is not the channel (null: the
 * channel is the name). `readback`: its own readback channel (null: none).
 * `offered`: the range is empty or was offered by the panel, so a new reading
 * may replace it; the first number typed clears it. `maxStep`: the largest
 * change per write (empty: the environment names none).
 * @typedef {{
 *   id: string, key: string|null, channel: string, readback: string|null,
 *   min: string, max: string, step: string, maxStep: string, offered: boolean, units: string,
 *   rest: Record<string, any>,
 * }} KnobRow
 *
 * One measurement: one channel, or `reduce` over several.
 * @typedef {{
 *   id: string, name: string, reduce: ''|'rms'|'mean'|'max', channels: string[],
 *   direction: string, rest: Record<string, any>,
 * }} MeasurementRow
 *
 * `goal`: the id of the measurement the runs optimize.
 * @typedef {{
 *   target: string, name: string, displayName: string|null,
 *   knobs: KnobRow[], measurements: MeasurementRow[], goal: string|null,
 *   rest: Record<string, any>, rows: number,
 * }} EnvironmentForm
 *
 * A reason a save was refused. `field`: `target`, `name`, `goal`, `knobs`,
 * `measurements` or `<row id>:<field>`; null when it names none.
 * @typedef {{ field: string|null, text: string }} FieldIssue
 *
 * Who may change environments: `admin` is null until the session was read.
 * @typedef {{ admin: boolean|null, admins: string[], reason: string|null }} Rights
 *
 * The environments on screen: null when closed. `id` tells one opening from
 * the next.
 * @typedef {{ id: number, at: 'list'|'new' }|null} Opened
 *
 * @typedef {{ type: 'environments/open', at: 'list'|'new', id: number }
 *   | { type: 'environments/close' }
 *   | { type: 'env/forget', names: string[] }} EnvironmentEvent
 */

/** The name of an environment, as the service accepts it. */
const NAME = /^[A-Za-z0-9][A-Za-z0-9_-]*$/;
/** A channel text that stands for several channels, such as `BPM:{01..72}:X`. */
const CHANNEL_RANGE = /\{\d+\.\.\d+\}/;
/** Half the offered range, as a part of the current value. */
const OFFER_PART = 0.05;
/** The same as a part of the limits' span, for a channel that reads zero. */
const OFFER_PART_OF_LIMITS = 0.01;
/** Steps from the current value to either end of the offered range. */
const OFFER_STEPS = 10;

// ---- The store's slice ----

/** @returns {Rights} */
export const rightsInit = () => ({ admin: null, admins: [], reason: null });

/**
 * @param {import('./store.js').State} state
 * @param {EnvironmentEvent} event
 * @returns {import('./store.js').State}
 */
export function reduceEnvironments(state, event) {
  switch (event.type) {
    case 'environments/open':
      return { ...state, opened: { id: event.id, at: event.at } };
    case 'environments/close':
      return { ...state, opened: null };
    case 'env/forget': {
      const gone = new Set(event.names);
      const envs = Object.entries(state.envs).filter(([name]) => !gone.has(name));
      const next = { ...state, envs: Object.fromEntries(envs) };
      // The review's own read too: the poll reads it again while the draft waits.
      // Once started, the run keeps what it was reviewed with.
      const reviewed = state.approval.config?.environment_name;
      if (state.job?.status === 'created' && reviewed && gone.has(reviewed)) {
        next.approvalEnv = emptyApprovalEnv('');
      }
      return next;
    }
    default:
      return state;
  }
}

/**
 * The names whose content is not the one read before: another revision or id,
 * gone from the list, or new to it (a read of the name failed before).
 *
 * @param {any[]} before  `GET environments` entries
 * @param {any[]} after
 * @returns {string[]}
 */
export function changedNames(before, after) {
  const print = (/** @type {any} */ e) => JSON.stringify([e.name, e.id, e.revision]);
  const was = new Set(before.map(print));
  const now = new Set(after.map(print));
  const changed = [
    ...before.filter((e) => !now.has(print(e))),
    ...after.filter((e) => !was.has(print(e))),
  ];
  return [...new Set(changed.map((e) => e.name))];
}

/**
 * Who can create an environment, for a session that cannot; null for an admin
 * and while the session is not read.
 *
 * @param {Rights} rights
 * @returns {string|null}
 */
export function whoCanChange({ admin, admins, reason }) {
  if (admin !== false) return null;
  if (admins.length) return `An admin creates and changes environments: ${admins.join(', ')}.`;
  return reason ? `Nobody is an admin here: ${reason}.` : 'Nobody is an admin here.';
}

// ---- The range offered round the current value ----

/**
 * A start for a knob's range: a small window round what the channel reads now,
 * inside its limits. `why` says why there is none.
 *
 * @param {unknown} value
 * @param {LimitsVerdict|null|undefined} verdict
 * @returns {{ range: { min: number, max: number, step: number }|null, why: string|null }}
 */
export function offerRange(value, verdict) {
  const none = (/** @type {string} */ why) => ({ range: null, why });
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return none('The value is not a number, so no range is offered.');
  }
  const low = verdict?.low ?? -Infinity;
  const high = verdict?.high ?? Infinity;
  if (value < low || value > high) {
    return none('The value is outside the limits, so no range is offered.');
  }
  const span = high - low;
  const wanted =
    value !== 0 ? Math.abs(value) * OFFER_PART : span < Infinity ? span * OFFER_PART_OF_LIMITS : 0;
  const half = Math.min(wanted, span);
  if (!(half > 0)) return none('The channel reads 0, which gives no scale for a range. Enter one.');
  // Rounded down to 1, 2 or 5 of its decade: 0.0617 gives a half of 0.05 in steps of 0.005.
  const exponent = Math.floor(Math.log10(half));
  const digit = [5, 2, 1].find((d) => half / 10 ** exponent >= d - 1e-9) ?? 1;
  const places = Math.min(100, Math.max(0, OFFER_STEPS.toString().length - 1 - exponent));
  const step = Number(((digit * 10 ** exponent) / OFFER_STEPS).toFixed(places));
  const reach = step * OFFER_STEPS;
  const onGrid = (/** @type {number} */ n) => Number((n * step).toFixed(places));
  const min = Math.max(low, onGrid(Math.ceil((value - reach) / step - 1e-6)));
  const max = Math.min(high, onGrid(Math.floor((value + reach) / step + 1e-6)));
  if (!(step > 0) || !(max - min >= step)) {
    return none('The limits leave no room for a range round the value.');
  }
  return { range: { min, max, step }, why: null };
}

// ---- The form ----

/**
 * @param {EnvironmentForm} form
 * @param {string} kind
 */
const rowId = (form, kind) => `${kind}${++form.rows}`;

/**
 * Add an empty knob.
 *
 * @param {EnvironmentForm} form
 * @returns {KnobRow}
 */
export function addKnob(form) {
  /** @type {KnobRow} */
  const row = {
    id: rowId(form, 'k'),
    key: null,
    channel: '',
    readback: null,
    min: '',
    max: '',
    step: '',
    maxStep: '',
    offered: true,
    units: '',
    rest: {},
  };
  form.knobs.push(row);
  return row;
}

/**
 * Add an empty measurement; the first one is the goal.
 *
 * @param {EnvironmentForm} form
 * @returns {MeasurementRow}
 */
export function addMeasurement(form) {
  /** @type {MeasurementRow} */
  const row = {
    id: rowId(form, 'm'),
    name: '',
    reduce: '',
    channels: [''],
    direction: 'MAXIMIZE',
    rest: {},
  };
  form.measurements.push(row);
  if (form.measurements.length === 1) form.goal = row.id;
  return row;
}

/**
 * The form of a new environment (`content` null) or of a stored one.
 *
 * @param {Record<string, any>|null} content  the service's `EnvironmentFile`
 * @param {string} target
 * @returns {EnvironmentForm}
 */
export function formOf(content, target) {
  const {
    name = '',
    display_name: displayName = null,
    variables = {},
    observables = {},
    default_objective: goal = null,
    ...rest
  } = content || {};
  /** @type {EnvironmentForm} */
  const form = {
    target,
    name,
    displayName,
    knobs: [],
    measurements: [],
    goal: null,
    rest,
    rows: 0,
  };
  for (const [key, spec] of Object.entries(variables)) {
    const { setpoint = null, readback = null, min, max, step_size, units = '', ...others } = spec;
    const { max_step: maxStep = null, ...more } = others;
    Object.assign(addKnob(form), {
      key: setpoint === null ? null : key,
      channel: setpoint ?? key,
      readback,
      min: String(min),
      max: String(max),
      step: String(step_size),
      maxStep: maxStep === null ? '' : String(maxStep),
      offered: false,
      units,
      rest: more,
    });
  }
  for (const [key, spec] of Object.entries(observables)) {
    const { channel = null, reduce = null, channels = null, direction, ...more } = spec;
    Object.assign(addMeasurement(form), {
      name: channel === key ? '' : key,
      reduce: reduce ?? '',
      channels: channel === null ? [...(channels || [])] : [channel],
      direction: direction ?? 'MAXIMIZE',
      rest: more,
    });
  }
  if (content) form.goal = form.measurements.find((m) => measurementName(m) === goal)?.id ?? null;
  if (!form.knobs.length) addKnob(form);
  if (!form.measurements.length) addMeasurement(form);
  return form;
}

/** @param {KnobRow} knob */
export const knobName = (knob) => knob.key ?? knob.channel.trim();

/** @param {MeasurementRow} row  @returns {string[]} */
const enteredChannels = (row) => row.channels.map((c) => c.trim()).filter(Boolean);

/**
 * A measurement's name: the one entered, else the one channel it reads.
 *
 * @param {MeasurementRow} row
 */
export const measurementName = (row) =>
  row.name.trim() || (row.reduce ? '' : (enteredChannels(row)[0] ?? ''));

/** @param {EnvironmentForm} form  the channels of the knobs, each once */
export const knobChannels = (form) => [
  ...new Set(form.knobs.map((k) => k.channel.trim()).filter(Boolean)),
];

/**
 * Whether a channel text stands for several channels.
 *
 * @param {string} channel
 */
export const isChannelRange = (channel) => CHANNEL_RANGE.test(channel);

/** @param {EnvironmentForm} form  every channel that can be read by its name, each once */
export function readChannels(form) {
  const readbacks = form.knobs.map((k) => (k.readback ?? '').trim()).filter(Boolean);
  const measured = form.measurements.flatMap(enteredChannels);
  const all = [...knobChannels(form), ...readbacks, ...measured];
  return [...new Set(all)].filter((c) => !isChannelRange(c));
}

/**
 * The content the form stands for, as the service takes it. For a form that
 * {@link checkForm} accepts.
 *
 * @param {EnvironmentForm} form
 * @returns {Record<string, any>}
 */
export function contentOf(form) {
  const variables = form.knobs.map((k) => [
    knobName(k),
    {
      ...k.rest,
      ...(k.key === null ? {} : { setpoint: k.channel.trim() }),
      ...(k.readback?.trim() ? { readback: k.readback.trim() } : {}),
      ...(k.units ? { units: k.units } : {}),
      min: parseNumber(k.min),
      max: parseNumber(k.max),
      step_size: parseNumber(k.step),
      ...(k.maxStep.trim() ? { max_step: parseNumber(k.maxStep) } : {}),
    },
  ]);
  const observables = form.measurements.map((m) => [
    measurementName(m),
    {
      ...m.rest,
      ...(m.reduce
        ? { reduce: m.reduce, channels: enteredChannels(m) }
        : { channel: enteredChannels(m)[0] }),
      direction: m.direction,
    },
  ]);
  const goal = form.measurements.find((m) => m.id === form.goal);
  return {
    ...form.rest,
    name: form.name.trim(),
    ...(form.displayName === null ? {} : { display_name: form.displayName }),
    variables: Object.fromEntries(variables),
    observables: Object.fromEntries(observables),
    default_objective: goal ? measurementName(goal) : null,
  };
}

/** One spelling per record: `ca://X`, `X.VAL` and `X` are the same setpoint. */
const recordOf = (/** @type {string} */ channel) =>
  channel
    .trim()
    .replace(/^ca:\/\//, '')
    .replace(/\.VAL$/, '');

/**
 * The largest change per write a knob's row names: a number above 0, else null.
 *
 * @param {KnobRow} knob
 */
export function maxStepOf(knob) {
  const value = parseNumber(knob.maxStep);
  return value !== null && value > 0 ? value : null;
}

/**
 * The numbers of one knob: a range that is not empty, a step that fits in it,
 * and a largest change per write above 0 where one is entered.
 *
 * @param {KnobRow} knob
 * @returns {FieldIssue[]}
 */
function checkNumbers(knob) {
  const min = parseNumber(knob.min);
  const max = parseNumber(knob.max);
  const step = parseNumber(knob.step);
  /** @type {FieldIssue[]} */
  const issues = [];
  const add = (/** @type {string} */ field, /** @type {string} */ text) =>
    issues.push({ field: `${knob.id}:${field}`, text });
  if (min === null) add('min', 'Enter a number.');
  if (max === null) add('max', 'Enter a number.');
  if (step === null) add('step', 'Enter a number.');
  else if (step <= 0) add('step', 'Enter a step above 0.');
  if (knob.maxStep.trim() && maxStepOf(knob) === null) add('max_step', 'Enter a number above 0.');
  if (min === null || max === null) return issues;
  if (min >= max) add('range', 'The range is empty: To must be above From.');
  // The service forgives the same rounding (0.3 - 0.1 is a little under 0.2).
  else if (step !== null && step > (max - min) * (1 + 1e-9)) {
    add('step', 'The step is larger than the range.');
  }
  return issues;
}

/**
 * @param {MeasurementRow} row
 * @returns {FieldIssue[]}
 */
function checkMeasurement(row) {
  const count = enteredChannels(row).length;
  const field = `${row.id}:channel`;
  if (!count) return [{ field, text: 'Enter a channel.' }];
  if (!row.reduce && count > 1) {
    return [{ field, text: 'Several channels need RMS, Mean or Max.' }];
  }
  if (row.reduce && !row.name.trim()) {
    return [{ field: `${row.id}:name`, text: 'Enter a name for the reduction.' }];
  }
  return [];
}

/**
 * What the form lacks before it can be sent. The service checks again; two
 * rows of one name are found here only, because the content holds one of them.
 *
 * @param {EnvironmentForm} form
 * @returns {FieldIssue[]}
 */
export function checkForm(form) {
  /** @type {FieldIssue[]} */
  const issues = [];
  const add = (/** @type {string} */ field, /** @type {string} */ text) =>
    issues.push({ field, text });
  if (!form.target) add('target', 'Pick the control target the channels are checked on.');
  if (!NAME.test(form.name.trim())) {
    add('name', 'Use letters, digits, - and _, starting with a letter or a digit.');
  }
  if (!form.knobs.length) add('knobs', 'Add at least one knob.');
  if (!form.measurements.length) add('measurements', 'Add at least one measurement.');
  const records = new Set();
  const names = new Set();
  for (const knob of form.knobs) {
    const record = recordOf(knob.channel);
    if (!record) add(`${knob.id}:channel`, 'Enter a channel.');
    else if (records.has(record)) add(`${knob.id}:channel`, 'Another knob sets this channel.');
    else if (names.has(knobName(knob))) add(`${knob.id}:channel`, 'Another knob has this name.');
    records.add(record);
    names.add(knobName(knob));
    issues.push(...checkNumbers(knob));
  }
  const measured = new Set();
  for (const row of form.measurements) {
    const own = checkMeasurement(row);
    issues.push(...own);
    const name = measurementName(row);
    if (!own.length && measured.has(name)) {
      add(`${row.id}:name`, 'Another measurement has this name.');
    }
    measured.add(name);
  }
  if (form.measurements.length && !form.measurements.some((m) => m.id === form.goal)) {
    add('goal', 'Pick the measurement the runs optimize.');
  }
  return issues;
}

// ---- The field a refusal belongs to ----

/** @type {Record<string, string>} */
const KNOB_FIELDS = {
  min: 'min',
  max: 'max',
  step_size: 'step',
  max_step: 'max_step',
  readback: 'readback',
};

/**
 * @param {EnvironmentForm} form
 * @param {string} name
 * @param {string} field
 * @returns {string|null}
 */
function knobField(form, name, field) {
  const knob = form.knobs.find((k) => knobName(k) === name);
  if (!knob) return null;
  return `${knob.id}:${field === 'readback' && knob.readback === null ? 'channel' : field}`;
}

/**
 * @param {EnvironmentForm} form
 * @param {string} name
 */
function measurementField(form, name) {
  const row = form.measurements.find((m) => measurementName(m) === name);
  return row ? `${row.id}:channel` : null;
}

/**
 * The field a sentence of the service names: a knob or a measurement by its
 * quoted name, the name of the environment, or the goal.
 *
 * @param {EnvironmentForm} form
 * @param {string} text
 * @returns {string|null}
 */
function fieldOfSentence(form, text) {
  const twice = text.match(/^variables .* and (['"])(.*?)\1 write the same setpoint/);
  if (twice) return knobField(form, twice[2], 'channel');
  const entry = text.match(/^(knob|variable|observable) (['"])(.*?)\2:/);
  if (entry?.[1] === 'observable') return measurementField(form, entry[3]);
  if (entry) {
    const rule = text.slice(entry[0].length);
    const field = /^ (setpoint )?channel|without a low or high limit/.test(rule)
      ? 'channel'
      : /^ readback/.test(rule)
        ? 'readback'
        : /^ step_size/.test(rule)
          ? 'step'
          : /^ max_step/.test(rule)
            ? 'max_step'
            : 'range';
    return knobField(form, entry[3], field);
  }
  if (/^The name ['"]/.test(text)) return 'name';
  if (/^default_objective |^no observable is selectable/.test(text)) return 'goal';
  return null;
}

/**
 * The field a validation error's location names.
 *
 * @param {EnvironmentForm} form
 * @param {unknown[]} loc
 * @returns {string|null}
 */
function fieldOfLocation(form, loc) {
  if (loc[0] === 'query') return loc[1] === 'target' ? 'target' : null;
  const [part, name, field] = loc.slice(1).map(String);
  if (part === 'name') return 'name';
  if (part === 'default_objective') return 'goal';
  if (part === 'variables') {
    return name === undefined
      ? 'knobs'
      : knobField(form, name, KNOB_FIELDS[field ?? ''] ?? 'channel');
  }
  if (part === 'observables') {
    return name === undefined ? 'measurements' : measurementField(form, name);
  }
  return null;
}

/**
 * Every reason of a refused save, each with the field it names. A location is
 * read as the list it came as: channel names hold dots and colons.
 *
 * @param {EnvironmentForm} form
 * @param {import('./api-client.js').ApiResult} answer
 * @returns {FieldIssue[]}
 */
export function refusalIssues(form, answer) {
  const detail = answer.data?.detail;
  if (Array.isArray(detail) && detail.length) {
    return detail.map((item) => {
      const text = String(item?.msg ?? JSON.stringify(item)).replace(/^Value error, /, '');
      const loc = Array.isArray(item?.loc) ? item.loc : [];
      return { field: fieldOfLocation(form, loc) ?? fieldOfSentence(form, text), text };
    });
  }
  const reasons = (answer.error || 'The change was refused.').split(/; (?=knob ['"])/);
  const issues = reasons.map((text) => ({ field: fieldOfSentence(form, text), text }));
  // No answer is not a refusal: the service may have made the change.
  if (answer.status === 504 || answer.status === 0) {
    issues.push({ field: null, text: 'It may have been made all the same: look at the list.' });
  }
  return issues;
}
