// @ts-check
/**
 * The review's summary of a stored draft, read in a few seconds: one row per
 * fact, label and value (the machine, the environment, the objective, each
 * knob with its window, its step and its largest change per write, the method,
 * the evaluations with the most writes the run makes, what happens at the end,
 * what must hold). Under it, every stored value by section
 * (config-sections.js) in one folder, closed until it is opened.
 *
 * Every value comes from the stored config as approval-model.js and
 * config-sections.js read it, and so does every flag: each flag of
 * `configFlags` shows on the row of its field, so what changes what a run
 * does to the machine is never only inside the folder. A flag on a field
 * that has no row here shows on the folder's summary.
 *
 * Its styles are in css/review-view.css.
 *
 * @module draft-glance
 */

import {
  initialSamples,
  objectiveDirection,
  plannedEvaluations,
  variableRows,
} from './approval-model.js';
import {
  configFlags,
  configSections,
  constraintText,
  modeLabel,
  modelText,
  observableLabel,
  targetLabel,
  writesText,
} from './config-sections.js';
import { fmt, h } from './hyperscript.js';
import { knobLabel } from './knob-bar.js';
import { directionWord, endWords, methodLabel } from './words.js';

/**
 * @typedef {import('./approval-model.js').OptimizationConfig} OptimizationConfig
 * @typedef {import('./approval-model.js').EnvironmentDetails} EnvironmentDetails
 * @typedef {import('./approval-model.js').ModelFileInfo} ModelFileInfo
 * @typedef {import('./config-sections.js').Flag} Flag
 * @typedef {{ environmentLabel?: string|null, moved?: string[] }} GlanceOptions
 *   as `configSections`: the environment's display name, and the knobs whose
 *   window the service moved when the draft was saved
 * @typedef {{
 *   row: string,
 *   label: string,
 *   value: string|string[],
 *   more?: string|null,
 *   tip?: string|null,
 *   knob?: string,
 *   range?: string,
 *   flags: Flag[],
 * }} GlanceRow
 *   `row`: `data-row`; `value`: one line, or one line each; `more`: a quieter
 *   second line; `tip`: the full words of a short value; `knob` and `range`:
 *   the identifier and the window of a knob row
 */

/** The row of the summary that carries the flag of each field of the settings. */
const FLAG_ROWS = Object.freeze(
  /** @type {Record<string, string>} */ ({
    target: 'machine',
    'execution-mode': 'machine',
    objective: 'objective',
    direction: 'objective',
    'model-file': 'method',
  })
);

/**
 * The flags of the settings' fields by the row of the summary that carries
 * them; `rest`: the flags of fields that have no row.
 *
 * @param {Record<string, Flag>} fields  `configFlags(...).fields`
 * @returns {{ rows: Record<string, Flag[]>, rest: Flag[] }}
 */
export function placeFlags(fields) {
  /** @type {Record<string, Flag[]>} */
  const rows = {};
  /** @type {Flag[]} */
  const rest = [];
  for (const [field, flag] of Object.entries(fields)) {
    const row = FLAG_ROWS[field];
    if (!row) rest.push(flag);
    else if (rows[row]) rows[row].push(flag);
    else rows[row] = [flag];
  }
  return { rows, rest };
}

/**
 * One row per knob, with its window, its step and its largest change per write
 * (each when the draft has it), or one row that says there is no knob.
 *
 * @param {OptimizationConfig} config
 * @param {EnvironmentDetails|null} env
 * @param {Record<string, Flag>} flags  a flag per knob name
 * @returns {GlanceRow[]}
 */
function knobRows(config, env, flags) {
  const knobs = variableRows(config, env);
  const label = knobs.length === 1 ? 'Knob' : 'Knobs';
  if (!knobs.length) return [{ row: 'knob', label, value: 'none', flags: [] }];
  return knobs.map((r) => {
    const { title, channel } = knobLabel(r.name, env?.variables?.[r.name]);
    const unit = r.units ? ` ${r.units}` : '';
    const range = r.min == null || r.max == null ? '—' : `${fmt(r.min)} to ${fmt(r.max)}${unit}`;
    return {
      row: 'knob',
      label,
      knob: r.name,
      value: title,
      tip: channel ? `${title} (${channel})` : title,
      range: r.step == null ? range : `${range} · step ${fmt(r.step)}`,
      more: r.maxStep == null ? null : `Largest change per write: ${fmt(r.maxStep)}${unit}`,
      flags: flags[r.name] ? [flags[r.name]] : [],
    };
  });
}

/**
 * The rows of the summary, in order, and the flags that no row carries.
 *
 * @param {OptimizationConfig} config  the stored config
 * @param {EnvironmentDetails|null} env  its environment's details, when read
 * @param {ModelFileInfo[]|null} models  `GET models`, when read
 * @param {GlanceOptions} [options]
 * @returns {{ rows: GlanceRow[], rest: Flag[] }}
 */
export function glanceRows(config, env, models, { environmentLabel = null, moved = [] } = {}) {
  const flags = configFlags(config, env, models, moved);
  const placed = placeFlags(flags.fields);
  const on = (/** @type {string} */ row) => placed.rows[row] || [];
  const target = config.control_target || '';
  const objective = observableLabel(env, config.objective_name);
  const direction = directionWord(objectiveDirection(config, env).effective);
  const planned = plannedEvaluations(config);
  // The first tries, when the draft stores their count.
  const first = config.n_initial_samples == null ? null : initialSamples(config).count;
  const end = endWords(config.on_complete);
  const constraints = Object.entries(config.constraints || {});
  /** @type {(GlanceRow|null)[]} */
  const rows = [
    {
      row: 'machine',
      label: 'Machine',
      value: [
        target ? targetLabel(target) : 'not set',
        config.execution_mode ? modeLabel(config.execution_mode) : null,
      ]
        .filter(Boolean)
        .join(' · '),
      flags: on('machine'),
    },
    {
      row: 'environment',
      label: 'Environment',
      value: [
        environmentLabel || config.environment_name || 'not set',
        config.preset ? `preset ${config.preset}` : null,
      ]
        .filter(Boolean)
        .join(' · '),
      flags: [],
    },
    {
      row: 'objective',
      label: 'Objective',
      value: objective.title ? [direction, objective.title].filter(Boolean).join(' ') : 'not set',
      flags: on('objective'),
    },
    ...knobRows(config, env, flags.knobs),
    {
      row: 'method',
      label: 'Method',
      value: methodLabel(config.algorithm),
      more: config.model_file ? `Model ${modelText(config, models)}` : null,
      flags: on('method'),
    },
    planned == null
      ? null
      : {
          row: 'evaluations',
          label: 'Evaluations',
          value:
            first == null
              ? String(planned)
              : `${planned}, including ${first} first ${first === 1 ? 'try' : 'tries'}`,
          more: writesText(config),
          flags: [],
        },
    { row: 'end', label: 'At the end', value: end.short, tip: end.sentence || null, flags: [] },
    constraints.length
      ? {
          row: 'constraints',
          label: 'Must hold',
          value: constraints.map(([name, c]) => constraintText(env, name, c)),
          flags: [],
        }
      : null,
  ];
  return { rows: /** @type {GlanceRow[]} */ (rows.filter(Boolean)), rest: placed.rest };
}

/**
 * The worse tone of `flags`; null for none.
 *
 * @param {Flag[]} flags
 * @returns {Flag['tone']|null}
 */
function toneOf(flags) {
  if (!flags.length) return null;
  return flags.some((f) => f.tone === 'err') ? 'err' : 'warn';
}

/** @param {Flag} flag */
function flagLine(flag) {
  return h('span', {
    class: `opt-gl-flag${flag.tone === 'err' ? ' is-err' : ''}`,
    text: flag.text,
  });
}

/**
 * The summary as a list of terms: one term per fact, and one term over the
 * rows of the knobs.
 *
 * @param {GlanceRow[]} rows
 * @returns {HTMLElement}
 */
export function glanceTable(rows) {
  const dl = h('dl', { class: 'opt-gl', 'data-part': 'glance' });
  let label = '';
  for (const r of rows) {
    if (r.label !== label) dl.append(h('dt', { text: r.label }));
    label = r.label;
    const value = Array.isArray(r.value)
      ? h(
          'span',
          { class: 'opt-gl-val opt-gl-stack' },
          ...r.value.map((text) => h('span', { text }))
        )
      : h('span', { class: 'opt-gl-val', title: r.tip ?? null, text: r.value });
    dl.append(
      h(
        'dd',
        {
          class: r.range ? 'opt-gl-knob' : null,
          'data-row': r.row,
          'data-name': r.knob ?? null,
          'data-tone': toneOf(r.flags),
        },
        value,
        r.range ? h('span', { class: 'opt-gl-range', text: r.range }) : null,
        r.more ? h('span', { class: 'opt-gl-more', text: r.more }) : null,
        ...r.flags.map(flagLine)
      )
    );
  }
  return dl;
}

/**
 * The folder of every stored value, closed. A view keeps the one element
 * across its drawings, so the folder stays as the operator left it.
 *
 * @returns {HTMLDetailsElement}
 */
export function glanceFold() {
  return /** @type {HTMLDetailsElement} */ (
    h('details', { class: 'osprey-folder opt-gl-fold', 'data-part': 'all-values' })
  );
}

/**
 * Fill the folder: its summary, with the flags that no row of the summary
 * carries, over `sections`.
 *
 * @param {HTMLDetailsElement} fold
 * @param {Node[]} sections
 * @param {Flag[]} rest
 * @returns {HTMLDetailsElement}
 */
export function fillFold(fold, sections, rest) {
  fold.replaceChildren(
    h(
      'summary',
      null,
      'All stored values',
      rest.length
        ? h(
            'span',
            { class: 'opt-gl-fold-flags', 'data-tone': toneOf(rest) },
            ...rest.map(flagLine)
          )
        : null
    ),
    ...sections
  );
  return fold;
}

/**
 * The summary of `config`, then the folder with its settings by section.
 *
 * @param {OptimizationConfig} config  the stored config
 * @param {EnvironmentDetails|null} env
 * @param {ModelFileInfo[]|null} models
 * @param {GlanceOptions} options
 * @param {HTMLDetailsElement} fold  the folder the view keeps (`glanceFold`)
 * @returns {HTMLElement[]}
 */
export function draftGlance(config, env, models, options, fold) {
  const { rows, rest } = glanceRows(config, env, models, options);
  return [glanceTable(rows), fillFold(fold, configSections(config, env, models, options), rest)];
}
