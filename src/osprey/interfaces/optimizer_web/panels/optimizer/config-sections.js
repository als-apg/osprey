// @ts-check
/**
 * The settings of a stored config, read only, by section: where it runs, its
 * goal, its knobs, its search, what happens at its end, and the advanced
 * fields. Every value is the stored value, as the service holds it; the rules
 * of approval-model.js (the direction against the observable's own, the
 * initial samples, the fixed channels of a model) give the flags
 * (`configFlags`) that draw the eye to what changes what a run does to the
 * machine.
 *
 * The review shows these before Start, folded under its summary
 * (draft-glance.js); the outcome of a run and a stored run show the settings
 * a run had. The names of the method, the end action and the direction come
 * from words.js.
 *
 * @module config-sections
 */

import { fmt, h } from './hyperscript.js';
import {
  fixedFeatureChannels,
  initialSamples,
  objectiveDirection,
  plannedEvaluations,
  variableRows,
} from './approval-model.js';
import { knobLabel } from './knob-bar.js';
import { TARGETS } from './shell.js';
import { STOP_WORDS, directionWord, endWords, methodLabel } from './words.js';

/**
 * @typedef {import('./approval-model.js').OptimizationConfig} OptimizationConfig
 * @typedef {import('./approval-model.js').EnvironmentDetails} EnvironmentDetails
 * @typedef {import('./approval-model.js').ModelFileInfo} ModelFileInfo
 * @typedef {{ tone: 'err'|'warn', text: string }} Flag
 */

/**
 * A knob whose window the service changed when it stored the draft: clamped
 * to the environment's range, or snapped to the knob's step grid.
 */
export const MOVED_WINDOW =
  'The service adjusted this window when it stored the draft (to the safe range or the step grid).';

/**
 * An observable's name: its display name, then its identifier; the
 * identifier alone when it has no display name.
 *
 * @param {EnvironmentDetails|null|undefined} env
 * @param {string|null|undefined} name
 * @returns {{ title: string, raw: string|null, units: string }}
 */
export function observableLabel(env, name) {
  const meta = name ? env?.observables?.[name] : null;
  const title = (meta?.display_name || '').trim();
  return { title: title || name || '', raw: title ? name || null : null, units: meta?.units || '' };
}

/**
 * A control target's word ("Virtual"), or its identifier when the panel
 * does not know it.
 *
 * @param {string|null|undefined} target
 * @returns {string}
 */
export function targetLabel(target) {
  if (!target) return '';
  return TARGETS[/** @type {keyof typeof TARGETS} */ (target)]?.label ?? target;
}

/**
 * A constraint in words: "Charge stays above 1.2 nC".
 *
 * @param {EnvironmentDetails|null|undefined} env
 * @param {string} observable
 * @param {{ type: string, value: number|null }} c
 * @returns {string}
 */
export function constraintText(env, observable, c) {
  const o = observableLabel(env, observable);
  const relation = c.type === 'LESS_THAN' ? 'below' : 'above';
  return `${o.title} stays ${relation} ${fmt(c.value)}${o.units ? ` ${o.units}` : ''}`;
}

/** @param {unknown} value */
function json(value) {
  return JSON.stringify(value, null, 1).replace(/\n\s*/g, ' ');
}

/**
 * @typedef {{
 *   key: string,
 *   label: string,
 *   value: Node|string,
 *   raw?: string|null,
 *   flag?: Flag|null,
 * }} Row
 */

/**
 * Label and value rows. A value may carry its raw identifier (second line)
 * and a flag (third line). A null row is left out.
 *
 * @param {(Row|null)[]} rows
 * @returns {HTMLElement}
 */
export function configFacts(rows) {
  const dl = h('dl', { class: 'opt-cfg-dl' });
  for (const row of rows) {
    if (!row) continue;
    dl.append(
      h('dt', { text: row.label }),
      h(
        'dd',
        { 'data-field': row.key, class: row.flag ? `is-flagged is-${row.flag.tone}` : null },
        h('span', { class: 'opt-cfg-val' }, row.value),
        row.raw ? h('span', { class: 'opt-cfg-raw', text: row.raw }) : null,
        row.flag ? h('span', { class: 'opt-cfg-flag', text: row.flag.text }) : null
      )
    );
  }
  return dl;
}

/**
 * A section of the settings: a kicker, an optional aside, its content.
 *
 * @param {string} key  `data-section`
 * @param {string} title
 * @param {string|null} aside
 * @param {Node} content
 * @returns {HTMLElement}
 */
export function configSection(key, title, aside, content) {
  return h(
    'section',
    { class: 'osprey-detail-section opt-cfg-sec', 'data-section': key },
    h(
      'div',
      { class: 'opt-cfg-head' },
      h('span', { class: 'osprey-kicker', text: title }),
      aside ? h('span', { class: 'opt-cfg-aside', text: aside }) : null
    ),
    content
  );
}

/**
 * An execution mode's word: "Read only", or the mode as the service names it.
 *
 * @param {string} mode
 * @returns {string}
 */
export function modeLabel(mode) {
  return mode === 'readonly' ? 'Read only' : mode;
}

/**
 * A config's model file in words: its path, with the channels it holds fixed
 * at their values now when the service lists the model; "none" with no model.
 *
 * @param {OptimizationConfig} config
 * @param {ModelFileInfo[]|null} models
 * @returns {string}
 */
export function modelText(config, models) {
  if (!config.model_file) return 'none';
  const fixed = fixedFeatureChannels(config, models);
  if (!fixed.known) return config.model_file;
  return fixed.channels.length
    ? `${config.model_file} (fixed at their values now: ${fixed.channels.join(', ')})`
    : `${config.model_file} (no fixed channels)`;
}

/**
 * How many writes a run of a stored config makes at most, as the service
 * counted them for the draft; null when the config does not record it.
 *
 * @param {OptimizationConfig} config
 * @returns {string|null}
 */
export function writesText({ writes }) {
  if (writes == null) return null;
  return writes === 0 ? 'No writes' : `Up to ${writes} write${writes === 1 ? '' : 's'}`;
}

/**
 * The flags of a stored config: what changes what a run does to the machine,
 * or what a start needs. `fields` holds a flag by the key of the field it
 * marks (`data-field` of its row in the settings), `knobs` by knob name. The
 * settings draw each flag on its field; the review's summary
 * (draft-glance.js) on its row.
 *
 * @param {OptimizationConfig} config
 * @param {EnvironmentDetails|null} env
 * @param {ModelFileInfo[]|null} models
 * @param {string[]} [moved]  the knobs whose window the service moved on save
 * @returns {{ fields: Record<string, Flag>, knobs: Record<string, Flag> }}
 */
export function configFlags(config, env, models, moved = []) {
  /** @type {Record<string, Flag>} */
  const fields = {};
  const target = config.control_target || '';
  if (target === 'live') fields.target = { tone: 'err', text: 'The real machine.' };
  else if (!target) fields.target = { tone: 'err', text: 'Required to start.' };
  if (config.execution_mode === 'readonly') {
    fields['execution-mode'] = { tone: 'warn', text: 'Every write is refused.' };
  }
  if (!config.objective_name) fields.objective = { tone: 'err', text: 'Required.' };
  const direction = objectiveDirection(config, env);
  if (!env) fields.direction = { tone: 'warn', text: 'Not verified: the environment is not read.' };
  else if (direction.mismatch) {
    fields.direction = {
      tone: 'warn',
      text: `Differs from the observable's own direction (${direction.observableDefault}).`,
    };
  }
  if (config.model_file && !fixedFeatureChannels(config, models).known) {
    fields['model-file'] = {
      tone: 'warn',
      text: 'Fixed channels unknown: the model is not listed.',
    };
  }
  /** @type {Record<string, Flag>} */
  const knobs = {};
  for (const r of variableRows(config, env)) {
    if (r.unresolved)
      knobs[r.name] = { tone: 'err', text: 'The window or the step is not resolved.' };
    else if (moved.includes(r.name)) knobs[r.name] = { tone: 'warn', text: MOVED_WINDOW };
  }
  return { fields, knobs };
}

/**
 * @param {OptimizationConfig} config
 * @param {EnvironmentDetails|null} env
 * @param {Record<string, Flag>} flags  a flag per knob name
 */
function knobList(config, env, flags) {
  const rows = variableRows(config, env);
  if (!rows.length) return h('p', { class: 'opt-note', text: 'No knobs.' });
  return h(
    'div',
    { class: 'opt-cfg-knobs' },
    ...rows.map((r) => {
      const { title, channel } = knobLabel(r.name, env?.variables?.[r.name]);
      const unit = r.units ? ` ${r.units}` : '';
      const flag = flags[r.name] ?? null;
      const meta = [`step ${fmt(r.step)}`];
      if (r.maxStep != null) meta.push(`largest change per write ${fmt(r.maxStep)}`);
      if (r.rangePct != null) meta.push(`${r.rangePct.toFixed(1)} % of the safe range`);
      return h(
        'div',
        {
          class: `opt-cfg-knob${flag ? ` is-${flag.tone}` : ''}`,
          'data-knob': r.name,
        },
        h('span', { class: 'opt-cfg-knob-label', title, text: title }),
        h('span', {
          class: 'opt-cfg-knob-range',
          text: r.unresolved ? '—' : `${fmt(r.min)} to ${fmt(r.max)}${unit}`,
        }),
        channel
          ? h('span', { class: 'opt-cfg-raw opt-cfg-clip', title: channel, text: channel })
          : null,
        h('span', { class: 'opt-cfg-knob-meta', text: meta.join(' · ') }),
        flag ? h('span', { class: 'opt-cfg-flag', text: flag.text }) : null
      );
    })
  );
}

/**
 * The settings of `config`, by section.
 *
 * @param {OptimizationConfig} config  the stored config
 * @param {EnvironmentDetails|null} env  its environment's details, when read
 * @param {ModelFileInfo[]|null} models  `GET models`, when read
 * @param {{ environmentLabel?: string|null, moved?: string[] }} [options]
 *   `environmentLabel`: the environment's display name; `moved`: the knobs
 *   whose window the service moved when the draft was saved
 * @returns {HTMLElement[]}
 */
export function configSections(config, env, models, { environmentLabel = null, moved = [] } = {}) {
  const target = config.control_target || '';
  const direction = objectiveDirection(config, env);
  const init = initialSamples(config);
  const planned = plannedEvaluations(config);
  const objective = observableLabel(env, config.objective_name);
  const constraints = Object.entries(config.constraints || {});
  const end = endWords(config.on_complete);
  const envName = config.environment_name || '';
  const flags = configFlags(config, env, models, moved);
  const flag = (/** @type {string} */ key) => flags.fields[key] ?? null;
  const envConfig = config.environment_config || {};

  return [
    configSection(
      'where',
      'Where',
      null,
      configFacts([
        {
          key: 'target',
          label: 'Control target',
          value: target ? targetLabel(target) : 'not set',
          raw: target || null,
          flag: flag('target'),
        },
        config.execution_mode
          ? {
              key: 'execution-mode',
              label: 'Execution mode',
              value: modeLabel(config.execution_mode),
              raw: config.execution_mode,
              flag: flag('execution-mode'),
            }
          : null,
        {
          key: 'environment',
          label: 'Environment',
          value: environmentLabel || envName || 'not set',
          raw: environmentLabel && environmentLabel !== envName ? envName : null,
        },
        config.preset ? { key: 'preset', label: 'Preset', value: config.preset } : null,
      ])
    ),
    configSection(
      'goal',
      'Goal',
      null,
      configFacts([
        {
          key: 'objective',
          label: 'Objective',
          value: objective.title || 'not set',
          raw: objective.raw,
          flag: flag('objective'),
        },
        {
          key: 'direction',
          label: 'Direction',
          value: directionWord(direction.effective) ?? 'unknown',
          // The service writes the objective's own direction into every
          // draft, so a direction is "set in the draft" only against it; with
          // the environment not read, its source is not told.
          raw:
            direction.effective && direction.observableDefault
              ? `${direction.effective} (${direction.mismatch ? 'set in the draft' : "the objective's own"})`
              : direction.effective,
          flag: flag('direction'),
        },
        {
          key: 'constraints',
          label: 'Must hold',
          value: constraints.length
            ? h(
                'span',
                { class: 'opt-cfg-stack' },
                ...constraints.map(([obs, c]) => h('span', { text: constraintText(env, obs, c) }))
              )
            : 'None',
        },
      ])
    ),
    configSection(
      'knobs',
      'Knobs',
      `${(config.variables || []).length} · window and step`,
      knobList(config, env, flags.knobs)
    ),
    configSection(
      'search',
      'Search',
      null,
      configFacts([
        {
          key: 'method',
          label: 'Method',
          value: methodLabel(config.algorithm),
          raw: config.algorithm || 'random',
        },
        { key: 'iterations', label: 'Iterations', value: String(config.n_iterations ?? 20) },
        {
          key: 'initial',
          label: 'Initial samples',
          value: init.count == null ? 'not known yet' : String(init.count),
          raw: init.derived ? `auto: ${init.rule}` : init.rule,
        },
        planned == null
          ? null
          : {
              key: 'evaluations',
              label: 'Evaluations',
              value: String(planned),
              raw: writesText(config),
            },
      ])
    ),
    configSection(
      'end',
      'When it ends',
      null,
      configFacts([
        {
          key: 'on-complete',
          label: 'At the end',
          value: end.short,
          raw: `${config.on_complete || 'apply_best'}${end.sentence ? `: ${end.sentence}` : ''}`,
        },
        {
          key: 'after-a-stop',
          label: 'If cancelled or failed',
          value: STOP_WORDS.short,
        },
      ])
    ),
    configSection(
      'advanced',
      'Advanced',
      null,
      configFacts([
        {
          key: 'algorithm-params',
          label: 'Method settings',
          value: config.algorithm_params ? json(config.algorithm_params) : 'none',
        },
        {
          key: 'surrogate',
          label: 'Surrogate model',
          value: config.surrogate_model || 'default',
        },
        {
          key: 'model-file',
          label: 'Model file',
          value: modelText(config, models),
          flag: flag('model-file'),
        },
        {
          key: 'environment-config',
          label: 'Environment config',
          value: Object.keys(envConfig).length ? json(envConfig) : 'none',
        },
      ])
    ),
  ];
}
