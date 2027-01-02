// @ts-check
/**
 * What the limits say of each knob on the control target of a draft: asked of
 * the service by channel, held here, and drawn with the chip of
 * channel-limits.js, as in the form of an environment. The set-up shows it at
 * each knob (knob-picker.js), the review in a section of its own
 * ({@link createLimitsReview}).
 *
 * An answer that is missing or failed says so. It is never drawn as "no known
 * limits", which is an answer of the service.
 *
 * Also the reasons of a refused start, one by one ({@link refusalReasons}),
 * so each can show at the knob it names.
 *
 * @module knob-limits
 */

import { askMissing, pickLimits } from './channel-answers.js';
import { effectiveStep, limitsNode, limitsWords, unansweredLine } from './channel-limits.js';
import { targetLabel } from './config-sections.js';
import { button, issueLine, redraw } from './form-parts.js';
import { fmt, h } from './hyperscript.js';
import { knobLabel } from './knob-bar.js';
import { groupIssues, knobIssues } from './setup-model.js';

/**
 * @typedef {import('./approval-model.js').OptimizationConfig} OptimizationConfig
 * @typedef {import('./approval-model.js').EnvironmentDetails} EnvironmentDetails
 * @typedef {import('./channel-limits.js').LimitsAnswer} LimitsAnswer
 *
 * The knobs `names` of `env` (every knob by default) on a control target, and
 * what an answer holds for besides them: with another `since`, everything is
 * asked again.
 * @typedef {{ target: string, env: EnvironmentDetails, names?: string[], since: string }} LimitsOf
 *
 * What the review's section is drawn from. `error`: why the environment could
 * not be read; `refusal`: the service's words for a refused start.
 * @typedef {{
 *   config: OptimizationConfig,
 *   env: EnvironmentDetails|null,
 *   error: string|null,
 *   revision: string|null,
 *   refusal: string|null,
 * }} Reviewed
 */

/**
 * Ask for the limits of channels once and hold the answers.
 *
 * @param {import('./actions.js').Actions} actions
 * @param {() => void} onAnswer
 */
export function createKnobLimits(actions, onAnswer) {
  let alive = true;
  let key = '';
  let target = '';
  /** By channel; null while it is asked. @type {Map<string, LimitsAnswer|null>} */
  let answers = new Map();
  /** @type {string[]} */
  let channels = [];

  function request() {
    if (!alive || !target) return;
    const held = answers;
    askMissing(held, channels, {
      request: (names) => actions.channelStates(target, names),
      pick: pickLimits,
      onAnswer: () => {
        if (alive && held === answers) onAnswer();
      },
    });
  }

  return {
    /** @param {LimitsOf} of */
    ask(of) {
      const next = JSON.stringify([of.target, of.since]);
      if (next !== key) answers = new Map();
      key = next;
      target = of.target;
      const setpoints = (of.names ?? Object.keys(of.env.variables)).flatMap(
        (name) => of.env.variables[name]?.setpoint_pv ?? []
      );
      channels = [...new Set(setpoints)];
      request();
    },
    /**
     * Ask for all of them again, once the environments were read again: a knob
     * may be on another channel now. Until then no earlier answer shows.
     */
    async again() {
      const waiting = new Map(channels.map((name) => [name, null]));
      answers = waiting;
      onAnswer();
      await actions.loadCatalog();
      void actions.refresh();
      if (answers !== waiting) return;
      answers = new Map();
      request();
    },
    /** @param {string|undefined} channel  undefined when it was not asked for */
    of: (channel) => (channel ? answers.get(channel) : undefined),
    stop() {
      alive = false;
    },
  };
}

/** @typedef {ReturnType<typeof createKnobLimits>} KnobLimits */

/** @param {string} text */
const quiet = (text) => h('span', { class: 'opt-text opt-quiet', 'data-limits': 'asking', text });

/** @param {string} error */
const unanswered = (error) => h('div', { 'data-limits': 'unanswered' }, unansweredLine(error));

/**
 * What the service answered on a channel's limits; null when it was not asked.
 * `brief`: the chip alone where a run can set the channel; `step`: the largest
 * change per write that applies to the knob, null for none.
 *
 * @param {LimitsAnswer|null|undefined} answer
 * @param {{ step: number|null, brief?: boolean }} options
 * @returns {HTMLElement|null}
 */
export function answerNode(answer, { step, brief = false }) {
  if (answer === undefined) return null;
  if (answer === null) return quiet('Reading its limits.');
  if (!answer.verdict) return unanswered(answer.error || 'no reason given');
  const node = limitsNode(answer.verdict, step);
  if (brief && limitsWords(answer.verdict).tone !== 'err') node.lastElementChild?.remove();
  return node;
}

/** The control that asks for the limits again. @param {() => void} onclick */
export const againButton = (onclick) => button('opt-limits-again', 'Check again', onclick);

// ---- The reasons of a refusal ----

/** What the service puts before the reasons of a refused start or draft. */
const LEAD = /^(?:Machine not ready to start|Cannot resolve draft against current machine state): /;

/** How a reason of the service begins, besides `<knob>: `. */
const REASON = /^(?:(?:knob|Variable|Environment) ['"]|could not |the model |The run )/;

/**
 * The reasons in a refusal of the service, which joins them with "; ". A
 * reason can hold a "; " of its own, so a new one starts only where the text
 * begins like one; anything else stays with the reason before it.
 *
 * @param {string} text
 * @param {string[]} knobs  every knob of the environment
 * @returns {string[]}
 */
export function refusalReasons(text, knobs) {
  if (!LEAD.test(text)) return [text];
  /** @type {string[]} */
  const reasons = [];
  for (const part of text.replace(LEAD, '').split('; ')) {
    const starts = REASON.test(part) || knobs.some((name) => part.startsWith(`${name}: `));
    if (starts || !reasons.length) reasons.push(part);
    else reasons[reasons.length - 1] += `; ${part}`;
  }
  return reasons;
}

// ---- The section of the review ----

/**
 * The knobs a start of `config` writes: those it tunes and those its model
 * holds, each at the setpoint the draft shows.
 *
 * @param {OptimizationConfig} config
 * @param {EnvironmentDetails} env
 * @returns {{ name: string, heldAt: number|null }[]}
 */
function writtenKnobs(config, env) {
  const held = Object.entries(config.held_variables || {});
  return [
    ...(config.variables ?? Object.keys(env.variables)).map((name) => ({ name, heldAt: null })),
    ...held.map(([name, heldAt]) => ({ name, heldAt })),
  ];
}

/**
 * The largest change per write of a knob in the review: the one the draft
 * records. A run that only reads records none for any knob, and a draft stored
 * before the service recorded them has none; there it is what the environment
 * and the limits give.
 *
 * @param {OptimizationConfig} config
 * @param {string} name
 * @param {import('./approval-model.js').VariableMetadata|undefined} meta
 * @param {LimitsAnswer|null|undefined} answer
 * @returns {number|null}
 */
function reviewedStep(config, name, meta, answer) {
  const recorded = config.execution_mode === 'readonly' ? undefined : config.max_steps?.[name];
  return recorded === undefined ? effectiveStep(meta?.max_step ?? null, answer?.verdict) : recorded;
}

/**
 * The limits of each knob a start would write, on the draft's target, with
 * the reasons a start was refused for. One element, drawn again in place, so
 * a late answer rebuilds nothing around it.
 *
 * @param {import('./actions.js').Actions} actions
 */
export function createLimitsReview(actions) {
  const el = h('section', { class: 'opt-lim', 'data-part': 'limits', 'aria-label': 'Limits' });
  const limits = createKnobLimits(actions, () => draw());
  /** @type {Reviewed|null} */
  let shown = null;

  /**
   * @param {{ name: string, heldAt: number|null }} knob
   * @param {OptimizationConfig} config
   * @param {EnvironmentDetails} env
   * @param {string[]} reasons
   */
  function row({ name, heldAt }, config, env, reasons) {
    const meta = env.variables[name];
    const { title } = knobLabel(name, meta);
    const channel = meta?.setpoint_pv;
    const answer = limits.of(channel);
    return h(
      'div',
      { class: 'opt-lim-row', 'data-limits-of': name },
      h(
        'div',
        { class: 'opt-lim-name' },
        h('span', { text: title }),
        channel && channel !== title ? h('span', { class: 'opt-raw', text: channel }) : null
      ),
      heldAt === null
        ? null
        : h('span', {
            class: 'opt-text',
            'data-held': '',
            text: `The model holds it at ${fmt(heldAt)}${meta?.units ? ` ${meta.units}` : ''}.`,
          }),
      channel
        ? answerNode(answer, { step: reviewedStep(config, name, meta, answer) })
        : unanswered('the environment does not name its channel now'),
      ...reasons.map(issueLine)
    );
  }

  function draw() {
    if (!shown) return;
    const { config, env, error, refusal } = shown;
    const target = config.control_target || '';
    const head = h(
      'div',
      { class: 'opt-lim-head' },
      h('span', {
        class: 'osprey-section-label opt-flush',
        text: target ? `Limits on ${targetLabel(target)}` : 'Limits',
      }),
      env && target ? againButton(limits.again) : null
    );
    if (!env || !target) {
      let why = 'Reading the environment.';
      if (error) why = 'The limits are not known: the environment could not be read.';
      else if (!target) why = 'The limits are not known: the draft names no control target.';
      return redraw(el, head, h('p', { class: 'opt-note', text: why }));
    }
    const names = Object.keys(env.variables);
    const reasons = refusal ? refusalReasons(refusal, names) : [];
    const byKnob = knobIssues(groupIssues(reasons, names));
    redraw(
      el,
      head,
      config.execution_mode === 'readonly'
        ? h('p', {
            class: 'opt-note',
            'data-readonly': '',
            text: 'This run only reads. It sets no knob, so no state below stops it.',
          })
        : null,
      ...writtenKnobs(config, env).map((knob) => row(knob, config, env, byKnob[knob.name] || []))
    );
  }

  return {
    el,
    /** @param {Reviewed} next */
    update(next) {
      const { config, env, error, revision, refusal } = next;
      const same =
        shown &&
        shown.config === config &&
        shown.env === env &&
        shown.error === error &&
        shown.revision === revision &&
        shown.refusal === refusal;
      if (same) return;
      shown = next;
      if (env) {
        limits.ask({
          target: config.control_target || '',
          env,
          names: writtenKnobs(config, env).map(({ name }) => name),
          // A refused start may mean the limits changed since they were read.
          since: JSON.stringify([revision, refusal]),
        });
      }
      draw();
    },
    stop: limits.stop,
  };
}
