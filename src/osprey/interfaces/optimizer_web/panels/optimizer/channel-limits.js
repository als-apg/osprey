// @ts-check
/**
 * What the limits of a channel say, in the panel's words, and the chip that
 * shows it. The form of an environment, the set-up and the review all draw a
 * channel's limits with it, so a state has one wording everywhere.
 *
 * @module channel-limits
 */

import { issueLine } from './form-parts.js';
import { fmt, h } from './hyperscript.js';

/**
 * What is known of a channel's limits on one control target, as the service
 * answers it. `null` in its place: the channel is only read.
 * @typedef {{
 *   state: 'known'|'none'|'refused'|'unreadable',
 *   low: number|null,
 *   high: number|null,
 *   largest_step: number|null,
 *   writable: boolean|null,
 *   reason: string|null,
 * }} LimitsVerdict
 *
 * `kind` tells the cases apart; `text` holds the facts and what to do.
 * @typedef {{
 *   kind: 'known'|'none'|'refused'|'unreadable'|'not-a-number'|'read-only',
 *   tone: 'ok'|'info'|'warn'|'err'|'plain',
 *   label: string,
 *   text: string,
 * }} LimitsWords
 *
 * What the service answered on a channel's limits, or why it did not. In its
 * place: null while it is asked, undefined when it was not.
 * @typedef {{ verdict?: LimitsVerdict, error?: string }} LimitsAnswer
 */

/**
 * The largest change of a knob in one write: the smaller of the environment's
 * value and the one of the channel limits; null when neither names one.
 *
 * @param {number|null} own  the environment's value
 * @param {LimitsVerdict|null|undefined} verdict
 * @returns {number|null}
 */
export function effectiveStep(own, verdict) {
  const steps = [own, verdict?.largest_step ?? null].filter((step) => step !== null);
  return steps.length ? Math.min(...steps) : null;
}

/**
 * @param {number|null} step  the largest change that applies
 * @param {LimitsVerdict} verdict
 */
function stepWords(step, { largest_step: limit }) {
  if (step === null) return 'One write may cross the whole range.';
  return `Largest change per write: ${fmt(step)}${step === limit ? ', from the channel limits' : ''}.`;
}

/** @param {LimitsVerdict} verdict */
function spanWords({ low, high }) {
  if (low === null && high === null) return 'The low and the high side are not limited.';
  if (low === null) return `At most ${fmt(high)}; the low side is not limited.`;
  if (high === null) return `At least ${fmt(low)}; the high side is not limited.`;
  return `${fmt(low)} to ${fmt(high)}.`;
}

/**
 * What a channel's limits mean for a knob on it; for `null`, for a channel
 * that is only read.
 *
 * @param {LimitsVerdict|null} verdict
 * @param {number|null} [step]  the largest change per write that applies to the
 *   knob, null for none; left out, the one the limits name
 * @returns {LimitsWords}
 */
export function limitsWords(verdict, step = verdict?.largest_step ?? null) {
  if (!verdict) {
    return {
      kind: 'read-only',
      tone: 'plain',
      label: 'read only here',
      text: 'Limits do not apply.',
    };
  }
  const because = verdict.reason ? `${verdict.reason}. ` : '';
  if (verdict.state === 'unreadable') {
    return {
      kind: 'unreadable',
      tone: 'err',
      label: 'limits cannot be read',
      text: `${because}Writes are refused until they can be read. Correct the limits file or its setting, then check again.`,
    };
  }
  if (verdict.state === 'refused' || verdict.writable === false) {
    return {
      kind: 'refused',
      tone: 'err',
      label: 'writes refused',
      text: `${because}A run cannot set it on this target. Pick another channel, or have the deployment changed to allow it.`,
    };
  }
  if (verdict.state === 'none') {
    return {
      kind: 'none',
      tone: 'warn',
      label: 'no known limits',
      text: `Writes are allowed, inside the knob's range. ${stepWords(step, verdict)}`,
    };
  }
  if (verdict.low === null && verdict.high === null) {
    return {
      kind: 'not-a-number',
      tone: 'err',
      label: 'no numeric limits',
      text: 'The limits file lists the channel without a low or high limit, so it cannot be a knob. Pick another channel.',
    };
  }
  return {
    kind: 'known',
    tone: 'ok',
    label: 'limits known',
    text: `${spanWords(verdict)} ${stepWords(step, verdict)}`,
  };
}

/**
 * What a channel's limits mean for a knob on it (`null`: it is only read): a
 * chip with the state, then the values, the reason and what to do.
 *
 * @param {LimitsVerdict|null} verdict
 * @param {number|null} [step]  as for {@link limitsWords}
 * @returns {HTMLElement}
 */
export function limitsNode(verdict, step) {
  const { kind, tone, label, text } = limitsWords(verdict, step);
  return h(
    'div',
    { class: 'opt-limits', 'data-limits': kind },
    h(
      'span',
      { class: `osprey-chip osprey-chip--${tone}` },
      h('span', { class: 'osprey-chip-label', text: label })
    ),
    h('span', { class: 'opt-text', text })
  );
}

/**
 * The line in place of the chip when the service gave no answer.
 *
 * @param {string} error
 */
export const unansweredLine = (error) => issueLine(`Its limits could not be asked for: ${error}`);
