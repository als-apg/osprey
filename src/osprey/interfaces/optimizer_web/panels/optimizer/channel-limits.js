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

/** @param {LimitsVerdict} verdict */
function stepWords({ largest_step: step }) {
  return step === null
    ? 'One write may cross the whole range.'
    : `Largest step per write: ${fmt(step)}.`;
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
 * @returns {LimitsWords}
 */
export function limitsWords(verdict) {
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
      text: `Writes are allowed, inside the knob's range. ${stepWords(verdict)}`,
    };
  }
  if (verdict.low === null && verdict.high === null && verdict.largest_step === null) {
    return {
      kind: 'not-a-number',
      tone: 'err',
      label: 'no numeric limits',
      text: 'The limits file lists the channel without a number, so it cannot be a knob. Pick another channel.',
    };
  }
  return {
    kind: 'known',
    tone: 'ok',
    label: 'limits known',
    text: `${spanWords(verdict)} ${stepWords(verdict)}`,
  };
}

/**
 * What a channel's limits mean for a knob on it (`null`: it is only read): a
 * chip with the state, then the values, the reason and what to do.
 *
 * @param {LimitsVerdict|null} verdict
 * @returns {HTMLElement}
 */
export function limitsNode(verdict) {
  const { kind, tone, label, text } = limitsWords(verdict);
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
