// @ts-check
/* OSPREY Web Terminal — one program's write request, as a person reads it before answering.
 *
 * A program with no person at a prompt (an optimizer run) asks for a bounded
 * write authorization. This module words one request: the line it has in a
 * list (its label, channel count, steps and the time left before it expires),
 * the card that shows it in full — every channel with the range asked for, its
 * limits or that none are known, and its current value; the steps, expiry, lease,
 * holder and the completion the run performs; that a write the limits refuse
 * still costs its step; and any refusal the server gives — and the one sentence
 * of what approving allows.
 *
 * Every function is pure (data in, text or element out). The card's facts are
 * the server's (`GET /api/terminal/write-authorizations/requests/{id}`); a
 * refusal is the route's own sentence where it sends one.
 */

import { reasonPhrase } from './control-target-facts.js';

/** @typedef {{address: string, min: number, max: number, limit_min?: number|null,
 *   limit_max?: number|null, limits_state?: string, current?: any,
 *   problem?: string|null}} CardChannel */

/**
 * One request: as the listing sends it (channels with their ranges only), or
 * as the card route sends it (each channel's limits and current value, and
 * whether it can be approved).
 * @typedef {object} RequestCard
 * @property {string} id
 * @property {string} holder
 * @property {string} target
 * @property {string} label
 * @property {string} completion
 * @property {number} steps
 * @property {number} lease_s
 * @property {string} expires_at
 * @property {number} [expires_in_s]
 * @property {CardChannel[]} channels
 * @property {boolean} [approvable]
 * @property {Refusal|null} [refusal]
 * @property {string} [limits_note]
 * @property {string|null} [view_id]  which write of the login's record, and of
 *   the request, the card was read on; an approval sends it back
 */

/**
 * A refusal as these routes send it: `{reason, phrase?, ceiling?}`.
 * @typedef {{reason: string, phrase?: string, ceiling?: string}} Refusal
 */

/** What each completion a run may perform is called on the card. */
export const COMPLETION_WORDS = {
  none: 'nothing',
  apply_best: 'applies the best point found',
  restore: 'restores the values it started from',
};

/**
 * The Limits cell of a channel with no limits to show, by what is known of them.
 * @type {Record<string, string>}
 */
export const NO_LIMITS_WORDS = {
  none: 'no known limits',
  refused: 'writes refused',
  unreadable: 'cannot be read',
};

/**
 * The route's answers about the request itself, which are no write-verdict
 * reason and so have no phrase of their own elsewhere.
 * @type {Record<string, string>}
 */
export const ANSWER_WORDS = {
  already_approved: 'This request has an answer already.',
  already_answered: 'This request has an answer already.',
  request_missing: 'The program has withdrawn this request.',
  request_unreadable: 'This request cannot be read.',
  owner_mismatch: 'This request names another login.',
  invalid_request_id: 'This is not a request id.',
  not_taken: 'Nothing was written. Try again.',
  limits_unavailable: 'The limits database cannot be read, so nothing can be approved.',
};

/**
 * @param {number} n
 * @param {string} one
 * @param {string} [many]
 * @returns {string} `1 channel`, `3 channels`
 */
export function counted(n, one, many = `${one}s`) {
  return `${n} ${n === 1 ? one : many}`;
}

/**
 * A value as the card shows it: a number as it is, anything else quoted, and
 * one not read as such.
 * @param {any} value
 * @returns {string}
 */
export function valueText(value) {
  if (value === null || value === undefined) return 'not read';
  if (typeof value === 'number') return String(value);
  return JSON.stringify(value);
}

/**
 * How long until an expiry, as a person reads it: `in 1 h 58 min`, `in 4 min`,
 * `in 30 s`, or `now` once it has passed.
 * @param {number|null|undefined} seconds
 * @returns {string}
 */
export function relativeTime(seconds) {
  if (seconds == null || !Number.isFinite(seconds)) return 'at an unknown time';
  if (seconds <= 0) return 'now';
  if (seconds < 60) return `in ${Math.round(seconds)} s`;
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `in ${minutes} min`;
  const hours = Math.floor(minutes / 60);
  const rest = minutes % 60;
  return rest ? `in ${hours} h ${rest} min` : `in ${hours} h`;
}

/**
 * A channel's limits as the card shows them, a side without one open; for a
 * channel with none to show, or marked not writable, that instead.
 * @param {CardChannel} channel
 * @returns {string}
 */
export function limitsText(channel) {
  const words = NO_LIMITS_WORDS[channel.limits_state ?? ''];
  if (words) return words;
  if (channel.problem === 'not_writable') return 'not writable';
  const low = channel.limit_min;
  const high = channel.limit_max;
  if (low == null && high == null) return 'no numeric limits';
  return `[${low ?? '−∞'}, ${high ?? '+∞'}]`;
}

/**
 * The sentence for a refusal: the route's own phrase, the login's tier, or
 * the words for its reason.
 * @param {Refusal} refusal
 * @returns {string}
 */
export function refusalSentence(refusal) {
  if (typeof refusal.phrase === 'string' && refusal.phrase.trim()) return refusal.phrase;
  if (refusal.ceiling) return `This login's write tier (${refusal.ceiling}) does not allow it.`;
  return ANSWER_WORDS[refusal.reason] ?? reasonPhrase(refusal.reason);
}

/** An id a program put in its label: a UUID or 32 hex digits, with its brackets if it has them. */
const LABEL_ID =
  /\s*[([]?\b(?:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|[0-9a-f]{32})\b[)\]]?/gi;

/**
 * A program's label as a line shows it: without the ids in it, which tell a
 * person nothing. The whole label stays where the card gives every fact.
 * @param {string|null|undefined} label
 * @returns {string}
 */
export function tidyLabel(label) {
  return String(label ?? '')
    .replace(LABEL_ID, '')
    .replace(/\s+/g, ' ')
    .trim();
}

/**
 * @param {string} text
 * @returns {string} *text* with its first letter in upper case
 */
export function sentenceCase(text) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/**
 * What a request's line in a list says.
 * @param {RequestCard} request
 * @returns {{title: string, facts: string, left: string}}
 */
export function requestLine(request) {
  return {
    title: tidyLabel(request.label) || sentenceCase(request.holder),
    facts: [
      request.holder,
      counted(request.channels.length, 'channel'),
      counted(request.steps, 'write'),
    ].join(' · '),
    left: `expires ${relativeTime(request.expires_in_s)}`,
  };
}

/**
 * The one sentence of what approving *request* allows.
 * @param {RequestCard} request
 * @returns {string}
 */
export function approveSentence(request) {
  const these = request.channels.length === 1 ? 'this channel' : 'these channels';
  return (
    `Approving lets ${request.holder} write ${these} on ${request.target}, inside ` +
    `the ranges shown, in at most ${counted(request.steps, 'write call')}.`
  );
}

/** @param {string} tag @param {string} [cls] @param {string} [text] */
function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
}

/**
 * One request in full: what is asked, what bounds it, and what would refuse it.
 * @param {RequestCard} request
 * @returns {HTMLElement}
 */
export function renderRequestCard(request) {
  const node = el('div', 'wa-card');
  node.dataset.request = request.id;
  node.append(
    el(
      'div',
      'wa-card-title',
      sentenceCase(`${request.holder} asks to write on ${request.target}`) +
        (tidyLabel(request.label) ? ` — ${tidyLabel(request.label)}` : '')
    )
  );
  const table = el('table', 'wa-channels');
  const head = el('tr');
  for (const word of ['Channel', 'Range', 'Limits', 'Now']) head.append(el('th', '', word));
  table.append(head);
  for (const channel of request.channels) {
    const line = el('tr', 'wa-channel');
    line.dataset.address = channel.address;
    if (channel.problem) line.dataset.problem = channel.problem;
    line.append(el('td', 'wa-address', channel.address));
    line.append(el('td', 'wa-range', `[${channel.min}, ${channel.max}]`));
    line.append(el('td', 'wa-limits', limitsText(channel)));
    line.append(el('td', 'wa-current', valueText(channel.current)));
    table.append(line);
  }
  node.append(table);
  const facts = el('dl', 'wa-facts');
  const completion =
    COMPLETION_WORDS[/** @type {keyof typeof COMPLETION_WORDS} */ (request.completion)] ??
    request.completion;
  for (const [term, value, title] of [
    ['Steps', `${request.steps} write calls, each one step`],
    ['At the end', completion],
    ['Expires', relativeTime(request.expires_in_s), request.expires_at],
    ['Lease', `${request.lease_s} s, renewed by the program while it runs`],
    ['Holder', request.holder],
  ]) {
    const dd = el('dd', '', value);
    if (title) dd.title = title;
    facts.append(el('dt', '', term), dd);
  }
  node.append(facts);
  if (request.limits_note) node.append(el('div', 'wa-note', request.limits_note));
  if (request.refusal) {
    const why = el('div', 'wa-refusal', refusalSentence(request.refusal));
    why.dataset.reason = request.refusal.reason;
    node.append(why);
  }
  return node;
}
