// @ts-check
/**
 * OSPREY Channel Finder — Machine-State Client
 *
 * The routes of the machine-state application with their payload types. The
 * application is a panel of its own, reached with the operator's session under
 * the mount this page was reached through.
 *
 * A request that fails throws an ApiError whose message is the sentence to
 * show: the application's own, the web terminal's, or one written here for no
 * answer. Its status is 0 when nothing answered at all.
 */

import { ApiError } from './api.js';
import { panelUrl } from './directory-api.js';

/**
 * One moment of a comparison: the machine now, the state marked as the
 * reference, a saved state by its id, or a past time in ISO form with its zone.
 * @typedef {'now'|'reference'|`state:${string}`|`at:${string}`} Side
 */

/** @typedef {'setting'|'switch'|'reading'} Kind */
/** @typedef {{ absolute: number } | { relative: number }} Limit */

/**
 * What one channel was at one moment: `value`, or in `missing` why there is
 * none. `label` is an enum's option text and `at` the sample's own time.
 * `severity` is 0 no alarm, 1 minor, 2 major, 3 invalid.
 * @typedef {{
 *   value: number|string|null,
 *   label: string|null,
 *   at: string|null,
 *   severity: number|null,
 *   missing: 'no_answer'|'not_archived'|'no_value_then'|'archive_unclear'|'not_in_list'|'not_a_value'|null,
 * }} Cell
 */

/**
 * `name` is the facility's label. `reason` is set exactly when the row is not
 * comparable.
 * @typedef {{
 *   channel: string,
 *   system: string|null,
 *   kind: Kind,
 *   name: string|null,
 *   unit: string|null,
 *   limit: Limit|null,
 *   a: Cell,
 *   b: Cell,
 *   change: number|null,
 *   result: 'different'|'same'|'not_comparable'|'no_value',
 *   reason: string|null,
 * }} Row
 */

/**
 * The groups the rows are counted in; every row is in one.
 * @typedef {'different'|'readings_different'|'same'|'not_comparable'|'no_answer'|'not_archived'|'no_value_then'|'archive_unclear'|'not_in_list'} Group
 */

/**
 * `name` and `saved_by` are those of a saved state; `marked_by` and `marked_at`
 * are set on the side `reference` alone.
 * @typedef {{
 *   side: Side,
 *   name: string|null,
 *   at: string,
 *   source: 'live'|'archive',
 *   saved_by: string|null,
 *   marked_by: string|null,
 *   marked_at: string|null,
 * }} ComparedSide
 */

/**
 * `systems` is null when the whole list was compared. `rows` are in the order
 * to show them.
 * @typedef {{
 *   a: ComparedSide,
 *   b: ComparedSide,
 *   systems: string[]|null,
 *   counts: Record<Group, number>,
 *   rows: Row[],
 * }} Comparison
 */

/**
 * @typedef {{
 *   id: string,
 *   name: string,
 *   comment: string,
 *   at: string,
 *   source: 'live'|'archive',
 *   saved_at: string,
 *   saved_by: string,
 *   by_agent: boolean,
 *   missing_count: number,
 *   reference: boolean,
 *   unusable: null,
 * }} UsableSummary
 */

/**
 * One line of the list of saved states. When `unusable` states why the state
 * cannot be read, only `id` and `reference` are certain.
 * @typedef {UsableSummary | ({
 *   id: string,
 *   reference: boolean,
 *   unusable: string,
 * } & { [K in Exclude<keyof UsableSummary, 'id'|'reference'|'unusable'>]: UsableSummary[K]|null })} Summary
 */

/** @typedef {{ available: true, reason: null } | { available: false, reason: string }} Availability */

/**
 * What this login can do here; `archive` is about past moments.
 * @typedef {Availability & {
 *   channel_count: number,
 *   systems: string[],
 *   archive: Availability,
 *   reference: Summary|null,
 * }} Status
 */

const SERVICE_SILENT = 'The machine-state service does not answer.';
const TERMINAL_SILENT = 'The web terminal does not answer.';
const LOGIN_ENDED = 'The login has ended. Reload the page to sign in.';
const UNREADABLE = "The machine-state service's answer cannot be read.";
const NEEDS_TERMINAL = 'Machine states need the web terminal.';

/**
 * The sentence of a refusal. The application answers JSON with a `detail`, the
 * web terminal plain text, and the server in front of it a page of HTML.
 * @param {Response} resp
 * @param {string} text - its body.
 * @returns {string}
 */
function refusalText(resp, text) {
  if ((resp.headers.get('content-type') ?? '').includes('text/html')) {
    return resp.status === 401 ? LOGIN_ENDED : TERMINAL_SILENT;
  }
  try {
    const detail = JSON.parse(text)?.detail;
    if (typeof detail === 'string' && detail) return detail;
  } catch {
    // Plain text: the web terminal's own answer.
  }
  if (resp.status === 502) return SERVICE_SILENT;
  return text || `HTTP ${resp.status}`;
}

/**
 * Send one request to the application.
 * @param {string} rest - the route, without a leading slash.
 * @param {RequestInit} opts
 * @returns {Promise<{ status: number, text: string }>}
 */
async function send(rest, opts) {
  const url = panelUrl('machine-state', rest);
  if (!url) throw new ApiError(0, NEEDS_TERMINAL);
  /** @type {Response} */
  let resp;
  /** @type {string} */
  let text;
  try {
    resp = await fetch(url, { credentials: 'same-origin', redirect: 'manual', ...opts });
    if (resp.type === 'opaqueredirect') throw new ApiError(401, LOGIN_ENDED);
    text = await resp.text();
  } catch (err) {
    if (err instanceof ApiError || opts.signal?.aborted) throw err;
    throw new ApiError(0, TERMINAL_SILENT);
  }
  if (!resp.ok) throw new ApiError(resp.status, refusalText(resp, text));
  return { status: resp.status, text };
}

/**
 * Send one request and read its JSON answer.
 * @param {string} rest
 * @param {RequestInit} opts
 * @returns {Promise<any>}
 */
async function ask(rest, opts) {
  const { status, text } = await send(rest, opts);
  try {
    return JSON.parse(text);
  } catch {
    throw new ApiError(status, UNREADABLE);
  }
}

/**
 * @param {unknown} body
 * @returns {RequestInit}
 */
function post(body) {
  return {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  };
}

/**
 * Whether machine states are available to this login, and the list's size and systems.
 * @param {AbortSignal} [signal]
 * @returns {Promise<Status>}
 */
export function fetchStatus(signal) {
  return ask('api/status', { signal });
}

/**
 * The saved states, newest first.
 * @param {AbortSignal} [signal]
 * @returns {Promise<Summary[]>}
 */
export function fetchStates(signal) {
  return ask('api/states', { signal });
}

/**
 * Two moments compared, over the chosen systems or, without any, the whole list.
 * @param {{ a: Side, b: Side, systems?: string[] }} request
 * @param {AbortSignal} [signal]
 * @returns {Promise<Comparison>}
 */
export function fetchComparison({ a, b, systems = [] }, signal) {
  const params = new URLSearchParams({ a, b });
  for (const system of systems) params.append('system', system);
  return ask(`api/compare?${params}`, { signal });
}

/**
 * Save the values of the whole list: of now, or of the past time `at`.
 * @param {{ name: string, comment: string, at?: string }} request
 * @returns {Promise<Summary>}
 */
export function saveState({ name, comment, at }) {
  return ask('api/states', post({ name, comment, at }));
}

/**
 * Mark a saved state as the reference.
 * @param {string} id
 * @returns {Promise<void>}
 */
export async function markReference(id) {
  await send('api/reference', post({ id }));
}

/**
 * Take the reference mark from a saved state. Refused when another one has it by then.
 * @param {string} id
 * @returns {Promise<void>}
 */
export async function unmarkReference(id) {
  await send('api/reference', post({ id, marked: false }));
}

/**
 * Delete a saved state.
 * @param {string} id
 * @returns {Promise<void>}
 */
export async function deleteState(id) {
  await send('api/delete', post({ id }));
}
