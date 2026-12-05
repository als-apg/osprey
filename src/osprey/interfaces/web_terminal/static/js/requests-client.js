// @ts-check
/* OSPREY Web Terminal — Requests client (transport)
 *
 * Everything the Requests dialog sends, reads and decides, with no DOM: the list
 * answer, one request, and the writes (reply, decision, live, withdraw, seen)
 * under `/api/terminal/requests`; the kind, origin and sentence vocabulary;
 * and which actions the caller may take. The dialog owns the DOM and receives
 * plain result objects.
 *
 * Two properties are load-bearing:
 *
 *   1. NOTHING THROWS. Every call resolves with a {@link RequestsResult}: the
 *      parsed body on success, or the status and the server's structured
 *      `detail` (`reason`, and for a lost decision the standing `request`) on
 *      failure. A body that is not JSON (a proxy's HTML error page) is read as
 *      text and never handed to `res.json()`.
 *   2. THE SERVER DECIDES. Standing (`caller_is_receiver`) and the caller's
 *      login come from the list answer; this module derives neither.
 *
 * All I/O arrives through `deps.fetch`, so tests drive this without a server.
 */

import { facilityDayStart, facilityWallClock } from '/design-system/js/facility-time.js';
import { withPrefix } from './api.js';

/** The request routes' prefix. */
export const REQUESTS_PATH = '/api/terminal/requests';

/** The 409 reason of a decision that lost to an earlier one. */
export const ALREADY_ANSWERED = 'already_answered';

/** The 409 reason of an accept or a live refused because a change is prepared. */
export const CHANGE_PREPARED = 'change_prepared';

/**
 * @typedef {object} RequestsFailure
 * @property {false} ok
 * @property {number} status the HTTP status; 0 when no answer arrived
 * @property {string | null} reason the server's `detail.reason`, when it gave one
 * @property {string} message one line for the person
 * @property {Record<string, any> | null} request the standing request a lost decision carries
 */

/**
 * @typedef {{ ok: true, status: number, data: any } | RequestsFailure} RequestsResult
 */

/**
 * @typedef {object} RequestsClient
 * @property {() => Promise<RequestsResult>} list the caller's list answer
 * @property {(id: string) => Promise<RequestsResult>} get one request, with `context`
 * @property {(id: string, text: string) => Promise<RequestsResult>} reply
 * @property {(id: string, outcome: 'accepted' | 'declined', reason: string) => Promise<RequestsResult>} decide
 * @property {(id: string) => Promise<RequestsResult>} live
 * @property {(id: string) => Promise<RequestsResult>} withdraw
 * @property {(id: string, upto: string) => Promise<RequestsResult>} seen
 */

/** @type {Record<string, string>} */
const REASON_LINES = {
  reason_required: 'A decline needs a reason.',
  not_waiting: 'This request is no longer waiting.',
  not_accepted: 'Only an accepted request can be marked live.',
  not_receiver: 'Only a deployment admin can do this.',
  not_sender: 'Only the sender can withdraw this request.',
  notice_not_answered: 'A Notice is not answered. Withdraw it instead.',
  already_answered: 'Already answered.',
  record_unavailable: 'The record cannot be reached. Try again shortly.',
  not_written: 'The record did not take the write. Try again.',
  not_confirmed: 'The record did not show the write in time. Try again to check.',
};

/**
 * Build a client over `deps.fetch` (default: the window's).
 *
 * @param {{ fetch?: typeof fetch }} [deps]
 * @returns {RequestsClient}
 */
export function createRequestsClient(deps = {}) {
  const doFetch = deps.fetch ?? ((input, init) => fetch(input, init));

  /**
   * @param {string} path below {@link REQUESTS_PATH}
   * @param {{ method?: string, json?: any }} [init]
   * @returns {Promise<RequestsResult>}
   */
  async function call(path, init) {
    const answer = await exchange(doFetch, `${REQUESTS_PATH}${path}`, init);
    if (answer.ok) return answer;
    if (answer.status === 0) return failure(0, null, 'The terminal server did not answer.', null);
    return failure(
      answer.status,
      answer.reason,
      lineFor(answer.status, answer.reason, answer.detail),
      answer.request
    );
  }

  /** @param {string} id */
  const at = (id) => `/${encodeURIComponent(id)}`;

  return {
    list: () => call(''),
    get: (id) => call(at(id)),
    reply: (id, text) => call(`${at(id)}/reply`, { method: 'POST', json: { text } }),
    decide: (id, outcome, reason) =>
      call(`${at(id)}/decision`, { method: 'POST', json: { outcome, reason } }),
    live: (id) => call(`${at(id)}/live`, { method: 'POST' }),
    withdraw: (id) => call(`${at(id)}/withdraw`, { method: 'POST' }),
    seen: (id, upto) => call(`${at(id)}/seen`, { method: 'POST', json: { upto } }),
  };
}

/**
 * What one exchange with a request route answered: the parsed body on
 * success; else the status (0 when no answer arrived), the server's
 * `detail`, its `reason` and, for a lost decision, the standing `request`.
 *
 * @typedef {{ ok: true, status: number, data: any }
 *   | { ok: false, status: number, reason: string | null, detail: any, request: Record<string, any> | null }} Exchange
 */

/**
 * One exchange with a request route over `doFetch`. Never throws; a body that
 * is not JSON (a proxy's HTML error page) is read as text and never handed to
 * `res.json()`. The Requests client and the form's filing both send through it.
 *
 * @param {typeof fetch} doFetch
 * @param {string} path the route, before the per-user prefix
 * @param {{ method?: string, json?: any }} [init]
 * @returns {Promise<Exchange>}
 */
export async function exchange(doFetch, path, { method = 'GET', json } = {}) {
  /** @type {RequestInit} */
  const init = { method, cache: 'no-store' };
  if (json !== undefined) {
    init.headers = { 'Content-Type': 'application/json' };
    init.body = JSON.stringify(json);
  }
  let response;
  try {
    response = await doFetch(withPrefix(path), init);
  } catch {
    return { ok: false, status: 0, reason: null, detail: null, request: null };
  }
  let text = '';
  try {
    text = await response.text();
  } catch {
    text = '';
  }
  /** @type {any} */
  let body = null;
  try {
    body = text ? JSON.parse(text) : null;
  } catch {
    body = null;
  }
  if (response.ok) return { ok: true, status: response.status, data: body };
  const detail = body && typeof body === 'object' ? body.detail : null;
  const reason =
    detail && typeof detail === 'object' && typeof detail.reason === 'string'
      ? detail.reason
      : null;
  const request =
    detail && typeof detail === 'object' && detail.request && typeof detail.request === 'object'
      ? detail.request
      : null;
  return { ok: false, status: response.status, reason, detail, request };
}

/**
 * @param {number} status
 * @param {string | null} reason
 * @param {string} message
 * @param {Record<string, any> | null} request
 * @returns {RequestsFailure}
 */
function failure(status, reason, message, request) {
  return { ok: false, status, reason, message, request };
}

/**
 * @param {number} status
 * @param {string | null} reason
 * @param {any} detail
 */
function lineFor(status, reason, detail) {
  if (reason && REASON_LINES[reason]) return REASON_LINES[reason];
  if (reason === CHANGE_PREPARED && detail && typeof detail.detail === 'string' && detail.detail) {
    return sentence(detail.detail);
  }
  if (status === 404) return 'Requests are not available in this terminal.';
  if (status === 503) return REASON_LINES.record_unavailable;
  if (typeof detail === 'string' && detail) return detail;
  return `The request failed (HTTP ${status}).`;
}

/** @param {string} text one line, with a capital first letter and a full stop */
function sentence(text) {
  const line = text.trim();
  const capital = line.charAt(0).toUpperCase() + line.slice(1);
  return /[.!?]$/.test(capital) ? capital : `${capital}.`;
}

/**
 * The login this terminal serves, read from the per-user prefix the app
 * routes every request through (`/…/<login>`); `""` without one. Used only
 * when the list answer does not name the caller.
 *
 * @returns {string}
 */
export function loginFromPrefix() {
  const prefix = (window.__OSPREY_PREFIX__ || '').replace(/\/+$/, '');
  return prefix.slice(prefix.lastIndexOf('/') + 1);
}

// ---------------------------------------------------------------------------
// Vocabulary and the caller's actions
// ---------------------------------------------------------------------------

/** Kind name -> label and icon. */
export const KINDS = /** @type {const} */ ({
  publish: { label: 'Publish', icon: 'share' },
  access: { label: 'Access', icon: 'shield-check' },
  machine_data: { label: 'Machine data', icon: 'database' },
  environment: { label: 'Environment', icon: 'layers' },
  problem: { label: 'Problem', icon: 'triangle-alert' },
  agent: { label: 'Agent', icon: 'agent' },
  notice: { label: 'Notice', icon: 'bell' },
});

/** Origin -> the detail's origin line. */
export const ORIGIN_LINES = /** @type {Record<string, string>} */ ({
  chip: 'Filed from a refused tool call',
  limits: 'Filed from a refused write',
  interface: 'Filed from the terminal',
  turn: 'Filed from an agent answer',
  feedback: 'Filed from Feedback',
  canopy: 'Filed from a CANOPY share',
  form: 'Filed from Requests',
  agent: 'Filed by the agent, approved by the sender',
  scenario: 'Seeded by the scenario',
});

/** What Accept does, per kind; the foot's sentence on a waiting request. */
export const ACCEPT_SAYS = /** @type {Record<string, string>} */ ({
  publish:
    'Accept tells the sender it will be shared. The CANOPY review on the host adds the screen to the library.',
  access: 'Accept tells the sender it will be granted. The roster edit and the rebuild are yours.',
  machine_data:
    'Accept tells the sender it will be added. The data edit and the rebuild are yours.',
  environment:
    'Accept tells the sender it will be added. The profile edit and the rebuild are yours.',
  problem: 'Accept tells the sender the problem is confirmed and being worked on.',
  agent: 'Accept tells the sender the answer is confirmed wrong and being looked at.',
});

export const SAY_LIVE = 'Mark live tells the sender it works now. Use it after the rebuild.';
/** What Mark live tells the sender, per kind; `SAY_LIVE` for the rest. */
export const LIVE_SAYS = /** @type {Record<string, string>} */ ({
  problem: 'Mark live tells the sender the problem is fixed.',
  agent: 'Mark live tells the sender the cause is fixed.',
  publish: 'Mark live tells the sender the screen is in the library. Use it after the rebuild.',
});
export const SAY_ANSWERED = 'Answered. A reply goes to the sender.';
export const SAY_MINE_WAITING = 'Waiting for an answer. Withdraw takes it back.';
export const SAY_MINE_WAITING_CHANGE =
  'Waiting for an answer. Withdraw takes it back and closes the prepared change.';
export const SAY_MINE = 'A reply goes to the deployment admins.';
export const SAY_NOTICE_RECEIVER = 'Withdraw takes this notice down for every login.';
export const SAY_NOTICE = 'Notices come from the deployment admins and go to every login.';
export const SAY_DECLINE_NEEDS_REASON = 'A decline needs a reason. Write it in the reply field.';
export const SAY_DECLINE_CLOSES_CHANGE = 'Decline closes the prepared change with the reason.';

/** The prepared change's next step, per reader. */
export const CHANGE_NEXT_RECEIVER =
  'Merge it, then run osprey build and osprey up -d on the host. The start marks this request live.';
export const CHANGE_NEXT_SENDER = 'A change is prepared for the admins to review.';
export const CHANGE_RETRIED = 'Retried every minute.';
/** What closing the prepared change found, per `change.closed` value. */
export const CHANGE_CLOSED_LINES = /** @type {Record<string, string>} */ ({
  closed: 'The prepared change was closed.',
  was_closed: 'The prepared change was already closed.',
  was_merged: 'The prepared change was already merged.',
});

export const WAITING = 'waiting';
export const ACCEPTED = 'accepted';
export const NOTICE = 'notice';
export const PROBLEM = 'problem';

/**
 * The sentence and the actions the caller may take on `request`: from the
 * list answer's `caller_is_receiver` and the request's sender compared with
 * the caller's login, nothing else. The routes enforce the same rules.
 *
 * @param {Record<string, any>} request
 * @param {{ receiver: boolean, login: string }} caller
 * @returns {{ say: string, actions: string[], reply: boolean }}
 */
export function callerMay(request, caller) {
  const isReceiver = caller.receiver;
  const mine = Boolean(caller.login) && request.sender === caller.login;
  if (request.kind === NOTICE) {
    if (isReceiver && request.state === WAITING) {
      return { say: SAY_NOTICE_RECEIVER, actions: ['withdraw'], reply: false };
    }
    return { say: SAY_NOTICE, actions: [], reply: false };
  }
  if (mine) {
    if (request.state === WAITING) {
      const say = changeOpen(request) ? SAY_MINE_WAITING_CHANGE : SAY_MINE_WAITING;
      return { say, actions: ['reply', 'withdraw'], reply: true };
    }
    return { say: SAY_MINE, actions: ['reply'], reply: true };
  }
  if (!isReceiver) return { say: '', actions: [], reply: false };
  if (changeOpen(request)) {
    // Merging the change answers the request (D35): no Accept, no Mark live.
    const open = changeUrl(request) ? ['open'] : [];
    if (request.state === WAITING) {
      return {
        say: SAY_DECLINE_CLOSES_CHANGE,
        actions: ['reply', 'decline', ...open],
        reply: true,
      };
    }
    if (request.state === ACCEPTED) {
      return { say: SAY_ANSWERED, actions: ['reply', ...open], reply: true };
    }
  }
  if (request.state === WAITING) {
    return {
      say: ACCEPT_SAYS[request.kind] ?? 'Accept tells the sender it will be done.',
      actions: ['reply', 'decline', 'accept'],
      reply: true,
    };
  }
  if (request.state === ACCEPTED) {
    return { say: LIVE_SAYS[request.kind] ?? SAY_LIVE, actions: ['reply', 'live'], reply: true };
  }
  return { say: SAY_ANSWERED, actions: ['reply'], reply: true };
}

/**
 * The request's `change`, or `null` when it has none.
 *
 * @param {Record<string, any>} request
 * @returns {Record<string, any> | null}
 */
export function changeOf(request) {
  const change = request.change;
  return change && typeof change === 'object' ? change : null;
}

/**
 * Whether a pull or merge request is prepared for `request` and not closed.
 *
 * @param {Record<string, any>} request
 */
export function changeOpen(request) {
  const change = changeOf(request);
  return Boolean(change && change.prepared && !change.closed);
}

/**
 * The prepared change's URL when it is an `http(s)` URL; `''` otherwise, so no
 * link is drawn for anything else.
 *
 * @param {Record<string, any>} request
 */
export function changeUrl(request) {
  const change = changeOf(request);
  const url = change && typeof change.prepared === 'string' ? change.prepared.trim() : '';
  if (!url) return '';
  try {
    const { protocol } = new URL(url);
    return protocol === 'http:' || protocol === 'https:' ? url : '';
  } catch {
    return '';
  }
}

/**
 * What the prepared change edits: `max_value of SR:HCM1:SP: 12 → 14`.
 *
 * @param {Record<string, any>} request
 */
export function changeWhat(request) {
  const change = changeOf(request);
  if (!change) return '';
  const field = typeof change.field === 'string' && change.field ? change.field : 'limit';
  const channel =
    typeof request.subject_key === 'string' && request.subject_key
      ? ` of ${request.subject_key}`
      : '';
  return `${field}${channel}: ${factText(change.old)} → ${factText(change.new)}`;
}

const DAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const DAY_MS = 86400000;

/**
 * An instant as the facility clock reads it, or `null` for empty or
 * unparsable input.
 *
 * @typedef {object} FacilityReading
 * @property {number} year
 * @property {number} month 0-based
 * @property {number} day
 * @property {number} weekday 0 is Sunday
 * @property {string} clock `HH:MM`
 * @property {number} dayStart epoch ms the facility day starts at
 *
 * @param {Date | string | null | undefined} value
 * @returns {FacilityReading | null}
 */
function reading(value) {
  if (!value) return null;
  const wall = facilityWallClock(value);
  if (!wall) return null;
  const [year, month, day] = wall.slice(0, 10).split('-').map(Number);
  // 1970-01-01, day 0 of the epoch, was a Thursday.
  const weekday = (Math.floor(Date.UTC(year, month - 1, day) / DAY_MS) + 4) % 7;
  return {
    year,
    month: month - 1,
    day,
    weekday,
    clock: wall.slice(11, 16),
    dayStart: facilityDayStart(value),
  };
}

/**
 * A row's time, on the facility clock: the clock today, the weekday within the
 * last six days, else day and month (and the year when it is not this year's).
 *
 * @param {string | null | undefined} iso
 * @param {Date} now
 */
export function when(iso, now) {
  const d = reading(iso);
  const today = reading(now);
  if (!d || !today) return '';
  const days = Math.round((today.dayStart - d.dayStart) / DAY_MS);
  if (days === 0) return d.clock;
  if (days > 0 && days < 7) return DAYS[d.weekday];
  const date = `${d.day} ${MONTHS[d.month]}`;
  return d.year === today.year ? date : `${date} ${d.year}`;
}

/**
 * A thread line's time: the clock, after the day when it is not today.
 *
 * @param {string | null | undefined} iso
 * @param {Date} now
 */
export function stamp(iso, now) {
  const d = reading(iso);
  const today = reading(now);
  if (!d || !today) return '';
  return d.dayStart === today.dayStart ? d.clock : `${when(iso, now)} ${d.clock}`;
}

/**
 * A fact's name as a reader sees it: `attempted_value` reads `Attempted value`;
 * a name already written for people is kept.
 *
 * @param {string} name
 */
export function factLabel(name) {
  const text = String(name).replace(/_/g, ' ').trim();
  return text ? text.charAt(0).toUpperCase() + text.slice(1) : text;
}

/** A fact's value as text: an object as its JSON, nothing as the empty string.
 * @param {any} value */
export function factText(value) {
  if (value === null || value === undefined) return '';
  if (typeof value === 'object') return JSON.stringify(value);
  return String(value);
}

/** The detail with nothing selected: a receiver's, and a person's. */
export const EMPTY_DETAIL = {
  icon: 'clipboard-list',
  message: 'Select a request to read it. Nothing is answered without a selected request.',
};
export const EMPTY_DETAIL_PERSON = {
  icon: 'clipboard-list',
  message: 'Select a request, or file a new one.',
};

/** Each foot action's button label. */
export const ACTION_LABELS = /** @type {Record<string, string>} */ ({
  reply: 'Reply',
  accept: 'Accept',
  decline: 'Decline',
  live: 'Mark live',
  withdraw: 'Withdraw',
  open: 'Open',
});
/** The foot actions drawn as the primary button. */
export const PRIMARY_ACTIONS = new Set(['accept', 'live', 'open']);

/** @param {string} kind */
export function kindLabel(kind) {
  return /** @type {Record<string, {label: string}>} */ (KINDS)[kind]?.label ?? String(kind ?? '');
}

/** @param {string} kind */
export function kindIcon(kind) {
  return /** @type {Record<string, {icon: string}>} */ (KINDS)[kind]?.icon ?? 'clipboard-list';
}
