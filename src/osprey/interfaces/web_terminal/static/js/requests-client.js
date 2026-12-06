// @ts-check
/* OSPREY Web Terminal — Requests client (transport)
 *
 * Everything the Requests dialog sends, reads and decides, with no DOM: the list
 * answer, one request, its attached session and its tracker duplicates, and the
 * writes (reply, close, withdraw, seen, draft, issue) under
 * `/api/terminal/requests`; the kind, origin, cause and sentence vocabulary;
 * and which actions the caller may take. The dialog owns the DOM and receives
 * plain result objects.
 *
 * A request is a thread with two states, open and closed. A closed thread is
 * read-only and says in one line how it closed.
 *
 * Two properties are load-bearing:
 *
 *   1. NOTHING THROWS. Every call resolves with a {@link RequestsResult}: the
 *      parsed body on success, or the status and the server's structured
 *      `detail` (`reason`, and for a lost close the standing `request`) on
 *      failure. A body that is not JSON (a proxy's HTML error page) is read as
 *      text and never handed to `res.json()`.
 *   2. THE SERVER DECIDES. Standing (`caller_is_receiver`), whether a tracker
 *      is configured (`tracker_configured`), and each request's `checkable`,
 *      `stale`, `issue` and `posted` come from the server; this module derives
 *      none of them, it only reads them.
 *
 * All I/O arrives through `deps.fetch`, so tests drive this without a server.
 */

import { facilityDayStart, facilityWallClock } from '/design-system/js/facility-time.js';
import { withPrefix } from './api.js';

/** The request routes' prefix. */
export const REQUESTS_PATH = '/api/terminal/requests';

/** The 409 reason of a close or an issue that lost to an earlier answer. */
export const ALREADY_ANSWERED = 'already_answered';

/**
 * @typedef {object} RequestsFailure
 * @property {false} ok
 * @property {number} status the HTTP status; 0 when no answer arrived
 * @property {string | null} reason the server's `detail.reason`, when it gave one
 * @property {string} message one line for the person
 * @property {Record<string, any> | null} request the standing request a lost close carries
 */

/**
 * @typedef {{ ok: true, status: number, data: any } | RequestsFailure} RequestsResult
 */

/**
 * A receiver's confirmed tracker draft: only this is ever posted.
 *
 * @typedef {object} IssueDraft
 * @property {string} title
 * @property {string} body
 * @property {string[]} labels
 */

/**
 * @typedef {object} RequestsClient
 * @property {() => Promise<RequestsResult>} list the caller's list answer
 * @property {(id: string) => Promise<RequestsResult>} get one request
 * @property {(id: string) => Promise<RequestsResult>} session the attached session, `{turns, truncated, steps}`
 * @property {(id: string) => Promise<RequestsResult>} duplicates tracker items like it, `{duplicates}`
 * @property {(id: string, text: string) => Promise<RequestsResult>} reply
 * @property {(id: string, cause: 'declined' | 'closed', text: string) => Promise<RequestsResult>} close
 *   decline with a reason (a checkable thread) or close with a note (any other)
 * @property {(id: string) => Promise<RequestsResult>} withdraw
 * @property {(id: string, upto: string) => Promise<RequestsResult>} seen
 * @property {(id: string, note?: string, options?: { signal?: AbortSignal }) => Promise<RequestsResult>} draft
 *   the agent's proposed issue, `{title, body, labels, duplicate_of}`; writes nothing
 * @property {(id: string, issue: IssueDraft) => Promise<RequestsResult>} issue confirm a draft
 */

/**
 * One line per refusal reason the request routes give. A reason with no line
 * here falls back to the server's own detail.
 *
 * @type {Readonly<Record<string, string>>}
 */
export const REASON_LINES = Object.freeze({
  reason_required: 'A decline needs a reason.',
  note_required: 'A close needs a note.',
  closed: 'This request is closed.',
  already_answered: 'Someone else answered first.',
  checkable: 'A start or the host review checks this request. Decline it with a reason.',
  not_checkable: 'Nothing checks this request. Close it with a note.',
  not_receiver: 'Only a deployment admin can do this.',
  not_sender: 'Only the sender can withdraw this request.',
  already_writes: 'This login already writes.',
  notice_not_answered: 'A Notice takes no answer. Withdraw it instead.',
  no_tracker: 'No tracker is configured.',
  has_issue: 'This request already has an issue.',
  title_required: 'An issue needs a title.',
  model_failed: 'The model did not answer. Nothing was posted.',
  unparsable: 'The model answered with no usable draft. Nothing was posted.',
  timeout: 'No draft within 2 minutes. Nothing was posted.',
  session_required: 'No session to attach.',
  invalid_session: 'This session cannot be attached.',
  session_not_yours: 'No session of yours under this key.',
  notice_attaches_none: 'A Notice attaches no session.',
  unknown_origin: 'The terminal named an unknown origin.',
  record_unavailable: 'The record cannot be reached. Try again shortly.',
  not_written: 'The record did not take the write. Try again.',
  not_confirmed: 'The record did not show the write in time. Try again to check.',
});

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
   * @param {{ method?: string, json?: any, signal?: AbortSignal }} [init]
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
    session: (id) => call(`${at(id)}/session`),
    duplicates: (id) => call(`${at(id)}/duplicates`),
    reply: (id, text) => call(`${at(id)}/reply`, { method: 'POST', json: { text } }),
    close: (id, cause, text) => call(`${at(id)}/close`, { method: 'POST', json: { cause, text } }),
    withdraw: (id) => call(`${at(id)}/withdraw`, { method: 'POST' }),
    seen: (id, upto) => call(`${at(id)}/seen`, { method: 'POST', json: { upto } }),
    draft: (id, note = '', options = {}) => {
      const text = note.trim();
      return call(`${at(id)}/draft`, {
        method: 'POST',
        json: text ? { note: text } : {},
        signal: options.signal,
      });
    },
    issue: (id, { title, body, labels }) =>
      call(`${at(id)}/issue`, { method: 'POST', json: { title, body, labels } }),
  };
}

/**
 * What one exchange with a request route answered: the parsed body on
 * success; else the status (0 when no answer arrived), the server's
 * `detail`, its `reason` and, for a lost close, the standing `request`.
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
 * @param {{ method?: string, json?: any, signal?: AbortSignal }} [init]
 * @returns {Promise<Exchange>}
 */
export async function exchange(doFetch, path, { method = 'GET', json, signal } = {}) {
  /** @type {RequestInit} */
  const init = { method, cache: 'no-store' };
  if (json !== undefined) {
    init.headers = { 'Content-Type': 'application/json' };
    init.body = JSON.stringify(json);
  }
  if (signal) init.signal = signal;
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
 * The one line a failure shows: the reason's own line; else the server's
 * detail; else what the status says.
 *
 * @param {number} status
 * @param {string | null} reason
 * @param {any} detail
 */
function lineFor(status, reason, detail) {
  if (reason && Object.hasOwn(REASON_LINES, reason)) return REASON_LINES[reason];
  if (detail && typeof detail === 'object' && typeof detail.detail === 'string' && detail.detail) {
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
// Vocabulary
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

export const OPEN = 'open';
export const CLOSED = 'closed';
export const NOTICE = 'notice';
export const PROBLEM = 'problem';
export const MACHINE_DATA = 'machine_data';
export const ACCESS = 'access';

/** How a thread is checked: by a start, by the CANOPY host review. */
export const CHECK_START = 'start';
export const CHECK_CANOPY = 'canopy';

// --- The attached session (D22: the form and the dialog say the same) ------

/** The filing form's switch label. */
export const ATTACH_LABEL = 'Attach this session (recommended)';
/** What attaching grants; under the switch, and under the dialog's session. */
export const ATTACH_SAYS = 'Admins can read this session up to now.';
/** The form's line when there is no session to attach. */
export const ATTACH_NONE = 'No session yet.';
/** The dialog's label over an attached session. */
export const ATTACHED_LABEL = 'Attached session';
/** What the attached session is, in the dialog: the same grant, read after filing. */
export const ATTACHED_SAYS = 'Admins can read this session up to the filing.';
/** The dialog's line for a thread filed without a session. */
export const NOT_ATTACHED = 'No session attached.';
/** The attached session's summary: nobody answers in it from the dialog. */
export const READ_ONLY = 'read-only';

// --- What closes an open thread (D12) ---------------------------------------

export const SAY_NOTHING_CLOSES = 'Nothing closes this on its own.';
export const SAY_RECEIVER_CLOSES = 'A receiver closes it with a note.';
/** What a start checks on a Machine data thread. */
export const START_CLOSES_LIMIT = 'A start closes this when the limits admit the asked value.';
export const START_CLOSES_ANY = 'A start closes this when the built deployment allows it.';

/**
 * What a start checks on a start-checked thread, in the thread's own words.
 *
 * @param {Record<string, any>} request
 */
export function startCloses(request) {
  if (request.kind === 'machine_data') return START_CLOSES_LIMIT;
  if (request.kind === 'access') {
    const login = typeof request.sender === 'string' ? request.sender : '';
    return login ? `A start closes this when login ${login} may write.` : START_CLOSES_ANY;
  }
  return START_CLOSES_ANY;
}
/** Which start it is; the receiver's next step. */
export const START_HOW =
  'The start is osprey up -d --build, or osprey requests answered after a build.';
export const CANOPY_CLOSES = 'The CANOPY review on the host closes this: accept or reject.';
/** A start-checkable thread whose check can no longer fire (D7). */
export const STALE_SAYS = 'A start no longer checks this';

// --- What the caller's actions do -------------------------------------------

/** The foot's line after Decline or Close request is clicked with the field empty. */
export const SAY_DECLINE = 'Decline needs a reason.';
export const SAY_CLOSE = 'Close request needs a note.';
export const SAY_MINE_OPEN = 'Withdraw takes it back.';
export const SAY_MINE_OPEN_CHANGE = 'Withdraw also closes the prepared change.';
export const SAY_CLOSED = 'Closed threads take no reply. File a new request instead.';
export const SAY_NOTICE_RECEIVER = 'Withdraw takes this notice down for every login.';
export const SAY_NOTICE = 'Notices come from the deployment admins and go to every login.';

/** The prepared change's next step, per reader. */
export const CHANGE_NEXT_RECEIVER =
  'Merge it, then run osprey up -d --build on the host. The start closes this request.';
export const CHANGE_NEXT_SENDER = 'A change is prepared for the admins to review.';
export const CHANGE_RETRIED = 'Retried every minute.';
/** A prepared change of a thread that closed before the record service closed the change. */
export const CHANGE_ENDED =
  'Ends with the request. The record service closes it within a minute if it is still open.';
/** Beside the change's link, for a reader who is not a receiver. */
export const CHANGE_NEEDS_ACCESS = 'Needs access to the limits repository.';

/** Who a close or message written on the host reads as. */
export const HOST_AUTHOR = 'the host';
/** The causes only the host observes: a start and the CANOPY review, never a person. */
export const OBSERVED_CAUSES = new Set(['lifted', 'library_added', 'library_rejected']);
/** What closing the prepared change found, per `change.closed` value. */
export const CHANGE_CLOSED_LINES = /** @type {Record<string, string>} */ ({
  closed: 'The prepared change was closed.',
  was_closed: 'The prepared change was already closed.',
  was_merged: 'The prepared change was already merged.',
});

// ---------------------------------------------------------------------------
// The caller's actions
// ---------------------------------------------------------------------------

/**
 * Who reads the request: the list answer's `caller_is_receiver` and
 * `tracker_configured`, and the caller's login.
 *
 * @typedef {object} Caller
 * @property {boolean} receiver
 * @property {string} login
 * @property {boolean} [tracker_configured] the list answer's field; absent reads false
 */

/**
 * @typedef {object} CallerMay
 * @property {string[]} lines what closes the thread and what the actions do, one fact per line
 * @property {string[]} actions the foot's actions, in order
 * @property {boolean} reply whether the reply field is drawn
 */

/**
 * Whether the request has a live tracker issue: its newest `issue` has no
 * permanent posting failure. The JS mirror of the server's `has_live_issue`.
 *
 * @param {Record<string, any>} request
 */
export function hasLiveIssue(request) {
  const issue = request.issue;
  if (!issue || typeof issue !== 'object') return false;
  const posted = request.posted;
  return !(posted && typeof posted === 'object' && posted.permanent === true);
}

/**
 * How the thread is checked, as the server says: `start`, `canopy`, or `null`
 * when nothing checks it or its check can no longer fire (`stale`).
 *
 * @param {Record<string, any>} request
 * @returns {'start' | 'canopy' | null}
 */
export function checkedBy(request) {
  if (request.stale) return null;
  return request.checkable === CHECK_START || request.checkable === CHECK_CANOPY
    ? request.checkable
    : null;
}

/**
 * The lines that say what closes an open thread.
 *
 * @param {Record<string, any>} request
 * @param {boolean} receiver whether the reader is a receiver (gets the start's how)
 * @returns {string[]}
 */
export function closesLines(request, receiver) {
  if (request.stale) {
    return [`${STALE_SAYS}: ${String(request.stale)}.`, SAY_RECEIVER_CLOSES];
  }
  const check = checkedBy(request);
  if (check === CHECK_START) {
    const what = startCloses(request);
    return receiver ? [what, START_HOW] : [what];
  }
  if (check === CHECK_CANOPY) return [CANOPY_CLOSES];
  return [SAY_NOTHING_CLOSES, SAY_RECEIVER_CLOSES];
}

/**
 * The lines and the actions the caller may take on `request`, from the
 * server's fields (`state`, `checkable`, `stale`, `issue`, `posted`, `change`)
 * and the list answer's standing and tracker, nothing else. The routes enforce
 * the same rules.
 *
 *   - A closed thread is read-only: no action, no reply. Its thread says how
 *     it closed; the foot says only that it takes no reply. A closed Notice
 *     has no thread, so its foot keeps the cause line.
 *   - A Notice takes no reply, decline or close; a receiver withdraws it.
 *   - The sender replies and withdraws while open.
 *   - A receiver replies, and declines a checked thread or closes any other;
 *     Draft is offered while open with a tracker configured and no live issue.
 *
 * @param {Record<string, any>} request
 * @param {Caller} caller
 * @param {Date} [now]
 * @returns {CallerMay}
 */
export function callerMay(request, caller, now = new Date()) {
  const isReceiver = caller.receiver;
  const mine = Boolean(caller.login) && request.sender === caller.login;
  const open = request.state === OPEN;
  if (request.kind === NOTICE) {
    if (!open) return { lines: [causeLine(request, now)], actions: [], reply: false };
    if (isReceiver) return { lines: [SAY_NOTICE_RECEIVER], actions: ['withdraw'], reply: false };
    return { lines: [SAY_NOTICE], actions: [], reply: false };
  }
  if (!open) return { lines: mine || isReceiver ? [SAY_CLOSED] : [], actions: [], reply: false };
  if (mine) {
    const lines = [...closesLines(request, false), SAY_MINE_OPEN];
    if (changeOpen(request)) lines.push(SAY_MINE_OPEN_CHANGE);
    return { lines, actions: ['reply', 'withdraw'], reply: true };
  }
  if (!isReceiver) return { lines: [], actions: [], reply: false };
  const checked = checkedBy(request) !== null;
  const actions = ['reply', checked ? 'decline' : 'close'];
  // What Decline or Close request needs is said by the field's placeholder,
  // and by the foot only after a click with the field empty.
  const lines = closesLines(request, true);
  if (caller.tracker_configured === true && !hasLiveIssue(request)) actions.push('draft');
  if (changeOpen(request) && changeUrl(request)) actions.push('open');
  return { lines, actions, reply: true };
}

// ---------------------------------------------------------------------------
// How a thread closed, and its issue
// ---------------------------------------------------------------------------

/**
 * A closed thread's one line: how it closed and who or what closed it.
 *
 * @param {Record<string, any>} request
 * @param {Date} [now] the clock an expiry date is read against
 * @returns {string}
 */
export function causeLine(request, now = new Date()) {
  const who = closerName(request);
  const text = typeof request.text === 'string' ? request.text.trim() : '';
  const by = who ? ` by ${who}` : '';
  const tail = text ? `: ${text}` : '';
  switch (request.cause) {
    case 'lifted':
      return `Lifted by a start${tail}`;
    case 'library_added':
      return 'Added to the library in the host review';
    case 'library_rejected':
      return `Rejected in the host review${tail}`;
    case 'declined':
      return `Declined${by}${tail}`;
    case 'closed':
      return `Closed${by}${tail}`;
    case 'withdrawn':
      return `Withdrawn${by}`;
    case 'expired': {
      const date = when(request.closed_at, now);
      return date ? `Ended ${date}` : 'Ended';
    }
    default:
      return `Closed${by}`;
  }
}

/**
 * Who closed the thread as a reader sees it: `the host` for a close written on
 * the host, the closer's login otherwise; `''` when nobody did (an expiry).
 *
 * @param {Record<string, any>} request
 */
export function closerName(request) {
  const who = typeof request.closed_by === 'string' ? request.closed_by : '';
  if (!who) return '';
  return request.closed_via === 'host' ? HOST_AUTHOR : who;
}

/**
 * Whether the close is a person's answer (a decline, close or withdrawal,
 * from a terminal or the host) rather than what a start or the CANOPY review
 * observed, or an expiry.
 *
 * @param {Record<string, any>} request
 */
export function closedByAnswer(request) {
  return Boolean(closerName(request)) && !OBSERVED_CAUSES.has(request.cause);
}

/**
 * A closed thread's close as the thread draws it: one entry, said once. A
 * person's decline or close with its reason or note is one message headed by
 * who and the verb ("Declined by carol"). What a start or the CANOPY review
 * observed, a withdrawal and an expiry are one event line, carrying any
 * reason after a dot.
 *
 * @param {Record<string, any>} request
 * @param {string} mine the caller's login
 * @param {Date} [now]
 * @returns {{ line: string | null, message: { by: string, text: string, own: boolean } | null }}
 */
export function closeEntry(request, mine, now = new Date()) {
  const said = typeof request.close_text === 'string' ? request.close_text.trim() : '';
  const line = causeLine({ ...request, text: '' }, now);
  if (!said) return { line, message: null };
  if (!closedByAnswer(request)) return { line: `${line} · ${said}`, message: null };
  const own = request.closed_via !== 'host' && request.closed_by === mine;
  return { line: null, message: { by: line, text: said, own } };
}

/**
 * A thread message's author as a reader sees it: `the host` for one written on
 * the host, the author's login otherwise.
 *
 * @param {{ author?: any, via?: any }} message
 */
export function authorName(message) {
  if (message.via === 'host') return HOST_AUTHOR;
  return typeof message.author === 'string' ? message.author : '';
}

/**
 * The thread's issue line, or `''` with none: posted with its link; refused by
 * the tracker (`posted{error, permanent}`); not yet posted, retried; or waiting
 * for the record service's next pass.
 *
 * @param {Record<string, any>} request
 * @param {Date} [now]
 * @returns {string}
 */
export function issueLine(request, now = new Date()) {
  const issue = request.issue;
  if (!issue || typeof issue !== 'object') return '';
  const posted = request.posted && typeof request.posted === 'object' ? request.posted : null;
  const by = typeof issue.by === 'string' && issue.by ? ` by ${issue.by}` : '';
  if (posted && typeof posted.url === 'string' && posted.url) {
    const at = stamp(issue.at, now);
    return `Issue ${posted.url} · posted${by}${at ? ` ${at}` : ''}`;
  }
  if (posted && posted.error) {
    const error = String(posted.error).trim();
    return posted.permanent === true
      ? `The tracker refused the issue: ${error}`
      : `Issue not posted yet: ${error}. Retried on the next pass.`;
  }
  return `Issue confirmed${by}. Posted on the record service's next pass.`;
}

/**
 * The posted issue's URL when it is an `http(s)` URL; `''` otherwise, so no
 * link is drawn for anything else.
 *
 * @param {Record<string, any>} request
 */
export function issueUrl(request) {
  const posted = request.posted;
  return safeUrl(posted && typeof posted === 'object' ? posted.url : '');
}

/** @param {any} value */
function safeUrl(value) {
  const url = typeof value === 'string' ? value.trim() : '';
  if (!url) return '';
  try {
    const { protocol } = new URL(url);
    return protocol === 'http:' || protocol === 'https:' ? url : '';
  } catch {
    return '';
  }
}

// ---------------------------------------------------------------------------
// The prepared limits change
// ---------------------------------------------------------------------------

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
  const subject = subjectText(request.subject_key);
  const channel = subject ? ` of ${subject}` : '';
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

/** The facts a refused call files with, by the names people read. */
const FACT_LABELS = /** @type {Record<string, string>} */ ({
  channel: 'Channel',
  attempted_value: 'Requested value',
  violation_type: 'Refused because',
  reason: 'Refused because',
  tool: 'Tool',
});

/** The refusal codes those facts hold, as plain words. */
const FACT_VALUES = /** @type {Record<string, Record<string, string>>} */ ({
  violation_type: {
    MIN_EXCEEDED: 'Below the lower limit',
    MAX_EXCEEDED: 'Above the upper limit',
    UNLISTED_CHANNEL: 'Channel not in the limits database',
    READ_ONLY_CHANNEL: 'Channel read-only in the limits database',
  },
  reason: {
    readonly_run: 'Deployment runs read-only',
    tier_never: 'Write tier of the login allows no writes',
    owner_unknown: 'Write tier of the login not known',
  },
});

/** Subject keys that are codes, as plain words; any other key is a channel or a name. */
const SUBJECTS = /** @type {Record<string, string>} */ ({ write_access: 'Write access' });

/**
 * A fact's name as a reader sees it: a known fact by its plain label
 * (`attempted_value` reads `Requested value`), any other name with its
 * underscores as spaces; a name already written for people is kept.
 *
 * @param {string} name
 */
export function factLabel(name) {
  if (Object.hasOwn(FACT_LABELS, name)) return FACT_LABELS[name];
  const text = String(name).replace(/_/g, ' ').trim();
  return text ? text.charAt(0).toUpperCase() + text.slice(1) : text;
}

/**
 * A fact's value as a reader sees it: a known refusal code in plain words,
 * anything else as {@link factText}.
 *
 * @param {string} name
 * @param {any} value
 */
export function factValue(name, value) {
  const codes = Object.hasOwn(FACT_VALUES, name) ? FACT_VALUES[name] : null;
  if (codes && typeof value === 'string' && Object.hasOwn(codes, value)) return codes[value];
  return factText(value);
}

/**
 * A request's subject as a reader sees it: `write_access` reads `Write access`;
 * a channel or any other key as it is.
 *
 * @param {any} key
 */
export function subjectText(key) {
  if (typeof key !== 'string') return '';
  return Object.hasOwn(SUBJECTS, key) ? SUBJECTS[key] : key;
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
  decline: 'Decline',
  close: 'Close request',
  withdraw: 'Withdraw',
  draft: 'Draft with agent',
  open: 'Open',
});
/** The foot actions drawn as the primary button. */
export const PRIMARY_ACTIONS = new Set(['draft', 'open']);

/** @param {string} kind */
export function kindLabel(kind) {
  return /** @type {Record<string, {label: string}>} */ (KINDS)[kind]?.label ?? String(kind ?? '');
}

/** @param {string} kind */
export function kindIcon(kind) {
  return /** @type {Record<string, {icon: string}>} */ (KINDS)[kind]?.icon ?? 'clipboard-list';
}
