// @ts-check
/* OSPREY Web Terminal — the Requests row (boot)
 *
 * The sidebar foot's Requests row and its count badge, and the one place the
 * browser learns whether Requests are available to the person behind this
 * terminal (D11). app.js calls `initRequests()` once at boot.
 *
 * The row ships hidden in index.html. A page the server stamped
 * `html[data-requests="off"]` (Requests off in the render, or no record
 * configured) keeps it hidden and reads nothing. Otherwise this module polls
 * `GET /api/terminal/requests/count` at the status cadence and:
 *
 *   - shows the row while the read answers, with the count on its badge;
 *   - hides it on a 404 (Requests are off, or no person is behind the login);
 *   - leaves it as it was on a 503 or a failed read (the record is out; the
 *     row a person was using does not vanish under them).
 *
 * `requestsAvailable()` is the availability read every other module asks
 * before it offers a request; it says no until a read has answered.
 *
 * THE RULE THAT MUST SURVIVE EVERY FUTURE EDIT: the row's click handler opens
 * the dialog synchronously. No `await` sits before `openRequestsDialog()`, so
 * the click's user activation and focus move reach the dialog intact.
 */

import { withPrefix } from './api.js';
import { REQUESTS_PATH } from './requests-client.js';
import { openRequestsDialog } from './requests-dialog.js';

/** The count read (D11): `{count, newest}` from the server's memory. */
export const COUNT_PATH = `${REQUESTS_PATH}/count`;

/**
 * The status cadence: the control-target chip's idle poll. Inside the 10 s a
 * change made in another terminal has to show within.
 */
export const COUNT_POLL_MS = 5000;

/** Id of the Requests row in index.html. */
export const REQUESTS_ROW_ID = 'panel-requests-btn';

/** Id of the row's count badge. */
export const REQUESTS_BADGE_ID = 'panel-requests-badge';

/**
 * @typedef {object} RequestsState
 * @property {boolean} available a count read answered, and the last answer was not 404
 * @property {number} count the last count read (0 before the first)
 * @property {{ kind: string, cause: string } | null} newest the newest counted item
 */

/** @type {RequestsState} */
let state = { available: false, count: 0, newest: null };

/** @type {Set<(state: RequestsState) => void>} */
const listeners = new Set();

/** @type {import('./requests-dialog.js').RequestsDialog | null} */
let dialog = null;

/** @type {(() => void) | null} */
let stopPolling = null;

/** @type {(() => Promise<void>) | null} */
let refreshNow = null;

/**
 * Whether Requests are available to this person (D11). False until a count
 * read has answered, and after a 404.
 *
 * @returns {boolean}
 */
export function requestsAvailable() {
  return state.available;
}

/** @returns {RequestsState} the last state, a copy */
export function requestsState() {
  return { ...state };
}

/**
 * Be told whenever the availability or the count changes.
 *
 * @param {(state: RequestsState) => void} listener
 * @returns {() => void} unsubscribe
 */
export function onRequestsChange(listener) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** Whether the Requests dialog is open (the palette's shortcut arbitration). */
export function isRequestsDialogOpen() {
  return dialog !== null && dialog.api.isOpen();
}

/**
 * Open the Requests dialog, or bring the open one to the request asked for.
 * Synchronous: callers run it inside a click turn.
 *
 * @param {import('./requests-dialog.js').RequestsDialogOptions} [options]
 * @returns {import('./requests-dialog.js').RequestsDialog}
 */
export function openRequests(options = {}) {
  if (dialog !== null && dialog.api.isOpen()) {
    if (options.select) dialog.api.select(options.select);
    return dialog;
  }
  const onClose = options.onClose;
  dialog = openRequestsDialog({
    ...options,
    onClose: () => {
      dialog = null;
      // Opening requests marks them seen; show the count that leaves now.
      if (refreshNow) void refreshNow();
      if (onClose) onClose();
    },
  });
  return dialog;
}

/**
 * @param {RequestsState} next
 */
function setState(next) {
  const changed =
    next.available !== state.available ||
    next.count !== state.count ||
    JSON.stringify(next.newest) !== JSON.stringify(state.newest);
  state = next;
  paintRow();
  if (!changed) return;
  for (const listener of [...listeners]) {
    try {
      listener({ ...state });
    } catch (err) {
      console.error('A Requests listener failed:', err);
    }
  }
}

/** Draw the row and its badge from the state. A page without the row no-ops. */
function paintRow() {
  const row = document.getElementById(REQUESTS_ROW_ID);
  if (!(row instanceof HTMLElement)) return;
  row.hidden = !state.available;
  const badge = document.getElementById(REQUESTS_BADGE_ID);
  const n = state.count;
  if (badge instanceof HTMLElement) {
    badge.hidden = n === 0;
    badge.textContent = n === 0 ? '' : String(n);
  }
  // A receiver counts open threads (cause `waiting`); a sender, closes and
  // replies not yet read; everyone, unread Notices.
  const what = state.newest && state.newest.cause === 'waiting' ? 'open' : 'new';
  const detail =
    n === 0 ? 'Requests to and from the people who run this deployment' : `${n} ${what}`;
  row.setAttribute('aria-label', n === 0 ? 'Requests' : `Requests, ${n} ${what}`);
  row.dataset.tipDetail = detail;
  row.dataset.waiting = String(n > 0);
}

/**
 * Read the count once and apply the answer.
 *
 * @param {typeof fetch} fetchImpl
 * @returns {Promise<void>}
 */
async function readCount(fetchImpl) {
  /** @type {Response} */
  let res;
  try {
    res = await fetchImpl(withPrefix(COUNT_PATH), { headers: { Accept: 'application/json' } });
  } catch {
    return; // no answer: keep what the row shows
  }
  if (res.status === 404) {
    setState({ available: false, count: 0, newest: null });
    return;
  }
  if (!res.ok) return; // 503 and the rest: the record is out, the row stays
  let body;
  try {
    body = await res.json();
  } catch {
    return;
  }
  const count = Number.isInteger(body?.count) && body.count > 0 ? body.count : 0;
  const newest =
    body?.newest && typeof body.newest === 'object'
      ? { kind: String(body.newest.kind ?? ''), cause: String(body.newest.cause ?? '') }
      : null;
  setState({ available: true, count, newest });
}

/**
 * @typedef {object} RequestsBootOptions
 * @property {typeof fetch} [fetch] the transport (default: the window's)
 * @property {number} [pollMs] the poll interval (default: {@link COUNT_POLL_MS})
 */

/**
 * Wire the Requests row and start the count poll. Returns synchronously with
 * the click handler already attached; the first read starts at once.
 *
 * @param {RequestsBootOptions} [options]
 * @returns {{ stop: () => void, refresh: () => Promise<void> }}
 */
export function initRequests(options = {}) {
  stopRequests();
  if (document.documentElement.dataset.requests === 'off') {
    // The server says Requests are not here (`html[data-requests="off"]`):
    // the row stays hidden and nothing is read.
    paintRow();
    return { stop: stopRequests, refresh: () => Promise.resolve() };
  }
  const fetchImpl = options.fetch ?? ((input, init) => fetch(input, init));
  const pollMs = options.pollMs ?? COUNT_POLL_MS;

  const row = document.getElementById(REQUESTS_ROW_ID);
  /** @param {Event} event */
  const onClick = (event) => {
    event.preventDefault();
    openRequests({ opener: row instanceof HTMLElement ? row : null });
  };
  row?.addEventListener('click', onClick);
  paintRow();

  /** @type {Promise<void> | null} */
  let inFlight = null;
  const refresh = () => {
    if (inFlight === null) {
      inFlight = readCount(fetchImpl).finally(() => {
        inFlight = null;
      });
    }
    return inFlight;
  };
  const timer = setInterval(() => void refresh(), pollMs);
  void refresh();

  refreshNow = refresh;
  stopPolling = () => {
    clearInterval(timer);
    row?.removeEventListener('click', onClick);
  };
  return { stop: stopRequests, refresh };
}

/** Stop the poll and forget the state (tests, re-inits). */
export function stopRequests() {
  if (stopPolling) stopPolling();
  stopPolling = null;
  refreshNow = null;
  if (dialog !== null && dialog.api.isOpen()) dialog.close();
  dialog = null;
  state = { available: false, count: 0, newest: null };
}
