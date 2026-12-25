// @ts-check
/* OSPREY Web Terminal — what waits on the V2 authorization server.
 *
 * A program that writes through the V2 write broker asks that server for an
 * authorization. A person gives it on the server's own page, never here: this
 * module shows the requests, and Review and allow opens the page in a window of
 * its own that has no handle on this one. The one thing it can do itself is
 * stop all writes, which only ends permissions.
 *
 * The state is the server's, read from `/api/terminal/write-watch` on every
 * open of the page's event stream and on every {@link WRITE_WATCH_FRAME}. While
 * the server or the stream is down there is none, and the section says so.
 */

import { formatFacilityTime } from '/design-system/js/facility-time.js';
import { createLatestRequest } from '/design-system/js/latest-request.js';
import { showToast } from '/design-system/js/toast.js';
import { createEventSource, pageEventsUrl } from './api.js';
import { targetRequest } from './control-target-chip.js';
import { counted } from './write-request-card.js';

/** @typedef {{low: number, high: number} | string[]} Allowed  a range, or the texts */
/** @typedef {{id: string, channels: Record<string, Allowed>, writes: number|null,
 *   period_s: number, asked_by: string, purpose: string}} WatchedRequest */
/** @typedef {{id: string, channels: Record<string, Allowed>, writes: number|null,
 *   until: string, asked_by: string, purpose: string, approved_by: string}} Authorization */
/** @typedef {{request: string, answer: Authorization | {by: string}}} Answered */
/** @typedef {{page: string, waiting: WatchedRequest[], answered: Answered[],
 *   in_force: Authorization[] | {reason: string}}} WriteState */
/** @typedef {{login: string, page: string|null, state: WriteState|null,
 *   problem: string|null}} WriteWatch */

export const WRITE_WATCH_API = '/api/terminal/write-watch';
/** The server's word that the state changed. */
export const WRITE_WATCH_FRAME = 'write_watch';
export const NO_STREAM_SENTENCE = 'OSPREY does not answer';
/** A line names this many channels; the authorization server's page shows all. */
const CHANNELS_SHOWN = 4;
const NOTICE_MS = 8000;

/** @type {WriteWatch|null} */
let watch = null;
/** @type {string|null} why the last stop may not have taken */
let stopProblem = null;
let stopping = false;
/** @type {Map<string, WatchedRequest>} every request seen waiting, for wording its answer */
const seen = new Map();
/** @type {Set<() => void>} */
const listeners = new Set();
const reads = createLatestRequest();
/** @type {{stop: () => void}|null} */
let stream = null;

/** Start following. The popover that shows it does this, once per page. */
export function initWriteWatch() {
  stream ??= createEventSource(pageEventsUrl(), {
    onOpen: () => void read(),
    onMessage: (frame) => {
      if (/** @type {any} */ (frame)?.type === WRITE_WATCH_FRAME) void read();
    },
    onError: () => {
      reads.cancel();
      lost(NO_STREAM_SENTENCE);
    },
  });
}

/** Stop following and forget everything. */
export function teardownWriteWatch() {
  stream?.stop();
  stream = null;
  reads.cancel();
  watch = null;
  stopProblem = null;
  stopping = false;
  seen.clear();
}

/**
 * Call *fn* after every change of what this module shows.
 * @param {() => void} fn
 * @returns {() => void} stops the calls
 */
export function subscribeWriteWatch(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

function changed() {
  for (const fn of listeners) fn();
}

/** What was known is not the present state any more. @param {string} problem */
function lost(problem) {
  if (!watch?.state) return;
  watch = { ...watch, state: null, problem };
  changed();
}

async function read() {
  const mine = reads.begin();
  /** @type {WriteWatch} */
  let answer;
  try {
    answer = await targetRequest(WRITE_WATCH_API);
  } catch (err) {
    if (mine.isCurrent()) lost(err instanceof Error ? err.message : String(err));
    return;
  }
  if (!mine.isCurrent()) return;
  const first = watch === null;
  watch = answer;
  if (answer.state) notice(answer.login, answer.state, first);
  changed();
}

/**
 * Tell this login about its own requests: one that is new, and one that was
 * answered. What waited already when the page opened is only counted.
 * @param {string} login
 * @param {WriteState} state
 * @param {boolean} first
 */
function notice(login, state, first) {
  for (const request of state.waiting) {
    if (!seen.has(request.id) && !first && request.asked_by === login) {
      say(`A program of yours asks to write: ${request.purpose}`, 'info');
    }
    seen.set(request.id, request);
  }
  const waiting = new Set(state.waiting.map((request) => request.id));
  for (const [id, request] of seen) {
    if (waiting.has(id)) continue;
    const said = state.answered.find((each) => each.request === id)?.answer;
    if (said && request.asked_by === login) {
      if ('by' in said) say(`Declined by ${said.by}: ${request.purpose}`, 'warning');
      else say(`Allowed by ${said.approved_by}: ${request.purpose}`, 'success');
    }
    seen.delete(id);
  }
}

/** @param {string} message @param {import('/design-system/js/toast.js').ToastKind} kind */
function say(message, kind) {
  showToast(message, { kind, timeout: NOTICE_MS });
}

/** @returns {WatchedRequest[]} what waits, this login's own first */
export function watchedWaiting() {
  const login = watch?.login;
  const waiting = watch?.state?.waiting ?? [];
  return [
    ...waiting.filter((request) => request.asked_by === login),
    ...waiting.filter((request) => request.asked_by !== login),
  ];
}

/* ---- words ---- */

/** @param {number} seconds @returns {string} `45 s`, `10 min`, `1 h 30 min` */
export function periodText(seconds) {
  const parts = [
    [Math.floor(seconds / 3600), 'h'],
    [Math.floor((seconds % 3600) / 60), 'min'],
    [seconds % 60, 's'],
  ];
  return parts
    .filter(([n]) => n)
    .map(([n, unit]) => `${n} ${unit}`)
    .join(' ');
}

/** @param {Record<string, Allowed>} channels @returns {string} */
export function channelsText(channels) {
  const all = Object.entries(channels);
  const shown = all
    .slice(0, CHANNELS_SHOWN)
    .map(([name, allowed]) =>
      Array.isArray(allowed)
        ? `${name} ${allowed.join(' or ')}`
        : `${name} ${allowed.low} to ${allowed.high}`
    );
  if (all.length > shown.length) shown.push(`${all.length - shown.length} more`);
  return shown.join(', ');
}

/** @param {{channels: Record<string, Allowed>, writes: number|null}} asked @returns {string} */
function scopeText({ channels, writes }) {
  const what = counted(Object.keys(channels).length, 'channel');
  return writes === null ? what : `${what}, ${counted(writes, 'write')}`;
}

/* ---- the section ---- */

/** @param {string} tag @param {string} cls @param {string} [text] */
function el(tag, cls, text) {
  const node = document.createElement(tag);
  node.className = cls;
  if (text != null) node.textContent = text;
  return node;
}

/** @param {string} cls @param {string} text @param {() => void} onClick */
function button(cls, text, onClick) {
  const node = /** @type {HTMLButtonElement} */ (el('button', `${cls} osprey-btn`, text));
  node.type = 'button';
  node.addEventListener('click', (event) => {
    event.stopPropagation();
    onClick();
  });
  return node;
}

/** @param {string} main @param {string} purpose @param {Record<string, Allowed>} channels */
function line(main, purpose, channels) {
  const node = el('span', 'wa-what');
  node.append(
    el('span', 'wa-what-main', main),
    el('span', 'wa-what-sub', purpose),
    el('span', 'wa-what-sub ww-channels', channelsText(channels))
  );
  return node;
}

/**
 * The server's page in a small window of its own, address bar and all. Neither
 * page can reach the other.
 * @param {string} url
 */
function openPage(url) {
  window.open(url, '_blank', 'noopener,popup,width=760,height=820');
}

async function stopAll() {
  stopping = true;
  stopProblem = null;
  changed();
  try {
    await targetRequest(`${WRITE_WATCH_API}/stop`, { method: 'POST' });
    say('All writes are stopped.', 'success');
  } catch (err) {
    stopProblem = `Writes may NOT be stopped: ${err instanceof Error ? err.message : String(err)}`;
    say(stopProblem, 'error');
  }
  stopping = false;
  changed();
}

/**
 * The popover's section, or `null` when there is nothing to say.
 * @returns {HTMLElement|null}
 */
export function writeWatchSection() {
  if (!watch) return null;
  const { page, state, problem } = watch;
  const waiting = watchedWaiting();
  const held = state?.in_force ?? [];
  const running = Array.isArray(held) ? held : [];
  const unknown = problem ?? (Array.isArray(held) ? null : held.reason);
  if (!waiting.length && !running.length && !unknown && !stopProblem) return null;

  const section = el('div', 'ww-section');
  section.append(el('div', 'osprey-popover-title', 'Write authorizations'));
  for (const request of waiting) {
    const row = el('div', 'wa-request');
    // The popover keeps focus on the same control of the same row across a repaint.
    row.dataset.target = request.id;
    row.append(
      line(
        `${request.asked_by} asks for ${scopeText(request)}, for ${periodText(request.period_s)}`,
        request.purpose,
        request.channels
      ),
      button('ww-review', 'Review and allow', () => openPage(`${page}/requests/${request.id}`))
    );
    section.append(row);
  }
  for (const each of running) {
    const until = formatFacilityTime(each.until, {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    });
    const row = el('div', 'wa-held');
    row.dataset.authorization = each.id;
    row.append(
      line(
        `${each.asked_by} may write ${scopeText(each)} until ${until}, allowed by ${each.approved_by}`,
        each.purpose,
        each.channels
      )
    );
    section.append(row);
  }
  if (unknown) {
    const what = problem
      ? 'The write requests are not known'
      : 'The authorizations in force are not known';
    section.append(el('div', 'ww-problem', `${what}: ${unknown}`));
  }
  if (stopProblem) section.append(el('div', 'ww-problem', stopProblem));
  const foot = el('div', 'ctc-foot ww-foot');
  const stop = button('ww-stop', stopping ? 'Stopping…' : 'Stop all writes', () => void stopAll());
  stop.disabled = stopping;
  foot.append(stop);
  if (page && (unknown || stopProblem)) {
    foot.append(button('ww-page', 'Open the server page', () => openPage(page)));
  }
  foot.append(el('span', 'ctc-foot-note', "Ends everybody's authorizations"));
  section.append(foot);
  return section;
}
