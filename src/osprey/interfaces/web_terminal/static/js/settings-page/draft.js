// @ts-check
/* OSPREY Web Terminal — Settings page: this login's proposed changes
 *
 * The one client of the tray's lines. It reads them from
 * GET /api/settings-changes/draft, stages one line through
 * POST /api/settings-changes/draft-line and drops one through
 * DELETE /api/settings-changes/draft/<id>, keeping the lines by the handle of
 * the row they change. A line comes back from the server with its marks; the
 * page never works a mark out itself. Every write the server takes is
 * broadcast as a `settings_changes` frame on the page's event stream, and the
 * lines are read again on each one, so a line staged by the assistant or in
 * another window shows here too. Subscribers hear every change of the lines
 * or of a staging error.
 *
 * Beside the lines it holds the small pieces every detail's controls share:
 * whether a row offers a control, the value a row shows while a line is
 * staged, the row's "proposed" note with the served marks, why a row offers
 * no control, and the native on/off switch. Their words are the served
 * settings-changes copy (`changes.copy` of GET /api/settings), apart from
 * the few control labels in CONTROL_WORDS that the page draws itself.
 */

import { apiRequest, createEventSource, fetchJSON, pageEventsUrl, withPrefix } from '../api.js';
import { el } from '/design-system/js/dom.js';

/** The prefix of every settings-changes route. */
export const BASE = '/api/settings-changes';

/**
 * A write (a POST unless `method` names another verb) that keeps the whole
 * answer, refusals included: a refusal's body can carry more than its
 * sentence (the marks a moved line has now).
 * @param {string} url
 * @param {any} [json]
 * @param {{ method?: string }} [options]
 * @returns {Promise<{ ok: boolean, status: number, body: any }>}
 */
export async function postAnswer(url, json, { method = 'POST' } = {}) {
  /** @type {RequestInit} */
  const init = { method };
  if (json !== undefined) {
    init.headers = { 'Content-Type': 'application/json' };
    init.body = JSON.stringify(json);
  }
  const response = await fetch(withPrefix(url), init);
  /** @type {any} */
  let body = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  return { ok: response.ok, status: response.status, body };
}

/**
 * A write that never reached an answer, in the shape of one that was refused.
 * @param {unknown} err
 * @returns {{ ok: false, status: number, body: { detail: string } }}
 */
export function unanswered(err) {
  return { ok: false, status: 0, body: { detail: String(err) } };
}

/**
 * The server's sentence in a refusal's body, else `fallback`.
 * @template T
 * @param {any} body
 * @param {T} fallback
 * @returns {string | T}
 */
export function sentenceOf(body, fallback) {
  const detail = body?.detail;
  return typeof detail === 'string' && detail ? detail : fallback;
}

/**
 * Fill `labels` with the label of every row this login may propose, by
 * handle, then call `then`; a failed read leaves `labels` as it was.
 * @param {Map<string, string>} labels
 * @param {() => void} then
 */
export function loadRowLabels(labels, then) {
  void fetchJSON(`${BASE}/draftable`)
    .then((data) => {
      for (const row of Array.isArray(data?.rows) ? data.rows : []) {
        if (typeof row?.handle === 'string' && typeof row?.label === 'string') {
          labels.set(row.handle, row.label);
        }
      }
      then();
    })
    .catch(() => {});
}

/**
 * A line's value as the page prints it.
 * @param {any} value
 * @returns {string}
 */
export function valueWord(value) {
  if (value === null || value === undefined) return '—';
  if (typeof value === 'object') return JSON.stringify(value);
  return String(value);
}

/** The event frame the server broadcasts after every write to a tray. */
export const REFRESH_FRAME = 'settings_changes';

/**
 * Control labels the page draws itself; every other word is served.
 */
export const CONTROL_WORDS = Object.freeze({
  cancel: 'Cancel',
  remove: 'Remove from table',
  writes: 'Writes',
  allowed: 'allowed',
  refused: 'refused',
  was: 'was',
  step_removed: 'max step removed',
  removed: 'removed',
  off_every_login: 'Off for every login',
  this_login_only: 'this login only',
  library: 'From the OSPREY library',
});

/**
 * One staged line as the server returns it.
 * @typedef {{
 *   id: string,
 *   handle: string,
 *   old: any,
 *   new: any,
 *   marks: string[],
 *   reason: string,
 *   drafted_by: string,
 *   state?: string,
 *   scope?: string,
 *   file_kind?: string,
 *   source_fact?: any,
 *   send_verdict?: any,
 *   old_word?: string | null,
 *   new_word?: string | null,
 *   diff?: import('./diff.js').TextDiff | null,
 *   label?: string | null,
 *   readers?: import('./diff.js').LineReader[] | null,
 *   section?: string | null,
 *   reach?: string | null,
 *   unknown?: string | null,
 * }} DraftLine
 */

/**
 * A row's `change` object, as the detail payloads serve it.
 * @typedef {{
 *   handle: string,
 *   type: string | null,
 *   values: any[],
 *   current: any,
 *   takes_effect?: string,
 *   direction?: any,
 *   strict?: boolean,
 *   acts_outside?: boolean,
 *   may_propose?: boolean,
 *   assistant_may_draft?: boolean,
 *   who_can_change?: string,
 *   person_file?: boolean,
 *   person_file_reason?: string,
 * }} RowChange
 */

/**
 * The settings-changes words the controls print.
 * @typedef {{
 *   tray: { proposed: string, add: string },
 *   marks: Record<string, string>,
 *   [key: string]: any,
 * }} ChangeCopy
 */

/**
 * What GET /api/settings says of proposing changes from this login.
 * @typedef {{
 *   admin: boolean,
 *   can_stage: boolean,
 *   no_tray: string | null,
 *   can_send?: boolean,
 *   no_admin?: string | null,
 *   copy: ChangeCopy,
 *   [key: string]: any,
 * }} ChangesOverview
 */

/**
 * What a detail's controls read and call: the overview's `changes`, the
 * staged line and the last staging error of a row, and the stage action.
 * @typedef {{
 *   changes: ChangesOverview | null,
 *   line: (handle: string) => DraftLine | null,
 *   error: (handle: string) => string | null,
 *   stage: (handle: string, value: any) => void,
 * }} Staging
 */

/** @type {Map<string, DraftLine>} */
const lines = new Map();
/** @type {Map<string, string>} */
const errors = new Map();
/**
 * The value this page last staged for a row, kept while its line stands: a
 * text line comes back from the server as a diff, without its new text.
 * @type {Map<string, any>}
 */
const stagedValues = new Map();
/** @type {Set<() => void>} */
const subscribers = new Set();
/** @type {{ stop: () => void } | null} */
let events = null;
/** @type {Promise<DraftLine[]> | null} */
let reading = null;
/**
 * Whether the tray changed after the read in flight was sent: its answer may
 * predate the change, so it is read again before anything is shown.
 */
let readAgain = false;
let loaded = false;

function notify() {
  for (const fn of [...subscribers]) fn();
}

/** @param {DraftLine[]} list */
function replaceLines(list) {
  lines.clear();
  for (const line of list) lines.set(line.handle, line);
  for (const handle of [...stagedValues.keys()]) {
    if (!lines.has(handle)) stagedValues.delete(handle);
  }
  loaded = true;
}

/** The staged lines, in the order the server keeps them. @returns {DraftLine[]} */
export function draftLines() {
  return [...lines.values()];
}

/** @param {string} handle @returns {DraftLine | null} */
export function draftLine(handle) {
  return lines.get(handle) ?? null;
}

/**
 * The value a row's staged line sets: the line's own new value, else, for a
 * line served without one (a text line), the value this page staged.
 * @param {string} handle
 * @returns {any}  undefined when no line is staged or its value is not known
 */
export function stagedValue(handle) {
  const line = lines.get(handle);
  if (!line) return undefined;
  if (line.new !== null && line.new !== undefined) return line.new;
  return stagedValues.get(handle);
}

/** The last refusal staging or removing `handle` met, until it is staged again. @param {string} handle */
export function stageError(handle) {
  return errors.get(handle) ?? null;
}

/**
 * Read the lines from the server and tell every subscriber. One read is in
 * flight at a time; a call during it, or a line staged or removed during it,
 * reads again once it is answered, and only the last answer is shown.
 * @returns {Promise<DraftLine[]>}
 */
export function loadDraft() {
  if (reading) {
    readAgain = true;
    return reading;
  }
  reading = (async () => {
    /** @type {any} */
    let data;
    do {
      readAgain = false;
      data = await fetchJSON(`${BASE}/draft`);
    } while (readAgain);
    replaceLines(Array.isArray(data?.lines) ? data.lines : []);
    notify();
    return draftLines();
  })().finally(() => {
    reading = null;
    readAgain = false;
  });
  return reading;
}

/** A line changed on the server: a read already in flight may not show it. */
function changedDuringRead() {
  if (reading) readAgain = true;
}

/**
 * Read the lines once; later calls reuse them until the next refresh frame.
 * @returns {Promise<DraftLine[]>}
 */
export function ensureDraft() {
  return loaded ? Promise.resolve(draftLines()) : loadDraft();
}

/**
 * The line staging `value` shows until the server answers: the row's line
 * with its new value, dropped when the value is back at the line's base.
 * @param {string} handle
 * @param {any} value
 * @param {string} reason
 * @param {DraftLine | undefined} before
 * @returns {DraftLine | null}
 */
function provisionalLine(handle, value, reason, before) {
  if (!before) {
    return { id: handle, handle, old: null, new: value, marks: [], reason, drafted_by: 'person' };
  }
  if (Object.is(before.old, value)) return null;
  return { ...before, new: value, reason: reason || before.reason };
}

/**
 * Stage `value` for the row `handle`. The page shows the value at once; the
 * server then judges it, works out its marks and keeps one line per row, and
 * its line replaces the provisional one. A value equal to the row's base
 * drops the line. A refusal puts the row back as it was, is kept as the
 * row's error (the server's sentence) and thrown.
 * @param {string} handle
 * @param {any} value
 * @param {string} [reason]
 * @returns {Promise<DraftLine | null>}  the staged line, null when none is left
 */
export async function stageLine(handle, value, reason = '') {
  const before = lines.get(handle);
  const provisional = provisionalLine(handle, value, reason, before);
  if (provisional) lines.set(handle, provisional);
  else lines.delete(handle);
  errors.delete(handle);
  notify();
  /** @type {{ line: DraftLine | null, removed: boolean }} */
  let answer;
  try {
    answer = await apiRequest(`${BASE}/draft-line`, {
      json: { handle, new: value, reason },
      errorPrefix: 'Not added',
    });
  } catch (err) {
    if (before) lines.set(handle, before);
    else lines.delete(handle);
    errors.set(handle, err instanceof Error ? err.message : String(err));
    notify();
    throw err;
  }
  changedDuringRead();
  if (answer?.line) {
    lines.set(handle, answer.line);
    stagedValues.set(handle, value);
  } else {
    lines.delete(handle);
    stagedValues.delete(handle);
  }
  notify();
  return answer?.line ?? null;
}

/**
 * Drop one line from the tray. A refusal is kept as the row's error (the
 * server's sentence) and thrown; the line stays.
 * @param {string} lineId
 * @returns {Promise<void>}
 */
export async function removeLine(lineId) {
  const handles = [...lines].filter(([, line]) => line.id === lineId).map(([handle]) => handle);
  try {
    await apiRequest(`${BASE}/draft/${encodeURIComponent(lineId)}`, {
      method: 'DELETE',
      errorPrefix: 'Not removed',
    });
  } catch (err) {
    for (const handle of handles)
      errors.set(handle, err instanceof Error ? err.message : String(err));
    notify();
    throw err;
  }
  changedDuringRead();
  for (const handle of handles) {
    lines.delete(handle);
    stagedValues.delete(handle);
    errors.delete(handle);
  }
  notify();
}

/** @param {any} data */
function isRefreshFrame(data) {
  return Boolean(data) && typeof data === 'object' && data.type === REFRESH_FRAME;
}

/**
 * Hear every change of the lines. The first subscriber opens the page's
 * event stream; the last one to stop closes it.
 * @param {() => void} fn
 * @returns {() => void}  stop
 */
export function subscribeDraft(fn) {
  subscribers.add(fn);
  if (!events) {
    events = createEventSource(pageEventsUrl(), {
      onMessage: (data) => {
        if (isRefreshFrame(data)) void loadDraft().catch(() => {});
      },
    });
  }
  return () => {
    subscribers.delete(fn);
    if (!subscribers.size && events) {
      events.stop();
      events = null;
    }
  };
}

/** Forget every line and subscriber: the page closed, or a test. */
export function resetDraft() {
  lines.clear();
  errors.clear();
  stagedValues.clear();
  subscribers.clear();
  events?.stop();
  events = null;
  reading = null;
  readAgain = false;
  loaded = false;
}

/**
 * The overview's `changes`, when GET /api/settings served one.
 * @param {any} overview
 * @returns {ChangesOverview | null}
 */
export function changesOf(overview) {
  const changes = overview?.changes;
  return changes && typeof changes === 'object' ? /** @type {ChangesOverview} */ (changes) : null;
}

/** Controls that read nothing and stage nothing: values only. @type {Staging} */
export const NO_STAGING = Object.freeze({
  changes: null,
  line: () => null,
  error: () => null,
  stage: () => {},
});

/**
 * The staging a detail draws with: this module's lines and stage action.
 * @param {ChangesOverview | null} changes
 * @returns {Staging}
 */
export function liveStaging(changes) {
  return {
    changes,
    line: draftLine,
    error: stageError,
    stage: (handle, value) => void stageLine(handle, value).catch(() => {}),
  };
}

/**
 * Keep a detail current while it is open: read the lines when the login can
 * stage, and call `redraw` on each change until `body` leaves the page.
 * @param {HTMLElement} body
 * @param {ChangesOverview | null} changes
 * @param {() => void} redraw
 */
export function followDraft(body, changes, redraw) {
  if (!changes?.can_stage) return;
  const stop = subscribeDraft(() => {
    if (!body.isConnected) {
      stop();
      return;
    }
    redraw();
  });
  void ensureDraft().catch(() => {});
}

/**
 * Whether a row offers its control: the login can stage and may propose it.
 * @param {Staging} staging
 * @param {RowChange | null | undefined} change
 * @returns {change is RowChange}
 */
export function offersControl(staging, change) {
  return Boolean(staging.changes?.can_stage && change && change.may_propose === true);
}

/**
 * The value a row shows: the staged line's, else the row's own.
 * @param {Staging} staging
 * @param {RowChange} change
 */
export function shownValue(staging, change) {
  const line = staging.line(change.handle);
  return line ? line.new : change.current;
}

/**
 * The row's note once a line is staged: "proposed" and the served marks.
 * @param {Staging} staging
 * @param {RowChange | null | undefined} change
 * @returns {HTMLElement | null}
 */
export function proposedNote(staging, change) {
  const copy = staging.changes?.copy;
  const line = change ? staging.line(change.handle) : null;
  if (!line || !copy) return null;
  const note = el('span', 'proposed');
  note.appendChild(textSpan(copy.tray.proposed, 'sec warn'));
  for (const mark of line.marks ?? []) {
    const word = copy.marks?.[mark];
    if (word) note.appendChild(textSpan(word, `mark mark-${mark}`));
  }
  return note;
}

/**
 * Why a row offers no control, for a login that can stage: the reason the
 * login cannot keep choices of its own, else who can change it.
 * @param {Staging} staging
 * @param {RowChange | null | undefined} change
 * @returns {HTMLElement | null}
 */
export function refusalNote(staging, change) {
  if (!staging.changes?.can_stage || !change || change.may_propose === true) return null;
  const text =
    change.person_file === false && change.person_file_reason
      ? change.person_file_reason
      : change.who_can_change;
  return text ? textSpan(text, 'sec who-can-change') : null;
}

/**
 * The row's last staging refusal, in amber.
 * @param {Staging} staging
 * @param {RowChange | null | undefined} change
 * @returns {HTMLElement | null}
 */
export function errorNote(staging, change) {
  const message = change ? staging.error(change.handle) : null;
  return message ? textSpan(message, 'line warn stage-error', 'div') : null;
}

/**
 * The detail's one line when this login has no tray.
 * @param {Staging} staging
 * @returns {HTMLElement | null}
 */
export function noTrayLine(staging) {
  const changes = staging.changes;
  if (!changes || changes.can_stage || !changes.no_tray) return null;
  return textSpan(changes.no_tray, 'line sec warn no-tray', 'div');
}

/**
 * A native on/off switch that stages its new state.
 * @param {Staging} staging
 * @param {RowChange} change
 * @param {string} label  the accessible name
 * @returns {HTMLElement}
 */
export function switchControl(staging, change, label) {
  const wrap = /** @type {HTMLLabelElement} */ (el('label', 'toggle-switch'));
  const input = /** @type {HTMLInputElement} */ (el('input'));
  input.type = 'checkbox';
  input.checked = shownValue(staging, change) === true;
  input.setAttribute('aria-label', label);
  input.addEventListener('change', () => staging.stage(change.handle, input.checked));
  wrap.append(input, el('span', 'toggle-slider'));
  if (staging.line(change.handle)) wrap.classList.add('is-proposed');
  return wrap;
}

/**
 * A native dropdown over the row's values that stages the one picked.
 * @param {Staging} staging
 * @param {RowChange} change
 * @param {string} label  the accessible name
 * @param {(value: any) => string} word  how a value reads
 * @returns {HTMLSelectElement}
 */
export function selectControl(staging, change, label, word) {
  const select = /** @type {HTMLSelectElement} */ (el('select', 'osprey-field-input'));
  select.setAttribute('aria-label', label);
  const shown = shownValue(staging, change);
  const values = [...change.values];
  if (shown !== null && shown !== undefined && !values.includes(shown)) values.unshift(shown);
  for (const value of values) {
    const option = /** @type {HTMLOptionElement} */ (el('option'));
    option.value = String(value);
    option.textContent = word(value);
    select.appendChild(option);
  }
  // Selected once every option is in, so the shown value wins over the option
  // a DOM selects on insertion.
  const at = values.indexOf(shown);
  if (at >= 0) select.selectedIndex = at;
  select.addEventListener('change', () => {
    const picked = values.find((value) => String(value) === select.value);
    staging.stage(change.handle, picked);
  });
  if (staging.line(change.handle)) select.classList.add('is-proposed');
  return select;
}

/**
 * "Add to proposed changes".
 * @param {Staging} staging
 * @returns {HTMLButtonElement}
 */
export function addButton(staging) {
  const button = /** @type {HTMLButtonElement} */ (
    el('button', 'osprey-btn sm primary add-change')
  );
  button.type = 'button';
  button.textContent = staging.changes?.copy.tray.add ?? '';
  return button;
}

/**
 * @param {string} text
 * @param {string} className
 * @param {string} [tag]
 */
function textSpan(text, className, tag = 'span') {
  const node = el(tag, className);
  node.textContent = text;
  return node;
}
