// @ts-check
/* OSPREY Web Terminal — the filing form of the Requests dialog.
 *
 * One form for every place a request is filed: the dialog's New request and
 * New notice, and every origin (a refused tool call, a refused write, the
 * terminal's own sentences, an agent turn). It is drawn in the dialog's detail
 * pane: kind, title, text, and "Sent with the request" listing the origin's
 * facts and, when the list answer names one, the tracker that gets a copy.
 *
 * Load-bearing properties, each easy to undo by accident:
 *
 *   1. TYPED TEXT SURVIVES A FAILED SEND. Every keystroke lands in the form's
 *      state; a failure redraws from that state with the error in the foot.
 *   2. ONE CLIENT TOKEN PER FORM. The token is made when the form opens and
 *      every retry sends it again, so a send that landed after the server gave
 *      up waiting is answered with that request instead of a second filing
 *      (D8).
 *   3. THE SERVER ATTACHES THE SENDER. The form sends kind, title, text,
 *      origin, facts, subject key, turn key and the token; never a login.
 *   4. A PROBLEM IS A FEEDBACK SUBMISSION. The Problem kind offers what the
 *      Feedback form offered (the text and, when the person ticks it, the
 *      session context and scrollback) and is sent through the Feedback
 *      route (`POST /api/feedback`, Local channel). That route writes the one
 *      `feedback` entry that is both the submission `osprey feedback list`
 *      shows and the Problem request receivers read; it is never mirrored.
 *
 * Origins call {@link openRequestForm}; the dialog draws the form through
 * {@link renderRequestForm} and sends it through {@link fileRequest} (or its
 * client's `file`, when it has one).
 */

import { icon as buildIcon } from '/design-system/js/icons.js';

import { READERS_LINE, sendFeedback } from './feedback-client.js';
import {
  NOTICE,
  PROBLEM,
  REQUESTS_PATH,
  exchange,
  factLabel,
  factText,
  kindIcon,
  kindLabel,
} from './requests-client.js';
import { activeRequestsDialog, openRequestsDialog } from './requests-dialog.js';

/**
 * @typedef {import('./requests-client.js').RequestsResult} RequestsResult
 * @typedef {import('/design-system/js/list-detail-dialog.js').ListDetailParts} ListDetailParts
 */

/**
 * What an origin hands the form. Every member is optional; the dialog's New
 * request opens it with none.
 *
 * @typedef {object} RequestPrefill
 * @property {string} [kind] a kind name (`KINDS`); `notice` opens the New notice form
 * @property {string} [title]
 * @property {string} [text]
 * @property {string} [origin] where it is filed from (default `form`)
 * @property {Record<string, any>} [facts] what the origin supplies, shown before sending
 * @property {string | null} [subject_key] the subject a duplicate is judged by
 * @property {string | null} [turn_key] an Agent request's turn; the server attaches the turn
 * @property {string[]} [attached] lines naming what else the server attaches
 */

/**
 * @typedef {object} FormState
 * @property {'request' | 'notice'} mode
 * @property {string} kind
 * @property {boolean} kindFixed the kind is the origin's and offers no choice
 * @property {string} title
 * @property {string} text
 * @property {string} origin
 * @property {Record<string, any>} facts
 * @property {string | null} subject_key
 * @property {string | null} turn_key
 * @property {string[]} attached
 * @property {boolean} contextOn a Problem attaches the session context
 * @property {string} token the client token every send of this form carries
 * @property {boolean} busy a send is in flight
 * @property {string | null} error the last failed send's line
 */

/** The kinds the New request form offers, in the mockup's order. */
export const FORM_KINDS = ['publish', 'access', 'machine_data', 'environment', 'problem'];

/** Each offered kind's one-line hint. */
export const KIND_HINTS = /** @type {Record<string, string>} */ ({
  publish: 'Ship a panel, screen or app to every login',
  access: 'Write tier, a panel for your login, a model',
  machine_data: 'A channel in the limits, a Channel Finder fix',
  environment: 'A Python package, a facility tool, a plan lane',
  problem: 'Something is broken or wrong',
});

/** The kind the New request form starts on. */
export const DEFAULT_KIND = 'access';

export const SAY_GOES_TO_RECEIVERS =
  'Goes to the deployment admins. Your login and what is listed above go with it.';
export const SAY_NO_RECEIVER =
  'Nobody in this deployment can answer requests from a terminal. ' +
  'The request is recorded for the host operator.';
export const SAY_NOTICE_GOES = 'Goes to every login. It closes when withdrawn, or after 30 days.';
export const NOTHING_ATTACHED = 'Nothing else. Your login is attached by the server.';

/** A Problem's foot line: who reads it. */
export const SAY_PROBLEM = READERS_LINE;
/** The Problem's session-context switch. */
export const PROBLEM_CONTEXT_LABEL = 'Session context';
/** What the session context holds, beside the switch. */
export const PROBLEM_CONTEXT_HINT = 'Event log, chat history, terminal scrollback.';
/** Beside the switch when there is no session to attach. */
export const PROBLEM_NO_SESSION = 'No session yet.';
/** What every Problem carries besides the text. */
export const PROBLEM_ALWAYS =
  'Also sent: your login, the OSPREY version, the preset, the app and your browser.';
/** A Problem the server recorded as Feedback but not as a request. */
export const PROBLEM_NOT_A_REQUEST =
  'Recorded on this deployment as feedback, not as a request. Do not send it again.';

/**
 * Where a Problem's session context comes from: the live session id and a
 * scrollback capture. Set once at boot (feedback-boot.js); until then there
 * is no session and nothing to attach.
 *
 * @typedef {object} ProblemContextSource
 * @property {() => string | null} sessionId
 * @property {() => string} scrollback
 */

/** @type {ProblemContextSource} */
let problemSource = { sessionId: () => null, scrollback: () => '' };

/**
 * Hand the form the session id and scrollback a Problem attaches.
 *
 * @param {Partial<ProblemContextSource>} source
 * @returns {void}
 */
export function setProblemContextSource(source) {
  problemSource = {
    sessionId: source.sessionId ?? (() => null),
    scrollback: source.scrollback ?? (() => ''),
  };
}

/** @returns {string | null} the live session id, or null */
function liveSession() {
  try {
    const id = problemSource.sessionId();
    return typeof id === 'string' && id ? id : null;
  } catch {
    return null;
  }
}

/** Error lines for a failed send, by the server's `detail.reason`. */
const SEND_LINES = /** @type {Record<string, string>} */ ({
  record_unavailable: 'The record cannot be reached. Nothing was sent. Try again shortly.',
  not_written: 'The record did not take the request. Nothing was sent. Try again.',
  not_confirmed:
    'The record did not show the request in time. Send again to check; it is not filed twice.',
  not_receiver: 'Only a deployment admin can post a notice.',
  unknown_kind: 'This kind of request is not known to the server.',
  unknown_origin: 'The server does not accept requests from here.',
  unknown_turn: 'The server cannot find that agent answer.',
  turn_required: 'An agent answer report needs its turn.',
});

/**
 * A fresh client token.
 *
 * @returns {string}
 */
export function newClientToken() {
  const c = /** @type {any} */ (globalThis).crypto;
  if (c && typeof c.randomUUID === 'function') return c.randomUUID();
  return `t-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
}

/**
 * The form's state for `prefill`.
 *
 * @param {RequestPrefill} [prefill]
 * @returns {FormState}
 */
export function formState(prefill = {}) {
  const notice = prefill.kind === NOTICE;
  const kind = notice ? NOTICE : prefill.kind || DEFAULT_KIND;
  const facts = prefill.facts && typeof prefill.facts === 'object' ? { ...prefill.facts } : {};
  return {
    mode: notice ? 'notice' : 'request',
    kind,
    kindFixed: notice || !FORM_KINDS.includes(kind),
    title: String(prefill.title ?? ''),
    text: String(prefill.text ?? ''),
    origin: String(prefill.origin ?? 'form'),
    facts,
    subject_key: prefill.subject_key ?? null,
    turn_key: prefill.turn_key ?? null,
    attached: Array.isArray(prefill.attached) ? prefill.attached.map(String) : [],
    contextOn: false,
    token: newClientToken(),
    busy: false,
    error: null,
  };
}

/**
 * The body `POST /api/terminal/requests` takes for `state`.
 *
 * @param {FormState} state
 * @returns {Record<string, any>}
 */
export function formBody(state) {
  /** @type {Record<string, any>} */
  const body = {
    kind: state.kind,
    title: state.title.trim(),
    text: state.text.trim(),
    origin: state.origin,
    facts: state.facts,
    client_token: state.token,
  };
  if (state.subject_key) body.subject_key = state.subject_key;
  if (state.turn_key) body.turn_key = state.turn_key;
  return body;
}

/**
 * File a request: `POST /api/terminal/requests`. Never throws; resolves with
 * the same result shape as the Requests client (`data` is `{request, duplicate}`).
 *
 * @param {Record<string, any>} body
 * @param {{ fetch?: typeof fetch }} [deps]
 * @returns {Promise<RequestsResult>}
 */
export async function fileRequest(body, deps = {}) {
  const doFetch = deps.fetch ?? ((input, init) => fetch(input, init));
  const answer = await exchange(doFetch, REQUESTS_PATH, { method: 'POST', json: body });
  if (answer.ok) return answer;
  if (answer.status === 0) {
    return sendFailure(0, null, 'The terminal server did not answer. Nothing was sent.');
  }
  return sendFailure(
    answer.status,
    answer.reason,
    sendLine(answer.status, answer.reason, answer.detail)
  );
}

/**
 * What a Problem sends through the Feedback route.
 *
 * @typedef {object} ProblemSend
 * @property {string} text the title, then the text after a blank line
 * @property {boolean} contextOn attach the session context and scrollback
 * @property {string | null} sessionId
 * @property {string} scrollback empty unless `contextOn`
 */

/**
 * The Feedback-route send for a Problem `state`, read at send time: the
 * session context goes only when ticked and a session exists.
 *
 * @param {FormState} state
 * @returns {ProblemSend}
 */
export function problemSend(state) {
  const title = state.title.trim();
  const text = state.text.trim();
  const sessionId = liveSession();
  const contextOn = state.contextOn && sessionId !== null;
  let scrollback = '';
  if (contextOn) {
    try {
      scrollback = String(problemSource.scrollback() ?? '');
    } catch {
      scrollback = '';
    }
  }
  return { text: text ? `${title}\n\n${text}` : title, contextOn, sessionId, scrollback };
}

/**
 * File a Problem through the Feedback route (Local channel): one `feedback`
 * entry, which is the Problem request. Never throws; resolves with the
 * Requests client's result shape (`data` is `{request, duplicate}`).
 *
 * @param {ProblemSend} problem
 * @param {{ fetch?: typeof fetch }} [deps]
 * @returns {Promise<RequestsResult>}
 */
export async function fileProblem(problem, deps = {}) {
  const doFetch = deps.fetch ?? ((input, init) => fetch(input, init));
  const result = await sendFeedback(
    {
      text: problem.text,
      channel: 'local',
      metadataOn: true,
      contextOn: problem.contextOn,
      sessionId: problem.sessionId,
    },
    {
      fetch: /** @type {any} */ (doFetch),
      scrollback: problem.contextOn ? problem.scrollback : '',
    }
  );
  if (!result.ok) {
    const why = result.error ? `: ${result.error}` : '.';
    return sendFailure(0, null, `The request was not sent${why}`);
  }
  if (!result.requestId) return sendFailure(200, 'not_a_request', PROBLEM_NOT_A_REQUEST);
  const request = result.request ?? { id: result.requestId };
  return { ok: true, status: 200, data: { request, duplicate: false } };
}

/**
 * @param {number} status
 * @param {string | null} reason
 * @param {string} message
 * @returns {RequestsResult}
 */
function sendFailure(status, reason, message) {
  return { ok: false, status, reason, message, request: null };
}

/**
 * @param {number} status
 * @param {string | null} reason
 * @param {any} detail
 */
function sendLine(status, reason, detail) {
  if (reason && SEND_LINES[reason]) return SEND_LINES[reason];
  if (status === 404) return 'Requests are not available in this terminal.';
  if (status === 503) return SEND_LINES.record_unavailable;
  if (typeof detail === 'string' && detail) return detail;
  return `The request was not sent (HTTP ${status}).`;
}

/**
 * @typedef {object} FormContext
 * @property {string} receiverPosture the list answer's `receiver_posture` (`present` | `none`)
 * @property {string} mirrorTracker the list answer's `mirror_tracker`, or `""`
 * @property {() => void} send
 * @property {() => void} cancel
 * @property {() => void} redraw draw the form again from its state
 */

/**
 * Draw the form for `state` into the dialog's detail parts.
 *
 * @param {ListDetailParts} parts
 * @param {FormState} state
 * @param {FormContext} ctx
 */
export function renderRequestForm({ head, body, foot }, state, ctx) {
  const notice = state.mode === 'notice';
  const h = document.createElement('h3');
  h.className = 'rq-detail-title';
  h.textContent = notice ? 'New notice' : 'New request';
  head.append(h);

  const form = document.createElement('div');
  form.className = 'rq-form';
  form.dataset.mode = state.mode;

  if (!notice) {
    if (state.kindFixed) {
      const fixed = document.createElement('div');
      fixed.className = 'rq-meta';
      const chip = document.createElement('span');
      chip.className = 'osprey-chip rq-form-kind';
      chip.textContent = kindLabel(state.kind);
      fixed.append(chip);
      form.append(fixed);
    } else {
      form.append(kindPicker(state, ctx));
    }
  }

  const title = document.createElement('input');
  title.type = 'text';
  title.className = 'rq-form-title';
  title.placeholder = 'One line';
  title.maxLength = 200;
  title.value = state.title;
  title.addEventListener('input', () => {
    state.title = title.value;
  });
  title.addEventListener('keydown', (event) => {
    if (event.key === 'Enter') {
      event.preventDefault();
      ctx.send();
    }
  });
  form.append(field(notice ? 'Notice' : 'What do you need', title));

  const text = document.createElement('textarea');
  text.className = 'rq-form-text';
  text.placeholder = notice
    ? 'What every login should know'
    : 'What you are doing, and what it blocks';
  text.value = state.text;
  text.addEventListener('input', () => {
    state.text = text.value;
  });
  form.append(field(notice ? 'More (optional)' : 'Why (optional)', text));

  if (!notice) form.append(...sentWith(state, ctx));
  body.append(form);

  const line = document.createElement('span');
  line.className = 'rq-say';
  line.setAttribute('role', state.error ? 'alert' : 'status');
  if (state.error) {
    line.classList.add('flash');
    line.textContent = state.error;
  } else {
    line.textContent = sayFor(state, ctx);
  }
  foot.append(line);

  const row = document.createElement('div');
  row.className = 'rq-actions rq-form-actions';
  const cancel = button('Cancel', 'cancel', false);
  cancel.addEventListener('click', () => ctx.cancel());
  const send = button(
    state.busy ? 'Sending' : notice ? 'Send to every login' : 'Send request',
    'send',
    true
  );
  send.disabled = state.busy;
  send.addEventListener('click', () => ctx.send());
  row.append(cancel, send);
  foot.append(row);

  // Focus where the person writes next: the title, else the text.
  if (!state.busy) {
    const target = state.title ? text : title;
    queueMicrotask(() => {
      if (target.isConnected) target.focus();
    });
  }
}

/**
 * @param {FormState} state
 * @param {FormContext} ctx
 */
function kindPicker(state, ctx) {
  const grid = document.createElement('div');
  grid.className = 'rq-kinds';
  grid.setAttribute('role', 'group');
  grid.setAttribute('aria-label', 'Kind');
  for (const name of FORM_KINDS) {
    const choice = document.createElement('button');
    choice.type = 'button';
    choice.className = 'rq-kind';
    choice.dataset.kind = name;
    choice.setAttribute('aria-pressed', String(state.kind === name));
    const label = document.createElement('b');
    label.append(buildIcon(kindIcon(name)), document.createTextNode(kindLabel(name)));
    const hint = document.createElement('span');
    hint.textContent = KIND_HINTS[name] ?? '';
    choice.append(label, hint);
    choice.addEventListener('click', () => {
      if (state.kind === name) return;
      state.kind = name;
      ctx.redraw();
    });
    grid.append(choice);
  }
  return grid;
}

/**
 * "Sent with the request": the origin's facts, what else the server
 * attaches, and the tracker that gets a copy.
 *
 * @param {FormState} state
 * @param {FormContext} ctx
 */
function sentWith(state, ctx) {
  const wrap = document.createElement('div');
  wrap.className = 'rq-sent';
  const head = document.createElement('div');
  head.className = 'rq-section';
  head.textContent = 'Sent with the request';
  wrap.append(head);
  const names = Object.keys(state.facts);
  if (names.length > 0) {
    const list = document.createElement('dl');
    list.className = 'rq-facts';
    for (const name of names) {
      const dt = document.createElement('dt');
      dt.textContent = factLabel(name);
      const dd = document.createElement('dd');
      dd.textContent = factText(state.facts[name]);
      list.append(dt, dd);
    }
    wrap.append(list);
  }
  if (state.kind === PROBLEM) {
    // A Problem is a Feedback submission: the person picks the context, and
    // it is never mirrored, so no tracker is named.
    wrap.append(contextSwitch(state), note(PROBLEM_ALWAYS));
    return [wrap];
  }
  for (const text of state.attached) wrap.append(note(text));
  if (names.length === 0 && state.attached.length === 0) wrap.append(note(NOTHING_ATTACHED));
  if (ctx.mirrorTracker) {
    const mirror = note(`A copy goes to ${ctx.mirrorTracker}.`);
    mirror.classList.add('rq-sent-tracker');
    wrap.append(mirror);
  }
  return [wrap];
}

/**
 * The Problem's session-context switch, with what it attaches beside it.
 * Off by default; disabled while there is no session.
 *
 * @param {FormState} state
 */
function contextSwitch(state) {
  const hasSession = liveSession() !== null;
  const label = document.createElement('label');
  label.className = 'osprey-switch-label rq-form-context';
  const input = document.createElement('input');
  input.type = 'checkbox';
  input.className = 'osprey-switch-input';
  input.checked = state.contextOn && hasSession;
  input.disabled = !hasSession;
  input.addEventListener('change', () => {
    state.contextOn = input.checked;
  });
  const track = document.createElement('span');
  track.className = 'osprey-switch';
  track.setAttribute('aria-hidden', 'true');
  const caption = document.createElement('span');
  caption.textContent = PROBLEM_CONTEXT_LABEL;
  label.append(input, track, caption);
  const row = document.createElement('div');
  row.className = 'rq-form-context-row';
  row.append(label, note(hasSession ? PROBLEM_CONTEXT_HINT : PROBLEM_NO_SESSION));
  return row;
}

/**
 * @param {FormState} state
 * @param {FormContext} ctx
 */
function sayFor(state, ctx) {
  if (state.mode === 'notice') return SAY_NOTICE_GOES;
  if (ctx.receiverPosture === 'none') return SAY_NO_RECEIVER;
  if (state.kind === PROBLEM) return SAY_PROBLEM;
  return SAY_GOES_TO_RECEIVERS;
}

/** The foot's line on the waiting request a send duplicated. */
export const SAY_DUPLICATE = 'This request is already waiting. Nothing new was sent.';

/**
 * @typedef {object} FormSlot
 * @property {(prefill?: RequestPrefill) => void} open show the form, so prefilled
 * @property {() => void} drop forget the form without drawing (a row was selected)
 * @property {() => boolean} isIdle a form is open and no send is in flight
 * @property {(parts: ListDetailParts) => boolean} render draw the form; false when none is open
 */

/**
 * The form's place in the Requests dialog: drawn in the detail pane while no
 * row is selected, sent through the client's `file` (else {@link fileRequest}).
 *
 * @param {object} deps
 * @param {() => import('/design-system/js/list-detail-dialog.js').ListDetailDialog} deps.dialog
 * @param {any} deps.client the Requests client; its `file` is used when it has one
 * @param {() => any} deps.listing the list answer last read, or null
 * @param {(landed: Record<string, any>, duplicate: boolean) => Promise<void>} deps.onSent
 * @returns {FormSlot}
 */
export function createFormSlot(deps) {
  /** @type {FormState | null} */
  let state = null;
  /** @param {Record<string, any>} body @returns {Promise<RequestsResult>} */
  const file = (body) =>
    typeof deps.client?.file === 'function' ? deps.client.file(body) : fileRequest(body);
  /** @param {ProblemSend} input @returns {Promise<RequestsResult>} */
  const problem = (input) =>
    typeof deps.client?.fileProblem === 'function'
      ? deps.client.fileProblem(input)
      : fileProblem(input);

  /** @param {RequestPrefill} [prefill] */
  function open(prefill = {}) {
    state = formState(prefill);
    const api = deps.dialog();
    if (api.selected() !== null) api.select(null);
    else api.refresh();
  }

  function cancel() {
    state = null;
    deps.dialog().refresh();
  }

  async function send() {
    const current = state;
    const api = deps.dialog();
    if (!current || current.busy) return;
    if (!current.title.trim()) {
      const title = api.dialog.querySelector('.rq-form-title');
      if (title instanceof HTMLElement) title.focus();
      return;
    }
    current.busy = true;
    current.error = null;
    api.refresh();
    const result =
      current.kind === PROBLEM && current.mode === 'request'
        ? await problem(problemSend(current))
        : await file(formBody(current));
    current.busy = false;
    if (!api.isOpen() || state !== current) return;
    const data = result.ok && result.data && typeof result.data === 'object' ? result.data : null;
    const landed = data && data.request && typeof data.request === 'object' ? data.request : null;
    if (!landed || typeof landed.id !== 'string') {
      current.error = result.ok ? 'The server did not answer with the request.' : result.message;
      api.refresh();
      return;
    }
    state = null;
    await deps.onSent(landed, data?.duplicate === true);
  }

  /** @param {ListDetailParts} parts */
  function render(parts) {
    if (!state) return false;
    const listing = deps.listing();
    renderRequestForm(parts, state, {
      receiverPosture:
        listing && typeof listing.receiver_posture === 'string'
          ? listing.receiver_posture
          : 'present',
      mirrorTracker:
        listing && typeof listing.mirror_tracker === 'string' ? listing.mirror_tracker : '',
      send: () => void send(),
      cancel,
      redraw: () => deps.dialog().refresh(),
    });
    return true;
  }

  return {
    open,
    drop: () => {
      state = null;
    },
    isIdle: () => state !== null && !state.busy,
    render,
  };
}

/**
 * The dialog head's New request and New notice; New notice starts hidden and
 * shows once the list answer says the caller is a receiver (D18).
 *
 * @param {HTMLElement} host
 * @param {(prefill: RequestPrefill) => void} openForm
 * @returns {HTMLButtonElement} New notice
 */
export function headControls(host, openForm) {
  const request = headButton('New request', 'new-request', true);
  request.addEventListener('click', () => openForm({}));
  const notice = headButton('New notice', 'new-notice', false);
  notice.hidden = true;
  notice.addEventListener('click', () => openForm({ kind: NOTICE }));
  host.append(request, notice);
  return notice;
}

/** @param {string} text @param {string} action @param {boolean} primary */
function headButton(text, action, primary) {
  const node = document.createElement('button');
  node.type = 'button';
  node.className = `osprey-btn sm${primary ? ' primary' : ''}`;
  node.dataset.do = action;
  node.textContent = text;
  return node;
}

/**
 * Open the filing form, prefilled by an origin. Reuses the Requests dialog
 * when one is open, else opens it with the form showing.
 *
 * @param {RequestPrefill} [prefill]
 * @param {import('./requests-dialog.js').RequestsDialogOptions} [options] used only when a dialog is opened
 * @returns {import('./requests-dialog.js').RequestsDialog}
 */
export function openRequestForm(prefill = {}, options = {}) {
  const open = activeRequestsDialog();
  if (open) {
    open.openForm(prefill);
    return open;
  }
  return openRequestsDialog({ ...options, form: prefill });
}

/** @param {string} labelText @param {HTMLElement} control */
function field(labelText, control) {
  const label = document.createElement('label');
  label.className = 'rq-field';
  const caption = document.createElement('span');
  caption.textContent = labelText;
  label.append(caption, control);
  return label;
}

/** @param {string} text */
function note(text) {
  const p = document.createElement('p');
  p.className = 'rq-sent-note';
  p.textContent = text;
  return p;
}

/** @param {string} text @param {string} action @param {boolean} primary */
function button(text, action, primary) {
  const node = document.createElement('button');
  node.type = 'button';
  node.className = `osprey-btn${primary ? ' primary' : ''}`;
  node.dataset.action = action;
  node.textContent = text;
  return node;
}
