// @ts-check
/* OSPREY Web Terminal — the filing form of the Requests dialog.
 *
 * One form for every place a request is filed: the dialog's New request and
 * New notice, and every origin (a refused tool call, a refused write, the
 * terminal's own sentences, an agent turn). It is drawn in the dialog's detail
 * pane: kind, title, text, and "Sent with the request" listing the origin's
 * facts and the switch that attaches the session the person files from.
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
 *   4. EVERY KIND FILES THE SAME WAY. A Problem is a request like any other,
 *      sent through the requests route.
 *   5. A SESSION IS ATTACHED ONLY UNDER ITS LINE. Every kind but a Notice
 *      shows "Attach this session", on by default, with the line saying what
 *      it grants; the body names the session only while that switch is shown
 *      and on, and the session has a conversation (the server says so when
 *      the form opens; until then the switch is off). The label and the line are the client's
 *      constants, the same ones the dialog shows over an attached session.
 *   6. WRITE ACCESS IS A SUBJECT, NOT A FACT. Where the login's tier writes
 *      nothing (the control-target state the page reads), Access offers
 *      "Write access for this login". On, the request names the subject
 *      {@link WRITE_ACCESS} and no facts: the same request a refused write's
 *      offer and the agent file, which a start closes once the tier writes.
 *
 * Origins call {@link openRequestForm}; the dialog draws the form through
 * {@link renderRequestForm} and sends it through {@link fileRequest} (or its
 * client's `file`, when it has one).
 */

import { icon as buildIcon } from '/design-system/js/icons.js';

import {
  ACCESS,
  ATTACH_LABEL,
  ATTACH_NONE,
  ATTACH_SAYS,
  NOTICE,
  REASON_LINES,
  REQUESTS_PATH,
  exchange,
  factLabel,
  factValue,
  kindIcon,
  kindLabel,
  loginFromPrefix,
} from './requests-client.js';
import { activeRequestsDialog, openRequestsDialog } from './requests-dialog.js';
import {
  WRITE_ACCESS,
  askHeld,
  asksWriteAccess,
  attachable,
  heldBeforeAsking,
  liveSession,
  loginNeverWrites,
  setWriteAccess,
  writeAccessTitle,
} from './requests-sources.js';

// The form's public face keeps what moved out: feedback-boot and the cards import it here.
export * from './requests-sources.js';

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
 * @property {boolean} offerWriteAccess Access offers "Write access for this
 *   login": the login's tier writes nothing, or the origin asked for it
 * @property {boolean} attachOn attach the session the form is filed from
 * @property {boolean | null} held the session has a conversation to attach;
 *   null while the session source is being asked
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
/** Under the attach switch: what the server sends with every request. */
export const LOGIN_SENT = 'Your login, attached by the server.';

// --- Write access on this login (the subject: requests-sources.js) ----------

/** The subject's switch in the Access form. */
export const WRITE_ACCESS_LABEL = 'Write access for this login';
/** Under the switch, while it is on. */
export const WRITE_ACCESS_SAYS =
  'A start closes it once a deployment admin gives your login write access.';
/** Under the switch, while it is off. */
export const WRITE_ACCESS_OFFER = 'Your login cannot write. Ask for write access here.';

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
 * The form's state for `prefill`. `login` titles a write-access request the
 * origin did not title.
 *
 * @param {RequestPrefill} [prefill]
 * @param {{ login?: string }} [who]
 * @returns {FormState}
 */
export function formState(prefill = {}, who = {}) {
  const notice = prefill.kind === NOTICE;
  const kind = notice ? NOTICE : prefill.kind || DEFAULT_KIND;
  const writeAccess = kind === ACCESS && prefill.subject_key === WRITE_ACCESS;
  const facts =
    !writeAccess && prefill.facts && typeof prefill.facts === 'object' ? { ...prefill.facts } : {};
  const title =
    String(prefill.title ?? '') || (writeAccess ? writeAccessTitle(who.login ?? '') : '');
  return {
    mode: notice ? 'notice' : 'request',
    kind,
    kindFixed: notice || !FORM_KINDS.includes(kind),
    title,
    text: String(prefill.text ?? ''),
    origin: String(prefill.origin ?? 'form'),
    facts,
    subject_key: prefill.subject_key ?? null,
    turn_key: prefill.turn_key ?? null,
    attached: Array.isArray(prefill.attached) ? prefill.attached.map(String) : [],
    offerWriteAccess: !notice && (writeAccess || loginNeverWrites()),
    attachOn: true,
    held: heldBeforeAsking(),
    token: newClientToken(),
    busy: false,
    error: null,
  };
}

/**
 * The body `POST /api/terminal/requests` takes for `state`. The session is
 * read at send time and named only when the switch is on, the kind is not a
 * Notice, and a session with a conversation exists.
 *
 * @param {FormState} state
 * @returns {Record<string, any>}
 */
export function formBody(state) {
  const writeAccess = asksWriteAccess(state);
  /** @type {Record<string, any>} */
  const body = {
    kind: state.kind,
    title: state.title.trim(),
    text: state.text.trim(),
    origin: state.origin,
    facts: writeAccess ? {} : state.facts,
    client_token: state.token,
  };
  // The write-access subject goes only with Access; on another kind it is no subject.
  if (state.subject_key && (writeAccess || state.subject_key !== WRITE_ACCESS)) {
    body.subject_key = state.subject_key;
  }
  if (state.turn_key) body.turn_key = state.turn_key;
  const session = attachable(state) && state.attachOn ? liveSession() : null;
  if (session) {
    body.attach_session = true;
    body.session_key = session;
  }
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
  if (reason && Object.hasOwn(REASON_LINES, reason)) return REASON_LINES[reason];
  if (status === 404) return 'Requests are not available in this terminal.';
  if (status === 503) return SEND_LINES.record_unavailable;
  if (typeof detail === 'string' && detail) return detail;
  return `The request was not sent (HTTP ${status}).`;
}

/**
 * @typedef {object} FormContext
 * @property {string} receiverPosture the list answer's `receiver_posture` (`present` | `none`)
 * @property {string} [login] the caller's login, for a write-access title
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
    if (state.kind === ACCESS && state.offerWriteAccess) form.append(writeAccessSwitch(state, ctx));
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

  if (!notice) form.append(...sentWith(state));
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
      if (asksWriteAccess(state)) setWriteAccess(state, false, ctx.login ?? '');
      state.kind = name;
      ctx.redraw();
    });
    grid.append(choice);
  }
  return grid;
}

/**
 * The Access form's "Write access for this login": a nameable subject, offered
 * where the login's tier writes nothing.
 *
 * @param {FormState} state
 * @param {FormContext} ctx
 */
function writeAccessSwitch(state, ctx) {
  const on = asksWriteAccess(state);
  const label = document.createElement('label');
  label.className = 'osprey-switch-label rq-form-subject';
  const input = document.createElement('input');
  input.type = 'checkbox';
  input.className = 'osprey-switch-input';
  input.checked = on;
  input.addEventListener('change', () => {
    setWriteAccess(state, input.checked, ctx.login ?? '');
    ctx.redraw();
  });
  const track = document.createElement('span');
  track.className = 'osprey-switch';
  track.setAttribute('aria-hidden', 'true');
  const caption = document.createElement('span');
  caption.textContent = WRITE_ACCESS_LABEL;
  label.append(input, track, caption);
  const row = document.createElement('div');
  row.className = 'rq-form-subject-row';
  const line = note(on ? WRITE_ACCESS_SAYS : WRITE_ACCESS_OFFER);
  line.classList.add('rq-form-subject-says');
  row.append(label, line);
  return row;
}

/**
 * "Sent with the request": the origin's facts, what else the origin
 * attaches, the attach switch with its line, and the login the server attaches.
 *
 * @param {FormState} state
 */
function sentWith(state) {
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
      dd.textContent = factValue(name, state.facts[name]);
      list.append(dt, dd);
    }
    wrap.append(list);
  }
  for (const text of state.attached) wrap.append(note(text));
  wrap.append(attachSwitch(state), note(LOGIN_SENT));
  return [wrap];
}

/**
 * The attach switch and the line saying what it grants. On by default;
 * disabled, with a line saying so, while there is no session.
 *
 * @param {FormState} state
 */
function attachSwitch(state) {
  const hasSession = attachable(state);
  const label = document.createElement('label');
  label.className = 'osprey-switch-label rq-form-attach';
  const input = document.createElement('input');
  input.type = 'checkbox';
  input.className = 'osprey-switch-input';
  input.checked = state.attachOn && hasSession;
  input.disabled = !hasSession;
  input.addEventListener('change', () => {
    state.attachOn = input.checked;
  });
  const track = document.createElement('span');
  track.className = 'osprey-switch';
  track.setAttribute('aria-hidden', 'true');
  const caption = document.createElement('span');
  caption.textContent = ATTACH_LABEL;
  label.append(input, track, caption);
  const row = document.createElement('div');
  row.className = 'rq-form-attach-row';
  const line = note(hasSession ? ATTACH_SAYS : ATTACH_NONE);
  line.classList.add('rq-form-attach-says');
  row.append(label, line);
  return row;
}

/**
 * @param {FormState} state
 * @param {FormContext} ctx
 */
function sayFor(state, ctx) {
  if (state.mode === 'notice') return SAY_NOTICE_GOES;
  if (ctx.receiverPosture === 'none') return SAY_NO_RECEIVER;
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

  /** The caller's login: the list answer's, else the prefix's. */
  function login() {
    const listing = deps.listing();
    const named = listing && typeof listing.caller === 'string' ? listing.caller : '';
    return named || loginFromPrefix();
  }

  /** @param {RequestPrefill} [prefill] */
  function open(prefill = {}) {
    const current = formState(prefill, { login: login() });
    state = current;
    const api = deps.dialog();
    if (api.selected() !== null) api.select(null);
    else api.refresh();
    void askHeld(current, () => {
      if (state === current && !current.busy && api.isOpen()) api.refresh();
    });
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
    const result = await file(formBody(current));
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
    // A write-access title made before the list named the login gets its name.
    const who = login();
    if (asksWriteAccess(state) && who && !state.busy && state.title === writeAccessTitle('')) {
      state.title = writeAccessTitle(who);
    }
    renderRequestForm(parts, state, {
      receiverPosture:
        listing && typeof listing.receiver_posture === 'string'
          ? listing.receiver_posture
          : 'present',
      login: login(),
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
