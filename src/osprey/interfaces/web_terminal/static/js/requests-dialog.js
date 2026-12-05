// @ts-check
/* OSPREY Web Terminal — the Requests dialog.
 *
 * The list of the caller's requests (a receiver's: every request) and one
 * request read in full, on the design system's list/detail shell
 * (`/design-system/js/list-detail-dialog.js`). Rows carry the kind, title,
 * sender, age, state and the unread mark, grouped Open, Closed and Notices.
 * The detail shows the origin line, the facts, the attached session, a
 * Machine data request's prepared limit change, the issue line, the thread,
 * and a foot with what closes the thread (or how it closed) and the actions
 * the caller may take.
 *
 * Load-bearing properties, each easy to undo by accident:
 *
 *   1. THE SERVER DECIDES WHO MAY ACT. Which actions show is `callerMay` over
 *      the request's fields and the list answer's `caller_is_receiver` and
 *      `tracker_configured`, nothing else. The routes enforce the same rules;
 *      a button shown here never grants anything.
 *   2. OPENING MARKS SEEN. Selecting an unread row posts `seen` and clears
 *      the mark once the server took it.
 *   3. A LOST ANSWER REDRAWS. A 409 `already_answered` carries the standing
 *      request; the detail redraws from it and says it was already answered.
 *   4. TYPED TEXT SURVIVES. The reply field's text is kept per request, so a
 *      failed write or a redraw does not lose it. Decline takes its reason and
 *      Close its note from the same field, and neither is sent without one.
 *   5. A CLOSED THREAD IS READ-ONLY. It shows how it closed and takes no
 *      reply and no action.
 *   6. THE SESSION IS READ ON DEMAND. Only a thread whose sender attached a
 *      session reads `/session`, once per request, when it is first drawn; a
 *      thread without one draws no session block. The block sits after the
 *      facts, collapsed to one line until opened, so it never pushes the
 *      thread out of view.
 *   7. THE FORM SITS IN THE DETAIL PANE. New request (every person) and New
 *      notice (a receiver only) in the head open the filing form of
 *      `requests-form.js` with no row selected; selecting a row closes it. A
 *      send opens the request that landed, or the open one it duplicates.
 *   8. A CLOSE IS SAID ONCE. What a start or the CANOPY review observed is one
 *      event line with its reason; a person's decline or close note is their
 *      message. A close or message written on the host reads as `the host`,
 *      never the host account's login.
 *   9. A CONFIRMED ISSUE SETTLES ON SCREEN. While the selected request has an
 *      issue that is neither posted nor refused, the detail is read again
 *      every few seconds, for a bounded time, so the link (or the tracker's
 *      refusal) shows without reopening; past the bound the thread says so.
 *
 * Transport and every line of copy live in `requests-client.js`; this module
 * owns the DOM only. The prepared change, the issue line and the attached
 * session are drawn by `requests-change.js`; the Draft with agent panel, shown
 * in the body exactly when `callerMay` offers `draft`, by `requests-draft.js`.
 */

import { openListDetailDialog } from '/design-system/js/list-detail-dialog.js';
import { renderState } from '/design-system/js/panel-state.js';

import {
  ACTION_LABELS,
  ALREADY_ANSWERED,
  CLOSED,
  EMPTY_DETAIL,
  EMPTY_DETAIL_PERSON,
  NOTICE,
  OPEN,
  ORIGIN_LINES,
  PRIMARY_ACTIONS,
  SAY_CLOSE,
  SAY_DECLINE,
  authorName,
  callerMay,
  causeLine,
  closeEntry,
  createRequestsClient,
  kindIcon,
  kindLabel,
  loginFromPrefix,
  stamp,
  when,
} from './requests-client.js';
import {
  changeBlock,
  changeMark,
  factsBlock,
  issueBlock,
  openLink,
  sessionBlock,
} from './requests-change.js';
import { createDraftPanel, postingLine, postWatch } from './requests-draft.js';
import { SAY_DUPLICATE, createFormSlot, headControls } from './requests-form.js';

/**
 * @typedef {import('./requests-client.js').RequestsClient} RequestsClient
 * @typedef {import('./requests-client.js').RequestsResult} RequestsResult
 * @typedef {import('/design-system/js/list-detail-dialog.js').ListDetailDialog} ListDetailDialog
 * @typedef {import('/design-system/js/list-detail-dialog.js').ListDetailParts} ListDetailParts
 */

/**
 * @typedef {object} RequestsDialogOptions
 * @property {RequestsClient} [client] the transport (default: over `fetch`)
 * @property {string} [login] the caller's login, when the list answer does not name it
 * @property {string} [select] a request id to open once the list is in
 * @property {HTMLElement | null} [opener] where focus returns on close
 * @property {() => Date} [now] the clock ages are read against
 * @property {import('./requests-form.js').RequestPrefill} [form] open with the filing form, so prefilled
 * @property {() => void} [onClose]
 */

/**
 * @typedef {object} RequestsDialog
 * @property {ListDetailDialog} api the shell
 * @property {() => Promise<void>} reload read the list again and redraw
 * @property {(prefill?: import('./requests-form.js').RequestPrefill) => void} openForm
 *   show the filing form, so prefilled, in place of the selected request
 * @property {() => boolean} close
 */

/** @typedef {import('./requests-change.js').SessionRead} SessionRead */

/** @type {RequestsDialog | null} the dialog open now, if any */
let active = null;

/**
 * The Requests dialog open now, so an origin's form reuses it.
 *
 * @returns {RequestsDialog | null}
 */
export function activeRequestsDialog() {
  return active && active.api.isOpen() ? active : null;
}

/** Foot actions whose text goes with the write, and the line each says without one. */
const NEEDS_TEXT = /** @type {Record<string, string>} */ ({
  decline: SAY_DECLINE,
  close: SAY_CLOSE,
});

/**
 * Open the Requests dialog.
 *
 * @param {RequestsDialogOptions} [options]
 * @returns {RequestsDialog}
 */
export function openRequestsDialog(options = {}) {
  const client = options.client ?? createRequestsClient();
  const now = options.now ?? (() => new Date());

  /** @type {any} the list answer */
  let listing = null;
  /** @type {Map<string, Record<string, any>>} each request as last read */
  const byId = new Map();
  /** @type {Map<string, SessionRead>} each attached session as read */
  const sessions = new Map();
  /** @type {Map<string, string>} typed reply text per request */
  const drafts = new Map();
  /** @type {Map<string, string>} a line that replaces the foot's lines once */
  const flashes = new Map();
  /** @type {Set<string>} requests with a write in flight */
  const busy = new Set();
  /** @type {Set<string>} requests whose attached session is drawn open */
  const sessionOpen = new Set();
  const posts = postWatch({
    shown: (id) => api.isOpen() && api.selected() === id,
    read: async (id) => (await fetchOne(id), byId.get(id)),
    redraw: (id) => redraw(id),
  });
  let wantSelect = options.select ?? null;
  const form = createFormSlot({
    dialog: () => api,
    client,
    listing: () => listing,
    onSent,
  });
  /** @type {HTMLButtonElement | null} */
  let newNotice = null;
  const draftPanel = createDraftPanel({
    client,
    redraw,
    isOpen: () => api.isOpen(),
    onIssue: fromAnswer,
  });

  const api = openListDetailDialog({
    title: 'Requests',
    opener: options.opener,
    listLabel: 'Requests',
    emptyList: { icon: 'clipboard-list', message: 'No requests yet.' },
    emptyDetail: EMPTY_DETAIL,
    renderDetail,
    renderNone: (parts) => {
      if (!form.render(parts)) {
        renderState(parts.body, receiver() ? EMPTY_DETAIL : EMPTY_DETAIL_PERSON);
      }
    },
    renderActions: (host) => {
      newNotice = headControls(host, openForm);
    },
    onSelect,
    onClose: () => {
      posts.stop();
      draftPanel.dropAll();
      if (active === self) active = null;
      options.onClose?.();
    },
  });

  /** The caller's login: the list answer's, else the option's, else the prefix's. */
  function me() {
    const named = listing && typeof listing.caller === 'string' ? listing.caller : '';
    return named || options.login || loginFromPrefix();
  }

  function receiver() {
    return Boolean(listing && listing.caller_is_receiver === true);
  }

  /** The caller as `callerMay` reads it. */
  function caller() {
    return {
      receiver: receiver(),
      login: me(),
      tracker_configured: Boolean(listing && listing.tracker_configured === true),
    };
  }

  // ---- list ----

  async function reload() {
    const result = await client.list();
    if (!api.isOpen()) return;
    if (!result.ok) {
      if (listing === null) {
        api.setListState({ icon: 'circle-x', message: result.message });
      } else {
        api.setSubtitle(result.message);
      }
      return;
    }
    listing = result.data ?? {};
    const requests = Array.isArray(listing.requests) ? listing.requests : [];
    for (const request of requests) {
      if (request && typeof request.id === 'string') byId.set(request.id, request);
    }
    api.setSubtitle(subtitle(requests));
    if (newNotice) newNotice.hidden = !receiver();
    api.setItems(groups(requests));
    if (wantSelect !== null) {
      const id = wantSelect;
      wantSelect = null;
      api.select(id);
    } else if (api.selected() !== null) {
      api.refresh();
    } else if (form.isIdle()) {
      // Posture and tracker arrive with the list; the state keeps the typing.
      api.refresh();
    }
  }

  /** @param {any[]} requests */
  function subtitle(requests) {
    if (receiver()) {
      const open = requests.filter((r) => r.kind !== NOTICE && r.state === OPEN).length;
      return `${open} open`;
    }
    if (listing && listing.receiver_posture === 'none') {
      return 'Recorded for the host operator; nobody answers from a terminal';
    }
    return 'Sent to the deployment admins';
  }

  /** @param {any[]} requests */
  function groups(requests) {
    const valid = requests.filter((r) => r && typeof r.id === 'string');
    const notices = valid.filter((r) => r.kind === NOTICE);
    const rest = valid.filter((r) => r.kind !== NOTICE);
    const open = rest.filter((r) => r.state === OPEN);
    const closed = rest.filter((r) => r.state !== OPEN);
    /** @type {Array<{ label: string, items: any[], empty?: string }>} */
    const out = [
      { label: `Open · ${open.length}`, items: open.map(row), empty: 'None.' },
      { label: 'Closed', items: closed.map(row), empty: 'None.' },
    ];
    if (notices.length > 0) out.push({ label: 'Notices', items: notices.map(row) });
    return out;
  }

  /** @param {Record<string, any>} request */
  function row(request) {
    const meta = document.createElement('span');
    meta.className = 'rq-row-meta';
    if (!quietState(request)) meta.append(stateChip(request.state));
    const parts = [];
    if (request.sender && request.sender !== me()) parts.push(String(request.sender));
    parts.push(kindLabel(request.kind));
    parts.push(...changeMark(request));
    meta.append(document.createTextNode(parts.join(' · ')));
    return {
      id: request.id,
      title: String(request.title ?? ''),
      icon: kindIcon(request.kind),
      time: when(request.filed_at, now()),
      meta,
      unread: request.unread === true,
    };
  }

  // ---- selection ----

  /** @param {string | null} id */
  function onSelect(id) {
    posts.stop();
    if (id === null) return;
    form.drop();
    const request = byId.get(id);
    if (request && request.unread === true) markSeen(id);
    void fetchOne(id);
  }

  /** @param {string} id */
  async function markSeen(id) {
    const result = await client.seen(id, id);
    if (!result.ok) return;
    const request = byId.get(id);
    if (request) byId.set(id, { ...request, unread: false });
    if (api.isOpen()) api.setUnread(id, false);
  }

  /** @param {string} id */
  async function fetchOne(id) {
    const result = await client.get(id);
    if (!result.ok || !result.data || !api.isOpen()) return;
    const known = byId.get(id);
    byId.set(id, { ...(known ?? {}), ...result.data, unread: false });
    if (api.selected() === id) api.refresh();
  }

  /** Read `id`'s attached session once; the detail redraws when it is in. */
  /** @param {string} id */
  async function loadSession(id) {
    sessions.set(id, { state: 'loading' });
    const result = await client.session(id);
    if (result.ok && result.data && typeof result.data === 'object') {
      const data = result.data;
      sessions.set(id, {
        state: 'ok',
        turns: Array.isArray(data.turns) ? data.turns : [],
        truncated: data.truncated === true,
        steps: typeof data.steps === 'number' ? data.steps : 0,
      });
    } else {
      sessions.set(id, { state: 'failed', message: result.ok ? '' : result.message });
    }
    redraw(id);
  }

  // ---- detail ----

  /**
   * @param {string} id
   * @param {ListDetailParts} parts
   */
  function renderDetail(id, { head, body, foot }) {
    const request = byId.get(id);
    if (!request) return;
    const h = document.createElement('h3');
    h.className = 'rq-detail-title';
    h.textContent = String(request.title ?? '');
    head.append(h);

    const notice = request.kind === NOTICE;
    const meta = div('rq-meta');
    if (!quietState(request)) meta.append(stateChip(request.state));
    meta.append(span(kindLabel(request.kind), 'osprey-chip rq-kind-chip'));
    meta.append(span(`from ${request.sender ?? ''}`));
    const origin = notice ? 'to every login' : ORIGIN_LINES[request.origin];
    if (origin) meta.append(span(origin, notice ? undefined : 'rq-origin'));
    if (request.filed_at) meta.append(span(stamp(request.filed_at, now())));
    body.append(meta);

    if (notice) {
      // A Notice reads as its text: no thread, nobody "filed" it.
      body.append(span(String(request.text ?? ''), 'rq-notice-text'));
      fillFoot(foot, request);
      return;
    }

    body.append(...factsBlock(request));
    body.append(...sessionOf(request));
    posts.watch(request);
    body.append(...changeBlock(request, { receiver: receiver(), login: me() }));
    body.append(...issueBlock(request, now()));
    if (callerMay(forLines(request), caller(), now()).actions.includes('draft')) {
      body.append(draftPanel.render(request));
    }
    body.append(section('Thread'), thread(request));

    fillFoot(foot, request);
  }

  /**
   * The attached session as read so far; the first draw starts the read.
   *
   * @param {Record<string, any>} request
   */
  function sessionOf(request) {
    const id = request.id;
    if (request.session_attached === true && !sessions.has(id)) void loadSession(id);
    return sessionBlock(request, sessions.get(id) ?? null, now(), {
      open: sessionOpen.has(id),
      onToggle: (open) => (open ? sessionOpen.add(id) : sessionOpen.delete(id)),
    });
  }

  /** @param {Record<string, any>} request */
  function thread(request) {
    /** @type {Array<{at: string, node: HTMLElement}>} */
    const items = [];
    const mine = me();
    if (request.filed_at) {
      items.push({
        at: request.filed_at,
        node: event(`${request.sender} filed the request`, request.filed_at),
      });
    }
    if (typeof request.text === 'string' && request.text.trim()) {
      items.push({
        at: request.filed_at ?? '',
        node: message(request.sender, request.filed_at, request.text, request.sender === mine),
      });
    }
    for (const m of Array.isArray(request.thread) ? request.thread : []) {
      if (m && typeof m.text === 'string') {
        const own = m.via !== 'host' && m.author === mine;
        items.push({ at: m.at ?? '', node: message(authorName(m), m.at, m.text, own) });
      }
    }
    if (request.state === CLOSED && request.closed_at) {
      const at = request.closed_at;
      const { line, message: said } = closeEntry(request, mine, now());
      items.push({ at, node: event(line, at) });
      if (said) items.push({ at, node: message(said.by, at, said.text, said.own) });
    }
    // A stable sort keeps a close's message after its event.
    items.sort((a, b) => Date.parse(a.at) - Date.parse(b.at));
    const host = div('rq-thread');
    host.append(...items.map((i) => i.node), ...postingLine(request, posts.overdue(request)));
    return host;
  }

  /** @param {string} text @param {string} at */
  function event(text, at) {
    const node = div('rq-ev');
    node.textContent = `${text} · ${stamp(at, now())}`;
    return node;
  }

  /**
   * @param {string} author as the reader sees it
   * @param {string} at @param {string} text
   * @param {boolean} own whether the caller wrote it
   */
  function message(author, at, text, own) {
    const node = div('rq-msg');
    if (own) node.classList.add('mine');
    const who = div('rq-msg-who');
    who.textContent = `${author} · ${stamp(at, now())}`;
    const said = div('rq-msg-text');
    said.textContent = text;
    node.append(who, said);
    return node;
  }

  // ---- the filing form ----

  /** @param {import('./requests-form.js').RequestPrefill} [prefill] */
  function openForm(prefill = {}) {
    wantSelect = null;
    form.open(prefill);
  }

  /** A send landed: open that request, or the open one it duplicates. */
  /** @param {Record<string, any>} landed @param {boolean} duplicate */
  async function onSent(landed, duplicate) {
    byId.set(landed.id, { ...(byId.get(landed.id) ?? {}), ...landed });
    if (duplicate) flashes.set(landed.id, SAY_DUPLICATE);
    wantSelect = landed.id;
    api.refresh();
    await reload();
  }

  // ---- foot: what closes the thread, and the caller's actions ----

  /**
   * @param {HTMLElement} foot
   * @param {Record<string, any>} request
   */
  function fillFoot(foot, request) {
    const { lines, actions, reply } = callerMay(forLines(request), caller(), now());
    const flash = flashes.get(request.id);
    const said = flash !== undefined ? [flash] : lines;
    said.forEach((text, i) => {
      const line = span(text, 'rq-say');
      if (i === 0) line.setAttribute('role', 'status');
      if (flash !== undefined) line.classList.add('flash');
      foot.append(line);
    });
    // Draft with agent is drawn by its own panel, never as a foot button.
    const shown = actions.filter((a) => a !== 'draft');
    if (!reply && shown.length === 0) return;
    const row = div('rq-actions');
    /** @type {HTMLInputElement | null} */
    let input = null;
    if (reply) {
      input = document.createElement('input');
      input.type = 'text';
      input.className = 'rq-reply';
      input.setAttribute('aria-label', 'Reply');
      input.placeholder = shown.includes('decline')
        ? 'Reply, or the reason that goes with Decline'
        : shown.includes('close')
          ? 'Reply, or the note that goes with Close request'
          : 'Reply';
      input.value = drafts.get(request.id) ?? '';
      const field = input;
      input.addEventListener('input', () => drafts.set(request.id, field.value));
      row.append(input);
    }
    for (const action of shown) {
      if (action === 'open') {
        row.append(openLink(request, PRIMARY_ACTIONS.has(action)));
        continue;
      }
      const button = document.createElement('button');
      button.type = 'button';
      button.className = `osprey-btn${PRIMARY_ACTIONS.has(action) ? ' primary' : ''}`;
      button.dataset.action = action;
      button.textContent = ACTION_LABELS[action] ?? action;
      button.disabled = busy.has(request.id);
      const field = input;
      button.addEventListener('click', () => void act(request.id, action, field));
      row.append(button);
    }
    foot.append(row);
  }

  /**
   * Run one action and redraw from the answer.
   *
   * @param {string} id
   * @param {string} action
   * @param {HTMLInputElement | null} input
   */
  async function act(id, action, input) {
    if (busy.has(id)) return;
    if (input) drafts.set(id, input.value);
    const text = (input?.value ?? '').trim();
    if (action === 'reply' && !text) {
      input?.focus();
      return;
    }
    if (NEEDS_TEXT[action] && !text) {
      flashes.set(id, NEEDS_TEXT[action]);
      redraw(id);
      const field = api.dialog.querySelector('.rq-reply');
      if (field instanceof HTMLElement) field.focus();
      return;
    }
    flashes.delete(id);
    busy.add(id);
    redraw(id);
    /** @type {RequestsResult} */
    let result;
    if (action === 'reply') result = await client.reply(id, text);
    else if (action === 'decline') result = await client.close(id, 'declined', text);
    else if (action === 'close') result = await client.close(id, 'closed', text);
    else result = await client.withdraw(id);
    busy.delete(id);
    if (!api.isOpen()) return;
    if (result.ok) drafts.delete(id);
    await fromAnswer(id, result);
  }

  /**
   * Redraw from a write's answer: the request it answers, or the standing one
   * a lost race carries; else its line once in the foot.
   *
   * @param {string} id
   * @param {RequestsResult} result
   */
  async function fromAnswer(id, result) {
    flashes.delete(id);
    if (result.ok) {
      if (result.data && typeof result.data === 'object' && result.data.id === id) {
        byId.set(id, { ...byId.get(id), ...result.data });
      }
    } else if (result.reason === ALREADY_ANSWERED && result.request) {
      drafts.delete(id);
      byId.set(id, { ...byId.get(id), ...result.request });
      flashes.set(id, alreadyAnswered(result.request));
    } else {
      flashes.set(id, result.message);
    }
    redraw(id);
    await reload();
  }

  /** @param {Record<string, any>} standing */
  function alreadyAnswered(standing) {
    return `Already answered: ${causeLine({ ...standing, text: '' }, now())}.`;
  }

  /** @param {string} id */
  function redraw(id) {
    if (api.isOpen() && api.selected() === id) api.refresh();
  }

  /** @type {RequestsDialog} */
  const self = { api, reload, openForm, close: () => api.close() };
  active = self;
  if (options.form) openForm(options.form);
  void reload();
  return self;
}

/**
 * The reason or note a closed thread closed with.
 *
 * @param {Record<string, any>} request
 */
function closeText(request) {
  return typeof request.close_text === 'string' ? request.close_text.trim() : '';
}

/**
 * The request as `callerMay` reads its cause line: the line's tail is the
 * reason or note the thread closed with, never the filing text.
 *
 * @param {Record<string, any>} request
 */
function forLines(request) {
  return request.state === CLOSED ? { ...request, text: closeText(request) } : request;
}

/**
 * An open Notice has no answer to wait for, so it shows no state; a closed
 * one does.
 *
 * @param {Record<string, any>} request
 */
function quietState(request) {
  return request.kind === NOTICE && request.state === OPEN;
}

/** @param {string} state */
function stateChip(state) {
  const chip = document.createElement('span');
  chip.className = 'rq-state';
  chip.dataset.s = String(state ?? '');
  chip.textContent = String(state ?? '');
  return chip;
}

/** @param {string} title */
function section(title) {
  const node = div('rq-section');
  node.textContent = title;
  return node;
}

/** @param {string} className */
function div(className) {
  const node = document.createElement('div');
  node.className = className;
  return node;
}

/** @param {string} text @param {string} [className] */
function span(text, className) {
  const node = document.createElement('span');
  if (className) node.className = className;
  node.textContent = text;
  return node;
}
