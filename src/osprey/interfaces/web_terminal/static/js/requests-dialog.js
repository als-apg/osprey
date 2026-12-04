// @ts-check
/* OSPREY Web Terminal — the Requests dialog.
 *
 * The list of the caller's requests (a receiver's: every request) and one
 * request read in full, on the design system's list/detail shell
 * (`/design-system/js/list-detail-dialog.js`). Rows carry the kind, title,
 * sender, age, state and the unread mark; the detail shows the origin line,
 * the facts, a Problem's session context, a Machine data request's prepared
 * limit change, the mirror line, the thread, and a foot with one sentence and
 * the actions the caller may take.
 *
 * Load-bearing properties, each easy to undo by accident:
 *
 *   1. THE SERVER DECIDES WHO MAY ACT. Which actions show follows the list
 *      answer's `caller_is_receiver` and the request's `sender` compared with
 *      the caller's login, nothing else. The routes enforce the same rules;
 *      a button shown here never grants anything.
 *   2. OPENING MARKS SEEN. Selecting an unread row posts `seen` and clears
 *      the mark once the server took it.
 *   3. A LOST DECISION REDRAWS. A 409 `already_answered` carries the standing
 *      request; the detail redraws from it and says it was already answered.
 *   4. TYPED TEXT SURVIVES. The reply field's text is kept per request, so a
 *      failed write or a redraw does not lose it.
 *   5. THE FORM SITS IN THE DETAIL PANE. New request (every person) and New
 *      notice (a receiver only, D18) in the head open the filing form of
 *      `requests-form.js` with no row selected; selecting a row closes it. A
 *      send opens the request that landed, or the waiting one it duplicates.
 *
 * Transport lives in `requests-client.js`; this module owns the DOM only. The
 * prepared change's block is drawn by `requests-change.js`.
 */

import { openListDetailDialog } from '/design-system/js/list-detail-dialog.js';
import { icon as buildIcon } from '/design-system/js/icons.js';
import { renderState } from '/design-system/js/panel-state.js';

import {
  ACTION_LABELS,
  ALREADY_ANSWERED,
  CHANGE_PREPARED,
  EMPTY_DETAIL,
  EMPTY_DETAIL_PERSON,
  NOTICE,
  PRIMARY_ACTIONS,
  ORIGIN_LINES,
  PROBLEM,
  SAY_DECLINE_NEEDS_REASON,
  WAITING,
  callerMay,
  createRequestsClient,
  factLabel,
  factText,
  kindIcon,
  kindLabel,
  loginFromPrefix,
  stamp,
  when,
} from './requests-client.js';
import { changeBlock, changeMark, externalLink, openLink } from './requests-change.js';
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
  /** @type {Map<string, string>} typed reply text per request */
  const drafts = new Map();
  /** @type {Map<string, string>} a line that replaces the foot's sentence once */
  const flashes = new Map();
  /** @type {Set<string>} requests with a write in flight */
  const busy = new Set();
  let wantSelect = options.select ?? null;
  const form = createFormSlot({
    dialog: () => api,
    client,
    listing: () => listing,
    onSent,
  });
  /** @type {HTMLButtonElement | null} */
  let newNotice = null;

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
      if (request && typeof request.id === 'string') {
        const known = byId.get(request.id);
        // Keep a Problem's context read by `get`; the list never carries it.
        byId.set(request.id, known ? { ...known, ...request } : request);
      }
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
      const waiting = requests.filter((r) => r.kind !== NOTICE && r.state === WAITING).length;
      return `${waiting} waiting`;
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
    const waiting = rest.filter((r) => r.state === WAITING);
    const answered = rest.filter((r) => r.state !== WAITING);
    /** @type {Array<{ label: string, items: any[], empty?: string }>} */
    const out = [
      { label: `Waiting · ${waiting.length}`, items: waiting.map(row), empty: 'None.' },
      { label: 'Answered', items: answered.map(row), empty: 'None.' },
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

    body.append(...factsOf(request));
    body.append(...contextOf(request));
    body.append(...changeBlock(request, { receiver: receiver(), login: me() }));
    const mirror = mirrorLine(request);
    if (mirror) body.append(mirror);
    body.append(section('Thread'), thread(request));

    fillFoot(foot, request);
  }

  /** @param {Record<string, any>} request */
  function factsOf(request) {
    const facts = request.facts && typeof request.facts === 'object' ? request.facts : {};
    const names = Object.keys(facts);
    if (names.length === 0) return [];
    const list = document.createElement('dl');
    list.className = 'rq-facts';
    for (const name of names) {
      const dt = document.createElement('dt');
      dt.textContent = factLabel(name);
      const dd = document.createElement('dd');
      dd.textContent = factText(facts[name]);
      list.append(dt, dd);
    }
    return [list];
  }

  /** A Problem's session context, as `get` answered it for a receiver. */
  /** @param {Record<string, any>} request */
  function contextOf(request) {
    if (request.kind !== PROBLEM || !Array.isArray(request.context)) return [];
    const blocks = [];
    for (const entry of request.context) {
      const fields = entry && typeof entry.body === 'object' && entry.body ? entry.body : {};
      for (const name of ['context', 'scrollback']) {
        const text = fields[name];
        if (typeof text === 'string' && text.trim()) {
          const pre = document.createElement('pre');
          pre.className = 'rq-context';
          pre.dataset.field = name;
          pre.textContent = text;
          blocks.push(pre);
        }
      }
    }
    return blocks.length ? [section('Session context'), ...blocks] : [];
  }

  /** @param {Record<string, any>} request */
  function mirrorLine(request) {
    const mirror = request.mirror;
    if (!mirror || typeof mirror !== 'object') return null;
    const tracker =
      listing && typeof listing.mirror_tracker === 'string' ? listing.mirror_tracker : '';
    const line = div('rq-mirror');
    line.append(buildIcon('link'));
    if (mirror.status === 'ok' && typeof mirror.url === 'string' && mirror.url) {
      line.append(externalLink(mirror.url, mirror.url));
      if (tracker) line.append(span(`in ${tracker}`, 'rq-mirror-where'));
      return line;
    }
    if (mirror.status === 'failed') {
      line.classList.add('failed');
      const where = tracker ? ` to ${tracker}` : '';
      const why = typeof mirror.error === 'string' && mirror.error ? `: ${mirror.error}` : '';
      line.append(span(`Not copied${where}${why}`));
      return line;
    }
    return null;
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
        node: message(request.sender, request.filed_at, request.text, mine),
      });
    }
    for (const m of Array.isArray(request.thread) ? request.thread : []) {
      if (m && typeof m.text === 'string') {
        items.push({ at: m.at ?? '', node: message(m.author, m.at, m.text, mine) });
      }
    }
    if (request.decided_at && request.decided_by) {
      const verb =
        request.state === 'declined'
          ? 'declined'
          : request.state === 'withdrawn'
            ? 'withdrew it'
            : 'accepted';
      items.push({
        at: request.decided_at,
        node: event(`${request.decided_by} ${verb}`, request.decided_at),
      });
      // The reason is the answer the sender reads: a message from the decider,
      // not a clause of the event line.
      if (typeof request.reason === 'string' && request.reason.trim()) {
        items.push({
          at: request.decided_at,
          node: message(request.decided_by, request.decided_at, request.reason, mine),
        });
      }
    }
    if (request.state === 'live' && request.closed_at) {
      items.push({ at: request.closed_at, node: event('marked live', request.closed_at) });
    }
    if (request.state === 'closed' && request.closed_at) {
      items.push({ at: request.closed_at, node: event('closed', request.closed_at) });
    }
    items.sort((a, b) => Date.parse(a.at) - Date.parse(b.at));
    const host = div('rq-thread');
    host.append(...items.map((i) => i.node));
    return host;
  }

  /** @param {string} text @param {string} at */
  function event(text, at) {
    const node = div('rq-ev');
    node.textContent = `${text} · ${stamp(at, now())}`;
    return node;
  }

  /**
   * @param {string} author @param {string} at @param {string} text @param {string} mine
   */
  function message(author, at, text, mine) {
    const node = div('rq-msg');
    if (author === mine) node.classList.add('mine');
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

  /** A send landed: open that request, or the waiting one it duplicates. */
  /** @param {Record<string, any>} landed @param {boolean} duplicate */
  async function onSent(landed, duplicate) {
    byId.set(landed.id, { ...(byId.get(landed.id) ?? {}), ...landed });
    if (duplicate) flashes.set(landed.id, SAY_DUPLICATE);
    wantSelect = landed.id;
    api.refresh();
    await reload();
  }

  // ---- foot: one sentence and the caller's actions ----

  /**
   * @param {HTMLElement} foot
   * @param {Record<string, any>} request
   */
  function fillFoot(foot, request) {
    const { say, actions, reply } = callerMay(request, { receiver: receiver(), login: me() });
    const flash = flashes.get(request.id);
    const line = span(flash ?? say, 'rq-say');
    line.setAttribute('role', 'status');
    if (flash) line.classList.add('flash');
    foot.append(line);
    if (!reply && actions.length === 0) return;
    const row = div('rq-actions');
    /** @type {HTMLInputElement | null} */
    let input = null;
    if (reply) {
      input = document.createElement('input');
      input.type = 'text';
      input.className = 'rq-reply';
      input.setAttribute('aria-label', 'Reply');
      input.placeholder = actions.includes('accept')
        ? 'Reply, or the reason that goes with the answer'
        : 'Reply';
      input.value = drafts.get(request.id) ?? '';
      const field = input;
      input.addEventListener('input', () => drafts.set(request.id, field.value));
      row.append(input);
    }
    for (const action of actions) {
      if (action === 'open') {
        row.append(openLink(request, PRIMARY_ACTIONS.has(action)));
        continue;
      }
      const button = document.createElement('button');
      button.type = 'button';
      button.className = `osprey-btn${PRIMARY_ACTIONS.has(action) ? ' primary' : ''}`;
      button.dataset.action = action;
      button.textContent = ACTION_LABELS[action];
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
    if (action === 'decline' && !text) {
      flashes.set(id, SAY_DECLINE_NEEDS_REASON);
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
    else if (action === 'accept') result = await client.decide(id, 'accepted', text);
    else if (action === 'decline') result = await client.decide(id, 'declined', text);
    else if (action === 'live') result = await client.live(id);
    else result = await client.withdraw(id);
    busy.delete(id);
    if (!api.isOpen()) return;
    if (result.ok) {
      drafts.delete(id);
      if (result.data && typeof result.data === 'object' && result.data.id === id) {
        byId.set(id, { ...byId.get(id), ...result.data });
      }
    } else if (result.reason === ALREADY_ANSWERED && result.request) {
      drafts.delete(id);
      byId.set(id, { ...byId.get(id), ...result.request });
      flashes.set(id, alreadyAnswered(result.request));
    } else {
      flashes.set(id, result.message);
      // A page drawn before the change was prepared: read the request again.
      if (result.reason === CHANGE_PREPARED) void fetchOne(id);
    }
    redraw(id);
    await reload();
  }

  /** @param {Record<string, any>} standing */
  function alreadyAnswered(standing) {
    const who = standing.decided_by ? `${standing.decided_by} ` : '';
    const what = standing.state ? `${standing.state} it` : 'answered it';
    return `Already answered: ${who}${what} first.`;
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
 * A posted Notice has no answer to wait for, so it shows no state; a withdrawn
 * or closed one does.
 *
 * @param {Record<string, any>} request
 */
function quietState(request) {
  return request.kind === NOTICE && request.state === WAITING;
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
