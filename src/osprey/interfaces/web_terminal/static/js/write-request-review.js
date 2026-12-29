// @ts-check
/* OSPREY Web Terminal — the review dialog for programs' write requests.
 *
 * Where this login answers the write authorizations programs ask it for (an
 * optimizer run with nobody at a prompt). The waiting requests are listed on
 * the left, each with its label, channel count, steps and the time left before
 * it expires; the selected one is shown on the right as its card shows it
 * (write-request-card.js); the foot says in one sentence what approving allows,
 * then Decline and Approve.
 *
 * It opens from the sidebar's control-system block (its count and its line,
 * sidebar-target.js), from Review in the control-target popover's Programs
 * section, and from a panel that posts {@link REVIEW_MESSAGE} to the terminal
 * ({@link listenForReviewMessages}).
 *
 * **The server decides.** The listing, each card and both answers are the
 * routes' (`/api/terminal/write-authorizations`). Approve is enabled only on a
 * card the server marked approvable, and the route still runs every check when
 * it is pressed; a refusal is shown in the route's own sentence. Decline
 * allows nothing, so only a request with an answer already refuses it.
 *
 * **The operator chooses.** Only an open that names no request selects one by
 * itself (the first listed). Once a request is answered, or leaves the list
 * (approved elsewhere, expired, withdrawn), nothing is selected: the detail
 * says what happened and asks for a choice, and Approve and Decline wait for
 * a click on a row. A panel's message or another open naming a request never
 * takes the place of the one on screen. A re-read of the listing that fails
 * keeps the list under a notice that it may be out of date.
 *
 * **It leaves when nothing waits.** Once an answer lands and the listing read
 * after it holds no request, the dialog closes and a toast at the control-target
 * row says what was answered: what the program does next is behind the dialog.
 * While other requests wait it stays open.
 *
 * **One size.** The dialog has one fixed size (the stylesheet's `.wa-review-dialog`,
 * smaller only in a smaller window); choosing another request never resizes
 * it, and the two columns scroll. A re-read of the listing while it is open
 * (every chip read) keeps both columns where they were scrolled.
 *
 * It is a `.posture-modal`-style overlay through modal-overlay.js: Escape and
 * Close dismiss it, focus stays inside while it is open and goes back where it
 * was when it closes, and no button has focus when it opens, so a key the
 * operator was already pressing cannot approve a request they have not read.
 */

import { installFocusTrap, removeFocusTrap } from '/design-system/js/focus-trap.js';
import { createLatestRequest } from '/design-system/js/latest-request.js';
import { renderState } from '/design-system/js/panel-state.js';
import {
  TargetRequestError,
  getChipElement,
  getState,
  isPending,
  refetch,
  subscribe,
  targetRequest,
} from './control-target-chip.js';
import { fadeOutOverlay, mountOverlay } from './modal-overlay.js';
import { showToast } from './toast.js';
import {
  approveSentence,
  counted,
  refusalSentence,
  renderRequestCard,
  requestLine,
} from './write-request-card.js';

/** @typedef {import('./write-request-card.js').RequestCard} RequestCard */

const BASE = '/api/terminal/write-authorizations';

/**
 * The message a panel posts to the terminal (`window.parent`) to open this
 * dialog: `{type: REVIEW_MESSAGE, request_id?: '<32 lowercase hex>'}`. The
 * request id selects that request unless one is selected already; without one
 * the first waiting request is shown. Accepted only from the terminal's own
 * origin and from a panel frame the terminal embeds
 * ({@link listenForReviewMessages}).
 */
export const REVIEW_MESSAGE = 'osprey:review-write-request';

/** The shape of a request id, as the routes check it. */
const REQUEST_ID = /^[0-9a-f]{32}$/;

export const APPROVING_SENTENCE = 'Approving…';
export const DECLINING_SENTENCE = 'Declining…';
/** Said when the request a caller asked for, or the one shown, has no place in the list. */
export const GONE_SENTENCE = 'That request is no longer waiting.';
export const NONE_WAITING_SENTENCE = 'No write requests are waiting';
export const CHOOSE_SENTENCE = 'Choose a request to review';
/** Heads the list when a re-read fails, before the route's reason. */
export const STALE_LIST_SENTENCE = 'This list may be out of date:';

/** What the dialog shows; reset on every open. */
const view = {
  /** @type {RequestCard[]|null} the waiting requests, null before the first answer */
  requests: null,
  /** @type {string|null} */
  login: null,
  /** @type {string|null} why the listing could not be read */
  listProblem: null,
  /** @type {string|null} */
  selected: null,
  /** @type {boolean} select the first listed request: an open that named none, until one is */
  autoPick: false,
  /** @type {string|null} why nothing is selected: an answer, or the request left the list */
  vacated: null,
  /** @type {RequestCard|null} the selected request's card, once read */
  card: null,
  /** @type {string|null} why that card could not be read */
  cardProblem: null,
  /** @type {string|null} the request whose card was last asked for */
  cardFor: null,
  /** @type {'approve'|'decline'|null} */
  sending: null,
  /** @type {{tone: 'done'|'refused'|'notice', text: string}|null} */
  status: null,
  /** @type {string|null} what was just answered, until the listing read after it */
  answered: null,
};

/**
 * The dialog on screen. `drawn` keys what each column shows, so a re-read that
 * changes nothing there leaves it (and its scroll) alone.
 * @type {null | {overlay: HTMLElement, dialog: HTMLElement, sub: HTMLElement,
 *   list: HTMLElement, detail: HTMLElement, sentence: HTMLElement, status: HTMLElement,
 *   decline: HTMLButtonElement, approve: HTMLButtonElement, back: Element|null,
 *   unsubscribe: () => void, drawn: {list: string, detail: string}}}
 */
let ui = null;

/** The dialog's lives: a close retires this one, so an answer still out lands nowhere. */
const lives = createLatestRequest();
let life = lives.begin();
const listReads = createLatestRequest();
const cardReads = createLatestRequest();

/** @param {string} tag @param {string} [cls] @param {string} [text] */
function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
}

/** @param {string} cls @param {string} [text] @returns {HTMLButtonElement} */
function button(cls, text) {
  const node = /** @type {HTMLButtonElement} */ (el('button', cls, text));
  node.type = 'button';
  return node;
}

/** @returns {boolean} whether the dialog is on screen */
export function isReviewOpen() {
  return ui !== null;
}

/**
 * Open the dialog, on *requestId* when given (else on the first waiting
 * request). When it is open already, select that request only while none is
 * selected: the one on screen is the operator's.
 * @param {string|null} [requestId]
 */
export function openWriteRequestReview(requestId = null) {
  if (ui) {
    if (requestId && !view.selected) select(requestId, true);
    return;
  }
  life = lives.begin();
  Object.assign(view, {
    requests: null,
    login: null,
    listProblem: null,
    selected: requestId,
    autoPick: requestId === null,
    vacated: null,
    card: null,
    cardProblem: null,
    cardFor: null,
    sending: null,
    status: null,
    answered: null,
  });
  ui = build();
  mountOverlay(ui.overlay);
  installFocusTrap(ui.dialog);
  document.addEventListener('keydown', onKeydown, true);
  render();
  ui.dialog.focus();
  void readListing();
}

/** Take the dialog off the screen and give focus back. Idempotent. */
export function closeWriteRequestReview() {
  const leaving = ui;
  if (!leaving) return;
  ui = null;
  lives.cancel();
  listReads.cancel();
  cardReads.cancel();
  leaving.unsubscribe();
  removeFocusTrap(leaving.dialog);
  document.removeEventListener('keydown', onKeydown, true);
  leaving.overlay.dataset.closing = '1';
  fadeOutOverlay(leaving.overlay);
  if (leaving.back instanceof HTMLElement && leaving.back.isConnected) leaving.back.focus();
}

/** @returns {NonNullable<typeof ui>} */
function build() {
  const overlay = el('div', 'wa-review-overlay');
  const dialog = el('div', 'wa-review-dialog');
  dialog.setAttribute('role', 'dialog');
  dialog.setAttribute('aria-modal', 'true');
  dialog.setAttribute('aria-labelledby', 'wa-review-title');
  dialog.tabIndex = -1;

  const head = el('div', 'wa-review-head');
  const title = el('h2', 'wa-review-title', 'Write requests');
  title.id = 'wa-review-title';
  const sub = el('span', 'wa-review-sub');
  const close = button('wa-review-close osprey-btn', 'Close');
  close.addEventListener('click', () => closeWriteRequestReview());
  head.append(title, sub, close);

  const body = el('div', 'wa-review-body');
  const list = el('div', 'wa-review-list');
  list.setAttribute('role', 'group');
  list.setAttribute('aria-label', 'Waiting requests');
  const detail = el('div', 'wa-review-detail');
  body.append(list, detail);

  const foot = el('div', 'wa-review-foot');
  const say = el('div', 'wa-review-say');
  const sentence = el('p', 'wa-review-sentence');
  const status = el('p', 'wa-review-status');
  status.setAttribute('role', 'status');
  say.append(sentence, status);
  const decline = button('wa-review-decline osprey-btn', 'Decline');
  decline.addEventListener('click', () => void answer('decline'));
  const approve = button('wa-review-approve osprey-btn primary', 'Approve');
  approve.addEventListener('click', () => void answer('approve'));
  foot.append(say, decline, approve);

  dialog.append(head, body, foot);
  overlay.append(dialog);
  // A key held on the control that opened this dialog keeps repeating once
  // focus is inside, and a native button turns a repeated Enter into a click:
  // only a fresh press may answer.
  dialog.addEventListener(
    'keydown',
    (event) => {
      if (event.repeat && (event.key === 'Enter' || event.key === ' ')) event.preventDefault();
    },
    true
  );
  return {
    overlay,
    dialog,
    sub,
    list,
    detail,
    sentence,
    status,
    decline,
    approve,
    back: document.activeElement,
    // Every chip read (the push, the idle tick, a gesture's re-read) may mean a
    // request arrived or left: read the listing again.
    unsubscribe: subscribe(() => {
      if (!view.sending && !isPending()) void readListing();
    }),
    drawn: { list: '', detail: '' },
  };
}

/** @param {KeyboardEvent} event */
function onKeydown(event) {
  if (event.key !== 'Escape' || !ui) return;
  event.preventDefault();
  event.stopImmediatePropagation();
  closeWriteRequestReview();
}

/**
 * The sentence for a refused request: the route's own, else its reason in words.
 * @param {unknown} err
 * @returns {string}
 */
export function refusalText(err) {
  const detail = err instanceof TargetRequestError ? err.detail : null;
  if (detail && typeof detail === 'object' && typeof detail.reason === 'string') {
    return refusalSentence(detail);
  }
  return err instanceof Error ? err.message : String(err);
}

/* ---- reads ---- */

/** Read the listing, then keep a selection that is still listed. */
async function readListing() {
  const token = listReads.begin();
  /** @type {any} */
  let answer = null;
  /** @type {string|null} */
  let problem = null;
  try {
    answer = await targetRequest(BASE);
  } catch (err) {
    problem = refusalText(err);
  }
  if (!token.isCurrent() || !ui) return;
  if (problem !== null) {
    view.listProblem = problem;
  } else {
    view.listProblem = null;
    /** @type {RequestCard[]} */
    const requests = Array.isArray(answer?.requests) ? answer.requests : [];
    view.requests = requests;
    view.login = typeof answer?.login === 'string' ? answer.login : null;
    // The last request answered: the dialog leaves, so the run it stood over
    // is in view again. With others waiting it stays, and none is selected.
    const answered = view.answered;
    view.answered = null;
    if (answered !== null && requests.length === 0) {
      closeWriteRequestReview();
      const host = getChipElement()?.closest('.ctc-anchor');
      if (host instanceof HTMLElement) showToast(host, answered);
      return;
    }
    reselect();
  }
  render();
}

/**
 * After a listing: drop a selection that left it, saying so, and select the
 * first request only for an open that named none.
 */
function reselect() {
  const requests = view.requests ?? [];
  if (view.selected && !requests.some((r) => r.id === view.selected)) {
    view.selected = null;
    view.card = null;
    view.vacated ??= GONE_SENTENCE;
    view.status ??= { tone: 'notice', text: GONE_SENTENCE };
  }
  if (!view.selected && view.autoPick && requests.length) view.selected = requests[0].id;
  if (view.selected) view.autoPick = false;
  if (view.selected && view.cardFor !== view.selected) void readCard(view.selected);
}

/**
 * Select *id* and read its card.
 * @param {string} id
 * @param {boolean} [asked]  a caller named it: say so when it is not listed
 */
function select(id, asked = false) {
  if (view.requests && !view.requests.some((r) => r.id === id)) {
    if (asked) {
      view.status = { tone: 'notice', text: GONE_SENTENCE };
      if (!view.selected) view.vacated = GONE_SENTENCE;
    }
    render();
    return;
  }
  if (id === view.selected) return;
  view.selected = id;
  view.autoPick = false;
  view.vacated = null;
  view.status = null;
  if (view.requests) void readCard(id);
  render();
}

/** @param {string} id */
async function readCard(id) {
  const token = cardReads.begin();
  view.cardFor = id;
  view.card = null;
  view.cardProblem = null;
  /** @type {RequestCard|null} */
  let card = null;
  /** @type {string|null} */
  let problem = null;
  try {
    card = /** @type {RequestCard} */ (await targetRequest(`${BASE}/requests/${id}`));
  } catch (err) {
    problem = refusalText(err);
  }
  if (!token.isCurrent() || !ui || view.selected !== id) return;
  view.card = card;
  view.cardProblem = problem;
  render();
}

/* ---- answers ---- */

/** The refusals of an approval that say the card on screen no longer holds. */
const CARD_IS_OLD = new Set(['stopped_since', 'request_changed']);

/**
 * Approve or decline the selected request; every answer re-reads the listing
 * and the chip. An approval carries the `view_id` of the card on screen. When a
 * stop or a changed request has made that card old, nothing stays selected: the
 * operator selects the request again and reads a new card, so a second press
 * approves nothing.
 * @param {'approve'|'decline'} kind
 */
async function answer(kind) {
  const id = view.selected;
  if (!ui || !id || view.sending) return;
  const mine = life;
  const request = view.requests?.find((r) => r.id === id);
  const name = request ? requestLine(request).title : 'The request';
  const sessionId = getState()?.session_id;
  const session = sessionId ? { session_id: sessionId } : {};
  view.sending = kind;
  view.status = null;
  render();
  try {
    if (kind === 'approve') {
      const json = { request_id: id, view_id: view.card?.view_id ?? null, ...session };
      await targetRequest(BASE, { method: 'POST', json });
    } else {
      await targetRequest(`${BASE}/requests/${id}/decline`, { method: 'POST', json: session });
    }
    if (!mine.isCurrent()) return;
    const done =
      kind === 'approve'
        ? `Approved ${name}: it may write inside the ranges approved.`
        : `Declined ${name}: the program stops waiting.`;
    view.status = { tone: 'done', text: done };
    view.vacated = done;
    view.selected = null;
    view.card = null;
    view.answered = kind === 'approve' ? `Approved ${name}` : `Declined ${name}`;
  } catch (err) {
    if (!mine.isCurrent()) return;
    const text = refusalText(err);
    view.status = { tone: 'refused', text };
    if (err instanceof TargetRequestError && CARD_IS_OLD.has(err.detail?.reason ?? '')) {
      view.selected = null;
      view.card = null;
      view.vacated = text;
    }
  }
  view.sending = null;
  render();
  void refetch();
  await readListing();
}

/* ---- render ---- */

/** Paint the dialog from {@link view}. */
function render() {
  if (!ui) return;
  const requests = view.requests ?? [];
  const selected = requests.find((r) => r.id === view.selected) ?? null;
  ui.sub.textContent =
    view.requests === null
      ? ''
      : `${counted(requests.length, 'request')} waiting` + (view.login ? ` for ${view.login}` : '');
  renderList(requests);
  renderDetail(selected);
  ui.sentence.textContent = selected ? approveSentence(selected) : '';
  ui.status.textContent = view.status?.text ?? '';
  ui.status.hidden = !view.status;
  if (view.status) ui.status.dataset.tone = view.status.tone;
  const card = view.card && view.card.id === view.selected ? view.card : null;
  ui.approve.disabled = Boolean(view.sending) || card?.approvable !== true;
  ui.approve.textContent = view.sending === 'approve' ? APPROVING_SENTENCE : 'Approve';
  ui.decline.disabled = Boolean(view.sending) || !selected;
  ui.decline.textContent = view.sending === 'decline' ? DECLINING_SENTENCE : 'Decline';
}

/** @param {RequestCard[]} requests */
function renderList(requests) {
  if (!ui) return;
  const lines = requests.map((r) => ({ id: r.id, ...requestLine(r) }));
  const key = JSON.stringify([view.requests === null, view.listProblem, view.selected, lines]);
  if (key === ui.drawn.list) return;
  ui.drawn.list = key;
  const { list } = ui;
  const focused = /** @type {HTMLElement|null} */ (
    document.activeElement?.closest('.wa-review-item') ?? null
  );
  const refocus = focused && list.contains(focused) ? focused.dataset.request : null;
  const scrolled = list.scrollTop;
  if (view.requests === null) {
    if (view.listProblem) {
      renderState(list, {
        icon: 'triangle-alert',
        message: 'The write requests cannot be read',
        detail: view.listProblem,
      });
    } else {
      renderState(list, { loading: true, message: 'Reading write requests' });
    }
    return;
  }
  /** @type {HTMLElement[]} */
  const rows = lines.map((line) => {
    const item = button('wa-review-item');
    item.dataset.request = line.id;
    item.setAttribute('aria-current', String(line.id === view.selected));
    item.append(
      el('span', 'wa-review-item-title', line.title),
      el('span', 'wa-review-item-facts', line.facts),
      el('span', 'wa-review-item-left', line.left)
    );
    item.addEventListener('click', () => select(line.id));
    return item;
  });
  if (view.listProblem) {
    const notice = el('p', 'wa-review-list-problem', `${STALE_LIST_SENTENCE} ${view.listProblem}`);
    notice.setAttribute('role', 'status');
    rows.unshift(notice);
  }
  list.replaceChildren(...rows);
  list.scrollTop = scrolled;
  if (refocus) {
    const again = list.querySelector(`[data-request="${CSS.escape(refocus)}"]`);
    (again instanceof HTMLElement ? again : ui.dialog).focus({ preventScroll: true });
  }
}

/** @param {RequestCard|null} selected */
function renderDetail(selected) {
  if (!ui) return;
  const card = view.card && view.card.id === view.selected ? view.card : null;
  const state = card ? 'card' : view.cardProblem ? 'problem' : selected ? 'reading' : 'none';
  const none = view.requests !== null && view.requests.length === 0;
  const key = JSON.stringify([view.selected, state, view.requests === null, none, view.vacated]);
  if (key === ui.drawn.detail) return;
  ui.drawn.detail = key;
  const { detail } = ui;
  const why = view.vacated ? { detail: view.vacated } : {};
  if (card) {
    detail.replaceChildren(renderRequestCard(card));
  } else if (selected && view.cardProblem) {
    renderState(detail, {
      icon: 'triangle-alert',
      message: 'This request cannot be read',
      detail: view.cardProblem,
    });
  } else if (selected) {
    renderState(detail, { loading: true, message: 'Reading current values' });
  } else if (none) {
    renderState(detail, { icon: 'check', message: NONE_WAITING_SENTENCE, ...why });
  } else if (view.requests !== null) {
    renderState(detail, { icon: 'clipboard-list', message: CHOOSE_SENTENCE, ...why });
  } else {
    detail.replaceChildren();
  }
  detail.scrollTop = 0;
}

/* ---- the panels' message ---- */

let listening = false;

/**
 * Open the dialog when a panel asks for it with {@link REVIEW_MESSAGE}.
 *
 * Only a message from the terminal's own origin whose sender *isPanelFrame*
 * names (a panel frame the terminal embeds, found by its window, never by a
 * value in the message) opens it; a `request_id` that is not an id drops the
 * message. Opening shows the requests and decides nothing: Approve and Decline
 * still need a person's click. Installed once.
 * @param {(source: MessageEventSource|null) => boolean} isPanelFrame
 */
export function listenForReviewMessages(isPanelFrame) {
  if (listening) return;
  listening = true;
  window.addEventListener('message', (event) => {
    if (event.origin !== window.location.origin) return;
    const data = event.data;
    if (!data || typeof data !== 'object' || data.type !== REVIEW_MESSAGE) return;
    const id = data.request_id ?? null;
    if (id !== null && !(typeof id === 'string' && REQUEST_ID.test(id))) return;
    if (!isPanelFrame(event.source)) return;
    openWriteRequestReview(id);
  });
}
