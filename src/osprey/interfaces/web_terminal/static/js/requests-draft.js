// @ts-check
/* OSPREY Web Terminal — the Requests dialog's Draft with agent panel.
 *
 * A receiver with a tracker asks the agent for a proposed tracker issue on
 * one request: optional instructions, then Draft. The proposal comes back as
 * an editable title, body and labels, with the tracker item it may duplicate;
 * Confirm posts the edited fields as the request's issue, Draft again asks
 * anew, Discard drops it.
 *
 * Load-bearing properties, each easy to undo by accident:
 *
 *   1. ONLY CONFIRM WRITES. Draft writes nothing on the server, and Discard
 *      sends nothing at all; Confirm sends the fields as edited, never the
 *      agent's originals.
 *   2. THE NEWEST DRAFT WINS. Each request's drafts run through one
 *      `createLatestRequest`: Draft again aborts the pending draft, Discard
 *      and closing the dialog retire it, so a late answer never lands.
 *   3. A FAILED DRAFT CHANGES NOTHING. A refusal or a 503 shows its line in
 *      the panel and leaves the request, its thread and any draft on screen
 *      as they were.
 *   4. STATE OUTLIVES A REDRAW. The detail is rebuilt on every refresh, so the
 *      instructions, the edited fields and the busy mark are kept per request
 *      here and drawn again from that.
 *   5. THE DIALOG DECIDES WHETHER IT SHOWS. The panel is drawn only when
 *      `callerMay` offers `draft`; a permanently refused issue offers it again,
 *      and the button then reads Draft again.
 *
 * Its buttons carry `data-draft`, never `data-action`: they are not foot
 * actions.
 */

import { createLatestRequest } from '/design-system/js/latest-request.js';

import { ACTION_LABELS, ALREADY_ANSWERED, REASON_LINES } from './requests-client.js';
import { externalLink } from './requests-change.js';

/**
 * @typedef {import('./requests-client.js').RequestsClient} RequestsClient
 * @typedef {import('./requests-client.js').RequestsResult} RequestsResult
 */

/** The panel's heading. */
export const DRAFT_HEADING = 'Draft with agent';
/** The instructions field's caption. */
export const NOTE_LABEL = 'Instructions for the agent (optional)';
/** The instructions field's placeholder. */
export const NOTE_PLACEHOLDER = 'What the issue should stress, or leave out';
/** The Draft button while the agent writes. */
export const DRAFTING = 'Drafting…';
/** The Confirm button while the issue is sent. */
export const CONFIRMING = 'Confirming…';
/** The line while a draft is written, which can take up to two minutes. */
export const SAY_DRAFTING = 'The agent is writing a draft. This can take up to 2 minutes.';
/** What the draft says before Confirm. */
export const SAY_REVIEW = 'Nothing is posted until you confirm.';
/** The words before the tracker item the draft may duplicate. */
export const DUPLICATE_PREFIX = 'Possibly a duplicate of ';
/** The thread's line between Confirm and the posted issue. */
export const POSTING = 'Posting…';
/** Under it while waiting: the record service's issue pass runs once a minute. */
export const POSTING_WHEN = 'The record service posts it on its next pass, once a minute.';
/** That line once the dialog stopped waiting for the post. */
export const POST_LATE = 'Not posted yet. Reopen the request later for the link.';
/** The button labels of the panel. */
export const DRAFT_LABELS = Object.freeze({
  draft: ACTION_LABELS.draft,
  again: 'Draft again',
  confirm: 'Confirm',
  discard: 'Discard',
});

/**
 * The proposal as the receiver edits it.
 *
 * @typedef {object} DraftFields
 * @property {string} title
 * @property {string} body
 * @property {string} labels comma-separated, as typed
 * @property {string} duplicate the possible duplicate's `http(s)` URL, or `''`
 */

/**
 * One request's panel state.
 *
 * @typedef {object} DraftState
 * @property {string} note the typed instructions
 * @property {DraftFields | null} fields the draft on screen, if any
 * @property {'' | 'draft' | 'confirm'} busy what is in flight
 * @property {string} line the last failure's line, or `''`
 */

/**
 * @typedef {object} DraftPanelOptions
 * @property {RequestsClient} client
 * @property {(id: string) => void} redraw draw the detail again, when `id` is selected
 * @property {() => boolean} [isOpen] whether the dialog is still open
 * @property {(id: string, result: RequestsResult) => void | Promise<void>} onIssue
 *   a Confirm's answer, success or a lost race (`already_answered`), for the
 *   dialog to merge and redraw from
 */

/**
 * @typedef {object} DraftPanel
 * @property {(request: Record<string, any>) => HTMLElement} render the panel for `request`
 * @property {(id: string) => void} drop retire `id`'s draft and forget its state
 * @property {() => void} dropAll retire every draft, as on closing the dialog
 */

/**
 * Build the Draft with agent panel of one dialog.
 *
 * @param {DraftPanelOptions} options
 * @returns {DraftPanel}
 */
export function createDraftPanel(options) {
  const { client, redraw, onIssue } = options;
  const isOpen = options.isOpen ?? (() => true);
  /** @type {Map<string, DraftState>} */
  const states = new Map();
  /** @type {Map<string, ReturnType<typeof createLatestRequest>>} */
  const latest = new Map();

  /** @param {string} id */
  function stateOf(id) {
    let state = states.get(id);
    if (!state) {
      state = { note: '', fields: null, busy: '', line: '' };
      states.set(id, state);
    }
    return state;
  }

  /** @param {string} id */
  function latestOf(id) {
    let one = latest.get(id);
    if (!one) {
      one = createLatestRequest();
      latest.set(id, one);
    }
    return one;
  }

  /** @param {string} id */
  async function draft(id) {
    const state = stateOf(id);
    if (state.busy === 'confirm') return;
    const token = latestOf(id).begin();
    state.busy = 'draft';
    state.line = '';
    redraw(id);
    const result = await client.draft(id, state.note, { signal: token.signal });
    if (!token.isCurrent() || !isOpen()) return;
    state.busy = '';
    if (result.ok) {
      state.fields = fieldsOf(result.data);
    } else {
      state.line = result.message;
    }
    redraw(id);
  }

  /** @param {string} id */
  async function confirm(id) {
    const state = stateOf(id);
    const fields = state.fields;
    if (!fields || state.busy) return;
    const title = fields.title.trim();
    if (!title) {
      state.line = REASON_LINES.title_required;
      redraw(id);
      return;
    }
    state.busy = 'confirm';
    state.line = '';
    redraw(id);
    const result = await client.issue(id, {
      title,
      body: fields.body,
      labels: labelsOf(fields.labels),
    });
    state.busy = '';
    if (!isOpen()) return;
    if (result.ok || (result.reason === ALREADY_ANSWERED && result.request)) {
      drop(id);
      await onIssue(id, result);
      return;
    }
    state.line = result.message;
    redraw(id);
  }

  /** @param {string} id */
  function drop(id) {
    latest.get(id)?.cancel();
    latest.delete(id);
    states.delete(id);
  }

  function dropAll() {
    for (const id of [...latest.keys()]) drop(id);
    states.clear();
  }

  /** @param {Record<string, any>} request */
  function render(request) {
    const id = String(request.id);
    const state = stateOf(id);
    const host = element('div', 'rq-draft');
    host.append(element('div', 'rq-section', DRAFT_HEADING));

    const note = document.createElement('textarea');
    note.dataset.draftField = 'note';
    note.placeholder = NOTE_PLACEHOLDER;
    note.value = state.note;
    note.addEventListener('input', () => {
      state.note = note.value;
    });
    host.append(field(NOTE_LABEL, note));

    const fields = state.fields;
    if (fields) {
      const title = document.createElement('input');
      title.type = 'text';
      title.dataset.draftField = 'title';
      title.value = fields.title;
      title.addEventListener('input', () => {
        fields.title = title.value;
      });
      const body = document.createElement('textarea');
      body.className = 'rq-draft-body';
      body.dataset.draftField = 'body';
      body.value = fields.body;
      body.addEventListener('input', () => {
        fields.body = body.value;
      });
      const labels = document.createElement('input');
      labels.type = 'text';
      labels.dataset.draftField = 'labels';
      labels.placeholder = 'Comma-separated';
      labels.value = fields.labels;
      labels.addEventListener('input', () => {
        fields.labels = labels.value;
      });
      host.append(field('Title', title), field('Body', body), field('Labels', labels));
      if (fields.duplicate) {
        const line = element('div', 'rq-draft-duplicate', DUPLICATE_PREFIX);
        line.append(externalLink(fields.duplicate, fields.duplicate));
        host.append(line);
      }
    }

    const say = state.line
      ? state.line
      : state.busy === 'draft'
        ? SAY_DRAFTING
        : fields
          ? SAY_REVIEW
          : '';
    if (say) {
      const line = element('span', 'rq-say', say);
      line.setAttribute('role', 'status');
      if (state.line) line.classList.add('flash');
      host.append(line);
    }

    const row = element('div', 'rq-actions rq-draft-actions');
    const anew = fields !== null || Boolean(request.issue);
    if (fields) {
      row.append(
        button('confirm', state.busy === 'confirm' ? CONFIRMING : DRAFT_LABELS.confirm, true, () =>
          confirm(id)
        )
      );
    }
    const drafting = state.busy === 'draft';
    const again = button(
      anew ? 'again' : 'draft',
      drafting ? DRAFTING : anew ? DRAFT_LABELS.again : DRAFT_LABELS.draft,
      !fields,
      () => draft(id)
    );
    if (drafting) again.setAttribute('aria-busy', 'true');
    row.append(again);
    if (fields || drafting) {
      // Discard stays live while a draft is written: it is how to stop waiting.
      const discard = button('discard', DRAFT_LABELS.discard, false, () => {
        drop(id);
        redraw(id);
      });
      discard.disabled = state.busy === 'confirm';
      row.append(discard);
    }
    for (const b of row.querySelectorAll('button')) {
      if (b.dataset.draft !== 'discard') b.disabled = state.busy !== '';
    }
    host.append(row);
    return host;
  }

  return { render, drop, dropAll };
}

/**
 * Whether `request`'s confirmed issue is still to be posted: it has one, and
 * posting it has given neither a link nor a refusal for good.
 *
 * @param {Record<string, any>} request
 */
export function postPending(request) {
  const issue = request.issue;
  if (!issue || typeof issue !== 'object') return false;
  const posted = request.posted && typeof request.posted === 'object' ? request.posted : null;
  if (!posted) return true;
  return !(typeof posted.url === 'string' && posted.url) && posted.permanent !== true;
}

/**
 * The thread's line for an issue confirmed but not yet posted; none otherwise.
 * Past the dialog's wait it says the link did not arrive.
 *
 * @param {Record<string, any>} request
 * @param {boolean} [overdue] the dialog stopped waiting for the post
 * @returns {HTMLElement[]}
 */
export function postingLine(request, overdue = false) {
  if (!postPending(request)) return [];
  if (overdue) return [element('div', 'rq-ev rq-posting', POST_LATE)];
  return [
    element('div', 'rq-ev rq-posting', POSTING),
    element('div', 'rq-ev rq-posting-when', POSTING_WHEN),
  ];
}

/** How often a confirmed issue's request is read again until it is posted. */
export const POST_POLL_MS = 3000;
/** How long that goes on: two of the record service's one-minute passes, and margin. */
export const POST_WAIT_MS = 150_000;

/**
 * The wait for a confirmed issue's link: the drawn request is read again until
 * its issue is posted or refused for good, or the wait is over. One timer, for
 * the drawn request only.
 *
 * @param {{
 *   shown: (id: string) => boolean,
 *   read: (id: string) => Promise<Record<string, any> | undefined>,
 *   redraw: (id: string) => void,
 * }} deps `shown` says whether the request is still the one drawn; `read`
 *   reads it again (and draws it); `redraw` draws it once more.
 */
export function postWatch({ shown, read, redraw }) {
  /** @type {Map<string, number>} when the wait for each issue began (ms) */
  const since = new Map();
  /** @type {ReturnType<typeof setTimeout> | null} */
  let timer = null;

  /** @param {Record<string, any>} request */
  function overdue(request) {
    const from = since.get(request.id);
    return from !== undefined && Date.now() - from >= POST_WAIT_MS;
  }

  /** @param {Record<string, any>} request */
  function watch(request) {
    const id = request.id;
    if (!postPending(request)) {
      since.delete(id);
      return;
    }
    if (!since.has(id)) since.set(id, Date.now());
    if (timer !== null || overdue(request)) return;
    timer = setTimeout(async () => {
      timer = null;
      if (!shown(id)) return;
      const again = await read(id);
      if (!again || !postPending(again)) return;
      // Past the bound the thread says so: draw once more. A read that failed
      // drew nothing, so the next one is set from here.
      if (overdue(again)) redraw(id);
      else watch(again);
    }, POST_POLL_MS);
  }

  function stop() {
    if (timer !== null) clearTimeout(timer);
    timer = null;
  }

  return { watch, stop, overdue };
}

/**
 * The route's draft answer as editable fields.
 *
 * @param {any} data `{title, body, labels, duplicate_of}`
 * @returns {DraftFields}
 */
function fieldsOf(data) {
  const d = data && typeof data === 'object' ? data : {};
  /** @type {string[]} */
  const labels = Array.isArray(d.labels) ? d.labels.map(String) : [];
  return {
    title: typeof d.title === 'string' ? d.title : '',
    body: typeof d.body === 'string' ? d.body : '',
    labels: labels.filter((l) => l.trim()).join(', '),
    duplicate: safeUrl(d.duplicate_of),
  };
}

/**
 * The typed labels: comma-separated, blanks dropped.
 *
 * @param {string} typed
 * @returns {string[]}
 */
export function labelsOf(typed) {
  return typed
    .split(',')
    .map((l) => l.trim())
    .filter(Boolean);
}

/**
 * `value` when it is an `http(s)` URL, `''` otherwise, so no link is drawn
 * for anything else.
 *
 * @param {any} value
 */
function safeUrl(value) {
  const text = typeof value === 'string' ? value.trim() : '';
  if (!text) return '';
  try {
    const url = new URL(text);
    return url.protocol === 'http:' || url.protocol === 'https:' ? text : '';
  } catch {
    return '';
  }
}

/**
 * @param {string} caption
 * @param {HTMLElement} control
 */
function field(caption, control) {
  const label = document.createElement('label');
  label.className = 'rq-field';
  label.append(element('span', '', caption), control);
  return label;
}

/**
 * @param {string} kind the `data-draft` value
 * @param {string} text
 * @param {boolean} primary
 * @param {() => void | Promise<void>} onClick
 */
function button(kind, text, primary, onClick) {
  const node = document.createElement('button');
  node.type = 'button';
  node.className = `osprey-btn${primary ? ' primary' : ''}`;
  node.dataset.draft = kind;
  node.textContent = text;
  node.addEventListener('click', () => void onClick());
  return node;
}

/**
 * @param {string} tag
 * @param {string} className
 * @param {string} [text]
 */
function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
