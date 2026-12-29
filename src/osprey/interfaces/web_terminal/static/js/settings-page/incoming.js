// @ts-check
/* OSPREY Web Terminal — Settings page: incoming change requests
 *
 * The admin's detail of the `incoming` row: the change requests waiting for a
 * decision and the accepted lines waiting for a pull request. Its words are
 * the served settings-changes copy.
 *
 * Every line shows its values, the marks the server computed, the assistant's
 * tag when the assistant drafted it, and its optional reason as quoted text.
 * The admin accepts or declines line by line; a strict line asks for its name
 * typed first, and a line whose base moved shows the marks it has now and is
 * accepted only when confirmed. "Accept all" takes the lines the server does
 * not mark as skipped, then names, line by line with its marks, each line it
 * left waiting and marks those rows. The accepted lines are prepared into one pull request
 * from a dialog that names each file and whether the line adds or replaces; with
 * no forge configured, the accepted lines say so and no Prepare is offered.
 */

import { fetchJSON } from '../api.js';
import { fadeOutOverlay } from '../modal-overlay.js';
import { mountSettingsDialog } from './dialog.js';
import {
  BASE,
  CONTROL_WORDS,
  changesOf,
  postAnswer,
  sentenceOf,
  subscribeDraft,
  unanswered,
  valueWord,
  loadRowLabels,
} from './draft.js';
import { registerSettingsDetail, textEl } from './page.js';
import { el } from '/design-system/js/dom.js';
import { hasDiff, lineLabel, textLineParts } from './diff.js';
import { safeLink } from './my-requests.js';

/** @typedef {import('./draft.js').ChangesOverview} ChangesOverview */

/**
 * One line of a request as the admin decides it.
 * @typedef {import('./draft.js').DraftLine & {
 *   state: string,
 *   typed_name: string | null,
 *   accept_all_skips: boolean,
 *   refusal: string | null,
 *   decided_by: string | null,
 * }} IncomingLine
 */

/** @typedef {{ id: string, sender: string, created?: string, lines: IncomingLine[] }} IncomingRequest */

/**
 * One line "accept all" left waiting, with the marks that kept it back.
 * @typedef {{ request_id: string, line_id: string, marks: string[] }} SkippedLine
 */

/**
 * What one line's accept or decline has met so far.
 * @typedef {{
 *   moved?: { detail: string, base_fact: any, marks: string[] },
 *   typing?: boolean,
 *   typed?: string,
 *   declining?: boolean,
 *   reason?: string,
 *   error?: string,
 * }} LineState
 */

/** The states of a line already decided and still on its way to the files. */
const ON_THE_WAY = new Set(['accepted', 'preparing', 'in_pull_request']);

/** @param {ChangesOverview} changes @returns {Record<string, any>} */
function wordsOf(changes) {
  return /** @type {Record<string, any>} */ (changes.copy ?? {});
}

/**
 * A POST whose failure to reach the server reads as a refusal.
 * @param {string} url
 * @param {any} [json]
 */
function post(url, json) {
  return postAnswer(url, json).catch(unanswered);
}

/** @param {string} text @param {string} className */
function button(text, className) {
  const node = /** @type {HTMLButtonElement} */ (el('button', `osprey-btn sm ${className}`));
  node.type = 'button';
  node.textContent = text;
  return node;
}

/** @param {string} text @param {boolean} pressed */
function chip(text, pressed) {
  const node = button(text, 'ghost incoming-chip');
  node.setAttribute('aria-pressed', pressed ? 'true' : 'false');
  return node;
}

/** @param {string} handle */
function channelOf(handle) {
  return handle.startsWith('limits:') ? handle.slice('limits:'.length) : null;
}

/** @type {import('./page.js').DetailRenderer} */
function renderIncoming(body, { overview }) {
  const changes = changesOf(overview);
  if (!changes) return;
  const copy = wordsOf(changes);
  const words = /** @type {Record<string, any>} */ (copy.incoming ?? {});
  const states = /** @type {Record<string, string>} */ (copy.states ?? {});
  const row = (Array.isArray(overview?.rows) ? overview.rows : []).find(
    (/** @type {any} */ r) => r?.id === 'incoming'
  );

  /** @type {IncomingRequest[]} */
  let requests = [];
  let loaded = false;
  /** @type {string | null} */
  let loadError = null;
  /** @type {string | null} */
  let note = null;
  /** The lines the last "accept all" left, by request and line id. @type {Map<string, SkippedLine>} */
  let skipped = new Map();
  let busy = false;
  const filters = { loosensOnly: false, byChannel: false };
  /** @type {Map<string, LineState>} */
  const lineStates = new Map();
  /** @type {Map<string, string>} */
  const labels = new Map();

  body.classList.add('incoming-view');

  /** @param {string} id @returns {LineState} */
  function stateOf(id) {
    let state = lineStates.get(id);
    if (!state) {
      state = {};
      lineStates.set(id, state);
    }
    return state;
  }

  /** @param {string[]} marks */
  function markSpans(marks) {
    return marks
      .map((mark) =>
        copy.marks?.[mark] ? textEl(copy.marks[mark], `mark mark-${mark}`, 'span') : null
      )
      .filter((node) => node !== null);
  }

  /** @param {IncomingLine} line */
  function shown(line) {
    if (filters.loosensOnly && !(line.marks ?? []).includes('loosens')) return false;
    if (filters.byChannel && channelOf(line.handle) === null) return false;
    return true;
  }

  /** @param {Array<{ request: IncomingRequest, line: IncomingLine }>} pairs */
  function ordered(pairs) {
    if (!filters.byChannel) return pairs;
    return [...pairs].sort((a, b) =>
      String(channelOf(a.line.handle)).localeCompare(String(channelOf(b.line.handle)))
    );
  }

  /** @param {(line: IncomingLine) => boolean} keep */
  function pairsWhere(keep) {
    /** @type {Array<{ request: IncomingRequest, line: IncomingLine }>} */
    const out = [];
    for (const request of requests) {
      for (const line of request.lines ?? []) if (keep(line)) out.push({ request, line });
    }
    return out;
  }

  /** The values and the facts every line shows. @param {IncomingRequest} request @param {IncomingLine} line */
  function lineHead(request, line) {
    const top = el('div', 'top');
    top.appendChild(textEl(lineLabel(line, labels), 'lbl', 'span'));
    const vals = `${line.old_word ?? valueWord(line.old)} → ${line.new_word ?? valueWord(line.new)}`;
    if (!hasDiff(line)) top.appendChild(textEl(vals, 'vals mono', 'span'));
    if (line.reach) top.appendChild(textEl(line.reach, 'reach sec', 'span'));
    top.appendChild(textEl(request.sender, 'sender', 'span'));
    const sub = el('div', 'sub');
    sub.append(...markSpans(line.marks ?? []));
    if (line.drafted_by === 'assistant') sub.appendChild(textEl(copy.drafted, 'tag ai', 'span'));
    const parts = [top, sub];
    parts.push(...textLineParts(line, copy.pull_request?.entry?.read_by));
    if (line.reason) parts.push(textEl(`“${line.reason}”`, 'reason-quote'));
    return parts;
  }

  /** @param {string} requestId @param {string} lineId */
  function skipKey(requestId, lineId) {
    return `${requestId}\u0000${lineId}`;
  }

  /** @param {any} items @returns {Map<string, SkippedLine>} */
  function skippedOf(items) {
    /** @type {Map<string, SkippedLine>} */
    const out = new Map();
    for (const item of Array.isArray(items) ? items : []) {
      if (typeof item?.request_id !== 'string' || typeof item?.line_id !== 'string') continue;
      out.set(skipKey(item.request_id, item.line_id), {
        request_id: item.request_id,
        line_id: item.line_id,
        marks: Array.isArray(item.marks) ? item.marks.map(String) : [],
      });
    }
    return out;
  }

  /**
   * The lines the last "accept all" left that still wait, each by its label
   * and the marks it carries.
   * @param {Array<{ request: IncomingRequest, line: IncomingLine }>} waiting
   */
  function skippedList(waiting) {
    const left = waiting.filter(({ request, line }) => skipped.has(skipKey(request.id, line.id)));
    if (!left.length) return null;
    const list = el('div', 'incoming-skipped');
    if (typeof words.accept_all_left === 'string' && words.accept_all_left) {
      list.appendChild(textEl(words.accept_all_left, 'lbl'));
    }
    for (const { request, line } of left) {
      const item = /** @type {SkippedLine} */ (skipped.get(skipKey(request.id, line.id)));
      const entry = el('div', 'line skipped-line');
      entry.dataset.line = line.id;
      entry.append(textEl(lineLabel(line, labels), 'lbl', 'span'), ...markSpans(item.marks));
      list.appendChild(entry);
    }
    return list;
  }

  /** @param {IncomingRequest} request @param {IncomingLine} line */
  function waitingRow(request, line) {
    const state = stateOf(line.id);
    const node = el('div', 'sl');
    if (skipped.has(skipKey(request.id, line.id))) node.classList.add('skipped');
    node.dataset.handle = line.handle;
    node.dataset.line = line.id;
    node.append(...lineHead(request, line));

    if (line.refusal) node.appendChild(textEl(line.refusal, 'line warn refusal'));
    if (state.moved) {
      const moved = el('div', 'moved');
      moved.append(textEl(words.changed_since, 'warn', 'span'), ...markSpans(state.moved.marks));
      node.appendChild(moved);
    }
    if (state.error) node.appendChild(textEl(state.error, 'line warn line-error'));

    const acts = el('div', 'acts');
    // A pressed Accept, a moved line and a line "accept all" left ask for the name.
    const asking = Boolean(
      state.typing || state.moved || skipped.has(skipKey(request.id, line.id))
    );
    if (!line.refusal) {
      if (line.typed_name && asking) {
        const name = /** @type {HTMLInputElement} */ (el('input', 'osprey-field-input typed-name'));
        name.placeholder = words.type_name;
        name.value = state.typed ?? '';
        name.addEventListener('input', () => {
          state.typed = name.value;
        });
        acts.appendChild(name);
      }
      const acceptWord = state.moved
        ? words.confirm_again
        : line.typed_name && !asking
          ? words.accept_typed
          : words.accept;
      const accept = button(acceptWord, 'primary accept');
      accept.disabled = busy;
      accept.addEventListener('click', () => {
        if (line.typed_name && !asking) {
          state.typing = true;
          redraw();
          return;
        }
        void acceptLine(request, line);
      });
      acts.appendChild(accept);
    }
    if (state.declining) {
      const reason = /** @type {HTMLInputElement} */ (
        el('input', 'osprey-field-input decline-reason')
      );
      reason.placeholder = `${words.decline_reason} ${copy.tray?.optional ?? ''}`.trim();
      reason.setAttribute('aria-label', reason.placeholder);
      reason.value = state.reason ?? '';
      reason.addEventListener('input', () => {
        state.reason = reason.value;
      });
      acts.appendChild(reason);
    }
    const decline = button(words.decline, 'ghost decline');
    decline.disabled = busy;
    decline.addEventListener('click', () => {
      if (!state.declining) {
        state.declining = true;
        redraw();
        return;
      }
      void declineLine(request, line);
    });
    acts.appendChild(decline);
    node.appendChild(acts);
    return node;
  }

  /** @param {IncomingRequest} request @param {IncomingLine} line */
  function decidedRow(request, line) {
    const node = el('div', 'sl decided');
    node.dataset.handle = line.handle;
    node.dataset.line = line.id;
    node.append(...lineHead(request, line));
    node.appendChild(textEl(states[line.state] ?? line.state, 'state', 'div'));
    return node;
  }

  /** @param {IncomingRequest} request @param {IncomingLine} line */
  async function acceptLine(request, line) {
    const state = stateOf(line.id);
    busy = true;
    state.error = undefined;
    redraw();
    /** @type {Record<string, any>} */
    const json = { request_id: request.id, line_id: line.id, typed_name: state.typed ?? '' };
    if (state.moved) json.base_fact = state.moved.base_fact;
    const answer = await post(`${BASE}/admin/accept`, json);
    busy = false;
    if (answer.ok) {
      lineStates.delete(line.id);
    } else if (answer.body?.moved) {
      state.moved = {
        detail: sentenceOf(answer.body, String(answer.status)),
        base_fact: answer.body.base_fact,
        marks: Array.isArray(answer.body.marks) ? answer.body.marks : [],
      };
    } else {
      state.error = sentenceOf(answer.body, String(answer.status));
    }
    await reload();
  }

  /** @param {IncomingRequest} request @param {IncomingLine} line */
  async function declineLine(request, line) {
    const state = stateOf(line.id);
    busy = true;
    state.error = undefined;
    redraw();
    const answer = await post(`${BASE}/admin/decline`, {
      request_id: request.id,
      line_id: line.id,
      reason: (state.reason ?? '').trim(),
    });
    busy = false;
    if (answer.ok) lineStates.delete(line.id);
    else state.error = sentenceOf(answer.body, String(answer.status));
    await reload();
  }

  async function acceptAll() {
    busy = true;
    note = null;
    skipped = new Map();
    redraw();
    const answer = await post(`${BASE}/admin/accept-all`);
    busy = false;
    if (answer.ok) {
      const accepted = Array.isArray(answer.body?.accepted) ? answer.body.accepted.length : 0;
      note = `${accepted} ${states.accepted}`;
      skipped = skippedOf(answer.body?.skipped);
    } else {
      note = sentenceOf(answer.body, String(answer.status));
    }
    await reload();
  }

  /**
   * The prepare dialog: each accepted line's file and whether it adds or
   * replaces, or the server's sentence when it refuses the preview.
   * @param {Array<{ request: IncomingRequest, line: IncomingLine }>} accepted
   */
  async function prepare(accepted) {
    const refs = accepted.map(({ request, line }) => ({
      request_id: request.id,
      line_id: line.id,
    }));
    const overlay = el('div', 'settings-review-overlay');
    const dialog = el('div', 'settings-review-dialog incoming-prepare');
    dialog.setAttribute('role', 'dialog');
    dialog.setAttribute('aria-modal', 'true');
    const heading = textEl(words.prepare, 'settings-confirm-title');
    heading.id = 'settings-prepare-title';
    dialog.setAttribute('aria-labelledby', heading.id);
    dialog.appendChild(heading);
    const list = el('div', 'prepare-files');
    const said = textEl('', 'line warn prepare-error');
    said.hidden = true;
    const actions = el('div', 'settings-review-actions');
    const cancel = button(CONTROL_WORDS.cancel, 'ghost');
    const go = button(words.prepare, 'primary prepare-go');
    go.disabled = true;
    actions.append(cancel, go);
    dialog.append(list, said, actions);
    overlay.appendChild(dialog);
    const close = () => fadeOutOverlay(overlay);
    cancel.addEventListener('click', close);
    overlay.addEventListener('keydown', (event) => {
      if (/** @type {KeyboardEvent} */ (event).key === 'Escape') close();
    });
    mountSettingsDialog(overlay);

    /** @param {string} sentence */
    const refuse = (sentence) => {
      said.textContent = sentence;
      said.hidden = false;
      go.disabled = true;
    };

    const preview = await post(`${BASE}/admin/preview`, { lines: refs });
    if (!preview.ok) {
      refuse(sentenceOf(preview.body, String(preview.status)));
      go.hidden = true;
      cancel.focus();
      return;
    }
    const sections = copy.pull_request?.sections ?? {};
    for (const seen of Array.isArray(preview.body?.lines) ? preview.body.lines : []) {
      const entry = el('div', 'line prepare-file');
      entry.append(
        textEl(String(seen.file ?? ''), 'file mono', 'span'),
        textEl(sections[seen.change] ?? String(seen.change ?? ''), 'change', 'span'),
        textEl(String(seen.label ?? ''), 'lbl', 'span')
      );
      if (seen.moved) entry.appendChild(textEl(words.changed_since, 'warn', 'span'));
      if (seen.refusal) entry.appendChild(textEl(String(seen.refusal), 'warn', 'span'));
      list.appendChild(entry);
    }
    go.disabled = false;
    go.focus();
    go.addEventListener('click', async () => {
      go.disabled = true;
      said.hidden = true;
      const answer = await post(`${BASE}/admin/prepare`, { lines: refs });
      if (!answer.ok) {
        refuse(sentenceOf(answer.body, String(answer.status)));
        await reload();
        return;
      }
      go.hidden = true;
      const url = safeLink(answer.body?.url);
      if (url) {
        const link = /** @type {HTMLAnchorElement} */ (
          el('a', 'osprey-btn sm primary prepare-open')
        );
        link.href = url;
        link.target = '_blank';
        link.rel = 'noopener';
        link.textContent = words.open;
        actions.appendChild(link);
      }
      await reload();
    });
  }

  /**
   * The sentence naming the missing setup when no forge is configured, else
   * null: with no forge there is nothing to prepare, so no Prepare is offered.
   * @returns {string | null}
   */
  function noForge() {
    if (changes?.forge_configured !== false) return null;
    return typeof changes.no_forge === 'string' && changes.no_forge
      ? changes.no_forge
      : (copy.no_forge ?? '');
  }

  function redraw() {
    if (!body.isConnected && loaded) return;
    body.replaceChildren();
    if (loadError) {
      body.appendChild(textEl(loadError, 'line warn'));
      return;
    }
    if (!loaded) return;

    const waiting = pairsWhere((line) => line.state === 'sent');
    const accepted = pairsWhere((line) => line.state === 'accepted');
    const onTheWay = pairsWhere((line) => ON_THE_WAY.has(line.state));

    if (!waiting.length && !onTheWay.length) {
      const empty = typeof row?.value === 'string' && row.value ? row.value : null;
      if (empty) body.appendChild(textEl(empty, 'line sec empty'));
      return;
    }

    const bar = el('div', 'incoming-bar');
    const loosens = chip(words.loosens_only, filters.loosensOnly);
    loosens.addEventListener('click', () => {
      filters.loosensOnly = !filters.loosensOnly;
      redraw();
    });
    const channels = chip(words.by_channel, filters.byChannel);
    channels.addEventListener('click', () => {
      filters.byChannel = !filters.byChannel;
      redraw();
    });
    bar.append(loosens, channels);
    const takes = waiting.filter(
      ({ line }) => !line.accept_all_skips && !line.typed_name && !line.refusal
    );
    if (takes.length) {
      const all = button(words.accept_all, 'primary accept-all');
      all.disabled = busy;
      all.addEventListener('click', () => void acceptAll());
      bar.appendChild(all);
    }
    body.appendChild(bar);
    if (note) body.appendChild(textEl(note, 'line sec incoming-note'));
    const left = skippedList(waiting);
    if (left) body.appendChild(left);

    const list = el('div', 'incoming-lines');
    for (const { request, line } of ordered(waiting.filter(({ line }) => shown(line)))) {
      list.appendChild(waitingRow(request, line));
    }
    body.appendChild(list);

    if (onTheWay.length) {
      const way = el('div', 'incoming-accepted');
      if (accepted.length) {
        const head = el('div', 'accepted-head');
        head.appendChild(textEl(`${words.accepted_waiting}: ${accepted.length}`, 'lbl', 'span'));
        way.appendChild(head);
        const missing = noForge();
        if (missing) {
          way.appendChild(textEl(missing, 'line sec no-forge'));
        } else {
          const prep = button(words.prepare, 'primary prepare');
          prep.disabled = busy;
          prep.addEventListener('click', () => void prepare(accepted));
          head.appendChild(prep);
        }
      }
      for (const { request, line } of ordered(onTheWay.filter(({ line }) => shown(line)))) {
        way.appendChild(decidedRow(request, line));
      }
      body.appendChild(way);
    }
  }

  async function reload() {
    try {
      const data = await fetchJSON(`${BASE}/admin/incoming`);
      requests = Array.isArray(data?.requests) ? data.requests : [];
      loadError = null;
    } catch (err) {
      loadError = err instanceof Error ? err.message : String(err);
    }
    loaded = true;
    redraw();
  }

  const stop = subscribeDraft(() => {
    if (!body.isConnected) {
      stop();
      return;
    }
    void reload();
  });
  void reload();
  loadRowLabels(labels, () => {
    if (body.isConnected) redraw();
  });
}

registerSettingsDetail('incoming', renderIncoming);
