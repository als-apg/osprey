// @ts-check
/* OSPREY Web Terminal — Settings page: your change requests
 *
 * The detail of the `requests` row: the change requests this login has sent
 * and where each line stands. Each line shows the setting, the value it
 * changes, the marks the server gave it, the "drafted by the assistant" tag,
 * its optional reason as quoted text, and its state: sent (with Withdraw),
 * withdrawn, accepted, declined (with the admin's reason, quoted, when one
 * was given), being prepared, or in a pull request (with a link to it, drawn
 * only for an http or https address). "Clear finished" removes the lines
 * that are done. The view follows the settings-changes refresh frame.
 *
 * The empty sentence is the changes copy's `requests_empty`, not the row's
 * (the row is hidden while the login has no requests).
 *
 * Every word is the served settings-changes copy (`changes.copy`), the labels
 * of the rows a login may propose and the values of the lines, apart from the
 * page-drawn CONTROL_WORDS.
 */

import { withPrefix } from '../api.js';
import {
  BASE,
  CONTROL_WORDS,
  changesOf,
  postAnswer,
  sentenceOf,
  subscribeDraft,
  valueWord,
  loadRowLabels,
} from './draft.js';
import { registerSettingsDetail, textEl } from './page.js';
import { el } from '/design-system/js/dom.js';
import { hasDiff, lineLabel, textLineParts } from './diff.js';

/**
 * The settings-changes words this view prints. `clear_finished` is drawn only
 * when served.
 * @typedef {{
 *   incoming: { open: string },
 *   pull_request?: { entry?: { read_by?: string } },
 *   drafted: string,
 *   marks: Record<string, string>,
 *   states: Record<string, string>,
 *   withdraw: string,
 *   requests_empty?: string,
 *   clear_finished?: string,
 * }} RequestsCopy
 */

/**
 * One line of a sent request as GET /mine serves it: the draft line, its
 * effective state, and from the decision holding it (when one does) who
 * decided, the reason given and the pull request's address.
 * @typedef {import('./draft.js').DraftLine & {
 *   state: string,
 *   decided_by?: string | null,
 *   decision_reason?: string | null,
 *   url?: string | null,
 * }} MineLine
 */

/** @typedef {{ id: string, created: string, lines: MineLine[] }} MineRequest */

/** The states a line is finished in: the ones "Clear finished" removes. */
const FINISHED = new Set(['withdrawn', 'declined', 'in_pull_request']);

/**
 * An address the page may link to: an absolute http or https URL, else null.
 * @param {unknown} url
 * @returns {string | null}
 */
export function safeLink(url) {
  if (typeof url !== 'string' || !url) return null;
  try {
    const parsed = new URL(url);
    return parsed.protocol === 'http:' || parsed.protocol === 'https:' ? url : null;
  } catch {
    return null;
  }
}

/** @param {string} text @param {string} className */
function quoted(text, className) {
  return textEl(`“${text}”`, `quote ${className}`, 'span');
}

/** @type {import('./page.js').DetailRenderer} */
function renderMyRequests(body, { overview }) {
  const changes = changesOf(overview);
  if (!changes) return;
  if (!changes.can_stage) {
    if (changes.no_tray) body.appendChild(textEl(changes.no_tray, 'line sec warn no-tray'));
    return;
  }
  const copy = /** @type {RequestsCopy} */ (/** @type {unknown} */ (changes.copy));
  /** @type {Map<string, string>} */
  const labels = new Map();
  /** @type {Map<string, string>} the refusal sentence under a line, by line id */
  const refusals = new Map();
  /** @type {MineRequest[]} */
  let requests = [];
  /** @type {string | null} */
  let error = null;
  let busy = false;

  const redraw = () => {
    body.replaceChildren();
    body.classList.add('my-requests');
    for (const request of requests) {
      const group = el('div', 'request');
      group.dataset.request = request.id;
      for (const line of request.lines) group.appendChild(lineRow(request, line));
      body.appendChild(group);
    }
    const lines = requests.flatMap((r) => r.lines);
    if (!lines.length && !error && copy.requests_empty) {
      body.appendChild(textEl(copy.requests_empty, 'line sec empty'));
    }
    if (copy.clear_finished && lines.some((l) => FINISHED.has(l.state))) {
      const acts = el('div', 'requests-acts');
      const clear = button(copy.clear_finished, 'osprey-btn sm clear-finished');
      clear.addEventListener('click', () => void act(() => postAnswer(`${BASE}/clear-finished`)));
      acts.appendChild(clear);
      body.appendChild(acts);
    }
    if (error) body.appendChild(textEl(error, 'line warn requests-error'));
  };

  /** @param {string} text @param {string} className */
  function button(text, className) {
    const b = /** @type {HTMLButtonElement} */ (el('button', className));
    b.type = 'button';
    b.textContent = text;
    b.disabled = busy;
    return b;
  }

  /** @param {MineRequest} request @param {MineLine} line */
  function lineRow(request, line) {
    const row = el('div', 'sl');
    row.dataset.line = line.id;
    row.dataset.state = line.state;

    const top = el('div', 'top');
    top.appendChild(textEl(lineLabel(line, labels), 'lbl', 'span'));
    if (!hasDiff(line)) {
      const next =
        line.new === null ? CONTROL_WORDS.removed : (line.new_word ?? valueWord(line.new));
      const was = line.old_word ?? valueWord(line.old);
      top.appendChild(textEl(`${was} → ${next}`, 'vals mono', 'span'));
    }
    if (line.reach) top.appendChild(textEl(line.reach, 'reach sec', 'span'));
    row.appendChild(top);
    row.append(...textLineParts(line, copy.pull_request?.entry?.read_by));

    const about = el('div', 'sub');
    for (const mark of line.marks ?? []) {
      if (copy.marks?.[mark])
        about.appendChild(textEl(copy.marks[mark], `mark mark-${mark}`, 'span'));
    }
    if (line.drafted_by === 'assistant') about.appendChild(textEl(copy.drafted, 'tag ai', 'span'));
    if (line.reason) about.appendChild(quoted(line.reason, 'reason'));
    if (about.childElementCount) row.appendChild(about);

    const status = el('div', 'sub status');
    status.appendChild(
      textEl(copy.states?.[line.state] ?? line.state, `state state-${line.state}`, 'span')
    );
    if (line.state === 'declined' && line.decision_reason) {
      status.appendChild(quoted(line.decision_reason, 'decline-reason'));
    }
    const href = line.state === 'in_pull_request' ? safeLink(line.url) : null;
    if (href) {
      const link = /** @type {HTMLAnchorElement} */ (el('a', 'pr-link'));
      link.href = href;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      link.textContent = copy.incoming.open;
      status.appendChild(link);
    }
    if (line.state === 'sent') {
      const withdraw = button(copy.withdraw, 'osprey-btn sm ghost withdraw');
      withdraw.addEventListener(
        'click',
        () =>
          void act(
            () => postAnswer(`${BASE}/withdraw`, { request_id: request.id, line_id: line.id }),
            line.id
          )
      );
      status.appendChild(withdraw);
    }
    row.appendChild(status);
    const refusal = refusals.get(line.id);
    if (refusal) row.appendChild(textEl(refusal, 'line warn refusal'));
    return row;
  }

  /**
   * Run one write, then read the requests again; a refusal lands under the
   * line it was about, or under the list.
   * @param {() => Promise<{ ok: boolean, body: any }>} write
   * @param {string} [lineId]
   */
  async function act(write, lineId) {
    if (busy) return;
    busy = true;
    refusals.clear();
    error = null;
    try {
      const answer = await write();
      if (!answer.ok) {
        const sentence = sentenceOf(answer.body, null);
        if (sentence && lineId) refusals.set(lineId, sentence);
        else error = sentence;
      }
    } catch {
      /* the read below draws what the server holds */
    } finally {
      busy = false;
    }
    await reload();
  }

  async function reload() {
    try {
      const response = await fetch(withPrefix(`${BASE}/mine`));
      /** @type {any} */
      let data = null;
      try {
        data = await response.json();
      } catch {
        data = null;
      }
      if (response.ok) requests = Array.isArray(data?.requests) ? data.requests : [];
      else error = sentenceOf(data, null);
    } catch {
      /* keep what is drawn */
    }
    if (body.isConnected) redraw();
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

registerSettingsDetail('requests', renderMyRequests);
