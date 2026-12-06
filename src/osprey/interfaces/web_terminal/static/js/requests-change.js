// @ts-check
/* OSPREY Web Terminal — the blocks a request's detail draws beside its thread.
 *
 * A Machine data request's prepared limit change (D35): what the pull or merge
 * request edits, what happens next, and the link to it; or the line saying
 * why no change is prepared; and the list row's marker. The thread's issue
 * line, and its attached session as the dialog read it. Each reads only the
 * request's fields as the server folded them (`requests-client.js` holds the
 * vocabulary); the dialog places them.
 *
 * Load-bearing properties:
 *
 *   1. ONLY AN http(s) URL IS A LINK. `changeUrl` and `issueUrl` return ''
 *      for anything else, and no anchor is drawn for ''.
 *   2. ONE OPEN PER VIEW. Where Open is the caller's foot action, the block
 *      does not repeat it.
 *   3. NO SESSION, NO SESSION BLOCK. A thread filed without a session draws
 *      one muted line and never a turn.
 *   4. THE AGENT'S TEXT IS SANITISED. A session's agent turns are model output
 *      and reach the DOM only through `renderMarkdownInto`, the chat's one
 *      sanitising path; the sender's turns are text.
 */

import {
  ACTION_LABELS,
  CHANGE_CLOSED_LINES,
  CHANGE_ENDED,
  CHANGE_NEEDS_ACCESS,
  CHANGE_NEXT_RECEIVER,
  CHANGE_NEXT_SENDER,
  CHANGE_RETRIED,
  ATTACHED_LABEL,
  ATTACHED_SAYS,
  NOT_ATTACHED,
  OPEN,
  READ_ONLY,
  callerMay,
  changeOf,
  changeOpen,
  changeUrl,
  changeWhat,
  factLabel,
  factText,
  factValue,
  issueLine,
  issueUrl,
  stamp,
} from './requests-client.js';
import { icon as buildIcon } from '/design-system/js/icons.js';
import { renderMarkdownInto } from './chat-markdown.js';

/**
 * An attached session as the dialog read it: in flight, read, or refused.
 *
 * @typedef {{ state: 'loading' }
 *   | { state: 'ok', turns: Array<{role: string, text: string, at: string}>, truncated: boolean, steps: number }
 *   | { state: 'failed', message: string }} SessionRead
 */

/**
 * The detail's nodes for `request`'s prepared change; none without one.
 *
 * @param {Record<string, any>} request
 * @param {{ receiver: boolean, login: string }} caller
 * @returns {HTMLElement[]}
 */
export function changeBlock(request, caller) {
  const change = changeOf(request);
  if (!change) return [];
  const host = document.createElement('div');
  host.className = 'rq-change';
  if (!change.prepared) {
    const why = change.skipped
      ? `No change prepared: ${change.skipped}`
      : change.error
        ? `No change prepared yet: ${change.error}. ${CHANGE_RETRIED}`
        : '';
    if (!why) return [];
    const note = document.createElement('span');
    note.className = 'rq-change-note';
    note.textContent = why;
    host.append(note);
    return [heading(), host];
  }
  const list = document.createElement('dl');
  list.className = 'rq-facts';
  /** @param {string} name @param {string | Node} value */
  const fact = (name, value) => {
    const dt = document.createElement('dt');
    dt.textContent = name;
    const dd = document.createElement('dd');
    dd.append(value);
    list.append(dt, dd);
  };
  fact('Edit', changeWhat(request));
  const closed = typeof change.closed === 'string' ? change.closed : '';
  if (closed) {
    fact('State', CHANGE_CLOSED_LINES[closed] ?? CHANGE_CLOSED_LINES.closed);
  } else if (request.state !== OPEN) {
    // The thread is closed and the service has not reached the change yet:
    // nothing on it is a next step any more.
    fact('State', CHANGE_ENDED);
  } else {
    fact('Next', caller.receiver ? CHANGE_NEXT_RECEIVER : CHANGE_NEXT_SENDER);
    if (change.error) fact('Last attempt', `${change.error}. ${CHANGE_RETRIED}`);
  }
  const inFoot = callerMay(request, caller).actions.includes('open');
  if (changeUrl(request) && !inFoot) fact('Review', reviewLink(request, caller));
  host.append(list);
  return [heading(), host];
}

/**
 * The Review fact's value: the link to the change and, for a reader who is not
 * a receiver, the line saying the forge decides whether it opens for them.
 *
 * @param {Record<string, any>} request
 * @param {{ receiver: boolean }} caller
 * @returns {Node}
 */
function reviewLink(request, caller) {
  const link = openLink(request, false);
  if (caller.receiver) return link;
  const host = element('span', 'rq-review');
  host.append(link, element('span', 'rq-review-says', CHANGE_NEEDS_ACCESS));
  return host;
}

/**
 * The link button to `request`'s prepared change. Only an `http(s)` URL from
 * `changeUrl` ever becomes its target; for anything else it has none.
 *
 * @param {Record<string, any>} request
 * @param {boolean} primary
 * @returns {HTMLAnchorElement}
 */
export function openLink(request, primary) {
  const link = externalLink(changeUrl(request), ACTION_LABELS.open);
  link.className = `osprey-btn${primary ? ' primary' : ''}`;
  link.dataset.action = 'open';
  return link;
}

/**
 * A link that opens in a new tab and hands the page nothing (`noopener
 * noreferrer`). An empty `url` leaves it without a target.
 *
 * @param {string} url
 * @param {string} text
 * @returns {HTMLAnchorElement}
 */
export function externalLink(url, text) {
  const link = document.createElement('a');
  if (url) link.href = url;
  link.target = '_blank';
  link.rel = 'noopener noreferrer';
  link.textContent = text;
  return link;
}

/**
 * The row's marker for an open request whose change is prepared: the words
 * appended to the row's meta line, or none.
 *
 * @param {Record<string, any>} request
 * @returns {string[]}
 */
export function changeMark(request) {
  return request.state === OPEN && changeOpen(request) ? ['change prepared'] : [];
}

/**
 * The thread's issue line: the posted issue's link, or why it is not posted;
 * none without an issue.
 *
 * @param {Record<string, any>} request
 * @param {Date} now
 * @returns {HTMLElement[]}
 */
export function issueBlock(request, now) {
  const text = issueLine(request, now);
  if (!text) return [];
  const line = element('div', 'rq-issue');
  line.append(buildIcon('link'));
  const posted = request.posted && typeof request.posted === 'object' ? request.posted : null;
  if (posted && posted.error && posted.permanent === true) line.classList.add('failed');
  const url = issueUrl(request);
  const at = url ? text.indexOf(url) : -1;
  if (at < 0) {
    line.append(element('span', '', text));
    return [line];
  }
  const before = text.slice(0, at);
  const after = text.slice(at + url.length);
  if (before) line.append(element('span', '', before));
  line.append(externalLink(url, url));
  if (after) line.append(element('span', 'rq-issue-where', after));
  return [line];
}

/**
 * The attached session, the turns up to the filing, as `read` holds it: one
 * collapsed block whose summary counts the turns, opened on demand, each turn
 * drawn as the chat draws it (the agent's text as rendered Markdown, the
 * sender's as plain text). A thread filed without one draws one muted line,
 * except one the agent filed: the agent never attaches one, so its absence
 * says nothing and nothing is drawn.
 *
 * @param {Record<string, any>} request
 * @param {SessionRead | null} read null before the read starts
 * @param {Date} now
 * @param {{ open?: boolean, onToggle?: (open: boolean) => void }} [view]
 *   whether the block is drawn open, and who hears it opened or closed
 * @returns {HTMLElement[]}
 */
export function sessionBlock(request, read, now, view = {}) {
  if (request.session_attached !== true) {
    if (request.origin === 'agent') return [];
    return [element('span', 'rq-session-none', NOT_ATTACHED)];
  }
  const sender = String(request.sender ?? '');
  const box = /** @type {HTMLDetailsElement} */ (element('details', 'rq-session'));
  box.open = view.open === true;
  const onToggle = view.onToggle;
  if (onToggle) box.addEventListener('toggle', () => onToggle(box.open));
  box.append(element('summary', 'rq-session-summary', sessionSummary(read)));
  const host = element('div', 'rq-session-body');
  host.append(element('span', 'rq-session-says', ATTACHED_SAYS));
  /** @param {string} text */
  const note = (text) => host.append(element('span', 'rq-session-note', text));
  if (!read || read.state === 'loading') {
    note('Reading the session…');
  } else if (read.state === 'failed') {
    box.classList.add('failed');
    note(read.message || 'The session could not be read.');
  } else {
    if (read.truncated) note('Earlier turns are not shown.');
    for (const turn of read.turns) {
      if (!turn || typeof turn.text !== 'string') continue;
      const user = turn.role === 'user';
      const node = element('div', 'rq-turn');
      node.dataset.role = user ? 'user' : 'assistant';
      const name = user ? sender : 'Agent';
      const at = turn.at ? stamp(turn.at, now) : '';
      const text = element('div', user ? 'rq-turn-text' : 'rq-turn-text osprey-md-rendered');
      if (user) text.textContent = turn.text;
      else renderMarkdownInto(text, turn.text);
      node.append(element('div', 'rq-turn-who', at ? `${name} · ${at}` : name), text);
      host.append(node);
    }
  }
  box.append(host);
  return [box];
}

/**
 * The session block's one line: `Attached session · 3 turns · read-only`. A
 * turn is one message of the sender's and what answered it.
 *
 * @param {SessionRead | null} read
 */
export function sessionSummary(read) {
  const parts = [ATTACHED_LABEL];
  if (read && read.state === 'ok') {
    const asked = read.turns.filter((t) => t && t.role === 'user').length;
    parts.push(asked === 1 ? '1 turn' : `${asked} turns`);
  } else if (read && read.state === 'failed') {
    parts.push('not readable');
  }
  parts.push(READ_ONLY);
  return parts.join(' · ');
}

/** The block's section heading, as the detail's other sections draw it. */
function heading() {
  return element('div', 'rq-section', 'Limit change');
}

/**
 * A request's facts as the detail's two-column list, by plain labels and plain
 * values; a fact with no value is left out, and none drawn without facts. A
 * tool's id is the one code shown, as code, under `Tool`.
 *
 * @param {Record<string, any>} request
 * @returns {HTMLElement[]}
 */
export function factsBlock(request) {
  const facts = request.facts && typeof request.facts === 'object' ? request.facts : {};
  const names = Object.keys(facts).filter((name) => factText(facts[name]) !== '');
  if (names.length === 0) return [];
  const list = element('dl', 'rq-facts');
  for (const name of names) {
    const dd = element('dd', '');
    dd.append(element(name === 'tool' ? 'code' : 'span', '', factValue(name, facts[name])));
    list.append(element('dt', '', factLabel(name)), dd);
  }
  return [list];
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
