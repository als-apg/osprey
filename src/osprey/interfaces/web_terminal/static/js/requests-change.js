// @ts-check
/* OSPREY Web Terminal — a Machine data request's prepared limit change.
 *
 * The block the Requests dialog draws in a request's detail (D35): what the
 * pull or merge request edits, what happens next, and the link to it; or the
 * line saying why no change is prepared; and the list row's marker. It reads
 * only the request's `change` as the server folded it (`requests-client.js`
 * holds the vocabulary). The new-tab link is shared with the mirror line.
 *
 * Load-bearing properties:
 *
 *   1. ONLY AN http(s) URL IS A LINK. `changeUrl` returns '' for anything
 *      else, and no anchor is drawn for ''.
 *   2. ONE OPEN PER VIEW. Where Open is the caller's foot action, the block
 *      does not repeat it.
 */

import {
  ACTION_LABELS,
  CHANGE_CLOSED_LINES,
  CHANGE_NEXT_RECEIVER,
  CHANGE_NEXT_SENDER,
  CHANGE_RETRIED,
  WAITING,
  callerMay,
  changeOf,
  changeOpen,
  changeUrl,
  changeWhat,
} from './requests-client.js';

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
  } else {
    fact('Next', caller.receiver ? CHANGE_NEXT_RECEIVER : CHANGE_NEXT_SENDER);
    if (change.error) fact('Last attempt', `${change.error}. ${CHANGE_RETRIED}`);
  }
  const inFoot = callerMay(request, caller).actions.includes('open');
  if (changeUrl(request) && !inFoot) fact('Review', openLink(request, false));
  host.append(list);
  return [heading(), host];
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
 * The row's marker for a waiting request whose change is prepared: the words
 * appended to the row's meta line, or none.
 *
 * @param {Record<string, any>} request
 * @returns {string[]}
 */
export function changeMark(request) {
  return request.state === WAITING && changeOpen(request) ? ['change prepared'] : [];
}

/** The block's section heading, as the detail's other sections draw it. */
function heading() {
  const node = document.createElement('div');
  node.className = 'rq-section';
  node.textContent = 'Limit change';
  return node;
}
