// The panel: the proposals still open for review, read from the backend's one read route.
// Its addresses are relative: the page is served under the terminal's /panel/<id>/.

import { markPageReady } from '/design-system/js/page-ready.js';
import { initTheme } from '/design-system/js/theme-manager.js';

const PROPOSALS_URL = 'api/proposals';

/**
 * @typedef {{ title: string, web_url: string | null, branch: string,
 *   author: string | null, created_at: string | null }} Proposal
 */

/**
 * The address to link, when it is an http(s) one; anything else is not linked.
 * @param {unknown} url
 * @returns {string | null}
 */
export function safeLink(url) {
  return typeof url === 'string' && /^https?:\/\//i.test(url) ? url : null;
}

/**
 * One line under a proposal's title: who proposed it, when, on which branch.
 * @param {Proposal} proposal
 * @returns {string}
 */
export function metaLine(proposal) {
  const parts = [];
  if (proposal.author) parts.push(`proposed by ${proposal.author}`);
  if (proposal.created_at) parts.push(proposal.created_at.slice(0, 10));
  parts.push(proposal.branch);
  return parts.join(' · ');
}

/**
 * @param {Document} doc
 * @param {Proposal} proposal
 * @returns {HTMLLIElement}
 */
export function proposalElement(doc, proposal) {
  const item = doc.createElement('li');
  item.className = 'proposals-item';
  const href = safeLink(proposal.web_url);
  /** @type {HTMLElement} */
  let title;
  if (href) {
    const link = doc.createElement('a');
    link.href = href;
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    title = link;
  } else {
    title = doc.createElement('span');
  }
  title.className = 'proposals-link';
  title.textContent = proposal.title;
  const meta = doc.createElement('p');
  meta.className = 'proposals-meta';
  meta.textContent = metaLine(proposal);
  item.append(title, meta);
  return item;
}

/**
 * @param {ParentNode} root
 * @param {string} name
 * @returns {HTMLElement}
 */
function part(root, name) {
  const found = root.querySelector(`[data-part="${name}"]`);
  if (!found) throw new Error(`the panel has no ${name}`);
  return /** @type {HTMLElement} */ (found);
}

/**
 * Read the open proposals and draw them.
 * @param {Document} doc
 * @param {typeof fetch} fetcher
 */
export async function refresh(doc, fetcher) {
  const status = part(doc, 'status');
  const list = part(doc, 'list');
  status.classList.remove('proposals-error');
  status.textContent = 'Reading…';
  try {
    const response = await fetcher(PROPOSALS_URL);
    const body = await response.json();
    if (!response.ok) throw new Error(String(body.detail ?? response.status));
    /** @type {Proposal[]} */
    const proposals = body.proposals ?? [];
    list.replaceChildren(...proposals.map((p) => proposalElement(doc, p)));
    status.textContent = proposals.length
      ? `${proposals.length} waiting for review, into ${body.target} on ${body.base_branch}.`
      : 'No proposal is waiting for review.';
  } catch (error) {
    list.replaceChildren();
    status.classList.add('proposals-error');
    status.textContent = `The proposals could not be read: ${error instanceof Error ? error.message : error}`;
  }
}

if (typeof document !== 'undefined' && document.getElementById('panels')) {
  initTheme();
  part(document, 'refresh').addEventListener('click', () => refresh(document, fetch));
  refresh(document, fetch).finally(() => markPageReady());
}
