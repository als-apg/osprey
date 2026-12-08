// @ts-check
/* OSPREY Web Terminal — programs' write authorizations, in the control-target popover.
 *
 * A program with no person at a prompt (an optimizer run) asks for a bounded
 * write authorization; this login is its owner. The section lists the
 * requests waiting on this login, each with Review, which opens the review
 * dialog on it (write-request-review.js, where it is approved or declined),
 * and the authorizations this login has approved that are still in force. A
 * program's self-issued authorization at `allowed` is listed without Revoke:
 * this terminal only reads where it is, and the switch leaving `allowed` ends
 * it. An authorization in force has Revoke; the machine's own off control
 * above revokes every one on that machine.
 *
 * Every answer is the server's (`/api/terminal/write-authorizations`): a
 * refusal is shown in the route's own sentence, never re-derived here. The
 * render function is pure (state in, element out), so a test drives it
 * without a server; {@link refreshPrograms} and Revoke are the only requests.
 */

import { createLatestRequest } from '/design-system/js/latest-request.js';
import { targetRequest } from './control-target-chip.js';
import { counted, relativeTime, sentenceCase, tidyLabel } from './write-request-card.js';

/**
 * @typedef {object} Listing
 * @property {string} [login]
 * @property {import('./write-request-card.js').RequestCard[]} requests
 * @property {Array<{id: string, holder: string, target: string, label: string,
 *   steps: number, used?: number|null, expires_at: string, expires_in_s?: number,
 *   in_force: boolean, self_issued?: boolean, revocable?: boolean}>} authorizations
 * @property {number} [unreadable]
 */

export const PROGRAMS_API = '/api/terminal/write-authorizations';

/** Said beside a program's self-issued authorization, which has no Revoke here. */
export const SELF_ISSUED_SENTENCE =
  'Self-issued at allowed: moving the switch away from allowed ends it.';

/** @type {Listing|null} */
let listing = null;
/** @type {string|null} */
let note = null;

/** The listing's lives: a reset retires this one, so a read that left before it is dropped. */
const lives = createLatestRequest();
let life = lives.begin();

/** Forget everything: the popover closed, or a test starts over. */
export function resetPrograms() {
  life = lives.begin();
  listing = null;
  note = null;
}

/**
 * Read the listing again. Never throws: a listing that cannot be read leaves
 * the section out rather than showing a stale one.
 * @returns {Promise<void>}
 */
export async function refreshPrograms() {
  const mine = life;
  /** @type {Listing|null} */
  let answer;
  try {
    answer = /** @type {Listing} */ (await targetRequest(PROGRAMS_API));
  } catch {
    answer = null;
  }
  // The popover closed while this read was out: it must not bring back the
  // listing the close forgot.
  if (mine.isCurrent()) listing = answer;
}

/** @param {string} tag @param {string} [cls] @param {string} [text] */
function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
}

/** @param {string} cls @param {string} text @returns {HTMLButtonElement} */
function button(cls, text) {
  const node = /** @type {HTMLButtonElement} */ (el('button', cls, text));
  node.type = 'button';
  return node;
}

/**
 * What a line says, in two parts: the sentence, then what tells one request
 * from another, quieter beneath it.
 * @param {string} main
 * @param {string[]} sub  the parts of the second line; empty parts are dropped
 * @returns {HTMLElement}
 */
function what(main, sub) {
  const node = el('span', 'wa-what');
  node.append(el('span', 'wa-what-main', main));
  const rest = sub.filter(Boolean).join(' · ');
  if (rest) node.append(el('span', 'wa-what-sub', rest));
  return node;
}

/**
 * The section: the requests waiting on this login and its authorizations in
 * force, or `null` when there is neither, so the popover stays as it was.
 * A line names the machine as the popover's rows do (*nameOf*) and gives the
 * program's label without the ids in it; the whole label is the line's title.
 * @param {Listing|null} current
 * @param {string|null} status  the last gesture's outcome, if any
 * @param {{onReview: (id: string) => void, onRevoke: (id: string) => void}} handlers
 * @param {(target: string) => string} [nameOf]  a target's name; its id when omitted
 * @returns {HTMLElement|null}
 */
export function renderPrograms(current, status, handlers, nameOf = (target) => target) {
  const requests = current?.requests ?? [];
  const held = (current?.authorizations ?? []).filter((a) => a.in_force);
  if (requests.length === 0 && held.length === 0 && !status) return null;
  const section = el('div', 'wa-section');
  section.append(el('div', 'osprey-popover-title', 'Programs'));
  for (const request of requests) {
    const line = el('div', 'wa-request');
    line.dataset.request = request.id;
    const said = what(
      sentenceCase(
        `${request.holder} asks for ${counted(request.steps, 'write')} on ${nameOf(request.target)}`
      ),
      [tidyLabel(request.label)]
    );
    if (request.label) said.title = request.label;
    line.append(said);
    const review = button('wa-review osprey-btn', 'Review');
    review.addEventListener('click', (event) => {
      event.stopPropagation();
      handlers.onReview(request.id);
    });
    line.append(review);
    section.append(line);
  }
  for (const grant of held) {
    const line = el('div', 'wa-held');
    line.dataset.authorization = grant.id;
    const said = what(
      sentenceCase(
        `${grant.holder} may write ${counted(grant.steps, 'time')} on ${nameOf(grant.target)}`
      ),
      [
        tidyLabel(grant.label),
        grant.used == null ? '' : `${grant.used}/${grant.steps} used`,
        `ends ${relativeTime(grant.expires_in_s)}`,
      ]
    );
    said.title = `${grant.label ? `${grant.label} · ` : ''}Expires ${grant.expires_at}`;
    line.append(said);
    if (grant.self_issued === true) line.dataset.selfIssued = 'true';
    if (grant.revocable === false) {
      // Issued by the program itself at `allowed`, in a directory this terminal
      // only reads: the machine's switch leaving `allowed` ends it.
      line.append(el('span', 'wa-self-issued', SELF_ISSUED_SENTENCE));
    } else {
      const revoke = button('wa-revoke osprey-btn', 'Revoke');
      revoke.addEventListener('click', (event) => {
        event.stopPropagation();
        handlers.onRevoke(grant.id);
      });
      line.append(revoke);
    }
    section.append(line);
  }
  if (status) section.append(el('div', 'wa-status', status));
  return section;
}

/**
 * The note a Revoke's answer leaves: the route's own sentence when it carries
 * one (a declined request says who declined it), else whether this Revoke
 * stopped the authorization or found it stopped already.
 * @param {any} answer  the revoke route's `{id, revoked, reason?, phrase?}`
 * @returns {string}
 */
function revokeNote(answer) {
  const phrase = answer?.phrase;
  if (typeof phrase === 'string' && phrase.trim()) return phrase;
  return answer?.revoked === false ? 'Already stopped.' : 'Revoked: its next write is refused.';
}

/**
 * The section as it stands, wired to the routes: Review hands the request to
 * *review* (the popover opens the review dialog on it), Revoke posts, and its
 * answer re-renders through *rerender*.
 * @param {string|null} sessionId
 * @param {() => void} rerender
 * @param {(id: string) => void} review
 * @param {(target: string) => string} [nameOf]  a target's name, as the popover's rows give it
 * @returns {HTMLElement|null}
 */
export function programsSection(sessionId, rerender, review, nameOf) {
  const session = sessionId ? { session_id: sessionId } : {};
  return renderPrograms(
    listing,
    note,
    {
      onReview: review,
      onRevoke: async (id) => {
        try {
          note = revokeNote(
            await targetRequest(`${PROGRAMS_API}/${id}/revoke`, { method: 'POST', json: session })
          );
        } catch (err) {
          note = err instanceof Error ? err.message : String(err);
        }
        await refreshPrograms();
        rerender();
      },
    },
    nameOf
  );
}
