// @ts-check
/**
 * What the request form knows of the login and the page it is opened on: the
 * write-access subject, the login's write tier and the live session its attach
 * switch names. The tier and the session are handed in once at boot
 * (feedback-boot.js); until then the tier is unknown and there is no session.
 *
 * @module requests-sources
 */

import { ACCESS, REQUESTS_PATH, exchange } from './requests-client.js';

/** @typedef {import('./requests-form.js').FormState} FormState */

/**
 * The subject key of an Access request for write access on the sender's own
 * login (`osprey.requests.state.SUBJECT_WRITE_ACCESS`). The subject alone
 * makes the request one a start closes, whoever files it: this form, a
 * refused write's offer, the agent. It carries no facts.
 */
export const WRITE_ACCESS = 'write_access';

/**
 * The title of a write-access request for `login`.
 *
 * @param {string} login
 * @returns {string}
 */
export function writeAccessTitle(login) {
  return login ? `Write access for login ${login}` : 'Write access for this login';
}

/**
 * Whether `state` asks for write access on the login.
 *
 * @param {FormState} state
 * @returns {boolean}
 */
export function asksWriteAccess(state) {
  return state.kind === ACCESS && state.subject_key === WRITE_ACCESS;
}

/**
 * Ask, or stop asking, for write access on the login. On, the request names
 * the subject and carries no facts, and an empty title becomes the subject's;
 * off, the subject and a title that is still the subject's go.
 *
 * @param {FormState} state
 * @param {boolean} on
 * @param {string} login
 */
export function setWriteAccess(state, on, login) {
  const title = writeAccessTitle(login);
  if (on) {
    state.subject_key = WRITE_ACCESS;
    state.facts = {};
    if (!state.title.trim()) state.title = title;
  } else {
    if (state.subject_key === WRITE_ACCESS) state.subject_key = null;
    if (state.title === title) state.title = '';
  }
}

/**
 * Where the form learns the login's write tier: the control-target state the
 * page already reads (`locks.tier`). Set once at boot (feedback-boot.js);
 * until then the tier is unknown and write access is not offered.
 *
 * @typedef {object} StandingSource
 * @property {() => string | null | undefined} writeTier `never`, `asked`,
 *   `allowed`, `unknown`, or nothing while unread
 */

/** @type {StandingSource} */
let standingSource = { writeTier: () => null };

/**
 * Hand the form the login's write tier.
 *
 * @param {Partial<StandingSource>} source
 * @returns {void}
 */
export function setStandingSource(source) {
  standingSource = { writeTier: source.writeTier ?? (() => null) };
}

/** @returns {boolean} the login's tier writes nothing */
export function loginNeverWrites() {
  try {
    return standingSource.writeTier() === 'never';
  } catch {
    return false;
  }
}

/**
 * Where the attached session comes from: the live session id, and whether it
 * has a conversation to attach. Set once at boot (feedback-boot.js); until
 * then there is no session and nothing to attach. Without `holds`, every live
 * session id is taken to hold one.
 *
 * @typedef {object} SessionSource
 * @property {() => string | null} sessionId
 * @property {(key: string) => Promise<boolean>} [holds] whether a filing naming
 *   `key` attaches a session; asked when the form opens
 */

/** @type {SessionSource} */
let sessionSource = { sessionId: () => null };

/**
 * Hand the form the session id its attach switch names.
 *
 * @param {Partial<SessionSource>} source
 * @returns {void}
 */
export function setSessionSource(source) {
  sessionSource = { sessionId: source.sessionId ?? (() => null), holds: source.holds };
}

/**
 * Whether a filing naming `key` attaches a session: the key has a
 * conversation of the caller's own. False when the server cannot say.
 *
 * @param {string} key
 * @param {{ fetch?: typeof fetch }} [deps]
 * @returns {Promise<boolean>}
 */
export async function sessionHolds(key, deps = {}) {
  const doFetch = deps.fetch ?? ((input, init) => fetch(input, init));
  const path = `${REQUESTS_PATH}/attachable?session_key=${encodeURIComponent(key)}`;
  const answer = await exchange(doFetch, path);
  return answer.ok && answer.data?.attachable === true;
}

/**
 * A new form's `held`: null when the source is to be asked, true when the
 * source has no way to say (every live session id holds a conversation).
 *
 * @returns {boolean | null}
 */
export function heldBeforeAsking() {
  return sessionSource.holds ? null : true;
}

/** @returns {string | null} the live session id, or null */
export function liveSession() {
  try {
    const id = sessionSource.sessionId();
    return typeof id === 'string' && id ? id : null;
  } catch {
    return null;
  }
}

/**
 * Whether the form can attach a session: not a Notice, a live session id,
 * and that session has a conversation.
 *
 * @param {FormState} state
 * @returns {boolean}
 */
export function attachable(state) {
  return state.mode !== 'notice' && state.held === true && liveSession() !== null;
}

/**
 * Ask the session source whether the live session has a conversation, and
 * draw the form again with the answer. A form with nothing to ask keeps its
 * answer; no session, a refused read or a source that throws is false.
 *
 * @param {FormState} state
 * @param {() => void} redraw
 * @returns {Promise<void>}
 */
export async function askHeld(state, redraw) {
  const holds = sessionSource.holds;
  if (state.held !== null || !holds) return;
  const key = liveSession();
  let held = false;
  if (key !== null) {
    try {
      held = (await holds(key)) === true;
    } catch {
      held = false;
    }
  }
  state.held = held;
  redraw();
}
