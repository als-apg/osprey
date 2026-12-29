/**
 * Logging out, from anywhere on the page.
 *
 * Log out is offered in three places — the sidebar's Sign out row
 * (`#logout-btn`), the OSPREY mark and the command palette — and every one of
 * them asks first (sign-out.js) and then runs this flow; none owns it. The
 * palette and the mark must be able to log out with no button. What the flow
 * needs is the landing URL, which the server stamps on `<html>` as
 * `data-landing-url` whenever it renders a logout at all (multi-user
 * deployments: a user to log out, somewhere to send them). Plain `osprey web`
 * stamps nothing and offers nothing.
 *
 * Real logout, in order: (1) POST the server logout route — prefix-aware via
 * `window.__OSPREY_PREFIX__` so it reaches this container under `/u/<user>/`
 * — which empties the PTY + operator registries (routes/websocket.py's
 * `logout_terminal`); (2) end the auth session too, if the deployment has one
 * (`endAuthSession`); (3) clear the client's own stored PTY session id
 * (`clearStoredSessionId`, terminal.js) so a fresh page load's
 * `initTerminal()` finds nothing to auto-resume; (4) only then navigate to
 * the landing page.
 *
 * Step 1 decides, because it stops the agent: without the server's own word
 * that the sessions ended, the caller gets a sentence to show and the rest
 * ({@link leave}) waits for the operator's choice. The stored session id then
 * still leads a reload back to the same session. Step 2 is best effort.
 *
 * Given a button, the flow locks it (`disabled` + `aria-busy`): `disabled`
 * stops a second POST, and `aria-busy` announces the in-flight state to
 * assistive tech. Neither is reset — every way out unloads the page, after a
 * refusal too (sign-out.js).
 */

import { stopForLeaving, withPrefix } from './api.js';
import { clearStoredSessionId } from './terminal.js';

/**
 * How long to wait for the logout route. It ends the terminals one after the
 * other, about 2 s each and longer for one that resists, before it answers.
 */
const LOGOUT_DEADLINE_MS = 30_000;
/** The same for the auth step, which only edits a cookie. */
const AUTH_DEADLINE_MS = 5_000;

const LOGIN_REFUSED_SENTENCE =
  'Your login is no longer valid, so the server refused the request and stopped nothing. ' +
  'The agent may still be running. Reload the page, sign in again, then sign out.';

const NO_ANSWER_SENTENCE =
  'The server did not answer. The agent may still be running. ' +
  'Reload the page, then sign out again.';

/** @param {number} status */
const notConfirmedSentence = (status) =>
  `The server did not confirm it (HTTP ${status}). ` +
  'The agent may still be running. Reload the page, then sign out again.';

/**
 * Log out and, once the server confirmed it, leave for the landing page.
 *
 * @param {string} landingUrl - where to send the operator afterwards; the
 *   caller checks it with {@link isSafeLandingUrl} before anything is sent
 * @param {HTMLButtonElement | null} [btn] - the control that was clicked, if
 *   one was, so the in-flight lock lands on what the operator is looking at
 * @returns {Promise<string | null>} null when the page is leaving, otherwise
 *   the sentence that says why the sign-out is not confirmed
 */
export async function logout(landingUrl, btn = null) {
  if (btn) {
    btn.disabled = true;
    btn.setAttribute('aria-busy', 'true');
  }
  // The POST ends this session, so a channel's next failure would see it gone
  // and reload the page, racing the navigation below. There is no way back:
  // after a refusal a channel that drops stays down until the page reloads.
  stopForLeaving();
  let refusal;
  try {
    refusal = await withDeadline(endSessions(), LOGOUT_DEADLINE_MS);
  } catch (err) {
    console.error('Logout request failed:', err);
    refusal = NO_ANSWER_SENTENCE;
  }
  if (refusal === null) await leave(landingUrl);
  return refusal;
}

/**
 * Leave for the landing page: end the auth session, drop the stored session
 * id, navigate. It stops nothing on the terminal server.
 * @param {string} landingUrl - an unsafe one throws, and nothing is sent
 * @returns {Promise<void>}
 */
export async function leave(landingUrl) {
  if (!isSafeLandingUrl(landingUrl)) throw new Error(`unsafe landing_url: ${landingUrl}`);
  await endAuthSession();
  clearStoredSessionId();
  window.location.assign(landingUrl);
}

/**
 * Ask the server to end this login's sessions. Only the route's own
 * `status: "ok"` counts: a proxy in front can answer 200 with a page of its own.
 * @returns {Promise<string | null>} as for {@link logout}
 */
async function endSessions() {
  const res = await fetch(withPrefix('/api/terminal/logout'), { method: 'POST' });
  if (res.status === 401) return LOGIN_REFUSED_SENTENCE;
  const body = res.ok ? await res.json().catch(() => null) : null;
  return body?.status === 'ok' ? null : notConfirmedSentence(res.status);
}

/**
 * Settle a request within `ms`, so one that hangs cannot hold the operator.
 * The request itself may still land.
 * @template T
 * @param {Promise<T>} request
 * @param {number} ms
 * @returns {Promise<T>}
 */
function withDeadline(request, ms) {
  /** @type {ReturnType<typeof setTimeout> | undefined} */
  let timer;
  const deadline = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(`no answer in ${ms} ms`)), ms);
  });
  return Promise.race([request, deadline]).finally(() => clearTimeout(timer));
}

/**
 * The roster username this container serves, from the server-rendered URL
 * prefix (`window.__OSPREY_PREFIX__`, which `compute_url_prefix()` sets to
 * exactly `/u/<user>` for a multi-user container and to `""` otherwise).
 * The user is that prefix's last path segment, so this script names no mount
 * root of its own.
 *
 * Read from the prefix rather than from the More menu's who-line
 * because the prefix is the copy the app already routes every one of its own
 * requests through — that line is display markup, and taking a name from
 * rendered text to put it back in a URL is how a display change becomes a
 * wiring bug.
 * Returns `""` for a plain `osprey web`, which has no per-user prefix.
 */
function terminalUserFromPrefix() {
  const prefix = (window.__OSPREY_PREFIX__ || '').replace(/\/+$/, '');
  return prefix.slice(prefix.lastIndexOf('/') + 1);
}

/**
 * End the auth sidecar's session for this container's user — best effort, and
 * cosmetic. The app holds no signing secret and decides nothing: the sidecar
 * revokes the session id and reissues the cookie without this user, and nginx
 * enforces the result. Skipping this step (or failing it) costs the operator a
 * session that outlives their terminal by up to `auth.session_lifetime`; it can
 * never grant access.
 *
 * `/auth/logout` is deliberately NOT run through `withPrefix()`, unlike every
 * other request this module makes: the sidecar's public surface is mounted at
 * the origin root (nginx's `location /auth/`), so a prefixed URL would land on
 * this container instead and 404. One `user` parameter, encoded — the route
 * refuses a repeated one rather than picking a side.
 *
 * A `fetch` rather than a navigation, which is what makes this safe to run
 * unconditionally. `location /auth/` exists only when `auth.method != "none"`,
 * so navigating there would strand every existing no-auth multi-user
 * deployment on a 404 instead of the landing page; the app cannot tell the two
 * postures apart, because keeping `OSPREY_AUTH_*` out of these containers is
 * the isolation the feature is built on. As a fetch, the sidecar's `Set-Cookie`
 * still reaches the jar when auth is on, and a 404/502 is simply ignored when
 * it is not — the caller navigates to the landing page either way.
 */
async function endAuthSession() {
  const user = terminalUserFromPrefix();
  if (!user) return;
  try {
    // The response is deliberately not inspected: a 404 is the *expected*
    // answer in a deployment with authentication off, so treating a non-ok
    // status as an error would log one on every logout that is working fine.
    const request = fetch(`/auth/logout?user=${encodeURIComponent(user)}`, {
      credentials: 'same-origin',
      cache: 'no-store',
    });
    await withDeadline(request, AUTH_DEADLINE_MS);
  } catch (err) {
    console.error('Auth logout request failed:', err);
  }
}

/**
 * `landing_url` comes from operator config, not user input, but it's still a
 * live navigation sink — reject anything that isn't a same-origin relative
 * path or an http(s) URL so a misconfigured value can't smuggle a
 * `javascript:`/`data:` scheme into the page origin. A leading "//" is
 * excluded from the relative-path case too: browsers resolve it as
 * protocol-relative (same scheme, attacker-controlled host), so a bare
 * `startsWith('/')` check would still let it through.
 *
 * @param {string} url
 * @returns {boolean}
 */
export function isSafeLandingUrl(url) {
  if (url.startsWith('/') && !url.startsWith('//')) return true;
  try {
    const parsed = new URL(url, window.location.origin);
    return parsed.protocol === 'http:' || parsed.protocol === 'https:';
  } catch {
    return false;
  }
}
