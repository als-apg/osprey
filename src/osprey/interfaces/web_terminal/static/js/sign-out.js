// @ts-check
/* OSPREY Web Terminal — Sign out, asked first
 *
 * Signing out ends this login's terminal and agent sessions on the server
 * (routes/websocket.py's `logout_terminal` empties both pools), so a stray
 * click must not do it. Every way in — the sidebar's Sign out row, the OSPREY
 * mark when the deployment offers sign-out, and the command palette's
 * "Log out" — goes through {@link confirmSignOut}, which asks with the shared
 * confirm dialog (posture-confirm.js) and only then runs logout.js's flow.
 *
 * Cancel has focus when the dialog opens: the safe answer is the one a stray
 * Enter gives. Escape is the same as Cancel.
 *
 * From the click on Sign out the dialog stays up, locked, until the page
 * unloads or the server did not confirm that the sessions ended. A second
 * dialog then says why and offers Reload page, which has the focus, and Leave
 * anyway. Whatever dismisses it reloads: logout.js has stopped the page's
 * channels from reconnecting, and only a new page load brings that back.
 */

import { isSafeLandingUrl, leave, logout } from './logout.js';
import { dismissConfirm, isConfirmUp, showConfirm } from './posture-confirm.js';

/** @typedef {import('./posture-confirm.js').ConfirmUi} ConfirmUi */

/**
 * How long Leave anyway stays locked. A refusal can arrive between the two
 * clicks of a double-click on Sign out, and the second one then lands on it.
 */
const LEAVE_LOCK_MS = 1_000;

/**
 * Whether a sign-out waits for its answer or the page is on its way out. It is
 * not reset on the way out: the unload does that.
 */
let busy = false;

/** @param {ConfirmUi} ui */
function lock(ui) {
  busy = true;
  ui.confirm.disabled = true;
  ui.cancel.disabled = true;
  ui.confirm.setAttribute('aria-busy', 'true');
}

/**
 * Raise one question. Escape dismisses it, except while {@link busy}.
 * @param {{title: string, body: string[][], confirmLabel: string,
 *          onConfirm: (ui: ConfirmUi) => void, onDismiss?: () => void}} question
 */
function ask(question) {
  /** @param {KeyboardEvent} event */
  const onKey = (event) => {
    if (event.key !== 'Escape' || !isConfirmUp()) return;
    event.preventDefault();
    if (!busy) dismissConfirm();
  };
  const ui = showConfirm({
    ...question,
    live: null,
    focus: 'cancel',
    onDismiss: () => {
      document.removeEventListener('keydown', onKey, true);
      question.onDismiss?.();
    },
  });
  document.addEventListener('keydown', onKey, true);
  return ui;
}

/**
 * Say why the sign-out is not confirmed, and offer the two ways out of the page.
 * @param {string} landingUrl
 * @param {string} reason
 */
function askToLeave(landingUrl, reason) {
  busy = false;
  const { confirm, cancel } = ask({
    title: 'Sign-out not confirmed',
    body: [[reason]],
    confirmLabel: 'Leave anyway',
    onConfirm: (ui) => {
      lock(ui);
      void leave(landingUrl);
    },
    onDismiss: () => {
      if (!busy) window.location.reload();
    },
  });
  cancel.textContent = 'Reload page';
  confirm.disabled = true;
  setTimeout(() => (confirm.disabled = false), LEAVE_LOCK_MS);
}

/**
 * Ask whether to sign out; on yes, log out and leave for the landing page.
 * While a sign-out is already under way, another one is not asked about.
 *
 * @param {{landingUrl: string, button?: HTMLButtonElement | null}} options
 *   `landingUrl` is where logout.js sends the operator; `button` is the
 *   control that was clicked, if it was a button, so logout.js's in-flight
 *   lock lands on what the operator is looking at.
 * @returns {void}
 */
export function confirmSignOut({ landingUrl, button = null }) {
  if (busy) return;
  ask({
    title: 'Sign out of OSPREY?',
    body: [['Your terminal and agent sessions end. Anything the agent is doing stops.']],
    confirmLabel: 'Sign out',
    onConfirm: async (ui) => {
      if (!isSafeLandingUrl(landingUrl)) {
        console.error('Refusing to navigate to unsafe landing_url:', landingUrl);
        ui.done();
        return;
      }
      lock(ui);
      const refusal = await logout(landingUrl, button);
      if (refusal !== null) askToLeave(landingUrl, refusal);
    },
  });
}
