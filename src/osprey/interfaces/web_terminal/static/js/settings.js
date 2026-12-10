// @ts-check
/* OSPREY Web Terminal — Settings drawer entry points
 *
 * Every way into the settings page (the More menu's Settings row, Cmd/Ctrl+,,
 * the command palette, a search answer) goes through openSettings(), which
 * clears the warning gate before the drawer opens. Closing the drawer returns
 * the page to its first screen.
 */

import { runWarningGate } from './settings-warning-gate.js';
import { createSettingsPage } from './settings-page/page.js';
// Each section's detail registers its renderer with the page when it loads.
import './settings-page/limits.js';
import './settings-page/permissions.js';
import './settings-page/checks.js';
import './settings-page/assistant.js';
import './settings-page/notes.js';
// The proposed changes and the change requests register their views the same way.
import './settings-page/tray.js';
import './settings-page/my-requests.js';
import './settings-page/incoming.js';

/**
 * The osprey-drawer custom element: an HTMLElement superset that adds
 * imperative open()/close()/toggle() methods over the `open` attribute.
 * @typedef {HTMLElement & { open(): void; close(): void; toggle(): void }} DrawerElement
 */

/** @typedef {import('./settings-page/page.js').SettingsTarget} SettingsTarget */

/** The trigger the More menu's Settings row carries. */
const SETTINGS_TRIGGER = '[data-drawer-trigger="settings-drawer"]';

/** @type {DrawerElement|null} */
let settingsDrawer = null;
/** @type {import('./settings-page/page.js').SettingsPage | null} */
let page = null;
/** Where the page goes when the drawer next opens; null is the first screen. */
/** @type {SettingsTarget | null} */
let pendingTarget = null;

/**
 * Initialize the settings drawer and its page. Call once on DOMContentLoaded.
 */
export function initSettings() {
  settingsDrawer = /** @type {DrawerElement|null} */ (document.getElementById('settings-drawer'));
  page = null;
  pendingTarget = null;
  if (!settingsDrawer) return;
  const mount = /** @type {HTMLElement|null} */ (settingsDrawer.querySelector('#settings-page'));
  if (mount) {
    const shell = createSettingsPage(mount);
    page = shell;
    settingsDrawer.addEventListener('drawer:open', () => {
      const target = pendingTarget;
      pendingTarget = null;
      void shell.show(target);
    });
    settingsDrawer.addEventListener('drawer:close', () => {
      pendingTarget = null;
      shell.reset();
    });
  }
  document.querySelector(SETTINGS_TRIGGER)?.addEventListener('click', () => void toggleSettings());
}

/**
 * @param {string | SettingsTarget | null | undefined} detail
 * @returns {SettingsTarget | null}
 */
function targetOf(detail) {
  if (!detail) return null;
  return typeof detail === 'string' ? { section: detail } : detail;
}

/**
 * Open the settings page, always THROUGH the warning gate: on its first
 * screen, or on the detail a section id (or target) names.
 * @param {string | SettingsTarget | null} [detail]
 * @returns {Promise<boolean>} true once the drawer is open; false when the
 *   gate was declined or there is no drawer.
 */
export async function openSettings(detail) {
  if (!settingsDrawer) return false;
  if (!(await runWarningGate())) return false;
  showPage(targetOf(detail));
  return true;
}

/**
 * Show `target` in the drawer, opening it when closed. Callers gate first.
 * @param {SettingsTarget | null} target
 */
function showPage(target) {
  if (!settingsDrawer) return;
  if (settingsDrawer.hasAttribute('open')) {
    void page?.show(target);
  } else {
    pendingTarget = target;
    settingsDrawer.open();
  }
}

/**
 * Close the drawer when it is open (without re-running the gate), else open
 * the first screen through openSettings().
 * @returns {Promise<boolean>} whether the drawer is open afterwards
 */
export async function toggleSettings() {
  if (settingsDrawer?.hasAttribute('open')) {
    settingsDrawer.close();
    return false;
  }
  return openSettings();
}
