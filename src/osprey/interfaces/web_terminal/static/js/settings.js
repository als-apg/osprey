// @ts-check
/* OSPREY Web Terminal — Settings panel entry points
 *
 * Every way into the settings panel (the More menu's Settings row, Cmd/Ctrl+,,
 * the command palette's Settings command, a palette Settings answer) goes
 * through openSettings() with a target: null for the overview, else the
 * section and whatever of its entry, kind, part and heading the way in knows.
 * Closing the panel returns it to the overview.
 */

import { createSettingsPage } from './settings-page/page.js';
import { TARGET_FIELDS } from './settings-page/tree.js';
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
/** Where the panel goes when the drawer next opens; null is the overview. */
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
    const header = /** @type {HTMLElement|null} */ (settingsDrawer.querySelector('.drawer-header'));
    const shell = createSettingsPage(mount, { header });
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
 * A target as the panel takes it: a section id widens to `{section}`, an
 * object keeps its section and the fields it sets, nothing is the overview.
 * @param {string | SettingsTarget | null | undefined} detail
 * @returns {SettingsTarget | null}
 */
export function targetOf(detail) {
  if (!detail) return null;
  if (typeof detail === 'string') return { section: detail };
  if (!detail.section) return null;
  /** @type {SettingsTarget} */
  const target = { section: detail.section };
  for (const key of TARGET_FIELDS) if (detail[key]) target[key] = detail[key];
  return target;
}

/**
 * Open the settings panel on the overview (no target), or on what a section
 * id or a target names.
 * @param {string | SettingsTarget | null} [detail]
 * @returns {Promise<boolean>} true once the drawer is open; false when there
 *   is no drawer.
 */
export async function openSettings(detail) {
  if (!settingsDrawer) return false;
  showPage(targetOf(detail));
  return true;
}

/**
 * Show `target` in the drawer, opening it when closed.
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
 * Close the drawer when it is open, else open the overview through
 * openSettings().
 * @returns {Promise<boolean>} whether the drawer is open afterwards
 */
export async function toggleSettings() {
  if (settingsDrawer?.hasAttribute('open')) {
    settingsDrawer.close();
    return false;
  }
  return openSettings(null);
}
