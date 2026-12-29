// @ts-check
/* OSPREY Web Terminal — where a Settings dialog opens
 *
 * Every Settings dialog opens over the settings panel: the overlay is the
 * panel's own child, so it dims only the panel, centres the dialog on it and
 * stays inside the panel's focus trap. Outside the panel (a test page, a
 * page with no drawer) it covers the page.
 */

import { mountOverlay } from '../modal-overlay.js';

/** The id of the settings panel every Settings dialog opens over. */
const PANEL_ID = 'settings-drawer';

/**
 * Put a built Settings dialog overlay on screen over the settings panel.
 * The dialog inside it takes the panel's dialog style: `settings-confirm-dialog`,
 * `wide` for one holding lists or a form.
 * @param {HTMLElement} overlay  `.settings-review-overlay` holding the dialog
 */
export function mountSettingsDialog(overlay) {
  mountOverlay(overlay, document.getElementById(PANEL_ID) ?? document.body);
}
