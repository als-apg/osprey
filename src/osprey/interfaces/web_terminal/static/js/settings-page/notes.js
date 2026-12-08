// @ts-check
/* OSPREY Web Terminal — Settings page: the Notes detail
 *
 * The login's notes, shown by the notes view of memory-gallery.js as it
 * stands: listing, adding, editing and deleting all work here, and they
 * are the page's one editable section besides the admin's switches.
 */

import { mountMemoryGallery } from '../memory-gallery.js';
import { registerSettingsDetail } from './page.js';

/**
 * Render the Notes detail into `body`.
 * @param {HTMLElement} body
 */
export function renderNotes(body) {
  mountMemoryGallery(body);
}

registerSettingsDetail('notes', (body) => renderNotes(body));
