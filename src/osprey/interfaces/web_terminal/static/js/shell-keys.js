// @ts-check
/* OSPREY Web Terminal — shortcuts that work wherever focus is
 *
 * A key pressed while a panel has focus is an event of the panel's document
 * and never reaches the terminal's. So after a click into a panel the
 * terminal's shortcuts went silent. This module hears them there:
 *
 *   - Light and dark (`theme-toggle`, key-bindings.js) is answered here, in
 *     the hub, in every pop-out window and in every panel frame on this
 *     origin of either.
 *   - Search everything, Settings and the sidebar toggle open chrome of the
 *     hub's window. Pressed in a panel frame of the hub, the key is handed to
 *     the hub's document as the same keydown, so the handler that owns the
 *     shortcut answers it as if it had been pressed there. A pop-out window
 *     does not forward them: their chrome is in another window.
 *
 * In a window's own document the theme chord is claimed in the capture phase,
 * before xterm can send it to the shell. In a panel frame the listener runs in
 * the bubble phase and leaves a key the panel has already handled alone, so a
 * panel's own binding wins.
 *
 * A frame of another origin, or a sandboxed one, cannot be heard.
 *
 * No import-time side effects: app.js installs it, pane-window.js for each
 * pop-out window.
 */

import { toggleTheme } from '/design-system/js/theme-manager.js';
import { watchFrameDocs } from './frame-docs.js';
import { matcherFor } from './key-bindings.js';

/** The bindings a panel frame of the hub hands to the hub's document. */
const FORWARDED = ['palette', 'settings', 'sidebar-toggle'];

/** @type {WeakSet<Document>} documents already listening */
let wired = new WeakSet();

/**
 * The same keydown, for another document.
 * @param {KeyboardEvent} event
 * @param {Window} view - the window whose document receives it
 * @returns {KeyboardEvent}
 */
function copyOf(event, view) {
  const KeyEvent = /** @type {any} */ (view).KeyboardEvent ?? KeyboardEvent;
  return new KeyEvent('keydown', {
    key: event.key,
    code: event.code,
    metaKey: event.metaKey,
    ctrlKey: event.ctrlKey,
    shiftKey: event.shiftKey,
    altKey: event.altKey,
    bubbles: true,
    cancelable: true,
  });
}

/**
 * Answer the theme chord in a window's own document.
 * @param {KeyboardEvent} event
 */
function onWindowKey(event) {
  if (!matcherFor('theme-toggle')(event)) return;
  event.preventDefault();
  event.stopPropagation();
  toggleTheme();
}

/**
 * Hear the shortcuts in a panel frame's document.
 * @param {Document} frameDoc
 * @param {Document} host - the document that holds the frame
 */
function listenInFrame(frameDoc, host) {
  if (wired.has(frameDoc)) return;
  wired.add(frameDoc);
  const forwards = host === document;
  frameDoc.addEventListener('keydown', (event) => {
    if (event.defaultPrevented) return;
    if (matcherFor('theme-toggle')(event)) {
      event.preventDefault();
      toggleTheme();
      return;
    }
    if (!forwards || !FORWARDED.some((id) => matcherFor(id)(event))) return;
    event.preventDefault();
    const view = host.defaultView;
    if (view) host.documentElement.dispatchEvent(copyOf(event, view));
  });
  // A panel may hold frames of its own.
  watchFrameDocs(frameDoc, (inner) => listenInFrame(inner, host));
}

/**
 * Hear the shell's shortcuts in `doc` (the hub's document, or a pop-out
 * window's) and in its panel frames. Idempotent per document.
 * @param {Document | null | undefined} [doc]
 * @returns {void}
 */
export function installShellKeys(doc = document) {
  if (!doc || wired.has(doc)) return;
  wired.add(doc);
  doc.addEventListener('keydown', onWindowKey, true);
  watchFrameDocs(doc, (frameDoc) => listenInFrame(frameDoc, doc));
}

/** Tests only: forget which documents listen. */
export function resetShellKeys() {
  wired = new WeakSet();
}
