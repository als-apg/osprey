// @ts-check
/* OSPREY Web Terminal — the base context menu
 *
 * The menu a right-click opens where nothing else answers it: a splitter, the
 * settings drawer, a panel's page. It is the fallback place of the shell's
 * dispatcher (place-menu.js), so a surface with a menu of its own keeps that
 * menu unchanged, and a surface that left the event to the browser on purpose
 * (a text field, selected chat text) still gets the browser's menu.
 *
 *   Switch to light · Search everything · Keyboard shortcuts · Settings
 *
 * The rows are about the terminal, never about what is under the pointer, and
 * are the same everywhere. The last three open chrome that lives in the hub's
 * window, so a pop-out window lists the theme row alone.
 *
 * The browser keeps its menu on a link, an image, a video, editable text and
 * selected text: Open in New Tab, Save Image and Copy are the browser's. In a
 * panel whose page does not load the design system's menu styles (CANOPY's
 * viewer), the menu is drawn over the panel by the document holding it
 * (place-menu.js menuSite); with no such document, the browser keeps its menu.
 * Shift+right-click reaches the browser's menu everywhere, as for every
 * OSPREY menu (context-menu.js).
 *
 * No import-time side effects: app.js installs it.
 */

import { getTheme, modeOf, toggleTheme } from '/design-system/js/theme-manager.js';
import { hintFor } from './key-bindings.js';
import { menuSite, setFallbackPlace } from './place-menu.js';

/** @typedef {import('/design-system/js/context-menu.js').MenuItem} MenuItem */

/** The menu's accessible name. */
export const ARIA_LABEL = 'OSPREY';

/** Targets on which the browser keeps its own menu. */
const BROWSER_KEEPS =
  'a[href], img, video, audio, [contenteditable]:not([contenteditable="false"])';

/** The Settings row's trigger (settings-warning-gate.js opens the drawer from its click). */
const SETTINGS_TRIGGER = '[data-drawer-trigger="settings-drawer"]';

/**
 * @typedef {object} BaseMenuDeps
 * @property {() => void} openPalette - opens the command palette
 */

/**
 * Whether a selection covers part of `el`.
 * @param {Element} el
 * @returns {boolean}
 */
function holdsSelection(el) {
  const selection = el.ownerDocument?.getSelection?.();
  if (!selection || selection.isCollapsed) return false;
  for (let i = 0; i < selection.rangeCount; i += 1) {
    const range = selection.getRangeAt(i);
    if (!range.collapsed && range.intersectsNode(el)) return true;
  }
  return false;
}

/**
 * Open the Keyboard shortcuts list the way ☰ More does: beside its own row,
 * with the menu open beneath it.
 * @param {Document} doc
 */
function openShortcuts(doc) {
  const menu = doc.getElementById('more-menu');
  if (menu?.hidden) doc.getElementById('more-btn')?.click();
  /** @type {HTMLElement | null | undefined} */ (
    menu?.querySelector('[data-more="shortcuts"]')
  )?.click();
}

/**
 * The base menu's rows.
 * @param {object} options
 * @param {boolean} options.inHub - whether the hub's window shows the menu
 * @param {BaseMenuDeps} options.deps
 * @param {Document} [options.hub] - the hub's document
 * @returns {MenuItem[]}
 */
export function baseMenuRows({ inHub, deps, hub = document }) {
  const next = modeOf(/** @type {string} */ (getTheme())) === 'dark' ? 'light' : 'dark';
  /** @type {MenuItem[]} */
  const rows = [
    {
      label: `Switch to ${next}`,
      glyph: next === 'light' ? '☀' : '☾',
      hint: hintFor('theme-toggle'),
      run: () => toggleTheme(),
    },
  ];
  if (!inHub) return rows;
  rows.push(
    { divider: true },
    { label: 'Search everything', hint: hintFor('palette'), run: () => deps.openPalette() },
    { label: 'Keyboard shortcuts', run: () => openShortcuts(hub) },
    {
      label: 'Settings',
      hint: hintFor('settings'),
      run: () => /** @type {HTMLElement | null} */ (hub.querySelector(SETTINGS_TRIGGER))?.click(),
    }
  );
  return rows;
}

/**
 * Make the base menu the dispatcher's fallback place.
 * @param {BaseMenuDeps} deps
 * @returns {() => void} removes it again
 */
export function installBaseMenu(deps) {
  const hub = document;
  return setFallbackPlace({
    match: () => true,
    ariaLabel: ARIA_LABEL,
    build: (el, event) => {
      const doc = el.ownerDocument;
      if (!doc || !menuSite(el)) return [];
      // The menu key on nothing in particular is the browser's.
      if (event.type === 'keydown' && (el === doc.body || el === doc.documentElement)) return [];
      if (el.closest(BROWSER_KEEPS) || holdsSelection(el)) return [];
      // A panel frame is shown in the window of the document that holds it.
      const inHub = doc.defaultView?.top === hub.defaultView;
      return baseMenuRows({ inHub, deps, hub });
    },
  });
}
