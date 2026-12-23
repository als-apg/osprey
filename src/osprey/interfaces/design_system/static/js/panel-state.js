// @ts-check
/*
 * OSPREY Design System — the centred state of a panel or a pane.
 *
 * One look for empty, error and unreachable (DESIGN.md §12, "Panel chrome
 * standard"): an icon, one message, an optional second line, and at most one
 * action (Retry, or the one obvious next step). Logs and technical details
 * (an env var name, an exit code) do not go here: put them behind an Info
 * icon (`info-popover.js`) or in the panel's menu. The visual half is
 * `.osprey-state` in primitives.css.
 *
 * A pane that waits for its first data (loading, connecting, searching) is
 * the same call with `loading: true`. It shows the loading state of
 * `loading.js` (the mark, the message and the sweep bar) in place of an icon:
 * the look the web terminal has at start-up and on a tile whose panel loads.
 *
 * @module panel-state
 */

import { icon as buildIcon } from './icons.js';
import { loadingState } from './loading.js';

/**
 * @typedef {object} PanelStateAction
 * @property {string} label the button text
 * @property {(event: MouseEvent) => void} onClick
 */

/**
 * @typedef {object} PanelState
 * @property {string} [icon] an `icons.js` name; required unless `loading`
 * @property {boolean} [loading] the pane waits for its first data: the
 *   loading state replaces the icon, and `icon` is not used
 * @property {string} message one short line
 * @property {string} [detail] an optional second line
 * @property {PanelStateAction} [action] at most one action
 */

/**
 * Replace the content of `host` with a centred state.
 *
 * @param {HTMLElement} host the pane or panel body to fill
 * @param {PanelState} state
 * @returns {HTMLElement} the `.osprey-state` root
 * @throws {Error} on an unknown or a missing icon name (from `icons.js`)
 */
export function renderState(host, { icon, loading, message, detail, action }) {
  const root = loading ? loadingRoot(message, detail) : iconRoot(icon, message, detail);

  if (action) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'osprey-btn';
    button.textContent = action.label;
    button.addEventListener('click', (event) => action.onClick(event));
    root.append(button);
  }

  host.replaceChildren(root);
  return root;
}

/**
 * The icon kind of the state: the icon, the message and the second line.
 * @param {string | undefined} icon
 * @param {string} message
 * @param {string} [detail]
 * @returns {HTMLElement}
 */
function iconRoot(icon, message, detail) {
  const root = document.createElement('div');
  root.className = 'osprey-state';
  root.setAttribute('role', 'status');
  root.append(buildIcon(/** @type {string} */ (icon)));

  const text = document.createElement('p');
  text.className = 'osprey-state-message';
  text.textContent = message;
  root.append(text);

  if (detail) {
    const more = document.createElement('p');
    more.className = 'osprey-state-detail';
    more.textContent = detail;
    root.append(more);
  }
  return root;
}

/**
 * The loading kind of the state: the compact loading state of `loading.js`,
 * sized and announced as a state. The bar goes under the second line.
 * @param {string} message
 * @param {string} [detail]
 * @returns {HTMLElement}
 */
function loadingRoot(message, detail) {
  const root = loadingState({ text: message, compact: true });
  root.classList.add('osprey-state');
  root.setAttribute('role', 'status');
  root.querySelector('.osprey-loading-text')?.classList.add('osprey-state-message');
  if (detail) {
    const more = document.createElement('p');
    more.className = 'osprey-loading-detail osprey-state-detail';
    more.textContent = detail;
    root.querySelector('.osprey-loading-bar')?.before(more);
  }
  return root;
}

/**
 * The loading state as markup, for a pane whose template is one string. The
 * same element `renderState(host, {loading: true, message, detail})` puts in
 * a pane; the message and the detail are escaped.
 *
 * @param {string} message one short line
 * @param {string} [detail] an optional second line
 * @returns {string} the outer HTML of the `.osprey-state` root
 */
export function loadingStateHtml(message, detail) {
  return loadingRoot(message, detail).outerHTML;
}

/**
 * Remove the state `renderState` put in `host`, and nothing else.
 *
 * @param {HTMLElement} host
 * @returns {void}
 */
export function clearState(host) {
  for (const child of Array.from(host.children)) {
    if (child.classList.contains('osprey-state')) child.remove();
  }
}
