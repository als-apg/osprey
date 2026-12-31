// @ts-check
/**
 * OSPREY Channel Finder — the parts of a polled view
 *
 * A view that reads its answers again every few seconds writes each of its
 * parts here: a part is rewritten only when its markup changed, and the focus
 * stays on the same control, so a poll does not disturb the reader.
 */

import { renderState } from '/design-system/js/panel-state.js';

/** The markup, or the state, each part was last written with. @type {WeakMap<Element, string>} */
const written = new WeakMap();

/** The data attributes that name a control, so the focus finds it in new markup. */
const CONTROL_KEYS = ['group', 'state', 'action', 'fold', 'name'];

/**
 * What finds a control again in new markup; `''` when nothing does.
 * @param {HTMLElement} control
 * @returns {string}
 */
export function controlSelector(control) {
  if (control.matches('a[href]')) {
    return `a[href="${CSS.escape(control.getAttribute('href') ?? '')}"]`;
  }
  const key = CONTROL_KEYS.find((name) => control.dataset[name] !== undefined);
  if (!key) return '';
  const { id } = control.dataset;
  return (
    `[data-${key}="${CSS.escape(control.dataset[key] ?? '')}"]` +
    (id ? `[data-id="${CSS.escape(id)}"]` : '')
  );
}

/**
 * Write `html` into a part unless it already holds that markup; the focus,
 * when inside, moves to the same control in the new markup, or to the part's
 * first button where that control is gone.
 * @param {HTMLElement} el
 * @param {string} html
 */
export function writePart(el, html) {
  if (written.get(el) === html) return;
  const active = document.activeElement;
  const inside = active instanceof HTMLElement && el.contains(active);
  const selector = inside ? controlSelector(active) : '';
  el.innerHTML = html;
  written.set(el, html);
  if (!inside) return;
  const again = selector ? el.querySelector(selector) : null;
  /** @type {HTMLElement|null} */ (again ?? el.querySelector('button'))?.focus();
}

/**
 * Show a centred state in a part unless it already says the same.
 * @param {HTMLElement} el
 * @param {import('/design-system/js/panel-state.js').PanelState} content
 */
export function writeState(el, content) {
  const key = JSON.stringify(content);
  if (written.get(el) === key) return;
  renderState(el, content);
  written.set(el, key);
}
