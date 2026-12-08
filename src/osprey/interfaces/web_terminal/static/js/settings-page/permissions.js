// @ts-check
/* OSPREY Web Terminal — the settings page's Permissions detail
 *
 * Read side only: every action the approval check governs in this login's
 * render, grouped, with its value as text. Above the groups, the sentence
 * when the approval check is off, and the one sentence naming the actions
 * that follow the write switch instead of a value here. The fixed actions sit
 * under a collapsed disclosure. A value set for this login only carries the
 * mark the server spells. Every word comes from GET /api/settings/permissions.
 */

import { fetchJSON } from '../api.js';
import { el } from '/design-system/js/dom.js';
import { icon } from '/design-system/js/icons.js';
import { renderState } from '/design-system/js/panel-state.js';
import { registerSettingsDetail, textEl } from './page.js';

/**
 * One governed action.
 * @typedef {{
 *   label: string,
 *   value: string,
 *   asks: boolean,
 *   scope: string | null,
 *   login_only: string | null,
 * }} PermissionRow
 */

/**
 * `GET /api/settings/permissions`.
 * @typedef {{
 *   label: string,
 *   approval_off: string | null,
 *   write_switch: { actions: string[], follows: string | null },
 *   groups: Array<{ name: string, rows: PermissionRow[] }>,
 *   fixed: { label: string, items: string[] },
 * }} PermissionsPayload
 */

/**
 * The write-switch sentence: the actions' phrases, as the server spells
 * them, joined as one list, then the sentence end.
 * @param {{ actions: string[], follows: string | null }} writeSwitch
 * @returns {string}  empty when no action follows the write switch
 */
export function writeSwitchSentence(writeSwitch) {
  const phrases = writeSwitch.actions ?? [];
  if (!phrases.length || !writeSwitch.follows) return '';
  const list =
    phrases.length === 1
      ? phrases[0]
      : `${phrases.slice(0, -1).join(', ')} and ${phrases[phrases.length - 1]}`;
  return `${list} ${writeSwitch.follows}`;
}

/** @param {PermissionRow} row */
function permissionRow(row) {
  const node = el('div', 'row');
  node.dataset.name = row.label;
  const lbl = el('span', 'lbl wide');
  lbl.textContent = row.label;
  const val = el('span', 'val');
  val.textContent = row.value;
  node.append(lbl, val);
  if (row.login_only) {
    const mark = el('span', 'sec login-only');
    mark.textContent = row.login_only;
    node.appendChild(mark);
  }
  return node;
}

/** @param {{ label: string, items: string[] }} fixed */
function fixedSection(fixed) {
  const wrap = el('div', 'settings-fixed');
  const toggle = /** @type {HTMLButtonElement} */ (el('button', 'osprey-nav-row row fixed-toggle'));
  toggle.type = 'button';
  toggle.setAttribute('aria-expanded', 'false');
  const chev = el('span', 'chev');
  chev.appendChild(icon('chevron-right'));
  const lbl = el('span', 'lbl wide');
  lbl.textContent = `${fixed.label} (${fixed.items.length})`;
  toggle.append(chev, lbl);
  const list = el('div', 'fixed-items');
  list.hidden = true;
  for (const item of fixed.items) list.appendChild(textEl(item, 'line sec'));
  toggle.addEventListener('click', () => {
    const open = list.hidden;
    list.hidden = !open;
    toggle.setAttribute('aria-expanded', String(open));
    chev.replaceChildren(icon(open ? 'chevron-down' : 'chevron-right'));
  });
  wrap.append(toggle, list);
  return wrap;
}

/**
 * Draw the detail from its payload.
 * @param {HTMLElement} body
 * @param {PermissionsPayload} data
 * @param {string} [name]  the action to bring into view
 */
export function drawPermissions(body, data, name) {
  /** @type {HTMLElement[]} */
  const parts = [];
  if (data.approval_off) parts.push(textEl(data.approval_off, 'line warn approval-off'));
  const sentence = writeSwitchSentence(data.write_switch ?? { actions: [], follows: null });
  if (sentence) parts.push(textEl(sentence, 'line write-switch'));
  for (const group of data.groups ?? []) {
    const block = el('div', 'settings-group');
    block.dataset.group = group.name;
    block.appendChild(textEl(group.name, 'ghead'));
    for (const row of group.rows) block.appendChild(permissionRow(row));
    parts.push(el('div', 'rule'), block);
  }
  if (data.fixed?.items?.length) parts.push(el('div', 'rule'), fixedSection(data.fixed));
  body.replaceChildren(...parts);
  if (name) {
    const hit = [...body.querySelectorAll('[data-name]')].find(
      (node) => /** @type {HTMLElement} */ (node).dataset.name === name
    );
    if (hit) {
      hit.setAttribute('aria-current', 'true');
      hit.scrollIntoView?.({ block: 'nearest' });
    }
  }
}

/** @type {import('./page.js').DetailRenderer} */
export function renderPermissions(body, context) {
  void loadPermissions(body, context);
}

/**
 * @param {HTMLElement} body
 * @param {Parameters<import('./page.js').DetailRenderer>[1]} context
 */
async function loadPermissions(body, context) {
  renderState(body, { loading: true, message: `Loading ${context.label}` });
  /** @type {PermissionsPayload} */
  let data;
  try {
    data = await fetchJSON('/api/settings/permissions');
  } catch {
    if (body.isConnected) body.replaceChildren(textEl(`${context.label} unavailable.`, 'line sec'));
    return;
  }
  if (!body.isConnected) return;
  drawPermissions(body, data, context.name);
}

registerSettingsDetail('permissions', renderPermissions);
