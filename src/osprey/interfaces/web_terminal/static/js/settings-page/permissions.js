// @ts-check
/* OSPREY Web Terminal — the settings page's Permissions detail
 *
 * Every action the approval check governs in this login's render, grouped.
 * Above the groups, the sentence when the approval check is off, and the one
 * sentence naming the actions that follow the write switch instead of a value
 * here. The fixed actions sit under a collapsed disclosure. A value set for
 * this login only carries the mark the server spells.
 *
 * A row the login may propose is a native dropdown over the values its
 * `change` object serves (never runs, asks me first, runs without asking); picking one
 * stages a line in the tray (draft.js), and the row then reads "proposed"
 * with the marks the server returned. A row the login may not propose shows
 * its value and why; a login with no tray sees values only and the one
 * no-tray line. Every word comes from GET /api/settings/permissions and the
 * settings-changes copy of GET /api/settings.
 *
 * Each group, and the fixed actions, is a child of the section's tree row:
 * its opening carries `data-toc` equal to the child's name, so selecting the
 * child scrolls the detail there.
 */

import { fetchJSON } from '../api.js';
import { el } from '/design-system/js/dom.js';
import { icon } from '/design-system/js/icons.js';
import { renderState } from '/design-system/js/panel-state.js';
import {
  helpTitle,
  infoTip,
  registerSettingsDetail,
  registerSettingsTreeChildren,
  textEl,
} from './page.js';
import {
  NO_STAGING,
  changesOf,
  errorNote,
  followDraft,
  liveStaging,
  noTrayLine,
  offersControl,
  proposedNote,
  refusalNote,
  selectControl,
} from './draft.js';

/** @typedef {import('./draft.js').RowChange} RowChange */
/** @typedef {import('./draft.js').Staging} Staging */

/**
 * One governed action.
 * @typedef {{
 *   label: string,
 *   value: string,
 *   asks: boolean,
 *   scope: string | null,
 *   login_only: string | null,
 *   change?: RowChange,
 * }} PermissionRow
 */

/**
 * `GET /api/settings/permissions`.
 * @typedef {{
 *   label: string,
 *   approval_off: string | null,
 *   write_switch: { actions: string[], follows: string | null },
 *   groups: Array<{ name: string, help?: string | null, rows: PermissionRow[] }>,
 *   policy_words?: Record<string, string>,
 *   fixed: { label: string, help?: string | null, items: string[] },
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

/**
 * How each approval policy reads: the words the server serves for it.
 * @param {PermissionsPayload} data
 * @returns {(value: any) => string}
 */
function policyWords(data) {
  const words = data.policy_words ?? {};
  return (value) => words[String(value)] ?? String(value);
}

/**
 * @param {PermissionRow} row
 * @param {Staging} staging
 * @param {(value: any) => string} word
 * @returns {HTMLElement[]}  the row, and its staging error under it
 */
function permissionRow(row, staging, word) {
  const node = el('div', 'row');
  node.dataset.name = row.label;
  const lbl = el('span', 'lbl wide');
  lbl.textContent = row.label;
  const val = el('span', 'val');
  const change = row.change;
  if (offersControl(staging, change)) {
    val.appendChild(selectControl(staging, change, row.label, word));
  } else {
    val.textContent = row.value;
  }
  node.append(lbl, val);
  if (row.login_only) {
    const mark = el('span', 'sec login-only');
    mark.textContent = row.login_only;
    node.appendChild(mark);
  }
  for (const note of [proposedNote(staging, change), refusalNote(staging, change)]) {
    if (note) node.appendChild(note);
  }
  const error = errorNote(staging, change);
  return error ? [node, error] : [node];
}

/** @param {{ label: string, help?: string | null, items: string[] }} fixed */
function fixedSection(fixed) {
  const wrap = el('div', 'settings-fixed');
  wrap.dataset.toc = fixed.label;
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
  // The "?" sits beside the toggle, never inside it, so the toggle keeps its click.
  const head = el('div', 'fixed-head with-help');
  head.append(toggle);
  if (fixed.help) head.append(infoTip(fixed.help, fixed.label));
  wrap.append(head, list);
  return wrap;
}

/**
 * Draw the detail from its payload.
 * @param {HTMLElement} body
 * @param {PermissionsPayload} data
 * @param {string} [name]  the action to bring into view
 * @param {Staging} [staging]  what the controls read and call; values only without one
 */
export function drawPermissions(body, data, name, staging = NO_STAGING) {
  const word = policyWords(data);
  /** @type {HTMLElement[]} */
  const parts = [];
  const noTray = noTrayLine(staging);
  if (noTray) parts.push(noTray);
  if (data.approval_off) parts.push(textEl(data.approval_off, 'line warn approval-off'));
  const sentence = writeSwitchSentence(data.write_switch ?? { actions: [], follows: null });
  if (sentence) parts.push(textEl(sentence, 'line write-switch'));
  for (const group of data.groups ?? []) {
    const block = el('div', 'settings-group');
    block.dataset.group = group.name;
    block.dataset.toc = group.name;
    block.appendChild(helpTitle(group.name, group.help));
    for (const row of group.rows) block.append(...permissionRow(row, staging, word));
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
  const changes = changesOf(context.overview);
  const staging = changes ? liveStaging(changes) : NO_STAGING;
  drawPermissions(body, data, context.name, staging);
  followDraft(body, changes, () => drawPermissions(body, data, undefined, staging));
}

/**
 * The section's tree children: each group, then the fixed actions.
 * @param {PermissionsPayload} data
 * @returns {Array<import('./tree.js').TreeChild>}
 */
function permissionChildren(data) {
  const kids = (data.groups ?? []).map((group) => ({ name: group.name, label: group.name }));
  const fixed = data.fixed;
  if (fixed?.items?.length)
    kids.push({ name: fixed.label, label: `${fixed.label} (${fixed.items.length})` });
  return kids;
}

registerSettingsDetail('permissions', renderPermissions);
registerSettingsTreeChildren('permissions', async () =>
  permissionChildren(await fetchJSON('/api/settings/permissions'))
);
