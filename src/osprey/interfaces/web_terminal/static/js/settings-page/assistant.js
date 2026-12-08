// @ts-check
/* OSPREY Web Terminal — Settings page: the Assistant detail
 *
 * What the assistant of this login's render is given: its instruction
 * pieces, its helpers and its skills, read from GET /api/settings/assistant.
 * Every value is text; nothing here edits. An instruction piece or a helper
 * opens in place to quote what it carries. Words come from the payload
 * (registry copy and render data), apart from the group heads and the
 * `Reaches` and `On` words the page draws itself. A skill is listed exactly
 * when the render holds it, so the settings-editing skill appears only where
 * the render gave it (the admin login).
 */

import { fetchJSON } from '../api.js';
import { el } from '/design-system/js/dom.js';
import { icon } from '/design-system/js/icons.js';
import { renderState } from '/design-system/js/panel-state.js';
import { registerSettingsDetail, textEl } from './page.js';

/**
 * @typedef {{ name: string, description: string, body: string }} InstructionPiece
 * @typedef {{
 *   name: string,
 *   description: string,
 *   reaches: string[],
 *   write_switch: string[],
 *   follows_write_switch: string | null,
 *   no_machine_writes: string | null,
 * }} Helper
 * @typedef {{ name: string, description: string, login_only: string | null }} Skill
 * @typedef {{
 *   label: string,
 *   instructions: { line: string, items: InstructionPiece[] },
 *   helpers: Helper[],
 *   skills: Skill[],
 * }} AssistantPayload
 * @typedef {Parameters<import('./page.js').DetailRenderer>[1]} DetailContext
 */

/**
 * The read-only line naming what a helper reaches: its servers' phrases,
 * then the write-switch actions it holds with the phrase saying they follow
 * the switch, or the statement that it makes no machine writes.
 * @param {Helper} helper
 * @returns {string}
 */
export function reachesLine(helper) {
  const parts = [...helper.reaches];
  if (helper.write_switch.length) {
    const writes = helper.write_switch.join(', ');
    parts.push(helper.follows_write_switch ? `${writes}, ${helper.follows_write_switch}` : writes);
  }
  const sentences = [];
  if (parts.length) sentences.push(`Reaches: ${parts.join(', ')}.`);
  if (helper.no_machine_writes) sentences.push(`${helper.no_machine_writes}.`);
  return sentences.join(' ');
}

/** Quote an authored body as written, wrapped to the drawer's width. */
function quote(/** @type {string} */ body) {
  const pre = el('pre', 'mono line quote');
  pre.style.whiteSpace = 'pre-wrap';
  pre.style.margin = '0';
  pre.textContent = body;
  return pre;
}

/**
 * A row that opens in place: name, one-line value, chevron; the panel under
 * it holds what opening shows.
 * @param {string} name
 * @param {string} value
 * @param {HTMLElement[]} content
 * @returns {HTMLElement}
 */
function disclosure(name, value, content) {
  const item = el('div', 'settings-item');
  item.dataset.name = name;
  const row = /** @type {HTMLButtonElement} */ (el('button', 'osprey-nav-row row'));
  row.type = 'button';
  row.setAttribute('aria-expanded', 'false');
  const lbl = el('span', 'lbl');
  lbl.textContent = name;
  const val = el('span', 'val');
  val.textContent = value;
  const chev = el('span', 'chev');
  chev.appendChild(icon('chevron-right'));
  row.append(lbl, val, chev);
  const panel = el('div', 'settings-open');
  panel.hidden = true;
  panel.append(...content);
  row.addEventListener('click', () => setOpen(item, Boolean(panel.hidden)));
  item.append(row, panel);
  return item;
}

/** @param {HTMLElement} item @param {boolean} open */
function setOpen(item, open) {
  const row = item.querySelector(':scope > .row');
  const panel = /** @type {HTMLElement | null} */ (item.querySelector(':scope > .settings-open'));
  if (!row || !panel) return;
  panel.hidden = !open;
  row.setAttribute('aria-expanded', String(open));
  const chev = row.querySelector('.chev');
  chev?.replaceChildren(icon(open ? 'chevron-down' : 'chevron-right'));
}

/** @param {Skill} skill */
function skillRow(skill) {
  const row = el('div', 'row settings-item');
  row.dataset.name = skill.name;
  const lbl = el('span', 'lbl');
  lbl.textContent = skill.name;
  const val = el('span', 'val');
  val.textContent = skill.description;
  const state = el('span', 'sec state');
  state.textContent = skill.login_only ? `On, ${skill.login_only}` : 'On';
  row.append(lbl, val, state);
  return row;
}

/**
 * Draw the detail from its payload.
 * @param {HTMLElement} body
 * @param {AssistantPayload} data
 */
function draw(body, data) {
  const nodes = [];
  const pieces = data.instructions.items;
  if (pieces.length) {
    nodes.push(textEl(`Instructions, ${data.instructions.line}`, 'ghead'));
    for (const piece of pieces) {
      nodes.push(disclosure(piece.name, piece.description, [quote(piece.body)]));
    }
  }
  if (data.helpers.length) {
    if (nodes.length) nodes.push(el('div', 'rule'));
    nodes.push(textEl('Helpers', 'ghead'));
    for (const helper of data.helpers) {
      const content = [];
      if (helper.description) content.push(textEl(helper.description, 'line'));
      const reaches = reachesLine(helper);
      if (reaches) content.push(textEl(reaches, 'line sec reaches'));
      content.push(textEl('On', 'line state'));
      nodes.push(disclosure(helper.name, helper.description, content));
    }
  }
  if (data.skills.length) {
    if (nodes.length) nodes.push(el('div', 'rule'));
    nodes.push(textEl('Skills', 'ghead'));
    for (const skill of data.skills) nodes.push(skillRow(skill));
  }
  body.replaceChildren(...nodes);
}

/**
 * Bring the named instruction piece, helper or skill into view, opening it
 * when it opens.
 * @param {HTMLElement} body
 * @param {string} name
 */
function reveal(body, name) {
  const item = [
    .../** @type {NodeListOf<HTMLElement>} */ (body.querySelectorAll('.settings-item')),
  ].find((node) => node.dataset.name === name);
  if (!item) return;
  if (item.querySelector(':scope > .settings-open')) setOpen(item, true);
  item.scrollIntoView?.({ block: 'nearest' });
}

/**
 * Render the Assistant detail into `body`.
 * @param {HTMLElement} body
 * @param {DetailContext} context
 * @param {() => Promise<AssistantPayload>} [load]
 * @returns {Promise<void>}
 */
export async function renderAssistant(
  body,
  context,
  load = () => fetchJSON('/api/settings/assistant')
) {
  renderState(body, { loading: true, message: 'Loading' });
  /** @type {AssistantPayload} */
  let data;
  try {
    data = await load();
  } catch {
    if (body.isConnected) body.replaceChildren(textEl('Assistant unavailable.', 'line sec'));
    return;
  }
  if (!body.isConnected) return;
  draw(body, data);
  if (context.name) reveal(body, context.name);
}

registerSettingsDetail('assistant', (body, context) => void renderAssistant(body, context));
