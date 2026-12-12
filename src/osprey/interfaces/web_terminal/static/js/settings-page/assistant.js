// @ts-check
/* OSPREY Web Terminal — Settings page: the Assistant detail
 *
 * What the assistant of this login's render is given: its instruction
 * pieces, its helpers and its skills, read from GET /api/settings/assistant,
 * one tab each (a tablist drawn as the shared segmented control), each tab's
 * title with its "?". The arrow keys, Home and End move between the tabs.
 * The tab shown survives a redraw, and an entry brought into view opens its
 * tab first. Instructions and helpers are text. An instruction piece or a helper
 * opens in place to quote what it carries. Words come from the payload
 * (registry copy and render data), apart from the group heads and the
 * `Reaches` and `On` words the page draws itself. A skill is listed exactly
 * when the render holds it, so the settings-editing skill appears only where
 * the render gave it (the admin login).
 *
 * Skills carry a native switch where the login may propose it, drawn from the
 * skill's `change` object: turning a skill off for every login (the admin's
 * alone), and turning on, for this login only, one of the OSPREY library
 * skills the render does not carry. A switch stages a line in the tray
 * (draft.js); the row then reads "proposed" with the marks the server
 * returned. A skill the login may not change shows why, and a login that
 * cannot keep skills of its own is told so in place of the switch.
 */

import { fetchJSON } from '../api.js';
import { el } from '/design-system/js/dom.js';
import { icon } from '/design-system/js/icons.js';
import { renderState } from '/design-system/js/panel-state.js';
import { helpTitle, registerSettingsDetail, textEl } from './page.js';
import {
  CONTROL_WORDS,
  NO_STAGING,
  changesOf,
  errorNote,
  followDraft,
  liveStaging,
  noTrayLine,
  offersControl,
  proposedNote,
  refusalNote,
  switchControl,
} from './draft.js';

/** @typedef {import('./draft.js').RowChange} RowChange */
/** @typedef {import('./draft.js').Staging} Staging */

/** The handle prefix of a skill every login of the render carries. */
const EVERY_LOGIN_SKILL = 'skills:';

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
 * @typedef {{
 *   name: string,
 *   description: string,
 *   login_only: string | null,
 *   change?: RowChange,
 * }} Skill
 * @typedef {{ name: string, change: RowChange }} SkillCandidate
 * @typedef {{ label: string, help: string }} Tab
 * @typedef {{ instructions: Tab, helpers: Tab, skills: Tab, library: { help: string } }} Tabs
 * @typedef {{
 *   label: string,
 *   tabs: Tabs,
 *   instructions: { line: string, items: InstructionPiece[] },
 *   helpers: Helper[],
 *   skills: Skill[],
 *   skill_candidates?: SkillCandidate[],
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

/**
 * A skill's switch, after the words saying whom it reaches.
 * @param {Staging} staging
 * @param {RowChange} change
 * @param {string} name
 * @returns {HTMLElement[]}
 */
function skillSwitch(staging, change, name) {
  const reach = change.handle.startsWith(EVERY_LOGIN_SKILL)
    ? CONTROL_WORDS.off_every_login
    : CONTROL_WORDS.this_login_only;
  return [textEl(reach, 'sec reach', 'span'), switchControl(staging, change, name)];
}

/**
 * The notes after a skill's state: "proposed" with the marks, or why there is no switch.
 * @param {HTMLElement} row
 * @param {Staging} staging
 * @param {RowChange | undefined} change
 * @returns {HTMLElement}
 */
function skillItem(row, staging, change) {
  for (const note of [proposedNote(staging, change), refusalNote(staging, change)]) {
    if (note) row.appendChild(note);
  }
  const error = errorNote(staging, change);
  if (!error) return row;
  const item = el('div', 'skill-item');
  item.append(row, error);
  return item;
}

/**
 * @param {Skill} skill
 * @param {Staging} staging
 */
function skillRow(skill, staging) {
  const row = el('div', 'row settings-item');
  row.dataset.name = skill.name;
  const lbl = el('span', 'lbl');
  lbl.textContent = skill.name;
  const val = el('span', 'val');
  val.textContent = skill.description;
  row.append(lbl, val);
  if (offersControl(staging, skill.change)) {
    row.append(...skillSwitch(staging, skill.change, skill.name));
  } else {
    const state = el('span', 'sec state');
    state.textContent = skill.login_only ? `On, ${skill.login_only}` : 'On';
    row.appendChild(state);
  }
  return skillItem(row, staging, skill.change);
}

/**
 * An OSPREY library skill the render does not carry, to turn on for this login.
 * @param {SkillCandidate} candidate
 * @param {Staging} staging
 */
function candidateRow(candidate, staging) {
  const row = el('div', 'row settings-item skill-candidate');
  row.dataset.name = candidate.name;
  const lbl = el('span', 'lbl wide');
  lbl.textContent = candidate.name;
  row.appendChild(lbl);
  if (offersControl(staging, candidate.change)) {
    row.append(...skillSwitch(staging, candidate.change, candidate.name));
  }
  return skillItem(row, staging, candidate.change);
}

/** The tabs, in order; a tab is drawn when it has something to show. */
const TABS = /** @type {const} */ (['instructions', 'helpers', 'skills']);

/** The keys that move between tabs, each mapped to the next index. */
const TAB_KEYS = /** @type {Record<string, (at: number, count: number) => number>} */ ({
  ArrowRight: (at, count) => (at + 1) % count,
  ArrowLeft: (at, count) => (at - 1 + count) % count,
  Home: () => 0,
  End: (_at, count) => count - 1,
});

/** The selected look of the segmented control, carried by a tab's `aria-selected`. */
const SELECTED_LOOK = /** @type {const} */ ({
  background: 'var(--surface-selected)',
  color: 'var(--text-primary)',
  'box-shadow': 'inset 0 0 0 1px var(--border-default)',
});

/** The tab a search answer of each kind lands in. */
const TAB_OF_KIND = /** @type {Record<string, string>} */ ({ helper: 'helpers', skill: 'skills' });

/**
 * Each tab's panel content, empty for a tab with nothing to show.
 * @param {AssistantPayload} data
 * @param {Staging} staging
 * @returns {Record<string, HTMLElement[]>}
 */
function tabContents(data, staging) {
  const tabs = data.tabs;
  /** @type {Record<string, HTMLElement[]>} */
  const found = { instructions: [], helpers: [], skills: [] };
  const pieces = data.instructions.items;
  if (pieces.length) {
    found.instructions.push(
      helpTitle(`${tabs.instructions.label}, ${data.instructions.line}`, tabs.instructions.help)
    );
    for (const piece of pieces) {
      found.instructions.push(disclosure(piece.name, piece.description, [quote(piece.body)]));
    }
  }
  if (data.helpers.length) {
    found.helpers.push(helpTitle(tabs.helpers.label, tabs.helpers.help));
    for (const helper of data.helpers) {
      const content = [];
      if (helper.description) content.push(textEl(helper.description, 'line'));
      const reaches = reachesLine(helper);
      if (reaches) content.push(textEl(reaches, 'line sec reaches'));
      content.push(textEl('On', 'line state'));
      found.helpers.push(disclosure(helper.name, helper.description, content));
    }
  }
  if (data.skills.length) {
    found.skills.push(helpTitle(tabs.skills.label, tabs.skills.help));
    for (const skill of data.skills) found.skills.push(skillRow(skill, staging));
  }
  const candidates = staging.changes?.can_stage ? (data.skill_candidates ?? []) : [];
  if (candidates.length) {
    if (found.skills.length) found.skills.push(el('div', 'rule'));
    found.skills.push(helpTitle(CONTROL_WORDS.library, tabs.library.help));
    for (const candidate of candidates) found.skills.push(candidateRow(candidate, staging));
  }
  return found;
}

/**
 * Show the tab `value` and hide the others; the choice is kept on `body`.
 * @param {HTMLElement} body
 * @param {string} value
 */
function selectTab(body, value) {
  body.dataset.tab = value;
  for (const tab of /** @type {NodeListOf<HTMLButtonElement>} */ (
    body.querySelectorAll(':scope > .assistant-tabs > [role="tab"]')
  )) {
    const selected = tab.dataset.value === value;
    tab.setAttribute('aria-selected', String(selected));
    tab.tabIndex = selected ? 0 : -1;
    for (const [prop, look] of Object.entries(SELECTED_LOOK)) {
      tab.style.setProperty(prop, selected ? look : '');
    }
  }
  for (const panel of /** @type {NodeListOf<HTMLElement>} */ (
    body.querySelectorAll(':scope > .assistant-tab')
  )) {
    panel.hidden = panel.dataset.tab !== value;
  }
}

/**
 * Move to the tab an arrow key, Home or End names, focusing and showing it.
 * @param {HTMLElement} body
 * @param {HTMLElement} seg
 * @param {KeyboardEvent} event
 */
function moveTab(body, seg, event) {
  const next = TAB_KEYS[event.key];
  if (!next) return;
  const tabs = [
    .../** @type {NodeListOf<HTMLButtonElement>} */ (seg.querySelectorAll('[role="tab"]')),
  ];
  const at = tabs.findIndex((tab) => tab.getAttribute('aria-selected') === 'true');
  const target = tabs[next(Math.max(at, 0), tabs.length)];
  event.preventDefault();
  selectTab(body, target.dataset.value ?? '');
  target.focus();
}

/**
 * Draw the detail from its payload: one tab each for the instructions, the
 * helpers and the skills; the tab shown before a redraw stays shown.
 * @param {HTMLElement} body
 * @param {AssistantPayload} data
 * @param {Staging} [staging]  what the skill switches read and call; values only without one
 */
export function drawAssistant(body, data, staging = NO_STAGING) {
  const nodes = [];
  const noTray = noTrayLine(staging);
  if (noTray) nodes.push(noTray);
  const contents = tabContents(data, staging);
  const shown = TABS.filter((tab) => contents[tab].length);
  if (shown.length) {
    const seg = el('div', 'osprey-seg assistant-tabs');
    seg.setAttribute('role', 'tablist');
    seg.setAttribute('aria-label', data.label);
    for (const tab of shown) {
      const button = /** @type {HTMLButtonElement} */ (el('button'));
      button.type = 'button';
      button.id = `assistant-tab-${tab}`;
      button.setAttribute('role', 'tab');
      button.setAttribute('aria-controls', `assistant-panel-${tab}`);
      button.dataset.value = tab;
      button.textContent = data.tabs[tab].label;
      button.addEventListener('click', () => selectTab(body, tab));
      seg.appendChild(button);
    }
    seg.addEventListener('keydown', (event) => moveTab(body, seg, event));
    nodes.push(seg);
    for (const tab of shown) {
      const panel = el('div', 'assistant-tab');
      panel.id = `assistant-panel-${tab}`;
      panel.setAttribute('role', 'tabpanel');
      panel.setAttribute('aria-labelledby', `assistant-tab-${tab}`);
      panel.dataset.tab = tab;
      panel.append(...contents[tab]);
      nodes.push(panel);
    }
  }
  const kept = body.dataset.tab;
  body.replaceChildren(...nodes);
  if (shown.length) selectTab(body, kept && shown.some((t) => t === kept) ? kept : shown[0]);
}

/**
 * Bring the named instruction piece, helper or skill into view, opening its
 * tab first (the answer's kind's tab, else the first tab holding the name)
 * and opening the entry when it opens.
 * @param {HTMLElement} body
 * @param {string} name
 * @param {string} [kind]  the search answer's kind
 */
function reveal(body, name, kind) {
  const panels = [
    .../** @type {NodeListOf<HTMLElement>} */ (body.querySelectorAll(':scope > .assistant-tab')),
  ];
  const wanted = kind ? TAB_OF_KIND[kind] : undefined;
  const ordered = [
    ...panels.filter((panel) => panel.dataset.tab === wanted),
    ...panels.filter((panel) => panel.dataset.tab !== wanted),
  ];
  for (const panel of ordered) {
    const item = [
      .../** @type {NodeListOf<HTMLElement>} */ (panel.querySelectorAll('.settings-item')),
    ].find((node) => node.dataset.name === name);
    if (!item) continue;
    selectTab(body, panel.dataset.tab ?? '');
    if (item.querySelector(':scope > .settings-open')) setOpen(item, true);
    item.scrollIntoView?.({ block: 'nearest' });
    return;
  }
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
  const changes = changesOf(context.overview);
  const staging = changes ? liveStaging(changes) : NO_STAGING;
  drawAssistant(body, data, staging);
  if (context.name) reveal(body, context.name, context.kind);
  followDraft(body, changes, () => drawAssistant(body, data, staging));
}

registerSettingsDetail('assistant', (body, context) => void renderAssistant(body, context));
