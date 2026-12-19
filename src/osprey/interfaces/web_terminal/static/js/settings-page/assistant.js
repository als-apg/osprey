// @ts-check
/* OSPREY Web Terminal — Settings page: the Assistant detail
 *
 * What the assistant of this login's render is given, read from GET
 * /api/settings/assistant. Every assistant row of the tree lands here, and
 * the target decides the screen: the Assistant itself shows its instruction
 * pieces, helpers and skills, one tab each (a tablist drawn as the shared
 * segmented control), each tab's title with its "?"; the arrow keys, Home and
 * End move between the tabs, and the tab shown survives a redraw. Helpers or
 * Skills alone show that one list. The Instructions, a helper or skill by
 * name, or a part or heading of one, show that whole text in the text pane
 * (text-pane.js); a text is read only there. Every instruction piece, helper
 * and skill row with a text carries "Read its text", which selects it.
 * Words come from the payload (registry copy and render data) and the
 * overview's frame words, apart from the `Reaches` and `On` words the page
 * draws itself. A skill is listed exactly when the render holds it, so the
 * settings-editing skill appears only where the render gave it (the admin
 * login); a skill the record names that this login's build does not include
 * is listed after them as a greyed row with the served reason, and has no
 * text, so no word count.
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
import { renderState } from '/design-system/js/panel-state.js';
import { helpTitle, openTarget, registerSettingsDetail, textEl } from './page.js';
import { drawText, textOf } from './text-pane.js';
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
 *   gap: { label: string, count: number, reasons: string[], line: string },
 * }} LeftOutSkill
 * @typedef {import('./text-pane.js').WholeText} WholeText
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
 *   skills_left_out?: LeftOutSkill[],
 *   captions?: import('./text-pane.js').TextsPayload['captions'],
 *   texts?: WholeText[],
 * }} AssistantPayload
 * @typedef {import('./page.js').SettingsTarget} SettingsTarget
 * @typedef {{ open?: (target: SettingsTarget) => void, only?: string }} DrawOptions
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

/**
 * The text a row reads, as a target: a helper's or skill's own text, or the
 * text an instruction piece stands in (the Instructions first).
 * @param {AssistantPayload} data
 * @param {string} kind  `instructions` for a piece, else `helper` or `skill`
 * @param {string} name
 * @returns {SettingsTarget | null}
 */
function textTarget(data, kind, name) {
  if (kind !== 'instructions') {
    return textOf(data, { kind, name }) ? { section: 'assistant', kind, name } : null;
  }
  const texts = Array.isArray(data.texts) ? data.texts : [];
  const holder = [...texts]
    .sort((a, b) => Number(b.kind === 'instructions') - Number(a.kind === 'instructions'))
    .find((text) => text.parts.some((part) => part.name === name && part.shown !== 'gap'));
  if (!holder) return null;
  return holder.kind === 'instructions'
    ? { section: 'assistant', kind: holder.kind, part: name }
    : { section: 'assistant', kind: holder.kind, name: holder.name, part: name };
}

/**
 * The "Read its text" button of a row, or nothing when the row has no text.
 * @param {SettingsTarget | null} target
 * @param {DrawOptions} options
 * @param {string} words  the served button words
 * @returns {HTMLElement[]}
 */
function readItsText(target, options, words) {
  if (!target || !words) return [];
  const button = /** @type {HTMLButtonElement} */ (el('button', 'osprey-btn sm ghost read-text'));
  button.type = 'button';
  button.textContent = words;
  button.addEventListener('click', () => (options.open ?? openTarget)(target));
  return [button];
}

/**
 * A row: name, one-line value, then what follows on its line.
 * @param {string} name
 * @param {string} value
 * @param {HTMLElement[]} after
 * @returns {HTMLElement}
 */
function listRow(name, value, after) {
  const row = el('div', 'row settings-item');
  row.dataset.name = name;
  const lbl = el('span', 'lbl');
  lbl.textContent = name;
  const val = el('span', 'val');
  val.textContent = value;
  row.append(lbl, val, ...after);
  return row;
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
 * A skill this login's build does not include: a greyed row, its name and
 * the served reason, with no switch and no text to read.
 * @param {LeftOutSkill} skill
 * @param {string} [notHere]  the served words said before the reason
 */
function leftOutRow(skill, notHere) {
  const reason = [notHere, skill.gap.reasons.join('; ')].filter(Boolean).join(' ');
  const row = listRow(skill.name, reason, []);
  row.classList.add('left-out');
  row.title = `${skill.gap.label}: ${reason}`;
  return row;
}

/**
 * @param {Skill} skill
 * @param {Staging} staging
 * @param {HTMLElement[]} read  the row's "Read its text"
 */
function skillRow(skill, staging, read) {
  const row = listRow(skill.name, skill.description, []);
  if (offersControl(staging, skill.change)) {
    row.append(...skillSwitch(staging, skill.change, skill.name));
  } else {
    const state = el('span', 'sec state');
    state.textContent = skill.login_only ? `On, ${skill.login_only}` : 'On';
    row.appendChild(state);
  }
  row.append(...read);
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

/** The list a target of each kind shows alone. */
const TAB_OF_KIND = /** @type {Record<string, string>} */ ({ helper: 'helpers', skill: 'skills' });

/**
 * Each tab's panel content, empty for a tab with nothing to show.
 * @param {AssistantPayload} data
 * @param {Staging} staging
 * @param {DrawOptions} options
 * @param {string} read  the served "Read its text" words
 * @returns {Record<string, HTMLElement[]>}
 */
function tabContents(data, staging, options, read) {
  const tabs = data.tabs;
  /** @param {string} kind @param {string} name */
  const reader = (kind, name) => readItsText(textTarget(data, kind, name), options, read);
  /** @type {Record<string, HTMLElement[]>} */
  const found = { instructions: [], helpers: [], skills: [] };
  const pieces = data.instructions.items;
  if (pieces.length) {
    found.instructions.push(
      helpTitle(`${tabs.instructions.label}, ${data.instructions.line}`, tabs.instructions.help)
    );
    for (const piece of pieces) {
      found.instructions.push(
        listRow(piece.name, piece.description, reader('instructions', piece.name))
      );
    }
  }
  if (data.helpers.length) {
    found.helpers.push(helpTitle(tabs.helpers.label, tabs.helpers.help));
    for (const helper of data.helpers) {
      const row = listRow(helper.name, helper.description, [
        textEl('On', 'sec state', 'span'),
        ...reader('helper', helper.name),
      ]);
      const reaches = reachesLine(helper);
      if (!reaches) {
        found.helpers.push(row);
        continue;
      }
      const item = el('div', 'helper-item');
      item.append(row, textEl(reaches, 'line sec reaches'));
      found.helpers.push(item);
    }
  }
  const candidates = staging.changes?.can_stage ? (data.skill_candidates ?? []) : [];
  // A skill offered to turn on is listed as that, never also greyed.
  const offered = new Set(candidates.map((candidate) => candidate.name));
  const leftOut = (data.skills_left_out ?? []).filter((skill) => !offered.has(skill.name));
  if (data.skills.length || leftOut.length) {
    found.skills.push(helpTitle(tabs.skills.label, tabs.skills.help));
    for (const skill of data.skills) {
      found.skills.push(skillRow(skill, staging, reader('skill', skill.name)));
    }
    for (const skill of leftOut) found.skills.push(leftOutRow(skill, data.captions?.not_here));
  }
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
 * helpers and the skills, the tab shown before a redraw staying shown; or,
 * with `only`, that one list without tabs.
 * @param {HTMLElement} body
 * @param {AssistantPayload} data
 * @param {Staging} [staging]  what the skill switches read and call; values only without one
 * @param {DrawOptions & { read?: string }} [options]  where "Read its text" goes, and its words
 */
export function drawAssistant(body, data, staging = NO_STAGING, options = {}) {
  const nodes = [];
  const noTray = noTrayLine(staging);
  if (noTray) nodes.push(noTray);
  const contents = tabContents(data, staging, options, options.read ?? '');
  if (options.only) {
    delete body.dataset.tab;
    const list = el('div', 'assistant-list');
    list.dataset.tab = options.only;
    list.append(...(contents[options.only] ?? []));
    body.replaceChildren(...nodes, list);
    return;
  }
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
 * tab first (the answer's kind's tab, else the first tab holding the name).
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
    item.scrollIntoView?.({ block: 'nearest' });
    return;
  }
}

/**
 * Whether a target names a whole text: the Instructions, or a helper's or
 * skill's text by its name or by a part of it.
 * @param {{ kind?: string, name?: string, part?: string }} target
 */
function namesText(target) {
  return target.kind === 'instructions' || Boolean(target.kind && (target.name || target.part));
}

/**
 * Render the Assistant detail into `body`: the text a target names in the
 * text pane, the Helpers or Skills list for a kind alone, else the tabs.
 * @param {HTMLElement} body
 * @param {DetailContext} context
 * @param {() => Promise<AssistantPayload>} [load]
 * @param {(target: SettingsTarget) => void} [open]  selects a target in the panel
 * @returns {Promise<void>}
 */
export async function renderAssistant(
  body,
  context,
  load = () => fetchJSON('/api/settings/assistant'),
  open = openTarget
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
  const words = /** @type {Record<string, string>} */ (context.overview?.frame ?? {});
  const changes = changesOf(context.overview);
  const text = namesText(context) ? textOf(data, context) : null;
  if (text) {
    drawText(body, text, data, words, changes);
    return;
  }
  const staging = changes ? liveStaging(changes) : NO_STAGING;
  const only = context.kind && !context.name ? TAB_OF_KIND[context.kind] : undefined;
  const options = { open, only, read: words.read_its_text ?? '' };
  drawAssistant(body, data, staging, options);
  if (context.name) reveal(body, context.name, context.kind);
  followDraft(body, changes, () => drawAssistant(body, data, staging, options));
}

registerSettingsDetail('assistant', (body, context) => void renderAssistant(body, context));
