// @ts-check
/* OSPREY Web Terminal — Channel limits: the one-entry editor and Add a channel
 *
 * The editor of one limits entry, opened in place: Min, Max and Max step,
 * each saying under it what it was and how it changed, Writes allowed or
 * refused, checked while typing, and ending in Remove from table (an entry
 * the table holds), Cancel and Add to proposed changes, which stages the
 * typed entry through the tray. A channel the channel database does not have
 * carries its served flag beside its name.
 *
 * Add a channel, for a login with a tray, takes any channel name: the
 * database channels that hold the typed text are offered to pick, and the
 * name itself, whether the table lists it, the database has it or neither
 * has it, opens the editor. Its words are the payload's, apart from the
 * column head that labels the name field.
 */

import { el } from '/design-system/js/dom.js';
import { createLatestRequest } from '/design-system/js/latest-request.js';
import { textEl } from './page.js';
import {
  LIMIT_FIELDS,
  changeWord,
  draftOf,
  limitProblem,
  limitValue,
  numberText,
  sameLimit,
} from './limits-model.js';
import { CONTROL_WORDS, addButton, offersControl } from './draft.js';

/** @typedef {import('./draft.js').Staging} Staging */
/** @typedef {import('./draft.js').RowChange} RowChange */
/** @typedef {import('./limits-model.js').LimitDraft} LimitDraft */
/** @typedef {import('./limits-model.js').LimitValue} LimitValue */
/** @typedef {import('./limits-model.js').LimitRow} LimitRow */
/** @typedef {import('./limits-model.js').LimitsPayload} LimitsPayload */
/** @typedef {import('./limits-model.js').NotListedRow} NotListedRow */
/** @typedef {import('./limits-model.js').NotListedPage} NotListedPage */

/**
 * A channel the table does not list; `unknown` is the served flag of a name
 * the channel database does not have either.
 * @typedef {NotListedRow & { unknown?: string | null }} UnlistedRow
 */

/**
 * A not-listed page with the queried name itself when it is an unknown channel.
 * @typedef {NotListedPage & { unknown?: UnlistedRow | null }} UnlistedPage
 */

/**
 * One page of the not-listed lookup for a text from an offset.
 * @typedef {(query: string, offset: number, signal: AbortSignal) => Promise<UnlistedPage>} LoadNotListed
 */

/** The name field's label: the table's first column head. */
const CHANNEL_LABEL = 'Channel';
/** Database channels offered to pick while a name is typed into Add a channel. */
const PICK_CAP = 8;
/** The editor's number fields, labelled as the column heads. */
const FIELD_LABELS = Object.freeze({ min_value: 'Min', max_value: 'Max', max_step: 'Max step' });
/** What is wrong with a typed entry, by limitProblem's answer. */
const PROBLEM_WORDS = Object.freeze({
  numbers: 'Min and max are required, and every value must be a number.',
  order: 'Min must be below max.',
  step: 'Max step must be above 0 and at most max - min.',
});

/**
 * The one-entry editor, opened in place under its row.
 * @param {LimitRow | NotListedRow} row
 * @param {RowChange} change
 * @param {Staging} staging
 * @param {LimitDraft} draft  the entry as typed; the editor writes into it
 * @param {() => void} close
 * @returns {HTMLElement}
 */
export function limitEditor(row, change, staging, draft, close) {
  /** @type {LimitValue | null} */
  const base = change.current ?? null;
  const line = staging.line(change.handle);
  /** @type {LimitValue | null} */
  const shown = line ? line.new : base;
  const editor = el('div', 'limit-editor');
  editor.dataset.name = row.name;
  const top = el('div', 'top');
  top.append(
    textEl(row.name, 'mono chn', 'span'),
    textEl(row.unit ?? row.unit_unknown ?? '', 'sec', 'span')
  );
  const flag = /** @type {UnlistedRow} */ (row).unknown;
  if (flag) top.appendChild(textEl(flag, 'sec warn flag', 'span'));
  const fields = el('div', 'fields');
  /** @type {Array<{ name: typeof LIMIT_FIELDS[number], note: HTMLElement }>} */
  const notes = [];
  for (const name of LIMIT_FIELDS) {
    const label = el('label', 'field');
    const input = /** @type {HTMLInputElement} */ (el('input', 'osprey-field-input'));
    input.type = 'text';
    input.inputMode = 'decimal';
    input.name = name;
    input.value = draft[name];
    input.setAttribute('aria-label', FIELD_LABELS[name]);
    input.addEventListener('input', () => {
      draft[name] = input.value;
      update();
    });
    const note = el('span', 'sec was');
    notes.push({ name, note });
    label.append(textEl(FIELD_LABELS[name], 'sec', 'span'), input, note);
    fields.appendChild(label);
  }
  const writes = el('div', 'writes');
  writes.setAttribute('role', 'radiogroup');
  writes.appendChild(textEl(CONTROL_WORDS.writes, 'sec', 'span'));
  for (const [allowed, word] of /** @type {const} */ ([
    [true, CONTROL_WORDS.allowed],
    [false, CONTROL_WORDS.refused],
  ])) {
    const label = el('label');
    const radio = /** @type {HTMLInputElement} */ (el('input'));
    radio.type = 'radio';
    radio.name = `writes-${row.name}`;
    radio.value = String(allowed);
    radio.checked = draft.writable === allowed;
    radio.addEventListener('change', () => {
      if (!radio.checked) return;
      draft.writable = allowed;
      update();
    });
    label.append(radio, document.createTextNode(word));
    writes.appendChild(label);
  }
  const problem = el('div', 'line warn limit-problem');
  const acts = el('div', 'acts');
  if (base) {
    const remove = /** @type {HTMLButtonElement} */ (el('button', 'osprey-btn sm ghost remove'));
    remove.type = 'button';
    remove.textContent = CONTROL_WORDS.remove;
    remove.addEventListener('click', () => {
      staging.stage(change.handle, null);
      close();
    });
    acts.appendChild(remove);
  }
  acts.appendChild(el('span', 'grow'));
  const cancel = /** @type {HTMLButtonElement} */ (el('button', 'osprey-btn sm cancel'));
  cancel.type = 'button';
  cancel.textContent = CONTROL_WORDS.cancel;
  cancel.addEventListener('click', close);
  const add = addButton(staging);
  add.addEventListener('click', () => {
    if (limitProblem(draft)) return;
    staging.stage(change.handle, limitValue(draft));
    close();
  });
  acts.append(cancel, add);

  function update() {
    const value = limitValue(draft);
    for (const { name, note } of notes) {
      const was = base ? base[name] : null;
      const word = changeWord(
        was,
        value[name],
        name === 'max_step' ? CONTROL_WORDS.step_removed : CONTROL_WORDS.removed
      );
      note.textContent = word ? `${CONTROL_WORDS.was} ${numberText(was)}, ${word}` : '';
    }
    const found = limitProblem(draft);
    problem.textContent = found ? PROBLEM_WORDS[found] : '';
    problem.hidden = !found;
    add.disabled = found !== null || sameLimit(value, shown);
  }
  update();
  editor.append(top, fields, writes, problem, acts);
  return editor;
}

/**
 * Add a channel: the action, and once chosen a name field whose channel opens
 * the one-entry editor. `element` is empty for a login with no tray.
 * @param {LimitsPayload} data
 * @param {NonNullable<LoadNotListed>} loadNotListed
 * @param {Staging} staging
 * @returns {{ element: HTMLElement, offered: boolean, open: (name: string) => void }}
 */
export function addChannel(data, loadNotListed, staging) {
  const words = /** @type {LimitsPayload['words'] & { add_channel?: string }} */ (data.words);
  const offered = Boolean(words.add_channel && staging.changes?.can_stage);
  const element = el('div', 'limits-add');
  const request = createLatestRequest();
  /** @type {{ input: HTMLInputElement, found: HTMLElement, row: LimitRow | UnlistedRow | null, draft: LimitDraft | null, picks: UnlistedRow[] } | null} */
  let adding = null;

  function close() {
    adding = null;
    request.cancel();
    draw();
  }

  /** The action, or the name field and what it found. */
  function draw() {
    if (!offered) {
      element.replaceChildren();
      return;
    }
    if (!adding) {
      const button = /** @type {HTMLButtonElement} */ (el('button', 'osprey-btn sm add-channel'));
      button.type = 'button';
      button.textContent = words.add_channel ?? '';
      button.addEventListener('click', () => {
        open('');
        adding?.input.focus();
      });
      element.replaceChildren(button);
      return;
    }
    const label = el('label', 'field');
    label.append(textEl(CHANNEL_LABEL, 'sec', 'span'), adding.input);
    element.replaceChildren(label, adding.found);
    drawFound();
  }

  /**
   * The database channels to pick that hold the name, then the editor of the
   * channel the name itself names.
   */
  function drawFound() {
    if (!adding) return;
    const { row, found } = adding;
    /** @type {HTMLElement[]} */
    const parts = [];
    const pick = el('div', 'pick');
    for (const match of adding.picks) {
      const button = /** @type {HTMLButtonElement} */ (el('button', 'osprey-btn sm ghost mono'));
      button.type = 'button';
      button.textContent = match.name;
      button.addEventListener('click', () => {
        if (!adding) return;
        adding.input.value = match.name;
        void look(match.name);
      });
      pick.appendChild(button);
    }
    if (adding.picks.length) parts.push(pick);
    if (row?.change && offersControl(staging, row.change)) {
      const change = row.change;
      if (!adding.draft) {
        const line = staging.line(change.handle);
        adding.draft = draftOf(line ? line.new : change.current);
      }
      parts.push(limitEditor(row, change, staging, adding.draft, close));
    }
    found.replaceChildren(...parts);
  }

  /** @param {string} typed  the name field's text */
  async function look(typed) {
    if (!adding) return;
    const name = typed.trim();
    adding.row = null;
    adding.draft = null;
    adding.picks = [];
    const listed = data.rows.find((row) => row.name === name);
    if (!name || listed) {
      request.cancel();
      adding.row = listed ?? null;
      drawFound();
      return;
    }
    drawFound();
    const token = request.begin();
    /** @type {UnlistedPage} */
    let page;
    try {
      page = await loadNotListed(name, 0, token.signal);
    } catch {
      return;
    }
    if (!token.isCurrent() || !adding) return;
    const rows = /** @type {UnlistedRow[]} */ (page.rows ?? []);
    const exact = rows.find((row) => row.name === name);
    adding.row = exact ?? (page.unknown?.name === name ? page.unknown : null);
    adding.picks = exact ? [] : rows.slice(0, PICK_CAP);
    drawFound();
  }

  /** Open the name field holding `name`. @param {string} name */
  function open(name) {
    if (!offered) return;
    const input = /** @type {HTMLInputElement} */ (el('input', 'osprey-field-input mono'));
    input.type = 'text';
    input.name = 'channel';
    input.autocomplete = 'off';
    input.spellcheck = false;
    input.value = name;
    input.setAttribute('aria-label', CHANNEL_LABEL);
    input.addEventListener('input', () => void look(input.value));
    input.addEventListener('keydown', (event) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        close();
      }
    });
    adding = { input, found: el('div', 'found'), row: null, draft: null, picks: [] };
    draw();
    if (name) void look(name);
  }

  draw();
  return { element, offered, open };
}
