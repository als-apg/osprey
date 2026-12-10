// @ts-check
/* OSPREY Web Terminal — Channel limits detail
 *
 * The settings page's Channel limits detail: the render's limit entries as a
 * read-only table. The mode reads as one line above it; a search box filters
 * on any part of the name; chips pick a name group or a filter (Writes
 * refused, No max step and, with a channel database, Not listed); the table
 * shows 25 rows at a time with Show more. Numbers are right-aligned tabular
 * figures and the unit has its own column. A row with a description opens in
 * place to show it.
 *
 * A row the login may propose opens in place to its one-entry editor: Min,
 * Max and Max step, each saying under it what it was and how it changed,
 * Writes allowed or refused, checked while typing, and ending in Remove from
 * table, Cancel and Add to proposed changes. A Not listed channel opens to
 * the same editor, empty, to add it. Staging goes through the tray
 * (draft.js); a staged row's cells show the old value struck through beside
 * the new one, and the row reads "proposed" with the marks the server
 * returned. A login with no tray sees values only and the one no-tray line.
 *
 * Every word on the view is a payload word (the manifest's copy) or render
 * data, apart from the column heads, the editor's labels and its three
 * problem sentences, which the page draws; channel names, units and
 * descriptions are written as text nodes.
 */

import { fetchJSON } from '../api.js';
import { el } from '/design-system/js/dom.js';
import { renderState } from '/design-system/js/panel-state.js';
import { createLatestRequest } from '/design-system/js/latest-request.js';
import { registerSettingsDetail, textEl } from './page.js';
import {
  CHIP_ALL,
  FILTER_NOT_LISTED,
  LIMIT_FIELDS,
  changeWord,
  draftOf,
  filterLimitRows,
  footerText,
  limitChips,
  limitProblem,
  limitValue,
  numberText,
  pageEnd,
  revealEnd,
  sameLimit,
} from './limits-model.js';
import {
  CONTROL_WORDS,
  NO_STAGING,
  addButton,
  changesOf,
  errorNote,
  followDraft,
  liveStaging,
  noTrayLine,
  offersControl,
  proposedNote,
  refusalNote,
} from './draft.js';

/** @typedef {import('./draft.js').Staging} Staging */
/** @typedef {import('./draft.js').RowChange} RowChange */
/** @typedef {import('./limits-model.js').LimitDraft} LimitDraft */
/** @typedef {import('./limits-model.js').LimitValue} LimitValue */

/** @typedef {import('./limits-model.js').LimitRow} LimitRow */
/** @typedef {import('./limits-model.js').LimitsPayload} LimitsPayload */
/** @typedef {import('./limits-model.js').NotListedRow} NotListedRow */
/** @typedef {import('./limits-model.js').NotListedPage} NotListedPage */

/**
 * Where the detail reads; injectable for tests.
 * @typedef {{
 *   load?: () => Promise<LimitsPayload>,
 *   loadNotListed?: (query: string, offset: number, signal: AbortSignal) => Promise<NotListedPage>,
 *   staging?: Staging,
 * }} LimitsSources
 */

const SECTION = 'channel-limits';
const COLUMNS = /** @type {const} */ ([
  ['Channel', ''],
  ['Min', 'num'],
  ['Max', 'num'],
  ['Max step', 'num'],
  ['Unit', ''],
]);
const NO_MAX_STEP_CELL = '-';
/** The editor's number fields, labelled as the column heads. */
const FIELD_LABELS = Object.freeze({ min_value: 'Min', max_value: 'Max', max_step: 'Max step' });
/** What is wrong with a typed entry, by limitProblem's answer. */
const PROBLEM_WORDS = Object.freeze({
  numbers: 'Min and max are required, and every value must be a number.',
  order: 'Min must be below max.',
  step: 'Max step must be above 0 and at most max - min.',
});

/** @param {string} text @param {string} [className] */
function cell(text, className) {
  return textEl(text, className, 'td');
}

/** The search example: the first three parts of the first channel name. */
function searchExample(/** @type {ReadonlyArray<LimitRow>} */ rows) {
  const name = rows[0]?.name ?? '';
  return name.split(':').slice(0, 3).join(':');
}

/** @param {LimitRow | NotListedRow} row */
function unitCell(row) {
  if (row.unit) return cell(row.unit);
  return cell(row.unit_unknown ?? '', 'sec');
}

/** @param {string} query @param {number} offset @param {AbortSignal} signal */
function fetchNotListed(query, offset, signal) {
  const params = new URLSearchParams({ q: query, offset: String(offset) });
  return fetchJSON(`/api/settings/${SECTION}/not-listed?${params}`, { signal });
}

/**
 * Draw the Channel limits detail into `body`.
 * @param {HTMLElement} body
 * @param {{ name?: string, overview?: any }} context  `name` is a channel to bring into view
 * @param {LimitsSources} [sources]
 * @returns {Promise<void>}
 */
export async function renderLimits(body, context, sources = {}) {
  const load = sources.load ?? (() => fetchJSON(`/api/settings/${SECTION}`));
  const loadNotListed = sources.loadNotListed ?? fetchNotListed;
  renderState(body, { loading: true, message: 'Loading channel limits' });
  /** @type {LimitsPayload} */
  let data;
  try {
    data = await load();
  } catch {
    if (body.isConnected) body.replaceChildren(textEl('Channel limits unavailable.', 'line sec'));
    return;
  }
  if (!body.isConnected) return;
  const changes = sources.staging ? sources.staging.changes : changesOf(context.overview);
  const staging = sources.staging ?? (changes ? liveStaging(changes) : NO_STAGING);
  const redraw = drawLimits(body, data, context.name, loadNotListed, staging);
  followDraft(body, sources.staging ? null : changes, redraw);
}

/**
 * The one-entry editor, opened in place under its row.
 * @param {LimitRow | NotListedRow} row
 * @param {RowChange} change
 * @param {Staging} staging
 * @param {LimitDraft} draft  the entry as typed; the editor writes into it
 * @param {() => void} close
 * @returns {HTMLElement}
 */
function limitEditor(row, change, staging, draft, close) {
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
 * @param {HTMLElement} body
 * @param {LimitsPayload} data
 * @param {string | undefined} target
 * @param {NonNullable<LimitsSources['loadNotListed']>} loadNotListed
 * @param {Staging} staging
 * @returns {() => void}  draws the table again (the tray changed)
 */
function drawLimits(body, data, target, loadNotListed, staging) {
  const head = body.previousElementSibling;
  if (head?.classList.contains('vhead')) {
    head.querySelector('.limits-count')?.remove();
    head.appendChild(textEl(String(data.count), 'sec num limits-count', 'span'));
  }

  /** @type {HTMLElement[]} */
  const parts = [];
  const noTray = noTrayLine(staging);
  if (noTray) parts.push(noTray);
  if (!data.on && data.off) parts.push(textEl(data.off, 'line warn limits-off'));
  parts.push(textEl(data.mode_line, 'line sec limits-mode'));
  if (!data.rows.length) {
    parts.push(textEl(data.empty ?? '', 'line limits-empty'));
    body.replaceChildren(...parts);
    return () => {};
  }

  const pageSize = data.page_size;
  const chips = limitChips(data);
  let query = '';
  let chip = CHIP_ALL;
  let shown = Math.min(pageSize, data.rows.length);
  /** @type {Set<string>} */
  const open = new Set();
  /** @type {{ name: string, draft: LimitDraft } | null} */
  let editing = null;
  /** @type {NotListedRow[]} */
  let unlisted = [];
  let unlistedTotal = 0;
  /** @type {number | null} */
  let unlistedNext = null;
  const unlistedRequest = createLatestRequest();

  const search = el('div', 'search');
  const field = el('label', 'osprey-search');
  const input = /** @type {HTMLInputElement} */ (el('input'));
  input.type = 'search';
  input.placeholder = `Search, e.g. ${searchExample(data.rows)}`;
  input.setAttribute('aria-label', input.placeholder);
  input.autocomplete = 'off';
  field.appendChild(input);
  search.appendChild(field);

  const chipBar = el('div', 'limits-chips');
  chipBar.setAttribute('role', 'group');
  /** @type {HTMLButtonElement[]} */
  const chipButtons = [];
  for (const c of chips) {
    const button = /** @type {HTMLButtonElement} */ (el('button', 'osprey-btn sm ghost'));
    button.type = 'button';
    button.textContent = c.label;
    button.dataset.chip = c.id;
    button.dataset.kind = c.kind;
    button.addEventListener('click', () => {
      if (chip === c.id) return;
      chip = c.id;
      reset();
    });
    chipButtons.push(button);
    chipBar.appendChild(button);
  }

  const table = el('table', 'limits-table');
  const thead = el('thead');
  const headRow = el('tr');
  for (const [label, className] of COLUMNS) headRow.appendChild(textEl(label, className, 'th'));
  thead.appendChild(headRow);
  const tbody = el('tbody');
  table.append(thead, tbody);

  const footer = el('div', 'line sec limits-footer');
  const footerLabel = el('span');
  const more = /** @type {HTMLButtonElement} */ (el('button', 'osprey-btn sm ghost'));
  more.type = 'button';
  more.textContent = 'Show more';
  more.addEventListener('click', () => {
    if (chip === FILTER_NOT_LISTED) {
      if (unlistedNext !== null) void readUnlisted(unlistedNext);
      return;
    }
    shown = pageEnd(shown, pageSize, filterLimitRows(data.rows, { query, chip }).length);
    draw();
  });
  footer.append(footerLabel, more);

  input.addEventListener('input', () => {
    query = input.value;
    reset();
  });

  /** Back to the first page after the search or chip changed. */
  function reset() {
    shown = pageSize;
    if (chip === FILTER_NOT_LISTED) {
      unlisted = [];
      unlistedTotal = 0;
      unlistedNext = null;
      draw();
      void readUnlisted(0);
      return;
    }
    unlistedRequest.cancel();
    draw();
  }

  /** @param {number} offset */
  async function readUnlisted(offset) {
    const token = unlistedRequest.begin();
    /** @type {NotListedPage} */
    let page;
    try {
      page = await loadNotListed(query.trim(), offset, token.signal);
    } catch {
      return;
    }
    if (!token.isCurrent() || !body.isConnected) return;
    unlisted = offset === 0 ? page.rows : [...unlisted, ...page.rows];
    unlistedTotal = page.total;
    unlistedNext = page.next_offset;
    draw();
  }

  /**
   * One table row; a row with a description, or one the login may propose,
   * opens in place below itself.
   * @param {LimitRow | NotListedRow} row
   * @param {HTMLElement[]} cells
   */
  function tableRow(row, cells) {
    const tr = el('tr', 'limits-row');
    tr.dataset.name = row.name;
    const name = cell(row.name, 'mono');
    for (const note of [proposedNote(staging, row.change), refusalNote(staging, row.change)]) {
      if (note) name.append(' ', note);
    }
    tr.append(name, ...cells, unitCell(row));
    const editable = offersControl(staging, row.change);
    if (!row.description && !editable) return [tr];
    tr.classList.add('opens');
    tr.tabIndex = 0;
    tr.setAttribute('aria-expanded', String(open.has(row.name)));
    const toggle = () => {
      if (open.has(row.name)) {
        open.delete(row.name);
        if (editing?.name === row.name) editing = null;
      } else {
        open.add(row.name);
      }
      draw();
    };
    tr.addEventListener('click', toggle);
    tr.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        toggle();
      }
    });
    const error = errorNote(staging, row.change);
    /** @type {HTMLElement[]} */
    const content = [];
    if (open.has(row.name)) {
      if (row.description) content.push(textEl(row.description, 'sec'));
      if (editable && row.change) {
        const change = row.change;
        if (editing?.name !== row.name) {
          const line = staging.line(change.handle);
          editing = { name: row.name, draft: draftOf(line ? line.new : change.current) };
        }
        content.push(
          limitEditor(row, change, staging, editing.draft, () => {
            editing = null;
            open.delete(row.name);
            draw();
          })
        );
      }
    }
    if (error) content.push(error);
    if (!content.length) return [tr];
    const detail = el('tr', 'limits-open');
    detail.dataset.name = row.name;
    const td = el('td');
    td.setAttribute('colspan', String(COLUMNS.length));
    td.append(...content);
    detail.appendChild(td);
    return [tr, detail];
  }

  /**
   * The cells of a staged entry: removed, or each number that changed
   * struck through beside the new one.
   * @param {LimitValue | null} was
   * @param {LimitValue | null} now
   * @returns {HTMLElement[]}
   */
  function stagedCells(was, now) {
    if (!now) {
      const removed = cell(CONTROL_WORDS.removed, 'sec warn');
      removed.setAttribute('colspan', '3');
      return [removed];
    }
    if (!now.writable) {
      const refused = cell(data.words.refused, 'warn');
      refused.setAttribute('colspan', '3');
      return [refused];
    }
    return LIMIT_FIELDS.map((name) => {
      const text = (/** @type {number | null} */ v) =>
        name === 'max_step' && v === null ? NO_MAX_STEP_CELL : numberText(v);
      const td = el('td', 'num');
      if (was && was.writable && was[name] !== now[name]) {
        td.appendChild(textEl(text(was[name]), '', 's'));
      }
      td.appendChild(document.createTextNode(text(now[name])));
      return td;
    });
  }

  /** @param {LimitRow | NotListedRow} row */
  function staged(row) {
    return row.change ? staging.line(row.change.handle) : null;
  }

  /** @param {LimitRow} row */
  function limitCells(row) {
    const line = staged(row);
    if (line) return stagedCells(row.change?.current ?? null, line.new);
    if (!row.writable) {
      const refused = cell(row.refused ?? data.words.refused, 'warn');
      refused.setAttribute('colspan', '3');
      return [refused];
    }
    return [
      cell(numberText(row.min), 'num'),
      cell(numberText(row.max), 'num'),
      cell(row.max_step === null ? NO_MAX_STEP_CELL : numberText(row.max_step), 'num'),
    ];
  }

  function draw() {
    for (const button of chipButtons) {
      button.setAttribute('aria-pressed', String(button.dataset.chip === chip));
    }
    /** @type {HTMLElement[]} */
    const rows = [];
    let total;
    let count;
    if (chip === FILTER_NOT_LISTED) {
      for (const row of unlisted) {
        const line = staged(row);
        const cells = line
          ? stagedCells(null, line.new)
          : [cell('', 'num'), cell('', 'num'), cell('', 'num')];
        rows.push(...tableRow(row, cells));
      }
      total = unlistedTotal;
      count = unlisted.length;
    } else {
      const matching = filterLimitRows(data.rows, { query, chip });
      shown = Math.min(Math.max(shown, Math.min(pageSize, matching.length)), matching.length);
      for (const row of matching.slice(0, shown)) rows.push(...tableRow(row, limitCells(row)));
      total = matching.length;
      count = shown;
    }
    tbody.replaceChildren(...rows);
    const foot = footerText(count, total);
    footerLabel.textContent = foot.text;
    more.hidden = !foot.more;
  }

  if (target) {
    const index = data.rows.findIndex((row) => row.name === target);
    if (index >= 0) {
      shown = revealEnd(index, pageSize, data.rows.length);
      open.add(target);
    } else if (chips.some((c) => c.id === FILTER_NOT_LISTED)) {
      chip = FILTER_NOT_LISTED;
      query = target;
      input.value = target;
    }
  }

  parts.push(search);
  if (chips.length) parts.push(chipBar);
  parts.push(table, footer);
  body.replaceChildren(...parts);
  if (chip === FILTER_NOT_LISTED) reset();
  else draw();

  if (target) {
    const row = [...tbody.querySelectorAll('tr.limits-row')].find(
      (tr) => tr instanceof HTMLElement && tr.dataset.name === target
    );
    if (row && typeof row.scrollIntoView === 'function') {
      row.scrollIntoView({ block: 'nearest' });
    }
  }
  return draw;
}

registerSettingsDetail(SECTION, (body, context) => void renderLimits(body, context));
