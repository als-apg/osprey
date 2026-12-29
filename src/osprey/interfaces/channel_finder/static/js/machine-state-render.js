// @ts-check
/**
 * OSPREY Channel Finder — Machine-state markup
 *
 * Every string the Machine state view (machine-state.js) draws, as pure
 * functions of the application's answers and the operator's choices. Values
 * from the application, the directory and the control system are escaped here.
 * The rows are drawn in the order they are served; a tile and the filter text
 * only remove rows.
 */

import { icon } from '/design-system/js/icons.js';
import { timeText } from './channel-page-sections.js';
import { LABELS, heading } from './labels.js';
import { formatRoute } from './route.js';
import { esc } from './utils.js';

/** @typedef {import('./machine-state-api.js').Cell} Cell */
/** @typedef {import('./machine-state-api.js').ComparedSide} ComparedSide */
/** @typedef {import('./machine-state-api.js').Comparison} Comparison */
/** @typedef {import('./machine-state-api.js').Group} Group */
/** @typedef {import('./machine-state-api.js').Row} Row */
/** @typedef {import('./machine-state-api.js').Side} Side */
/** @typedef {import('./machine-state-api.js').Status} Status */
/** @typedef {import('./machine-state-api.js').Summary} Summary */
/** @typedef {import('./directory-api.js').ChannelFacts} ChannelFacts */
/** @typedef {import('./directory-api.js').PutRow} PutRow */

/**
 * The tiles in their order, each a group of rows.
 * @type {readonly (readonly [Group, string])[]}
 */
export const TILES = [
  ['different', 'different'],
  ['readings_different', 'readings differ'],
  ['no_answer', 'no answer'],
  ['not_archived', 'not archived'],
  ['no_value_then', 'no value then'],
  ['archive_unclear', 'archive unclear'],
  ['not_comparable', 'not comparable'],
  ['not_in_list', 'not in both lists'],
  ['same', 'same'],
];

/** The groups of the channels that could not be compared. */
const NOT_COMPARED = new Set([
  'no_answer',
  'not_archived',
  'no_value_then',
  'archive_unclear',
  'not_comparable',
  'not_in_list',
]);

/**
 * What a cell without a value shows, and what it means.
 * @type {Record<NonNullable<Cell['missing']>, readonly [string, string]>}
 */
const MISSING = {
  no_answer: ['no answer', 'The channel did not answer when it was read.'],
  not_archived: ['not archived', 'The archiver does not hold this channel.'],
  no_value_then: ['no value', 'The archiver holds this channel but gave no value for that time.'],
  archive_unclear: [
    'archive unclear',
    'The archiver gave no value and did not say whether it holds this channel.',
  ],
  not_in_list: ['not in list', 'The channel was not in the machine state list of that side.'],
  not_a_value: ['not a value', ''],
};

/** @type {Record<number, string>} */
const SEVERITIES = { 1: 'minor', 2: 'major', 3: 'invalid' };
const INVALID = 3;

/** The most rows that are shown with every system open. */
export const OPEN_ROWS_MAX = 40;
/** Significant digits a number is shown with, unless more are needed. */
const DIGITS = 6;

/** @param {number} n */
const fmt = (n) => n.toLocaleString('en-US');

// ---- Rows and groups ----

/**
 * The one group a row is counted in: the reason why it has no value, side a's
 * first, and else its result.
 * @param {Row} row
 * @returns {Group}
 */
export function groupOf(row) {
  for (const { missing } of [row.a, row.b]) {
    if (missing && missing !== 'not_a_value') return missing;
  }
  if (row.result === 'different' && row.kind === 'reading') return 'readings_different';
  return /** @type {Group} */ (row.result);
}

/**
 * The rows of a group that hold `text` in their address, label or system.
 * @param {Row[]} rows
 * @param {Group} group
 * @param {string} text
 * @returns {Row[]}
 */
export function filterRows(rows, group, text) {
  const words = text.trim().toLowerCase();
  return rows.filter(
    (row) =>
      groupOf(row) === group &&
      (!words ||
        [row.channel, row.name, row.system].some((field) => field?.toLowerCase().includes(words)))
  );
}

/**
 * The rows by system, in the order the systems first appear; `''` holds the
 * rows without one.
 * @param {Row[]} rows
 * @returns {Map<string, Row[]>}
 */
function bySystem(rows) {
  /** @type {Map<string, Row[]>} */
  const systems = new Map();
  for (const row of rows) {
    const members = systems.get(row.system ?? '');
    if (members) members.push(row);
    else systems.set(row.system ?? '', [row]);
  }
  return systems;
}

/**
 * Whether the systems of `rows` start open.
 * @param {Row[]} rows
 * @returns {boolean}
 */
export function startOpen(rows) {
  return rows.length <= OPEN_ROWS_MAX || bySystem(rows).size === 1;
}

/** @param {Record<Group, number>} counts @returns {number} every channel compared */
const total = (counts) => Object.values(counts).reduce((sum, n) => sum + n, 0);

// ---- Values ----

/**
 * @param {number} value
 * @param {number} digits - significant digits of a number that is not whole
 * @returns {string}
 */
function numberText(value, digits) {
  return Number.isInteger(value) ? String(value) : String(Number(value.toPrecision(digits)));
}

/**
 * The digits both values of a row are shown with: more than usual where the
 * difference would be lost, as 500 Hz are at 500 MHz.
 * @param {Row} row
 * @returns {number}
 */
function digitsOf({ a, b, result }) {
  if (result !== 'different' || typeof a.value !== 'number' || typeof b.value !== 'number') {
    return DIGITS;
  }
  const apart = b.value - a.value;
  for (let digits = DIGITS; digits < 17; digits++) {
    const shown = Number(numberText(b.value, digits)) - Number(numberText(a.value, digits));
    if (Math.abs(shown - apart) <= Math.abs(apart) / 100) return digits;
  }
  return 17;
}

/**
 * The value of a cell, or why there is none, with the exact value in the title.
 * @param {Row} row
 * @param {'a'|'b'} side
 * @returns {string}
 */
function valueHtml(row, side) {
  const { value, label, missing } = row[side];
  if (missing) return `<span class="alarms-muted">${MISSING[missing][0]}</span>`;
  const exact = String(value);
  if (label !== null) {
    const twins = row.result === 'different' && row.a.label === row.b.label;
    return `<span title="${esc(exact)}">${esc(twins ? `${label} (${exact})` : label)}</span>`;
  }
  const text = typeof value === 'number' ? numberText(value, digitsOf(row)) : exact;
  // The reason of a row that is not comparable can be that the units differ.
  const unit =
    row.unit && typeof value === 'number' && row.result !== 'not_comparable'
      ? ` <span class="alarms-unit">${esc(row.unit)}</span>`
      : '';
  return `<span title="${esc(exact)}">${esc(text)}</span>${unit}`;
}

/**
 * @param {number|null} change
 * @returns {string}
 */
function changeHtml(change) {
  if (change === null) return '';
  const sign = change > 0 ? '+' : '';
  return `<span title="${sign}${change}">${sign}${numberText(change, DIGITS)}</span>`;
}

/**
 * When the values of a row count as different.
 * @param {Row} row
 * @returns {string}
 */
function limitText({ limit, unit }) {
  if (!limit) return 'any change';
  if ('relative' in limit) return `> ${numberText(limit.relative * 100, DIGITS)} %`;
  return `> ${limit.absolute}${unit ? ` ${unit}` : ''}`;
}

// ---- The two sides ----

/** @type {Record<'live'|'archive', string>} */
export const SOURCES = { live: 'live', archive: 'archiver' };

/**
 * One side as it is asked for, and as it was read once it was.
 * @typedef {{ side: Side, read: ComparedSide|null, state: Summary|null }} SideModel
 */

/**
 * The name of a side, over its values too.
 * @param {SideModel} model
 * @returns {string}
 */
function sideName({ side, read, state }) {
  if (side === 'now') return 'Now';
  if (side.startsWith('at:')) return 'Archiver';
  return read?.name ?? state?.name ?? (side === 'reference' ? 'Reference' : 'Saved state');
}

/**
 * The time and the source of a side.
 * @param {SideModel} model
 * @returns {string}
 */
function sideTime({ side, read, state }) {
  if (side === 'now') {
    return read ? `read ${timeText(read.at)} · ${SOURCES[read.source]}` : 'read from the machine';
  }
  if (side.startsWith('at:')) return `${timeText(side.slice(3))} · ${SOURCES.archive}`;
  const known = read ?? state;
  return known?.at && known.source ? `${timeText(known.at)} · ${SOURCES[known.source]}` : '';
}

/**
 * Who saved a side, and who marked it as the reference.
 * @param {ComparedSide|null} read
 * @returns {string}
 */
function provenance(read) {
  return [
    read?.saved_by ? `Saved by ${read.saved_by}` : '',
    read?.marked_by ? `Marked as reference by ${read.marked_by}, ${timeText(read.marked_at)}` : '',
  ]
    .filter(Boolean)
    .join('\n');
}

/**
 * What the page says once the reference is no longer the state the rows were
 * compared with: `''` while it is.
 * @param {Pick<Comparison, 'a'|'b'>} read
 * @param {Summary[]} states - the saved states, read after the comparison
 * @returns {string}
 */
export function movedText({ a, b }, states) {
  const side = [a, b].find((each) => each.side === 'reference');
  const marked = states.find((saved) => saved.reference);
  if (!side || marked?.name === side.name) return '';
  return (
    (marked
      ? `The reference is now “${marked.name ?? marked.id}”.`
      : 'No state is marked as the reference now.') + ` The rows are compared with “${side.name}”.`
  );
}

/**
 * The two sides with Swap and Read again, that the reference has `moved`, and
 * the systems compared when they are not all. Read again stays focusable while
 * the sides are read.
 * @param {{
 *   a: SideModel|null,
 *   b: SideModel,
 *   moved: string,
 *   systems: string[],
 *   available: boolean,
 *   reading: boolean,
 * }} model
 * @returns {string}
 */
export function sidesHtml({ a, b, moved, systems, available, reading }) {
  /** @param {'a'|'b'} key @param {SideModel|null} side */
  const pick = (key, side) =>
    `<button type="button" class="ms-pick" data-action="pick-${key}" aria-haspopup="dialog"` +
    `${available ? '' : ' disabled'} title="${esc(provenance(side?.read ?? null))}">` +
    `<b><span class="ms-pick-name">${esc(side ? sideName(side) : 'Choose a state')}</span>` +
    `${icon('chevron-down').outerHTML}</b>` +
    `<small>${esc(side ? sideTime(side) : 'saved state or a past time')}</small></button>`;
  const ready = available && a;
  const mark = moved ? `<p class="ms-systems ms-moved">${esc(moved)}</p>` : '';
  const some = systems.length
    ? `<p class="ms-systems"><span>Only ${esc(systems.join(', '))}</span>` +
      '<button type="button" class="osprey-btn" data-action="all-systems">Compare all systems</button></p>'
    : '';
  return (
    pick('a', a) +
    '<button type="button" class="osprey-icon-btn" data-action="swap" aria-label="Swap sides"' +
    ` title="Swap sides"${ready ? '' : ' disabled'}>⇄</button>` +
    pick('b', b) +
    '<span class="alarms-grow"></span>' +
    `<button type="button" class="osprey-btn" data-action="read"${ready ? '' : ' disabled'}` +
    `${reading ? ' aria-disabled="true"' : ''}>Read again</button>${mark}${some}`
  );
}

// ---- Skeleton, sidebar and tiles ----

/** @returns {string} */
export function skeletonHtml() {
  return `
    <div class="alarms ms">
      <aside class="osprey-panel-sidebar ms-side" data-open="false" aria-label="Saved states"></aside>
      <div class="osprey-splitter" role="separator" aria-orientation="vertical"
           aria-label="Resize the saved states" tabindex="0" title="Drag to resize · double-click to hide"></div>
      <div class="alarms-main">
        <div class="ms-compare"></div>
        <div class="alarms-band" hidden></div>
        <div class="alarms-state"></div>
        <div class="alarms-body" hidden>
          <div class="alarms-list"></div>
          <aside class="alarms-inspector" aria-label="Selected channel"></aside>
        </div>
      </div>
    </div>`;
}

/**
 * One saved state: a press compares it.
 * @param {Summary} state
 * @param {boolean} shown - whether it is one of the two sides
 * @returns {string}
 */
function stateHtml(state, shown) {
  const name = state.name ?? state.id;
  const lines = [timeText(state.at)];
  if (state.saved_by) {
    const person = state.by_agent ? `Agent for ${state.saved_by}` : state.saved_by;
    lines.push(state.source ? `${person} · ${SOURCES[state.source]}` : person);
  }
  if (state.missing_count) lines.push(`${fmt(state.missing_count)} without a value`);
  if (state.unusable) lines.push(`Cannot be read: ${state.unusable}`);
  return (
    '<div class="ms-st">' +
    `<button type="button" class="ms-st-main" data-state="${esc(state.id)}" aria-pressed="${shown}"` +
    ` title="${esc(state.comment ?? '')}"${state.unusable ? ' disabled' : ''}>` +
    `<span class="ms-st-name">${esc(name)}${state.reference ? '<span class="ms-tag">reference</span>' : ''}</span>` +
    `${lines
      .filter(Boolean)
      .map((line) => `<small>${esc(line)}</small>`)
      .join('')}</button>` +
    `<button type="button" class="osprey-icon-btn ms-st-more" data-action="state-actions" data-id="${esc(state.id)}"` +
    ` aria-haspopup="menu" aria-label="Actions for ${esc(name)}" title="Actions">${icon('more').outerHTML}</button></div>`
  );
}

/**
 * The sidebar: Save, the saved states, and why there are no past times where
 * the deployment has none.
 * @param {{ states: Summary[], shown: string[], status: Status|null, pastShown?: boolean }} model
 *   - `pastShown`: whether a side is a past time, which can be saved too
 * @returns {string}
 */
export function sidebarHtml({ states, shown, status, pastShown = false }) {
  const available = status?.available ?? false;
  const list = states.map((state) => stateHtml(state, shown.includes(state.id))).join('');
  const past =
    status?.available && !status.archive.available
      ? `<p class="alarms-muted ms-past">${esc(status.archive.reason)}</p>`
      : '';
  return (
    `<button type="button" class="osprey-btn ms-save" data-action="save"${available ? '' : ' disabled'}>${pastShown ? 'Save state…' : 'Save state now…'}</button>` +
    (available
      ? '<div><div class="osprey-section-label">Saved states</div>' +
        `${list || '<p class="alarms-muted ms-none">No saved states</p>'}</div>`
      : '') +
    past
  );
}

/**
 * A tile per group; "archive unclear" only when it is not zero.
 * @param {Record<Group, number>} counts
 * @param {Group} pressed
 * @returns {string}
 */
export function tilesHtml(counts, pressed) {
  return TILES.filter(([group]) => group !== 'archive_unclear' || counts[group] > 0)
    .map(
      ([group, label]) =>
        `<button type="button" class="alarms-tile${counts[group] ? '' : ' is-zero'}" data-group="${group}"` +
        ` aria-pressed="${pressed === group}"><span class="alarms-tile-n">${fmt(counts[group])}</span>` +
        `<span class="alarms-tile-k">${label}</span></button>`
    )
    .join('');
}

/**
 * The toolbar's result count.
 * @param {Record<Group, number>} counts
 * @returns {string}
 */
export function countHtml(counts) {
  return `<strong>${fmt(counts.different)}</strong> of ${fmt(total(counts))} differ`;
}

// ---- The rows ----

/**
 * @typedef {{
 *   a: SideModel,
 *   b: SideModel,
 *   group: Group,
 *   selected: string|null,
 *   isOpen: (system: string) => boolean,
 *   linked: boolean,
 * }} TableModel
 */

/**
 * The heading of a system: how many of its rows are listed, and how many
 * settings are at zero now.
 * @param {string} system
 * @param {Row[]} rows
 * @param {TableModel} model
 * @returns {string}
 */
function systemHtml(system, rows, { a, b, group, isOpen }) {
  const open = isOpen(system);
  const differ = group === 'different' || group === 'readings_different';
  let count = `${fmt(rows.length)} ${differ ? 'differ' : esc(LABELS[rows.length === 1 ? 'channel' : 'channels'])}`;
  const now = a.side === 'now' ? 'a' : b.side === 'now' ? 'b' : null;
  if (group === 'different' && now) {
    const off = rows.filter((row) => row.kind === 'setting' && row[now].value === 0).length;
    if (off) count += ` · ${fmt(off)} ${off === 1 ? 'is' : 'are'} at zero now`;
  }
  return (
    `<tr class="ms-sys" data-system="${esc(system)}"><td>` +
    `<button type="button" class="ms-fold" data-fold="${esc(system)}" aria-expanded="${open}">` +
    `${icon(open ? 'chevron-down' : 'chevron-right').outerHTML}<span>${esc(system || 'No system')}</span></button></td>` +
    `<td colspan="4">${count}</td></tr>`
  );
}

/**
 * @param {Row} row
 * @param {TableModel} model
 * @returns {string}
 */
function rowHtml(row, { selected, linked }) {
  const { channel, name } = row;
  const href = formatRoute({ view: 'channel', params: { name: channel } });
  const address = linked ? `<a href="${esc(href)}">${esc(channel)}</a>` : esc(channel);
  /** @param {'a'|'b'} side */
  const cell = (side) =>
    `<td class="ms-num">${valueHtml(row, side)}` +
    `${row[side].severity === INVALID ? '<span class="ms-lab">alarm: invalid</span>' : ''}</td>`;
  return (
    `<tr data-name="${esc(channel)}" tabindex="0" aria-selected="${channel === selected}"` +
    `${channel === selected ? ' class="sel"' : ''}><td><span class="ms-chan">${address}</span>` +
    `${name ? `<span class="ms-lab">${esc(name)}</span>` : ''}</td>${cell('a')}${cell('b')}` +
    `<td class="ms-num">${changeHtml(row.change)}</td><td>${esc(limitText(row))}</td></tr>`
  );
}

/**
 * The rows, one table body per system; a closed system has its heading alone.
 * @param {Row[]} rows
 * @param {TableModel} model
 * @returns {string}
 */
export function tableHtml(rows, model) {
  /** @param {SideModel} side */
  const column = (side) =>
    `<th class="ms-num"><span class="ms-col" title="${esc(sideName(side))}">${esc(sideName(side))}</span></th>`;
  const bodies = [...bySystem(rows)]
    .map(
      ([system, members]) =>
        `<tbody>${systemHtml(system, members, model)}` +
        `${model.isOpen(system) ? members.map((row) => rowHtml(row, model)).join('') : ''}</tbody>`
    )
    .join('');
  return (
    `<table class="alarms-table"><thead><tr><th>${esc(heading(LABELS.channel))}</th>` +
    `${column(model.a)}${column(model.b)}<th class="ms-num">Change</th><th>Differs if</th></tr></thead>${bodies}</table>`
  );
}

/**
 * What the list says when it has no setting or switch that differs: how many
 * of them were compared, and which channels were not and why.
 * @param {Pick<Comparison, 'rows'|'counts'>} comparison
 * @returns {{ icon: 'check'|'info'|'triangle-alert', message: string, detail: string }}
 */
export function nothingDiffers({ rows, counts }) {
  const settings = rows.filter((row) => row.kind !== 'reading');
  const compared = settings.filter((row) => !NOT_COMPARED.has(groupOf(row))).length;
  const missed = TILES.filter(([group]) => NOT_COMPARED.has(group) && counts[group]);
  const left = missed.reduce((sum, [group]) => sum + counts[group], 0);
  const why = missed.map(([group, label]) => `${fmt(counts[group])} ${label}`).join(', ');
  const detail = [
    settings.length
      ? `${fmt(compared)} of ${fmt(settings.length)} settings and switches were compared.`
      : '',
    counts.readings_different ? `Readings that differ: ${fmt(counts.readings_different)}.` : '',
    left ? `${fmt(left)} of ${fmt(total(counts))} channels could not be compared: ${why}.` : '',
    'Settings that are not channels are not covered.',
  ]
    .filter(Boolean)
    .join('\n');
  if (!settings.length) {
    return { icon: 'info', message: 'There is no setting or switch here', detail };
  }
  return compared
    ? { icon: 'check', message: 'No setting or switch differs', detail }
    : { icon: 'triangle-alert', message: 'No setting or switch could be compared', detail };
}

// ---- Inspector ----

/**
 * The last write of the channel's value, from its put history.
 * @param {ChannelFacts|string|undefined} facts - the facts, why there are none, or undefined while they are read
 * @returns {string}
 */
function lastWritten(facts) {
  if (facts === undefined) return '…';
  if (typeof facts === 'string') return `not available: ${facts}`;
  const puts = facts.sections.find((section) => section.section === 'put_history');
  if (!puts || puts.outcome === 'unavailable') {
    return `not available${puts?.reason ? `: ${puts.reason}` : ''}`;
  }
  // Newest first; a row with a field is a write of another property.
  const last = /** @type {PutRow[]} */ (puts.rows ?? []).find((row) => !row.field);
  if (!last) return 'no recorded write';
  return [timeText(last.at), last.user].filter(Boolean).join(' · ');
}

/**
 * The details of the selected row. `facts` is null where writes are not logged.
 * @param {{
 *   row: Row,
 *   a: SideModel,
 *   b: SideModel,
 *   linked: boolean,
 *   facts: ChannelFacts|string|undefined|null,
 * }} model
 * @returns {string}
 */
export function inspectorHtml({ row, a, b, linked, facts }) {
  const names = { a: sideName(a), b: sideName(b) };
  // The application calls the sides a and b; the page shows them by name.
  const reason = row.reason?.replace(
    /\bside ([ab])\b/g,
    (_, key) => `“${names[/** @type {'a'|'b'} */ (key)]}”`
  );
  const notes = [
    reason && `${heading(reason)}.`,
    ...new Set([row.a.missing, row.b.missing].map((missing) => missing && MISSING[missing][1])),
  ].filter(Boolean);
  /** @param {'a'|'b'} side */
  const fact = (side) => {
    const { at, severity } = row[side];
    const lines = [
      severity && SEVERITIES[severity] ? `alarm: ${SEVERITIES[severity]}` : '',
      at ? `sampled ${timeText(at)}` : '',
    ].filter(Boolean);
    return (
      `<dt>${esc(names[side])}</dt><dd>${valueHtml(row, side)}` +
      `${lines.map((line) => `<span class="ms-lab">${esc(line)}</span>`).join('')}</dd>`
    );
  };
  const href = formatRoute({ view: 'channel', params: { name: row.channel } });
  return (
    `<h2 class="alarms-insp-name">${esc(row.channel)}</h2>` +
    `<p class="alarms-insp-desc">${esc([row.name, row.system, row.kind].filter(Boolean).join(' · '))}</p>` +
    notes.map((note) => `<div class="alarms-guidance">${esc(note)}</div>`).join('') +
    `<dl class="alarms-facts">${fact('a')}${fact('b')}<dt>Differs if</dt><dd>${esc(limitText(row))}</dd>` +
    `${facts === null ? '' : `<dt>Last written</dt><dd>${esc(lastWritten(facts))}</dd>`}</dl>` +
    (linked
      ? `<div class="alarms-insp-actions"><a class="osprey-btn" href="${esc(href)}">Open ${esc(LABELS.channel)} page</a></div>`
      : '') +
    '<p class="alarms-muted alarms-read-only">Values are never written back from here.</p>'
  );
}
