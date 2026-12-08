// @ts-check
/* OSPREY Web Terminal — Channel limits table model
 *
 * The DOM-free rules of the Channel limits detail: which chips a table gets,
 * which rows a search and a chip keep, how far the table is paged and what its
 * footer says. Chips come from the first part of the channel names (the text
 * before the first ':') and are dropped when any name does not split or all
 * names share one first part; a table that fits one page is plain, with no
 * chips at all. One chip is active at a time: All, a name group, or one of the
 * filters. The Not listed filter names channels the table does not hold, so
 * it keeps no table row; the server pages those.
 */

/** The chip that keeps every row. */
export const CHIP_ALL = 'all';
/** The filter keeping rows whose writes are refused. */
export const FILTER_REFUSED = 'refused';
/** The filter keeping writable rows without a max step. */
export const FILTER_NO_MAX_STEP = 'no-max-step';
/** The filter listing database channels the table does not hold. */
export const FILTER_NOT_LISTED = 'not-listed';

/**
 * One entry of the limits table, as GET /api/settings/channel-limits serves it.
 * @typedef {{
 *   name: string,
 *   min: number | null,
 *   max: number | null,
 *   max_step: number | null,
 *   writable: boolean,
 *   refused: string | null,
 *   unit: string | null,
 *   unit_unknown: string | null,
 *   description: string | null,
 * }} LimitRow
 */

/**
 * The Channel limits detail payload.
 * @typedef {{
 *   label: string,
 *   mode: string,
 *   mode_line: string,
 *   on: boolean,
 *   off: string | null,
 *   empty: string | null,
 *   has_channel_database: boolean,
 *   words: {
 *     refused: string,
 *     no_max_step: string,
 *     not_listed: string | null,
 *     unit_unknown: string,
 *   },
 *   count: number,
 *   page_size: number,
 *   rows: LimitRow[],
 * }} LimitsPayload
 */

/**
 * One database channel the table does not hold, as the not-listed route serves it.
 * @typedef {{
 *   name: string,
 *   unit: string | null,
 *   unit_unknown: string | null,
 *   description: string | null,
 * }} NotListedRow
 */

/**
 * One page of not-listed channels.
 * @typedef {{
 *   available: boolean,
 *   total: number,
 *   offset: number,
 *   next_offset: number | null,
 *   rows: NotListedRow[],
 * }} NotListedPage
 */

/** @typedef {{ id: string, label: string, kind: 'all' | 'group' | 'filter' }} LimitChip */

/** @typedef {{ query: string, chip: string }} LimitFilter */

/**
 * The first part of a channel name, or null when the name does not split.
 * @param {string} name
 * @returns {string | null}
 */
export function nameGroup(name) {
  const cut = name.indexOf(':');
  return cut > 0 ? name.slice(0, cut) : null;
}

/**
 * The name groups of a table, sorted; empty when any name does not split or
 * every name shares one first part.
 * @param {ReadonlyArray<{ name: string }>} rows
 * @returns {string[]}
 */
export function nameGroups(rows) {
  const groups = new Set();
  for (const row of rows) {
    const group = nameGroup(row.name);
    if (group === null) return [];
    groups.add(group);
  }
  return groups.size < 2 ? [] : [...groups].sort();
}

/** @param {string} text */
function capitalized(text) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/**
 * The chips of a table: All, its name groups, then the filters (Not listed
 * only when the render has a channel database). None when the table fits one
 * page.
 * @param {LimitsPayload} payload
 * @returns {LimitChip[]}
 */
export function limitChips(payload) {
  if (payload.rows.length <= payload.page_size) return [];
  /** @type {LimitChip[]} */
  const chips = [{ id: CHIP_ALL, label: 'All', kind: 'all' }];
  for (const group of nameGroups(payload.rows)) {
    chips.push({ id: group, label: group, kind: 'group' });
  }
  chips.push({ id: FILTER_REFUSED, label: capitalized(payload.words.refused), kind: 'filter' });
  chips.push({ id: FILTER_NO_MAX_STEP, label: payload.words.no_max_step, kind: 'filter' });
  if (payload.has_channel_database && payload.words.not_listed) {
    chips.push({ id: FILTER_NOT_LISTED, label: payload.words.not_listed, kind: 'filter' });
  }
  return chips;
}

/**
 * Whether a search matches a name: any part of it, ignoring case and the
 * search's surrounding spaces. An empty search matches every name.
 * @param {string} name
 * @param {string} query
 */
export function matchesName(name, query) {
  return name.toLowerCase().includes(query.trim().toLowerCase());
}

/**
 * @param {LimitRow} row
 * @param {string} chip
 */
function keptByChip(row, chip) {
  if (chip === CHIP_ALL) return true;
  if (chip === FILTER_REFUSED) return !row.writable;
  if (chip === FILTER_NO_MAX_STEP) return row.writable && row.max_step === null;
  if (chip === FILTER_NOT_LISTED) return false;
  return nameGroup(row.name) === chip;
}

/**
 * The table rows a search and the active chip keep, in table order.
 * @param {ReadonlyArray<LimitRow>} rows
 * @param {LimitFilter} filter
 * @returns {LimitRow[]}
 */
export function filterLimitRows(rows, { query, chip }) {
  return rows.filter((row) => keptByChip(row, chip) && matchesName(row.name, query));
}

/**
 * How many rows show after one more page.
 * @param {number} shown  rows shown now
 * @param {number} pageSize
 * @param {number} total  rows that match
 */
export function pageEnd(shown, pageSize, total) {
  return Math.min(shown + pageSize, total);
}

/**
 * How many rows must show, in whole pages, for the row at `index` to be shown.
 * @param {number} index  the row's place among the matching rows; -1 when absent
 * @param {number} pageSize
 * @param {number} total  rows that match
 */
export function revealEnd(index, pageSize, total) {
  const pages = Math.max(1, Math.ceil((index + 1) / pageSize));
  return Math.min(pages * pageSize, total);
}

/**
 * The footer under the table: `25 of 217` with Show more while rows remain,
 * else the count of channels.
 * @param {number} shown
 * @param {number} total
 * @returns {{ text: string, more: boolean }}
 */
export function footerText(shown, total) {
  if (shown < total) return { text: `${shown} of ${total}`, more: true };
  return { text: `${total} ${total === 1 ? 'channel' : 'channels'}`, more: false };
}

/**
 * A limit number as the table shows it; a missing bound reads empty.
 * @param {number | null | undefined} value
 */
export function numberText(value) {
  return value === null || value === undefined ? '' : String(value);
}
