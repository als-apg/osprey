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
 *
 * The one-entry editor's rules live here too: the entry as typed, the value
 * it stages, what is wrong with it while typing (finite numbers, min below
 * max, a max step above 0 and at most max - min), and how a changed field
 * compares with the value it was (`x2`, `+15%`).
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
 *   change?: import('./draft.js').RowChange,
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
 *   change?: import('./draft.js').RowChange,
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

/**
 * A limits entry as the server stages it.
 * @typedef {{
 *   min_value: number | null,
 *   max_value: number | null,
 *   max_step: number | null,
 *   writable: boolean,
 * }} LimitValue
 */

/**
 * The editor's entry as typed: each number as its text.
 * @typedef {{ min_value: string, max_value: string, max_step: string, writable: boolean }} LimitDraft
 */

/** The number fields of an entry, in the editor's order. */
export const LIMIT_FIELDS = /** @type {const} */ (['min_value', 'max_value', 'max_step']);

/**
 * The editor's starting entry: the value shown, or an empty one that allows
 * writes (adding a channel).
 * @param {LimitValue | null | undefined} value
 * @returns {LimitDraft}
 */
export function draftOf(value) {
  if (!value) return { min_value: '', max_value: '', max_step: '', writable: true };
  return {
    min_value: numberText(value.min_value),
    max_value: numberText(value.max_value),
    max_step: numberText(value.max_step),
    writable: value.writable !== false,
  };
}

/**
 * A typed number: null when empty, NaN when it is not a number.
 * @param {string} text
 * @returns {number | null}
 */
export function parseLimitNumber(text) {
  const trimmed = String(text ?? '').trim();
  if (!trimmed) return null;
  const value = Number(trimmed);
  return Number.isFinite(value) ? value : NaN;
}

/**
 * The value the editor stages.
 * @param {LimitDraft} draft
 * @returns {LimitValue}
 */
export function limitValue(draft) {
  return {
    min_value: parseLimitNumber(draft.min_value),
    max_value: parseLimitNumber(draft.max_value),
    max_step: parseLimitNumber(draft.max_step),
    writable: draft.writable,
  };
}

/**
 * What is wrong with the typed entry, checked while typing; null when nothing.
 * `numbers`: every number typed must be finite, and min and max are
 * required while writes are allowed (a refused entry may hold none);
 * `order`: min must be below max; `step`: a max step must be above 0 and at
 * most max - min.
 * @param {LimitDraft} draft
 * @returns {'numbers' | 'order' | 'step' | null}
 */
export function limitProblem(draft) {
  const { min_value: min, max_value: max, max_step: step } = limitValue(draft);
  if ([min, max, step].some((value) => value !== null && Number.isNaN(value))) return 'numbers';
  if (!draft.writable && min === null && max === null && step === null) return null;
  if (min === null || max === null) return 'numbers';
  if (!(min < max)) return 'order';
  if (step !== null && !(step > 0 && step <= max - min)) return 'step';
  return null;
}

/**
 * Whether two entries hold the same value.
 * @param {LimitValue | null | undefined} a
 * @param {LimitValue | null | undefined} b
 */
export function sameLimit(a, b) {
  if (!a || !b) return !a && !b;
  return (
    a.min_value === b.min_value &&
    a.max_value === b.max_value &&
    a.max_step === b.max_step &&
    a.writable === b.writable
  );
}

/**
 * How a changed number compares with the one it was: a whole multiple
 * (`x2`), else the percentage (`+15%`, `-20%`), else, across zero, the
 * difference (`+3`). Null when unchanged or there was none to compare with;
 * `removed` when the number was taken away.
 * @param {number | null | undefined} was
 * @param {number | null} now
 * @param {string} removed  the words for a number taken away
 * @returns {string | null}
 */
export function changeWord(was, now, removed) {
  if (was === null || was === undefined || Number.isNaN(was)) return null;
  if (now === null) return removed;
  if (Number.isNaN(now) || now === was) return null;
  if (was === 0) return null;
  const ratio = now / was;
  if (ratio >= 2 && Number.isInteger(ratio)) return `x${ratio}`;
  if (ratio > 0) {
    const percent = Math.round((ratio - 1) * 100);
    return `${percent >= 0 ? '+' : ''}${percent}%`;
  }
  const diff = Math.round((now - was) * 1e9) / 1e9;
  return `${diff > 0 ? '+' : ''}${diff}`;
}
