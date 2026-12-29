// @ts-check
/**
 * Answers of the machine-state application for the tests of its view, in the
 * shapes of machine-state-api.js.
 */

/** @typedef {import('../../../src/osprey/interfaces/channel_finder/static/js/machine-state-api.js').Cell} Cell */
/** @typedef {import('../../../src/osprey/interfaces/channel_finder/static/js/machine-state-api.js').Comparison} Comparison */
/** @typedef {import('../../../src/osprey/interfaces/channel_finder/static/js/machine-state-api.js').Group} Group */
/** @typedef {import('../../../src/osprey/interfaces/channel_finder/static/js/machine-state-api.js').Row} Row */
/** @typedef {import('../../../src/osprey/interfaces/channel_finder/static/js/machine-state-api.js').Status} Status */
/** @typedef {import('../../../src/osprey/interfaces/channel_finder/static/js/machine-state-api.js').Summary} Summary */

export const THEN = '2026-06-30T20:00:00Z';
export const NOW = '2026-07-05T16:31:00Z';

/**
 * @param {Partial<Cell>} [over]
 * @returns {Cell}
 */
export function cell(over = {}) {
  const value = over.missing ? null : 1;
  return { value, label: null, at: THEN, severity: 0, missing: null, ...over };
}

/**
 * A setting that went from 2 to 1.
 * @param {string} channel
 * @param {Partial<Row>} [over]
 * @returns {Row}
 */
export function row(channel, over = {}) {
  return {
    channel,
    system: 'Timing',
    kind: 'setting',
    name: null,
    unit: null,
    limit: null,
    a: cell({ value: 2 }),
    b: cell({ value: 1, at: NOW }),
    change: -1,
    result: 'different',
    reason: null,
    ...over,
  };
}

/**
 * @param {Partial<Record<Group, number>>} [over]
 * @returns {Record<Group, number>}
 */
export function counts(over = {}) {
  return {
    different: 0,
    readings_different: 0,
    same: 0,
    not_comparable: 0,
    no_answer: 0,
    not_archived: 0,
    no_value_then: 0,
    archive_unclear: 0,
    not_in_list: 0,
    ...over,
  };
}

/**
 * The reference compared with now, over `rows`.
 * @param {Row[]} rows
 * @param {Partial<Comparison>} [over]
 * @returns {Comparison}
 */
export function comparison(rows, over = {}) {
  return {
    a: {
      side: 'reference',
      name: 'Good beam',
      at: THEN,
      source: 'archive',
      saved_by: 'Ada',
      marked_by: 'Ben',
      marked_at: NOW,
    },
    b: {
      side: 'now',
      name: null,
      at: NOW,
      source: 'live',
      saved_by: null,
      marked_by: null,
      marked_at: null,
    },
    systems: null,
    counts: counts({ different: rows.length }),
    rows,
    ...over,
  };
}

/**
 * @param {string} id
 * @param {object} [over]
 * @returns {Summary}
 */
export function summary(id, over = {}) {
  return /** @type {Summary} */ ({
    id,
    name: `State ${id}`,
    comment: '',
    at: THEN,
    source: 'live',
    saved_at: THEN,
    saved_by: 'Ada',
    by_agent: false,
    missing_count: 0,
    reference: false,
    unusable: null,
    ...over,
  });
}

/**
 * @param {object} [over]
 * @returns {Status}
 */
export function status(over = {}) {
  return /** @type {Status} */ ({
    available: true,
    reason: null,
    channel_count: 640,
    systems: ['Timing', 'Linac RF'],
    archive: { available: true, reason: null },
    reference: null,
    ...over,
  });
}
