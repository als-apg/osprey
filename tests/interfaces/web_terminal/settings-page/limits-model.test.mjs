// @ts-check
/**
 * Unit tests for the Channel limits table model (settings-page/limits-model.js):
 *   npx vitest run tests/interfaces/web_terminal/settings-page/limits-model.test.mjs
 */

import { test, expect, describe } from 'vitest';

import {
  CHIP_ALL,
  FILTER_NO_MAX_STEP,
  FILTER_NOT_LISTED,
  FILTER_REFUSED,
  filterLimitRows,
  footerText,
  limitChips,
  matchesName,
  nameGroup,
  nameGroups,
  numberText,
  pageEnd,
  revealEnd,
} from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/limits-model.js';

/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/limits-model.js').LimitRow} LimitRow */
/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/limits-model.js').LimitsPayload} LimitsPayload */

/**
 * @param {string} name
 * @param {Partial<LimitRow>} [over]
 * @returns {LimitRow}
 */
function row(name, over = {}) {
  return {
    name,
    min: -12,
    max: 12,
    max_step: null,
    writable: true,
    refused: null,
    unit: 'A',
    unit_unknown: null,
    description: null,
    ...over,
  };
}

/** The demo table's shape: many correctors, one RF row with a max step, one refused pump. */
function demoRows() {
  /** @type {LimitRow[]} */
  const rows = [];
  for (const prefix of ['SR', 'BTS', 'BR', 'LN']) {
    for (let i = 1; i <= 10; i++) {
      rows.push(row(`${prefix}:MAG:HCM:${String(i).padStart(2, '0')}:CURRENT:SP`));
    }
  }
  rows.push(row('SR:RF:CAVITY:01:FREQUENCY:SP', { min: 500, max: 500.8, max_step: 0.01 }));
  rows.push(
    row('SR:VAC:ION-PUMP:01:VOLTAGE:SP', {
      writable: false,
      refused: 'writes refused',
      min: null,
      max: null,
      unit: 'kV',
    })
  );
  return rows;
}

/**
 * @param {LimitRow[]} rows
 * @param {Partial<LimitsPayload>} [over]
 * @returns {LimitsPayload}
 */
function payload(rows, over = {}) {
  return {
    label: 'Channel limits',
    mode: 'allowlist',
    mode_line: 'Channels not in the table: written without a range check.',
    on: true,
    off: null,
    empty: null,
    has_channel_database: true,
    words: {
      refused: 'writes refused',
      no_max_step: 'No max step',
      not_listed: 'Not listed',
      unit_unknown: 'unit unknown',
    },
    count: rows.length,
    page_size: 25,
    rows,
    ...over,
  };
}

describe('name groups', () => {
  test('the first part of a name, split on ":"', () => {
    expect(nameGroup('SR:MAG:HCM:01:CURRENT:SP')).toBe('SR');
    expect(nameGroup('BTS:MAG:HCM:04:CURRENT:SP')).toBe('BTS');
  });

  test('a name that does not split has no group', () => {
    expect(nameGroup('BEAM_CURRENT')).toBeNull();
    expect(nameGroup(':LEADING')).toBeNull();
    expect(nameGroup('TRAILING:')).toBe('TRAILING');
  });

  test('groups come from the data, sorted, each once', () => {
    expect(nameGroups(demoRows())).toEqual(['BR', 'BTS', 'LN', 'SR']);
  });

  test('dropped when any name does not split', () => {
    const rows = [...demoRows(), row('BEAM_CURRENT')];
    expect(nameGroups(rows)).toEqual([]);
  });

  test('dropped when every name shares one first part', () => {
    expect(nameGroups([row('SR:A'), row('SR:B'), row('SR:C')])).toEqual([]);
  });
});

describe('chips', () => {
  test('All, the name groups, then the three filters', () => {
    const chips = limitChips(payload(demoRows()));
    expect(chips.map((c) => c.label)).toEqual([
      'All',
      'BR',
      'BTS',
      'LN',
      'SR',
      'Writes refused',
      'No max step',
      'Not listed',
    ]);
    expect(chips[0].id).toBe(CHIP_ALL);
    expect(chips.map((c) => c.kind)).toEqual([
      'all',
      'group',
      'group',
      'group',
      'group',
      'filter',
      'filter',
      'filter',
    ]);
    expect(chips.slice(-3).map((c) => c.id)).toEqual([
      FILTER_REFUSED,
      FILTER_NO_MAX_STEP,
      FILTER_NOT_LISTED,
    ]);
  });

  test('Not listed is hidden when there is no channel database', () => {
    const p = payload(demoRows(), {
      has_channel_database: false,
      words: {
        refused: 'writes refused',
        no_max_step: 'No max step',
        not_listed: null,
        unit_unknown: 'unit unknown',
      },
    });
    expect(limitChips(p).map((c) => c.id)).not.toContain(FILTER_NOT_LISTED);
    expect(limitChips(p).at(-1)?.label).toBe('No max step');
  });

  test('names that do not split keep All and the filters, no group chips', () => {
    const rows = demoRows().map((r, i) => ({ ...r, name: `CHANNEL_${i}` }));
    expect(limitChips(payload(rows)).map((c) => c.kind)).toEqual([
      'all',
      'filter',
      'filter',
      'filter',
    ]);
  });

  test('a table that fits one page has no chips', () => {
    const rows = [row('SR:A'), row('BTS:B'), row('LN:C', { writable: false, refused: 'x' })];
    expect(limitChips(payload(rows))).toEqual([]);
  });

  test('an empty table has no chips', () => {
    expect(limitChips(payload([], { empty: 'No limits file.' }))).toEqual([]);
  });
});

describe('search and filters', () => {
  test('search matches any part of the name, case-insensitive', () => {
    expect(matchesName('SR:MAG:HCM:01:CURRENT:SP', 'hcm:01')).toBe(true);
    expect(matchesName('SR:MAG:HCM:01:CURRENT:SP', 'current:sp')).toBe(true);
    expect(matchesName('SR:MAG:HCM:01:CURRENT:SP', '  SR:MAG  ')).toBe(true);
    expect(matchesName('SR:MAG:HCM:01:CURRENT:SP', 'VCM')).toBe(false);
    expect(matchesName('SR:MAG:HCM:01:CURRENT:SP', '')).toBe(true);
  });

  test('All with no search keeps every row in table order', () => {
    const rows = demoRows();
    expect(filterLimitRows(rows, { query: '', chip: CHIP_ALL })).toEqual(rows);
  });

  test('a group chip keeps the names with that first part only', () => {
    const out = filterLimitRows(demoRows(), { query: '', chip: 'BR' });
    expect(out).toHaveLength(10);
    expect(out.every((r) => r.name.startsWith('BR:'))).toBe(true);
  });

  test('a group chip is an exact first part, not a prefix of the string', () => {
    const rows = [row('BR:A'), row('BRX:B'), row('SR:C')];
    expect(filterLimitRows(rows, { query: '', chip: 'BR' }).map((r) => r.name)).toEqual(['BR:A']);
  });

  test('Writes refused keeps the rows whose writes are refused', () => {
    const out = filterLimitRows(demoRows(), { query: '', chip: FILTER_REFUSED });
    expect(out.map((r) => r.name)).toEqual(['SR:VAC:ION-PUMP:01:VOLTAGE:SP']);
  });

  test('No max step keeps the writable rows without a max step', () => {
    const out = filterLimitRows(demoRows(), { query: '', chip: FILTER_NO_MAX_STEP });
    expect(out).toHaveLength(40);
    expect(out.map((r) => r.name)).not.toContain('SR:RF:CAVITY:01:FREQUENCY:SP');
    expect(out.map((r) => r.name)).not.toContain('SR:VAC:ION-PUMP:01:VOLTAGE:SP');
  });

  test('search and a chip combine', () => {
    const out = filterLimitRows(demoRows(), { query: 'hcm:0', chip: 'SR' });
    expect(out.map((r) => r.name)).toEqual(
      Array.from({ length: 9 }, (_, i) => `SR:MAG:HCM:0${i + 1}:CURRENT:SP`)
    );
    expect(filterLimitRows(demoRows(), { query: 'ion-pump', chip: FILTER_REFUSED })).toHaveLength(
      1
    );
    expect(filterLimitRows(demoRows(), { query: 'rf', chip: FILTER_REFUSED })).toEqual([]);
  });

  test('Not listed leaves the table rows out (the server lists those)', () => {
    expect(filterLimitRows(demoRows(), { query: '', chip: FILTER_NOT_LISTED })).toEqual([]);
  });

  test('an unknown chip keeps nothing rather than everything', () => {
    expect(filterLimitRows(demoRows(), { query: '', chip: 'GTL' })).toEqual([]);
  });
});

describe('paging', () => {
  test('25 rows at a time', () => {
    expect(pageEnd(0, 25, 217)).toBe(25);
    expect(pageEnd(25, 25, 217)).toBe(50);
    expect(pageEnd(200, 25, 217)).toBe(217);
    expect(pageEnd(0, 25, 3)).toBe(3);
    expect(pageEnd(0, 25, 0)).toBe(0);
  });

  test('a row deep in the table is brought into the shown pages', () => {
    expect(revealEnd(0, 25, 217)).toBe(25);
    expect(revealEnd(24, 25, 217)).toBe(25);
    expect(revealEnd(25, 25, 217)).toBe(50);
    expect(revealEnd(216, 25, 217)).toBe(217);
    expect(revealEnd(-1, 25, 217)).toBe(25);
  });

  test('footer: shown of matching while more remain, else the count', () => {
    expect(footerText(25, 217)).toEqual({ text: '25 of 217', more: true });
    expect(footerText(217, 217)).toEqual({ text: '217 channels', more: false });
    expect(footerText(3, 3)).toEqual({ text: '3 channels', more: false });
    expect(footerText(1, 1)).toEqual({ text: '1 channel', more: false });
    expect(footerText(0, 0)).toEqual({ text: '0 channels', more: false });
  });
});

describe('numbers', () => {
  test('a number reads as written; a missing bound reads empty', () => {
    expect(numberText(-12)).toBe('-12');
    expect(numberText(500.8)).toBe('500.8');
    expect(numberText(0.01)).toBe('0.01');
    expect(numberText(null)).toBe('');
    expect(numberText(undefined)).toBe('');
  });
});
