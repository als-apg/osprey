// @ts-check
/**
 * The markup of the Machine state view (machine-state-render.js): the groups,
 * the values, the tiles, the rows by system, the details and the saved states.
 *   npx vitest run tests/interfaces/channel_finder/machine-state-render.test.mjs
 */

import { describe, expect, test } from 'vitest';

import {
  OPEN_ROWS_MAX,
  countHtml,
  filterRows,
  groupOf,
  inspectorHtml,
  nothingDiffers,
  sidebarHtml,
  sidesHtml,
  startOpen,
  tableHtml,
  tilesHtml,
} from '../../../src/osprey/interfaces/channel_finder/static/js/machine-state-render.js';
import { useWords } from '../../../src/osprey/interfaces/channel_finder/static/js/labels.js';
import { NOW, cell, comparison, counts, row, status, summary } from './machine-state-answers.mjs';

/** @typedef {import('../../../src/osprey/interfaces/channel_finder/static/js/machine-state-api.js').Row} Row */

const { a, b } = comparison([]);
const SIDES = {
  a: { side: a.side, read: a, state: null },
  b: { side: b.side, read: b, state: null },
};

/** @param {string} html */
function draw(html) {
  const host = document.createElement('div');
  host.innerHTML = html;
  return host;
}

/** What would leave an attribute and a text alike. */
const BAD = '"><img src=x>';

/** @param {Element|null|undefined} el */
const text = (el) => el?.textContent?.replace(/\s+/g, ' ').trim();

/**
 * @param {Row[]} rows
 * @param {Partial<Parameters<typeof tableHtml>[1]>} [over]
 */
function table(rows, over = {}) {
  return draw(
    tableHtml(rows, {
      ...SIDES,
      group: 'different',
      selected: null,
      isOpen: () => true,
      linked: false,
      ...over,
    })
  );
}

/** The cells of the first row. @param {Row} shown */
const cells = (shown) =>
  [...table([shown]).querySelectorAll('tr[data-name] td')].map((each) => text(each));

/**
 * @param {Row} shown
 * @param {Partial<Parameters<typeof inspectorHtml>[0]>} [over]
 */
const details = (shown, over = {}) =>
  draw(inspectorHtml({ row: shown, ...SIDES, linked: false, facts: null, ...over }));

describe('the group of a row', () => {
  test('is its result, and a reading that differs has its own', () => {
    expect(groupOf(row('A'))).toBe('different');
    expect(groupOf(row('A', { kind: 'reading' }))).toBe('readings_different');
    expect(groupOf(row('A', { kind: 'reading', result: 'same' }))).toBe('same');
  });

  test("is the reason why a value is missing, side a's first", () => {
    const late = cell({ missing: 'not_archived' });
    const silent = cell({ missing: 'no_answer' });
    expect(groupOf(row('A', { result: 'no_value', b: silent }))).toBe('no_answer');
    expect(groupOf(row('A', { result: 'no_value', a: late, b: silent }))).toBe('not_archived');
  });

  test('of a channel that answered with not-a-value is that it is not comparable', () => {
    const nan = cell({ missing: 'not_a_value' });
    expect(groupOf(row('A', { result: 'not_comparable', reason: 'r', a: nan }))).toBe(
      'not_comparable'
    );
  });
});

describe('the filter', () => {
  test('keeps the rows of the group that hold the text, in their order', () => {
    const rows = [
      row('SR:Q1'),
      row('LN:X', { name: 'Quad sr' }),
      row('LN:Y', { system: 'SR magnets' }),
      row('LN:Z'),
      row('SR:Q2', { result: 'same' }),
    ];
    expect(filterRows(rows, 'different', ' sr ').map((each) => each.channel)).toEqual([
      'SR:Q1',
      'LN:X',
      'LN:Y',
    ]);
    expect(filterRows(rows, 'different', '')).toHaveLength(4);
  });
});

describe('the rows', () => {
  test('are grouped by system in the order they are served', () => {
    const host = table([
      row('A', { system: 'Timing' }),
      row('B', { system: null }),
      row('C', { system: null }),
    ]);
    expect([...host.querySelectorAll('.ms-sys')].map((each) => text(each))).toEqual([
      'Timing1 differ',
      'No system2 differ',
    ]);
    expect(host.querySelectorAll('tbody')).toHaveLength(2);
  });

  test('of a closed system are left out, with its count and how many are at zero now', () => {
    const off = cell({ value: 0 });
    const rows = [
      row('A', { b: off }),
      row('B', { b: off }),
      row('C'),
      row('D', { kind: 'switch', b: off, change: null }),
      row('E', { a: off }),
    ];
    const host = table(rows, { isOpen: () => false });
    expect(host.querySelectorAll('tr[data-name]')).toHaveLength(0);
    expect(text(host.querySelector('.ms-sys td:last-child'))).toBe('5 differ · 2 are at zero now');
    expect(host.querySelector('.ms-fold')?.getAttribute('aria-expanded')).toBe('false');

    const swapped = table(rows, { a: SIDES.b, b: SIDES.a });
    expect(text(swapped.querySelector('.ms-sys td:last-child'))).toBe(
      '5 differ · 1 is at zero now'
    );
    const past = table(rows, { b: SIDES.a });
    expect(text(past.querySelector('.ms-sys td:last-child'))).toBe('5 differ');
  });

  test('start open when they are few, or all of one system', () => {
    const rows = Array.from({ length: OPEN_ROWS_MAX + 1 }, (_, i) =>
      row(`A${i}`, { system: i ? 'Timing' : 'Linac RF' })
    );
    expect(startOpen(rows.slice(1))).toBe(true);
    expect(startOpen(rows)).toBe(false);
    expect(startOpen([...rows.slice(1), row('X')])).toBe(true);
  });

  test('show the label where the facility gives one, else the channel alone', () => {
    expect(cells(row('SR:Q1', { name: 'Quadrupole 1' }))[0]).toBe('SR:Q1Quadrupole 1');
    expect(cells(row('SR:Q1'))[0]).toBe('SR:Q1');
  });

  test('link to the channel page only where a directory exists', () => {
    expect(table([row('SR:Q1')]).querySelector('a')).toBeNull();
    const link = table([row('SR:Q1')], { linked: true }).querySelector('a');
    expect(link?.getAttribute('href')).toBe('#/channel/SR%3AQ1');
  });

  test('escape what the machine and the facility say', () => {
    const shown = row(BAD, {
      name: BAD,
      system: BAD,
      unit: BAD,
      a: cell({ label: BAD }),
      result: 'not_comparable',
      reason: BAD,
    });
    expect(table([shown]).querySelector('img')).toBeNull();
    expect(details(shown).querySelector('img')).toBeNull();
  });

  test("escape the facility's word for a channel", () => {
    const words = {
      channel: BAD,
      channels: BAD,
      server: 's',
      servers: 's',
      directory: 'd',
      servers_view: 'v',
    };
    useWords(words);
    try {
      expect(table([row('A')], { group: 'same' }).querySelector('img')).toBeNull();
    } finally {
      useWords(null);
    }
  });
});

describe('a value', () => {
  test('has its unit, its change and its limit', () => {
    const shown = row('A', {
      unit: 'A',
      limit: { absolute: 0.05 },
      a: cell({ value: 2.5 }),
      b: cell({ value: 1.43 }),
      change: -1.07,
    });
    expect(cells(shown).slice(1)).toEqual(['2.5 A', '1.43 A', '-1.07', '> 0.05 A']);
    expect(cells(row('A', { limit: { relative: 0.005 }, change: 3 })).slice(3)).toEqual([
      '+3',
      '> 0.5 %',
    ]);
  });

  test('keeps the digits in which the two sides differ', () => {
    const shown = row('A', {
      a: cell({ value: 123.45 }),
      b: cell({ value: 123.4505 }),
      change: 0.0005,
    });
    expect(cells(shown).slice(1, 4)).toEqual(['123.45', '123.4505', '+0.0005']);
  });

  test('is short where nothing differs, and exact in its title', () => {
    const shown = row('A', { result: 'same', a: cell({ value: 278.80999755859375 }) });
    expect(cells(shown)[1]).toBe('278.81');
    const title = table([shown]).querySelector('td [title]')?.getAttribute('title');
    expect(title).toBe('278.80999755859375');
  });

  test('of an enum is its text, with the number where both read the same', () => {
    const open = cell({ value: 0, label: 'Open' });
    expect(cells(row('A', { a: open, b: cell({ label: 'Shut' }) })).slice(1, 3)).toEqual([
      'Open',
      'Shut',
    ]);
    expect(cells(row('A', { a: open, b: cell({ label: 'Open' }) })).slice(1, 3)).toEqual([
      'Open (0)',
      'Open (1)',
    ]);
  });

  test('that is missing says why, and one the control system calls invalid says so', () => {
    const shown = row('A', {
      result: 'no_value',
      change: null,
      a: cell({ missing: 'not_archived' }),
      b: cell({ value: 3, severity: 3 }),
    });
    expect(cells(shown).slice(1, 4)).toEqual(['not archived', '3alarm: invalid', '']);
  });

  test('has no unit where the units may be what differs', () => {
    const shown = row('A', { result: 'not_comparable', reason: 'r', unit: 'A' });
    expect(cells(shown).slice(1, 3)).toEqual(['2', '1']);
  });
});

describe('the tiles', () => {
  test('are one per group, "archive unclear" only when it is not zero', () => {
    const host = draw(tilesHtml(counts({ different: 7, same: 1626 }), 'different'));
    expect([...host.children].map((each) => text(each))).toEqual([
      '7different',
      '0readings differ',
      '0no answer',
      '0not archived',
      '0no value then',
      '0not comparable',
      '0not in both lists',
      '1,626same',
    ]);
    expect(host.querySelector('[aria-pressed="true"]')?.getAttribute('data-group')).toBe(
      'different'
    );
    const unclear = draw(tilesHtml(counts({ archive_unclear: 2 }), 'different'));
    expect(text(unclear.querySelector('[data-group="archive_unclear"]'))).toBe('2archive unclear');
  });

  test('and the toolbar count every channel compared', () => {
    expect(text(draw(countHtml(counts({ different: 7, same: 630, no_answer: 3 }))))).toBe(
      '7 of 640 differ'
    );
  });
});

describe('when nothing differs', () => {
  const missing = cell({ missing: 'not_archived' });
  const same = (/** @type {string} */ channel, over = {}) =>
    row(channel, { result: 'same', change: 0, ...over });
  const unread = (/** @type {string} */ channel, over = {}) =>
    row(channel, { result: 'no_value', a: missing, change: null, ...over });
  /** @param {Row[]} rows @param {Parameters<typeof counts>[0]} [over] */
  const said = (rows, over) => nothingDiffers(comparison(rows, { counts: counts(over) }));

  test('the list says how many settings were compared, and what was not and why', () => {
    const silent = row('R:3', { kind: 'reading', b: cell({ missing: 'no_answer' }) });
    const rows = [
      same('S:1'),
      same('S:2', { kind: 'switch' }),
      unread('S:3'),
      row('R:1', { kind: 'reading' }),
      same('R:2', { kind: 'reading' }),
      silent,
    ];
    const answer = said(rows, { same: 3, readings_different: 1, no_answer: 1, not_archived: 1 });
    expect(answer).toMatchObject({ message: 'No setting or switch differs', icon: 'check' });
    expect(answer.detail.split('\n')).toEqual([
      '2 of 3 settings and switches were compared.',
      'Readings that differ: 1.',
      '2 of 6 channels could not be compared: 1 no answer, 1 not archived.',
      'Settings that are not channels are not covered.',
    ]);
  });

  test('of readings alone, no setting is said not to differ', () => {
    const rows = [
      unread('S:1'),
      unread('S:2', { kind: 'switch' }),
      same('R:1', { kind: 'reading' }),
    ];
    const answer = said(rows, { same: 1, not_archived: 2 });
    expect(answer).toMatchObject({
      message: 'No setting or switch could be compared',
      icon: 'triangle-alert',
    });
    expect(answer.detail).toContain('2 of 3 channels could not be compared: 2 not archived.');
  });

  test('of a setting that is not comparable, no setting is said not to differ', () => {
    const answer = said([row('S:1', { result: 'not_comparable' })], { not_comparable: 1 });
    expect(answer.message).toBe('No setting or switch could be compared');
  });

  test('a list of readings has no setting to compare', () => {
    const answer = said([same('R:1', { kind: 'reading' })], { same: 1 });
    expect(answer).toMatchObject({ message: 'There is no setting or switch here', icon: 'info' });
    expect(answer.detail).not.toContain('settings and switches were compared');
  });
});

describe('the details', () => {
  test('show both sides with their sample times and alarms', () => {
    const host = details(row('A', { name: 'Label', b: cell({ at: NOW, severity: 2 }) }));
    expect(text(host.querySelector('.alarms-insp-desc'))).toBe('Label · Timing · setting');
    const [first, second] = host.querySelectorAll('dd');
    expect(text(first)).toMatch(/^2sampled .*2026/);
    expect(text(second)).toMatch(/^1alarm: majorsampled .*2026/);
    expect(host.textContent).toContain('Values are never written back from here.');
  });

  test('name the sides in the reason why a row is not comparable', () => {
    const reason = 'side a is text and side b is a number';
    const host = details(row('A', { result: 'not_comparable', reason }));
    expect(text(host.querySelector('.alarms-guidance'))).toBe(
      '“Good beam” is text and “Now” is a number.'
    );
  });

  test('say what a missing value means, once', () => {
    const silent = cell({ missing: 'no_answer' });
    const host = details(row('A', { result: 'no_value', a: silent, b: silent }));
    expect([...host.querySelectorAll('.alarms-guidance')].map((each) => text(each))).toEqual([
      'The channel did not answer when it was read.',
    ]);
  });

  test('offer the channel page only where a directory exists', () => {
    expect(details(row('A')).querySelector('a')).toBeNull();
    expect(details(row('A'), { linked: true }).querySelector('a')?.getAttribute('href')).toBe(
      '#/channel/A'
    );
  });

  /** @param {any} facts */
  const lastWritten = (facts) => {
    const host = details(row('A'), { facts });
    const term = [...host.querySelectorAll('dt')].find((each) => text(each) === 'Last written');
    return term ? text(term.nextElementSibling) : null;
  };
  /** @param {object} section */
  const factsWith = (section) => ({ sections: [{ section: 'put_history', ...section }] });

  test('give the last write of the value, not of another property', () => {
    const put = { at: NOW, channel: 'A', old: null, new: null, client: null };
    const rows = [
      { ...put, field: '.HIHI', user: 'eve' },
      { ...put, field: null, user: 'opstat' },
      { ...put, field: null, user: 'old' },
    ];
    expect(lastWritten(factsWith({ outcome: 'found', rows }))).toMatch(/2026.* · opstat$/);
    expect(lastWritten(factsWith({ outcome: 'found', rows: rows.slice(0, 1) }))).toBe(
      'no recorded write'
    );
  });

  test('say when the last write is not known, and are silent without a put log', () => {
    expect(lastWritten(factsWith({ outcome: 'unavailable', reason: 'log down' }))).toBe(
      'not available: log down'
    );
    expect(lastWritten('HTTP 500')).toBe('not available: HTTP 500');
    expect(lastWritten({ sections: [] })).toBe('not available');
    expect(lastWritten(undefined)).toBe('…');
    expect(lastWritten(null)).toBeNull();
  });
});

describe('the sides', () => {
  /** @param {Partial<Parameters<typeof sidesHtml>[0]>} [over] */
  const sides = (over = {}) =>
    draw(sidesHtml({ ...SIDES, moved: '', systems: [], available: true, reading: false, ...over }));

  test('have their name, time and source, and who saved and marked them', () => {
    const [first, second] = sides().querySelectorAll('.ms-pick');
    expect(text(first)).toMatch(/^Good beam.*2026.* · archiver$/);
    expect(first.getAttribute('title')).toMatch(
      /^Saved by Ada\nMarked as reference by Ben, .*2026/
    );
    expect(text(second)).toMatch(/^Nowread .*2026.* · live$/);
  });

  test('before they are read are named by what was asked for', () => {
    const host = sides({
      a: { side: 'at:2026-06-30T20:00:00Z', read: null, state: null },
      b: { side: 'state:s1', read: null, state: summary('s1') },
    });
    const [first, second] = host.querySelectorAll('.ms-pick');
    expect(text(first)).toMatch(/^Archiver.*2026.* · archiver$/);
    expect(text(second)).toMatch(/^State s1.*2026.* · live$/);
  });

  test('that cannot be compared leave nothing to press', () => {
    const pressable = (/** @type {HTMLElement} */ host) =>
      [...host.querySelectorAll('button')]
        .filter((each) => !each.disabled)
        .map((each) => each.dataset.action);
    expect(pressable(sides({ available: false }))).toEqual([]);
    expect(pressable(sides({ a: null }))).toEqual(['pick-a', 'pick-b']);
  });

  test('being read, keep Read again in reach of the focus', () => {
    const read = sides({ reading: true }).querySelector('[data-action="read"]');
    expect(read?.getAttribute('aria-disabled')).toBe('true');
    expect(read?.hasAttribute('disabled')).toBe(false);
    expect(sides().querySelector('[data-action="read"]')?.hasAttribute('aria-disabled')).toBe(
      false
    );
  });

  test('escape the names, persons and systems', () => {
    const read = { ...a, name: BAD, saved_by: BAD, marked_by: BAD };
    const host = sides({
      a: { side: 'reference', read, state: null },
      b: { side: 'state:s1', read: null, state: summary('s1', { name: BAD }) },
      systems: [BAD],
      moved: BAD,
    });
    expect(host.querySelector('img')).toBeNull();
    expect(host.querySelector('.ms-pick')?.getAttribute('title')).toContain(`Saved by ${BAD}`);
  });

  test('say which systems are compared when they are not all', () => {
    expect(sides().querySelector('.ms-systems')).toBeNull();
    expect(text(sides({ systems: ['Timing', 'Linac RF'] }).querySelector('.ms-systems span'))).toBe(
      'Only Timing, Linac RF'
    );
  });
});

describe('the saved states', () => {
  test('have their time, person and source, the reference its mark', () => {
    const states = [
      summary('s2', { by_agent: true, missing_count: 3, comment: 'Why' }),
      summary('s1', { reference: true, source: 'archive' }),
    ];
    const host = draw(sidebarHtml({ states, shown: ['s1'], status: status() }));
    const [first, second] = host.querySelectorAll('.ms-st-main');
    expect(text(first)).toMatch(/^State s2.*2026.*Agent for Ada · live3 without a value$/);
    expect(first.getAttribute('title')).toBe('Why');
    expect(text(second)).toMatch(/^State s1reference.*Ada · archiver$/);
    expect(second.getAttribute('aria-pressed')).toBe('true');
    expect(first.getAttribute('aria-pressed')).toBe('false');
  });

  test('that cannot be read say why and are not offered', () => {
    const states = [
      summary('s1', { name: null, at: null, source: null, saved_by: null, unusable: 'file gone' }),
    ];
    const host = draw(sidebarHtml({ states, shown: [], status: status() }));
    const state = /** @type {HTMLButtonElement} */ (host.querySelector('.ms-st-main'));
    expect(text(state)).toBe('s1Cannot be read: file gone');
    expect(state.disabled).toBe(true);
  });

  test('are followed by the reason why there are no past times', () => {
    const archive = { available: false, reason: 'No archiver.' };
    const host = draw(sidebarHtml({ states: [], shown: [], status: status({ archive }) }));
    expect(text(host.querySelector('.ms-past'))).toBe('No archiver.');
    expect(text(host)).toContain('No saved states');
  });

  test('escape their names, comments, persons and reasons', () => {
    const states = [
      summary(BAD, { name: BAD, comment: BAD, saved_by: BAD }),
      summary('s2', { name: null, saved_by: null, unusable: BAD }),
    ];
    const archive = { available: false, reason: BAD };
    const host = draw(sidebarHtml({ states, shown: [], status: status({ archive }) }));
    expect(host.querySelector('img')).toBeNull();
    const first = host.querySelector('.ms-st-main');
    expect(first?.getAttribute('title')).toBe(BAD);
    expect(first?.getAttribute('data-state')).toBe(BAD);
    expect(host.querySelector('.ms-st-more')?.getAttribute('aria-label')).toBe(
      `Actions for ${BAD}`
    );
  });

  test('are neither shown nor saved off the real machine', () => {
    const off = status({ available: false, reason: 'Stand-in.' });
    const host = draw(sidebarHtml({ states: [], shown: [], status: off }));
    expect(text(host)).toBe('Save state now…');
    expect(host.querySelector('button')?.disabled).toBe(true);
  });
});
