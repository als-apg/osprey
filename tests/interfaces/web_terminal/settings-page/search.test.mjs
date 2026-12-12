// @ts-check
/**
 * Unit tests for the settings page's pure search and first-screen helpers:
 *   npx vitest run tests/interfaces/web_terminal/settings-page/search.test.mjs
 */

import { test, expect, describe, vi } from 'vitest';

import {
  ANSWER_CAP,
  createSettingsProvider,
  queryTokens,
  rowValue,
  searchAnswers,
} from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/search.js';

/** @returns {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/search.js').SearchIndex} */
function index() {
  return {
    channels: [
      { name: 'SR:MAG:HCM:05:CURRENT:SP', refused: null, section: 'channel-limits' },
      {
        name: 'SR:VAC:ION-PUMP:01:VOLTAGE:SP',
        refused: 'writes refused',
        section: 'channel-limits',
      },
    ],
    permissions: [
      {
        label: 'Logbook: draft an entry',
        value: 'Asks me first',
        group: 'Logbook',
        section: 'permissions',
      },
      {
        label: 'Read channels',
        value: 'Runs without asking',
        group: 'Channels',
        section: 'permissions',
      },
    ],
    helpers: [
      { name: 'logbook-search', description: 'Finds logbook entries', section: 'assistant' },
    ],
    skills: [
      { name: 'session-report', description: 'Writes a session report', section: 'assistant' },
    ],
  };
}

describe('queryTokens', () => {
  test('splits on whitespace and colons, drops empties, lowercases', () => {
    expect(queryTokens('  SR:mag  hcm:: ')).toEqual(['sr', 'mag', 'hcm']);
  });
  test('an empty or blank query has no tokens', () => {
    expect(queryTokens('')).toEqual([]);
    expect(queryTokens('   ')).toEqual([]);
  });
});

describe('searchAnswers', () => {
  test('a blank query answers nothing', () => {
    expect(searchAnswers(index(), ' ')).toEqual([]);
  });

  test('every token must appear, in any order, case-insensitive', () => {
    const groups = searchAnswers(index(), 'hcm sr');
    expect(groups.map((g) => g.group)).toEqual(['Channels']);
    expect(groups[0].answers.map((a) => a.title)).toEqual(['SR:MAG:HCM:05:CURRENT:SP']);
    expect(searchAnswers(index(), 'hcm vac')).toEqual([]);
  });

  test('a refused channel answers "Writes refused." in the warning colour', () => {
    const [group] = searchAnswers(index(), 'ion-pump');
    expect(group.answers[0]).toMatchObject({
      kind: 'channel',
      detail: 'Writes refused.',
      warn: true,
      section: 'channel-limits',
      name: 'SR:VAC:ION-PUMP:01:VOLTAGE:SP',
    });
  });

  test('a listed channel carries no warning', () => {
    const [group] = searchAnswers(index(), 'hcm');
    expect(group.answers[0].warn).toBe(false);
  });

  test('groups come in the fixed order Channels, Permissions, Helpers, Skills; empty ones are dropped', () => {
    const groups = searchAnswers(index(), 'logbook');
    expect(groups.map((g) => g.group)).toEqual(['Permissions', 'Helpers']);
    const all = searchAnswers(index(), 's');
    expect(all.map((g) => g.group)).toEqual(['Channels', 'Permissions', 'Helpers', 'Skills']);
  });

  test('a permission answers with its label and its value; matched on group too', () => {
    const [group] = searchAnswers(index(), 'channels read');
    expect(group.group).toBe('Permissions');
    expect(group.answers[0]).toMatchObject({
      kind: 'permission',
      title: 'Read channels',
      detail: 'Runs without asking',
      section: 'permissions',
    });
  });

  test('helpers and skills answer with name and one line, opening their section', () => {
    const groups = searchAnswers(index(), 'report');
    expect(groups).toHaveLength(1);
    expect(groups[0].group).toBe('Skills');
    expect(groups[0].answers[0]).toMatchObject({
      kind: 'skill',
      title: 'session-report',
      detail: 'Writes a session report',
      section: 'assistant',
    });
  });

  test('a group shows at most ANSWER_CAP answers and counts the rest', () => {
    const many = index();
    many.channels = Array.from({ length: ANSWER_CAP + 3 }, (_, i) => ({
      name: `SR:BPM:${i}:X`,
      refused: null,
      section: 'channel-limits',
    }));
    const [group] = searchAnswers(many, 'bpm');
    expect(group.answers).toHaveLength(ANSWER_CAP);
    expect(group.more).toBe(3);
    expect(group.section).toBe('channel-limits');
  });

  test('a missing or partial index answers nothing rather than throwing', () => {
    expect(searchAnswers(/** @type {any} */ (null), 'x')).toEqual([]);
    expect(searchAnswers(/** @type {any} */ ({ channels: [] }), 'x')).toEqual([]);
  });
});

describe('rowValue', () => {
  test('the Live switches row names each switch on or off, amber while one is off', () => {
    const row = {
      id: 'live-switches',
      label: 'Live switches',
      copy: { on: 'on', off: 'off' },
      switches: [
        { name: 'watchdog', label: 'Safety watchdog', on: true },
        { name: 'code_review', label: 'Code review', on: false },
      ],
    };
    expect(rowValue(/** @type {any} */ (row))).toEqual({
      text: 'safety watchdog on, code review off',
      warn: true,
    });
    row.switches[1].on = true;
    expect(rowValue(/** @type {any} */ (row)).warn).toBe(false);
  });

  test('channel limits: the count, singular and plural', () => {
    expect(
      rowValue({ id: 'channel-limits', label: 'Channel limits', count: 217, value: null })
    ).toEqual({
      text: '217 channels have a limit',
      warn: false,
    });
    expect(
      rowValue({ id: 'channel-limits', label: 'Channel limits', count: 1, value: null }).text
    ).toBe('1 channel has a limit');
  });

  test('channel limits: an empty table reads the served sentence', () => {
    const sentence = 'no channel has a limit; every write goes unchecked';
    expect(
      rowValue({ id: 'channel-limits', label: 'Channel limits', count: 0, value: sentence }).text
    ).toBe(sentence);
  });

  test('permissions: the asking count, or the served sentence when approval is off', () => {
    expect(rowValue({ id: 'permissions', label: 'Permissions', count: 14, value: null }).text).toBe(
      '14 actions ask you first'
    );
    expect(rowValue({ id: 'permissions', label: 'Permissions', count: 1, value: null }).text).toBe(
      '1 action asks you first'
    );
    const off = 'The approval check is off, so every action here runs without asking.';
    expect(rowValue({ id: 'permissions', label: 'Permissions', count: 0, value: off })).toEqual({
      text: off,
      warn: true,
    });
  });

  test('checks: limits and code review on or off', () => {
    expect(
      rowValue({ id: 'checks', label: 'Checks', limits: true, code_review: false, watchdog: false })
        .text
    ).toBe('limits on, code review off');
    expect(
      rowValue({ id: 'checks', label: 'Checks', limits: false, code_review: true, watchdog: true })
        .text
    ).toBe('limits off, code review on');
  });

  test('notes: the count, the empty sentence, or nothing when unknown', () => {
    expect(rowValue({ id: 'notes', label: 'Notes', count: 3, value: null }).text).toBe('3 notes');
    expect(rowValue({ id: 'notes', label: 'Notes', count: 1, value: null }).text).toBe('1 note');
    expect(rowValue({ id: 'notes', label: 'Notes', count: 0, value: 'no notes yet' }).text).toBe(
      'no notes yet'
    );
    expect(rowValue({ id: 'notes', label: 'Notes', count: null, value: null }).text).toBe('');
  });

  test('assistant: the three things it holds', () => {
    expect(
      rowValue({ id: 'assistant', label: 'Assistant', instructions: 2, helpers: 7, skills: 12 })
        .text
    ).toBe('instructions, helpers, skills');
  });

  const REQUEST_WORDS = {
    sent: 'sent',
    accepted: 'accepted',
    declined: 'declined',
    in_pull_request: 'in a pull request',
  };

  /** @param {Record<string, number> | null} counts @param {string | null} [value] */
  const requestsRow = (counts, value = null) => ({
    id: 'requests',
    label: 'Your change requests',
    count: counts ? Object.values(counts).reduce((a, b) => a + b, 0) : null,
    counts,
    value,
    copy: REQUEST_WORDS,
  });

  test('requests: a count per state in the served order, zero states left out', () => {
    expect(
      rowValue(requestsRow({ sent: 2, accepted: 1, declined: 0, in_pull_request: 3 }))
    ).toEqual({ text: '2 sent, 1 accepted, 3 in a pull request', warn: false });
    expect(
      rowValue(requestsRow({ sent: 0, accepted: 4, declined: 1, in_pull_request: 0 })).text
    ).toBe('4 accepted, 1 declined');
  });

  test('requests: the served words, not built-in ones', () => {
    const row = {
      ...requestsRow({ sent: 1, accepted: 0, declined: 0, in_pull_request: 0 }),
      copy: { ...REQUEST_WORDS, sent: 'gesendet' },
    };
    expect(rowValue(row).text).toBe('1 gesendet');
  });

  test('requests: the empty sentence with none, nothing when the store is unreadable', () => {
    const empty = 'no change requests yet';
    expect(
      rowValue(requestsRow({ sent: 0, accepted: 0, declined: 0, in_pull_request: 0 }, empty)).text
    ).toBe(empty);
    expect(rowValue(requestsRow(null))).toEqual({ text: '', warn: false });
  });

  /** @param {number | null} count @param {number | null} loosens @param {number | null} accepted @param {string | null} [value] */
  const incomingRow = (count, loosens, accepted, value = null) => ({
    id: 'incoming',
    label: 'Incoming change requests',
    count,
    loosens,
    accepted,
    value,
    copy: { loosens: 'loosens', accepted: 'accepted' },
  });

  test('incoming requests: the waiting count, how many loosen, and "N accepted"', () => {
    expect(rowValue(incomingRow(3, 1, 2))).toEqual({
      text: '3 waiting, 1 loosens, 2 accepted',
      warn: false,
    });
    expect(rowValue(incomingRow(2, 0, 0)).text).toBe('2 waiting');
  });

  test('incoming requests: accepted lines alone still read "N accepted"', () => {
    expect(rowValue(incomingRow(0, 0, 2)).text).toBe('2 accepted');
  });

  test('incoming requests: the empty sentence, nothing when the store is unreadable', () => {
    expect(rowValue(incomingRow(0, 0, 0, 'none waiting')).text).toBe('none waiting');
    expect(rowValue(incomingRow(null, null, null))).toEqual({ text: '', warn: false });
  });

  test('an unknown row reads empty', () => {
    expect(rowValue({ id: 'other', label: 'Other' })).toEqual({ text: '', warn: false });
  });
});

describe('createSettingsProvider', () => {
  test('answers null while loading, then the hits once the index lands', async () => {
    /** @type {(v: any) => void} */
    let resolve = () => {};
    const load = vi.fn(() => new Promise((r) => (resolve = r)));
    const reveal = vi.fn();
    const provider = createSettingsProvider({ load, reveal });
    const onChange = vi.fn();
    expect(provider.group).toBe('Settings');
    provider.start(onChange);
    expect(provider.search('hcm')).toBeNull();
    resolve(index());
    await Promise.resolve();
    await Promise.resolve();
    expect(onChange).toHaveBeenCalled();
    const hits = /** @type {any[]} */ (provider.search('hcm'));
    expect(hits.map((h) => h.label)).toEqual(['SR:MAG:HCM:05:CURRENT:SP']);
    hits[0].run();
    expect(reveal).toHaveBeenCalledWith(
      expect.objectContaining({ section: 'channel-limits', name: 'SR:MAG:HCM:05:CURRENT:SP' })
    );
  });

  test('a failed load answers no rows', async () => {
    const provider = createSettingsProvider({
      load: () => Promise.reject(new Error('HTTP 500')),
      reveal: () => {},
    });
    const onChange = vi.fn();
    provider.start(onChange);
    await new Promise((r) => setTimeout(r, 0));
    expect(provider.search('hcm')).toEqual([]);
    expect(onChange).toHaveBeenCalled();
  });

  test('start loads once per provider', () => {
    const load = vi.fn(() => Promise.resolve(index()));
    const provider = createSettingsProvider({ load, reveal: () => {} });
    provider.start(() => {});
    provider.start(() => {});
    expect(load).toHaveBeenCalledTimes(1);
  });
});
