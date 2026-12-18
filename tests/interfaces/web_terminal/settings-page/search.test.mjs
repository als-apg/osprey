// @ts-check
/**
 * Unit tests for the settings page's pure search and first-screen helpers:
 *   npx vitest run tests/interfaces/web_terminal/settings-page/search.test.mjs
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

import {
  ANSWER_CAP,
  HEADING_CAP,
  createFinder,
  createSettingsProvider,
  labelNodes,
  plainLabel,
  queryTokens,
  rowValue,
  searchAnswers,
} from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/search.js';
import {
  createSettingsPage,
  registerSettingsDetail,
} from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/page.js';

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
    headings: [
      {
        name: 'Read back',
        text: 'Instructions',
        kind: 'instructions',
        part: 'safety',
        section: 'assistant',
      },
      {
        name: 'Query the log',
        text: 'logbook-search',
        kind: 'helper',
        part: 'lb-intro',
        section: 'assistant',
      },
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
  /** The first-screen words each row is served with. */
  const WORDS = {
    'channel-limits': { one: 'channel has a limit', many: 'channels have a limit' },
    permissions: { one: 'action asks you first', many: 'actions ask you first' },
    checks: { limits: 'limits', code_review: 'code review', on: 'on', off: 'off' },
    notes: { one: 'note', many: 'notes' },
    assistant: { value: 'instructions, helpers, skills' },
  };

  /** @param {keyof typeof WORDS} id @param {Record<string, any>} fields */
  const row = (id, fields) => ({ id, label: id, copy: WORDS[id], ...fields });

  test('channel limits: the count, singular and plural', () => {
    expect(rowValue(row('channel-limits', { count: 217, value: null }))).toEqual({
      text: '217 channels have a limit',
      warn: false,
    });
    expect(rowValue(row('channel-limits', { count: 1, value: null })).text).toBe(
      '1 channel has a limit'
    );
  });

  test('channel limits: an empty table reads the served sentence', () => {
    const sentence = 'no channel has a limit; every write goes unchecked';
    expect(rowValue(row('channel-limits', { count: 0, value: sentence })).text).toBe(sentence);
  });

  test('permissions: the asking count, or the served sentence when approval is off', () => {
    expect(rowValue(row('permissions', { count: 14, value: null })).text).toBe(
      '14 actions ask you first'
    );
    expect(rowValue(row('permissions', { count: 1, value: null })).text).toBe(
      '1 action asks you first'
    );
    const off = 'The approval check is off, so every action here runs without asking.';
    expect(rowValue(row('permissions', { count: 0, value: off }))).toEqual({
      text: off,
      warn: true,
    });
  });

  test('checks: limits and code review on or off', () => {
    expect(rowValue(row('checks', { limits: true, code_review: false })).text).toBe(
      'limits on, code review off'
    );
    expect(rowValue(row('checks', { limits: false, code_review: true })).text).toBe(
      'limits off, code review on'
    );
  });

  test('notes: the count, the empty sentence, or nothing when unknown', () => {
    expect(rowValue(row('notes', { count: 3, value: null })).text).toBe('3 notes');
    expect(rowValue(row('notes', { count: 1, value: null })).text).toBe('1 note');
    expect(rowValue(row('notes', { count: 0, value: 'no notes yet' })).text).toBe('no notes yet');
    expect(rowValue(row('notes', { count: null, value: null })).text).toBe('');
  });

  test('the summaries read the served words, never built-in ones', () => {
    /** @type {Array<[import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/search.js').OverviewRow, string]>} */
    const cases = [
      [
        { id: 'channel-limits', label: 'L', count: 2, copy: { one: 'Kanal', many: 'Kanäle' } },
        '2 Kanäle',
      ],
      [
        { id: 'permissions', label: 'P', count: 1, copy: { one: 'Aktion fragt', many: 'x' } },
        '1 Aktion fragt',
      ],
      [
        {
          id: 'checks',
          label: 'C',
          limits: true,
          code_review: false,
          copy: { limits: 'Grenzen', code_review: 'Prüfung', on: 'an', off: 'aus' },
        },
        'Grenzen an, Prüfung aus',
      ],
      [{ id: 'notes', label: 'N', count: 4, copy: { one: 'Notiz', many: 'Notizen' } }, '4 Notizen'],
      [{ id: 'assistant', label: 'A', copy: { value: 'Anweisungen' } }, 'Anweisungen'],
    ];
    for (const [served, text] of cases) expect(rowValue(served)).toEqual({ text, warn: false });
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

describe('a heading with inline code', () => {
  test('reads as code between its words, never with the backticks', () => {
    const nodes = labelNodes('Call `read_channel` before `write`');
    expect(
      nodes.map((n) => (typeof n === 'string' ? n : `<${n.tagName}>${n.textContent}`))
    ).toEqual(['Call ', '<CODE>read_channel', ' before ', '<CODE>write']);
    expect(labelNodes('Plain words')).toEqual(['Plain words']);
    expect(plainLabel('Call `read_channel` before `write`')).toBe('Call read_channel before write');
  });

  test('an answer naming such a heading draws it as code, its tooltip plain', async () => {
    const data = /** @type {any} */ ({
      rows: [],
      frame: { find: 'Find in Settings' },
      search: { ...index(), copy: { groups: { headings: 'Headings in the texts' } } },
    });
    data.search.headings[1].name = 'Query with `find_entries`';
    const finder = createFinder({
      overview: () => data,
      lookup: async () => ({ rows: [], unknown: null }),
      choose: () => {},
      searching: () => {},
    });
    document.body.replaceChildren(finder.field, finder.answers);
    const input = /** @type {HTMLInputElement} */ (finder.field.querySelector('input'));
    input.value = 'find_entries';
    input.dispatchEvent(new Event('input'));
    await new Promise((r) => setTimeout(r, 0));
    const title = /** @type {HTMLElement} */ (finder.answers.querySelector('.fans .ft'));
    expect(title.textContent).toBe('Query with find_entries');
    expect(title.querySelector('code.ic')?.textContent).toBe('find_entries');
    expect(title.title).toBe('Query with find_entries');
  });
});

describe('searchAnswers: targets, headings and the channels not listed', () => {
  test('every answer carries the target that opens its row', () => {
    const targets = (/** @type {string} */ q) =>
      searchAnswers(index(), q).flatMap((g) => g.answers.map((a) => a.target));
    expect(targets('hcm')).toEqual([
      { section: 'channel-limits', name: 'SR:MAG:HCM:05:CURRENT:SP' },
    ]);
    expect(targets('draft')).toEqual([{ section: 'permissions', name: 'Logbook: draft an entry' }]);
    expect(targets('session-report')).toEqual([
      { section: 'assistant', kind: 'skill', name: 'session-report' },
    ]);
    expect(targets('finds logbook')).toEqual([
      { section: 'assistant', kind: 'helper', name: 'logbook-search' },
    ]);
  });

  test('headings come last, under their own group, naming kind, part and heading', () => {
    const groups = searchAnswers(index(), 'query');
    expect(groups.map((g) => g.group)).toEqual(['Headings in the texts']);
    const [answer] = groups[0].answers;
    expect(answer).toMatchObject({ kind: 'heading', title: 'Query the log' });
    expect(answer.detail).toBe('logbook-search');
    expect(answer.target).toEqual({
      section: 'assistant',
      kind: 'helper',
      name: 'logbook-search',
      part: 'lb-intro',
      heading: 'Query the log',
    });
    // A heading of the Instructions names no text: there is one.
    expect(searchAnswers(index(), 'read back')[0].answers[0].target).toEqual({
      section: 'assistant',
      kind: 'instructions',
      part: 'safety',
      heading: 'Read back',
    });
  });

  test('the five groups keep their order: Channels, Permissions, Helpers, Skills, headings', () => {
    const data = index();
    data.channels[0].name = 'SR:LOG:1';
    expect(searchAnswers(data, 'log').map((g) => g.group)).toEqual([
      'Channels',
      'Permissions',
      'Helpers',
      'Headings in the texts',
    ]);
  });

  test('group names and the refused word are the served ones', () => {
    const data = index();
    data.copy = {
      groups: { channels: 'Kanäle', headings: 'Überschriften' },
      writes_refused: 'Schreiben verweigert.',
    };
    const groups = searchAnswers(data, 'sr ion');
    expect(groups.map((g) => g.group)).toEqual(['Kanäle']);
    expect(groups[0].answers[0].detail).toBe('Schreiben verweigert.');
    expect(searchAnswers(data, 'read back')[0].group).toBe('Überschriften');
  });

  test('headings show up to HEADING_CAP and count the rest', () => {
    const data = index();
    data.headings = Array.from({ length: HEADING_CAP + 2 }, (_, i) => ({
      name: `Step ${i}`,
      text: 'Instructions',
      kind: 'instructions',
      part: `p${i}`,
      section: 'assistant',
    }));
    const [group] = searchAnswers(data, 'step');
    expect(group.answers).toHaveLength(HEADING_CAP);
    expect(group.more).toBe(2);
  });

  test('a channel answer carries its limit line change when served', () => {
    const data = index();
    const change = { kind: 'limits', op: 'set', key: 'SR:MAG:HCM:05:CURRENT:SP' };
    data.channels[0].change = change;
    expect(searchAnswers(data, 'hcm')[0].answers[0].change).toEqual(change);
    expect('change' in searchAnswers(data, 'ion')[0].answers[0]).toBe(false);
  });

  test('the not-listed rows join the Channels after the index, each once', () => {
    const change = { kind: 'limits', op: 'add', key: 'SR:MAG:VCM:01:CURRENT:SP' };
    const groups = searchAnswers(index(), 'sr:mag', {
      rows: [
        { name: 'SR:MAG:HCM:05:CURRENT:SP', description: 'listed already', unknown: null },
        {
          name: 'SR:MAG:VCM:01:CURRENT:SP',
          description: 'Vertical corrector',
          unknown: null,
          change,
        },
      ],
      unknown: null,
    });
    expect(groups[0].answers.map((a) => a.title)).toEqual([
      'SR:MAG:HCM:05:CURRENT:SP',
      'SR:MAG:VCM:01:CURRENT:SP',
    ]);
    expect(groups[0].answers[1]).toMatchObject({
      detail: 'Vertical corrector',
      warn: false,
      change,
      target: { section: 'channel-limits', name: 'SR:MAG:VCM:01:CURRENT:SP' },
    });
  });

  test('the unknown name is answered with its served flag, past the cap, never counted away', () => {
    const many = index();
    many.channels = Array.from({ length: ANSWER_CAP + 2 }, (_, i) => ({
      name: `SR:X:${i}`,
      refused: null,
      section: 'channel-limits',
    }));
    const change = { kind: 'limits', op: 'add', key: 'SR:X' };
    const [group] = searchAnswers(many, 'SR:X', {
      rows: [],
      unknown: { name: 'SR:X', unknown: 'unknown channel', unit_unknown: 'unit unknown', change },
    });
    expect(group.more).toBe(2);
    expect(group.answers).toHaveLength(ANSWER_CAP + 1);
    expect(group.answers.at(-1)).toMatchObject({
      title: 'SR:X',
      detail: 'unknown channel',
      warn: true,
      change,
      target: { section: 'channel-limits', name: 'SR:X' },
    });
  });

  test('the unknown name alone still makes a Channels group', () => {
    const groups = searchAnswers(index(), 'zz:nothing', {
      rows: [],
      unknown: { name: 'zz:nothing', unknown: 'unknown channel' },
    });
    expect(groups.map((g) => g.group)).toEqual(['Channels']);
    expect(groups[0].answers.map((a) => a.title)).toEqual(['zz:nothing']);
  });
});

// ---- The search field above the tree, on the page shell ----

/** @returns {any} */
function overview() {
  return {
    admin: false,
    rows: [
      { id: 'assistant', label: 'Assistant', instructions: 1, helpers: 1, skills: 1 },
      { id: 'channel-limits', label: 'Channel limits', count: 2, value: null },
      { id: 'permissions', label: 'Permissions', count: 2, value: null },
    ],
    frame: {
      browse: 'Browse',
      path: { home: 'Settings: the overview', separator: '›' },
      close: 'Close settings',
      tree: 'Everything in Settings',
      find: 'Find in Settings',
    },
    search: {
      ...index(),
      copy: {
        label: 'Settings',
        search_placeholder: 'Find a channel, permission, helper, skill or heading',
        nothing_matches: 'Nothing matches.',
        more_in: 'more in',
        groups: {
          channels: 'Channels',
          permissions: 'Permissions',
          helpers: 'Helpers',
          skills: 'Skills',
          headings: 'Headings in the texts',
        },
        writes_refused: 'Writes refused.',
      },
    },
  };
}

function assistant() {
  return {
    tabs: {
      instructions: { label: 'Instructions' },
      helpers: { label: 'Helpers' },
      skills: { label: 'Skills' },
    },
    instructions: { groups: {} },
    texts: [
      {
        kind: 'instructions',
        name: 'Instructions',
        words: 120,
        parts: [
          {
            name: 'safety',
            title: null,
            shown: 'text',
            outline: [
              { level: 1, heading: 'Safety' },
              { level: 2, heading: 'Read back' },
            ],
          },
        ],
      },
      {
        kind: 'helper',
        name: 'logbook-search',
        words: 80,
        parts: [
          {
            name: 'lb-intro',
            title: null,
            shown: 'text',
            outline: [
              { level: 1, heading: 'Logbook search' },
              { level: 2, heading: 'Query the log' },
            ],
          },
        ],
      },
    ],
  };
}

describe('the search field above the tree', () => {
  /** @type {HTMLElement} */
  let mount;
  /** @type {Array<{ section: string, [k: string]: any }>} */
  let drawn;
  /** @type {string[]} */
  let asked;
  /** @type {any} */
  let notListed;

  beforeEach(() => {
    document.body.innerHTML = '<div id="settings-page"></div>';
    mount = /** @type {HTMLElement} */ (document.getElementById('settings-page'));
    drawn = [];
    asked = [];
    notListed = { available: true, rows: [], unknown: null };
    for (const section of ['assistant', 'channel-limits', 'permissions'])
      registerSettingsDetail(section, (_body, context) => {
        drawn.push({ ...context, overview: undefined, back: undefined });
      });
    vi.stubGlobal(
      'fetch',
      vi.fn(async (/** @type {string} */ url) => {
        if (String(url).includes('/not-listed')) {
          asked.push(new URL(String(url), 'http://x').searchParams.get('q') ?? '');
          return new Response(JSON.stringify(notListed), { status: 200 });
        }
        return new Response('{}', { status: 404 });
      })
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  /** @param {{ section: string } | null} [target] */
  async function open(target = null) {
    const page = createSettingsPage(mount, {
      load: () => Promise.resolve(overview()),
      loadAssistant: async () => assistant(),
    });
    await page.show(target);
    return page;
  }

  function input() {
    return /** @type {HTMLInputElement} */ (mount.querySelector('.settings-find input'));
  }

  function tree() {
    return /** @type {HTMLElement} */ (mount.querySelector('[role="tree"]'));
  }

  function answersEl() {
    return /** @type {HTMLElement} */ (mount.querySelector('.settings-find-answers'));
  }

  /** @param {string} q */
  async function type(q) {
    input().value = q;
    input().dispatchEvent(new Event('input'));
    await settle();
  }

  async function settle() {
    for (let i = 0; i < 5; i++) await Promise.resolve();
    await new Promise((r) => setTimeout(r, 0));
  }

  function heads() {
    return [...answersEl().querySelectorAll('.fhead')].map((n) => n.textContent);
  }

  function titles() {
    return [...answersEl().querySelectorAll('.fans .ft')].map((n) => n.textContent);
  }

  /** @param {string} title */
  async function pick(title) {
    const button = [...answersEl().querySelectorAll('.fans')].find(
      (b) => b.querySelector('.ft')?.textContent === title
    );
    if (!button) throw new Error(`no answer ${title}: ${titles().join(', ')}`);
    /** @type {HTMLElement} */ (button).click();
    await settle();
  }

  function selected() {
    return [...tree().querySelectorAll('[aria-selected="true"] .tt')].map((n) => n.textContent);
  }

  test('the field sits above the tree in the tree pane, with the served words', async () => {
    await open();
    const pane = /** @type {HTMLElement} */ (mount.querySelector('.settings-tree-pane'));
    const field = /** @type {HTMLElement} */ (pane.querySelector('.settings-find'));
    expect(field).not.toBeNull();
    expect(field.compareDocumentPosition(tree()) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(input().placeholder).toBe('Find a channel, permission, helper, skill or heading');
    expect(input().getAttribute('aria-label')).toBe('Find in Settings');
    expect(answersEl().hidden).toBe(true);
    expect(tree().hidden).toBe(false);
  });

  test('while the field holds text its answers replace the tree, in the five groups', async () => {
    await open();
    await type('logbook');
    expect(tree().hidden).toBe(true);
    expect(answersEl().hidden).toBe(false);
    expect(heads()).toEqual(['Permissions', 'Helpers']);
    expect(titles()).toEqual(['Logbook: draft an entry', 'logbook-search']);
    await type('e');
    expect(heads()).toEqual([
      'Channels',
      'Permissions',
      'Helpers',
      'Skills',
      'Headings in the texts',
    ]);
  });

  test('a query with no answer prints the served line', async () => {
    await open();
    await type('qqq');
    expect(answersEl().textContent).toBe('Nothing matches.');
  });

  test('Channels lists the index, then the not-listed lookup for the same text, unknown name included', async () => {
    notListed = {
      available: true,
      rows: [{ name: 'SR:VAC:ION-PUMP:02:VOLTAGE:SP', description: 'Second pump', unknown: null }],
      unknown: { name: 'SR:VAC:ION', unknown: 'unknown channel', unit_unknown: 'unit unknown' },
    };
    await open();
    await type('SR:VAC:ION');
    expect(asked).toEqual(['SR:VAC:ION']);
    expect(heads()).toEqual(['Channels']);
    expect(titles()).toEqual([
      'SR:VAC:ION-PUMP:01:VOLTAGE:SP',
      'SR:VAC:ION-PUMP:02:VOLTAGE:SP',
      'SR:VAC:ION',
    ]);
    const details = [...answersEl().querySelectorAll('.fans .fd')].map((n) => [
      n.textContent,
      n.classList.contains('warn'),
    ]);
    expect(details).toEqual([
      ['Writes refused.', true],
      ['Second pump', false],
      ['unknown channel', true],
    ]);
  });

  test('a late lookup answer for an older text is dropped', async () => {
    await open();
    notListed = { rows: [], unknown: { name: 'SR:OLD', unknown: 'unknown channel' } };
    input().value = 'SR:OLD';
    input().dispatchEvent(new Event('input'));
    notListed = { rows: [], unknown: null };
    await type('hcm');
    expect(titles()).toEqual(['SR:MAG:HCM:05:CURRENT:SP']);
  });

  test('a heading answer selects the heading row; its kind and part reach the pane', async () => {
    await open();
    await type('read back');
    await pick('Read back');
    expect(input().value).toBe('');
    expect(tree().hidden).toBe(false);
    expect(selected()).toEqual(['Read back']);
    expect(drawn.at(-1)).toMatchObject({
      section: 'assistant',
      kind: 'instructions',
      part: 'safety',
      heading: 'Read back',
    });
  });

  test("a helper's heading selects its row under that helper", async () => {
    await open();
    await type('query');
    await pick('Query the log');
    expect(selected()).toEqual(['Query the log']);
    expect(drawn.at(-1)).toMatchObject({
      kind: 'helper',
      name: 'logbook-search',
      part: 'lb-intro',
      heading: 'Query the log',
    });
  });

  test("a channel answer opens Channel limits on the channel, the section's row selected", async () => {
    await open();
    await type('hcm');
    await pick('SR:MAG:HCM:05:CURRENT:SP');
    expect(selected()).toEqual(['Channel limits']);
    expect(drawn.at(-1)).toMatchObject({
      section: 'channel-limits',
      name: 'SR:MAG:HCM:05:CURRENT:SP',
    });
  });

  test('a channel answer opens its channel even while Channel limits is shown', async () => {
    await open({ section: 'channel-limits' });
    const before = drawn.length;
    await type('hcm');
    await pick('SR:MAG:HCM:05:CURRENT:SP');
    expect(drawn.length).toBe(before + 1);
    expect(drawn.at(-1)).toMatchObject({ name: 'SR:MAG:HCM:05:CURRENT:SP' });
  });

  test('a skill answer selects the skill row', async () => {
    await open();
    await type('session');
    await pick('session-report');
    expect(drawn.at(-1)).toMatchObject({
      section: 'assistant',
      kind: 'skill',
      name: 'session-report',
    });
  });

  test('clearing the field restores the tree and the selection it had', async () => {
    await open({ section: 'permissions' });
    expect(selected()).toEqual(['Permissions']);
    const shown = drawn.length;
    await type('logbook');
    expect(tree().hidden).toBe(true);
    await type('');
    expect(tree().hidden).toBe(false);
    expect(answersEl().hidden).toBe(true);
    expect(selected()).toEqual(['Permissions']);
    expect(drawn.length).toBe(shown);
  });

  test('Escape clears the field; Enter opens the first answer', async () => {
    await open();
    await type('logbook');
    input().dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
    await settle();
    expect(input().value).toBe('');
    expect(tree().hidden).toBe(false);
    await type('read back');
    input().dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
    await settle();
    expect(selected()).toEqual(['Read back']);
  });

  test('a "more" answer opens the section', async () => {
    await open();
    await type('sr');
    // Two index channels match; no "more" yet.
    expect(answersEl().querySelector('.more')).toBeNull();
    notListed = {
      rows: Array.from({ length: ANSWER_CAP }, (_, i) => ({
        name: `SR:N:${i}`,
        description: null,
      })),
      unknown: null,
    };
    await type('sr:');
    const more = /** @type {HTMLElement} */ (answersEl().querySelector('.fans.more'));
    expect(more.textContent).toBe('2 more in Channel limits');
    more.click();
    await settle();
    expect(selected()).toEqual(['Channel limits']);
    expect(drawn.at(-1)).toMatchObject({ section: 'channel-limits' });
    expect(drawn.at(-1)?.name).toBeUndefined();
  });

  test('reset empties the field and shows the tree again', async () => {
    const page = await open();
    await type('logbook');
    page.reset();
    await page.show();
    expect(input().value).toBe('');
    expect(answersEl().hidden).toBe(true);
    expect(tree().hidden).toBe(false);
  });
});
