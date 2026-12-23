// @ts-check
/**
 * Unit tests for the settings panel's tree (settings-page/tree.js) on the page
 * shell (settings-page/page.js):
 *   npx vitest run tests/interfaces/web_terminal/settings-page/tree.test.mjs
 *
 * The tree's rows and their order, the row rules (one name, at most one mark,
 * the folded row's dot, greyed runs, word counts on whole texts), the
 * conditional rows, the keyboard, every target form selecting its row, the
 * registered children and unsaved guards, and the marks read again after a
 * draft change and a refresh frame.
 */

import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

/** The page event stream's handlers, so a test can send a refresh frame. */
const streams = vi.hoisted(() => /** @type {Array<{ onMessage?: (data: any) => void }>} */ ([]));

vi.mock(
  '../../../../src/osprey/interfaces/web_terminal/static/js/api.js',
  async (importOriginal) => ({
    .../** @type {object} */ (await importOriginal()),
    createEventSource: (/** @type {string} */ _url, /** @type {any} */ handlers) => {
      streams.push(handlers);
      return { stop: () => {} };
    },
  })
);

import {
  createSettingsPage,
  registerSettingsDetail,
  registerSettingsGuard,
  registerSettingsTreeChildren,
  registerSettingsView,
} from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/page.js';
import {
  groupAnchor,
  textAnchor,
} from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/tree.js';
import {
  loadDraft,
  resetDraft,
} from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/draft.js';

const FRAME = {
  browse: 'Browse',
  path: { home: 'Settings: the overview', separator: '›' },
  close: 'Close settings',
  tree: 'Everything in Settings',
  fold: 'Fold',
  unfold: 'Unfold',
  change_below: 'Something below has a change',
  proposed_changes: 'Proposed changes',
  words_unit: 'w',
};

/**
 * @param {{ admin?: boolean, requests?: boolean, stage?: boolean }} [over]
 */
function overview(over = {}) {
  /** @type {any[]} */
  const rows = [
    { id: 'assistant', label: 'Assistant', instructions: 2, helpers: 2, skills: 1 },
    { id: 'channel-limits', label: 'Channel limits', count: 217, value: null },
    { id: 'permissions', label: 'Permissions', count: 14, value: null },
    { id: 'checks', label: 'Checks', limits: true, code_review: true, watchdog: true },
    { id: 'notes', label: 'Notes', count: 3, value: null },
  ];
  if (over.admin) {
    rows.push({
      id: 'incoming',
      label: 'Incoming change requests',
      count: 0,
      loosens: 0,
      accepted: 0,
    });
  }
  if (over.requests)
    rows.push({ id: 'requests', label: 'Your change requests', count: 1, counts: { sent: 1 } });
  return {
    admin: Boolean(over.admin),
    rows,
    frame: FRAME,
    ...(over.stage ? { changes: { can_stage: true, admin: false } } : {}),
    search: {
      channels: [],
      permissions: [],
      helpers: [],
      skills: [],
      copy: {
        label: 'Settings',
        search_placeholder: 'Find',
        nothing_matches: 'Nothing matches.',
        more_in: 'more in',
      },
    },
  };
}

/** @param {{ safetyChange?: boolean, guidelinesMark?: boolean }} [over] */
function assistant(over = {}) {
  const guidelinesMark = over.guidelinesMark ?? true;
  return {
    tabs: {
      instructions: { label: 'Instructions' },
      helpers: { label: 'Helpers' },
      skills: { label: 'Skills' },
    },
    instructions: {
      groups: {
        everyone: { label: 'The assistant and every helper read' },
        main: { label: 'The assistant and the built-in general-purpose helper read' },
      },
    },
    captions: { not_here: 'not here for this login, because' },
    texts: [
      {
        kind: 'instructions',
        name: 'Instructions',
        words: 3541,
        parts: [
          {
            name: 'safety',
            title: null,
            shown: 'text',
            group: 'everyone',
            mark: { kind: 'safety', word: 'safety' },
            change: over.safetyChange ? 'waiting' : null,
            outline: [
              { level: 1, heading: 'Safety' },
              { level: 2, heading: 'Read back' },
            ],
          },
          {
            name: 'roles',
            shown: 'gap',
            group: 'everyone',
            outline: [],
            mark: null,
            change: null,
            gap: { label: 'Other login roles', count: 3, reasons: ['the login has another role'] },
          },
          {
            name: 'timezone',
            title: 'Time zone',
            shown: 'text',
            group: 'main',
            mark: null,
            change: null,
            outline: [],
          },
        ],
      },
      {
        kind: 'helper',
        name: 'channel-finder',
        words: 3465,
        parts: [
          {
            name: 'cf-intro',
            title: null,
            shown: 'text',
            mark: null,
            change: null,
            outline: [
              { level: 1, heading: 'Channel Finder Agent' },
              { level: 2, heading: 'Search Strategy' },
              { level: 3, heading: 'The Graph at Hand' },
              { level: 1, heading: 'Terminology' },
            ],
          },
          {
            name: 'cf-db',
            shown: 'gap',
            outline: [],
            mark: null,
            change: null,
            gap: {
              label: 'Other database kinds',
              count: 10,
              reasons: ['the channel database is another kind', 'no database'],
            },
          },
          {
            name: 'cf-guidelines',
            title: 'Channel finder guidelines',
            shown: 'text',
            mark: guidelinesMark ? { kind: 'waiting', word: 'proposed' } : null,
            change: guidelinesMark ? 'waiting' : null,
            outline: [{ level: 1, heading: 'Important Guidelines' }],
          },
        ],
      },
      {
        kind: 'helper',
        name: 'data-visualizer',
        words: 1505,
        parts: [
          {
            name: 'dv',
            title: null,
            shown: 'text',
            mark: null,
            change: null,
            outline: [{ level: 1, heading: 'Data Visualizer' }],
          },
        ],
      },
      {
        kind: 'skill',
        name: 'setup-mode',
        words: 1700,
        parts: [
          {
            name: 'setup',
            title: null,
            shown: 'text',
            mark: null,
            change: null,
            outline: [{ level: 1, heading: 'Setup' }],
          },
        ],
      },
    ],
  };
}

/** @type {HTMLElement} */
let mount;
/** Every context a detail renderer was called with. */
/** @type {Array<{ section: string, [key: string]: any }>} */
let drawn;
/** @type {Array<() => void>} */
let cleanups;

/** @param {HTMLElement} body @param {any} context */
function recordDetail(body, context) {
  drawn.push(context);
  body.append(document.createTextNode(`detail ${context.section}`));
}

beforeEach(() => {
  document.body.innerHTML = '<div id="settings-page"></div>';
  mount = /** @type {HTMLElement} */ (document.getElementById('settings-page'));
  drawn = [];
  cleanups = [];
  streams.length = 0;
  resetDraft();
  for (const section of ['assistant', 'channel-limits', 'checks', 'notes'])
    registerSettingsDetail(section, recordDetail);
  registerSettingsView('tray', (body, context) => {
    drawn.push({ section: context.view });
  });
});

afterEach(() => {
  for (const clean of cleanups) clean();
  resetDraft();
});

/**
 * @param {any} [data]
 * @param {() => Promise<any>} [loadAssistant]
 */
async function open(data = overview(), loadAssistant = async () => assistant(), target = null) {
  const page = createSettingsPage(mount, {
    load: () => Promise.resolve(data),
    loadAssistant,
  });
  await page.show(target);
  return page;
}

/** The tree's rows shown, as elements. */
function rows() {
  return /** @type {HTMLElement[]} */ ([
    ...mount.querySelectorAll('[role="tree"] [role="treeitem"]'),
  ]);
}

/** @param {string} label */
function row(label) {
  const found = rows().find((r) => r.querySelector('.tt')?.textContent === label);
  if (!found) throw new Error(`no row ${label}: ${labels().join(', ')}`);
  return found;
}

function labels() {
  return rows().map((r) => r.querySelector('.tt')?.textContent);
}

/** @param {number} level */
function labelsAt(level) {
  return rows()
    .filter((r) => r.getAttribute('aria-level') === String(level))
    .map((r) => r.querySelector('.tt')?.textContent);
}

function selected() {
  return rows()
    .filter((r) => r.getAttribute('aria-selected') === 'true')
    .map((r) => r.querySelector('.tt')?.textContent);
}

/** @param {string} label */
function unfold(label) {
  /** @type {HTMLElement} */ (row(label).querySelector('.dis')).click();
}

/** @param {string} label */
async function choose(label) {
  row(label).click();
  await settle();
}

async function settle() {
  for (let i = 0; i < 5; i++) await Promise.resolve();
  await new Promise((r) => setTimeout(r, 0));
}

/** @param {string} key @param {HTMLElement} [at] */
function press(key, at) {
  const target = at ?? /** @type {HTMLElement} */ (document.activeElement);
  target.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true }));
}

describe('structure', () => {
  test('the top level is the first screen rows in order; Assistant opens to its three', async () => {
    await open();
    expect(mount.querySelector('[role="tree"]')?.getAttribute('aria-label')).toBe(
      'Everything in Settings'
    );
    expect(labelsAt(1)).toEqual(['Assistant', 'Channel limits', 'Permissions', 'Checks', 'Notes']);
    expect(labelsAt(2)).toEqual(['Instructions', 'Helpers', 'Skills']);
    expect(row('Assistant').getAttribute('aria-expanded')).toBe('true');
    expect(row('Helpers').getAttribute('aria-expanded')).toBe('false');
    expect(mount.querySelector('.tsep')).toBeNull();
  });

  test('each text opens to its parts; a part row covers its other headings', async () => {
    await open();
    unfold('Helpers');
    expect(labelsAt(3)).toEqual(['channel-finder', 'data-visualizer']);
    unfold('channel-finder');
    // The opening heading is the part's row; a plain title stands where it has none.
    expect(labelsAt(4)).toEqual([
      'Channel Finder Agent',
      'Other database kinds',
      'Channel finder guidelines',
    ]);
    unfold('Channel Finder Agent');
    // Terminology sits at the part's opening level, but the part wins: it nests under it.
    expect(labelsAt(5)).toEqual(['Search Strategy', 'Terminology']);
    unfold('Search Strategy');
    expect(labelsAt(6)).toEqual(['The Graph at Hand']);
  });

  test('the Instructions group rows follow the served groups, the parts in reading order', async () => {
    const data = /** @type {any} */ (assistant());
    const parts = data.texts[0].parts;
    // Reading order starts with a part only the assistant reads.
    const late = { ...parts[2], name: 'late-main', title: 'Late main rule' };
    data.texts[0].parts = [parts[2], parts[0], parts[1], late];
    await open(overview(), async () => data);
    unfold('Instructions');
    expect(labelsAt(3)).toEqual([
      'The assistant and every helper read',
      'The assistant and the built-in general-purpose helper read',
    ]);
    unfold('The assistant and every helper read');
    expect(labelsAt(4)).toEqual(['Safety', 'Other login roles']);
    unfold('The assistant and every helper read');
    unfold('The assistant and the built-in general-purpose helper read');
    expect(labelsAt(4)).toEqual(['Time zone', 'Late main rule']);
  });

  test('a group with no part in the text draws no row', async () => {
    const data = /** @type {any} */ (assistant());
    data.texts[0].parts = data.texts[0].parts.filter((/** @type {any} */ p) => p.group === 'main');
    await open(overview(), async () => data);
    unfold('Instructions');
    expect(labelsAt(3)).toEqual(['The assistant and the built-in general-purpose helper read']);
  });

  test('aria levels, set sizes and positions describe the flat rows', async () => {
    await open();
    const helpers = row('Helpers');
    expect(helpers.getAttribute('aria-level')).toBe('2');
    expect(helpers.getAttribute('aria-setsize')).toBe('3');
    expect(helpers.getAttribute('aria-posinset')).toBe('2');
  });

  test('without an assistant payload the sections still show', async () => {
    await open(overview(), () => Promise.reject(new Error('down')));
    expect(labelsAt(1)).toEqual(['Assistant', 'Channel limits', 'Permissions', 'Checks', 'Notes']);
    expect(labelsAt(2)).toEqual([]);
  });
});

describe('row rules', () => {
  test('a word count sits only on a whole text; Helpers and Skills count their texts', async () => {
    await open();
    unfold('Helpers');
    unfold('channel-finder');
    const count = (/** @type {string} */ label) => row(label).querySelector('.cnt')?.textContent;
    expect(count('Instructions')).toBe('3,541 w');
    expect(count('channel-finder')).toBe('3,465 w');
    expect(count('Helpers')).toBe('2');
    expect(count('Skills')).toBe('1');
    expect(count('Channel Finder Agent')).toBeUndefined();
    expect(count('Channel limits')).toBe('217');
  });

  test('a word count carries the served unit; without one it is the bare number', async () => {
    const data = overview();
    data.frame = { ...FRAME, words_unit: 'words' };
    await open(data);
    expect(row('Instructions').querySelector('.cnt')?.textContent).toBe('3,541 words');
    mount.innerHTML = '';
    const bare = /** @type {any} */ (overview());
    bare.frame = { ...FRAME, words_unit: undefined };
    await open(bare);
    expect(row('Instructions').querySelector('.cnt')?.textContent).toBe('3,541');
  });

  test('a row carries at most one mark, the served one, only on its part row', async () => {
    await open();
    unfold('Helpers');
    unfold('channel-finder');
    const guidelines = row('Channel finder guidelines');
    expect([...guidelines.querySelectorAll('.mk, .cnt')].map((n) => n.textContent)).toEqual([
      'proposed',
    ]);
    unfold('Channel finder guidelines');
    expect(row('Important Guidelines').querySelector('.mk')).toBeNull();
  });

  test('one name per line with the whole name as its tooltip', async () => {
    await open();
    for (const r of rows()) {
      const name = /** @type {HTMLElement} */ (r.querySelector('.tt'));
      expect(r.querySelectorAll('.tt')).toHaveLength(1);
      expect(name.title).toBe(name.textContent);
    }
  });

  test('a folded row shows one dot when a part below carries a change', async () => {
    await open();
    // channel-finder's guidelines wait; Helpers is folded with it below.
    const dot = row('Helpers').querySelector('.mk.dot');
    expect(dot).not.toBeNull();
    expect(/** @type {HTMLElement} */ (dot).title).toBe('Something below has a change');
    expect(row('Helpers').querySelector('.cnt')).toBeNull();
    // A safety mark alone is no change: the folded Instructions show its count.
    expect(row('Instructions').querySelector('.mk.dot')).toBeNull();
    // Unfolded, the dot goes; the row shows its count.
    unfold('Helpers');
    expect(row('Helpers').querySelector('.mk.dot')).toBeNull();
    expect(row('channel-finder').querySelector('.mk.dot')).not.toBeNull();
  });

  test('a safety part with a change counts for the dot too', async () => {
    await open(overview(), async () => assistant({ safetyChange: true }));
    expect(row('Instructions').querySelector('.mk.dot')).not.toBeNull();
  });

  test('a run not here is one greyed row with its served label, count and reasons', async () => {
    await open();
    unfold('Helpers');
    unfold('channel-finder');
    const gap = row('Other database kinds');
    expect(gap.classList.contains('absent')).toBe(true);
    expect(gap.querySelector('.cnt')?.textContent).toBe('10');
    expect(/** @type {HTMLElement} */ (gap.querySelector('.tt')).title).toBe(
      'Other database kinds: not here for this login, because the channel database is another kind; no database'
    );
  });

  test('a skill the build leaves out is a greyed row under Skills, its reason in the tooltip, never counted', async () => {
    const served = /** @type {any} */ (assistant());
    served.skills_left_out = [
      {
        name: 'logbook-deep-research',
        gap: {
          label: 'logbook-deep-research',
          count: 1,
          reasons: ['this build does not include it'],
          line: 'logbook-deep-research: not here for this login.',
        },
      },
    ];
    await open(overview(), async () => served);
    unfold('Skills');
    expect(labelsAt(3)).toContain('logbook-deep-research');
    const left = row('logbook-deep-research');
    expect(left.classList.contains('absent')).toBe(true);
    expect(left.querySelector('.cnt, .mk')).toBeNull();
    expect(/** @type {HTMLElement} */ (left.querySelector('.tt')).title).toBe(
      'logbook-deep-research: not here for this login, because this build does not include it'
    );
    // Skills counts the one text the render holds, not the greyed row.
    expect(row('Skills').querySelector('.cnt')?.textContent).toBe('1');
    // Skills shows even when every skill the record names is left out.
    served.texts = served.texts.filter((/** @type {any} */ t) => t.kind !== 'skill');
    mount.innerHTML = '';
    await open(overview(), async () => served);
    expect(row('Skills').querySelector('.cnt')).toBeNull();
    unfold('Skills');
    expect(row('logbook-deep-research').classList.contains('absent')).toBe(true);
  });

  test('a heading with inline code draws it as code, never with backticks', async () => {
    const served = /** @type {any} */ (assistant());
    served.texts[1].parts[0].outline[1].heading = 'Search with `find_channels`';
    await open(overview(), async () => served);
    unfold('Helpers');
    unfold('channel-finder');
    unfold('Channel Finder Agent');
    const heading = row('Search with find_channels');
    expect(heading.textContent).not.toContain('`');
    expect(heading.querySelector('.tt code.ic')?.textContent).toBe('find_channels');
    expect(/** @type {HTMLElement} */ (heading.querySelector('.tt')).title).toBe(
      'Search with find_channels'
    );
    for (const r of rows()) expect(r.textContent).not.toContain('`');
  });
});

describe('conditional rows', () => {
  test('your change requests show below a rule only while the login has any', async () => {
    await open(overview());
    expect(labels()).not.toContain('Your change requests');
    mount.innerHTML = '';
    await open(overview({ requests: true }));
    expect(labelsAt(1).at(-1)).toBe('Your change requests');
    expect(mount.querySelector('.tsep')).not.toBeNull();
  });

  test('incoming is there for the admin, after the sections', async () => {
    await open(overview({ admin: true }));
    expect(labelsAt(1)).toEqual([
      'Assistant',
      'Channel limits',
      'Permissions',
      'Checks',
      'Notes',
      'Incoming change requests',
    ]);
  });

  test('proposed changes is the last row while the tray holds a line', async () => {
    let lines = /** @type {any[]} */ ([]);
    vi.stubGlobal(
      'fetch',
      vi.fn(async (/** @type {string} */ url) => {
        if (url.endsWith('/api/settings-changes/draft'))
          return new Response(JSON.stringify({ lines }), { status: 200 });
        return new Response('{}', { status: 404 });
      })
    );
    await open(overview({ stage: true, requests: true }));
    await settle();
    expect(labels()).not.toContain('Proposed changes');
    lines = [{ id: 'l1', handle: 'limits:A', old: 1, new: 2 }];
    await loadDraft();
    await settle();
    expect(labelsAt(1).slice(-2)).toEqual(['Your change requests', 'Proposed changes']);
    expect(row('Proposed changes').querySelector('.cnt')?.textContent).toBe('1');
    await choose('Proposed changes');
    expect(drawn.at(-1)?.section).toBe('tray');
  });
});

describe('the keyboard', () => {
  test('one row takes the tab stop; the arrows, Home and End move and fold', async () => {
    await open();
    const stops = () => rows().filter((r) => r.tabIndex === 0);
    expect(stops()).toHaveLength(1);
    stops()[0].focus();
    expect(document.activeElement).toBe(row('Assistant'));
    press('ArrowDown');
    expect(document.activeElement).toBe(row('Instructions'));
    press('ArrowDown');
    press('ArrowDown');
    expect(document.activeElement).toBe(row('Skills'));
    // Right unfolds a folded row, then moves into it.
    press('ArrowRight');
    expect(row('Skills').getAttribute('aria-expanded')).toBe('true');
    expect(document.activeElement).toBe(row('Skills'));
    press('ArrowRight');
    expect(document.activeElement).toBe(row('setup-mode'));
    // Left on a row without open children goes to its parent, then folds it.
    press('ArrowLeft');
    expect(document.activeElement).toBe(row('Skills'));
    press('ArrowLeft');
    expect(row('Skills').getAttribute('aria-expanded')).toBe('false');
    press('End');
    expect(document.activeElement).toBe(row('Notes'));
    press('Home');
    expect(document.activeElement).toBe(row('Assistant'));
    press('ArrowUp');
    expect(document.activeElement).toBe(row('Assistant'));
    expect(stops()).toHaveLength(1);
  });

  test('Enter and Space select the focused row', async () => {
    await open();
    row('Assistant').focus();
    press('End');
    press('Enter');
    await settle();
    expect(drawn.at(-1)).toMatchObject({ section: 'notes' });
    expect(selected()).toEqual(['Notes']);
    press('ArrowUp');
    press(' ');
    await settle();
    expect(drawn.at(-1)).toMatchObject({ section: 'checks' });
    expect(document.activeElement).toBe(row('Checks'));
  });
});

describe('opening: every target form selects and reveals its row', () => {
  test('no target is the overview, with nothing selected', async () => {
    await open();
    expect(selected()).toEqual([]);
    expect(mount.querySelector('.settings-overview')).not.toBeNull();
  });

  test('a section selects its row', async () => {
    await open(overview(), undefined, /** @type {any} */ ({ section: 'channel-limits' }));
    expect(selected()).toEqual(['Channel limits']);
  });

  test('a helper by name and kind selects its text row, its ancestors unfolded', async () => {
    await open(
      overview(),
      undefined,
      /** @type {any} */ ({
        section: 'assistant',
        name: 'channel-finder',
        kind: 'helper',
      })
    );
    expect(selected()).toEqual(['channel-finder']);
    expect(row('Helpers').getAttribute('aria-expanded')).toBe('true');
    expect(drawn.at(-1)).toMatchObject({
      section: 'assistant',
      name: 'channel-finder',
      kind: 'helper',
    });
  });

  test('a kind and a part select the part row', async () => {
    await open(
      overview(),
      undefined,
      /** @type {any} */ ({
        section: 'assistant',
        kind: 'helper',
        part: 'cf-guidelines',
      })
    );
    expect(selected()).toEqual(['Channel finder guidelines']);
    expect(row('channel-finder').getAttribute('aria-expanded')).toBe('true');
  });

  test('a kind, a part and a heading select the heading row, every row above it unfolded', async () => {
    await open(
      overview(),
      undefined,
      /** @type {any} */ ({
        section: 'assistant',
        kind: 'helper',
        part: 'cf-intro',
        heading: 'The Graph at Hand',
      })
    );
    expect(selected()).toEqual(['The Graph at Hand']);
    expect(row('Search Strategy').getAttribute('aria-expanded')).toBe('true');
    expect(drawn.at(-1)).toMatchObject({ part: 'cf-intro', heading: 'The Graph at Hand' });
  });

  test('an Instructions part selects its row under its group', async () => {
    await open(
      overview(),
      undefined,
      /** @type {any} */ ({
        section: 'assistant',
        kind: 'instructions',
        part: 'timezone',
      })
    );
    expect(selected()).toEqual(['Time zone']);
  });

  test('a kind alone selects Instructions, Helpers or Skills', async () => {
    const page = await open(
      overview(),
      undefined,
      /** @type {any} */ ({
        section: 'assistant',
        kind: 'instructions',
      })
    );
    expect(selected()).toEqual(['Instructions']);
    await page.show({ section: 'assistant', kind: 'skill' });
    expect(selected()).toEqual(['Skills']);
  });

  test('an unknown heading falls back to its part; an unknown part to its text', async () => {
    const page = await open(
      overview(),
      undefined,
      /** @type {any} */ ({
        section: 'assistant',
        kind: 'helper',
        part: 'cf-intro',
        heading: 'Nowhere',
      })
    );
    expect(selected()).toEqual(['Channel Finder Agent']);
    await page.show({
      section: 'assistant',
      kind: 'helper',
      name: 'data-visualizer',
      part: 'gone',
    });
    expect(selected()).toEqual(['data-visualizer']);
  });

  test('the header path follows the selected row', async () => {
    document.body.innerHTML =
      '<div class="drawer-header"><span class="settings-home">Settings</span></div><div id="settings-page"></div>';
    mount = /** @type {HTMLElement} */ (document.getElementById('settings-page'));
    const page = createSettingsPage(mount, {
      load: () => Promise.resolve(/** @type {any} */ (overview())),
      loadAssistant: async () => assistant(),
      header: /** @type {HTMLElement} */ (document.querySelector('.drawer-header')),
    });
    await page.show({ section: 'assistant', kind: 'helper', part: 'cf-guidelines' });
    const steps = [...document.querySelectorAll('.settings-header-path .step')].map(
      (s) => s.textContent
    );
    expect(steps).toEqual(['Assistant', 'Helpers', 'channel-finder', 'Channel finder guidelines']);
  });

  test('choosing a row in the tree shows it and selects it', async () => {
    await open();
    await choose('Checks');
    expect(drawn.at(-1)).toMatchObject({ section: 'checks' });
    expect(selected()).toEqual(['Checks']);
    unfold('Helpers');
    await choose('data-visualizer');
    expect(drawn.at(-1)).toMatchObject({
      section: 'assistant',
      kind: 'helper',
      name: 'data-visualizer',
    });
    // A whole text unfolds as it opens.
    expect(row('data-visualizer').getAttribute('aria-expanded')).toBe('true');
  });
});

describe('registries: tree children, anchors and the unsaved guard', () => {
  /** Draws the permissions screen with one anchor per group. */
  function permissionsScreen() {
    registerSettingsDetail('permissions', (body, context) => {
      drawn.push(context);
      for (const name of ['reading', 'logbook']) {
        const group = document.createElement('section');
        group.dataset.toc = name;
        body.append(group);
      }
    });
    registerSettingsTreeChildren('permissions', () => [
      { name: 'reading', label: 'Reading' },
      { name: 'logbook', label: 'Logbook' },
    ]);
  }

  /** @param {string} anchor */
  function anchorEl(anchor) {
    return /** @type {HTMLElement} */ (
      [...mount.querySelectorAll('[data-toc]')].find(
        (a) => /** @type {HTMLElement} */ (a).dataset.toc === anchor
      )
    );
  }

  test('a section lists its children; one chosen from elsewhere opens the section there', async () => {
    permissionsScreen();
    const scrolled = vi.spyOn(HTMLElement.prototype, 'scrollIntoView');
    cleanups.push(() => scrolled.mockRestore());
    await open();
    unfold('Permissions');
    expect(labelsAt(2).slice(-2)).toEqual(['Reading', 'Logbook']);
    await choose('Logbook');
    expect(drawn.at(-1)).toMatchObject({ section: 'permissions', name: 'logbook' });
    expect(scrolled.mock.contexts).toContain(anchorEl('logbook'));
    expect(selected()).toEqual(['Logbook']);
  });

  test('a group child nests its entries, counts them, and each opens its own screen', async () => {
    registerSettingsTreeChildren('checks', () => [
      { name: 'limits', label: 'Limits' },
      {
        name: 'watchdog',
        label: 'Watchdogs',
        kids: [
          { name: 'pace', label: 'Pace', kind: 'watchdog' },
          { name: 'guard-circumvention', label: 'Guard circumvention', kind: 'watchdog' },
        ],
      },
    ]);
    cleanups.push(() => registerSettingsTreeChildren('checks', () => []));
    await open();
    unfold('Checks');
    expect(row('Watchdogs').querySelector('.cnt')?.textContent).toBe('2');
    unfold('Watchdogs');
    expect(labelsAt(3)).toEqual(['Pace', 'Guard circumvention']);
    await choose('Guard circumvention');
    expect(drawn.at(-1)).toMatchObject({
      section: 'checks',
      kind: 'watchdog',
      name: 'guard-circumvention',
    });
    expect(selected()).toEqual(['Guard circumvention']);
  });

  test('a child of the screen shown only scrolls, and asks no guard', async () => {
    permissionsScreen();
    const scrolled = vi.spyOn(HTMLElement.prototype, 'scrollIntoView');
    cleanups.push(() => scrolled.mockRestore());
    const guard = vi.fn(() => false);
    cleanups.push(registerSettingsGuard(guard));
    await open(overview(), undefined, /** @type {any} */ ({ section: 'permissions' }));
    const renders = drawn.length;
    unfold('Permissions');
    await choose('Reading');
    expect(drawn.length).toBe(renders);
    expect(guard).not.toHaveBeenCalled();
    expect(scrolled.mock.contexts).toContain(anchorEl('reading'));
    expect(selected()).toEqual(['Reading']);
  });

  test('a replace asks every guard; one refusal keeps the pane', async () => {
    let fine = false;
    const guard = vi.fn(async () => fine);
    cleanups.push(registerSettingsGuard(guard));
    const page = await open(overview(), undefined, /** @type {any} */ ({ section: 'notes' }));
    expect(guard).not.toHaveBeenCalled(); // the first show replaces nothing
    await choose('Checks');
    expect(guard).toHaveBeenCalledTimes(1);
    expect(mount.querySelector('.settings-detail')?.getAttribute('data-section')).toBe('notes');
    expect(selected()).toEqual(['Notes']);
    fine = true;
    await choose('Checks');
    expect(mount.querySelector('.settings-detail')?.getAttribute('data-section')).toBe('checks');
    // Back to the overview is a replace too.
    fine = false;
    await page.show();
    expect(mount.querySelector('.settings-detail')?.getAttribute('data-section')).toBe('checks');
  });

  test('a removed guard is no longer asked', async () => {
    const guard = vi.fn(() => false);
    const remove = registerSettingsGuard(guard);
    remove();
    await open(overview(), undefined, /** @type {any} */ ({ section: 'notes' }));
    await choose('Checks');
    expect(guard).not.toHaveBeenCalled();
    expect(drawn.at(-1)).toMatchObject({ section: 'checks' });
  });

  test('a text part or heading on the text shown only scrolls to its anchor', async () => {
    registerSettingsDetail('assistant', (body, context) => {
      drawn.push(context);
      for (const [part, heading] of [
        ['cf-intro', undefined],
        ['cf-intro', 'Search Strategy'],
        ['cf-guidelines', undefined],
      ]) {
        const a = document.createElement('h2');
        a.dataset.toc = textAnchor(/** @type {string} */ (part), heading);
        body.append(a);
      }
    });
    cleanups.push(() => registerSettingsDetail('assistant', recordDetail));
    const scrolled = vi.spyOn(HTMLElement.prototype, 'scrollIntoView');
    cleanups.push(() => scrolled.mockRestore());
    const page = await open(
      overview(),
      undefined,
      /** @type {any} */ ({
        section: 'assistant',
        kind: 'helper',
        name: 'channel-finder',
      })
    );
    const renders = drawn.length;
    unfold('Channel Finder Agent');
    await choose('Search Strategy');
    expect(drawn.length).toBe(renders);
    expect(scrolled.mock.contexts).toContain(anchorEl(textAnchor('cf-intro', 'Search Strategy')));
    await page.show({ section: 'assistant', kind: 'helper', part: 'cf-guidelines' });
    expect(drawn.length).toBe(renders);
    expect(selected()).toEqual(['Channel finder guidelines']);
    // Another text replaces the pane.
    await choose('data-visualizer');
    expect(drawn.length).toBe(renders + 1);
  });

  test('an anchor the pane draws later is scrolled to once it is there', async () => {
    registerSettingsDetail('assistant', (body, context) => {
      drawn.push(context);
      setTimeout(() => {
        const a = document.createElement('h2');
        a.dataset.toc = textAnchor('cf-guidelines');
        body.append(a);
      }, 0);
    });
    cleanups.push(() => registerSettingsDetail('assistant', recordDetail));
    const scrolled = vi.spyOn(HTMLElement.prototype, 'scrollIntoView');
    cleanups.push(() => scrolled.mockRestore());
    await open(
      overview(),
      undefined,
      /** @type {any} */ ({
        section: 'assistant',
        kind: 'helper',
        part: 'cf-guidelines',
      })
    );
    await settle();
    expect(scrolled.mock.contexts).toContain(anchorEl(textAnchor('cf-guidelines')));
  });

  test('scrolling the pane moves the highlight to the anchor being read', async () => {
    registerSettingsDetail('assistant', (body, context) => {
      drawn.push(context);
      const tops = {
        [groupAnchor('everyone')]: 0,
        [textAnchor('safety')]: 5,
        [textAnchor('timezone')]: 900,
      };
      for (const [anchor, top] of Object.entries(tops)) {
        const a = document.createElement('h2');
        a.dataset.toc = anchor;
        a.getBoundingClientRect = () => /** @type {DOMRect} */ ({ top, height: 20 });
        body.append(a);
      }
    });
    cleanups.push(() => registerSettingsDetail('assistant', recordDetail));
    await open(
      overview(),
      undefined,
      /** @type {any} */ ({ section: 'assistant', kind: 'instructions' })
    );
    // Opening a whole text unfolds it to its parts.
    unfold('The assistant and every helper read');
    const pane = /** @type {HTMLElement} */ (mount.querySelector('.settings-pane'));
    pane.dispatchEvent(new Event('scroll'));
    expect(selected()).toEqual(['Safety']);
  });

  test('a jump keeps its row highlighted while it is in view, until the reader scrolls', async () => {
    registerSettingsDetail('assistant', (body, context) => {
      drawn.push(context);
      const tops = {
        [groupAnchor('everyone')]: 0,
        [textAnchor('safety')]: 5,
        [textAnchor('timezone')]: 300,
      };
      for (const [anchor, top] of Object.entries(tops)) {
        const a = document.createElement('h2');
        a.dataset.toc = anchor;
        a.getBoundingClientRect = () =>
          /** @type {DOMRect} */ ({ top, bottom: top + 20, height: 20 });
        body.append(a);
      }
    });
    cleanups.push(() => registerSettingsDetail('assistant', recordDetail));
    // The last part sits low in a pane that cannot scroll it to the top.
    await open(
      overview(),
      undefined,
      /** @type {any} */ ({ section: 'assistant', kind: 'instructions', part: 'timezone' })
    );
    await settle();
    const pane = /** @type {HTMLElement} */ (mount.querySelector('.settings-pane'));
    pane.getBoundingClientRect = () => /** @type {DOMRect} */ ({ top: 0, bottom: 600 });
    pane.dispatchEvent(new Event('scroll'));
    expect(selected()).toEqual(['Time zone']);
    unfold('The assistant and every helper read');
    pane.dispatchEvent(new Event('wheel'));
    pane.dispatchEvent(new Event('scroll'));
    expect(selected()).toEqual(['Safety']);
  });
});

describe('marks are read again, never computed', () => {
  test('a draft change and a refresh frame re-read the assistant payload', async () => {
    let served = assistant({ guidelinesMark: false });
    const loadAssistant = vi.fn(async () => served);
    vi.stubGlobal(
      'fetch',
      vi.fn(async (/** @type {string} */ url) => {
        if (url.endsWith('/api/settings-changes/draft'))
          return new Response(JSON.stringify({ lines: [] }), { status: 200 });
        return new Response('{}', { status: 404 });
      })
    );
    await open(overview({ stage: true }), loadAssistant);
    await settle();
    unfold('Helpers');
    unfold('channel-finder');
    expect(row('Channel finder guidelines').querySelector('.mk')).toBeNull();
    const reads = loadAssistant.mock.calls.length;

    served = assistant();
    await loadDraft();
    await settle();
    expect(loadAssistant.mock.calls.length).toBeGreaterThan(reads);
    expect(row('Channel finder guidelines').querySelector('.mk')?.textContent).toBe('proposed');

    served = assistant({ guidelinesMark: false });
    const before = loadAssistant.mock.calls.length;
    expect(streams.length).toBeGreaterThan(0);
    streams[0].onMessage?.({ type: 'settings_changes' });
    await settle();
    expect(loadAssistant.mock.calls.length).toBeGreaterThan(before);
    expect(row('Channel finder guidelines').querySelector('.mk')).toBeNull();
    // The rows stay unfolded across the re-read.
    expect(row('channel-finder').getAttribute('aria-expanded')).toBe('true');
  });
});

/* ---- The sketch's type, row height and colours (q-0003 ruling 2 item 5) ---- */

const STATIC = '../../../../src/osprey/interfaces/';

/** @param {string} file */
function sheet(file) {
  const here = path.dirname(fileURLToPath(import.meta.url));
  return readFileSync(path.resolve(here, STATIC + file), 'utf8');
}

/** The design tokens of the dark theme, the first block of tokens.css. */
const TOKENS = (() => {
  const css = sheet('design_system/static/css/tokens.css');
  const first = css.slice(css.indexOf('{') + 1, css.indexOf('}'));
  return Object.fromEntries(
    [...first.matchAll(/(--[\w-]+):\s*([^;]+);/g)].map((m) => [m[1], m[2].trim()])
  );
})();

/**
 * One rule's declarations, by its exact selector, tokens resolved.
 * @param {string} css @param {string} selector
 * @returns {Record<string, string>}
 */
function rule(css, selector) {
  const bare = css.replace(/\/\*[\s\S]*?\*\//g, '');
  for (const m of bare.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    const selectors = m[1].split(',').map((x) => x.trim().replace(/\s+/g, ' '));
    if (!selectors.includes(selector)) continue;
    return Object.fromEntries(
      [...m[2].matchAll(/([\w-]+)\s*:\s*([^;]+);/g)].map((d) => [
        d[1],
        d[2].trim().replace(/var\((--[\w-]+)\)/g, (_, t) => TOKENS[t] ?? t),
      ])
    );
  }
  throw new Error(`no rule ${selector}`);
}

const px = (/** @type {string} */ v) => Number.parseFloat(v);

describe('the tree and its search look as the sketch draws them', () => {
  const tree = sheet('web_terminal/static/css/settings-tree.css');
  const search = sheet('web_terminal/static/css/settings-search.css');
  const T = '#settings-drawer .settings-tree';
  const F = '#settings-drawer .settings-find';
  const A = '#settings-drawer .settings-find-answers';

  test('names are about 13 px, larger than the counts and marks beside them', () => {
    const name = px(rule(tree, `${T} .tr`)['font-size']);
    expect(name).toBe(13);
    expect(px(rule(tree, `${T} .cnt`)['font-size'])).toBeLessThan(name);
    expect(px(rule(tree, `${T} .mk`)['font-size'])).toBeLessThan(name);
    expect(rule(tree, `${T} .tr.top`)['font-weight']).toBe('600');
  });

  test("a row is the sketch's height: about 25 px, the disclosure 18 by 22", () => {
    expect(rule(tree, `${T} .tr`)['min-height']).toBe('25px');
    expect(rule(tree, `${T} .tr`)['line-height']).toBe('1.4');
    expect(rule(tree, `${T} .dis`)).toMatchObject({ width: '18px', height: '22px' });
    expect(rule(tree, `${T} .tt`).padding).toBe('3px 6px');
    // The indent: 2 px, then 14 px a level.
    expect(rule(tree, `${T} .tr`).padding).toBe('0 6px 0 calc(2px + var(--depth, 0) * 14px)');
  });

  test("the selection, the dot and the greyed run take the sketch's colours", () => {
    const on = rule(tree, `${T} .tr[aria-selected='true']`);
    expect(on.background).toBe(TOKENS['--accent-tint-30']);
    expect(on['box-shadow']).toBe(`inset 2px 0 0 ${TOKENS['--color-accent']}`);
    expect(rule(tree, `${T} .mk.dot`).background).toBe(TOKENS['--color-warning']);
    expect(rule(tree, `${T} .tr.absent`).opacity).toBe('0.55');
    expect(rule(tree, `${T} .tr.absent .tt`).color).toBe(TOKENS['--text-secondary']);
    expect(rule(tree, `${T} .tsep`).margin).toBe('6px 10px');
  });

  test('inline code in a name or an answer reads as code', () => {
    expect(rule(tree, `${T} .tt .ic`)['font-family']).toBe(TOKENS['--font-mono']);
    expect(rule(search, `${A} .ft .ic`)['font-family']).toBe(TOKENS['--font-mono']);
  });

  test("the search field writes at the names' size; answers one step below, details at the caption size", () => {
    expect(rule(search, `${F}`).padding).toBe('8px 8px 6px');
    expect(rule(search, `${F}`)['border-bottom']).toBeUndefined();
    expect(px(rule(search, `${F} .osprey-search input`)['font-size'])).toBe(13);
    const answer = rule(search, `${A} .fans`);
    expect(answer.padding).toBe('4px 10px');
    expect(px(answer['font-size'])).toBe(12);
    expect(px(rule(search, `${A} .fd`)['font-size'])).toBe(10);
    expect(rule(search, `${A} .fhead`).padding).toBe('10px 10px 2px');
    expect(px(rule(search, `${A} .fhead`)['font-size'])).toBe(10);
  });
});
