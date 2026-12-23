// @ts-check
/**
 * Unit tests for the settings panel shell (settings-page/page.js): the two
 * panes, the overview, the path line and the header's Browse and path:
 *   npx vitest run tests/interfaces/web_terminal/settings-page/page.test.mjs
 */

import { test, expect, describe, beforeEach, vi } from 'vitest';

vi.mock(
  '../../../../src/osprey/interfaces/web_terminal/static/js/api.js',
  async (importOriginal) => ({
    .../** @type {object} */ (await importOriginal()),
    createEventSource: () => ({ stop: () => {} }),
  })
);

import {
  createSettingsPage,
  helpTitle,
  infoTip,
  registerSettingsDetail,
  registerSettingsView,
} from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/page.js';

/** @returns {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/page.js').SettingsOverview} */
function overview() {
  return {
    admin: false,
    rows: [
      {
        id: 'assistant',
        label: 'Assistant',
        instructions: 2,
        helpers: 7,
        skills: 12,
        help: 'What the assistant is given every session.',
        copy: { value: 'instructions, helpers, skills' },
      },
      {
        id: 'channel-limits',
        label: 'Channel limits',
        count: 217,
        value: null,
        copy: { one: 'channel has a limit', many: 'channels have a limit' },
      },
      {
        id: 'permissions',
        label: 'Permissions',
        count: 14,
        value: null,
        copy: { one: 'action asks you first', many: 'actions ask you first' },
      },
      {
        id: 'checks',
        label: 'Checks',
        limits: true,
        code_review: false,
        help: 'The checks every write passes.',
        copy: { limits: 'limits', code_review: 'code review', on: 'on', off: 'off' },
      },
      { id: 'notes', label: 'Notes', count: 3, value: null, copy: { one: 'note', many: 'notes' } },
    ],
    frame: {
      browse: 'Browse',
      path: { home: 'Settings: the overview', separator: '\u203a' },
      close: 'Close settings',
      tree: 'Everything in Settings',
      find: 'Find in Settings',
      overview_hint:
        'Pick anything in the tree on the left, or find it with the search above the tree.',
    },
    search: {
      channels: [
        {
          name: 'SR:VAC:ION-PUMP:01:VOLTAGE:SP',
          refused: 'writes refused',
          section: 'channel-limits',
        },
      ],
      permissions: [],
      helpers: [],
      skills: [{ name: 'session-report', description: 'Writes a report', section: 'assistant' }],
      copy: {
        label: 'Settings',
        search_placeholder: 'Find a channel, permission, helper or skill',
        nothing_matches: 'Nothing matches.',
        more_in: 'more in',
      },
    },
  };
}

/** The overview with other words served for the first screen. */
function reworded() {
  const data = overview();
  data.search.copy = {
    label: 'Preferences',
    search_placeholder: 'Look something up',
    nothing_matches: 'No answer.',
    more_in: 'further under',
  };
  return data;
}

/** @type {HTMLElement} */
let mount;

beforeEach(() => {
  document.body.innerHTML = '<div id="settings-page"></div>';
  mount = /** @type {HTMLElement} */ (document.getElementById('settings-page'));
  // The tree reads the assistant payload for its text rows; these suites need none.
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => new Response(JSON.stringify({ texts: [] }), { status: 200 }))
  );
});

/** @param {string} selector */
function texts(selector) {
  return [...mount.querySelectorAll(selector)].map((n) => n.textContent);
}

describe('first screen', () => {
  test('the title Settings and the hint line, then the five rows with label and value', async () => {
    const page = createSettingsPage(mount, { load: () => Promise.resolve(overview()) });
    await page.show();
    const home = /** @type {HTMLElement} */ (
      mount.querySelector('.settings-pane .settings-overview')
    );
    expect([...home.children].map((n) => n.className)).toEqual([
      'settings-overview-head',
      'settings-overview-hint',
      'settings-banners',
      'settings-rows',
    ]);
    expect(home.querySelector('.settings-overview-head')?.textContent).toBe('Settings');
    expect(home.querySelector('.settings-overview-title')?.tagName).toBe('H2');
    expect(home.querySelector('.settings-overview-hint')?.textContent).toBe(
      'Pick anything in the tree on the left, or find it with the search above the tree.'
    );
    expect(texts('.settings-rows .lbl')).toEqual([
      'Assistant',
      'Channel limits',
      'Permissions',
      'Checks',
      'Notes',
    ]);
    expect(texts('.settings-rows .val')).toEqual([
      'instructions, helpers, skills',
      '217 channels have a limit',
      '14 actions ask you first',
      'limits on, code review off',
      '3 notes',
    ]);
    // The "?" belongs to the detail titles, not to the first screen's rows.
    expect(mount.querySelector('.settings-rows .osprey-info')).toBeNull();
  });

  test("the panel has one search field, the tree's; the overview has none", async () => {
    const page = createSettingsPage(mount, { load: () => Promise.resolve(overview()) });
    await page.show();
    const fields = [...mount.querySelectorAll('input[type="search"]')];
    expect(fields).toHaveLength(1);
    expect(fields[0].closest('.settings-tree-pane')).not.toBeNull();
    expect(mount.querySelector('.settings-pane input')).toBeNull();
    expect(mount.querySelector('.settings-pane .search')).toBeNull();
    expect(mount.querySelector('.settings-answers')).toBeNull();
  });

  test('without a served hint the overview draws no empty hint line', async () => {
    const data = overview();
    delete data.frame?.overview_hint;
    const page = createSettingsPage(mount, { load: () => Promise.resolve(data) });
    await page.show();
    const hint = /** @type {HTMLElement} */ (mount.querySelector('.settings-overview-hint'));
    expect(hint.hidden).toBe(true);
  });

  test('a failed read shows a muted line and the next show reads again', async () => {
    const load = vi
      .fn()
      .mockRejectedValueOnce(new Error('HTTP 500'))
      .mockResolvedValueOnce(overview());
    const page = createSettingsPage(mount, { load });
    await page.show();
    expect(mount.textContent).toContain('Settings unavailable.');
    await page.show();
    expect(texts('.settings-rows .lbl')).toHaveLength(5);
    expect(mount.querySelector('.settings-tree-pane')).not.toBeNull();
    expect(load).toHaveBeenCalledTimes(2);
  });

  test('reads once per opening; reset drops the read', async () => {
    const load = vi.fn(() => Promise.resolve(overview()));
    const page = createSettingsPage(mount, { load });
    await page.show();
    await page.show({ section: 'checks' });
    expect(load).toHaveBeenCalledTimes(1);
    page.reset();
    expect(mount.childElementCount).toBe(0);
    await page.show();
    expect(load).toHaveBeenCalledTimes(2);
  });

  test('a reopened page reads the proposed lines again', async () => {
    const staging = () => ({ ...overview(), changes: draftChanges() });
    const page = createSettingsPage(mount, { load: () => Promise.resolve(staging()) });
    const draftReads = () =>
      vi
        .mocked(fetch)
        .mock.calls.filter(([url]) => String(url).endsWith('/api/settings-changes/draft')).length;
    await page.show();
    await vi.waitFor(() => expect(draftReads()).toBe(1));
    page.reset();
    await page.show();
    await vi.waitFor(() => expect(draftReads()).toBe(2));
  });
});

/** A login that can stage. @returns {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/draft.js').ChangesOverview} */
function draftChanges() {
  return {
    admin: false,
    can_stage: true,
    no_tray: null,
    copy: { tray: { proposed: 'proposed', add: 'Add' }, marks: {} },
  };
}

describe('served words', () => {
  test('the overview title and the back button write the served label', async () => {
    registerSettingsDetail('checks', vi.fn());
    const page = createSettingsPage(mount, { load: () => Promise.resolve(reworded()) });
    await page.show();
    expect(mount.querySelector('.settings-overview-title')?.textContent).toBe('Preferences');
    await page.show({ section: 'checks' });
    expect(mount.querySelector('.vhead .back')?.textContent).toBe('Preferences');
  });
});

describe('details and the path line', () => {
  test('a row opens its detail under the path line; its Settings returns to the overview', async () => {
    const render = vi.fn((/** @type {HTMLElement} */ body) => {
      body.textContent = 'checks body';
    });
    registerSettingsDetail('checks', render);
    const page = createSettingsPage(mount, { load: () => Promise.resolve(overview()) });
    await page.show();
    /** @type {HTMLElement} */ (mount.querySelector('[data-section="checks"]')).click();
    await vi.waitFor(() => expect(mount.querySelector('.vhead')).not.toBeNull());
    expect(mount.querySelector('.vhead .settings-path .back')?.textContent).toBe('Settings');
    expect(mount.querySelector('.vhead .back')?.getAttribute('aria-label')).toBe(
      'Settings: the overview'
    );
    // The path line names no chevron: "< Settings" is gone.
    expect(mount.querySelector('.vhead .back svg')).toBeNull();
    expect(mount.querySelector('.vhead .t-title')?.textContent).toBe('Checks');
    expect(mount.querySelector('.vhead .t-title + .osprey-info .osprey-tip')?.textContent).toBe(
      'The checks every write passes.'
    );
    expect(mount.querySelector('.settings-detail')?.textContent).toBe('checks body');
    expect(mount.querySelector('.search')).toBeNull();

    /** @type {HTMLElement} */ (mount.querySelector('.vhead .back')).click();
    await vi.waitFor(() => expect(mount.querySelector('.settings-rows')).not.toBeNull());
    expect(mount.querySelector('.vhead')).toBeNull();
  });

  test('every detail opens under the one title row: the path line over the title, Settings a plain word', async () => {
    registerSettingsDetail('checks', vi.fn());
    const page = createSettingsPage(mount, { load: () => Promise.resolve(overview()) });
    await page.show({ section: 'checks' });
    const head = /** @type {HTMLElement} */ (mount.querySelector('.settings-pane > .vhead'));
    const column = /** @type {HTMLElement} */ (head.querySelector(':scope > .vhead-title'));
    expect([...column.children].map((c) => c.className)).toEqual([
      'settings-path',
      't-title',
      'osprey-info settings-info',
    ]);
    const home = /** @type {HTMLElement} */ (column.querySelector('.settings-path > .back'));
    expect(home.tagName).toBe('BUTTON');
    expect(home.className).toBe('back');
    expect(head.querySelector('.osprey-btn')).toBeNull();
  });

  test('a view opens under the same title row as a detail', async () => {
    registerSettingsView('tray', (body, ctx) => {
      ctx.title.textContent = '3 proposed changes';
    });
    const page = createSettingsPage(mount, { load: () => Promise.resolve(overview()) });
    await page.show({ section: 'tray' });
    const column = /** @type {HTMLElement} */ (
      mount.querySelector('.settings-pane > .vhead > .vhead-title')
    );
    expect(column.querySelector('.settings-path > .back')?.className).toBe('back');
    expect(column.querySelector('.t-title')?.textContent).toBe('3 proposed changes');
  });

  test('an unknown section shows the first screen', async () => {
    const page = createSettingsPage(mount, { load: () => Promise.resolve(overview()) });
    await page.show({ section: 'nope' });
    expect(mount.querySelector('.settings-rows')).not.toBeNull();
  });

  test('the newest show wins over a slower earlier one', async () => {
    /** @type {(v: any) => void} */
    let resolve = () => {};
    const page = createSettingsPage(mount, {
      load: () => new Promise((r) => (resolve = r)),
    });
    const first = page.show({ section: 'checks' });
    const second = page.show();
    resolve(overview());
    await Promise.all([first, second]);
    expect(mount.querySelector('.vhead')).toBeNull();
    expect(mount.querySelector('.settings-rows')).not.toBeNull();
  });
});

describe('help discs', () => {
  test('a detail with no help sentence has no "?"', async () => {
    registerSettingsDetail('notes', () => {});
    const page = createSettingsPage(mount, { load: () => Promise.resolve(overview()) });
    await page.show({ section: 'notes' });
    expect(mount.querySelector('.vhead .t-title')?.textContent).toBe('Notes');
    expect(mount.querySelector('.vhead .osprey-info')).toBeNull();
  });

  test('the disc is a focusable button holding a role=tooltip bubble, with no open state', () => {
    const disc = infoTip('One short sentence.', 'Checks');
    expect(disc.tagName).toBe('BUTTON');
    expect(disc.type).toBe('button');
    expect(disc.classList.contains('osprey-info')).toBe(true);
    expect(disc.getAttribute('aria-label')).toBe('About Checks');
    expect(disc.hasAttribute('aria-expanded')).toBe(false);
    const tip = /** @type {HTMLElement} */ (disc.querySelector('.osprey-tip'));
    expect(tip.getAttribute('role')).toBe('tooltip');
    expect(tip.textContent).toBe('One short sentence.');
  });

  test('a titled head puts its disc after the title, and none without a sentence', () => {
    const head = helpTitle('Logbook', 'Writing entries.');
    expect(head.classList.contains('ghead')).toBe(true);
    expect(head.querySelector(':scope > .t')?.textContent).toBe('Logbook');
    expect(head.querySelector(':scope > .t + .osprey-info')).not.toBeNull();
    expect(helpTitle('Logbook', null).querySelector('.osprey-info')).toBeNull();
  });
});

/** The panel around the mount, as index.html draws it. */
function panel() {
  document.body.innerHTML = `
    <div id="settings-drawer">
      <div class="drawer-header">
        <div class="drawer-header-left"><button class="drawer-title settings-home">Settings</button></div>
        <button class="drawer-close-btn"></button>
      </div>
      <div id="settings-page"></div>
    </div>`;
  mount = /** @type {HTMLElement} */ (document.getElementById('settings-page'));
  return /** @type {HTMLElement} */ (document.querySelector('.drawer-header'));
}

describe('the frame: two panes and the footer under both', () => {
  test('the tree pane, then the right pane holding the overview', async () => {
    const page = createSettingsPage(mount, { load: () => Promise.resolve(overview()) });
    await page.show();
    const panes = [...mount.children].map((n) => n.className);
    expect(panes).toEqual(['settings-tree-pane', 'settings-pane']);
    const tree = /** @type {HTMLElement} */ (mount.querySelector('.settings-tree-pane'));
    expect(tree.getAttribute('aria-label')).toBe('Everything in Settings');
    expect(mount.querySelector('.settings-pane .settings-overview .settings-rows')).not.toBeNull();
  });

  test('a detail replaces only the right pane; the tree pane stays', async () => {
    registerSettingsDetail('checks', vi.fn());
    const page = createSettingsPage(mount, { load: () => Promise.resolve(overview()) });
    await page.show();
    const tree = mount.querySelector('.settings-tree-pane');
    await page.show({ section: 'checks' });
    expect(mount.querySelector('.settings-tree-pane')).toBe(tree);
    expect(mount.querySelector('.settings-pane .settings-detail')).not.toBeNull();
    expect(mount.querySelector('.settings-overview')).toBeNull();
  });

  test('a target passes its part and heading to the detail', async () => {
    const render = vi.fn();
    registerSettingsDetail('assistant', render);
    const page = createSettingsPage(mount, { load: () => Promise.resolve(overview()) });
    await page.show({
      section: 'assistant',
      name: 'channel-finder',
      kind: 'helper',
      part: 'guidelines',
      heading: 'Submitting Results',
    });
    expect(render.mock.calls[0][1]).toMatchObject({
      section: 'assistant',
      name: 'channel-finder',
      kind: 'helper',
      part: 'guidelines',
      heading: 'Submitting Results',
    });
  });
});

describe('the header: the word Settings, Browse and the path', () => {
  test('the header word Settings returns to the overview from a detail', async () => {
    const header = panel();
    registerSettingsDetail('notes', vi.fn());
    const page = createSettingsPage(mount, { header, load: () => Promise.resolve(overview()) });
    await page.show({ section: 'notes' });
    expect(mount.querySelector('.settings-overview')).toBeNull();
    /** @type {HTMLElement} */ (header.querySelector('.settings-home')).click();
    await vi.waitFor(() => expect(mount.querySelector('.settings-overview')).not.toBeNull());
    expect(mount.querySelector('.vhead')).toBeNull();
  });

  test('the header carries the served words: Browse, the home title, the close name', async () => {
    const header = panel();
    const page = createSettingsPage(mount, { header, load: () => Promise.resolve(overview()) });
    await page.show();
    const browse = /** @type {HTMLButtonElement} */ (header.querySelector('.settings-browse'));
    expect(browse.textContent).toBe('Browse');
    expect(browse.getAttribute('aria-controls')).toBe(
      mount.querySelector('.settings-tree-pane')?.id
    );
    expect(header.querySelector('.settings-home')?.getAttribute('title')).toBe(
      'Settings: the overview'
    );
    expect(header.querySelector('.drawer-close-btn')?.getAttribute('aria-label')).toBe(
      'Close settings'
    );
    // Browse and the path sit before the close button.
    expect(browse.nextElementSibling?.classList.contains('settings-header-path')).toBe(true);
    expect(header.lastElementChild?.classList.contains('drawer-close-btn')).toBe(true);
  });

  test('the header path names the selection, set off by the served separator', async () => {
    const header = panel();
    registerSettingsDetail('checks', vi.fn());
    const page = createSettingsPage(mount, { header, load: () => Promise.resolve(overview()) });
    await page.show();
    const path = /** @type {HTMLElement} */ (header.querySelector('.settings-header-path'));
    expect(path.textContent).toBe('Settings');
    expect(path.querySelector('.back')?.getAttribute('aria-current')).toBe('page');

    await page.show({ section: 'checks' });
    expect(path.textContent).toBe('Settings\u203aChecks');
    expect(path.querySelector('.back')?.hasAttribute('aria-current')).toBe(false);
    expect(path.querySelector('.step')?.getAttribute('aria-current')).toBe('page');
    expect(path.querySelector('.sep')?.getAttribute('aria-hidden')).toBe('true');

    /** @type {HTMLElement} */ (path.querySelector('.back')).click();
    await vi.waitFor(() => expect(path.textContent).toBe('Settings'));
    expect(mount.querySelector('.settings-overview')).not.toBeNull();
  });

  test('Browse opens the folded tree over the selection; choosing anything folds it', async () => {
    const header = panel();
    registerSettingsDetail('checks', vi.fn());
    const page = createSettingsPage(mount, { header, load: () => Promise.resolve(overview()) });
    await page.show();
    const browse = /** @type {HTMLButtonElement} */ (header.querySelector('.settings-browse'));
    expect(mount.hasAttribute('data-browse')).toBe(false);
    expect(browse.getAttribute('aria-expanded')).toBe('false');

    browse.click();
    expect(mount.hasAttribute('data-browse')).toBe(true);
    expect(browse.getAttribute('aria-expanded')).toBe('true');
    browse.click();
    expect(mount.hasAttribute('data-browse')).toBe(false);

    browse.click();
    await page.show({ section: 'checks' });
    expect(mount.hasAttribute('data-browse')).toBe(false);
    expect(browse.getAttribute('aria-expanded')).toBe('false');
  });

  test('reset empties the header path and folds the tree', async () => {
    const header = panel();
    const page = createSettingsPage(mount, { header, load: () => Promise.resolve(overview()) });
    await page.show();
    /** @type {HTMLElement} */ (header.querySelector('.settings-browse')).click();
    page.reset();
    expect(header.querySelector('.settings-header-path')?.textContent).toBe('');
    expect(mount.hasAttribute('data-browse')).toBe(false);
    expect(mount.childElementCount).toBe(0);
  });
});
