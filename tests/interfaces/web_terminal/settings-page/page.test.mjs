// @ts-check
/**
 * Unit tests for the settings page shell (settings-page/page.js):
 *   npx vitest run tests/interfaces/web_terminal/settings-page/page.test.mjs
 */

import { test, expect, describe, beforeEach, vi } from 'vitest';

import {
  createSettingsPage,
  helpTitle,
  infoTip,
  registerSettingsDetail,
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
      },
      { id: 'channel-limits', label: 'Channel limits', count: 217, value: null },
      { id: 'permissions', label: 'Permissions', count: 14, value: null },
      {
        id: 'checks',
        label: 'Checks',
        limits: true,
        code_review: false,
        watchdog: false,
        help: 'The checks every write passes.',
      },
      { id: 'notes', label: 'Notes', count: 3, value: null },
    ],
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
  data.search.permissions = ['one', 'two', 'three', 'four', 'five', 'six'].map((n) => ({
    label: `Logbook ${n}`,
    value: 'Asks me first',
    group: 'Logbook',
    section: 'permissions',
  }));
  return data;
}

/** @type {HTMLElement} */
let mount;

beforeEach(() => {
  document.body.innerHTML = '<div id="settings-page"></div>';
  mount = /** @type {HTMLElement} */ (document.getElementById('settings-page'));
});

/** @param {string} selector */
function texts(selector) {
  return [...mount.querySelectorAll(selector)].map((n) => n.textContent);
}

describe('first screen', () => {
  test('a search box over the five rows, each with its label and value', async () => {
    const page = createSettingsPage(mount, { load: () => Promise.resolve(overview()) });
    await page.show();
    const input = /** @type {HTMLInputElement} */ (mount.querySelector('.search input'));
    expect(input.placeholder).toBe('Find a channel, permission, helper or skill');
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
});

describe('search', () => {
  test('typing swaps the rows for grouped answers; clearing brings them back', async () => {
    const page = createSettingsPage(mount, { load: () => Promise.resolve(overview()) });
    await page.show();
    const input = /** @type {HTMLInputElement} */ (mount.querySelector('.search input'));
    const rows = /** @type {HTMLElement} */ (mount.querySelector('.settings-rows'));
    const answers = /** @type {HTMLElement} */ (mount.querySelector('.settings-answers'));
    expect(answers.hidden).toBe(true);

    input.value = 'ion pump';
    input.dispatchEvent(new Event('input'));
    expect(rows.hidden).toBe(true);
    expect(answers.hidden).toBe(false);
    expect(texts('.ghead')).toEqual(['Channels']);
    const warn = /** @type {HTMLElement} */ (answers.querySelector('.ans .warn'));
    expect(warn.textContent).toBe('Writes refused.');

    input.value = '';
    input.dispatchEvent(new Event('input'));
    expect(rows.hidden).toBe(false);
    expect(answers.hidden).toBe(true);
  });

  test('a query with no answer says so', async () => {
    const page = createSettingsPage(mount, { load: () => Promise.resolve(overview()) });
    await page.show();
    const input = /** @type {HTMLInputElement} */ (mount.querySelector('.search input'));
    input.value = 'zzz';
    input.dispatchEvent(new Event('input'));
    expect(mount.querySelector('.settings-answers')?.textContent).toBe('Nothing matches.');
  });

  test('an answer opens its section detail, naming the entry', async () => {
    const render = vi.fn();
    registerSettingsDetail('assistant', render);
    const page = createSettingsPage(mount, { load: () => Promise.resolve(overview()) });
    await page.show();
    const input = /** @type {HTMLInputElement} */ (mount.querySelector('.search input'));
    input.value = 'report';
    input.dispatchEvent(new Event('input'));
    /** @type {HTMLElement} */ (mount.querySelector('.ans')).click();
    await vi.waitFor(() => expect(render).toHaveBeenCalled());
    expect(mount.querySelector('.vhead .t-title')?.textContent).toBe('Assistant');
    expect(render.mock.calls[0][1]).toMatchObject({
      section: 'assistant',
      name: 'session-report',
      kind: 'skill',
    });
  });
});

describe('served words', () => {
  test('the search box, the answers and the back button write the words served', async () => {
    registerSettingsDetail('checks', vi.fn());
    const page = createSettingsPage(mount, { load: () => Promise.resolve(reworded()) });
    await page.show();
    const input = /** @type {HTMLInputElement} */ (mount.querySelector('.search input'));
    expect(input.placeholder).toBe('Look something up');
    expect(input.getAttribute('aria-label')).toBe('Look something up');

    input.value = 'zzz';
    input.dispatchEvent(new Event('input'));
    expect(mount.querySelector('.settings-answers')?.textContent).toBe('No answer.');

    input.value = 'logbook';
    input.dispatchEvent(new Event('input'));
    const more = [...mount.querySelectorAll('.settings-answers .row .val')].map(
      (n) => n.textContent
    );
    expect(more).toEqual(['2 further under Permissions']);

    await page.show({ section: 'checks' });
    expect(mount.querySelector('.vhead .back')?.textContent).toBe('Preferences');
  });
});

describe('details and the back stack', () => {
  test('a row opens its detail under "< Settings"; back returns to the first screen', async () => {
    const render = vi.fn((/** @type {HTMLElement} */ body) => {
      body.textContent = 'checks body';
    });
    registerSettingsDetail('checks', render);
    const page = createSettingsPage(mount, { load: () => Promise.resolve(overview()) });
    await page.show();
    /** @type {HTMLElement} */ (mount.querySelector('[data-section="checks"]')).click();
    await vi.waitFor(() => expect(mount.querySelector('.vhead')).not.toBeNull());
    expect(mount.querySelector('.vhead .back')?.textContent).toBe('Settings');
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

  test('the search query survives a detail and back', async () => {
    const page = createSettingsPage(mount, { load: () => Promise.resolve(overview()) });
    await page.show();
    const input = /** @type {HTMLInputElement} */ (mount.querySelector('.search input'));
    input.value = 'pump';
    input.dispatchEvent(new Event('input'));
    await page.show({ section: 'channel-limits' });
    await page.show();
    const again = /** @type {HTMLInputElement} */ (mount.querySelector('.search input'));
    expect(again.value).toBe('pump');
    expect(texts('.ghead')).toEqual(['Channels']);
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
