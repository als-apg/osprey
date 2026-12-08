// @ts-check
/**
 * Unit tests for the settings page shell (settings-page/page.js):
 *   npx vitest run tests/interfaces/web_terminal/settings-page/page.test.mjs
 */

import { test, expect, describe, beforeEach, vi } from 'vitest';

import {
  createSettingsPage,
  registerSettingsDetail,
} from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/page.js';

/** @returns {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/page.js').SettingsOverview} */
function overview() {
  return {
    admin: false,
    rows: [
      { id: 'channel-limits', label: 'Channel limits', count: 217, value: null },
      { id: 'permissions', label: 'Permissions', count: 14, value: null },
      { id: 'checks', label: 'Checks', limits: true, code_review: false, watchdog: false },
      { id: 'notes', label: 'Notes', count: 3, value: null },
      { id: 'assistant', label: 'Assistant', instructions: 2, helpers: 7, skills: 12 },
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
    },
  };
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
      'Channel limits',
      'Permissions',
      'Checks',
      'Notes',
      'Assistant',
    ]);
    expect(texts('.settings-rows .val')).toEqual([
      '217 channels have a limit',
      '14 actions ask you first',
      'limits on, code review off',
      '3 notes',
      'instructions, helpers, skills',
    ]);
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
    expect(render.mock.calls[0][1]).toMatchObject({ section: 'assistant', name: 'session-report' });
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
