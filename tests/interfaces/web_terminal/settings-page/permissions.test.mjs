// @ts-check
/**
 * Unit tests for the settings page's Permissions detail (settings-page/permissions.js):
 *   npx vitest run tests/interfaces/web_terminal/settings-page/permissions.test.mjs
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

import { createSettingsPage } from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/page.js';
import {
  drawPermissions,
  writeSwitchSentence,
} from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/permissions.js';

/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/permissions.js').PermissionsPayload} PermissionsPayload */

/** @returns {PermissionsPayload} */
function payload() {
  return {
    label: 'Permissions',
    approval_off: null,
    write_switch: {
      actions: [
        'Channel writes',
        'Python runs',
        'PyAML measurements',
        'Queueing or starting a plan',
      ],
      follows: 'follow the write switch at the top of the window.',
    },
    groups: [
      {
        name: 'Logbook',
        rows: [
          {
            label: 'Draft an entry',
            value: 'Asks me first',
            asks: true,
            scope: 'facility',
            login_only: null,
          },
          {
            label: 'Publish to the facility logbook',
            value: 'Runs without asking',
            asks: false,
            scope: 'person',
            login_only: 'this login only',
          },
        ],
      },
      {
        name: 'Panels',
        rows: [
          {
            label: 'Register a new panel',
            value: 'Asks me first',
            asks: true,
            scope: null,
            login_only: null,
          },
        ],
      },
    ],
    fixed: {
      label: 'Fixed',
      items: [
        'Full health check: asks; changed by the admin in the files.',
        'Change OSPREY settings: always asks.',
      ],
    },
  };
}

/** @type {HTMLElement} */
let body;

beforeEach(() => {
  document.body.innerHTML = '<div id="settings-page"></div><div class="settings-detail"></div>';
  body = /** @type {HTMLElement} */ (document.querySelector('.settings-detail'));
});

afterEach(() => {
  vi.unstubAllGlobals();
});

/** @param {string} selector @param {ParentNode} [root] */
function texts(selector, root = body) {
  return [...root.querySelectorAll(selector)].map((n) => n.textContent);
}

describe('writeSwitchSentence', () => {
  test('joins the phrases, as served, into one sentence', () => {
    expect(writeSwitchSentence(payload().write_switch)).toBe(
      'Channel writes, Python runs, PyAML measurements and Queueing or starting a plan ' +
        'follow the write switch at the top of the window.'
    );
  });

  test('one phrase, two phrases', () => {
    const follows = 'follow the write switch at the top of the window.';
    expect(writeSwitchSentence({ actions: ['Channel writes'], follows })).toBe(
      `Channel writes ${follows}`
    );
    expect(writeSwitchSentence({ actions: ['Channel writes', 'Python runs'], follows })).toBe(
      `Channel writes and Python runs ${follows}`
    );
  });

  test('no action follows the write switch: no sentence', () => {
    expect(writeSwitchSentence({ actions: [], follows: null })).toBe('');
  });
});

describe('drawPermissions', () => {
  test('groups with one row per action and its value as text, no controls', () => {
    drawPermissions(body, payload());
    expect(texts('.ghead')).toEqual(['Logbook', 'Panels']);
    expect(texts('.settings-group .row .lbl')).toEqual([
      'Draft an entry',
      'Publish to the facility logbook',
      'Register a new panel',
    ]);
    expect(texts('.settings-group .row .val')).toEqual([
      'Asks me first',
      'Runs without asking',
      'Asks me first',
    ]);
    expect(body.querySelector('select, input, textarea')).toBeNull();
  });

  test('the write-switch sentence sits above the groups', () => {
    drawPermissions(body, payload());
    const first = body.firstElementChild;
    expect(first?.classList.contains('write-switch')).toBe(true);
    expect(first?.textContent).toContain('PyAML measurements');
  });

  test('a value set for this login only is marked', () => {
    drawPermissions(body, payload());
    const marked = body.querySelector('[data-name="Publish to the facility logbook"]');
    expect(marked?.querySelector('.login-only')?.textContent).toBe('this login only');
    expect(body.querySelectorAll('.login-only')).toHaveLength(1);
  });

  test('Fixed is collapsed and opens on click', () => {
    drawPermissions(body, payload());
    const toggle = /** @type {HTMLButtonElement} */ (body.querySelector('.fixed-toggle'));
    const list = /** @type {HTMLElement} */ (body.querySelector('.fixed-items'));
    expect(toggle.textContent).toBe('Fixed (2)');
    expect(toggle.getAttribute('aria-expanded')).toBe('false');
    expect(list.hidden).toBe(true);
    toggle.click();
    expect(list.hidden).toBe(false);
    expect(toggle.getAttribute('aria-expanded')).toBe('true');
    expect(texts('.fixed-items .line')).toEqual(payload().fixed.items);
    toggle.click();
    expect(list.hidden).toBe(true);
  });

  test('no fixed actions: no Fixed section', () => {
    const data = payload();
    data.fixed.items = [];
    drawPermissions(body, data);
    expect(body.querySelector('.fixed-toggle')).toBeNull();
  });

  test('the approval-off sentence leads, in amber', () => {
    const data = payload();
    data.approval_off = 'The approval check is off, so every action here runs without asking.';
    drawPermissions(body, data);
    const first = body.firstElementChild;
    expect(first?.textContent).toBe(data.approval_off);
    expect(first?.classList.contains('warn')).toBe(true);
  });

  test('no approval-off and no write switch: neither sentence', () => {
    const data = payload();
    data.write_switch = { actions: [], follows: null };
    drawPermissions(body, data);
    expect(body.querySelector('.approval-off, .write-switch')).toBeNull();
  });

  test('a named action is brought into view', () => {
    drawPermissions(body, payload(), 'Register a new panel');
    const current = body.querySelectorAll('[aria-current="true"]');
    expect(current).toHaveLength(1);
    expect(/** @type {HTMLElement} */ (current[0]).dataset.name).toBe('Register a new panel');
  });
});

describe('in the page', () => {
  /** @param {unknown} detail */
  function stubFetch(detail) {
    const fetchMock = vi.fn(async (/** @type {string} */ url) => {
      if (url.endsWith('/api/settings/permissions')) {
        if (detail instanceof Error) return { ok: false, status: 500, statusText: 'boom' };
        return { ok: true, status: 200, statusText: 'OK', json: async () => detail };
      }
      return { ok: false, status: 404, statusText: 'Not Found' };
    });
    vi.stubGlobal('fetch', fetchMock);
    return fetchMock;
  }

  function overview() {
    return {
      admin: false,
      rows: [{ id: 'permissions', label: 'Permissions', count: 2, value: null }],
      search: { channels: [], permissions: [], helpers: [], skills: [] },
    };
  }

  test('the detail reads its section and draws it', async () => {
    const fetchMock = stubFetch(payload());
    const mount = /** @type {HTMLElement} */ (document.getElementById('settings-page'));
    const page = createSettingsPage(mount, { load: () => Promise.resolve(overview()) });
    await page.show({ section: 'permissions' });
    await vi.waitFor(() => expect(mount.querySelector('.settings-group')).not.toBeNull());
    expect(fetchMock.mock.calls.some(([url]) => url.endsWith('/api/settings/permissions'))).toBe(
      true
    );
    expect(texts('.ghead', mount)).toEqual(['Logbook', 'Panels']);
  });

  test('a failed read shows a muted line', async () => {
    stubFetch(new Error('boom'));
    const mount = /** @type {HTMLElement} */ (document.getElementById('settings-page'));
    const page = createSettingsPage(mount, { load: () => Promise.resolve(overview()) });
    await page.show({ section: 'permissions' });
    await vi.waitFor(() =>
      expect(texts('.settings-detail .line.sec', mount)).toEqual(['Permissions unavailable.'])
    );
  });
});
