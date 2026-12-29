// @ts-check
/**
 * Unit tests for the settings page's Permissions detail (settings-page/permissions.js):
 *   npx vitest run tests/interfaces/web_terminal/settings-page/permissions.test.mjs
 */

import { test, expect, describe, beforeEach, afterEach, onTestFinished, vi } from 'vitest';

/** @type {Array<(data: any) => void>} */
const frames = [];
vi.mock(
  '../../../../src/osprey/interfaces/web_terminal/static/js/api.js',
  async (importOriginal) => ({
    .../** @type {object} */ (await importOriginal()),
    createEventSource: (/** @type {string} */ _url, /** @type {any} */ handlers) => {
      frames.push(handlers.onMessage);
      return { stop: () => {} };
    },
  })
);

import { createSettingsPage } from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/page.js';
import {
  drawPermissions,
  writeSwitchSentence,
} from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/permissions.js';
import { resetDraft } from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/draft.js';

/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/draft.js').Staging} Staging */
/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/draft.js').DraftLine} DraftLine */
/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/draft.js').ChangesOverview} ChangesOverview */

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
    policy_words: {
      refuse: 'Never runs',
      always: 'Asks me first',
      selective: 'Asks me first',
      skip: 'Runs without asking',
    },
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
  resetDraft();
  frames.length = 0;
});

/** @param {Partial<ChangesOverview>} [over] @returns {ChangesOverview} */
function changes(over = {}) {
  return {
    admin: false,
    can_stage: true,
    no_tray: null,
    can_send: true,
    no_admin: null,
    copy: {
      tray: { proposed: 'proposed', add: 'Add to proposed changes' },
      marks: { loosens: 'LOOSENS', tightens: 'TIGHTENS', acts_outside: 'acts outside OSPREY' },
    },
    ...over,
  };
}

/** The payload with a `change` object on every row, as a login with a tray reads it. */
function proposable() {
  const data = payload();
  const tools = ['logbook_draft', 'logbook_publish', 'register_panel'];
  let i = 0;
  for (const group of data.groups) {
    for (const row of group.rows) {
      row.change = {
        handle: `approval.tools.${tools[i++]}`,
        type: 'enum',
        values: ['refuse', 'always', 'skip'],
        current: row.asks ? 'always' : 'skip',
        may_propose: true,
        assistant_may_draft: true,
      };
    }
  }
  return data;
}

/**
 * @param {{ changes?: ChangesOverview | null, lines?: DraftLine[], errors?: Record<string, string> }} [over]
 * @returns {Staging & { staged: Array<[string, any]> }}
 */
function staging(over = {}) {
  /** @type {Array<[string, any]>} */
  const staged = [];
  const lines = over.lines ?? [];
  return {
    changes: over.changes === undefined ? changes() : over.changes,
    line: (handle) => lines.find((line) => line.handle === handle) ?? null,
    error: (handle) => over.errors?.[handle] ?? null,
    stage: (handle, value) => void staged.push([handle, value]),
    staged,
  };
}

/** @param {string} handle @param {any} value @param {string[]} marks @returns {DraftLine} */
function line(handle, value, marks) {
  return { id: handle, handle, old: 'always', new: value, marks, reason: '', drafted_by: 'person' };
}

/** @param {string} name */
function rowNamed(name) {
  return /** @type {HTMLElement} */ (body.querySelector(`[data-name="${name}"]`));
}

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
  test('without staging: one row per action and its value as text, no controls', () => {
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

describe('controls', () => {
  test('a row the login may propose is a native dropdown over its served values', () => {
    drawPermissions(body, proposable(), undefined, staging());
    const selects = /** @type {HTMLSelectElement[]} */ ([...body.querySelectorAll('select')]);
    expect(selects).toHaveLength(3);
    expect(selects.map((s) => s.getAttribute('aria-label'))).toEqual([
      'Draft an entry',
      'Publish to the facility logbook',
      'Register a new panel',
    ]);
    expect([...selects[0].options].map((o) => o.textContent)).toEqual([
      'Never runs',
      'Asks me first',
      'Runs without asking',
    ]);
    expect(selects.map((s) => s.value)).toEqual(['always', 'skip', 'always']);
    expect(body.querySelector('.proposed, .who-can-change, .no-tray')).toBeNull();
  });

  test('picking a value stages it for the row', () => {
    const stage = staging();
    drawPermissions(body, proposable(), undefined, stage);
    const select = /** @type {HTMLSelectElement} */ (
      rowNamed('Draft an entry').querySelector('select')
    );
    select.value = 'skip';
    select.dispatchEvent(new Event('change'));
    expect(stage.staged).toEqual([['approval.tools.logbook_draft', 'skip']]);
  });

  test('a staged row shows the staged value, "proposed" and the served marks', () => {
    const lines = [line('approval.tools.register_panel', 'skip', ['loosens', 'acts_outside'])];
    drawPermissions(body, proposable(), undefined, staging({ lines }));
    const row = rowNamed('Register a new panel');
    expect(/** @type {HTMLSelectElement} */ (row.querySelector('select')).value).toBe('skip');
    expect(texts('.proposed > span', row)).toEqual(['proposed', 'LOOSENS', 'acts outside OSPREY']);
    expect(body.querySelectorAll('.proposed')).toHaveLength(1);
  });

  test('picking "Never runs" stages refuse, and the row shows the served tightens mark', () => {
    const stage = staging();
    drawPermissions(body, proposable(), undefined, stage);
    const select = /** @type {HTMLSelectElement} */ (
      rowNamed('Register a new panel').querySelector('select')
    );
    select.value = 'refuse';
    select.dispatchEvent(new Event('change'));
    expect(stage.staged).toEqual([['approval.tools.register_panel', 'refuse']]);

    const lines = [line('approval.tools.register_panel', 'refuse', ['tightens'])];
    drawPermissions(body, proposable(), undefined, staging({ lines }));
    const row = rowNamed('Register a new panel');
    const staged = /** @type {HTMLSelectElement} */ (row.querySelector('select'));
    expect(staged.value).toBe('refuse');
    expect(staged.selectedOptions[0].textContent).toBe('Never runs');
    expect(texts('.proposed > span', row)).toEqual(['proposed', 'TIGHTENS']);
  });

  test('a row the login may not propose shows its value and who can change it', () => {
    const data = proposable();
    const row = data.groups[0].rows[0];
    row.change = {
      handle: 'approval.tools.logbook_draft',
      type: 'enum',
      values: ['always', 'skip'],
      current: 'always',
      who_can_change: 'Set by your access level; ask the admin.',
      assistant_may_draft: false,
    };
    drawPermissions(body, data, undefined, staging());
    const node = rowNamed('Draft an entry');
    expect(node.querySelector('select')).toBeNull();
    expect(node.querySelector('.val')?.textContent).toBe('Asks me first');
    expect(node.querySelector('.who-can-change')?.textContent).toBe(
      'Set by your access level; ask the admin.'
    );
  });

  test('no tray: values only, and the one no-tray line', () => {
    const noTray = 'Proposed changes are not available on this login.';
    drawPermissions(
      body,
      proposable(),
      undefined,
      staging({ changes: changes({ can_stage: false, no_tray: noTray }) })
    );
    expect(body.querySelector('select')).toBeNull();
    expect(body.querySelector('.who-can-change')).toBeNull();
    expect(texts('.no-tray')).toEqual([noTray]);
    expect(body.firstElementChild?.classList.contains('no-tray')).toBe(true);
  });

  test('a refused staging shows the server sentence under the row', () => {
    const errors = {
      'approval.tools.logbook_draft': 'Not added: That value is not one this setting takes.',
    };
    drawPermissions(body, proposable(), undefined, staging({ errors }));
    expect(texts('.stage-error')).toEqual([errors['approval.tools.logbook_draft']]);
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
      search: {
        channels: [],
        permissions: [],
        helpers: [],
        skills: [],
        copy: {
          label: 'Settings',
          search_placeholder: 'Find a channel, permission, helper or skill',
          nothing_matches: 'Nothing matches.',
          more_in: 'more in',
        },
      },
    };
  }

  test('a login with a tray picks a value: the line is staged and the row reads proposed', async () => {
    /** @type {DraftLine[]} */
    let tray = [];
    /** @type {any[]} */
    const posted = [];
    const json = (/** @type {any} */ data) => ({
      ok: true,
      status: 200,
      statusText: 'OK',
      json: async () => data,
    });
    vi.stubGlobal(
      'fetch',
      vi.fn(async (/** @type {string} */ url, /** @type {RequestInit} */ init) => {
        if (url.endsWith('/api/settings/permissions')) return json(proposable());
        if (url.endsWith('/api/settings-changes/draft')) return json({ lines: tray });
        if (url.endsWith('/api/settings-changes/draft-line')) {
          const sent = JSON.parse(String(init.body));
          posted.push(sent);
          const staged = line(sent.handle, sent.new, ['loosens']);
          tray = [staged];
          return json({ line: staged, removed: false });
        }
        return { ok: false, status: 404, statusText: 'Not Found' };
      })
    );
    const mount = /** @type {HTMLElement} */ (document.getElementById('settings-page'));
    const page = createSettingsPage(mount, {
      load: () => Promise.resolve({ ...overview(), changes: changes() }),
    });
    await page.show({ section: 'permissions' });
    await vi.waitFor(() => expect(mount.querySelectorAll('select')).toHaveLength(3));
    const select = /** @type {HTMLSelectElement} */ (
      mount.querySelector('[data-name="Draft an entry"] select')
    );
    select.value = 'skip';
    select.dispatchEvent(new Event('change'));
    await vi.waitFor(() =>
      expect(texts('[data-name="Draft an entry"] .proposed > span', mount)).toEqual([
        'proposed',
        'LOOSENS',
      ])
    );
    expect(posted).toEqual([{ handle: 'approval.tools.logbook_draft', new: 'skip', reason: '' }]);
    expect(frames).toHaveLength(1);
  });

  test('the tree lists each group and the fixed actions; a child scrolls to its opening', async () => {
    stubFetch(payload());
    const scrolled = vi.fn();
    const spy = vi.spyOn(HTMLElement.prototype, 'scrollIntoView').mockImplementation(
      /** @this {HTMLElement} */ function () {
        scrolled(this.dataset.toc);
      }
    );
    onTestFinished(() => spy.mockRestore());
    const mount = /** @type {HTMLElement} */ (document.getElementById('settings-page'));
    const page = createSettingsPage(mount, { load: () => Promise.resolve(overview()) });
    await page.show({ section: 'permissions' });
    await vi.waitFor(() => expect(mount.querySelector('.settings-group')).not.toBeNull());
    /** @type {HTMLElement} */ (mount.querySelector('[data-node="s:permissions"] .dis')).click();
    const kids = [...mount.querySelectorAll('[role="treeitem"][data-node^="s:permissions|c:"]')];
    expect(kids.map((r) => r.querySelector('.tt')?.textContent)).toEqual([
      'Logbook',
      'Panels',
      'Fixed (2)',
    ]);
    expect(
      [...mount.querySelectorAll('.settings-pane [data-toc]')].map(
        (n) => /** @type {HTMLElement} */ (n).dataset.toc
      )
    ).toEqual(['Logbook', 'Panels', 'Fixed']);
    await page.show({ section: 'permissions', name: 'Panels' });
    expect(scrolled).toHaveBeenLastCalledWith('Panels');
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
