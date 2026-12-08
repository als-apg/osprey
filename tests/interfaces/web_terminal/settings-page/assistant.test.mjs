// @ts-check
/**
 * Unit tests for the settings page's Assistant detail (settings-page/assistant.js):
 *   npx vitest run tests/interfaces/web_terminal/settings-page/assistant.test.mjs
 */

import { test, expect, describe, beforeEach } from 'vitest';

import {
  reachesLine,
  renderAssistant,
} from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/assistant.js';

/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/assistant.js').AssistantPayload} AssistantPayload */
/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/assistant.js').Helper} Helper */
/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/page.js').SettingsOverview} SettingsOverview */

/** @param {Partial<Helper>} over @returns {Helper} */
function helper(over) {
  return {
    name: 'channel-finder',
    description: 'Finds channels by name, device or signal',
    reaches: [],
    write_switch: [],
    follows_write_switch: null,
    no_machine_writes: null,
    ...over,
  };
}

/** @returns {AssistantPayload} */
function payload() {
  return {
    label: 'Assistant',
    instructions: {
      line: 'read every session',
      items: [
        {
          name: 'facility',
          description: 'every login',
          body: 'Times in local time.\nCurrents in A.',
        },
        {
          name: 'safety',
          description: 'logins that write',
          body: 'Read back after <b>every</b> write.',
        },
      ],
    },
    helpers: [
      helper({
        reaches: ['the channel database', 'channel reads and archived history'],
        no_machine_writes: 'No machine writes',
      }),
      helper({
        name: 'pyat-specialist',
        description: 'Lattice and optics from the model',
        write_switch: ['Python runs'],
        follows_write_switch: 'which follow the write switch',
      }),
    ],
    skills: [
      { name: 'diagnose', description: 'Structured fault diagnosis', login_only: null },
      {
        name: 'session-report',
        description: 'A report of this session',
        login_only: 'this login only',
      },
    ],
  };
}

/** @param {boolean} admin @returns {SettingsOverview} */
function overview(admin) {
  return { admin, rows: [], search: { channels: [], permissions: [], helpers: [], skills: [] } };
}

/** @type {HTMLElement} */
let body;

beforeEach(() => {
  document.body.innerHTML = '<div class="settings-page"><div class="settings-detail"></div></div>';
  body = /** @type {HTMLElement} */ (document.querySelector('.settings-detail'));
});

/** @param {string} selector */
function texts(selector) {
  return [...body.querySelectorAll(selector)].map((n) => n.textContent);
}

/**
 * @param {AssistantPayload} data
 * @param {{ name?: string, admin?: boolean }} [opts]
 */
function render(data, opts = {}) {
  return renderAssistant(
    body,
    {
      section: 'assistant',
      label: 'Assistant',
      ...(opts.name ? { name: opts.name } : {}),
      overview: overview(opts.admin ?? false),
      back: () => {},
    },
    () => Promise.resolve(data)
  );
}

/** @param {string} name @returns {HTMLElement} */
function item(name) {
  const found = [
    .../** @type {NodeListOf<HTMLElement>} */ (body.querySelectorAll('.settings-item')),
  ].find((node) => node.dataset.name === name);
  if (!found) throw new Error(`no item ${name}`);
  return found;
}

describe('reachesLine', () => {
  test('server phrases, then no machine writes', () => {
    expect(
      reachesLine(
        helper({
          reaches: ['the channel database', 'channel reads'],
          no_machine_writes: 'No machine writes',
        })
      )
    ).toBe('Reaches: the channel database, channel reads. No machine writes.');
  });

  test('write-switch actions carry the follows phrase', () => {
    expect(
      reachesLine(
        helper({
          write_switch: ['Python runs'],
          follows_write_switch: 'which follow the write switch',
        })
      )
    ).toBe('Reaches: Python runs, which follow the write switch.');
  });

  test('reads and writes together, writes last', () => {
    expect(
      reachesLine(
        helper({
          reaches: ['the logbook'],
          write_switch: ['channel writes', 'Python runs'],
          follows_write_switch: 'which follow the write switch',
        })
      )
    ).toBe('Reaches: the logbook, channel writes, Python runs, which follow the write switch.');
  });

  test('a helper reaching nothing states only that it makes no machine writes', () => {
    expect(reachesLine(helper({ no_machine_writes: 'No machine writes' }))).toBe(
      'No machine writes.'
    );
  });
});

describe('renderAssistant', () => {
  test('group heads come from the payload line and the three groups', async () => {
    await render(payload());
    expect(texts('.ghead')).toEqual(['Instructions, read every session', 'Helpers', 'Skills']);
  });

  test('instruction pieces show name and audience line, body quoted only when opened', async () => {
    await render(payload());
    const facility = item('facility');
    expect(facility.querySelector('.lbl')?.textContent).toBe('facility');
    expect(facility.querySelector('.val')?.textContent).toBe('every login');
    const panel = /** @type {HTMLElement} */ (facility.querySelector('.settings-open'));
    expect(panel.hidden).toBe(true);
    /** @type {HTMLElement} */ (facility.querySelector('button.row')).click();
    expect(panel.hidden).toBe(false);
    const pre = /** @type {HTMLElement} */ (panel.querySelector('pre.mono'));
    expect(pre.textContent).toBe('Times in local time.\nCurrents in A.');
    expect(facility.querySelector('button.row')?.getAttribute('aria-expanded')).toBe('true');
    /** @type {HTMLElement} */ (facility.querySelector('button.row')).click();
    expect(panel.hidden).toBe(true);
  });

  test('bodies are quoted as text, never parsed as markup', async () => {
    await render(payload());
    const pre = /** @type {HTMLElement} */ (item('safety').querySelector('pre'));
    expect(pre.textContent).toBe('Read back after <b>every</b> write.');
    expect(pre.querySelector('b')).toBeNull();
  });

  test('helpers show description, Reaches line and On when opened', async () => {
    await render(payload());
    const finder = item('channel-finder');
    expect(finder.querySelector('.val')?.textContent).toBe(
      'Finds channels by name, device or signal'
    );
    expect(finder.querySelector('.reaches')?.textContent).toBe(
      'Reaches: the channel database, channel reads and archived history. No machine writes.'
    );
    expect(finder.querySelector('.settings-open .state')?.textContent).toBe('On');
    expect(item('pyat-specialist').querySelector('.reaches')?.textContent).toBe(
      'Reaches: Python runs, which follow the write switch.'
    );
  });

  test('skills read On, and a skill this login turned on is marked', async () => {
    await render(payload());
    expect(item('diagnose').querySelector('.state')?.textContent).toBe('On');
    expect(item('session-report').querySelector('.state')?.textContent).toBe('On, this login only');
    expect(item('diagnose').querySelector('.val')?.textContent).toBe('Structured fault diagnosis');
  });

  test('skills are exactly the render’s: the settings-editing skill appears only when the render has it', async () => {
    const data = payload();
    await render(data, { admin: false });
    expect(texts('.settings-item .lbl')).toContain('diagnose');
    expect(body.querySelector('[data-name="setup-mode"]')).toBeNull();

    data.skills.push({ name: 'setup-mode', description: 'Edit settings', login_only: null });
    await render(data, { admin: true });
    expect(body.querySelector('[data-name="setup-mode"]')).not.toBeNull();
  });

  test('there are no edit affordances: no inputs, toggles or other buttons than the openers', async () => {
    await render(payload());
    expect(body.querySelectorAll('input, select, textarea').length).toBe(0);
    const buttons = [...body.querySelectorAll('button')];
    expect(
      buttons.every((b) => b.classList.contains('row') && b.hasAttribute('aria-expanded'))
    ).toBe(true);
    expect(body.textContent).not.toMatch(/Edit|Add|Remove|proposed/);
  });

  test('a named helper is opened and brought into view', async () => {
    await render(payload(), { name: 'pyat-specialist' });
    expect(
      /** @type {HTMLElement} */ (item('pyat-specialist').querySelector('.settings-open')).hidden
    ).toBe(false);
    expect(
      /** @type {HTMLElement} */ (item('channel-finder').querySelector('.settings-open')).hidden
    ).toBe(true);
  });

  test('a named skill does not throw and the page still draws', async () => {
    await render(payload(), { name: 'diagnose' });
    expect(item('diagnose')).toBeTruthy();
  });

  test('empty groups are omitted', async () => {
    await render({
      label: 'Assistant',
      instructions: { line: 'read every session', items: [] },
      helpers: [],
      skills: [],
    });
    expect(texts('.ghead')).toEqual([]);
  });

  test('a failed read shows one muted line', async () => {
    await renderAssistant(
      body,
      { section: 'assistant', label: 'Assistant', overview: overview(false), back: () => {} },
      () => Promise.reject(new Error('HTTP 500'))
    );
    expect(texts('.line.sec')).toEqual(['Assistant unavailable.']);
  });

  test('a body removed while loading is left alone', async () => {
    /** @type {(v: AssistantPayload) => void} */
    let resolve = () => {};
    const pending = renderAssistant(
      body,
      { section: 'assistant', label: 'Assistant', overview: overview(false), back: () => {} },
      () => new Promise((r) => (resolve = r))
    );
    body.remove();
    resolve(payload());
    await pending;
    expect(body.querySelector('.ghead')).toBeNull();
  });
});
