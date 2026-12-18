// @ts-check
/**
 * Unit tests for the settings page's Assistant detail (settings-page/assistant.js):
 *   npx vitest run tests/interfaces/web_terminal/settings-page/assistant.test.mjs
 */

import { test, expect, describe, beforeEach } from 'vitest';

import {
  drawAssistant,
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
    tabs: {
      instructions: { label: 'Instructions', help: 'The text read every session.' },
      helpers: { label: 'Helpers', help: 'The helpers work is handed to.' },
      skills: { label: 'Skills', help: 'The skills the assistant may use.' },
      library: { help: 'Skills you may turn on for your login.' },
    },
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
  return {
    admin,
    rows: [],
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

/** The overview's frame words the Assistant screens read. */
const FRAME = {
  show_the_text: 'Show the text',
  formatted: 'Formatted',
  markdown: 'Markdown',
  read_its_text: 'Read its text',
};

/**
 * @param {AssistantPayload} data
 * @param {{ name?: string, kind?: string, part?: string, admin?: boolean, frame?: boolean,
 *   open?: (target: any) => void }} [opts]
 */
function render(data, opts = {}) {
  const seen = overview(opts.admin ?? false);
  if (opts.frame) seen.frame = /** @type {any} */ (FRAME);
  return renderAssistant(
    body,
    {
      section: 'assistant',
      label: 'Assistant',
      ...(opts.name ? { name: opts.name } : {}),
      ...(opts.kind ? { kind: opts.kind } : {}),
      ...(opts.part ? { part: opts.part } : {}),
      overview: seen,
      back: () => {},
    },
    () => Promise.resolve(data),
    opts.open ?? (() => {})
  );
}

/**
 * The payload with its whole texts: the Instructions holding both pieces, the
 * channel-finder helper's text and the diagnose skill's text.
 * @param {AssistantPayload} data
 * @returns {AssistantPayload}
 */
function withTexts(data) {
  /** @param {string} name */
  const part = (name) => ({
    name,
    title: null,
    shown: 'text',
    caption: {
      origin: null,
      only_with: null,
      absent: null,
      settings: [],
      fills: [],
      also_read_by: [],
    },
    mark: null,
    change: null,
    outline: [],
  });
  /** @param {string} kind @param {string} name @param {string[]} parts */
  const text = (kind, name, parts) => ({
    kind,
    name,
    title: name,
    kind_word: kind,
    path: ['Assistant'],
    header: {
      does: `What ${name} does.`,
      who: `Read by the readers of ${name} at the start; about 10 words.`,
    },
    words: 10,
    parts: parts.map(part),
  });
  data.instructions.items.push({
    name: 'finder-rules',
    description: 'helper rules',
    body: 'Find.',
  });
  return {
    ...data,
    captions: {
      also_read_by: 'also read by',
      not_here: 'not here, because',
      fills: 'filled in from',
    },
    texts: [
      text('instructions', 'Instructions', ['facility', 'safety']),
      text('helper', 'channel-finder', ['finder-rules']),
      text('skill', 'diagnose', []),
    ],
  };
}

/** The tabs whose panel is shown. */
function shownTabs() {
  return [.../** @type {NodeListOf<HTMLElement>} */ (body.querySelectorAll('.assistant-tab'))]
    .filter((panel) => !panel.hidden)
    .map((panel) => panel.dataset.tab);
}

/** @param {string} name @returns {HTMLElement} */
function item(name) {
  const found = [
    .../** @type {NodeListOf<HTMLElement>} */ (body.querySelectorAll('.settings-item')),
  ].find((node) => node.dataset.name === name);
  if (!found) throw new Error(`no item ${name}`);
  return found;
}

/** A skill the build leaves out, as the server serves it. @param {string} name */
function leftOut(name) {
  return {
    name,
    gap: {
      label: name,
      count: 1,
      reasons: ['this build does not include it'],
      line: `${name}: not here for this login.`,
    },
  };
}

describe('reachesLine', () => {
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
    expect(texts('.ghead > .t')).toEqual(['Instructions, read every session', 'Helpers', 'Skills']);
  });

  test('instruction pieces show name and audience line, and their text is not quoted in place', async () => {
    await render(payload());
    const facility = item('facility');
    expect(facility.querySelector('.lbl')?.textContent).toBe('facility');
    expect(facility.querySelector('.val')?.textContent).toBe('every login');
    expect(body.querySelector('pre, .settings-open, [aria-expanded]')).toBeNull();
    expect(body.textContent).not.toContain('Times in local time.');
  });

  test('helpers show description, Reaches line and On', async () => {
    await render(payload());
    const finder = item('channel-finder');
    expect(finder.querySelector('.val')?.textContent).toBe(
      'Finds channels by name, device or signal'
    );
    expect(finder.querySelector('.state')?.textContent).toBe('On');
    expect(texts('.reaches')).toEqual([
      'Reaches: the channel database, channel reads and archived history. No machine writes.',
      'Reaches: Python runs, which follow the write switch.',
    ]);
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

  test('a skill the build leaves out is a greyed row after the skills, with the served reason', async () => {
    const data = /** @type {any} */ (payload());
    data.captions = { not_here: 'not here for this login, because' };
    data.skills_left_out = [leftOut('setup-mode')];
    await render(data);
    const row = item('setup-mode');
    expect(row.classList.contains('left-out')).toBe(true);
    expect(row.querySelector('.lbl')?.textContent).toBe('setup-mode');
    expect(row.querySelector('.val')?.textContent).toBe(
      'not here for this login, because this build does not include it'
    );
    expect(row.querySelector('input, button, .state')).toBeNull();
    const names = texts('[data-tab="skills"] .settings-item .lbl');
    expect(names[names.length - 1]).toBe('setup-mode');
  });

  test('there are no edit affordances: no inputs, toggles or other buttons than Read its text', async () => {
    await render(withTexts(payload()), { frame: true });
    expect(body.querySelectorAll('input, select, textarea').length).toBe(0);
    const buttons = [...body.querySelectorAll('button')].filter(
      (b) => !b.closest('.osprey-seg') && !b.classList.contains('osprey-info')
    );
    expect(buttons.length).toBeGreaterThan(0);
    expect(buttons.every((b) => b.classList.contains('read-text'))).toBe(true);
    expect(body.textContent).not.toMatch(/Edit|Add|Remove|proposed/);
  });

  test('a named helper with no text of its own is brought into view in its tab', async () => {
    await render(payload(), { name: 'pyat-specialist' });
    expect(shownTabs()).toEqual(['helpers']);
    expect(item('pyat-specialist')).toBeTruthy();
  });

  test('empty groups are omitted', async () => {
    await render({
      label: 'Assistant',
      tabs: payload().tabs,
      instructions: { line: 'read every session', items: [] },
      helpers: [],
      skills: [],
    });
    expect(texts('.ghead > .t')).toEqual([]);
    expect(body.querySelector('.osprey-seg')).toBeNull();
  });

  test('one tab each for Instructions, Helpers and Skills, the first shown', async () => {
    await render(payload());
    const seg = /** @type {HTMLElement} */ (body.querySelector('.osprey-seg[role="tablist"]'));
    expect(texts('.osprey-seg button')).toEqual(['Instructions', 'Helpers', 'Skills']);
    expect(seg.querySelector('[aria-selected="true"]')?.textContent).toBe('Instructions');
    expect(shownTabs()).toEqual(['instructions']);
    /** @type {HTMLElement} */ (seg.querySelector('[data-value="skills"]')).click();
    expect(shownTabs()).toEqual(['skills']);
    expect(seg.querySelector('[aria-selected="true"]')?.textContent).toBe('Skills');
  });

  test('the tabs are a tablist: each tab controls its panel and the panel names its tab', async () => {
    await render(payload());
    const seg = /** @type {HTMLElement} */ (body.querySelector('.assistant-tabs'));
    expect(seg.getAttribute('role')).toBe('tablist');
    expect(seg.getAttribute('aria-label')).toBe('Assistant');
    const tabs = [.../** @type {NodeListOf<HTMLElement>} */ (seg.querySelectorAll('button'))];
    for (const tab of tabs) {
      expect(tab.getAttribute('role')).toBe('tab');
      expect(tab.hasAttribute('aria-pressed')).toBe(false);
      const panel = /** @type {HTMLElement} */ (
        document.getElementById(String(tab.getAttribute('aria-controls')))
      );
      expect(panel.getAttribute('role')).toBe('tabpanel');
      expect(panel.getAttribute('aria-labelledby')).toBe(tab.id);
      expect(panel.dataset.tab).toBe(tab.dataset.value);
    }
    expect(tabs.map((t) => t.getAttribute('aria-selected'))).toEqual(['true', 'false', 'false']);
    expect(tabs.map((t) => t.tabIndex)).toEqual([0, -1, -1]);
  });

  test('arrow keys, Home and End move between tabs, focus and select together', async () => {
    await render(payload());
    const seg = /** @type {HTMLElement} */ (body.querySelector('.assistant-tabs'));
    /** @param {string} value */
    const tab = (value) =>
      /** @type {HTMLElement} */ (seg.querySelector(`[data-value="${value}"]`));
    /** @param {string} key */
    const press = (key) =>
      /** @type {HTMLElement} */ (document.activeElement).dispatchEvent(
        new KeyboardEvent('keydown', { key, bubbles: true })
      );
    tab('instructions').focus();
    press('ArrowRight');
    expect(document.activeElement).toBe(tab('helpers'));
    expect(shownTabs()).toEqual(['helpers']);
    expect(tab('helpers').tabIndex).toBe(0);
    expect(tab('instructions').tabIndex).toBe(-1);
    press('End');
    expect(document.activeElement).toBe(tab('skills'));
    expect(shownTabs()).toEqual(['skills']);
    press('ArrowRight');
    expect(document.activeElement).toBe(tab('instructions'));
    press('ArrowLeft');
    expect(document.activeElement).toBe(tab('skills'));
    press('Home');
    expect(document.activeElement).toBe(tab('instructions'));
    expect(shownTabs()).toEqual(['instructions']);
    expect(tab('instructions').getAttribute('aria-selected')).toBe('true');
  });

  test('each tab title carries its "?" beside it, never inside a tab button', async () => {
    await render(payload());
    const tips = [...body.querySelectorAll('.ghead > .osprey-info')];
    expect(tips.map((t) => t.querySelector('.osprey-tip')?.textContent)).toEqual([
      'The text read every session.',
      'The helpers work is handed to.',
      'The skills the assistant may use.',
    ]);
    for (const tip of tips) {
      expect(tip.tagName).toBe('BUTTON');
      expect(tip.querySelector('.osprey-tip')?.getAttribute('role')).toBe('tooltip');
      expect(tip.hasAttribute('aria-expanded')).toBe(false);
    }
    expect(body.querySelector('.osprey-seg .osprey-info')).toBeNull();
  });

  test('a tab with nothing to show is not drawn', async () => {
    const data = payload();
    data.helpers = [];
    await render(data);
    expect(texts('.osprey-seg button')).toEqual(['Instructions', 'Skills']);
  });

  test('a search answer lands in its tab: the tab is selected before the entry opens', async () => {
    await render(payload(), { name: 'pyat-specialist', kind: 'helper' });
    expect(shownTabs()).toEqual(['helpers']);
    await render(payload(), { name: 'diagnose', kind: 'skill' });
    expect(shownTabs()).toEqual(['skills']);
  });

  test('a redraw keeps the tab shown', async () => {
    const data = payload();
    await render(data);
    /** @type {HTMLElement} */ (body.querySelector('.osprey-seg [data-value="helpers"]')).click();
    drawAssistant(body, data);
    expect(shownTabs()).toEqual(['helpers']);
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

describe('the screen a target selects', () => {
  test('Helpers alone shows the helpers list, without tabs', async () => {
    await render(withTexts(payload()), { kind: 'helper', frame: true });
    expect(body.querySelector('[role="tablist"]')).toBeNull();
    expect(texts('.ghead > .t')).toEqual(['Helpers']);
    expect(texts('.settings-item .lbl')).toEqual(['channel-finder', 'pyat-specialist']);
  });

  test('Skills alone shows the skills list, without tabs', async () => {
    await render(withTexts(payload()), { kind: 'skill', frame: true });
    expect(body.querySelector('[role="tablist"]')).toBeNull();
    expect(texts('.settings-item .lbl')).toEqual(['diagnose', 'session-report']);
  });

  test('the Instructions open in the text pane, whole', async () => {
    await render(withTexts(payload()), { kind: 'instructions', frame: true });
    const pane = /** @type {HTMLElement} */ (body.querySelector('.settings-text'));
    expect(pane.dataset.text).toBe('instructions:Instructions');
    expect(body.querySelector('[role="tablist"]')).toBeNull();
    expect(
      [...pane.querySelectorAll('.text-part')].map(
        (p) => /** @type {HTMLElement} */ (p).dataset.part
      )
    ).toEqual(['facility', 'safety']);
  });

  test('a helper by name opens its text', async () => {
    await render(withTexts(payload()), { kind: 'helper', name: 'channel-finder', frame: true });
    expect(/** @type {HTMLElement} */ (body.querySelector('.settings-text')).dataset.text).toBe(
      'helper:channel-finder'
    );
  });

  test('a helper’s text names itself in the title row over the pane', async () => {
    const head = document.createElement('div');
    head.className = 'vhead';
    head.innerHTML = '<div class="settings-path"><button class="back">Settings</button></div>';
    body.before(head);
    await render(withTexts(payload()), { kind: 'helper', name: 'channel-finder', frame: true });
    expect(head.querySelector('.text-name')?.textContent).toBe('channel-finder');
    expect(head.querySelector('.text-kind')?.textContent).toBe('helper');
    expect(head.querySelector('.text-view')).not.toBeNull();
  });

  test('a part with no name finds the text holding it', async () => {
    await render(withTexts(payload()), { kind: 'helper', part: 'finder-rules', frame: true });
    expect(/** @type {HTMLElement} */ (body.querySelector('.settings-text')).dataset.text).toBe(
      'helper:channel-finder'
    );
  });

  test('each row with a text reads "Read its text", which selects that text', async () => {
    /** @type {any[]} */
    const opened = [];
    await render(withTexts(payload()), { frame: true, open: (t) => opened.push(t) });
    /** @param {string} name */
    const read = (name) =>
      /** @type {HTMLButtonElement | null} */ (item(name).querySelector('button.read-text'));
    for (const name of ['facility', 'finder-rules', 'channel-finder', 'diagnose']) {
      expect(read(name)?.textContent).toBe('Read its text');
      read(name)?.click();
    }
    expect(read('pyat-specialist')).toBeNull();
    expect(read('session-report')).toBeNull();
    expect(opened).toEqual([
      { section: 'assistant', kind: 'instructions', part: 'facility' },
      { section: 'assistant', kind: 'helper', name: 'channel-finder', part: 'finder-rules' },
      { section: 'assistant', kind: 'helper', name: 'channel-finder' },
      { section: 'assistant', kind: 'skill', name: 'diagnose' },
    ]);
  });
});

/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/draft.js').Staging} Staging */
/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/draft.js').DraftLine} DraftLine */

describe('skill switches', () => {
  /**
   * @param {{ lines?: DraftLine[], can_stage?: boolean }} [over]
   * @returns {Staging & { staged: Array<[string, any]> }}
   */
  function staging(over = {}) {
    /** @type {Array<[string, any]>} */
    const staged = [];
    const lines = over.lines ?? [];
    return {
      changes: {
        admin: false,
        can_stage: over.can_stage ?? true,
        no_tray:
          over.can_stage === false ? 'Proposed changes are not available on this login.' : null,
        copy: {
          tray: { proposed: 'proposed', add: 'Add to proposed changes' },
          marks: { loosens: 'LOOSENS', tightens: 'TIGHTENS', acts_outside: 'acts outside OSPREY' },
        },
      },
      line: (handle) => lines.find((l) => l.handle === handle) ?? null,
      error: () => null,
      stage: (handle, value) => void staged.push([handle, value]),
      staged,
    };
  }

  const NO_FILE =
    'This login cannot keep choices of its own; it is shared, or its access level is decided at sign-in.';

  /** As a regular login with a tray reads it. */
  function regular() {
    const data = payload();
    data.skills[0].change = {
      handle: 'skills:diagnose',
      type: 'bool',
      values: [],
      current: true,
      who_can_change: 'Only the admin can change this.',
    };
    data.skills[1].change = {
      handle: 'person-skill:session-report',
      type: 'bool',
      values: [],
      current: true,
      may_propose: true,
    };
    data.skill_candidates = [
      {
        name: 'logbook-entry',
        change: {
          handle: 'person-skill:logbook-entry',
          type: 'bool',
          values: [],
          current: false,
          may_propose: true,
        },
      },
    ];
    return data;
  }

  test('a left-out skill offered to turn on is listed as that, never also greyed', () => {
    const data = /** @type {any} */ (regular());
    data.skills_left_out = [leftOut('logbook-entry'), leftOut('setup-mode')];
    drawAssistant(body, data, staging());
    const rows = [...body.querySelectorAll('[data-name="logbook-entry"]')];
    expect(rows).toHaveLength(1);
    expect(rows[0].classList.contains('left-out')).toBe(false);
    expect(item('setup-mode').classList.contains('left-out')).toBe(true);
    // Without a tray nothing is offered, so the skill reads greyed.
    drawAssistant(body, data, staging({ can_stage: false }));
    expect(item('logbook-entry').classList.contains('left-out')).toBe(true);
  });

  test('a regular login turns on a library skill for this login only', () => {
    const stage = staging();
    drawAssistant(body, regular(), stage);
    const row = item('logbook-entry');
    expect(row.querySelector('.reach')?.textContent).toBe('this login only');
    const input = /** @type {HTMLInputElement} */ (row.querySelector('input'));
    expect(input.checked).toBe(false);
    input.checked = true;
    input.dispatchEvent(new Event('change'));
    expect(stage.staged).toEqual([['person-skill:logbook-entry', true]]);
    expect(texts('.ghead > .t')).toContain('From the OSPREY library');
  });

  test('an every-login skill: no switch for a regular login, and who can change it', () => {
    drawAssistant(body, regular(), staging());
    const row = item('diagnose');
    expect(row.querySelector('input')).toBeNull();
    expect(row.querySelector('.state')?.textContent).toBe('On');
    expect(row.querySelector('.who-can-change')?.textContent).toBe(
      'Only the admin can change this.'
    );
  });

  test('the admin turns an every-login skill off for every login', () => {
    const data = regular();
    const change =
      /** @type {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/draft.js').RowChange} */ (
        data.skills[0].change
      );
    delete change.who_can_change;
    change.may_propose = true;
    const stage = staging();
    drawAssistant(body, data, stage);
    const row = item('diagnose');
    expect(row.querySelector('.reach')?.textContent).toBe('Off for every login');
    const input = /** @type {HTMLInputElement} */ (row.querySelector('input'));
    input.checked = false;
    input.dispatchEvent(new Event('change'));
    expect(stage.staged).toEqual([['skills:diagnose', false]]);
  });

  test('a staged skill reads proposed with the served mark', () => {
    const lines = [
      {
        id: 'person-skill:logbook-entry',
        handle: 'person-skill:logbook-entry',
        old: false,
        new: true,
        marks: [],
        reason: '',
        drafted_by: 'person',
      },
    ];
    drawAssistant(body, regular(), staging({ lines }));
    const row = item('logbook-entry');
    expect(/** @type {HTMLInputElement} */ (row.querySelector('input')).checked).toBe(true);
    expect(row.querySelector('.proposed')?.textContent).toBe('proposed');
  });

  test('a login with no file of its own: no switch, and why', () => {
    const data = regular();
    data.skill_candidates = [
      {
        name: 'logbook-entry',
        change: {
          handle: 'person-skill:logbook-entry',
          type: 'bool',
          values: [],
          current: false,
          who_can_change: 'Changed by the admin in the files.',
          person_file: false,
          person_file_reason: NO_FILE,
        },
      },
    ];
    drawAssistant(body, data, staging());
    const row = item('logbook-entry');
    expect(row.querySelector('input')).toBeNull();
    expect(row.querySelector('.who-can-change')?.textContent).toBe(NO_FILE);
  });

  test('no tray: no switches, no library list, and the no-tray line', () => {
    drawAssistant(body, regular(), staging({ can_stage: false }));
    expect(body.querySelector('input')).toBeNull();
    expect(texts('.ghead > .t')).not.toContain('From the OSPREY library');
    expect(texts('.no-tray')).toEqual(['Proposed changes are not available on this login.']);
  });
});
