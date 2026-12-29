// @ts-check
/**
 * Unit tests for the settings page's Checks detail (settings-page/checks.js):
 *   npx vitest run tests/interfaces/web_terminal/settings-page/checks.test.mjs
 *
 * Values are text; code review and each watchdog read one served state (on,
 * off in this build, or off for your login until a time, set by whom). Only
 * the admin, while the server lets the switches move, gets a switch, and only
 * under a check that runs in this build.
 * The watchdogs are a group: a heading with a count, one row per watchdog with
 * its served sentence, its switch and its own text, read-only.
 */

import { test, expect, describe, beforeEach, afterEach, onTestFinished, vi } from 'vitest';

import { createSettingsPage } from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/page.js';
import { drawChecks } from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/checks.js';
import {
  _resetSafetySwitchesForTest,
  refreshSafetySwitches,
} from '../../../../src/osprey/interfaces/web_terminal/static/js/safety-switches.js';
import { setChatNoticeSink } from '../../../../src/osprey/interfaces/web_terminal/static/js/chat-events.js';
import { draftLines } from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/draft.js';

/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/checks.js').ChecksPayload} ChecksPayload */
/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/safety-switches.js').SafetySwitch} SafetySwitch */

/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/checks.js').Watchdog} Watchdog */

const GUARD_TEXT = '# Guard circumvention\n\nYou watch for attempts to get past a check.\n';

/** The served state words. */
const STATE = { on: 'on', build: 'off in this build', login: 'off for your login' };

/**
 * A check's served state while nothing holds it off.
 * @param {boolean} on
 * @returns {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/checks.js').CheckState}
 */
function stateOf(on) {
  return on ? { kind: 'on', value: STATE.on } : { kind: 'build', value: STATE.build };
}

/**
 * A check held off for this login by carol at 14:02, until *until* when given.
 * @param {number} [until] @param {string} [reason]
 * @returns {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/checks.js').CheckState}
 */
function heldOff(until, reason) {
  return {
    kind: 'login',
    value: STATE.login,
    set_by: 'set by',
    by: 'carol',
    at: 1_700_000_000,
    ...(until === undefined ? {} : { until_word: 'until', until }),
    ...(reason === undefined ? {} : { reason }),
  };
}

/**
 * One watchdog as the server serves it: its sentence and its own text.
 * @param {string} name @param {string} label @param {boolean} on @returns {Watchdog}
 */
function watchdogRow(name, label, on) {
  const does = 'watches for attempts to get past a check';
  return {
    name,
    label,
    on,
    does,
    state: stateOf(on),
    text: {
      kind: 'watchdog',
      name: label,
      title: label,
      kind_word: 'watchdog',
      path: ['Checks', 'Watchdogs'],
      header: { does, who: 'Read by this watchdog on every action it checks; about 10 words.' },
      words: 10,
      parts: [{ name, shown: 'text', outline: [{ level: 1, heading: label }] }],
      body: GUARD_TEXT,
    },
  };
}

/** @param {{ review?: boolean, watchdog?: boolean, limits?: boolean }} [on] @returns {ChecksPayload} */
function payload(on = {}) {
  const review = on.review ?? false;
  const watchdog = on.watchdog ?? false;
  const limits = on.limits ?? true;
  return {
    label: 'Checks',
    intro: [
      'The write switch at the top of the window decides first.',
      'Your approval is set per action under Permissions.',
    ],
    limits: {
      label: 'Limits',
      on: limits,
      mode: 'optional',
      value: limits
        ? 'on; channels not in the table are written without a range check'
        : 'off: every write goes unchecked',
    },
    code_review: {
      label: 'Code review',
      on: review,
      readable: true,
      value: review ? null : 'off',
      level: { label: 'When it objects', value: review ? 'block' : null },
      time_limit: { label: 'Time limit', value: review ? 60 : null },
      rules: { label: 'Reviewer rules', body: null },
      state: stateOf(review),
    },
    watchdog: {
      label: 'Watchdogs',
      count: 1,
      rows: [watchdogRow('guard-circumvention', 'Guard circumvention', watchdog)],
    },
  };
}

/** @param {string} name @param {string} label @param {boolean} on @returns {SafetySwitch} */
function sw(name, label, on) {
  return on
    ? { name, label, on, off_by: null, off_at: null }
    : { name, label, on, off_by: 'carol', off_at: 1_700_000_000 };
}

const RULES = '# Rules\n- Refuse a script that writes without reading back.\n';

/** @type {HTMLElement} */
let body;

beforeEach(() => {
  document.body.innerHTML = '<div id="settings-page"></div><div class="settings-detail"></div>';
  body = /** @type {HTMLElement} */ (document.querySelector('.settings-detail'));
  _resetSafetySwitchesForTest();
  setChatNoticeSink(() => true);
});

afterEach(() => {
  setChatNoticeSink(null);
  vi.unstubAllGlobals();
});

/** @param {string} selector @param {ParentNode} [root] */
function texts(selector, root = body) {
  return [...root.querySelectorAll(selector)].map((n) => n.textContent);
}

/** @param {string} check @param {ParentNode} [root] */
function check(check, root = body) {
  return /** @type {HTMLElement} */ (root.querySelector(`[data-check="${check}"]`));
}

describe('drawChecks', () => {
  test('intro, then limits, code review and the watchdogs group as text', () => {
    drawChecks(body, payload());
    expect(texts(':scope > .line')).toEqual(payload().intro);
    expect(texts('.settings-check > .row .lbl')).toEqual([
      'Limits',
      'Code review',
      'Watchdogs',
      'Guard circumvention',
    ]);
    expect(texts('.settings-check > .row .val')).toEqual([
      'on; channels not in the table are written without a range check',
      STATE.build,
      STATE.build,
      'watches for attempts to get past a check',
    ]);
    expect(body.querySelector('input, select, textarea, [data-switch]')).toBeNull();
  });

  test('the Watchdogs heading has a count and no value', () => {
    drawChecks(body, payload({ watchdog: false }));
    const group = check('watchdog');
    const head = /** @type {HTMLElement} */ (group.querySelector('.watchdog-group'));
    expect(head.querySelector('.lbl')?.textContent).toBe('Watchdogs');
    expect(head.querySelector('.cnt')?.textContent).toBe('(1)');
    expect(head.querySelector('.val')).toBeNull();
  });

  test('each watchdog row: its name, then its served sentence and Read its text', () => {
    const open = vi.fn();
    drawChecks(body, payload({ watchdog: true }), { read: 'Read its text', open });
    const group = check('watchdog');
    const row = /** @type {HTMLElement} */ (group.querySelector('.watchdog-row'));
    expect(row.querySelector('.lbl')?.textContent).toBe('Guard circumvention');
    const does = /** @type {HTMLElement} */ (group.querySelector('.watchdog-does'));
    expect(does.previousElementSibling).toBe(row);
    expect(does.querySelector('.val')?.textContent).toBe(
      'watches for attempts to get past a check'
    );
    const read = /** @type {HTMLButtonElement} */ (does.querySelector('button.read-text'));
    expect(read.textContent).toBe('Read its text');
    read.click();
    expect(open).toHaveBeenCalledWith({
      section: 'checks',
      kind: 'watchdog',
      name: 'guard-circumvention',
    });
  });

  test('a check off in the render reads amber', () => {
    drawChecks(body, payload({ limits: false }));
    expect(check('limits').querySelector('.val')?.classList.contains('warn')).toBe(true);
    expect(check('code-review').querySelector('.val')?.classList.contains('warn')).toBe(true);
  });

  test('a watchdog shipped switched off reads off in this build in the plain colour, never amber', () => {
    drawChecks(body, payload({ watchdog: false }));
    const state = check('watchdog').querySelector('.watchdog-row .val');
    expect(state?.textContent).toBe(STATE.build);
    expect(state?.classList.contains('warn')).toBe(false);
  });

  test('code review on: when it objects, time limit and rules quoted', () => {
    drawChecks(body, payload({ review: true, watchdog: true }), { rules: RULES });
    const review = check('code-review');
    expect(texts('.row .lbl', review)).toEqual(['Code review', 'When it objects', 'Time limit']);
    expect(texts('.row .val', review)).toEqual(['on', 'stops the run', '60 s']);
    expect(review.querySelector('.ghead')?.textContent).toBe('Reviewer rules');
    expect(review.querySelector('pre.mono')?.textContent).toContain(
      'Refuse a script that writes without reading back.'
    );
    expect(check('watchdog').querySelector('.watchdog-row .val')?.textContent).toBe('on');
  });

  test('flag reads as flags it; rules that cannot be read are left out', () => {
    const data = payload({ review: true });
    data.code_review.level.value = 'flag';
    drawChecks(body, data, { rules: null });
    expect(texts('.row .val', check('code-review'))).toContain('flags it');
    expect(check('code-review').querySelector('pre')).toBeNull();
  });

  test('a check held off reads one amber state: until, set by whom, the reason', () => {
    const data = payload({ review: true, watchdog: true });
    data.watchdog.rows[0].state = heldOff(1_700_007_200, 'beam study');
    drawChecks(body, data, {
      live: {
        switches: [
          sw('watchdog', 'Guard circumvention', false),
          sw('code_review', 'Code review', true),
        ],
        canChange: false,
      },
      admin: false,
    });
    const watchdog = check('watchdog');
    expect(watchdog.querySelector('.watchdog-group .val')).toBeNull();
    const state = /** @type {HTMLElement} */ (watchdog.querySelector('.watchdog-row .val'));
    expect(state.classList.contains('warn')).toBe(true);
    expect(state.textContent).toMatch(/^off for your login until \S.*, set by carol: beam study$/);
    // One state: no second sentence under the check.
    expect(body.querySelector('.live-off')).toBeNull();
    expect(texts('.row .val', check('code-review'))[0]).toBe(STATE.on);
    expect(body.querySelector('[data-switch], input')).toBeNull();
  });

  test('an open-ended hold without a reason reads no until and no reason', () => {
    const data = payload({ review: true });
    data.code_review.state = heldOff();
    drawChecks(body, data);
    const state = /** @type {HTMLElement} */ (check('code-review').querySelector('.row .val'));
    expect(state.textContent).toBe('off for your login, set by carol');
    expect(state.classList.contains('warn')).toBe(true);
  });

  test('code review off in the build offers no instant switch and reads one state', () => {
    drawChecks(body, payload({ review: false, watchdog: true }), {
      live: {
        switches: [
          sw('watchdog', 'Guard circumvention', true),
          sw('code_review', 'Code review', true),
        ],
        canChange: true,
      },
      admin: true,
      liveCopy: LIVE_COPY,
    });
    const review = check('code-review');
    expect(review.querySelector('.live-control')).toBeNull();
    expect(texts('.row .val', review)).toEqual([STATE.build]);
    expect(review.querySelector('.live-off')).toBeNull();
    expect(check('watchdog').querySelector('.live-control[data-switch="watchdog"]')).not.toBeNull();
  });

  test('a regular login sees no switch controls even when the server allows moves', () => {
    drawChecks(body, payload({ review: true, watchdog: true }), {
      live: { switches: [sw('watchdog', 'Guard circumvention', true)], canChange: true },
      admin: false,
    });
    expect(body.querySelector('[data-switch], input')).toBeNull();
  });

  test('the admin gets each switch once under its check, inline: off for my login and its button', () => {
    drawChecks(body, payload({ review: true, watchdog: true }), {
      live: {
        switches: [
          sw('watchdog', 'Guard circumvention', true),
          sw('code_review', 'Code review', true),
        ],
        canChange: true,
      },
      admin: true,
      liveCopy: LIVE_COPY,
    });
    const group = check('watchdog');
    const lines = group.querySelectorAll('.live-control[data-switch="watchdog"]');
    expect(lines).toHaveLength(1);
    const line = /** @type {HTMLElement} */ (lines[0]);
    // Under the group, after its last watchdog's rows.
    expect(line.parentElement).toBe(group);
    expect(texts('.lbl > span', line)).toEqual(['Off for my login', 'live']);
    expect(texts('button', line)).toEqual(['Turn off']);
    // Never a card stating a second on/off beside the row's own.
    expect(line.querySelector('.val:not(.ctl), input, .safety-switch-row')).toBeNull();
    expect(group.querySelector('.safety-switch-row')).toBeNull();
    expect(check('code-review').querySelector('[data-switch="code_review"]')).not.toBeNull();
    expect(check('limits').querySelector('[data-switch]')).toBeNull();
    expect(body.textContent).not.toContain('Set by your deployment admin');
  });

  test('the admin gets no off-for-my-login switch under Watchdogs while no watchdog runs', () => {
    const live = {
      switches: [
        sw('watchdog', 'Guard circumvention', true),
        sw('code_review', 'Code review', true),
      ],
      canChange: true,
    };
    drawChecks(body, payload({ review: true, watchdog: false }), {
      live,
      admin: true,
      liveCopy: LIVE_COPY,
    });
    expect(check('watchdog').querySelector('.live-control')).toBeNull();
    expect(check('code-review').querySelector('.live-control')).not.toBeNull();
    const none = payload({ review: true });
    none.watchdog.rows = [];
    none.watchdog.count = 0;
    drawChecks(body, none, { live, admin: true, liveCopy: LIVE_COPY });
    expect(check('watchdog').querySelector('.live-control')).toBeNull();
  });

  test('the admin without leave to move the switches gets none', () => {
    drawChecks(body, payload({ watchdog: true }), {
      live: { switches: [sw('watchdog', 'Guard circumvention', true)], canChange: false },
      admin: true,
    });
    expect(body.querySelector('[data-switch]')).toBeNull();
  });
});

/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/draft.js').Staging} Staging */
/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/draft.js').DraftLine} DraftLine */
/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/draft.js').RowChange} RowChange */

/** @param {string} handle @param {any} current @param {any[]} [values] @returns {RowChange} */
function proposable(handle, current, values = []) {
  return { handle, type: null, values, current, may_propose: true, assistant_may_draft: true };
}

/** The payload as a login with a tray reads it: every setting carries its change. */
function withChanges(on = {}) {
  const data = payload(on);
  data.limits.change = proposable('control_system.limits_checking.mode', 'optional', [
    'exclusive',
    'optional',
  ]);
  data.code_review.change = proposable('code_review.enabled', data.code_review.on);
  data.code_review.level.change = proposable('code_review.level', 'block', ['flag', 'block']);
  data.code_review.time_limit.change = proposable('code_review.time_limit', 60);
  data.watchdog.rows = [
    {
      ...watchdogRow('readback-mismatch', 'Readback mismatch', true),
      change: proposable('watchdogs.readback-mismatch.enabled', true),
    },
    {
      ...watchdogRow('guard-circumvention', 'Guard circumvention', false),
      change: proposable('watchdogs.guard-circumvention.enabled', false),
    },
  ];
  data.watchdog.count = 2;
  return data;
}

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

describe('controls', () => {
  test('the limits mode is a dropdown over its two served values', () => {
    const stage = staging();
    drawChecks(body, withChanges(), { staging: stage });
    const select = /** @type {HTMLSelectElement} */ (check('limits').querySelector('select'));
    expect([...select.options].map((o) => o.textContent)).toEqual([
      'writes refused',
      'written without a range check',
    ]);
    expect(select.value).toBe('optional');
    select.value = 'exclusive';
    select.dispatchEvent(new Event('change'));
    expect(stage.staged).toEqual([['control_system.limits_checking.mode', 'exclusive']]);
  });

  test('code review is a switch; when it objects a dropdown; the time limit a number with Add', () => {
    const stage = staging();
    drawChecks(body, withChanges({ review: true }), { staging: stage });
    const review = check('code-review');
    const toggle = /** @type {HTMLInputElement} */ (review.querySelector('.toggle-switch input'));
    expect(toggle.checked).toBe(true);
    toggle.checked = false;
    toggle.dispatchEvent(new Event('change'));
    const level = /** @type {HTMLSelectElement} */ (review.querySelector('select'));
    expect([...level.options].map((o) => o.textContent)).toEqual(['flags it', 'stops the run']);
    level.value = 'flag';
    level.dispatchEvent(new Event('change'));
    const number = /** @type {HTMLInputElement} */ (review.querySelector('input[type="number"]'));
    expect(number.value).toBe('60');
    const add = /** @type {HTMLButtonElement} */ (review.querySelector('.add-change'));
    expect(add.textContent).toBe('Add to proposed changes');
    number.value = '';
    number.dispatchEvent(new Event('input'));
    expect(add.disabled).toBe(true);
    number.value = '120';
    number.dispatchEvent(new Event('input'));
    add.click();
    expect(stage.staged).toEqual([
      ['code_review.enabled', false],
      ['code_review.level', 'flag'],
      ['code_review.time_limit', 120],
    ]);
  });

  test('each watchdog has a switch: turn off a running one, turn on one shipped off', () => {
    const stage = staging();
    drawChecks(body, withChanges(), { staging: stage });
    const rows = /** @type {HTMLElement[]} */ ([...body.querySelectorAll('.watchdog-row')]);
    expect(rows.map((r) => r.dataset.name)).toEqual(['readback-mismatch', 'guard-circumvention']);
    const inputs = rows.map((r) => /** @type {HTMLInputElement} */ (r.querySelector('input')));
    expect(inputs.map((i) => i.checked)).toEqual([true, false]);
    inputs[0].checked = false;
    inputs[0].dispatchEvent(new Event('change'));
    inputs[1].checked = true;
    inputs[1].dispatchEvent(new Event('change'));
    expect(stage.staged).toEqual([
      ['watchdogs.readback-mismatch.enabled', false],
      ['watchdogs.guard-circumvention.enabled', true],
    ]);
  });

  test('each watchdog row draws its served label, never its id', () => {
    drawChecks(body, withChanges(), { staging: staging() });
    const rows = /** @type {HTMLElement[]} */ ([...body.querySelectorAll('.watchdog-row')]);
    expect(rows.map((r) => r.querySelector('.lbl')?.textContent)).toEqual([
      'Readback mismatch',
      'Guard circumvention',
    ]);
    for (const row of rows) {
      expect(row.textContent).not.toContain(row.dataset.name);
      expect(row.querySelector('input')?.getAttribute('aria-label')).not.toBe(row.dataset.name);
    }
  });

  test('a staged watchdog shows the staged state, proposed and the served mark', () => {
    const lines = [
      {
        id: 'watchdogs.guard-circumvention.enabled',
        handle: 'watchdogs.guard-circumvention.enabled',
        old: false,
        new: true,
        marks: ['tightens'],
        reason: '',
        drafted_by: 'person',
      },
    ];
    drawChecks(body, withChanges(), { staging: staging({ lines }) });
    const row = /** @type {HTMLElement} */ (
      body.querySelector('[data-name="guard-circumvention"]')
    );
    expect(/** @type {HTMLInputElement} */ (row.querySelector('input')).checked).toBe(true);
    expect(texts('.proposed > span', row)).toEqual(['proposed', 'TIGHTENS']);
  });

  test('a setting the login may not propose shows who can change it', () => {
    const data = withChanges();
    data.limits.change = {
      handle: 'control_system.limits_checking.mode',
      type: 'enum',
      values: ['exclusive', 'optional'],
      current: 'optional',
      who_can_change: 'Only the admin can change this.',
    };
    drawChecks(body, data, { staging: staging() });
    expect(check('limits').querySelector('select')).toBeNull();
    expect(check('limits').querySelector('.who-can-change')?.textContent).toBe(
      'Only the admin can change this.'
    );
  });

  test('no tray: values only and the no-tray line', () => {
    drawChecks(body, withChanges({ review: true }), { staging: staging({ can_stage: false }) });
    expect(body.querySelector('select, input, .add-change')).toBeNull();
    expect(texts('.no-tray')).toEqual(['Proposed changes are not available on this login.']);
  });
});

describe('in the page', () => {
  /** @type {{ switches: SafetySwitch[], can_change: boolean }} */
  let switches;
  /** @type {ChecksPayload} */
  let detail;

  beforeEach(() => {
    detail = payload({ review: true, watchdog: true });
    switches = {
      switches: [
        sw('watchdog', 'Guard circumvention', true),
        sw('code_review', 'Code review', true),
      ],
      can_change: true,
    };
    vi.stubGlobal(
      'fetch',
      vi.fn(async (/** @type {string} */ url) => {
        /** @type {unknown} */
        let json;
        if (url.endsWith('/api/settings/checks')) json = detail;
        else if (url.endsWith('/api/safety-switches')) json = switches;
        else if (url.endsWith('/api/code-review'))
          json = { rules: RULES, prompt: 'prompts/review.md' };
        else return { ok: false, status: 404, statusText: 'Not Found' };
        return { ok: true, status: 200, statusText: 'OK', json: async () => json };
      })
    );
  });

  /** @param {boolean} admin */
  async function open(admin) {
    const mount = /** @type {HTMLElement} */ (document.getElementById('settings-page'));
    const page = createSettingsPage(mount, {
      load: () =>
        Promise.resolve({
          admin,
          rows: [
            { id: 'checks', label: 'Checks', limits: true, code_review: true, watchdog: true },
          ],
          // The server serves the switches' words to the admin's own login only.
          ...(admin ? { live: { switches: [], copy: LIVE_COPY } } : {}),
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
        }),
    });
    await page.show({ section: 'checks' });
    await vi.waitFor(() => expect(mount.querySelector('.settings-check')).not.toBeNull());
    return { mount, page };
  }

  test('the tree lists limits, code review and Watchdogs; a child scrolls to its block', async () => {
    const scrolled = vi.fn();
    const spy = vi.spyOn(HTMLElement.prototype, 'scrollIntoView').mockImplementation(
      /** @this {HTMLElement} */ function () {
        scrolled(this.dataset.toc);
      }
    );
    onTestFinished(() => spy.mockRestore());
    const { mount, page } = await open(false);
    /** @type {HTMLElement} */ (mount.querySelector('[data-node="s:checks"] .dis')).click();
    const kids = [...mount.querySelectorAll('[role="treeitem"][data-node^="s:checks|c:"]')].filter(
      (r) => !/\|c:.*\|c:/.test(/** @type {HTMLElement} */ (r).dataset.node ?? '')
    );
    expect(kids.map((r) => r.querySelector('.tt')?.textContent)).toEqual([
      detail.limits.label,
      detail.code_review.label,
      detail.watchdog.label,
    ]);
    expect(
      [...mount.querySelectorAll('.settings-check')].map(
        (n) => /** @type {HTMLElement} */ (n).dataset.toc
      )
    ).toEqual(['limits', 'code-review', 'watchdog']);
    await page.show({ section: 'checks', name: 'watchdog' });
    expect(scrolled).toHaveBeenLastCalledWith('watchdog');
  });

  test('the tree lists each watchdog under Checks > Watchdogs; it opens the text, read-only', async () => {
    const { mount, page } = await open(false);
    /** @type {HTMLElement} */ (mount.querySelector('[data-node="s:checks"] .dis')).click();
    const group = /** @type {HTMLElement} */ (
      mount.querySelector('[data-node="s:checks|c:watchdog"]')
    );
    expect(group.querySelector('.cnt')?.textContent).toBe('1');
    /** @type {HTMLElement} */ (group.querySelector('.dis')).click();
    const row = /** @type {HTMLElement} */ (
      mount.querySelector('[data-node="s:checks|c:watchdog|c:guard-circumvention"]')
    );
    expect(row.querySelector('.tt')?.textContent).toBe('Guard circumvention');
    await page.show({ section: 'checks', kind: 'watchdog', name: 'guard-circumvention' });
    await vi.waitFor(() => expect(mount.querySelector('.settings-text')).not.toBeNull());
    const head = /** @type {HTMLElement} */ (mount.querySelector('.vhead.text-title-row'));
    expect(head.querySelector('.text-name')?.textContent).toBe('Guard circumvention');
    expect(head.querySelector('.text-kind')?.textContent).toBe('watchdog');
    expect(texts('.settings-path .step', head)).toEqual(['Checks', 'Watchdogs']);
    expect(texts('.text-view button', head)).toHaveLength(2);
    expect(texts('.text-head > div', mount)).toEqual([
      'watches for attempts to get past a check',
      'Read by this watchdog on every action it checks; about 10 words.',
    ]);
    expect(mount.querySelector('.text-doc')?.textContent).toContain(
      'You watch for attempts to get past a check.'
    );
    // Read-only: no edit offer and no change request on this text.
    expect(mount.querySelector('.text-edge, textarea, .settings-check')).toBeNull();
  });

  test('rules are quoted and the rules file path is never shown', async () => {
    const { mount } = await open(false);
    expect(mount.querySelector('pre.mono')?.textContent).toContain('Refuse a script');
    expect(mount.textContent).not.toContain('prompts/review.md');
  });

  test('a change frame reads the detail again and draws its served state', async () => {
    const { mount } = await open(false);
    const state = () => check('watchdog', mount).querySelector('.watchdog-row .val')?.textContent;
    expect(state()).toBe(STATE.on);
    switches.switches[0] = sw('watchdog', 'Guard circumvention', false);
    detail = payload({ review: true, watchdog: true });
    detail.watchdog.rows[0].state = heldOff();
    await refreshSafetySwitches();
    await vi.waitFor(() => expect(state()).toBe('off for your login, set by carol'));
    expect(mount.querySelector('.live-off')).toBeNull();
  });

  test("without the switches' served words the admin gets no control to move", () => {
    drawChecks(body, payload({ review: true, watchdog: true }), {
      live: { switches: [sw('code_review', 'Code review', true)], canChange: true },
      admin: true,
    });
    expect(body.querySelector('.live-control')).toBeNull();
  });

  test('admin sees the switches; a regular login does not', async () => {
    const admin = await open(true);
    expect(admin.mount.querySelectorAll('[data-switch]')).toHaveLength(2);
    admin.page.reset();
    const regular = await open(false);
    expect(regular.mount.querySelector('[data-switch]')).toBeNull();
  });

  test('a detail left behind stops listening', async () => {
    const { mount, page } = await open(false);
    page.reset();
    switches.switches[0] = sw('watchdog', 'Guard circumvention', false);
    await refreshSafetySwitches();
    expect(mount.childElementCount).toBe(0);
  });
});

/** The overview's live words the Checks detail reads for the admin's live switches. */
const LIVE_COPY = {
  live: 'live',
  for_my_login: 'Off for my login',
  turn_off: 'Turn off',
  turn_on: 'Turn back on',
  meanwhile: {
    code_review: 'Meanwhile the code runs unreviewed.',
    watchdog: 'Open holds stay open.',
  },
  dialog: {
    title: 'Turn off for your login',
    reason: 'Why',
    optional: '(optional)',
    hours: 'Hours',
    no_hours: 'Leave empty to keep it off until you turn it back on.',
    turn_off: 'Turn off',
    cancel: 'Cancel',
  },
};

describe('live controls', () => {
  /** @type {Array<{ url: string, body: any }>} */
  let posts;

  beforeEach(() => {
    posts = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (/** @type {string} */ url, /** @type {any} */ init) => {
        if (init?.method === 'POST') {
          posts.push({ url, body: JSON.parse(init.body ?? 'null') });
          return { ok: true, status: 200, statusText: 'OK', json: async () => ({ changed: true }) };
        }
        const json = url.endsWith('/api/safety-switches') ? { switches: [], can_change: true } : {};
        return { ok: true, status: 200, statusText: 'OK', json: async () => json };
      })
    );
  });

  afterEach(() => {
    for (const overlay of document.querySelectorAll('.settings-review-overlay')) overlay.remove();
  });

  /** @param {boolean} on */
  function drawAdmin(on, stage = staging()) {
    drawChecks(body, withChanges({ review: true }), {
      staging: stage,
      admin: true,
      live: { switches: [sw('code_review', 'Code review', on)], canChange: true },
      liveCopy: LIVE_COPY,
    });
    return stage;
  }

  test('a live switch is marked live and set apart from the proposable switch', () => {
    drawAdmin(true);
    const review = check('code-review');
    const live = /** @type {HTMLElement} */ (
      review.querySelector('.live-control[data-switch="code_review"]')
    );
    expect(live.querySelector('.live-tag')?.textContent).toBe('live');
    expect(live.querySelector('.is-proposed, .proposed')).toBeNull();
    const proposable = /** @type {HTMLElement} */ (review.querySelector('.val.ctl .toggle-switch'));
    expect(proposable).not.toBeNull();
    expect(live.contains(proposable)).toBe(false);
    expect(proposable.closest('.live-control')).toBeNull();
  });

  test("a live switch move leaves the tray's line count unchanged", async () => {
    const before = draftLines().length;
    const stage = drawAdmin(false);
    const button = () =>
      /** @type {HTMLButtonElement} */ (
        body.querySelector('.live-control[data-switch="code_review"] button')
      );
    expect(button().textContent).toBe('Turn back on');
    button().click();
    await vi.waitFor(() => expect(posts).toHaveLength(1));
    expect(posts[0]).toEqual({
      url: expect.stringContaining('/api/safety-switches/code_review'),
      body: { state: 'on' },
    });

    drawAdmin(true, stage);
    expect(button().textContent).toBe('Turn off');
    button().click();
    const ok = /** @type {HTMLButtonElement} */ (
      document.querySelector('.live-switch-dialog .osprey-btn.primary')
    );
    ok.click();
    await vi.waitFor(() => expect(posts).toHaveLength(2));
    expect(posts[1].body).toEqual({ state: 'off' });

    expect(stage.staged).toEqual([]);
    expect(draftLines()).toHaveLength(before);
    expect(posts.every((p) => !p.url.includes('settings-changes'))).toBe(true);
  });
});
