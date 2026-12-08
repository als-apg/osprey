// @ts-check
/**
 * Unit tests for the settings page's Checks detail (settings-page/checks.js):
 *   npx vitest run tests/interfaces/web_terminal/settings-page/checks.test.mjs
 *
 * Values are text; a check its switch turned off reads amber for every login;
 * only the admin, while the server lets the switches move, gets switch rows.
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

import { createSettingsPage } from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/page.js';
import { drawChecks } from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/checks.js';
import {
  _resetSafetySwitchesForTest,
  refreshSafetySwitches,
} from '../../../../src/osprey/interfaces/web_terminal/static/js/safety-switches.js';
import { setChatNoticeSink } from '../../../../src/osprey/interfaces/web_terminal/static/js/chat-events.js';

/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/checks.js').ChecksPayload} ChecksPayload */
/** @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/safety-switches.js').SafetySwitch} SafetySwitch */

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
    },
    watchdog: {
      label: 'Watchdog',
      on: watchdog,
      value: watchdog ? null : 'off',
      meaning: 'watches for attempts to get past a check',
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
  test('intro, then limits, code review and watchdog as text', () => {
    drawChecks(body, payload());
    expect(texts(':scope > .line')).toEqual(payload().intro);
    expect(texts('.settings-check > .row .lbl')).toEqual(['Limits', 'Code review', 'Watchdog']);
    expect(texts('.settings-check > .row .val')).toEqual([
      'on; channels not in the table are written without a range check',
      'off',
      'off; watches for attempts to get past a check',
    ]);
    expect(body.querySelector('input, select, textarea, [data-switch]')).toBeNull();
  });

  test('a check off in the render reads amber', () => {
    drawChecks(body, payload({ limits: false }));
    expect(check('limits').querySelector('.val')?.classList.contains('warn')).toBe(true);
    expect(check('code-review').querySelector('.val')?.classList.contains('warn')).toBe(true);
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
    expect(check('watchdog').querySelector('.val')?.textContent).toBe(
      'on; watches for attempts to get past a check'
    );
  });

  test('flag reads as flags it; rules that cannot be read are left out', () => {
    const data = payload({ review: true });
    data.code_review.level.value = 'flag';
    drawChecks(body, data, { rules: null });
    expect(texts('.row .val', check('code-review'))).toContain('flags it');
    expect(check('code-review').querySelector('pre')).toBeNull();
  });

  test('a check off live reads amber with who and when, for any login', () => {
    drawChecks(body, payload({ review: true, watchdog: true }), {
      live: {
        switches: [
          sw('watchdog', 'Safety watchdog', false),
          sw('code_review', 'Code review', true),
        ],
        canChange: false,
      },
      admin: false,
    });
    const watchdog = check('watchdog');
    expect(watchdog.querySelector('.val')?.classList.contains('warn')).toBe(true);
    const off = watchdog.querySelector('.live-off');
    expect(off?.classList.contains('warn')).toBe(true);
    expect(off?.textContent).toMatch(/^Safety watchdog is off in this terminal by carol at /);
    expect(check('code-review').querySelector('.live-off')).toBeNull();
    expect(body.querySelector('[data-switch], input')).toBeNull();
  });

  test('a regular login sees no switch controls even when the server allows moves', () => {
    drawChecks(body, payload({ review: true, watchdog: true }), {
      live: { switches: [sw('watchdog', 'Safety watchdog', true)], canChange: true },
      admin: false,
    });
    expect(body.querySelector('[data-switch], input')).toBeNull();
  });

  test('the admin gets each switch under its check, live', () => {
    drawChecks(body, payload({ review: true, watchdog: true }), {
      live: {
        switches: [sw('watchdog', 'Safety watchdog', true), sw('code_review', 'Code review', true)],
        canChange: true,
      },
      admin: true,
    });
    const toggle = /** @type {HTMLInputElement} */ (
      check('watchdog').querySelector('[data-switch="watchdog"] input')
    );
    expect(toggle.disabled).toBe(false);
    expect(check('code-review').querySelector('[data-switch="code_review"]')).not.toBeNull();
    expect(check('limits').querySelector('[data-switch]')).toBeNull();
    expect(body.textContent).not.toContain('Set by your deployment admin');
  });

  test('the admin without leave to move the switches gets none', () => {
    drawChecks(body, payload({ watchdog: true }), {
      live: { switches: [sw('watchdog', 'Safety watchdog', true)], canChange: false },
      admin: true,
    });
    expect(body.querySelector('[data-switch]')).toBeNull();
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
      switches: [sw('watchdog', 'Safety watchdog', true), sw('code_review', 'Code review', true)],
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
          search: { channels: [], permissions: [], helpers: [], skills: [] },
        }),
    });
    await page.show({ section: 'checks' });
    await vi.waitFor(() => expect(mount.querySelector('.settings-check')).not.toBeNull());
    return { mount, page };
  }

  test('rules are quoted and the rules file path is never shown', async () => {
    const { mount } = await open(false);
    expect(mount.querySelector('pre.mono')?.textContent).toContain('Refuse a script');
    expect(mount.textContent).not.toContain('prompts/review.md');
  });

  test('a change frame re-draws the detail with the live state', async () => {
    const { mount } = await open(false);
    expect(mount.querySelector('.live-off')).toBeNull();
    switches.switches[0] = sw('watchdog', 'Safety watchdog', false);
    await refreshSafetySwitches();
    expect(check('watchdog', mount).querySelector('.live-off')?.textContent).toContain(
      'Safety watchdog is off'
    );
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
    switches.switches[0] = sw('watchdog', 'Safety watchdog', false);
    await refreshSafetySwitches();
    expect(mount.childElementCount).toBe(0);
  });
});
