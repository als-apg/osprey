// @ts-check
/**
 * Unit tests for the admin's own live switches (settings-page/live-switches.js):
 *   npx vitest run tests/interfaces/web_terminal/settings-page/live-switches.test.mjs
 *
 * The banner above the first screen names each check held off for the admin's
 * login, with the end time only when there is one and the reason only when one
 * was given; the Live switches detail turns a check off through the dialog
 * (reason and hours both optional) and back on, and lists the History. A
 * refused move shows the served sentence and leaves the switch as it was. A
 * regular login sees neither banner nor row, and nothing offers "All writes
 * off".
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

import { createSettingsPage } from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/page.js';
import '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/live-switches.js';
import {
  _resetSafetySwitchesForTest,
  refreshSafetySwitches,
} from '../../../../src/osprey/interfaces/web_terminal/static/js/safety-switches.js';
import { setChatNoticeSink } from '../../../../src/osprey/interfaces/web_terminal/static/js/chat-events.js';

const AT = 1_700_000_000;
const UNTIL = AT + 2 * 3600;

const COPY = {
  label: 'Live switches',
  help: 'Checks you turn off for your own login; a switch acts at once and is never a proposed change.',
  live: 'live',
  switches: { code_review: 'Code review', watchdog: 'Safety watchdog' },
  meanwhile: {
    code_review: "Meanwhile the assistant's Python and notebook code runs unreviewed.",
    watchdog: 'Open holds stay open.',
  },
  on: 'on',
  off: 'off',
  turn_off: 'Turn off',
  turn_on: 'Turn back on',
  dialog: {
    title: 'Turn off for your login',
    reason: 'Why',
    optional: '(optional)',
    hours: 'Hours',
    no_hours: 'Leave empty to keep it off until you turn it back on.',
    turn_off: 'Turn off',
    cancel: 'Cancel',
  },
  banner: {
    off: 'is off for your login',
    until: 'until',
    set_by: 'Set by',
    unreadable: 'The live switches could not be read, so every check is on.',
    bare_launch: 'On this machine a switch-off ends when the terminal restarts.',
  },
  refused: {
    unreachable: 'The live switches could not be reached, so nothing was changed.',
    unreadable: 'The live switches could not be read, so nothing was changed.',
  },
  history: {
    label: 'History',
    turned_off: 'turned off',
    turned_on: 'turned back on',
    came_back: 'came back on by itself',
    reason: 'reason',
    empty: 'no switch moves yet',
  },
};

/**
 * A switch as GET /api/safety-switches and the live row serve it.
 * @param {string} name
 * @param {{ on?: boolean, reason?: string | null, until?: number | null, unreadable?: boolean }} [over]
 */
function sw(name, over = {}) {
  const on = over.on ?? true;
  return {
    name,
    label: /** @type {Record<string, string>} */ (COPY.switches)[name],
    on,
    off_by: on ? null : 'carol',
    off_at: on ? null : AT,
    reason: on ? null : (over.reason ?? null),
    until: on ? null : (over.until ?? null),
    unreadable: over.unreadable ?? false,
  };
}

/** @type {{ switches: ReturnType<typeof sw>[], can_change: boolean }} */
let state;
/** @type {Array<{ url: string, body: any }>} */
let posts;
/** @type {Array<{ label: string, kind: string, says: string, state: string, by: string | null, at: number, reason: string | null, until: number | null }>} */
let history;
/** @type {{ status: number, detail: string } | null} */
let refuse;

beforeEach(() => {
  document.body.innerHTML = '<div id="settings-page"></div>';
  _resetSafetySwitchesForTest();
  setChatNoticeSink(() => true);
  state = { switches: [sw('code_review'), sw('watchdog')], can_change: true };
  posts = [];
  history = [];
  refuse = null;
  vi.stubGlobal(
    'fetch',
    vi.fn(async (/** @type {string} */ url, /** @type {any} */ init) => {
      if (init?.method === 'POST') {
        const body = JSON.parse(init.body ?? 'null');
        posts.push({ url, body });
        if (refuse) {
          return {
            ok: false,
            status: refuse.status,
            statusText: 'Refused',
            json: async () => ({ detail: refuse?.detail }),
          };
        }
        const name = decodeURIComponent(url.split('/').pop() ?? '');
        state.switches = state.switches.map((s) =>
          s.name === name
            ? sw(name, {
                on: body.state === 'on',
                reason: body.reason,
                until: body.hours ? UNTIL : null,
              })
            : s
        );
        return {
          ok: true,
          status: 200,
          statusText: 'OK',
          json: async () => ({ name, on: body.state === 'on', changed: true }),
        };
      }
      /** @type {unknown} */
      let json;
      if (url.endsWith('/api/safety-switches')) json = state;
      else if (url.endsWith('/api/live-switches/history')) json = { entries: history };
      else return { ok: false, status: 404, statusText: 'Not Found', json: async () => ({}) };
      return { ok: true, status: 200, statusText: 'OK', json: async () => json };
    })
  );
});

afterEach(() => {
  for (const overlay of document.querySelectorAll('.settings-review-overlay')) overlay.remove();
  setChatNoticeSink(null);
  vi.unstubAllGlobals();
});

/**
 * The first-screen payload as the admin (with switches) or a regular login reads it.
 * @param {boolean} admin
 */
function overview(admin) {
  const rows = [{ id: 'checks', label: 'Checks', limits: true, code_review: true, watchdog: true }];
  if (admin) {
    rows.push(
      /** @type {any} */ ({
        id: 'live-switches',
        label: COPY.label,
        takes_effect: 'live',
        switches: state.switches.map((s) => ({
          ...s,
          meanwhile: /** @type {Record<string, string>} */ (COPY.meanwhile)[s.name],
          live: COPY.live,
          takes_effect: 'live',
        })),
        copy: COPY,
        help: COPY.help,
      })
    );
  }
  const off = state.switches.filter((s) => !s.on);
  return {
    admin,
    rows,
    ...(admin
      ? {
          banner: off.length
            ? { off: off.map((s) => ({ label: s.label })), unreadable: null, bare_launch: null }
            : null,
        }
      : {}),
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

function mount() {
  return /** @type {HTMLElement} */ (document.getElementById('settings-page'));
}

/** @param {boolean} admin @param {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/page.js').SettingsTarget} [target] */
async function open(admin, target) {
  const data = overview(admin);
  const page = createSettingsPage(mount(), {
    load: () => Promise.resolve(/** @type {any} */ (data)),
  });
  await page.show(target ?? null);
  return page;
}

function banners() {
  return /** @type {HTMLElement[]} */ ([...mount().querySelectorAll('.settings-banner')]);
}

/** The switch-off dialog while it is up. */
function dialog() {
  return /** @type {HTMLElement | null} */ (
    document.querySelector('.settings-review-overlay .live-switch-dialog')
  );
}

/** @param {string} name */
function liveRow(name) {
  return /** @type {HTMLElement} */ (mount().querySelector(`.live-switch[data-switch="${name}"]`));
}

/** @param {string} name */
async function openDetail(name = 'code_review') {
  await open(true, { section: 'live-switches' });
  await vi.waitFor(() => expect(liveRow(name)).not.toBeNull());
}

/** A time, with the date before it when it is not today (the fixture's epoch is not). */
const TIME = '(?:\\w+ \\d+ )?\\d\\d:\\d\\d';

describe('banner', () => {
  test('a check turned off with an end time and no reason: until and set-by, nothing more', async () => {
    state.switches[0] = sw('code_review', { on: false, until: UNTIL });
    await open(true);
    const [banner, ...rest] = banners();
    expect(rest).toEqual([]);
    const text = banner.querySelector('.grow')?.textContent ?? '';
    expect(text).toMatch(
      new RegExp(
        `^Code review is off for your login until ${TIME}.*\\. Set by carol ${TIME}[^:]*\\.$`
      )
    );
    expect(text).not.toContain('reason');
  });

  test('open-ended with a reason: no until clause, the reason after a colon', async () => {
    state.switches[1] = sw('watchdog', { on: false, reason: 'noisy during the test shift' });
    await open(true);
    const text = banners()[0].querySelector('.grow')?.textContent ?? '';
    expect(text).toMatch(/^Safety watchdog is off for your login\. Set by carol /);
    expect(text).not.toContain('until');
    expect(text).toMatch(/: noisy during the test shift\.$/);
  });

  test('sits above the search box, with Turn back on and History', async () => {
    state.switches[0] = sw('code_review', { on: false });
    await open(true);
    const first = mount().firstElementChild;
    expect(first?.classList.contains('settings-banners')).toBe(true);
    expect(first?.nextElementSibling?.classList.contains('search')).toBe(true);
    const buttons = [...banners()[0].querySelectorAll('button')].map((b) => b.textContent);
    expect(buttons).toEqual(['Turn back on', 'History']);
  });

  test('nothing off: no banner', async () => {
    await open(true);
    expect(banners()).toEqual([]);
  });

  test('a regular login sees no banner and no Live switches row', async () => {
    await open(false);
    expect(banners()).toEqual([]);
    expect(mount().querySelector('[data-section="live-switches"]')).toBeNull();
  });

  test('the admin has the Live switches row on the first screen', async () => {
    await open(true);
    expect(mount().querySelector('[data-section="live-switches"] .lbl')?.textContent).toBe(
      'Live switches'
    );
  });

  test('a switch store that cannot be read says so', async () => {
    state.switches = [
      sw('code_review', { unreadable: true }),
      sw('watchdog', { unreadable: true }),
    ];
    await open(true);
    expect(banners().map((b) => b.textContent)).toEqual([COPY.banner.unreadable]);
  });

  test('Turn back on posts on; the frame re-read takes the banner away', async () => {
    state.switches[0] = sw('code_review', { on: false });
    await open(true);
    /** @type {HTMLButtonElement} */ (banners()[0].querySelector('button')).click();
    await vi.waitFor(() => expect(banners()).toEqual([]));
    expect(posts).toEqual([
      { url: expect.stringContaining('/api/safety-switches/code_review'), body: { state: 'on' } },
    ]);
  });

  test('a refused Turn back on shows the served sentence and the banner stays', async () => {
    state.switches[0] = sw('code_review', { on: false });
    await open(true);
    refuse = { status: 503, detail: COPY.refused.unreachable };
    /** @type {HTMLButtonElement} */ (banners()[0].querySelector('button')).click();
    await vi.waitFor(() =>
      expect(banners()[0]?.querySelector('[role="alert"]')?.textContent).toBe(
        COPY.refused.unreachable
      )
    );
    expect(banners()).toHaveLength(1);
    expect(state.switches[0].on).toBe(false);
  });

  test('a safety_switch frame redraws the banner', async () => {
    await open(true);
    expect(banners()).toEqual([]);
    state.switches[1] = sw('watchdog', { on: false });
    await refreshSafetySwitches();
    expect(banners()).toHaveLength(1);
    expect(banners()[0].textContent).toContain('Safety watchdog is off for your login');
  });

  test('History opens the Live switches detail', async () => {
    state.switches[0] = sw('code_review', { on: false });
    await open(true);
    /** @type {HTMLButtonElement} */ ([...banners()[0].querySelectorAll('button')][1]).click();
    await vi.waitFor(() => expect(mount().querySelector('.live-switch-history')).not.toBeNull());
  });
});

describe('Live switches detail', () => {
  test('each switch is marked live, never as a proposed change', async () => {
    await openDetail();
    for (const name of ['code_review', 'watchdog']) {
      const row = liveRow(name);
      expect(row.querySelector('.live-tag')?.textContent).toBe('live');
      expect(row.querySelector('.is-proposed, .proposed')).toBeNull();
    }
    expect(liveRow('code_review').textContent).not.toContain('code_review');
    expect(liveRow('code_review').querySelector('button')?.textContent).toBe('Turn off');
  });

  test('Turn off opens the dialog: Why and Hours both optional', async () => {
    await openDetail();
    /** @type {HTMLButtonElement} */ (liveRow('code_review').querySelector('button')).click();
    const box = /** @type {HTMLElement} */ (dialog());
    expect(box.getAttribute('role')).toBe('dialog');
    expect(box.querySelector('.settings-confirm-title')?.textContent).toBe(
      'Turn off for your login'
    );
    expect(box.textContent).toContain('Code review');
    expect(box.textContent).toContain(COPY.meanwhile.code_review);
    expect(box.textContent).toContain('Why');
    expect(box.textContent).toContain('(optional)');
    expect(box.textContent).toContain(COPY.dialog.no_hours);
    expect(box.querySelector('input[type="number"]')).not.toBeNull();
  });

  test('no reason and no hours: the move is just off, open-ended', async () => {
    await openDetail();
    /** @type {HTMLButtonElement} */ (liveRow('code_review').querySelector('button')).click();
    /** @type {HTMLButtonElement} */ (dialog()?.querySelector('.osprey-btn.primary'))?.click();
    await vi.waitFor(() => expect(posts).toHaveLength(1));
    expect(posts[0].body).toEqual({ state: 'off' });
    await vi.waitFor(() => expect(dialog()).toBeNull());
    await vi.waitFor(() =>
      expect(liveRow('code_review').querySelector('button')?.textContent).toBe('Turn back on')
    );
  });

  test('turned off in the detail, then < Settings: the first screen has the banner', async () => {
    await openDetail();
    /** @type {HTMLButtonElement} */ (liveRow('code_review').querySelector('button')).click();
    /** @type {HTMLButtonElement} */ (dialog()?.querySelector('.osprey-btn.primary'))?.click();
    await vi.waitFor(() => expect(dialog()).toBeNull());
    /** @type {HTMLButtonElement} */ (mount().querySelector('button.back')).click();
    await vi.waitFor(() => expect(banners()).toHaveLength(1));
    expect(banners()[0].textContent).toContain('Code review is off for your login');
  });

  test('reopened after a move, the detail shows the switch as it is now', async () => {
    await openDetail();
    /** @type {HTMLButtonElement} */ (liveRow('code_review').querySelector('button')).click();
    /** @type {HTMLButtonElement} */ (dialog()?.querySelector('.osprey-btn.primary'))?.click();
    await vi.waitFor(() => expect(dialog()).toBeNull());
    /** @type {HTMLButtonElement} */ (mount().querySelector('button.back')).click();
    await vi.waitFor(() => expect(banners()).toHaveLength(1));
    /** @type {HTMLButtonElement} */ ([...banners()[0].querySelectorAll('button')][1]).click();
    await vi.waitFor(() =>
      expect(liveRow('code_review')?.querySelector('button')?.textContent).toBe('Turn back on')
    );
  });

  test('a move that never reaches the server says the served unreachable sentence', async () => {
    await openDetail();
    const served = /** @type {any} */ (globalThis.fetch);
    vi.stubGlobal(
      'fetch',
      vi.fn(async (/** @type {string} */ url, /** @type {any} */ init) => {
        if (init?.method === 'POST') throw new TypeError('Failed to fetch');
        return served(url, init);
      })
    );
    /** @type {HTMLButtonElement} */ (liveRow('code_review').querySelector('button')).click();
    /** @type {HTMLButtonElement} */ (dialog()?.querySelector('.osprey-btn.primary'))?.click();
    await vi.waitFor(() =>
      expect(dialog()?.querySelector('[role="alert"]')?.textContent).toBe(COPY.refused.unreachable)
    );
    expect(state.switches[0].on).toBe(true);
  });

  test('a reason and hours go with the move', async () => {
    await openDetail();
    /** @type {HTMLButtonElement} */ (liveRow('code_review').querySelector('button')).click();
    const box = /** @type {HTMLElement} */ (dialog());
    const reason = /** @type {HTMLInputElement} */ (box.querySelector('.live-switch-reason'));
    reason.value = '  slow reviews today  ';
    const hours = /** @type {HTMLInputElement} */ (box.querySelector('input[type="number"]'));
    hours.value = '2';
    hours.dispatchEvent(new Event('input'));
    /** @type {HTMLButtonElement} */ (box.querySelector('.osprey-btn.primary')).click();
    await vi.waitFor(() => expect(posts).toHaveLength(1));
    expect(posts[0].body).toEqual({ state: 'off', reason: 'slow reviews today', hours: 2 });
  });

  test('hours that are not a positive number keep Turn off disabled', async () => {
    await openDetail();
    /** @type {HTMLButtonElement} */ (liveRow('code_review').querySelector('button')).click();
    const box = /** @type {HTMLElement} */ (dialog());
    const hours = /** @type {HTMLInputElement} */ (box.querySelector('input[type="number"]'));
    const ok = /** @type {HTMLButtonElement} */ (box.querySelector('.osprey-btn.primary'));
    hours.value = '0';
    hours.dispatchEvent(new Event('input'));
    expect(ok.disabled).toBe(true);
    hours.value = '';
    hours.dispatchEvent(new Event('input'));
    expect(ok.disabled).toBe(false);
  });

  test('a refused off (409) shows the served sentence in the dialog; the switch stays on', async () => {
    await openDetail();
    refuse = { status: 409, detail: COPY.refused.unreadable };
    /** @type {HTMLButtonElement} */ (liveRow('code_review').querySelector('button')).click();
    /** @type {HTMLButtonElement} */ (dialog()?.querySelector('.osprey-btn.primary'))?.click();
    await vi.waitFor(() =>
      expect(dialog()?.querySelector('[role="alert"]')?.textContent).toBe(COPY.refused.unreadable)
    );
    expect(liveRow('code_review').querySelector('button')?.textContent).toBe('Turn off');
    expect(state.switches[0].on).toBe(true);
  });

  test('Cancel and Escape close the dialog and post nothing', async () => {
    await openDetail();
    /** @type {HTMLButtonElement} */ (liveRow('code_review').querySelector('button')).click();
    /** @type {HTMLButtonElement} */ (dialog()?.querySelector('.osprey-btn.ghost'))?.click();
    await vi.waitFor(() => expect(dialog()).toBeNull());
    /** @type {HTMLButtonElement} */ (liveRow('code_review').querySelector('button')).click();
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
    await vi.waitFor(() => expect(dialog()).toBeNull());
    expect(posts).toEqual([]);
  });

  test('a refused Turn back on (503) shows the served sentence; the switch stays off', async () => {
    state.switches[1] = sw('watchdog', { on: false });
    await openDetail('watchdog');
    refuse = { status: 503, detail: COPY.refused.unreachable };
    /** @type {HTMLButtonElement} */ (liveRow('watchdog').querySelector('button')).click();
    await vi.waitFor(() =>
      expect(liveRow('watchdog').querySelector('[role="alert"]')?.textContent).toBe(
        COPY.refused.unreachable
      )
    );
    expect(liveRow('watchdog').querySelector('button')?.textContent).toBe('Turn back on');
  });

  test('History lists moves newest first, the reason only when given', async () => {
    history = [
      {
        label: 'Code review',
        kind: 'move',
        says: 'turned off',
        state: 'off',
        by: 'carol',
        at: AT,
        reason: 'slow',
        until: null,
      },
      {
        label: 'Code review',
        kind: 'expiry',
        says: 'came back on by itself',
        state: 'on',
        by: null,
        at: AT + 60,
        reason: null,
        until: null,
      },
    ];
    await openDetail();
    await vi.waitFor(() =>
      expect(mount().querySelectorAll('.live-switch-history .sl')).toHaveLength(2)
    );
    const entries = [...mount().querySelectorAll('.live-switch-history .sl')];
    expect(entries[0].textContent).toContain('Code review came back on by itself');
    expect(entries[0].querySelector('.sec')).toBeNull();
    expect(entries[1].textContent).toContain('carol');
    expect(entries[1].textContent).toContain('Code review turned off');
    expect(entries[1].querySelector('.sec')?.textContent).toBe('reason: slow');
  });

  test('History with no moves says so', async () => {
    await openDetail();
    await vi.waitFor(() =>
      expect(mount().querySelector('.live-switch-history')?.textContent).toContain(
        'no switch moves yet'
      )
    );
  });

  test('a frame redraws the detail', async () => {
    await openDetail();
    state.switches[0] = sw('code_review', { on: false });
    await refreshSafetySwitches();
    expect(liveRow('code_review').querySelector('button')?.textContent).toBe('Turn back on');
    expect(liveRow('code_review').textContent).toContain('Code review is off for your login');
  });
});

test('nothing offers to turn every write off', async () => {
  state.switches[0] = sw('code_review', { on: false });
  await open(true);
  expect(mount().textContent).not.toMatch(/all writes/i);
  await open(true, { section: 'live-switches' });
  await vi.waitFor(() => expect(liveRow('code_review')).not.toBeNull());
  expect(mount().textContent).not.toMatch(/all writes/i);
});
