// @ts-check
/**
 * Unit tests for the settings page's proposed changes (settings-page/tray.js):
 *   npx vitest run tests/interfaces/web_terminal/settings-page/tray.test.mjs
 *
 * The footer and the tray's view, drawn on the page shell over a stubbed
 * server: grouping by section and reach, served marks, the assistant's tag,
 * the optional reason, Undo, Discard all, the review dialog, the no-admin
 * state and the admin's own "Add to pull request" with its typed name and
 * moved base. Every word drawn must be a word of the fixture copy (or a
 * label, login or value of the fixture).
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

vi.mock(
  '../../../../src/osprey/interfaces/web_terminal/static/js/api.js',
  async (importOriginal) => ({
    .../** @type {object} */ (await importOriginal()),
    createEventSource: () => ({ stop: () => {} }),
  })
);

import { createSettingsPage } from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/page.js';
import {
  resetDraft,
  CONTROL_WORDS,
} from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/draft.js';
import {
  TRAY_VIEW,
  sectionOf,
} from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/tray.js';

/**
 * @typedef {import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/draft.js').DraftLine & {
 *   old_word?: string | null,
 *   new_word?: string | null,
 * }} DraftLine
 */

const COPY = {
  no_tray: 'Proposed changes are not available on this login.',
  no_admin: 'This deployment has no admin login, so a request has no one to go to.',
  tray: {
    count: { one: 'proposed change', many: 'proposed changes' },
    proposed: 'proposed',
    add: 'Add to proposed changes',
    review_and_send: 'Review and send',
    add_to_pull_request: 'Add to pull request',
    reason: 'Reason',
    optional: '(optional)',
    every_login: 'applies to every login',
    applies_to: 'applies to',
    only: 'only',
    undo: 'Undo',
    discard_all: 'Discard all',
    send_to: 'Send to',
  },
  review: {
    send: 'Send',
    change: { one: 'change', many: 'changes' },
    to: 'to',
    nothing_changes:
      'Nothing changes until the admin accepts, the pull request is merged and OSPREY restarts.',
    back: 'Back',
    send_request: 'Send change request',
  },
  incoming: { type_name: 'Type the name to accept.', confirm_again: 'Confirm again' },
  pull_request: { entry: { read_by: 'read by' } },
  drafted: 'drafted by the assistant',
  marks: { loosens: 'LOOSENS', tightens: 'TIGHTENS', acts_outside: 'acts outside OSPREY' },
};

const MOVED =
  'This setting changed since the request; check the value it now has and accept again.';
const TYPE_NAME = "Type the setting's name to accept this change.";

const ROWS = [
  { id: 'assistant', label: 'Assistant' },
  { id: 'channel-limits', label: 'Channel limits' },
  { id: 'permissions', label: 'Permissions' },
  { id: 'checks', label: 'Checks' },
];

const LABELS = {
  'approval.tools.channel_write': 'Write a channel',
  'watchdogs.beam.enabled': 'Beam watchdog',
  'person-skill:plotting': 'plotting',
};

/**
 * @param {string} handle @param {any} old @param {any} value
 * @param {Partial<DraftLine>} [over]
 * @returns {DraftLine}
 */
function line(handle, old, value, over = {}) {
  return {
    id: handle,
    handle,
    old,
    new: value,
    marks: [],
    reason: '',
    drafted_by: 'person',
    file_kind: 'profile',
    ...over,
  };
}

/** @type {DraftLine[]} */
let lines;
/** @type {Array<{ url: string, method: string, body: any }>} */
let calls;
/** @type {Array<{ status: number, body: any }>} */
let acceptAnswers;
/** @type {{ status: number, body: any }} */
let sendAnswer;

/** @param {number} status @param {any} body */
function reply(status, body) {
  return { ok: status < 400, status, statusText: '', json: async () => body };
}

function stubFetch() {
  calls = [];
  acceptAnswers = [];
  sendAnswer = { status: 200, body: { request: { id: 'r1' } } };
  vi.stubGlobal(
    'fetch',
    vi.fn(async (/** @type {string} */ url, /** @type {any} */ init) => {
      const method = init?.method ?? 'GET';
      const body = init?.body ? JSON.parse(init.body) : null;
      calls.push({ url, method, body });
      if (url.endsWith('/api/settings-changes/draft')) return reply(200, { lines });
      if (url.endsWith('/api/settings-changes/draftable')) {
        return reply(200, {
          rows: Object.entries(LABELS).map(([handle, label]) => ({ handle, label })),
        });
      }
      if (method === 'DELETE') {
        const id = decodeURIComponent(url.split('/').pop() ?? '');
        lines = lines.filter((l) => l.id !== id);
        return reply(200, { removed: true });
      }
      if (url.endsWith('/draft-line')) {
        const at = lines.findIndex((l) => l.handle === body.handle);
        lines[at] = { ...lines[at], reason: body.reason };
        return reply(200, { line: lines[at], removed: false });
      }
      if (url.endsWith('/send')) {
        if (sendAnswer.status < 400) lines = [];
        return reply(sendAnswer.status, sendAnswer.body);
      }
      if (url.endsWith('/admin/send-and-accept')) {
        const answer = acceptAnswers.shift() ?? { status: 200, body: { accepted: body.line_id } };
        if (answer.status < 400) lines = lines.filter((l) => l.id !== body.line_id);
        return reply(answer.status, answer.body);
      }
      return reply(404, { detail: 'not here' });
    })
  );
}

/** @param {Record<string, any>} [over] */
function overview(over = {}) {
  return {
    admin: false,
    rows: ROWS,
    search: { copy: { label: 'Settings' } },
    changes: {
      admin: false,
      admins: ['carol'],
      can_stage: true,
      no_tray: null,
      can_send: true,
      no_admin: null,
      login: 'alice',
      copy: COPY,
      ...over,
    },
  };
}

/** @type {HTMLElement} */
let drawer;
/** How many times the page read GET /api/settings. */
let overviewReads = 0;
/** @type {HTMLElement} */
let mount;

/** @param {Record<string, any>} [over] */
async function openPage(over = {}) {
  document.body.innerHTML =
    '<div id="settings-drawer"><div class="settings-page" id="settings-page"></div></div>';
  drawer = /** @type {HTMLElement} */ (document.getElementById('settings-drawer'));
  mount = /** @type {HTMLElement} */ (document.getElementById('settings-page'));
  const data = overview(over);
  overviewReads = 0;
  const load = async () => {
    overviewReads += 1;
    return /** @type {any} */ (data);
  };
  const page = createSettingsPage(mount, { load });
  await page.show();
  await settle();
  return page;
}

async function settle() {
  for (let i = 0; i < 6; i++) await new Promise((r) => setTimeout(r, 0));
}

function footer() {
  return /** @type {HTMLElement} */ (drawer.querySelector('.settings-footer'));
}

/** @param {string} text @param {ParentNode} [root] */
function button(text, root = document) {
  const found = [...root.querySelectorAll('button')].find(
    (b) => (b.textContent ?? '').trim() === text
  );
  if (!found) throw new Error(`no button "${text}"`);
  return /** @type {HTMLButtonElement} */ (found);
}

/** Every string of the fixture copy, label, login and value: the words the page may draw. */
function allowedAtoms() {
  /** @type {string[]} */
  const atoms = [];
  /** @param {any} node */
  const walk = (node) => {
    if (typeof node === 'string') atoms.push(node);
    else if (node && typeof node === 'object') Object.values(node).forEach(walk);
  };
  walk(COPY);
  walk(ROWS.map((r) => r.label));
  walk(Object.values(LABELS));
  atoms.push('alice', 'carol', 'Settings', MOVED, TYPE_NAME, ...Object.values(CONTROL_WORDS));
  for (const l of lines) {
    atoms.push(String(l.old), String(l.new), l.reason, l.handle);
    atoms.push(l.old_word ?? '', l.new_word ?? '');
    atoms.push(l.label ?? '', l.reach ?? '', l.unknown ?? '', l.diff?.summary ?? '');
    for (const r of l.readers ?? []) atoms.push(r.name ?? '', r.audience ?? '', r.read ?? '');
    for (const d of l.diff?.lines ?? []) for (const sp of d.spans ?? []) atoms.push(sp.text);
  }
  return atoms.filter(Boolean).sort((a, b) => b.length - a.length);
}

/** Assert every text and placeholder under `root` is made of allowed words only. */
function expectOnlyServedWords(/** @type {Element} */ root) {
  const atoms = allowedAtoms();
  /** @type {string[]} */
  const texts = [];
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    if (node.textContent?.trim()) texts.push(node.textContent);
  }
  for (const input of root.querySelectorAll('input')) {
    if (input.placeholder) texts.push(input.placeholder);
  }
  expect(texts.length).toBeGreaterThan(0);
  for (const text of texts) {
    let rest = text;
    for (const atom of atoms) rest = rest.split(atom).join(' ');
    expect(rest.replace(/[\s\d,?→—]+/g, ''), `unserved words in "${text}"`).toBe('');
  }
}

beforeEach(() => {
  resetDraft();
  stubFetch();
  lines = [
    line('approval.tools.channel_write', 'ask', 'skip', { marks: ['loosens', 'acts_outside'] }),
    line('watchdogs.beam.enabled', false, true, { marks: ['tightens'], drafted_by: 'assistant' }),
    line('person-skill:plotting', false, true, { file_kind: 'person', reason: 'for plots' }),
  ];
});

afterEach(() => {
  vi.unstubAllGlobals();
  document.body.innerHTML = '';
  document.querySelectorAll('.settings-review-overlay').forEach((n) => n.remove());
});

describe('sectionOf', () => {
  test('places each handle kind in its section', () => {
    expect(sectionOf('limits:SR:BPM1')).toBe('channel-limits');
    expect(sectionOf('skills:plotting')).toBe('assistant');
    expect(sectionOf('person-skill:plotting')).toBe('assistant');
    expect(sectionOf('approval.tools.channel_write')).toBe('permissions');
    expect(sectionOf('watchdogs.beam.enabled')).toBe('checks');
    expect(sectionOf('code_review.enabled')).toBe('checks');
  });
});

describe('footer', () => {
  test('shows the count and Review and send while the tray holds lines, after the page', async () => {
    await openPage();
    const foot = footer();
    expect(foot.hidden).toBe(false);
    expect(foot.previousElementSibling).toBe(mount);
    expect(foot.textContent).toContain('3 proposed changes');
    expect(button('Review and send', foot)).toBeTruthy();
    expectOnlyServedWords(foot);
  });

  test('is hidden with no lines', async () => {
    lines = [];
    await openPage();
    expect(footer().hidden).toBe(true);
  });

  test('is absent for a login with no tray', async () => {
    await openPage({ can_stage: false, no_tray: COPY.no_tray });
    expect(footer().hidden).toBe(true);
    expect(calls.some((c) => c.url.includes('/settings-changes/draft'))).toBe(false);
  });

  test('reads "Add to pull request" for the admin', async () => {
    await openPage({ admin: true, admins: ['carol'], login: 'carol' });
    expect(button('Add to pull request', footer())).toBeTruthy();
  });

  test('opens the tray view, where the footer hides', async () => {
    await openPage();
    button('Review and send', footer()).click();
    await settle();
    expect(mount.querySelector(`.settings-detail[data-section="${TRAY_VIEW}"]`)).not.toBeNull();
    expect(footer().hidden).toBe(true);
    expect(mount.querySelector('.t-title')?.textContent).toBe('3 proposed changes');
  });

  test('the page reset clears the footer', async () => {
    const page = await openPage();
    page.reset();
    expect(footer().hidden).toBe(true);
    expect(footer().childElementCount).toBe(0);
  });
});

describe('tray view', () => {
  /** @param {Record<string, any>} [over] */
  async function openTray(over = {}) {
    const page = await openPage(over);
    await page.show({ section: TRAY_VIEW });
    await settle();
    return /** @type {HTMLElement} */ (mount.querySelector('.settings-detail'));
  }

  test('a text line draws its diff under its served label, readers and section', async () => {
    lines = [
      line('text:operators', null, null, {
        file_kind: 'agent',
        label: 'Operator notes',
        readers: [{ name: null, audience: 'every operator', read: 'at each start' }],
        section: 'assistant',
        reach: 'applies to every login',
        diff: {
          lines: [
            {
              kind: 'removed',
              old_number: 3,
              new_number: null,
              spans: [{ text: 'Old rule', changed: true }],
            },
            {
              kind: 'added',
              old_number: null,
              new_number: 3,
              spans: [{ text: 'New rule', changed: true }],
            },
            { kind: 'gap' },
          ],
          summary: '1 line added, 1 removed · 2 → 2 words',
        },
      }),
      line('approval.tools.channel_write', 'ask', 'skip'),
    ];
    const body = await openTray();
    const heads = [...body.querySelectorAll('.tray-group')].map((n) => n.textContent);
    expect(heads).toEqual([
      'Assistant, applies to every login',
      'Permissions, applies to every login',
    ]);
    const row = /** @type {HTMLElement} */ (
      body.querySelector('.sl[data-handle="text:operators"]')
    );
    expect(row.querySelector('.lbl')?.textContent).toBe('Operator notes');
    expect(row.querySelector('.vals')).toBeNull();
    expect(row.textContent).not.toContain('→ removed');
    expect(row.textContent).not.toContain('text:operators');
    expect(row.querySelector('.readers')?.textContent).toBe('read by every operator at each start');
    expect([...row.querySelectorAll('.settings-diff .diff-row')].map((r) => r.className)).toEqual([
      'diff-row diff-del',
      'diff-row diff-add',
      'diff-row diff-gap',
    ]);
    const other = /** @type {HTMLElement} */ (
      body.querySelector('.sl[data-handle="approval.tools.channel_write"]')
    );
    expect(other.querySelector('.vals')?.textContent).toBe('ask → skip');
    expectOnlyServedWords(/** @type {Element} */ (body.parentElement));
  });

  test('a line without a label never shows its handle', async () => {
    lines = [line('approval.unlisted', 'ask', 'skip')];
    const body = await openTray();
    expect(body.querySelector('.sl .lbl')?.textContent).toBe('');
  });

  test('a limits line for an unknown channel shows its served flag', async () => {
    lines = [
      line('limits:XX:NEW', null, { min: 0 }, { file_kind: 'limits', unknown: 'unknown channel' }),
    ];
    const body = await openTray();
    expect(body.querySelector('.sl .flag.unknown')?.textContent).toBe('unknown channel');
  });

  test('groups lines by section in page order, with whom they apply to', async () => {
    const body = await openTray();
    const heads = [...body.querySelectorAll('.tray-group')].map((n) => n.textContent);
    expect(heads).toEqual([
      'Assistant, applies to alice only',
      'Permissions, applies to every login',
      'Checks, applies to every login',
    ]);
  });

  test('prints a line in the words its row shows, raw values only where a word is null', async () => {
    lines = [
      line('approval.tools.channel_write', 'always', 'skip', {
        old_word: 'Asks me first',
        new_word: 'Runs without asking',
      }),
      line('watchdogs.beam.enabled', false, true, { old_word: 'Off', new_word: null }),
    ];
    const body = await openTray();
    const vals = (/** @type {string} */ handle) =>
      body.querySelector(`[data-handle="${handle}"] .vals`)?.textContent;
    expect(vals('approval.tools.channel_write')).toBe('Asks me first → Runs without asking');
    expect(vals('watchdogs.beam.enabled')).toBe('Off → true');
    expectOnlyServedWords(body);
  });

  test('a removed line still reads removed beside its old word', async () => {
    lines = [line('approval.tools.channel_write', 'always', null, { old_word: 'Asks me first' })];
    const body = await openTray();
    expect(body.querySelector('.vals')?.textContent).toBe(
      `Asks me first → ${CONTROL_WORDS.removed}`
    );
  });

  test('draws label, values, served marks, the assistant tag and the optional reason', async () => {
    const body = await openTray();
    const write = /** @type {HTMLElement} */ (
      body.querySelector('[data-handle="approval.tools.channel_write"]')
    );
    expect(write.querySelector('.lbl')?.textContent).toBe('Write a channel');
    expect(write.querySelector('.vals')?.textContent).toBe('ask → skip');
    expect([...write.querySelectorAll('.mark')].map((n) => n.textContent)).toEqual([
      'LOOSENS',
      'acts outside OSPREY',
    ]);
    expect(write.querySelector('.tag.ai')).toBeNull();
    const reason = /** @type {HTMLInputElement} */ (write.querySelector('input.reason'));
    expect(reason.placeholder).toBe('Reason (optional)');

    const beam = /** @type {HTMLElement} */ (
      body.querySelector('[data-handle="watchdogs.beam.enabled"]')
    );
    expect(beam.querySelector('.tag.ai')?.textContent).toBe('drafted by the assistant');
    const plotting = /** @type {HTMLInputElement} */ (
      body.querySelector('[data-handle="person-skill:plotting"] input.reason')
    );
    expect(plotting.value).toBe('for plots');
    expectOnlyServedWords(/** @type {Element} */ (body.parentElement));
  });

  test('without a served login, a person line applies to "this login only"', async () => {
    const body = await openTray({ login: undefined });
    expect(body.querySelector('.tray-group')?.textContent).toBe(
      `Assistant, applies to ${CONTROL_WORDS.this_login_only}`
    );
  });

  test('a reason is saved by staging the line again with it', async () => {
    const body = await openTray();
    const reason = /** @type {HTMLInputElement} */ (
      body.querySelector('[data-handle="approval.tools.channel_write"] input.reason')
    );
    reason.value = 'night shift';
    reason.dispatchEvent(new Event('change'));
    await settle();
    const post = calls.find((c) => c.url.endsWith('/draft-line'));
    expect(post?.body).toEqual({
      handle: 'approval.tools.channel_write',
      new: 'skip',
      reason: 'night shift',
    });
  });

  test('Undo drops one line', async () => {
    const body = await openTray();
    const row = /** @type {HTMLElement} */ (
      body.querySelector('[data-handle="watchdogs.beam.enabled"]')
    );
    button('Undo', row).click();
    await settle();
    expect(
      calls.some((c) => c.method === 'DELETE' && c.url.endsWith('watchdogs.beam.enabled'))
    ).toBe(true);
    expect(body.querySelector('[data-handle="watchdogs.beam.enabled"]')).toBeNull();
    expect(mount.querySelector('.t-title')?.textContent).toBe('2 proposed changes');
  });

  test('Discard all drops every line', async () => {
    const body = await openTray();
    button('Discard all', body).click();
    await settle();
    expect(calls.filter((c) => c.method === 'DELETE')).toHaveLength(3);
    expect(body.querySelectorAll('.sl')).toHaveLength(0);
  });

  test('Send is never held back for a missing reason', async () => {
    const body = await openTray();
    const send = button('Send to carol', body);
    expect(send.disabled).toBe(false);
  });

  test('the review dialog names the recipient, the reach and when anything changes, then sends', async () => {
    const body = await openTray();
    button('Send to carol', body).click();
    const dialog = /** @type {HTMLElement} */ (document.querySelector('.settings-review-dialog'));
    expect(dialog.querySelector('.settings-confirm-title')?.textContent).toBe(
      'Send 3 changes to carol?'
    );
    expect([...dialog.querySelectorAll('.reach')].map((n) => n.textContent)).toEqual([
      'Assistant, applies to alice only',
      'Permissions, applies to every login',
      'Checks, applies to every login',
    ]);
    expect(dialog.textContent).toContain(COPY.review.nothing_changes);
    expectOnlyServedWords(dialog);
    button('Send change request', dialog).click();
    await settle();
    expect(
      calls.some((c) => c.method === 'POST' && c.url.endsWith('/api/settings-changes/send'))
    ).toBe(true);
    // Sent: the tray is empty and the page is back on its first screen.
    expect(mount.querySelector('.settings-detail')).toBeNull();
    expect(footer().hidden).toBe(true);
  });

  test('a sent request makes the first screen read the overview again', async () => {
    const body = await openTray();
    expect(overviewReads).toBe(1);
    button('Send to carol', body).click();
    button(
      'Send change request',
      /** @type {HTMLElement} */ (document.querySelector('.settings-review-dialog'))
    ).click();
    await settle();
    expect(overviewReads).toBe(2);
  });

  test('the review dialog opens over the settings panel, not over the window', async () => {
    const body = await openTray();
    button('Send to carol', body).click();
    const overlay = /** @type {HTMLElement} */ (document.querySelector('.settings-review-overlay'));
    expect(overlay.parentElement).toBe(drawer);
    expect(overlay.querySelector('.settings-review-dialog')).not.toBeNull();
  });

  test('a refused send keeps the dialog open with the server sentence', async () => {
    sendAnswer = { status: 409, body: { detail: 'Nothing to send.' } };
    const body = await openTray();
    button('Send to carol', body).click();
    const dialog = /** @type {HTMLElement} */ (document.querySelector('.settings-review-dialog'));
    button('Send change request', dialog).click();
    await settle();
    const said = /** @type {HTMLElement} */ (dialog.querySelector('.review-error'));
    expect(said.hidden).toBe(false);
    expect(said.textContent).toBe('Nothing to send.');
  });

  test('Back closes the dialog without sending', async () => {
    const body = await openTray();
    button('Send to carol', body).click();
    const dialog = /** @type {HTMLElement} */ (document.querySelector('.settings-review-dialog'));
    button('Back', dialog).click();
    await new Promise((r) => setTimeout(r, 400));
    expect(document.querySelector('.settings-review-dialog')).toBeNull();
    expect(calls.some((c) => c.url.endsWith('/send'))).toBe(false);
  });

  test('with no admin, the tray stays and the no-admin sentence replaces Send', async () => {
    const body = await openTray({ admins: [], can_send: false, no_admin: COPY.no_admin });
    expect(body.querySelectorAll('.sl')).toHaveLength(3);
    expect(body.querySelector('.no-admin')?.textContent).toBe(COPY.no_admin);
    expect(
      [...body.querySelectorAll('button')].some((b) => b.textContent?.startsWith('Send'))
    ).toBe(false);
    expect(button('Discard all', body)).toBeTruthy();
  });

  test('with no tray, the view says so and draws no line', async () => {
    const body = await openTray({ can_stage: false, no_tray: COPY.no_tray });
    expect(body.textContent).toBe(COPY.no_tray);
  });
});

describe("the admin's own tray", () => {
  async function openAdminTray() {
    const page = await openPage({ admin: true, admins: ['carol'], login: 'carol' });
    await page.show({ section: TRAY_VIEW });
    await settle();
    return /** @type {HTMLElement} */ (mount.querySelector('.settings-detail'));
  }

  test('accepted lines make the next show read the overview again', async () => {
    const page = await openPage({ admin: true, admins: ['carol'], login: 'carol' });
    await page.show({ section: TRAY_VIEW });
    await settle();
    button(
      'Add to pull request',
      /** @type {HTMLElement} */ (mount.querySelector('.settings-detail'))
    ).click();
    await settle();
    expect(overviewReads).toBe(1);
    await page.show();
    expect(overviewReads).toBe(2);
  });

  test('Add to pull request accepts each line at once', async () => {
    const body = await openAdminTray();
    button('Add to pull request', body).click();
    await settle();
    const posts = calls.filter((c) => c.url.endsWith('/admin/send-and-accept'));
    expect(posts.map((c) => c.body.line_id)).toEqual([
      'approval.tools.channel_write',
      'watchdogs.beam.enabled',
      'person-skill:plotting',
    ]);
    expect(posts[0].body).toEqual({
      line_id: 'approval.tools.channel_write',
      typed_name: '',
      base_fact: null,
    });
    expect(body.querySelectorAll('.sl')).toHaveLength(0);
  });

  test('a strict line asks the typed name and sends it', async () => {
    lines = [lines[0]];
    acceptAnswers = [{ status: 409, body: { detail: TYPE_NAME } }];
    const body = await openAdminTray();
    button('Add to pull request', body).click();
    await settle();
    const name = /** @type {HTMLInputElement} */ (body.querySelector('input.typed-name'));
    expect(name.placeholder).toBe(COPY.incoming.type_name);
    expect(body.querySelector('.stage-error')?.textContent).toBe(TYPE_NAME);
    expectOnlyServedWords(/** @type {Element} */ (body.parentElement));
    name.value = 'Write a channel';
    name.dispatchEvent(new Event('input'));
    button('Add to pull request', body).click();
    await settle();
    const posts = calls.filter((c) => c.url.endsWith('/admin/send-and-accept'));
    expect(posts[1].body.typed_name).toBe('Write a channel');
    expect(body.querySelectorAll('.sl')).toHaveLength(0);
  });

  test('a moved base shows the recomputed marks and is taken only once confirmed again', async () => {
    lines = [lines[1]];
    acceptAnswers = [
      { status: 409, body: { detail: MOVED, moved: true, base_fact: true, marks: ['loosens'] } },
    ];
    const body = await openAdminTray();
    button('Add to pull request', body).click();
    await settle();
    const row = /** @type {HTMLElement} */ (body.querySelector('.sl'));
    expect(row.querySelector('.moved')?.textContent).toBe(MOVED);
    expect([...row.querySelectorAll('.mark')].map((n) => n.textContent)).toEqual(['LOOSENS']);
    expectOnlyServedWords(/** @type {Element} */ (body.parentElement));
    expect([...body.querySelectorAll('button')].map((b) => b.textContent)).not.toContain(
      'Add to pull request'
    );
    button('Confirm again', body).click();
    await settle();
    const posts = calls.filter((c) => c.url.endsWith('/admin/send-and-accept'));
    expect(posts).toHaveLength(2);
    expect(posts[1].body.base_fact).toBe(true);
    expect(body.querySelectorAll('.sl')).toHaveLength(0);
  });
});
