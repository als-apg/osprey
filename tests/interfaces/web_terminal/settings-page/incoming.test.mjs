// @ts-check
/**
 * Unit tests for the settings page's incoming detail (settings-page/incoming.js):
 *   npx vitest run tests/interfaces/web_terminal/settings-page/incoming.test.mjs
 *
 * The admin's Incoming change requests, drawn on the page shell over a stubbed
 * server: served marks, the assistant's tag, the optional reason as quoted
 * text, the filter chips, accept and decline (with an optional reason), the
 * typed name of a strict line, a moved base with its recomputed marks, accept
 * all over the served skips, the accepted lines waiting for a pull request,
 * and the prepare dialog with its no-forge and failure states. Every word
 * drawn must be a word of the fixture copy (or a label, login or value).
 * A static guard keeps every settings-change element off the header row.
 */

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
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
import '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/incoming.js';

const COPY = {
  no_forge:
    'Pull requests are not set up for this deployment, so accepted changes cannot be prepared yet.',
  tray: { optional: '(optional)' },
  incoming: {
    loosens_only: 'Loosens only',
    by_channel: 'By channel',
    accept: 'Accept',
    accept_typed: 'Accept...',
    type_name: 'Type the name to accept.',
    decline: 'Decline',
    decline_reason: 'Reason for declining',
    accept_all: 'Accept all',
    changed_since: 'changed since the request',
    confirm_again: 'Confirm again',
    accept_all_left: 'Left for you to decide',
    accepted_waiting: 'Accepted, not yet in a pull request',
    prepare: 'Prepare pull request',
    open: 'Open pull request',
  },
  drafted: 'drafted by the assistant',
  marks: { loosens: 'LOOSENS', tightens: 'TIGHTENS', acts_outside: 'acts outside OSPREY' },
  states: {
    sent: 'sent',
    accepted: 'accepted',
    declined: 'declined',
    preparing: 'being prepared',
    in_pull_request: 'in a pull request',
  },
  pull_request: {
    sections: { added: 'added', replaced: 'replaced' },
    entry: { read_by: 'read by' },
  },
};

const EMPTY = 'Nothing is waiting for you.';
const MOVED =
  'This setting changed since the request; check the value it now has and accept again.';
const TYPE_NAME = "Type the setting's name to accept this change.";
const FAILED = 'Nothing was opened and no branch was left behind; the 1 lines stay accepted.';
const REFUSED = 'This setting is not one you can ask to change here.';

const ROWS = [
  { id: 'permissions', label: 'Permissions' },
  { id: 'incoming', label: 'Incoming change requests', count: 0, accepted: 0, value: EMPTY },
];

const LABELS = {
  'approval.tools.channel_write': 'Write a channel',
  'watchdogs.beam.enabled': 'Beam watchdog',
  'limits:SR:BPM1': 'SR:BPM1',
  'limits:SR:AAA': 'SR:AAA',
  'code_review.enabled': 'Code review',
};

/**
 * @param {string} id @param {string} handle @param {any} old @param {any} value
 * @param {Record<string, any>} [over]
 */
function line(id, handle, old, value, over = {}) {
  return {
    id,
    handle,
    old,
    new: value,
    marks: [],
    reason: '',
    drafted_by: 'person',
    file_kind: 'profile',
    state: 'sent',
    typed_name: null,
    accept_all_skips: false,
    refusal: null,
    decided_by: null,
    ...over,
  };
}

/** @type {any[]} */
let requests;
/** @type {Array<{ url: string, method: string, body: any }>} */
let calls;
/** @type {Array<{ status: number, body: any }>} */
let acceptAnswers;
/** @type {{ status: number, body: any }} */
let prepareAnswer;
/** @type {{ status: number, body: any } | null} */
let previewAnswer;

/** @param {number} status @param {any} body */
function reply(status, body) {
  return { ok: status < 400, status, statusText: '', json: async () => body };
}

/** @param {string} id */
function findLine(id) {
  for (const r of requests) for (const l of r.lines) if (l.id === id) return l;
  throw new Error(`no line ${id}`);
}

function stubFetch() {
  calls = [];
  acceptAnswers = [];
  previewAnswer = null;
  prepareAnswer = { status: 200, body: { url: 'https://forge.example/pr/7', prepared: [] } };
  vi.stubGlobal(
    'fetch',
    vi.fn(async (/** @type {string} */ url, /** @type {any} */ init) => {
      const method = init?.method ?? 'GET';
      const body = init?.body ? JSON.parse(init.body) : null;
      calls.push({ url, method, body });
      if (url.endsWith('/admin/incoming')) return reply(200, { requests });
      if (url.endsWith('/draftable')) {
        return reply(200, {
          rows: Object.entries(LABELS).map(([handle, label]) => ({ handle, label })),
        });
      }
      if (url.endsWith('/draft')) return reply(200, { lines: [] });
      if (url.endsWith('/admin/accept')) {
        const answer = acceptAnswers.shift() ?? { status: 200, body: { accepted: body.line_id } };
        if (answer.status < 400) findLine(body.line_id).state = 'accepted';
        return reply(answer.status, answer.body);
      }
      if (url.endsWith('/admin/decline')) {
        findLine(body.line_id).state = 'declined';
        return reply(200, { declined: body.line_id });
      }
      if (url.endsWith('/admin/accept-all')) {
        const taken = [];
        const left = [];
        for (const r of requests) {
          for (const l of r.lines) {
            if (l.state !== 'sent') continue;
            if (!l.accept_all_skips && !l.typed_name && !l.refusal) {
              l.state = 'accepted';
              taken.push({ request_id: r.id, line_id: l.id });
            } else {
              left.push({ request_id: r.id, line_id: l.id, marks: l.marks });
            }
          }
        }
        return reply(200, { accepted: taken, skipped: left });
      }
      if (url.endsWith('/admin/preview')) {
        if (previewAnswer) return reply(previewAnswer.status, previewAnswer.body);
        return reply(200, {
          lines: body.lines.map((/** @type {any} */ ref) => {
            const l = findLine(ref.line_id);
            return {
              request_id: ref.request_id,
              handle: l.handle,
              sender: 'alice',
              state: l.state,
              file: l.handle.startsWith('limits:') ? 'limits.yml' : 'profile.yml',
              change: l.handle.startsWith('limits:') ? 'added' : 'replaced',
              base: l.old,
              moved: false,
              marks: l.marks,
              refusal: null,
            };
          }),
        });
      }
      if (url.endsWith('/admin/prepare')) return reply(prepareAnswer.status, prepareAnswer.body);
      return reply(404, { detail: 'not here' });
    })
  );
}

/** @param {Record<string, any>} [over] */
function overview(over = {}) {
  return {
    admin: true,
    rows: ROWS,
    search: { copy: { label: 'Settings' } },
    changes: {
      admin: true,
      admins: ['carol'],
      can_stage: true,
      no_tray: null,
      can_send: false,
      no_admin: null,
      forge_configured: true,
      no_forge: null,
      login: 'carol',
      copy: COPY,
      ...over,
    },
  };
}

/** @type {HTMLElement} */
let mount;

/** @param {Record<string, any>} [over] */
async function openIncoming(over = {}) {
  document.body.innerHTML =
    '<div id="settings-drawer"><div class="settings-page" id="settings-page"></div></div>';
  mount = /** @type {HTMLElement} */ (document.getElementById('settings-page'));
  const data = overview(over);
  const page = createSettingsPage(mount, { load: async () => /** @type {any} */ (data) });
  await page.show({ section: 'incoming' });
  await settle();
  return view();
}

async function settle() {
  for (let i = 0; i < 8; i++) await new Promise((r) => setTimeout(r, 0));
}

function view() {
  return /** @type {HTMLElement} */ (mount.querySelector('.settings-detail'));
}

/** @param {string} id */
function row(id) {
  const found = view().querySelector(`.incoming-lines .sl[data-line="${id}"]`);
  if (!found) throw new Error(`no row for line ${id}`);
  return /** @type {HTMLElement} */ (found);
}

/** @param {string} text @param {ParentNode} [root] */
function button(text, root = document) {
  const found = [...root.querySelectorAll('button, a')].find(
    (b) => (b.textContent ?? '').trim() === text
  );
  if (!found) throw new Error(`no button "${text}"`);
  return /** @type {HTMLButtonElement} */ (found);
}

/** @param {string} text @param {ParentNode} [root] */
function hasButton(text, root = document) {
  return [...root.querySelectorAll('button')].some((b) => (b.textContent ?? '').trim() === text);
}

/** @param {string} url */
function posted(url) {
  return calls.filter((c) => c.method === 'POST' && c.url.endsWith(url));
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
  atoms.push('alice', 'bob', 'carol', 'Settings', EMPTY, MOVED, TYPE_NAME, FAILED, REFUSED);
  atoms.push(...Object.values(CONTROL_WORDS), 'limits.yml', 'profile.yml');
  for (const r of requests) {
    for (const l of r.lines) {
      atoms.push(String(l.old), String(l.new), l.reason, l.handle);
      atoms.push(l.old_word ?? '', l.new_word ?? '');
      atoms.push(l.label ?? '', l.reach ?? '', l.typed_name ?? '', l.diff?.summary ?? '');
      for (const r of l.readers ?? []) atoms.push(r.name ?? '', r.audience ?? '', r.read ?? '');
      for (const d of l.diff?.lines ?? []) for (const sp of d.spans ?? []) atoms.push(sp.text);
    }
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
    expect(rest.replace(/[\s\d,:?→—“”]+/g, ''), `unserved words in "${text}"`).toBe('');
  }
}

beforeEach(() => {
  resetDraft();
  stubFetch();
  requests = [
    {
      id: 'r1',
      sender: 'alice',
      created: '2026-12-09T10:00:00Z',
      lines: [
        line('l1', 'approval.tools.channel_write', 'ask', 'skip', {
          marks: ['loosens', 'acts_outside'],
          accept_all_skips: true,
          reason: 'for the night shift',
        }),
        line('l2', 'watchdogs.beam.enabled', false, true, {
          marks: ['tightens'],
          drafted_by: 'assistant',
        }),
      ],
    },
    {
      id: 'r2',
      sender: 'bob',
      created: '2026-12-09T11:00:00Z',
      lines: [
        line('l3', 'limits:SR:BPM1', 1, 2, { marks: ['loosens'], accept_all_skips: true }),
        line('l4', 'code_review.enabled', true, false, { typed_name: 'Code review' }),
        line('l5', 'limits:SR:AAA', null, 3),
      ],
    },
  ];
});

afterEach(() => {
  vi.unstubAllGlobals();
  document.body.innerHTML = '';
  document.querySelectorAll('.settings-review-overlay').forEach((n) => n.remove());
});

describe('registration', () => {
  test('the incoming row opens this detail', async () => {
    await openIncoming();
    expect(view().dataset.section).toBe('incoming');
    expect(view().classList.contains('incoming-view')).toBe(true);
  });
});

describe('the waiting lines', () => {
  test('a line prints the words its row shows, raw values only where a word is null', async () => {
    const worded = findLine('l1');
    Object.assign(worded, {
      old: 'always',
      old_word: 'Asks me first',
      new_word: 'Runs without asking',
    });
    Object.assign(findLine('l2'), { old_word: null, new_word: null });
    await openIncoming();
    expect(row('l1').querySelector('.vals')?.textContent).toBe(
      'Asks me first → Runs without asking'
    );
    expect(row('l2').querySelector('.vals')?.textContent).toBe('false → true');
    expectOnlyServedWords(view());
  });

  test('show values, sender, served marks and only served words', async () => {
    await openIncoming();
    const first = row('l1');
    expect(first.textContent).toContain('Write a channel');
    expect(first.textContent).toContain('ask → skip');
    expect(first.textContent).toContain('alice');
    expect([...first.querySelectorAll('.mark')].map((m) => m.textContent)).toEqual([
      'LOOSENS',
      'acts outside OSPREY',
    ]);
    expectOnlyServedWords(view());
  });

  test('a drafted_by: assistant line shows the tag', async () => {
    await openIncoming();
    expect(row('l2').querySelector('.tag.ai')?.textContent).toBe('drafted by the assistant');
    expect(row('l1').querySelector('.tag.ai')).toBeNull();
  });

  test('a reason is quoted when present and nothing is shown without one', async () => {
    await openIncoming();
    expect(row('l1').querySelector('.reason-quote')?.textContent).toBe('“for the night shift”');
    expect(row('l2').querySelector('.reason-quote')).toBeNull();
  });

  test('a line the server refuses shows its sentence and no Accept', async () => {
    requests[0].lines[1].refusal = REFUSED;
    await openIncoming();
    expect(row('l2').textContent).toContain(REFUSED);
    expect(hasButton('Accept', row('l2'))).toBe(false);
    expect(hasButton('Decline', row('l2'))).toBe(true);
  });

  test('nothing waiting and nothing accepted shows the served empty sentence', async () => {
    requests = [];
    await openIncoming();
    expect(view().textContent).toBe(EMPTY);
  });
});

describe('filter chips', () => {
  test('Loosens only keeps the loosening lines', async () => {
    await openIncoming();
    const chip = button('Loosens only', view());
    expect(chip.getAttribute('aria-pressed')).toBe('false');
    chip.click();
    const ids = [...view().querySelectorAll('.incoming-lines .sl')].map(
      (n) => /** @type {HTMLElement} */ (n).dataset.line
    );
    expect(ids).toEqual(['l1', 'l3']);
    expect(button('Loosens only', view()).getAttribute('aria-pressed')).toBe('true');
    button('Loosens only', view()).click();
    expect(view().querySelectorAll('.incoming-lines .sl')).toHaveLength(5);
  });

  test('By channel keeps the channel lines, ordered by channel', async () => {
    await openIncoming();
    button('By channel', view()).click();
    const ids = [...view().querySelectorAll('.incoming-lines .sl')].map(
      (n) => /** @type {HTMLElement} */ (n).dataset.line
    );
    expect(ids).toEqual(['l5', 'l3']);
  });
});

describe('accept and decline', () => {
  test('Accept posts the line and the line moves to accepted', async () => {
    await openIncoming();
    button('Accept', row('l2')).click();
    await settle();
    expect(posted('/admin/accept')[0].body).toEqual({
      request_id: 'r1',
      line_id: 'l2',
      typed_name: '',
    });
    expect(view().querySelector('.incoming-lines .sl[data-line="l2"]')).toBeNull();
    const way = /** @type {HTMLElement} */ (view().querySelector('.incoming-accepted'));
    expect(way.textContent).toContain('Accepted, not yet in a pull request: 1');
    expect(way.querySelector('[data-line="l2"] .state')?.textContent).toBe('accepted');
  });

  test('Decline sends no reason when none is typed and never refuses for it', async () => {
    await openIncoming();
    button('Decline', row('l1')).click();
    const input = /** @type {HTMLInputElement} */ (row('l1').querySelector('.decline-reason'));
    expect(input.placeholder).toBe('Reason for declining (optional)');
    expect(input.getAttribute('aria-label')).toBe('Reason for declining (optional)');
    button('Decline', row('l1')).click();
    await settle();
    expect(posted('/admin/decline')[0].body).toEqual({
      request_id: 'r1',
      line_id: 'l1',
      reason: '',
    });
  });

  test('Decline carries the typed reason', async () => {
    await openIncoming();
    button('Decline', row('l3')).click();
    const input = /** @type {HTMLInputElement} */ (row('l3').querySelector('.decline-reason'));
    input.value = 'too wide';
    input.dispatchEvent(new Event('input'));
    button('Decline', row('l3')).click();
    await settle();
    expect(posted('/admin/decline')[0].body.reason).toBe('too wide');
  });

  test('a strict line asks for its name typed before it is accepted', async () => {
    await openIncoming();
    expect(hasButton('Accept', row('l4'))).toBe(false);
    button('Accept...', row('l4')).click();
    expect(posted('/admin/accept')).toHaveLength(0);
    const name = /** @type {HTMLInputElement} */ (row('l4').querySelector('.typed-name'));
    expect(name.placeholder).toBe('Type the name to accept.');
    name.value = 'Code review';
    name.dispatchEvent(new Event('input'));
    button('Accept', row('l4')).click();
    await settle();
    expect(posted('/admin/accept')[0].body.typed_name).toBe('Code review');
  });

  test('a wrong typed name shows the server sentence and leaves the line', async () => {
    acceptAnswers.push({ status: 409, body: { detail: TYPE_NAME } });
    await openIncoming();
    button('Accept...', row('l4')).click();
    button('Accept', row('l4')).click();
    await settle();
    expect(row('l4').textContent).toContain(TYPE_NAME);
    expectOnlyServedWords(view());
  });

  test('a moved base shows the recomputed marks and confirms with the new base', async () => {
    acceptAnswers.push({
      status: 409,
      body: { detail: MOVED, moved: true, base_fact: { v: 9 }, marks: ['loosens'] },
    });
    await openIncoming();
    button('Accept', row('l2')).click();
    await settle();
    const moved = /** @type {HTMLElement} */ (row('l2').querySelector('.moved'));
    expect(moved.textContent).toContain('changed since the request');
    expect([...moved.querySelectorAll('.mark')].map((m) => m.textContent)).toEqual(['LOOSENS']);
    expectOnlyServedWords(view());
    expect(hasButton('Accept', row('l2'))).toBe(false);
    button('Confirm again', row('l2')).click();
    await settle();
    const [first, second] = posted('/admin/accept');
    expect(first.body.base_fact).toBeUndefined();
    expect(second.body.base_fact).toEqual({ v: 9 });
    expect(view().querySelector('.incoming-lines .sl[data-line="l2"]')).toBeNull();
  });
});

describe('accept all', () => {
  test('takes only lines the server does not skip and never strict lines', async () => {
    await openIncoming();
    button('Accept all', view()).click();
    await settle();
    expect(posted('/admin/accept-all')).toHaveLength(1);
    const left = [...view().querySelectorAll('.incoming-lines .sl')].map(
      (n) => /** @type {HTMLElement} */ (n).dataset.line
    );
    expect(left).toEqual(['l1', 'l3', 'l4']);
    expect(view().querySelector('.incoming-note')?.textContent).toBe('2 accepted');
    expect(view().textContent).toContain('Accepted, not yet in a pull request: 2');
    expectOnlyServedWords(view());
  });

  test('names each line it left by its label and marks, and marks those rows', async () => {
    await openIncoming();
    button('Accept all', view()).click();
    await settle();
    const list = /** @type {HTMLElement} */ (view().querySelector('.incoming-skipped'));
    expect(list).not.toBeNull();
    const entries = [...list.querySelectorAll('.skipped-line')].map((n) => n.textContent);
    expect(entries).toEqual([
      'Write a channelLOOSENSacts outside OSPREY',
      'SR:BPM1LOOSENS',
      'Code review',
    ]);
    const first = /** @type {HTMLElement} */ (list.querySelector('.skipped-line'));
    expect(first.querySelector('.lbl')?.textContent).toBe('Write a channel');
    expect([...first.querySelectorAll('.mark')].map((n) => n.textContent)).toEqual([
      'LOOSENS',
      'acts outside OSPREY',
    ]);
    expect(row('l1').classList.contains('skipped')).toBe(true);
    expect(row('l3').classList.contains('skipped')).toBe(true);
    expect(row('l4').classList.contains('skipped')).toBe(true);
    expectOnlyServedWords(view());
  });

  test('drops a left line from the list once it is decided', async () => {
    await openIncoming();
    button('Accept all', view()).click();
    await settle();
    button('Decline', row('l3')).click();
    await settle();
    button('Decline', row('l3')).click();
    await settle();
    const entries = [...view().querySelectorAll('.incoming-skipped .skipped-line')].map(
      (n) => /** @type {HTMLElement} */ (n).dataset.line
    );
    expect(entries).toEqual(['l1', 'l4']);
  });

  test('is not offered when every waiting line is skipped', async () => {
    requests = [{ id: 'r2', sender: 'bob', lines: [requests[1].lines[0], requests[1].lines[1]] }];
    await openIncoming();
    expect(hasButton('Accept all', view())).toBe(false);
  });
});

describe('prepare a pull request', () => {
  beforeEach(() => {
    requests[0].lines[1].state = 'accepted';
    requests[1].lines[2].state = 'accepted';
    requests[1].lines[0].state = 'in_pull_request';
  });

  function dialog() {
    return /** @type {HTMLElement} */ (document.querySelector('.incoming-prepare'));
  }

  test('the accepted lines wait with their count and states', async () => {
    await openIncoming();
    const way = /** @type {HTMLElement} */ (view().querySelector('.incoming-accepted'));
    expect(way.querySelector('.accepted-head')?.textContent).toContain(
      'Accepted, not yet in a pull request: 2'
    );
    expect(way.querySelector('[data-line="l3"] .state')?.textContent).toBe('in a pull request');
    expectOnlyServedWords(view());
  });

  test('the prepare dialog opens over the settings panel, not over the window', async () => {
    await openIncoming();
    button('Prepare pull request', view()).click();
    await settle();
    const overlay = /** @type {HTMLElement} */ (document.querySelector('.settings-review-overlay'));
    expect(overlay.parentElement).toBe(document.getElementById('settings-drawer'));
    expect(overlay.querySelector('.settings-review-dialog')).not.toBeNull();
  });

  test('the dialog names each file and whether it adds or replaces, then opens', async () => {
    await openIncoming();
    button('Prepare pull request', view()).click();
    await settle();
    expect(posted('/admin/preview')[0].body).toEqual({
      lines: [
        { request_id: 'r1', line_id: 'l2' },
        { request_id: 'r2', line_id: 'l5' },
      ],
    });
    const files = [...dialog().querySelectorAll('.prepare-file')].map((n) => n.textContent);
    expect(files[0]).toContain('profile.yml');
    expect(files[0]).toContain('replaced');
    expect(files[1]).toContain('limits.yml');
    expect(files[1]).toContain('added');
    expectOnlyServedWords(dialog());
    button('Prepare pull request', dialog()).click();
    await settle();
    expect(posted('/admin/prepare')[0].body.lines).toHaveLength(2);
    const link = /** @type {HTMLAnchorElement} */ (dialog().querySelector('a.prepare-open'));
    expect(link.textContent).toBe('Open pull request');
    expect(link.href).toBe('https://forge.example/pr/7');
  });

  test('a pull-request URL that is not http(s) renders no link', async () => {
    prepareAnswer = { status: 200, body: { url: 'javascript:alert(1)', prepared: [] } };
    await openIncoming();
    button('Prepare pull request', view()).click();
    await settle();
    button('Prepare pull request', dialog()).click();
    await settle();
    expect(dialog().querySelector('a.prepare-open')).toBeNull();
  });

  test('a failed open shows the server sentence and the lines stay accepted', async () => {
    prepareAnswer = { status: 502, body: { detail: FAILED } };
    await openIncoming();
    button('Prepare pull request', view()).click();
    await settle();
    button('Prepare pull request', dialog()).click();
    await settle();
    expect(dialog().querySelector('.prepare-error')?.textContent).toBe(FAILED);
    expect(dialog().querySelector('a.prepare-open')).toBeNull();
    expect(view().textContent).toContain('Accepted, not yet in a pull request: 2');
  });

  test('with no forge the accepted lines say so and nothing offers to prepare them', async () => {
    await openIncoming({ forge_configured: false, no_forge: COPY.no_forge });
    const way = /** @type {HTMLElement} */ (view().querySelector('.incoming-accepted'));
    expect(way.querySelector('.accepted-head')?.textContent).toContain(
      'Accepted, not yet in a pull request: 2'
    );
    expect(way.querySelector('.no-forge')?.textContent).toBe(COPY.no_forge);
    expect(hasButton('Prepare pull request', view())).toBe(false);
    expect(document.querySelector('.incoming-prepare')).toBeNull();
    expect(posted('/admin/preview')).toHaveLength(0);
    expect(posted('/admin/prepare')).toHaveLength(0);
    expectOnlyServedWords(view());
  });

  test('with no forge and no served sentence the copy sentence is shown', async () => {
    await openIncoming({ forge_configured: false, no_forge: null });
    expect(view().querySelector('.incoming-accepted .no-forge')?.textContent).toBe(COPY.no_forge);
    expect(hasButton('Prepare pull request', view())).toBe(false);
  });

  test('a preview refused for a missing forge shows the served sentence', async () => {
    previewAnswer = { status: 409, body: { detail: COPY.no_forge } };
    await openIncoming();
    button('Prepare pull request', view()).click();
    await settle();
    expect(dialog().querySelector('.prepare-error')?.textContent).toBe(COPY.no_forge);
    expect(posted('/admin/prepare')).toHaveLength(0);
  });

  test('accepting works with no forge', async () => {
    await openIncoming({ forge_configured: false, no_forge: COPY.no_forge });
    button('Accept', row('l1')).click();
    await settle();
    expect(posted('/admin/accept')).toHaveLength(1);
  });
});

describe('the header row carries no setting-change element', () => {
  const JS = '../../../../src/osprey/interfaces/web_terminal/static/js/';
  const FILES = ['sidebar-target.js', 'control-target-rows.js'];
  const FORBIDDEN = [
    /settings-changes/,
    /settings_changes/,
    /settings-page\//,
    /\bincoming\b/i,
    /change request/i,
    /\btray\b/i,
    /draft/i,
    /accept_all|accept-all|Accept all/,
    /Prepare pull request|prepare-go/,
    /registerSettings/,
  ];

  for (const file of FILES) {
    test(`${file} names no settings-change element`, () => {
      const source = readFileSync(fileURLToPath(new URL(JS + file, import.meta.url)), 'utf8');
      for (const pattern of FORBIDDEN) {
        expect(pattern.test(source), `${file} matches ${pattern}`).toBe(false);
      }
    });
  }
});

describe('a text line', () => {
  const DIFF = {
    lines: [
      {
        kind: 'context',
        old_number: 1,
        new_number: 1,
        spans: [{ text: '# Operators', changed: false }],
      },
      { kind: 'gap' },
      {
        kind: 'removed',
        old_number: 9,
        new_number: null,
        spans: [{ text: 'Be brief', changed: true }],
      },
      {
        kind: 'added',
        old_number: null,
        new_number: 9,
        spans: [{ text: 'Be thorough', changed: true }],
      },
    ],
    added: 1,
    removed: 1,
    summary: '1 line added, 1 removed · 2 → 2 words',
  };
  const textLine = () =>
    line('t1', 'text:operators', null, null, {
      file_kind: 'agent',
      diff: DIFF,
      label: 'Operator notes',
      readers: [{ name: 'the assistant', audience: null, read: 'every session' }],
      section: 'assistant',
      reach: 'applies to every login',
      typed_name: 'Operator notes',
      accept_all_skips: true,
    });

  beforeEach(() => {
    requests = [
      {
        id: 'r9',
        sender: 'alice',
        lines: [textLine(), line('s1', 'code_review.enabled', false, true)],
      },
    ];
  });

  test('draws its diff as one column under its served label, readers and reach', async () => {
    await openIncoming();
    const node = row('t1');
    expect(node.querySelector('.lbl')?.textContent).toBe('Operator notes');
    expect(node.querySelector('.vals')).toBeNull();
    expect(node.textContent).not.toContain('text:operators');
    expect(node.querySelector('.readers')?.textContent).toBe('read by the assistant every session');
    expect(node.querySelector('.reach')?.textContent).toBe('applies to every login');
    const diff = /** @type {HTMLElement} */ (node.querySelector('.settings-diff'));
    expect([...diff.querySelectorAll('.diff-row')].map((r) => r.className)).toEqual([
      'diff-row diff-ctx',
      'diff-row diff-gap',
      'diff-row diff-del',
      'diff-row diff-add',
    ]);
    expect([...diff.querySelectorAll('mark')].map((m) => m.textContent)).toEqual([
      'Be brief',
      'Be thorough',
    ]);
    expect(row('s1').querySelector('.vals')?.textContent).toBe('false → true');
    expectOnlyServedWords(view());
  });

  test('accept all counts without it and leaves it drawn with accept and typed name', async () => {
    await openIncoming();
    button('Accept all', view()).click();
    await settle();
    expect(view().querySelector('.incoming-note')?.textContent).toBe('1 accepted');
    const node = row('t1');
    expect(node.classList.contains('skipped')).toBe(true);
    expect(node.querySelector('.settings-diff')).not.toBeNull();
    expect(node.querySelector('input.typed-name')).not.toBeNull();
    expect(hasButton('Accept', node)).toBe(true);
    const list = /** @type {HTMLElement} */ (view().querySelector('.incoming-skipped'));
    expect(list.firstElementChild?.textContent).toBe('Left for you to decide');
    expect(list.querySelector('.skipped-line .lbl')?.textContent).toBe('Operator notes');
    expectOnlyServedWords(view());
  });
});
