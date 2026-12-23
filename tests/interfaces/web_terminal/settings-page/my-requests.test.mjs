// @ts-check
/**
 * Unit tests for the settings page's my-requests detail (settings-page/my-requests.js):
 *   npx vitest run tests/interfaces/web_terminal/settings-page/my-requests.test.mjs
 *
 * The "Your change requests" detail drawn on the page shell over a stubbed
 * server: every request state in the served words, the served marks, the
 * assistant's tag, an optional reason and a decline reason shown as quoted
 * text (and nothing when absent), the pull-request link only for an http or
 * https address, Withdraw while sent (and its refusal), Clear finished only
 * when a line is finished, and a redraw on the settings-changes refresh.
 * Every word drawn must be a word of the fixture copy, a label or a value.
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

/** @type {Array<{ onMessage: (data: any) => void }>} */
const streams = vi.hoisted(() => []);
vi.mock(
  '../../../../src/osprey/interfaces/web_terminal/static/js/api.js',
  async (importOriginal) => ({
    .../** @type {object} */ (await importOriginal()),
    createEventSource: (/** @type {string} */ _url, /** @type {any} */ opts) => {
      streams.push(opts);
      return { stop: () => {} };
    },
  })
);

import { createSettingsPage } from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/page.js';
import {
  resetDraft,
  CONTROL_WORDS,
} from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/draft.js';
import { safeLink } from '../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/my-requests.js';

const COPY = {
  no_tray: 'Proposed changes are not available on this login.',
  tray: { reason: 'Reason', optional: '(optional)' },
  incoming: { open: 'Open pull request' },
  pull_request: { entry: { read_by: 'read by' } },
  drafted: 'drafted by the assistant',
  marks: { loosens: 'LOOSENS', tightens: 'TIGHTENS', acts_outside: 'acts outside OSPREY' },
  states: {
    sent: 'sent',
    withdrawn: 'withdrawn',
    accepted: 'accepted',
    declined: 'declined',
    preparing: 'being prepared',
    in_pull_request: 'in a pull request',
  },
  withdraw: 'Withdraw',
  clear_finished: 'Clear finished',
  requests_empty: 'You have no change requests.',
};

const ROWS = [
  { id: 'assistant', label: 'Assistant' },
  { id: 'permissions', label: 'Permissions' },
  { id: 'checks', label: 'Checks' },
  { id: 'requests', label: 'Your change requests', count: 3, value: null, copy: {} },
];

const LABELS = {
  'approval.tools.channel_write': 'Write a channel',
  'watchdogs.beam.enabled': 'Beam watchdog',
  'code_review.enabled': 'Code review',
  'person-skill:plotting': 'plotting',
};

const REFUSED = 'This line has a decision already, so it can no longer be withdrawn.';
const DECLINE_REASON = 'Registering stays on ask while the panel review is open.';
const PR_URL = 'https://forge.example/settings/pull/12';

/**
 * @param {string} id @param {string} handle @param {any} old @param {any} value
 * @param {string} state @param {Record<string, any>} [over]
 */
function mineLine(id, handle, old, value, state, over = {}) {
  return {
    id,
    handle,
    old,
    new: value,
    marks: [],
    reason: '',
    drafted_by: 'person',
    file_kind: 'profile',
    state,
    ...over,
  };
}

/** @type {Array<{ id: string, created: string, lines: any[] }>} */
let requests;
/** @type {Array<{ url: string, method: string, body: any }>} */
let calls;
/** @type {{ status: number, body: any } | null} */
let withdrawAnswer;

/** @param {number} status @param {any} body */
function reply(status, body) {
  return { ok: status < 400, status, statusText: '', json: async () => body };
}

function stubFetch() {
  calls = [];
  withdrawAnswer = null;
  vi.stubGlobal(
    'fetch',
    vi.fn(async (/** @type {string} */ url, /** @type {any} */ init) => {
      const method = init?.method ?? 'GET';
      const body = init?.body ? JSON.parse(init.body) : null;
      calls.push({ url, method, body });
      if (url.endsWith('/api/settings-changes/mine')) return reply(200, { requests });
      if (url.endsWith('/api/settings-changes/draft')) return reply(200, { lines: [] });
      if (url.endsWith('/api/settings-changes/draftable')) {
        return reply(200, {
          rows: Object.entries(LABELS).map(([handle, label]) => ({ handle, label })),
        });
      }
      if (url.endsWith('/api/settings-changes/withdraw')) {
        if (withdrawAnswer) return reply(withdrawAnswer.status, withdrawAnswer.body);
        for (const r of requests) {
          for (const l of r.lines) if (l.id === body.line_id) l.state = 'withdrawn';
        }
        return reply(200, { withdrawn: body.line_id });
      }
      if (url.endsWith('/api/settings-changes/clear-finished')) {
        const finished = new Set(['withdrawn', 'declined', 'in_pull_request']);
        let removed = 0;
        for (const r of requests) {
          const keep = r.lines.filter((l) => !finished.has(l.state));
          removed += r.lines.length - keep.length;
          r.lines = keep;
        }
        requests = requests.filter((r) => r.lines.length);
        return reply(200, { removed });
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
let mount;

/** @param {Record<string, any>} [over] */
async function openRequests(over = {}) {
  document.body.innerHTML =
    '<div id="settings-drawer"><div class="settings-page" id="settings-page"></div></div>';
  mount = /** @type {HTMLElement} */ (document.getElementById('settings-page'));
  const data = overview(over);
  const page = createSettingsPage(mount, { load: async () => /** @type {any} */ (data) });
  await page.show({ section: 'requests' });
  await settle();
  return page;
}

async function settle() {
  for (let i = 0; i < 8; i++) await new Promise((r) => setTimeout(r, 0));
}

function detail() {
  return /** @type {HTMLElement} */ (mount.querySelector('.settings-detail'));
}

/** @param {string} id */
function rowOf(id) {
  const row = detail().querySelector(`.sl[data-line="${id}"]`);
  if (!row) throw new Error(`no line ${id}`);
  return /** @type {HTMLElement} */ (row);
}

/** @param {ParentNode} root @param {string} text */
function buttonIn(root, text) {
  return /** @type {HTMLButtonElement | undefined} */ (
    [...root.querySelectorAll('button')].find((b) => (b.textContent ?? '').trim() === text)
  );
}

/** Every string of the fixture copy, label and value: the words the page may draw. */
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
  atoms.push('Settings', REFUSED, ...Object.values(CONTROL_WORDS));
  for (const r of requests) {
    for (const l of r.lines) {
      atoms.push(String(l.old), String(l.new), l.reason, l.decision_reason ?? '');
      atoms.push(l.old_word ?? '', l.new_word ?? '');
      atoms.push(l.label ?? '', l.reach ?? '', l.diff?.summary ?? '');
      for (const r of l.readers ?? []) atoms.push(r.name ?? '', r.audience ?? '', r.read ?? '');
      for (const d of l.diff?.lines ?? []) for (const sp of d.spans ?? []) atoms.push(sp.text);
    }
  }
  return atoms.filter(Boolean).sort((a, b) => b.length - a.length);
}

/** Assert every text under `root` is made of allowed words (and quote marks) only. */
function expectOnlyServedWords(/** @type {Element} */ root) {
  const atoms = allowedAtoms();
  /** @type {string[]} */
  const texts = [];
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    if (node.textContent?.trim()) texts.push(node.textContent);
  }
  expect(texts.length).toBeGreaterThan(0);
  for (const text of texts) {
    let rest = text;
    for (const atom of atoms) rest = rest.split(atom).join(' ');
    expect(rest.replace(/[\s\d,?→—“”]+/g, ''), `unserved words in "${text}"`).toBe('');
  }
}

beforeEach(() => {
  resetDraft();
  streams.length = 0;
  stubFetch();
  requests = [
    {
      id: 'r1',
      created: '2026-12-08T10:00:00Z',
      lines: [
        mineLine('l1', 'approval.tools.channel_write', 'ask', 'skip', 'sent', {
          marks: ['loosens', 'acts_outside'],
          reason: 'for the night shift',
        }),
        mineLine('l2', 'watchdogs.beam.enabled', false, true, 'declined', {
          marks: ['tightens'],
          drafted_by: 'assistant',
          decided_by: 'carol',
          decision_reason: DECLINE_REASON,
        }),
      ],
    },
    {
      id: 'r2',
      created: '2026-12-09T10:00:00Z',
      lines: [
        mineLine('l3', 'code_review.enabled', true, false, 'in_pull_request', {
          marks: ['loosens'],
          decided_by: 'carol',
          url: PR_URL,
        }),
        mineLine('l4', 'person-skill:plotting', false, true, 'accepted', { file_kind: 'person' }),
        mineLine('l5', 'approval.tools.channel_write', 'ask', 'skip', 'declined', {
          decided_by: 'carol',
        }),
        mineLine('l6', 'watchdogs.beam.enabled', true, false, 'preparing'),
        mineLine('l7', 'code_review.enabled', true, false, 'withdrawn'),
      ],
    },
  ];
});

afterEach(() => {
  vi.unstubAllGlobals();
  document.body.innerHTML = '';
});

describe('registration', () => {
  test('the requests row opens this detail', async () => {
    await openRequests();
    expect(detail().dataset.section).toBe('requests');
    expect(detail().querySelectorAll('.sl')).toHaveLength(7);
  });
});

describe('the lines', () => {
  test('a text line draws its diff under its served words, never "— → removed"', async () => {
    requests = [
      {
        id: 'r1',
        created: '',
        lines: [
          mineLine('t1', 'person-text:alice', null, null, 'sent', {
            file_kind: 'agent',
            label: 'Your notes',
            readers: [{ name: 'the assistant', audience: null, read: 'in your sessions' }],
            section: 'assistant',
            reach: 'applies to alice only',
            diff: {
              lines: [
                {
                  kind: 'added',
                  old_number: null,
                  new_number: 1,
                  spans: [{ text: 'Prefer plots', changed: true }],
                },
              ],
              summary: '1 line added, 0 removed · 0 → 2 words',
            },
          }),
          mineLine('l1', 'code_review.enabled', true, false, 'sent'),
        ],
      },
    ];
    await openRequests();
    const row = rowOf('t1');
    expect(row.querySelector('.lbl')?.textContent).toBe('Your notes');
    expect(row.querySelector('.vals')).toBeNull();
    expect(row.textContent).not.toContain('→ removed');
    expect(row.textContent).not.toContain('person-text:alice');
    expect(row.querySelector('.reach')?.textContent).toBe('applies to alice only');
    expect(row.querySelector('.readers')?.textContent).toBe(
      'read by the assistant in your sessions'
    );
    expect(row.querySelector('.settings-diff .diff-add mark')?.textContent).toBe('Prefer plots');
    expect(rowOf('l1').querySelector('.vals')?.textContent).toBe('true → false');
    expectOnlyServedWords(detail());
  });

  test('a line without any label never shows its handle', async () => {
    requests = [
      {
        id: 'r1',
        created: '',
        lines: [mineLine('l9', 'approval.unlisted', 'ask', 'skip', 'sent')],
      },
    ];
    await openRequests();
    expect(rowOf('l9').querySelector('.lbl')?.textContent).toBe('');
  });

  test('each line shows its label, values and served state word', async () => {
    await openRequests();
    const sent = rowOf('l1');
    expect(sent.querySelector('.lbl')?.textContent).toBe('Write a channel');
    expect(sent.querySelector('.vals')?.textContent).toBe('ask → skip');
    const words = Object.fromEntries(
      ['l1', 'l2', 'l3', 'l4', 'l6', 'l7'].map((id) => [
        id,
        rowOf(id).querySelector('.state')?.textContent,
      ])
    );
    expect(words).toEqual({
      l1: 'sent',
      l2: 'declined',
      l3: 'in a pull request',
      l4: 'accepted',
      l6: 'being prepared',
      l7: 'withdrawn',
    });
    expect(rowOf('l6').dataset.state).toBe('preparing');
  });

  test('marks come from the server and are worded by the copy', async () => {
    await openRequests();
    const marks = [...rowOf('l1').querySelectorAll('.mark')].map((m) => m.textContent);
    expect(marks).toEqual(['LOOSENS', 'acts outside OSPREY']);
    expect(rowOf('l1').querySelector('.mark-loosens')).not.toBeNull();
    expect(rowOf('l4').querySelectorAll('.mark')).toHaveLength(0);
  });

  test('a line the assistant drafted carries the tag; a person line does not', async () => {
    await openRequests();
    expect(rowOf('l2').querySelector('.tag.ai')?.textContent).toBe('drafted by the assistant');
    expect(rowOf('l1').querySelector('.tag.ai')).toBeNull();
  });

  test('an optional reason is shown quoted, and no quote when there is none', async () => {
    await openRequests();
    expect(rowOf('l1').querySelector('.quote.reason')?.textContent).toBe('“for the night shift”');
    expect(rowOf('l4').querySelector('.quote')).toBeNull();
  });

  test('a decline reason is shown quoted; a decline without one shows no quote', async () => {
    await openRequests();
    expect(rowOf('l2').querySelector('.quote.decline-reason')?.textContent).toBe(
      `“${DECLINE_REASON}”`
    );
    expect(rowOf('l5').querySelector('.quote')).toBeNull();
    expect(rowOf('l5').querySelector('.state')?.textContent).toBe('declined');
  });

  test('a line prints the words its row shows, raw values only where a word is null', async () => {
    Object.assign(requests[0].lines[0], {
      old: 'always',
      old_word: 'Asks me first',
      new_word: 'Runs without asking',
    });
    Object.assign(requests[0].lines[1], { old_word: null, new_word: null });
    await openRequests();
    expect(rowOf('l1').querySelector('.vals')?.textContent).toBe(
      'Asks me first → Runs without asking'
    );
    const raw = requests[0].lines[1];
    expect(rowOf(raw.id).querySelector('.vals')?.textContent).toBe(`${raw.old} → ${raw.new}`);
    expectOnlyServedWords(detail());
  });

  test('a removed value reads as removed beside its old word', async () => {
    Object.assign(requests[0].lines[0], { new: null, old_word: 'Asks me first' });
    await openRequests();
    expect(rowOf('l1').querySelector('.vals')?.textContent).toBe(
      `Asks me first → ${CONTROL_WORDS.removed}`
    );
  });
});

describe('the pull-request link', () => {
  test('an https address becomes a link that opens apart', async () => {
    await openRequests();
    const link = /** @type {HTMLAnchorElement} */ (rowOf('l3').querySelector('a.pr-link'));
    expect(link).not.toBeNull();
    expect(link.textContent).toBe('Open pull request');
    expect(link.getAttribute('href')).toBe(PR_URL);
    expect(link.target).toBe('_blank');
    expect(link.rel).toContain('noopener');
    expect(link.rel).toContain('noreferrer');
  });

  test('a javascript: address renders no link', async () => {
    requests[1].lines[0].url = 'javascript:alert(1)';
    await openRequests();
    expect(rowOf('l3').querySelector('a')).toBeNull();
    expect(detail().innerHTML).not.toContain('javascript:');
    expect(rowOf('l3').querySelector('.state')?.textContent).toBe('in a pull request');
  });

  test('safeLink keeps only absolute http and https addresses', () => {
    expect(safeLink('https://forge.example/pull/1')).toBe('https://forge.example/pull/1');
    expect(safeLink('http://forge.example/pull/1')).toBe('http://forge.example/pull/1');
    expect(safeLink('javascript:alert(1)')).toBeNull();
    expect(safeLink('JAVASCRIPT:alert(1)')).toBeNull();
    expect(safeLink('data:text/html,hi')).toBeNull();
    expect(safeLink('/relative/pull/1')).toBeNull();
    expect(safeLink('')).toBeNull();
    expect(safeLink(null)).toBeNull();
    expect(safeLink(42)).toBeNull();
  });

  test('no link without an address', async () => {
    delete requests[1].lines[0].url;
    await openRequests();
    expect(rowOf('l3').querySelector('a')).toBeNull();
  });
});

describe('withdraw', () => {
  test('only a sent line offers Withdraw', async () => {
    await openRequests();
    expect(buttonIn(rowOf('l1'), 'Withdraw')).toBeDefined();
    for (const id of ['l2', 'l3', 'l4', 'l5', 'l6', 'l7']) {
      expect(buttonIn(rowOf(id), 'Withdraw'), id).toBeUndefined();
    }
  });

  test('Withdraw posts the line and redraws it withdrawn', async () => {
    await openRequests();
    buttonIn(rowOf('l1'), 'Withdraw')?.click();
    await settle();
    expect(calls.find((c) => c.url.endsWith('/withdraw'))).toMatchObject({
      method: 'POST',
      body: { request_id: 'r1', line_id: 'l1' },
    });
    expect(rowOf('l1').querySelector('.state')?.textContent).toBe('withdrawn');
    expect(buttonIn(rowOf('l1'), 'Withdraw')).toBeUndefined();
  });

  test('a refused withdraw shows the served sentence under the line', async () => {
    withdrawAnswer = { status: 409, body: { detail: REFUSED } };
    await openRequests();
    buttonIn(rowOf('l1'), 'Withdraw')?.click();
    await settle();
    expect(rowOf('l1').querySelector('.warn')?.textContent).toBe(REFUSED);
    expectOnlyServedWords(detail());
  });

  test('a refused withdraw without a sentence shows its status under the line', async () => {
    withdrawAnswer = { status: 500, body: null };
    await openRequests();
    buttonIn(rowOf('l1'), 'Withdraw')?.click();
    await settle();
    expect(rowOf('l1').querySelector('.warn')?.textContent).toBe('500');
  });

  test('a withdraw that never reached the server says why under the line', async () => {
    await openRequests();
    vi.mocked(fetch).mockRejectedValueOnce(new TypeError('Failed to fetch'));
    buttonIn(rowOf('l1'), 'Withdraw')?.click();
    await settle();
    expect(rowOf('l1').querySelector('.warn')?.textContent).toBe('TypeError: Failed to fetch');
  });
});

describe('clear finished', () => {
  test('clears the finished lines and keeps the others', async () => {
    await openRequests();
    const clear = buttonIn(detail(), 'Clear finished');
    expect(clear).toBeDefined();
    clear?.click();
    await settle();
    expect(calls.find((c) => c.url.endsWith('/clear-finished'))?.method).toBe('POST');
    const left = [...detail().querySelectorAll('.sl')].map(
      (r) => /** @type {HTMLElement} */ (r).dataset.line
    );
    expect(left).toEqual(['l1', 'l4', 'l6']);
    expect(buttonIn(detail(), 'Clear finished')).toBeUndefined();
  });

  test.each(['withdrawn', 'declined', 'in_pull_request'])(
    'a lone %s line is finished and offers it',
    async (state) => {
      requests = [
        {
          id: 'r1',
          created: '',
          lines: [mineLine('l1', 'code_review.enabled', true, false, state)],
        },
      ];
      await openRequests();
      expect(buttonIn(detail(), 'Clear finished')).toBeDefined();
    }
  );

  test.each(['sent', 'accepted', 'preparing'])(
    'a lone %s line is not finished and offers nothing',
    async (state) => {
      requests = [
        {
          id: 'r1',
          created: '',
          lines: [mineLine('l1', 'code_review.enabled', true, false, state)],
        },
      ];
      await openRequests();
      expect(buttonIn(detail(), 'Clear finished')).toBeUndefined();
    }
  );

  test('not offered when the copy serves no word for it', async () => {
    const rest = Object.fromEntries(
      Object.entries(COPY).filter(([word]) => word !== 'clear_finished')
    );
    await openRequests({ copy: rest });
    expect(detail().querySelectorAll('.sl')).toHaveLength(7);
    expect(buttonIn(detail(), 'Clear finished')).toBeUndefined();
  });
});

describe('refresh and states', () => {
  test('a settings-changes refresh frame reloads the requests', async () => {
    await openRequests();
    requests[0].lines[0].state = 'accepted';
    for (const s of streams) s.onMessage({ type: 'settings_changes' });
    await settle();
    expect(rowOf('l1').querySelector('.state')?.textContent).toBe('accepted');
  });

  test('a login without a tray reads why', async () => {
    await openRequests({ can_stage: false, no_tray: COPY.no_tray });
    expect(detail().querySelector('.no-tray')?.textContent).toBe(COPY.no_tray);
    expect(calls.some((c) => c.url.endsWith('/mine'))).toBe(false);
  });

  test('a refused read shows the served sentence', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => reply(500, { detail: REFUSED }))
    );
    await openRequests();
    expect(detail().querySelector('.warn')?.textContent).toBe(REFUSED);
  });

  test("nothing left shows the changes copy's empty sentence, not the row's", async () => {
    requests = [];
    ROWS[3].value = /** @type {any} */ ('the row words');
    try {
      await openRequests();
      expect(detail().querySelector('.empty')?.textContent).toBe(COPY.requests_empty);
    } finally {
      ROWS[3].value = null;
    }
  });
});
