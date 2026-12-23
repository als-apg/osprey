// @ts-check
/**
 * Unit tests for the settings page's Notes detail (settings-page/notes.js),
 * the notebook view of the login's notes:
 *   npx vitest run tests/interfaces/web_terminal/settings-page/notes.test.mjs
 *
 * The detail reads GET /api/settings/notes and shows each note with its date,
 * its writer and its marks, the load-limit warning and the footer, all in the
 * served words. Adding, editing and deleting go through the /api/claude-memory
 * routes by note handle; a 409 (the note changed underneath) re-reads the
 * notebook.
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

/** @type {typeof import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/notes.js').renderNotes} */
let renderNotes;
/** @type {typeof import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/page.js').createSettingsPage} */
let createSettingsPage;

const COPY = {
  help: 'Your own notes, read at the start of each session; they change no check or limit.',
  intro: 'yours, read at session start',
  empty: 'no notes yet',
  footer: 'Notes do not change a check or a limit.',
  written_by: 'written by',
  assistant: 'the assistant',
  approved_by: 'approved by',
  read_when_relevant: 'read when relevant',
  load_limit:
    'The assistant reads only the start of your notes at session start; the notes marked below are past that point.',
  past_load_limit: 'not read at session start',
  no_approver: 'No one is here to approve a note.',
};

const AT = Math.floor(new Date(2026, 0, 5, 9, 30).getTime() / 1000);

/** @returns {any[]} */
function twoNotes() {
  return [
    {
      handle: 'abc:0',
      kind: 'entry',
      title: null,
      summary: null,
      text: 'Ring current is read from SR:DCCT.',
      at: AT,
      writer: 'carol',
      approved_by: null,
      read_when_relevant: false,
      past_load_limit: false,
    },
    {
      handle: 'topic:def',
      kind: 'topic',
      title: 'Injection',
      summary: 'how the injector is tuned',
      text: 'Long text of the topic.',
      at: AT,
      writer: 'the assistant',
      approved_by: 'carol',
      read_when_relevant: true,
      past_load_limit: true,
    },
  ];
}

/** @type {{ items: any[], warning: string | null }} */
let notebook;
/** @type {Record<string, number>} */
let failWith;
/** @type {Array<() => boolean>} */
let guards;
/** @type {Array<{ url: string, method: string, body: any }>} */
let calls;
/** @type {HTMLElement} */
let drawer;

function mountFixture() {
  document.body.innerHTML = `
    <div id="settings-drawer"><div class="settings-page" id="settings-page"></div></div>
  `;
  drawer = /** @type {HTMLElement} */ (document.getElementById('settings-drawer'));
  guards = [];
  /** @type {any} */ (drawer).registerUnsavedGuard = (/** @type {() => boolean} */ g) =>
    guards.push(g);
}

function stubFetch() {
  calls = [];
  vi.stubGlobal(
    'fetch',
    vi.fn(async (/** @type {string} */ url, /** @type {any} */ init) => {
      const method = init?.method ?? 'GET';
      calls.push({ url, method, body: init?.body ? JSON.parse(init.body) : null });
      const status = failWith[method];
      if (status) {
        return { ok: false, status, json: async () => ({ detail: 'The note has changed.' }) };
      }
      if (method === 'POST') {
        return { ok: true, status: 200, json: async () => ({ handle: 'abc:2' }) };
      }
      if (method === 'PUT') {
        return { ok: true, status: 200, json: async () => ({ handle: 'abc:9' }) };
      }
      if (method === 'DELETE') {
        return { ok: true, status: 200, json: async () => ({ handle: 'abc:0', deleted: true }) };
      }
      if (url.endsWith('/api/settings/notes')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            count: notebook.items.length,
            value: notebook.items.length ? null : COPY.empty,
            items: notebook.items,
            warning: notebook.warning,
            copy: COPY,
          }),
        };
      }
      if (url.endsWith('/api/settings')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            admin: false,
            rows: [{ id: 'notes', label: 'Notes', count: 2, value: null }],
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
        };
      }
      return { ok: false, status: 404, json: async () => ({}) };
    })
  );
}

function flush() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

/** @returns {HTMLElement} */
function detailBody() {
  const page = /** @type {HTMLElement} */ (document.getElementById('settings-page'));
  const body = /** @type {HTMLElement} */ (page.appendChild(document.createElement('div')));
  body.className = 'settings-detail';
  return body;
}

/** @param {HTMLElement} body */
async function rendered(body) {
  renderNotes(body);
  await flush();
  await flush();
  return body;
}

/**
 * @param {ParentNode} root
 * @param {RegExp} name
 * @returns {HTMLButtonElement}
 */
function button(root, name) {
  const found = [...root.querySelectorAll('button')].find((b) => name.test(b.textContent ?? ''));
  if (!found) throw new Error(`no button ${name}`);
  return /** @type {HTMLButtonElement} */ (found);
}

/** @param {HTMLElement} body */
function notesOf(body) {
  return /** @type {HTMLElement[]} */ ([...body.querySelectorAll('.note')]);
}

/** @param {string} url */
function notebookReads(url = '/api/settings/notes') {
  return calls.filter((c) => c.method === 'GET' && c.url.endsWith(url)).length;
}

beforeEach(async () => {
  notebook = { items: twoNotes(), warning: null };
  failWith = {};
  mountFixture();
  stubFetch();
  vi.resetModules();
  ({ renderNotes } =
    await import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/notes.js'));
  ({ createSettingsPage } =
    await import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/page.js'));
});

afterEach(() => {
  drawer.dispatchEvent(new Event('drawer:close'));
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('Notes detail: the notebook view', () => {
  test('is registered for the notes section and lists the notes', async () => {
    const page = createSettingsPage(
      /** @type {HTMLElement} */ (document.getElementById('settings-page'))
    );
    await page.show({ section: 'notes' });
    await flush();
    await flush();
    const body = /** @type {HTMLElement} */ (document.querySelector('.settings-detail'));
    expect(body.dataset.section).toBe('notes');
    expect(notesOf(body).map((n) => n.textContent)).toEqual([
      expect.stringContaining('Ring current is read from SR:DCCT.'),
      expect.stringContaining('Injection'),
    ]);
  });

  test('each note shows its date and its writer', async () => {
    const body = await rendered(detailBody());
    const [mine, theirs] = notesOf(body);
    const mineMeta = /** @type {HTMLElement} */ (mine.querySelector('.note-meta')).textContent;
    expect(mineMeta).toContain('written by carol');
    expect(mineMeta).toMatch(/Jan|09:30|2026/);
    const theirMeta = /** @type {HTMLElement} */ (theirs.querySelector('.note-meta')).textContent;
    expect(theirMeta).toContain('written by the assistant, approved by carol');
  });

  test('a note nobody recorded shows no writer words', async () => {
    notebook.items = [{ ...twoNotes()[0], writer: null, at: null }];
    const body = await rendered(detailBody());
    expect(body.textContent).not.toContain('written by');
  });

  test('a read-when-relevant note is marked, and one past the load limit is marked', async () => {
    const body = await rendered(detailBody());
    const [mine, theirs] = notesOf(body);
    expect(mine.textContent).not.toContain('read when relevant');
    expect(theirs.textContent).toContain('read when relevant');
    expect(theirs.textContent).toContain('how the injector is tuned');
    expect(mine.textContent).not.toContain('not read at session start');
    expect(theirs.querySelector('.warn')?.textContent).toContain('not read at session start');
  });

  test('the load-limit warning shows when the server sends it', async () => {
    notebook.warning = COPY.load_limit;
    const body = await rendered(detailBody());
    const warning = body.querySelector('.notes-warning');
    expect(warning?.textContent).toBe(COPY.load_limit);
    expect(warning?.classList.contains('warn')).toBe(true);
  });

  test('no warning line without the server warning', async () => {
    const body = await rendered(detailBody());
    expect(body.querySelector('.notes-warning')).toBeNull();
  });

  test('the footer says notes do not change a check or a limit', async () => {
    const body = await rendered(detailBody());
    expect(body.querySelector('.notes-footer')?.textContent).toBe(
      'Notes do not change a check or a limit.'
    );
  });

  test('an empty notebook says so, and still offers adding a note', async () => {
    notebook.items = [];
    const body = await rendered(detailBody());
    expect(notesOf(body)).toHaveLength(0);
    expect(body.textContent).toContain('no notes yet');
    expect(button(body, /add/i)).toBeTruthy();
  });

  test('a failed read says the section is unavailable', async () => {
    failWith = { GET: 500 };
    const body = await rendered(detailBody());
    expect(body.textContent).toContain('Notes unavailable.');
  });
});

describe('Notes detail: add, edit, delete', () => {
  test('add: the editor POSTs the text and the notebook is read again', async () => {
    const body = await rendered(detailBody());
    button(body, /add/i).click();
    const area = /** @type {HTMLTextAreaElement} */ (body.querySelector('textarea'));
    area.value = 'Beam dump at 06:00 daily.';
    area.dispatchEvent(new Event('input'));
    const reads = notebookReads();
    button(body, /^save$/i).click();
    await flush();
    await flush();
    const post = calls.find((c) => c.method === 'POST');
    expect(post?.url).toMatch(/\/api\/claude-memory$/);
    expect(post?.body).toEqual({ text: 'Beam dump at 06:00 daily.' });
    expect(notebookReads()).toBe(reads + 1);
    expect(body.querySelector('textarea')).toBeNull();
  });

  test('add: an empty text is not sent', async () => {
    const body = await rendered(detailBody());
    button(body, /add/i).click();
    button(body, /^save$/i).click();
    await flush();
    expect(calls.find((c) => c.method === 'POST')).toBeUndefined();
  });

  test('edit: the note opens with its text, and saving PUTs by its handle', async () => {
    const body = await rendered(detailBody());
    const [mine] = notesOf(body);
    button(mine, /edit/i).click();
    const area = /** @type {HTMLTextAreaElement} */ (body.querySelector('textarea'));
    expect(area.value).toBe('Ring current is read from SR:DCCT.');
    area.value = 'changed';
    area.dispatchEvent(new Event('input'));
    button(body, /^save$/i).click();
    await flush();
    await flush();
    const put = calls.find((c) => c.method === 'PUT');
    expect(put?.url).toMatch(/\/api\/claude-memory\/abc%3A0$/);
    expect(put?.body).toEqual({ text: 'changed' });
  });

  test('edit: cancel closes the editor without sending', async () => {
    const body = await rendered(detailBody());
    button(notesOf(body)[0], /edit/i).click();
    button(body, /cancel/i).click();
    expect(body.querySelector('textarea')).toBeNull();
    expect(calls.find((c) => c.method === 'PUT')).toBeUndefined();
  });

  test('delete: a confirmed delete sends DELETE by handle and re-reads', async () => {
    const body = await rendered(detailBody());
    vi.stubGlobal('confirm', () => true);
    const reads = notebookReads();
    button(notesOf(body)[1], /delete/i).click();
    await flush();
    await flush();
    const sent = calls.find((c) => c.method === 'DELETE');
    expect(sent?.url).toMatch(/\/api\/claude-memory\/topic%3Adef$/);
    expect(notebookReads()).toBe(reads + 1);
  });

  test('delete: a declined confirm sends nothing', async () => {
    const body = await rendered(detailBody());
    vi.stubGlobal('confirm', () => false);
    button(notesOf(body)[0], /delete/i).click();
    await flush();
    expect(calls.find((c) => c.method === 'DELETE')).toBeUndefined();
  });

  test('a 409 on edit re-reads the notebook and says the note changed', async () => {
    const body = await rendered(detailBody());
    failWith = { PUT: 409 };
    button(notesOf(body)[0], /edit/i).click();
    const area = /** @type {HTMLTextAreaElement} */ (body.querySelector('textarea'));
    area.value = 'changed';
    area.dispatchEvent(new Event('input'));
    const reads = notebookReads();
    button(body, /^save$/i).click();
    await flush();
    await flush();
    await flush();
    expect(notebookReads()).toBe(reads + 1);
    expect(body.querySelector('.notes-error')?.textContent).toContain('The note has changed.');
  });

  test('a 422 keeps the editor open with the text and the reason', async () => {
    const body = await rendered(detailBody());
    failWith = { POST: 422 };
    button(body, /add/i).click();
    const area = /** @type {HTMLTextAreaElement} */ (body.querySelector('textarea'));
    area.value = 'x';
    area.dispatchEvent(new Event('input'));
    const reads = notebookReads();
    button(body, /^save$/i).click();
    await flush();
    await flush();
    expect(notebookReads()).toBe(reads);
    expect(/** @type {HTMLTextAreaElement} */ (body.querySelector('textarea')).value).toBe('x');
    expect(body.querySelector('.notes-error')?.textContent).toContain('The note has changed.');
  });
});

describe('Notes detail: the drawer', () => {
  test('reopening the detail binds the drawer once: one guard, which follows the latest view', async () => {
    await rendered(detailBody());
    const body = await rendered(detailBody());
    expect(guards.length).toBe(1);
    expect(guards[0]()).toBe(true);
    button(notesOf(body)[0], /edit/i).click();
    const area = /** @type {HTMLTextAreaElement} */ (body.querySelector('textarea'));
    area.value = 'unsaved';
    area.dispatchEvent(new Event('input'));
    vi.stubGlobal('confirm', () => false);
    expect(guards[0]()).toBe(false);
  });

  test('closing the drawer drops the open edit: the next opening reads afresh', async () => {
    const body = await rendered(detailBody());
    button(notesOf(body)[0], /edit/i).click();
    /** @type {HTMLTextAreaElement} */ (body.querySelector('textarea')).dispatchEvent(
      new Event('input')
    );
    const before = notebookReads();
    drawer.dispatchEvent(new Event('drawer:close'));
    expect(guards[0]()).toBe(true);
    await rendered(detailBody());
    expect(notebookReads()).toBe(before + 1);
  });
});

describe('Notes detail: in the frame', () => {
  test('an unsaved edit is asked about before another selection replaces the detail', async () => {
    const page = createSettingsPage(
      /** @type {HTMLElement} */ (document.getElementById('settings-page'))
    );
    await page.show({ section: 'notes' });
    await flush();
    await flush();
    const body = /** @type {HTMLElement} */ (document.querySelector('.settings-detail'));
    button(notesOf(body)[0], /edit/i).click();
    /** @type {HTMLTextAreaElement} */ (body.querySelector('textarea')).dispatchEvent(
      new Event('input')
    );
    const confirmMock = vi.fn(() => false);
    vi.stubGlobal('confirm', confirmMock);
    await page.show();
    expect(confirmMock).toHaveBeenCalledWith('You have an unsaved note. Discard it?');
    expect(body.isConnected).toBe(true);
    confirmMock.mockReturnValue(true);
    await page.show();
    expect(body.isConnected).toBe(false);
  });

  test('a saved note makes the overview read again, for its Notes row', async () => {
    const page = createSettingsPage(
      /** @type {HTMLElement} */ (document.getElementById('settings-page'))
    );
    await page.show({ section: 'notes' });
    await flush();
    await flush();
    const body = /** @type {HTMLElement} */ (document.querySelector('.settings-detail'));
    button(body, /add/i).click();
    const area = /** @type {HTMLTextAreaElement} */ (body.querySelector('textarea'));
    area.value = 'Beam dump at 06:00 daily.';
    area.dispatchEvent(new Event('input'));
    button(body, /^save$/i).click();
    await flush();
    await flush();
    expect(notebookReads('/api/settings')).toBe(1);
    await page.show();
    expect(notebookReads('/api/settings')).toBe(2);
  });
});
