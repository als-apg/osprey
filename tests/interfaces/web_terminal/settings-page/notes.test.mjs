// @ts-check
/**
 * Unit tests for the settings page's Notes detail (settings-page/notes.js),
 * which mounts the notes view of memory-gallery.js:
 *   npx vitest run tests/interfaces/web_terminal/settings-page/notes.test.mjs
 *
 * The detail must keep listing, adding, editing and deleting notes working,
 * through the same /api/claude-memory routes the gallery always used.
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

/** @type {typeof import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/notes.js').renderNotes} */
let renderNotes;
/** @type {typeof import('../../../../src/osprey/interfaces/web_terminal/static/js/settings-page/page.js').createSettingsPage} */
let createSettingsPage;

const FILE = { filename: 'topic-a.md', is_primary: false, line_count: 10, size: 200 };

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
      if (method !== 'GET') return { ok: true, json: async () => ({ filename: 'new-note.md' }) };
      if (url.endsWith('/api/claude-memory')) {
        return {
          ok: true,
          json: async () => ({ files: [FILE], line_limit: 200, line_warning: 180 }),
        };
      }
      if (url.endsWith('/api/settings')) {
        return {
          ok: true,
          json: async () => ({
            admin: false,
            rows: [{ id: 'notes', label: 'Notes', count: 1, value: null }],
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
      return { ok: true, json: async () => ({ content: 'hello' }) };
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

beforeEach(async () => {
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

describe('Notes detail', () => {
  test('is registered for the notes section and lists the notes', async () => {
    const page = createSettingsPage(
      /** @type {HTMLElement} */ (document.getElementById('settings-page'))
    );
    await page.show({ section: 'notes' });
    await flush();
    const body = /** @type {HTMLElement} */ (document.querySelector('.settings-detail'));
    expect(body.dataset.section).toBe('notes');
    expect(body.querySelector('.memory-file-card')?.textContent).toContain('topic-a');
  });

  test('add: the new-note button creates a note through POST', async () => {
    renderNotes(detailBody());
    await flush();
    vi.stubGlobal('prompt', () => 'new-note.md');
    /** @type {HTMLElement} */ (document.querySelector('.memory-new-btn')).click();
    await flush();
    const post = calls.find((c) => c.method === 'POST');
    expect(post?.url).toMatch(/\/api\/claude-memory$/);
  });

  test('edit: a note opens editable, and saving PUTs its content', async () => {
    renderNotes(detailBody());
    await flush();
    /** @type {HTMLElement} */ (document.querySelector('.memory-file-card')).click();
    await flush();
    const area = /** @type {HTMLTextAreaElement} */ (document.querySelector('textarea'));
    area.value = 'changed';
    area.dispatchEvent(new Event('input'));
    const save = /** @type {HTMLElement} */ (
      [...document.querySelectorAll('button')].find((b) => /save/i.test(b.textContent ?? ''))
    );
    save.click();
    await flush();
    const put = calls.find((c) => c.method === 'PUT');
    expect(put?.url).toMatch(/\/api\/claude-memory\/topic-a\.md$/);
    expect(put?.body).toEqual({ content: 'changed' });
  });

  test('delete: deleting a note sends DELETE', async () => {
    renderNotes(detailBody());
    await flush();
    vi.stubGlobal('confirm', () => true);
    /** @type {HTMLElement} */ (document.querySelector('.memory-file-card')).click();
    await flush();
    const del = /** @type {HTMLElement} */ (
      [...document.querySelectorAll('button')].find((b) => /delete/i.test(b.textContent ?? ''))
    );
    del.click();
    await flush();
    const sent = calls.find((c) => c.method === 'DELETE');
    expect(sent?.url).toMatch(/\/api\/claude-memory\/topic-a\.md$/);
  });

  test('reopening the detail binds the drawer once: one guard, which follows the latest gallery', async () => {
    renderNotes(detailBody());
    await flush();
    renderNotes(detailBody());
    await flush();
    expect(guards.length).toBe(1);
    expect(guards[0]()).toBe(true);
  });

  test('closing the drawer drops the listing: the next opening reads afresh', async () => {
    renderNotes(detailBody());
    await flush();
    const before = calls.filter((c) => c.url.endsWith('/api/claude-memory')).length;
    drawer.dispatchEvent(new Event('drawer:close'));
    renderNotes(detailBody());
    await flush();
    expect(calls.filter((c) => c.url.endsWith('/api/claude-memory')).length).toBe(before + 1);
  });
});
