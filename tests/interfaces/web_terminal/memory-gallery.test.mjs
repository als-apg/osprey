// @ts-check
/**
 * Unit tests for the Web Terminal Memory Gallery's write actions
 * (memory-gallery.js's `saveFile`/`deleteCurrentFile`/`promptCreateFile`,
 * driven through the real DOM via `initMemoryGallery()`):
 *   npx vitest run tests/interfaces/web_terminal/memory-gallery.test.mjs
 *
 * The three writes go through api.js's `apiRequest`. These tests pin each
 * write's method and path, as the real DOM issues it, under a per-user URL
 * prefix (`window.__OSPREY_PREFIX__`, multi-user deployments).
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

/** @type {typeof import('../../../src/osprey/interfaces/web_terminal/static/js/memory-gallery.js').initMemoryGallery} */
let initMemoryGallery;

const FILE = {
  filename: 'topic-a.md',
  is_primary: false,
  line_count: 10,
  size: 200,
};

/** Mount the minimal DOM `initMemoryGallery()` needs (drawer + tab panel). */
function mountFixture() {
  document.body.innerHTML = `
    <div id="settings-drawer"></div>
    <div id="tab-memory"></div>
  `;
  const drawer = /** @type {any} */ (document.getElementById('settings-drawer'));
  drawer.registerUnsavedGuard = () => {};
}

/**
 * Route the stubbed `fetch`: every write (any method but GET) answers with
 * `writeResponse`; the list and detail GETs (via fetchJSON) resolve with fixed
 * payloads. One stub covers the initial load and the write under test.
 * @param {any} writeResponse
 */
function stubFetch(writeResponse) {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (/** @type {string} */ url, /** @type {any} */ init) => {
      if (init?.method && init.method !== 'GET') return writeResponse;
      if (typeof url === 'string' && url.endsWith('/api/claude-memory')) {
        return {
          ok: true,
          json: async () => ({ files: [FILE], line_limit: 200, line_warning: 180 }),
        };
      }
      if (typeof url === 'string' && url.includes('/api/claude-memory/')) {
        return { ok: true, json: async () => ({ content: 'hello' }) };
      }
      return writeResponse;
    })
  );
}

/** Flush the microtask queue so awaited fetch chains settle. */
function flush() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

beforeEach(async () => {
  mountFixture();
  // The gallery caches its file list at module level, and a create writes into
  // that list: a fresh module per test keeps one test's writes out of the next.
  vi.resetModules();
  ({ initMemoryGallery } =
    await import('../../../src/osprey/interfaces/web_terminal/static/js/memory-gallery.js'));
});

afterEach(() => {
  document.getElementById('settings-drawer')?.dispatchEvent(new Event('drawer:close'));
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  delete window.__OSPREY_PREFIX__;
});

/** Init, load the gallery, and open the fixture file's detail view. */
async function openFixtureDetail() {
  initMemoryGallery();
  document.getElementById('tab-memory')?.dispatchEvent(new Event('drawer:tab-activate'));
  await flush();
  /** @type {HTMLElement} */ (document.querySelector('.memory-file-card')).click();
  await flush();
}

describe('deleteCurrentFile', () => {
  test('prepends window.__OSPREY_PREFIX__ to the DELETE (multi-user deployments)', async () => {
    window.__OSPREY_PREFIX__ = '/u/alice';
    stubFetch({ ok: true });
    vi.stubGlobal(
      'confirm',
      vi.fn(() => true)
    );

    await openFixtureDetail();
    /** @type {HTMLElement} */ (document.querySelector('.memory-delete-btn')).click();
    await flush();

    const fetchMock = /** @type {import('vitest').Mock} */ (fetch);
    const deleteCall = fetchMock.mock.calls.find(([, init]) => init?.method === 'DELETE');
    expect(deleteCall?.[0]).toBe(`/u/alice/api/claude-memory/${encodeURIComponent(FILE.filename)}`);
  });
});

describe('saveFile', () => {
  test('prepends window.__OSPREY_PREFIX__ to the PUT (multi-user deployments)', async () => {
    window.__OSPREY_PREFIX__ = '/u/alice';
    stubFetch({ ok: true, json: async () => FILE });

    await openFixtureDetail();
    const textarea = /** @type {HTMLTextAreaElement} */ (
      document.querySelector('.memory-edit-textarea')
    );
    textarea.value = 'edited content';
    // The save button starts disabled (editDirty === false); an 'input'
    // event flips editDirty and re-renders the actions bar (a new node),
    // so the save button must be re-queried afterward.
    textarea.dispatchEvent(new Event('input'));
    /** @type {HTMLElement} */ (document.querySelector('.memory-save-btn')).click();
    await flush();

    const fetchMock = /** @type {import('vitest').Mock} */ (fetch);
    const putCall = fetchMock.mock.calls.find(([, init]) => init?.method === 'PUT');
    expect(putCall?.[0]).toBe(`/u/alice/api/claude-memory/${encodeURIComponent(FILE.filename)}`);
  });
});

describe('promptCreateFile', () => {
  test('prepends window.__OSPREY_PREFIX__ to the POST (multi-user deployments)', async () => {
    window.__OSPREY_PREFIX__ = '/u/alice';
    stubFetch({ ok: true, json: async () => ({ filename: 'new-topic.md' }) });
    vi.stubGlobal(
      'prompt',
      vi.fn(() => 'new-topic.md')
    );

    initMemoryGallery();
    document.getElementById('tab-memory')?.dispatchEvent(new Event('drawer:tab-activate'));
    await flush();
    /** @type {HTMLElement} */ (document.querySelector('.memory-new-btn')).click();
    await flush();

    const fetchMock = /** @type {import('vitest').Mock} */ (fetch);
    const postCall = fetchMock.mock.calls.find(([, init]) => init?.method === 'POST');
    expect(postCall?.[0]).toBe('/u/alice/api/claude-memory');
  });
});

describe('line gauge', () => {
  test('reads the limit and warning threshold the server serves', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({
        ok: true,
        json: async () => ({
          files: [{ filename: 'MEMORY.md', is_primary: true, line_count: 45, size: 900 }],
          line_limit: 50,
          line_warning: 40,
        }),
      }))
    );

    initMemoryGallery();
    document.getElementById('tab-memory')?.dispatchEvent(new Event('drawer:tab-activate'));
    await flush();

    const fill = /** @type {HTMLElement} */ (document.querySelector('.memory-line-gauge-fill'));
    expect(fill.classList.contains('memory-gauge-warn')).toBe(true);
    expect(fill.classList.contains('memory-gauge-over')).toBe(false);
    const gauge = /** @type {HTMLElement} */ (document.querySelector('.memory-line-gauge'));
    expect(gauge.title).toBe('45/50 lines (truncated after 50)');
  });
});

describe('a failed write', () => {
  test.each([
    [
      'without a server detail',
      {
        ok: false,
        status: 500,
        json: async () => {
          throw new SyntaxError('not JSON');
        },
      },
      'Save failed (HTTP 500)',
    ],
    [
      'with a server detail',
      { ok: false, status: 409, json: async () => ({ detail: 'file changed on disk' }) },
      'Save failed: file changed on disk',
    ],
  ])('names the action once, %s', async (_name, response, banner) => {
    stubFetch(response);

    await openFixtureDetail();
    const textarea = /** @type {HTMLTextAreaElement} */ (
      document.querySelector('.memory-edit-textarea')
    );
    textarea.value = 'edited content';
    textarea.dispatchEvent(new Event('input'));
    /** @type {HTMLElement} */ (document.querySelector('.memory-save-btn')).click();
    await flush();

    expect(document.querySelector('.memory-error')?.textContent).toBe(banner);
  });
});

describe('a listing from before a close', () => {
  test('landing after the newer listing does not replace it', async () => {
    /** @type {Array<(files: string[]) => void>} */
    const answers = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(
        () =>
          new Promise((resolve) => {
            answers.push((names) =>
              resolve({
                ok: true,
                json: async () => ({
                  files: names.map((filename) => ({ ...FILE, filename })),
                  line_limit: 200,
                  line_warning: 180,
                }),
              })
            );
          })
      )
    );
    const panel = /** @type {HTMLElement} */ (document.getElementById('tab-memory'));
    initMemoryGallery();
    panel.dispatchEvent(new Event('drawer:tab-activate'));
    document.getElementById('settings-drawer')?.dispatchEvent(new Event('drawer:close'));
    panel.dispatchEvent(new Event('drawer:tab-activate'));
    expect(answers).toHaveLength(2);

    answers[1](['newer.md']);
    await flush();
    answers[0](['older.md']);
    await flush();

    const names = [...document.querySelectorAll('.memory-file-name')].map((el) => el.textContent);
    expect(names).toEqual(['newer.md']);
  });
});

describe('the first listing', () => {
  test('shows the loading state alone, then the search bar with the files', async () => {
    /** @type {(value: unknown) => void} */
    let answer = () => {};
    vi.stubGlobal(
      'fetch',
      vi.fn(() => new Promise((resolve) => (answer = resolve)))
    );
    initMemoryGallery();
    document.getElementById('tab-memory')?.dispatchEvent(new Event('drawer:tab-activate'));
    await flush();

    const loading = /** @type {HTMLElement} */ (document.querySelector('.memory-loading'));
    const gallery = /** @type {HTMLElement} */ (document.querySelector('.memory-gallery-view'));
    expect(loading.style.display).toBe('flex');
    expect(loading.querySelector('.osprey-loading')).not.toBeNull();
    // Nothing to search yet, and nothing below the state that would jump up.
    expect(gallery.style.display).toBe('none');

    answer({
      ok: true,
      json: async () => ({ files: [FILE], line_limit: 200, line_warning: 180 }),
    });
    await flush();

    expect(loading.style.display).toBe('none');
    expect(gallery.style.display).toBe('');
    expect(document.querySelectorAll('.memory-file-name')).toHaveLength(1);
  });

  test('gives the search bar back when the listing fails', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        throw new Error('offline');
      })
    );
    initMemoryGallery();
    document.getElementById('tab-memory')?.dispatchEvent(new Event('drawer:tab-activate'));
    await flush();

    const gallery = /** @type {HTMLElement} */ (document.querySelector('.memory-gallery-view'));
    expect(gallery.style.display).toBe('');
    expect(document.querySelector('.memory-error')?.textContent).toContain('offline');
  });
});
