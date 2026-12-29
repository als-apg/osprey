// @ts-check
/**
 * Unit tests for the settings drawer's entry points (settings.js):
 *   npx vitest run tests/interfaces/web_terminal/settings.test.mjs
 *
 * `openSettings` is the SINGLE entry the menu, the palette and a search answer
 * build on: it opens the drawer straight away, with no confirmation dialog in
 * front of it, and reports whether the drawer is open. Its target is null for
 * the overview, else a section and whatever of its entry, kind, part and
 * heading the way in knows.
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

/** Every page the entry points build, with the targets each was shown. */
const pages = vi.hoisted(() => /** @type {Array<{ show: any, reset: any, options: any }>} */ ([]));

vi.mock(
  '../../../src/osprey/interfaces/web_terminal/static/js/settings-page/page.js',
  async (importOriginal) => {
    const real = /** @type {any} */ (await importOriginal());
    return {
      ...real,
      createSettingsPage: (/** @type {HTMLElement} */ mount, /** @type {any} */ options) => {
        const page = { show: vi.fn(async () => {}), reset: vi.fn(), options };
        pages.push(page);
        return page;
      },
    };
  }
);

import {
  initSettings,
  openSettings,
  targetOf,
  toggleSettings,
} from '../../../src/osprey/interfaces/web_terminal/static/js/settings.js';

/**
 * A page holding the settings drawer, its header and the page mount. The real
 * osprey-drawer supplies open()/close() and their events; the fixture stubs them.
 * @returns {any}
 */
function mountDrawer() {
  pages.length = 0;
  document.body.innerHTML = `
    <button data-drawer-trigger="settings-drawer"></button>
    <div id="settings-drawer">
      <div class="drawer-header"><button class="drawer-close-btn"></button></div>
      <div id="settings-page"></div>
    </div>
  `;
  const drawer = /** @type {any} */ (document.getElementById('settings-drawer'));
  drawer.open = vi.fn(() => {
    drawer.setAttribute('open', '');
    drawer.dispatchEvent(new CustomEvent('drawer:open'));
  });
  drawer.close = vi.fn(() => {
    drawer.removeAttribute('open');
    drawer.dispatchEvent(new CustomEvent('drawer:close'));
  });
  return drawer;
}

describe('openSettings: the single entry', () => {
  /** @type {any} */ let drawer;
  /** @type {any} */ let fetchSpy;

  beforeEach(() => {
    drawer = mountDrawer();
    fetchSpy = vi.fn(() => Promise.reject(new Error('no network in this test')));
    vi.stubGlobal('fetch', fetchSpy);
    initSettings();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  test('opens the drawer at once and reports true', async () => {
    const result = await openSettings();

    expect(result).toBe(true);
    expect(drawer.open).toHaveBeenCalledTimes(1);
    // Opening asks the server nothing: no /health acknowledgement round-trip.
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  test('toggleSettings closes an open drawer, then opens it again', async () => {
    await openSettings();

    expect(await toggleSettings()).toBe(false);
    expect(drawer.close).toHaveBeenCalledTimes(1);

    expect(await toggleSettings()).toBe(true);
    expect(drawer.open).toHaveBeenCalledTimes(2);
  });

  test('with no drawer on the page it reports false', async () => {
    document.body.innerHTML = '';
    initSettings();

    expect(await openSettings()).toBe(false);
  });
});

describe('targets: every way in names where the panel goes', () => {
  /** @type {any} */ let drawer;

  beforeEach(() => {
    drawer = mountDrawer();
    initSettings();
  });

  /** The targets the one page was shown, in order. */
  function shown() {
    expect(pages).toHaveLength(1);
    return pages[0].show.mock.calls.map((/** @type {any[]} */ call) => call[0]);
  }

  test('the page is built with the panel header, for Browse and the path', () => {
    expect(pages[0].options.header).toBe(drawer.querySelector('.drawer-header'));
  });

  test('no target opens the overview', async () => {
    await openSettings(null);
    expect(shown()).toEqual([null]);
  });

  test('the More menu row and the toggle open the overview', async () => {
    /** @type {HTMLElement} */ (
      document.querySelector('[data-drawer-trigger="settings-drawer"]')
    ).click();
    await vi.waitFor(() => expect(drawer.open).toHaveBeenCalledTimes(1));
    drawer.close();
    await toggleSettings();
    expect(shown()).toEqual([null, null]);
  });

  test('a section id widens to a target', async () => {
    await openSettings('checks');
    expect(shown()).toEqual([{ section: 'checks' }]);
  });

  test('a full target keeps its name, kind, part and heading', async () => {
    const target = {
      section: 'assistant',
      name: 'channel-finder',
      kind: 'helper',
      part: 'guidelines',
      heading: 'Submitting Results',
    };
    await openSettings(target);
    expect(shown()).toEqual([target]);
  });

  test('a target shown while open goes straight to the page', async () => {
    await openSettings(null);
    await openSettings({ section: 'notes' });
    expect(drawer.open).toHaveBeenCalledTimes(1);
    expect(shown()).toEqual([null, { section: 'notes' }]);
  });

  test('closing resets the page, so the next opening starts on the overview', async () => {
    await openSettings({ section: 'notes' });
    drawer.close();
    expect(pages[0].reset).toHaveBeenCalledTimes(1);
    await openSettings();
    expect(shown()).toEqual([{ section: 'notes' }, null]);
  });

  test('a palette answer keeps every field that names a place, and nothing else', () => {
    const answer = {
      kind: 'skill',
      title: 'session-report',
      detail: 'Writes a report',
      warn: false,
      section: 'assistant',
      name: 'session-report',
    };
    expect(targetOf(answer)).toEqual({
      section: 'assistant',
      name: 'session-report',
      kind: 'skill',
    });
    expect(targetOf({ section: 'assistant', kind: 'heading', part: 'p1', heading: 'h2' })).toEqual({
      section: 'assistant',
      kind: 'heading',
      part: 'p1',
      heading: 'h2',
    });
  });

  test('nothing, an empty id or a target without a section is the overview', () => {
    expect(targetOf(null)).toBeNull();
    expect(targetOf(undefined)).toBeNull();
    expect(targetOf('')).toBeNull();
    expect(targetOf(/** @type {any} */ ({ name: 'x' }))).toBeNull();
  });
});
