// @ts-check
/**
 * Unit tests for the settings drawer's entry points (settings.js):
 *   npx vitest run tests/interfaces/web_terminal/settings.test.mjs
 *
 * `openSettings` is the SINGLE entry the menu, the palette and a search answer
 * build on: it opens the drawer straight away, with no confirmation dialog in
 * front of it, and reports whether the drawer is open.
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

import {
  initSettings,
  openSettings,
  toggleSettings,
} from '../../../src/osprey/interfaces/web_terminal/static/js/settings.js';

describe('openSettings: the single entry', () => {
  /** @type {any} */ let drawer;
  /** @type {any} */ let fetchSpy;

  beforeEach(() => {
    localStorage.clear();
    document.body.innerHTML = `
      <button data-drawer-trigger="settings-drawer"></button>
      <div id="settings-drawer"></div>
    `;
    drawer = document.getElementById('settings-drawer');
    // The real osprey-drawer supplies open()/close(); the fixture stubs them.
    drawer.open = vi.fn(() => drawer.setAttribute('open', ''));
    drawer.close = vi.fn(() => drawer.removeAttribute('open'));
    fetchSpy = vi.fn(() => Promise.reject(new Error('no network in this test')));
    vi.stubGlobal('fetch', fetchSpy);
    initSettings();
  });

  afterEach(() => {
    localStorage.clear();
    vi.unstubAllGlobals();
  });

  test('opens the drawer at once and reports true, with no warning dialog', async () => {
    const result = await openSettings();

    expect(result).toBe(true);
    expect(drawer.open).toHaveBeenCalledTimes(1);
    expect(document.querySelector('.settings-warning-overlay')).toBeNull();
    expect(document.querySelector('.settings-warning-dialog')).toBeNull();
    // Opening asks the server nothing: no /health acknowledgement round-trip.
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  test('a fresh browser with nothing stored opens the drawer on every call', async () => {
    expect(await openSettings()).toBe(true);
    drawer.close();
    localStorage.clear();
    expect(await openSettings()).toBe(true);

    expect(drawer.open).toHaveBeenCalledTimes(2);
    expect(localStorage.length).toBe(0);
  });

  test('the More menu trigger opens the drawer directly', async () => {
    /** @type {HTMLElement} */ (
      document.querySelector('[data-drawer-trigger="settings-drawer"]')
    ).click();

    await vi.waitFor(() => expect(drawer.open).toHaveBeenCalledTimes(1));
    expect(document.querySelector('.settings-warning-dialog')).toBeNull();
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
