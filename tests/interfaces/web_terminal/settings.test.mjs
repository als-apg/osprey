// @ts-check
/**
 * Unit tests for the settings drawer's gated entry points (settings.js):
 *   npx vitest run tests/interfaces/web_terminal/settings.test.mjs
 *
 * `openSettings` is the SINGLE gated entry the menu, the palette and a search
 * answer build on: it must clear the warning gate before the drawer opens, and
 * report whether it did.
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

import {
  initSettings,
  openSettings,
  toggleSettings,
} from '../../../src/osprey/interfaces/web_terminal/static/js/settings.js';

const ACK_KEY = 'osprey-settings-warning-ack';

/** Stub `/health` (reached via fetchJSON) to hand back a server session id.
 * @param {string} sessionId */
function stubHealth(sessionId) {
  vi.stubGlobal(
    'fetch',
    vi.fn((url) =>
      String(url).endsWith('/health')
        ? Promise.resolve({
            ok: true,
            status: 200,
            statusText: 'OK',
            json: () => Promise.resolve({ session_id: sessionId }),
          })
        : Promise.resolve({
            ok: false,
            status: 500,
            statusText: 'Internal Server Error',
            json: () => Promise.resolve({ detail: 'boom' }),
          })
    )
  );
}

describe('openSettings: the gated entry', () => {
  /** @type {any} */ let drawer;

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
    initSettings();
  });

  afterEach(() => {
    localStorage.clear();
    vi.unstubAllGlobals();
  });

  test('opens the drawer and reports true once the gate is acknowledged', async () => {
    localStorage.setItem(ACK_KEY, 'srv-1');
    stubHealth('srv-1');

    const result = await openSettings();

    expect(drawer.open).toHaveBeenCalledTimes(1);
    expect(result).toBe(true);
  });

  test('a declined gate reports false and leaves the drawer closed', async () => {
    stubHealth('srv-1');

    const pending = openSettings();
    // No acknowledgement is stored, so the warning dialog asks; cancel it.
    await vi.waitFor(() => {
      const cancel = document.querySelector('.settings-warning-cancel');
      if (!cancel) throw new Error('warning not shown yet');
      /** @type {HTMLElement} */ (cancel).click();
    });

    expect(await pending).toBe(false);
    expect(drawer.open).not.toHaveBeenCalled();
  });

  test('toggleSettings closes an open drawer without asking again', async () => {
    localStorage.setItem(ACK_KEY, 'srv-1');
    stubHealth('srv-1');
    await openSettings();

    const result = await toggleSettings();

    expect(result).toBe(false);
    expect(drawer.close).toHaveBeenCalledTimes(1);
    expect(drawer.open).toHaveBeenCalledTimes(1);
  });

  test('with no drawer on the page it reports false', async () => {
    document.body.innerHTML = '';
    initSettings();

    expect(await openSettings()).toBe(false);
  });
});
