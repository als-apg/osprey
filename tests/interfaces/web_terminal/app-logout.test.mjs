// @ts-check
/**
 * Unit tests for the Web Terminal's sign-out wiring (app.js's `initSignOut`):
 *   npx vitest run tests/interfaces/web_terminal/app-logout.test.mjs
 *
 * Sign out is the sidebar footer's `#logout-btn`, and — on a deployment that
 * offers it (`html[data-landing-url]`) — the OSPREY mark too. Both ask first
 * (sign-out.js's dialog) and, on confirm, run logout.js's flow.
 *
 * Real logout closes M2 (warm-PTY-inheritance across users/visits): a
 * confirmed sign-out must (1) POST the server logout route
 * (routes/websocket.py's `logout_terminal`, prefix-aware via
 * `window.__OSPREY_PREFIX__` so it reaches this container's
 * `/api/terminal/logout` under `/u/<user>/`), (2) clear the client's stored
 * PTY session id (terminal.js's `clearStoredSessionId`), and only then (3)
 * navigate to the landing URL — in that order, so a fresh page load's
 * `initTerminal()` finds nothing to auto-resume. That fresh load is proven end
 * to end by test_logout_resume_browser.py; a boot with an empty pointer is
 * pinned by session-pointer-boot.test.mjs.
 *
 * Without the server's confirmation of (1) the page stays and says so: (2) and
 * (3) wait for Leave anyway, and every other way out reloads.
 *
 * app.js is imported afresh for each test, because a sign-out ends with the
 * page unloading: its modules hold state that only a new page load resets.
 * app.js's DOMContentLoaded bootstrap never fires in this environment (the
 * event has already passed by the time a test module is evaluated) —
 * `initSignOut` is exported precisely so it can be driven directly here
 * instead of relying on that bootstrap.
 *
 * sidebar-artifacts.js is mocked: app.js only calls its init, which this file
 * never reaches.
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/sidebar-artifacts.js', () => ({
  initSidebarArtifacts: vi.fn(),
  teardownSidebarArtifacts: vi.fn(),
}));

const APP_PATH = '../../../src/osprey/interfaces/web_terminal/static/js/app.js';
const CONFIRM_PATH = '../../../src/osprey/interfaces/web_terminal/static/js/posture-confirm.js';
const LOGOUT_PATH = '../../../src/osprey/interfaces/web_terminal/static/js/logout.js';
const API_PATH = '../../../src/osprey/interfaces/web_terminal/static/js/api.js';

const STORAGE_KEY = 'osprey-pty-session';

/** @type {() => void} */
let initSignOut;
/** @type {() => void} */
let dismissConfirm;

/** Render `#logout-btn` the way the server does when `landing_url` is set. */
function renderLogoutButton(/** @type {string} */ landingUrl) {
  document.body.innerHTML = `<button id="logout-btn" data-landing-url="${landingUrl}"></button>`;
  return /** @type {HTMLButtonElement} */ (document.getElementById('logout-btn'));
}

/** The sign-out dialog while it is up, or null. */
const dialog = () =>
  /** @type {HTMLElement|null} */ (
    document.querySelector('.posture-modal-overlay:not([data-closing])')
  );

/** The dialog's own button. @param {'confirm'|'cancel'} which */
function dialogButton(which) {
  const button = dialog()?.querySelector(`.posture-modal-${which}`);
  if (!(button instanceof HTMLButtonElement)) throw new Error('no sign-out dialog is up');
  return button;
}

/** Answer the sign-out dialog with Sign out. */
const confirmDialog = () => dialogButton('confirm').click();

/** The reason in the dialog that says the sign-out is not confirmed, or null. */
function refusalText() {
  const title = dialog()?.querySelector('.posture-modal-title')?.textContent;
  if (title !== 'Sign-out not confirmed') return null;
  return dialog()?.querySelector('.posture-modal-body')?.textContent;
}

/** Stand in for the page's own navigation. */
function stubLocation() {
  const assign = vi.fn();
  const reload = vi.fn();
  vi.stubGlobal('location', { origin: 'http://localhost:5000', assign, reload });
  return { assign, reload };
}

beforeEach(async () => {
  vi.resetModules();
  ({ initSignOut } = await import(APP_PATH));
  ({ dismissConfirm } = await import(CONFIRM_PATH));
  localStorage.clear();
  delete window.__OSPREY_PREFIX__;
});

afterEach(() => {
  dismissConfirm();
  vi.useRealTimers();
  document.body.innerHTML = '';
  delete document.documentElement.dataset.landingUrl;
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('initSignOut: no-op guards', () => {
  test.each([
    ['no logout button at all', ''],
    ['a button without data-landing-url (plain `osprey web`)', '<button id="logout-btn"></button>'],
  ])('does nothing with %s', (_case, markup) => {
    document.body.innerHTML = markup;
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);

    initSignOut();
    /** @type {HTMLButtonElement|null} */ (document.getElementById('logout-btn'))?.click();

    expect(dialog()).toBeNull();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  test('refuses an unsafe landing_url: never calls fetch or navigates', () => {
    const btn = renderLogoutButton('javascript:alert(1)');
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);
    const assign = vi.fn();
    vi.stubGlobal('location', { origin: 'http://localhost:5000', assign });
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});

    initSignOut();
    btn.click();
    confirmDialog();

    expect(fetchMock).not.toHaveBeenCalled();
    expect(assign).not.toHaveBeenCalled();
    expect(errSpy).toHaveBeenCalled();
    expect(dialog()).toBeNull();
    // The guard returns before the in-flight lock, so the button stays usable.
    expect(btn.disabled).toBe(false);
    expect(btn.hasAttribute('aria-busy')).toBe(false);
  });
});

test('leaving refuses an unsafe landing URL itself', async () => {
  const fetchMock = vi.fn();
  vi.stubGlobal('fetch', fetchMock);
  const { assign } = stubLocation();
  const { leave } = await import(LOGOUT_PATH);

  await expect(leave('javascript:alert(1)')).rejects.toThrow('unsafe landing_url');

  expect(fetchMock).not.toHaveBeenCalled();
  expect(assign).not.toHaveBeenCalled();
});

describe('initSignOut: the footer row asks first', () => {
  test('a click opens the sign-out dialog and sends nothing', () => {
    const btn = renderLogoutButton('/landing');
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);

    initSignOut();
    btn.click();

    expect(dialog()?.querySelector('.posture-modal-title')?.textContent).toBe(
      'Sign out of OSPREY?'
    );
    expect(fetchMock).not.toHaveBeenCalled();
    expect(btn.disabled).toBe(false);
  });

  test('Cancel closes the dialog and signs nobody out', async () => {
    const btn = renderLogoutButton('/landing');
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);
    const assign = vi.fn();
    vi.stubGlobal('location', { origin: 'http://localhost:5000', assign });

    initSignOut();
    btn.click();
    dialogButton('cancel').click();

    await Promise.resolve();
    expect(dialog()).toBeNull();
    expect(fetchMock).not.toHaveBeenCalled();
    expect(assign).not.toHaveBeenCalled();
  });
});

describe('initSignOut: the OSPREY mark', () => {
  /**
   * The brand link as index.html renders it, with a fragment href so the
   * click this file lets through does not navigate the test page away.
   */
  function renderBrand() {
    document.body.insertAdjacentHTML(
      'beforeend',
      '<a class="sidebar-brand" href="#home" aria-label="OSPREY">OSPREY</a>'
    );
    return /** @type {HTMLAnchorElement} */ (document.querySelector('a.sidebar-brand'));
  }

  /** Click the brand; returns whether the default (navigation) was prevented. */
  function clickBrand(/** @type {HTMLAnchorElement} */ brand) {
    const event = new MouseEvent('click', { bubbles: true, cancelable: true });
    brand.dispatchEvent(event);
    return event.defaultPrevented;
  }

  test('with sign-out available it opens the dialog instead of navigating', async () => {
    document.documentElement.dataset.landingUrl = '/landing';
    const btn = renderLogoutButton('/landing');
    const brand = renderBrand();
    const fetchMock = vi.fn(async () => ({
      ok: true,
      status: 200,
      json: async () => ({ status: 'ok' }),
    }));
    vi.stubGlobal('fetch', fetchMock);
    const assign = vi.fn();
    vi.stubGlobal('location', { origin: 'http://localhost:5000', assign });

    initSignOut();
    expect(clickBrand(brand)).toBe(true);
    expect(dialog()?.querySelector('.posture-modal-title')?.textContent).toBe(
      'Sign out of OSPREY?'
    );
    expect(fetchMock).not.toHaveBeenCalled();

    confirmDialog();
    await vi.waitFor(() => expect(assign).toHaveBeenCalledWith('/landing'));
    expect(fetchMock).toHaveBeenCalledWith('/api/terminal/logout', { method: 'POST' });
    // The mark is not a button: no lock lands on the footer row it did not click.
    expect(btn.hasAttribute('aria-busy')).toBe(false);
  });

  test('without a landing URL it stays a plain home link', () => {
    const brand = renderBrand();

    initSignOut();

    expect(clickBrand(brand)).toBe(false);
    expect(dialog()).toBeNull();
  });
});

describe('initSignOut: confirmed click flow', () => {
  test('POSTs the logout route, clears storage, then navigates -- in that order', async () => {
    localStorage.setItem(STORAGE_KEY, 'warm-session-id');
    const btn = renderLogoutButton('/landing');

    const fetchMock = vi.fn(async (/** @type {string} */ url, /** @type {any} */ opts) => {
      expect(url).toBe('/api/terminal/logout');
      expect(opts).toEqual({ method: 'POST' });
      // The stored pointer must still be intact when the request goes out —
      // the client only drops it after the server confirms.
      expect(localStorage.getItem(STORAGE_KEY)).toBe('warm-session-id');
      return { ok: true, status: 200, statusText: 'OK', json: async () => ({ status: 'ok' }) };
    });
    vi.stubGlobal('fetch', fetchMock);

    const assign = vi.fn((/** @type {string} */ url) => {
      // Cleared by the time navigation happens, so the landing -> return
      // round trip's initTerminal() has nothing to auto-resume.
      expect(localStorage.getItem(STORAGE_KEY)).toBeNull();
      expect(url).toBe('/landing');
    });
    vi.stubGlobal('location', { origin: 'http://localhost:5000', assign });

    initSignOut();
    btn.click();
    confirmDialog();

    await vi.waitFor(() => expect(assign).toHaveBeenCalledTimes(1));
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(localStorage.getItem(STORAGE_KEY)).toBeNull();
  });

  test('prepends window.__OSPREY_PREFIX__ to the logout route (multi-user deployments)', async () => {
    window.__OSPREY_PREFIX__ = '/u/alice';
    const btn = renderLogoutButton('/landing');

    const fetchMock = vi.fn(async () => ({
      ok: true,
      status: 200,
      statusText: 'OK',
      json: async () => ({ status: 'ok' }),
    }));
    vi.stubGlobal('fetch', fetchMock);
    const assign = vi.fn();
    vi.stubGlobal('location', { origin: 'http://localhost:5000', assign });

    initSignOut();
    btn.click();
    confirmDialog();

    await vi.waitFor(() => expect(assign).toHaveBeenCalled());
    expect(fetchMock).toHaveBeenCalledWith('/u/alice/api/terminal/logout', { method: 'POST' });
  });

  test('locks the button (disabled + aria-busy) while the request is in flight', async () => {
    const btn = renderLogoutButton('/landing');

    // Hold the request open so the in-flight window is observable before nav.
    /** @type {() => void} */
    let releaseFetch = () => {};
    const fetchMock = vi.fn(
      () =>
        new Promise((resolve) => {
          releaseFetch = () =>
            resolve({
              ok: true,
              status: 200,
              statusText: 'OK',
              json: async () => ({ status: 'ok' }),
            });
        })
    );
    vi.stubGlobal('fetch', fetchMock);
    const assign = vi.fn();
    vi.stubGlobal('location', { origin: 'http://localhost:5000', assign });

    initSignOut();
    btn.click();
    confirmDialog();

    // Request dispatched, not yet resolved: button is locked and announced,
    // and a second click can't fire a second POST.
    await vi.waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
    expect(btn.disabled).toBe(true);
    expect(btn.getAttribute('aria-busy')).toBe('true');
    expect(assign).not.toHaveBeenCalled();

    releaseFetch();
    await vi.waitFor(() => expect(assign).toHaveBeenCalledTimes(1));
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  test('no channel comes back between the teardown and the answer', async () => {
    vi.useFakeTimers();
    /** @type {any[]} */
    const sockets = [];
    class FakeSocket {
      static OPEN = 1;
      readyState = 1;
      constructor() {
        sockets.push(this);
      }
      close() {}
    }
    vi.stubGlobal('WebSocket', FakeSocket);
    const { assign } = stubLocation();
    // The server ends the sessions, which closes the terminal's socket, and
    // answers some seconds later. A page that reconnected in between would
    // start a new terminal behind the sign-out.
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        sockets[0].onclose({ code: 1006, reason: '' });
        await new Promise((resolve) => setTimeout(resolve, 10_000));
        return { ok: true, status: 200, json: async () => ({ status: 'ok' }) };
      })
    );
    const { createWebSocket } = await import(API_PATH);
    createWebSocket('/ws/terminal');
    const btn = renderLogoutButton('/landing');

    initSignOut();
    btn.click();
    confirmDialog();
    await vi.advanceTimersByTimeAsync(11_000);

    expect(assign).toHaveBeenCalledTimes(1);
    expect(sockets).toHaveLength(1);
  });
});

describe('initSignOut: the server did not confirm it', () => {
  const NO_ANSWER =
    'The server did not answer. The agent may still be running. ' +
    'Reload the page, then sign out again.';
  const LOGIN_REFUSED =
    'Your login is no longer valid, so the server refused the request and stopped nothing. ' +
    'The agent may still be running. ' +
    'Reload the page, sign in again, then sign out.';
  /** @param {number} status */
  const notConfirmed = (status) =>
    `The server did not confirm it (HTTP ${status}). ` +
    'The agent may still be running. Reload the page, then sign out again.';

  const networkDown = async () => {
    throw new TypeError('network down');
  };

  /** Sign out from the footer row of alice's page, with a stored session. */
  function signOutAsAlice() {
    window.__OSPREY_PREFIX__ = '/u/alice';
    localStorage.setItem(STORAGE_KEY, 'warm-session-id');
    const btn = renderLogoutButton('/landing');
    initSignOut();
    btn.click();
    confirmDialog();
  }

  test.each([
    ['401: the login lapsed', async () => new Response('', { status: 401 }), LOGIN_REFUSED],
    ['403', async () => Response.json({ status: 'ok' }, { status: 403 }), notConfirmed(403)],
    ['502', async () => new Response('<html>', { status: 502 }), notConfirmed(502)],
    ['200 with a page', async () => new Response('<html>Sign in</html>'), notConfirmed(200)],
    ['200 with {}', async () => Response.json({}), notConfirmed(200)],
    ['200 with null', async () => Response.json(null), notConfirmed(200)],
    ['no connection', networkDown, NO_ANSWER],
  ])('%s: the page stays and says it', async (_case, answer, sentence) => {
    const fetchMock = vi.fn(answer);
    vi.stubGlobal('fetch', fetchMock);
    const { assign, reload } = stubLocation();
    vi.spyOn(console, 'error').mockImplementation(() => {});

    signOutAsAlice();

    await vi.waitFor(() => expect(refusalText()).toBe(sentence));
    expect(dialogButton('cancel').textContent).toBe('Reload page');
    expect(dialogButton('confirm').textContent).toBe('Leave anyway');
    expect(document.activeElement).toBe(dialogButton('cancel'));
    // The auth session is not ended either, and the pointer still leads back.
    expect(fetchMock.mock.calls).toEqual([['/u/alice/api/terminal/logout', { method: 'POST' }]]);
    expect(localStorage.getItem(STORAGE_KEY)).toBe('warm-session-id');
    expect(assign).not.toHaveBeenCalled();
    expect(reload).not.toHaveBeenCalled();
  });

  test('no answer: it waits 30 s, then the page stays and says it', async () => {
    vi.useFakeTimers();
    vi.stubGlobal(
      'fetch',
      vi.fn(() => new Promise(() => {}))
    );
    const { assign } = stubLocation();
    vi.spyOn(console, 'error').mockImplementation(() => {});

    signOutAsAlice();

    await vi.advanceTimersByTimeAsync(29_999);
    expect(refusalText()).toBeNull();
    expect(dialogButton('confirm').disabled).toBe(true);
    await vi.advanceTimersByTimeAsync(1);
    expect(refusalText()).toBe(NO_ANSWER);
    expect(assign).not.toHaveBeenCalled();
  });

  test('a refusal reaches the operator from the OSPREY mark too', async () => {
    document.documentElement.dataset.landingUrl = '/landing';
    document.body.innerHTML = '<a class="sidebar-brand" href="#home">OSPREY</a>';
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('', { status: 401 }))
    );
    const { assign } = stubLocation();

    initSignOut();
    /** @type {HTMLElement} */ (document.querySelector('a.sidebar-brand')).click();
    confirmDialog();

    await vi.waitFor(() => expect(refusalText()).toBe(LOGIN_REFUSED));
    expect(assign).not.toHaveBeenCalled();
  });

  test('Reload page reloads and keeps the way back to the session', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('', { status: 401 }))
    );
    const { assign, reload } = stubLocation();

    signOutAsAlice();
    await vi.waitFor(() => expect(refusalText()).toBe(LOGIN_REFUSED));
    dialogButton('cancel').click();

    expect(reload).toHaveBeenCalledTimes(1);
    expect(assign).not.toHaveBeenCalled();
    expect(localStorage.getItem(STORAGE_KEY)).toBe('warm-session-id');
  });

  test.each([
    ['answers', async () => new Response('')],
    ['cannot be reached either', networkDown],
    ['hangs', () => new Promise(() => {})],
  ])('Leave anyway leaves when the login service %s', async (_case, authAnswer) => {
    vi.useFakeTimers();
    const fetchMock = vi.fn((/** @type {string} */ url) =>
      url.startsWith('/auth/') ? authAnswer() : networkDown()
    );
    vi.stubGlobal('fetch', fetchMock);
    const { assign, reload } = stubLocation();
    vi.spyOn(console, 'error').mockImplementation(() => {});

    signOutAsAlice();
    await vi.advanceTimersByTimeAsync(0);
    expect(refusalText()).toBe(NO_ANSWER);
    await vi.advanceTimersByTimeAsync(1_000);
    dialogButton('confirm').click();
    await vi.advanceTimersByTimeAsync(5_000);

    expect(assign.mock.calls).toEqual([['/landing']]);
    expect(fetchMock.mock.calls.map(([url]) => url)).toEqual([
      '/u/alice/api/terminal/logout',
      '/auth/logout?user=alice',
    ]);
    expect(localStorage.getItem(STORAGE_KEY)).toBeNull();
    expect(reload).not.toHaveBeenCalled();
  });
});

describe('initSignOut: auth-session chaining', () => {
  /** Every fetch the click made, in order. */
  function captureFetches() {
    /** @type {string[]} */
    const urls = [];
    const fetchMock = vi.fn(async (/** @type {string} */ url) => {
      urls.push(url);
      return { ok: true, status: 200, statusText: 'OK', json: async () => ({ status: 'ok' }) };
    });
    vi.stubGlobal('fetch', fetchMock);
    return { urls, fetchMock };
  }

  test('ends the auth session after the PTY teardown, before navigating', async () => {
    window.__OSPREY_PREFIX__ = '/u/alice';
    const btn = renderLogoutButton('/landing');
    const { urls } = captureFetches();
    const assign = vi.fn();
    vi.stubGlobal('location', { origin: 'http://localhost:5000', assign });

    initSignOut();
    btn.click();
    confirmDialog();

    await vi.waitFor(() => expect(assign).toHaveBeenCalledTimes(1));
    // Order matters: the terminal is torn down first, so a session that
    // outlives the request cannot still be driving a live PTY.
    expect(urls).toEqual(['/u/alice/api/terminal/logout', '/auth/logout?user=alice']);
  });

  test('sends exactly one user parameter, percent-encoded', async () => {
    // A roster name carrying the query's own delimiters: unencoded, it would
    // smuggle a second `user` parameter into the sidecar request.
    window.__OSPREY_PREFIX__ = '/u/a&user=b';
    const btn = renderLogoutButton('/landing');
    const { urls } = captureFetches();
    vi.stubGlobal('location', { origin: 'http://localhost:5000', assign: vi.fn() });

    initSignOut();
    btn.click();
    confirmDialog();

    await vi.waitFor(() => expect(urls).toHaveLength(2));
    const query = new URL(urls[1], 'http://localhost:5000').searchParams;
    // The route refuses a repeated `user` outright rather than picking one.
    expect(query.getAll('user')).toEqual(['a&user=b']);
    expect(urls[1]).toBe('/auth/logout?user=a%26user%3Db');
  });

  test("takes the user from the prefix's last segment, not from a spelled mount root", async () => {
    window.__OSPREY_PREFIX__ = '/m/carol';
    const btn = renderLogoutButton('/landing');
    const { urls } = captureFetches();
    vi.stubGlobal('location', { origin: 'http://localhost:5000', assign: vi.fn() });

    initSignOut();
    btn.click();
    confirmDialog();

    await vi.waitFor(() => expect(urls).toHaveLength(2));
    expect(urls).toEqual(['/m/carol/api/terminal/logout', '/auth/logout?user=carol']);
  });

  test('a trailing slash on the prefix does not empty the user', async () => {
    window.__OSPREY_PREFIX__ = '/u/alice/';
    const btn = renderLogoutButton('/landing');
    const { urls } = captureFetches();
    vi.stubGlobal('location', { origin: 'http://localhost:5000', assign: vi.fn() });

    initSignOut();
    btn.click();
    confirmDialog();

    await vi.waitFor(() => expect(urls).toHaveLength(2));
    expect(urls[1]).toBe('/auth/logout?user=alice');
  });

  test('carries same-origin credentials, or the session cookie never arrives', async () => {
    window.__OSPREY_PREFIX__ = '/u/alice';
    const btn = renderLogoutButton('/landing');
    const fetchMock = vi.fn(async () => ({
      ok: true,
      status: 200,
      statusText: 'OK',
      json: async () => ({ status: 'ok' }),
    }));
    vi.stubGlobal('fetch', fetchMock);
    vi.stubGlobal('location', { origin: 'http://localhost:5000', assign: vi.fn() });

    initSignOut();
    btn.click();
    confirmDialog();

    await vi.waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));
    expect(fetchMock).toHaveBeenLastCalledWith('/auth/logout?user=alice', {
      credentials: 'same-origin',
      cache: 'no-store',
    });
  });

  test('skips the sidecar entirely without a per-user prefix (plain `osprey web`)', async () => {
    const btn = renderLogoutButton('/landing');
    const { urls } = captureFetches();
    const assign = vi.fn();
    vi.stubGlobal('location', { origin: 'http://localhost:5000', assign });

    initSignOut();
    btn.click();
    confirmDialog();

    await vi.waitFor(() => expect(assign).toHaveBeenCalledTimes(1));
    expect(urls).toEqual(['/api/terminal/logout']);
  });

  test('still navigates when the sidecar answers 404 (authentication is off)', async () => {
    // The regression this shape exists to prevent: `location /auth/` is only
    // rendered when `auth.method != "none"`, and the app cannot tell the two
    // postures apart, so a *navigation* would strand a no-auth deployment on a
    // 404 instead of the landing page.
    window.__OSPREY_PREFIX__ = '/u/alice';
    const btn = renderLogoutButton('/landing');
    vi.stubGlobal(
      'fetch',
      vi.fn(async (/** @type {string} */ url) =>
        url.startsWith('/auth/')
          ? { ok: false, status: 404, statusText: 'Not Found' }
          : { ok: true, status: 200, statusText: 'OK', json: async () => ({ status: 'ok' }) }
      )
    );
    const assign = vi.fn();
    vi.stubGlobal('location', { origin: 'http://localhost:5000', assign });
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});

    initSignOut();
    btn.click();
    confirmDialog();

    await vi.waitFor(() => expect(assign).toHaveBeenCalledTimes(1));
    expect(assign).toHaveBeenCalledWith('/landing');
    // A 404 here is the expected answer, not a fault to shout about.
    expect(errSpy).not.toHaveBeenCalled();
  });

  test('still clears storage and navigates when the sidecar is unreachable', async () => {
    window.__OSPREY_PREFIX__ = '/u/alice';
    localStorage.setItem(STORAGE_KEY, 'warm-session-id');
    const btn = renderLogoutButton('/landing');
    vi.stubGlobal(
      'fetch',
      vi.fn(async (/** @type {string} */ url) => {
        if (url.startsWith('/auth/')) throw new Error('sidecar down');
        return { ok: true, status: 200, statusText: 'OK', json: async () => ({ status: 'ok' }) };
      })
    );
    const assign = vi.fn();
    vi.stubGlobal('location', { origin: 'http://localhost:5000', assign });
    vi.spyOn(console, 'error').mockImplementation(() => {});

    initSignOut();
    btn.click();
    confirmDialog();

    await vi.waitFor(() => expect(assign).toHaveBeenCalledTimes(1));
    expect(localStorage.getItem(STORAGE_KEY)).toBeNull();
    expect(assign).toHaveBeenCalledWith('/landing');
  });
});
