// @ts-check
/**
 * Unit tests for the sign-out dialog (sign-out.js):
 *   npx vitest run tests/interfaces/web_terminal/sign-out.test.mjs
 *
 * `confirmSignOut` asks with the shared confirm dialog (posture-confirm.js)
 * and, only on Sign out, runs logout.js's flow with the landing URL and the
 * button it was given. The dialog then stays up until the page unloads or a
 * second one says that the server did not confirm it.
 * logout.js is mocked: its flow, and what each answer of the server says, are
 * pinned by app-logout.test.mjs.
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

const SIGN_OUT_PATH = '../../../src/osprey/interfaces/web_terminal/static/js/sign-out.js';
const CONFIRM_PATH = '../../../src/osprey/interfaces/web_terminal/static/js/posture-confirm.js';

const { logout, leave } = vi.hoisted(() => ({ logout: vi.fn(), leave: vi.fn() }));
vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/logout.js', () => ({
  logout,
  leave,
  isSafeLandingUrl: () => true,
}));

/** @type {typeof import('../../../src/osprey/interfaces/web_terminal/static/js/sign-out.js').confirmSignOut} */
let confirmSignOut;
/** @type {typeof import('../../../src/osprey/interfaces/web_terminal/static/js/posture-confirm.js')} */
let confirms;

const REFUSAL = 'The server did not answer.';

/** The dialog while it is up — one on its way out carries `data-closing`. */
const dialog = () =>
  /** @type {HTMLElement|null} */ (
    document.querySelector('.posture-modal-overlay:not([data-closing])')
  );

/** @param {string} selector */
const inDialog = (selector) => {
  const node = dialog()?.querySelector(selector);
  if (!(node instanceof HTMLElement)) throw new Error(`no ${selector} in the dialog`);
  return node;
};

/** @param {'confirm'|'cancel'} which */
const button = (which) => /** @type {HTMLButtonElement} */ (inDialog(`.posture-modal-${which}`));

/** Press Escape on the page; returns the event. */
function pressEscape() {
  const event = new KeyboardEvent('keydown', { key: 'Escape', cancelable: true });
  document.dispatchEvent(event);
  return event;
}

/** Let everything that is already settled run. */
const settle = () => vi.advanceTimersByTimeAsync(0);

/** Leave logout() open; returns what settles it. */
function holdLogout() {
  /** @type {(refusal: string|null) => void} */
  let answer = () => {};
  logout.mockReturnValue(
    new Promise((resolve) => {
      answer = resolve;
    })
  );
  return async (/** @type {string|null} */ refusal) => {
    answer(refusal);
    await settle();
  };
}

/** Raise the dialog and click Sign out on it, against a server that refuses. */
async function refusedSignOut() {
  logout.mockResolvedValue(REFUSAL);
  confirmSignOut({ landingUrl: '/landing' });
  // A mouse click moves the focus to the button; click() alone does not.
  button('confirm').focus();
  button('confirm').click();
  await settle();
}

/** @type {import('vitest').Mock} */
let reload;

beforeEach(async () => {
  // A sign-out ends with the page unloading, so each test is a new page load.
  vi.resetModules();
  ({ confirmSignOut } = await import(SIGN_OUT_PATH));
  confirms = await import(CONFIRM_PATH);
  vi.useFakeTimers();
  logout.mockReset().mockResolvedValue(null);
  leave.mockReset().mockReturnValue(new Promise(() => {}));
  reload = vi.fn();
  vi.stubGlobal('location', { origin: 'http://localhost:5000', reload });
  document.body.innerHTML = '<button id="logout-btn" type="button">Sign out</button>';
});

afterEach(() => {
  confirms.dismissConfirm();
  vi.useRealTimers();
  document.body.innerHTML = '';
  vi.unstubAllGlobals();
});

describe('confirmSignOut', () => {
  test('asks in plain words, with Cancel and Sign out', () => {
    confirmSignOut({ landingUrl: '/landing' });

    expect(inDialog('.posture-modal-title').textContent).toBe('Sign out of OSPREY?');
    expect(inDialog('.posture-modal-body').textContent).toBe(
      'Your terminal and agent sessions end. Anything the agent is doing stops.'
    );
    expect(inDialog('.posture-modal-cancel').textContent).toBe('Cancel');
    expect(inDialog('.posture-modal-confirm').textContent).toBe('Sign out');
    expect(logout).not.toHaveBeenCalled();
  });

  test('Cancel has focus, so a stray Enter signs nobody out', () => {
    confirmSignOut({ landingUrl: '/landing' });

    expect(document.activeElement).toBe(inDialog('.posture-modal-cancel'));
  });

  test('Sign out runs logout with the landing URL and the button', () => {
    const row = /** @type {HTMLButtonElement} */ (document.getElementById('logout-btn'));
    confirmSignOut({ landingUrl: '/landing', button: row });

    button('confirm').click();

    expect(logout).toHaveBeenCalledTimes(1);
    expect(logout).toHaveBeenCalledWith('/landing', row);
  });

  test('with no button the flow runs with none', () => {
    confirmSignOut({ landingUrl: '/landing' });

    button('confirm').click();

    expect(logout).toHaveBeenCalledWith('/landing', null);
  });

  test('Cancel does nothing', () => {
    confirmSignOut({ landingUrl: '/landing' });

    button('cancel').click();

    expect(confirms.isConfirmUp()).toBe(false);
    expect(logout).not.toHaveBeenCalled();
  });

  test('Escape is the same as Cancel, and stops listening once the dialog is gone', () => {
    confirmSignOut({ landingUrl: '/landing' });

    pressEscape();
    expect(confirms.isConfirmUp()).toBe(false);
    expect(logout).not.toHaveBeenCalled();

    // A later Escape with no dialog up is left alone.
    expect(pressEscape().defaultPrevented).toBe(false);
    expect(reload).not.toHaveBeenCalled();
  });
});

describe('while the request is out', () => {
  test('the dialog stays up and locked, and nothing sends a second one', async () => {
    const answer = holdLogout();
    confirmSignOut({ landingUrl: '/landing' });
    const raised = dialog();
    button('confirm').click();

    const locked = () => {
      expect(dialog()).toBe(raised);
      expect(button('confirm').disabled).toBe(true);
      expect(button('cancel').disabled).toBe(true);
      expect(button('confirm').getAttribute('aria-busy')).toBe('true');
    };
    locked();

    button('confirm').click();
    button('cancel').click();
    pressEscape();
    // The palette's "Log out" is still within reach of the keyboard.
    confirmSignOut({ landingUrl: '/landing' });
    locked();
    expect(logout).toHaveBeenCalledTimes(1);

    // Confirmed: it stays like this until the landing page replaces the page.
    await answer(null);
    pressEscape();
    locked();
    expect(reload).not.toHaveBeenCalled();
  });

  test('a refusal is raised when another confirm took the place of the dialog', async () => {
    const answer = holdLogout();
    confirmSignOut({ landingUrl: '/landing' });
    button('confirm').click();
    const onDismiss = vi.fn();
    confirms.showConfirm({
      title: 'Stop the turn?',
      body: [],
      live: null,
      confirmLabel: 'Stop',
      onConfirm: () => {},
      onDismiss,
    });
    expect(reload).not.toHaveBeenCalled();

    await answer(REFUSAL);

    expect(onDismiss).toHaveBeenCalledTimes(1);
    expect(inDialog('.posture-modal-body').textContent).toBe(REFUSAL);
    pressEscape();
    expect(reload).toHaveBeenCalledTimes(1);
  });
});

describe('a refused sign-out', () => {
  test('says so in a dialog of its own, and Reload page has the focus', async () => {
    await refusedSignOut();

    expect(inDialog('.posture-modal-title').textContent).toBe('Sign-out not confirmed');
    // The reason alone: the promise that the agent stops is gone.
    expect(inDialog('.posture-modal-body').textContent).toBe(REFUSAL);
    expect(button('cancel').textContent).toBe('Reload page');
    expect(button('confirm').textContent).toBe('Leave anyway');
    expect(button('cancel').disabled).toBe(false);
    expect(document.activeElement).toBe(button('cancel'));
    expect(reload).not.toHaveBeenCalled();
    expect(leave).not.toHaveBeenCalled();
  });

  // The page no longer reconnects anything, so nothing may lead back to it.
  test.each([
    ['Reload page', () => button('cancel').click()],
    ['Escape', () => void pressEscape()],
    ['a dismissal from elsewhere', () => confirms.dismissConfirm()],
    ['another sign-out', () => confirmSignOut({ landingUrl: '/landing' })],
  ])('%s reloads the page', async (_case, act) => {
    await refusedSignOut();

    act();

    expect(reload).toHaveBeenCalledTimes(1);
    expect(leave).not.toHaveBeenCalled();
  });

  test('the second click of a double-click on Sign out does not leave', async () => {
    await refusedSignOut();

    await vi.advanceTimersByTimeAsync(250);
    button('confirm').click();
    expect(leave).not.toHaveBeenCalled();

    await vi.advanceTimersByTimeAsync(750);
    button('confirm').click();
    expect(leave).toHaveBeenCalledTimes(1);
  });

  test('Leave anyway leaves for the landing page, once, without a reload', async () => {
    await refusedSignOut();
    await vi.advanceTimersByTimeAsync(1_000);

    button('confirm').click();
    button('confirm').click();
    pressEscape();
    confirms.dismissConfirm();

    expect(leave.mock.calls).toEqual([['/landing']]);
    expect(logout).toHaveBeenCalledTimes(1);
    expect(reload).not.toHaveBeenCalled();
  });
});
