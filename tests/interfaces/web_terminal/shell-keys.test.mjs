// @ts-check
/**
 * Shortcuts that work wherever focus is (shell-keys.js):
 *   npx vitest run tests/interfaces/web_terminal/shell-keys.test.mjs
 *
 * Covered: the theme chord in the hub's document (claimed before the target
 * sees it) and in a panel frame; the hub shortcuts a panel frame hands to the
 * hub's document; a key the panel handled itself; a pop-out window, which
 * answers the theme chord and forwards nothing.
 *
 * The theme is mocked: these tests are about which key reaches what.
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

const toggleTheme = vi.fn();
vi.mock('/design-system/js/theme-manager.js', () => ({ toggleTheme: () => toggleTheme() }));

const { installShellKeys, resetShellKeys } =
  await import('../../../src/osprey/interfaces/web_terminal/static/js/shell-keys.js');

/** @param {string} value */
function stubPlatform(value) {
  Object.defineProperty(navigator, 'platform', { value, configurable: true });
  Object.defineProperty(navigator, 'userAgentData', { value: undefined, configurable: true });
}

/** Scopes the listeners a test adds to the shared document. */
let scope = new AbortController();

beforeEach(() => {
  stubPlatform('MacIntel');
  scope = new AbortController();
  toggleTheme.mockClear();
  resetShellKeys();
});

afterEach(() => {
  scope.abort();
  document.body.innerHTML = '';
  stubPlatform('');
});

/**
 * @param {EventTarget} target
 * @param {KeyboardEventInit} init
 */
function press(target, init) {
  const event = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, ...init });
  target.dispatchEvent(event);
  return event;
}

/** @returns {Document} a panel frame's document, in the hub's document */
function panelDoc() {
  const frame = document.createElement('iframe');
  document.body.append(frame);
  return /** @type {Document} */ (frame.contentDocument);
}

/** The keydowns the hub's document hears. */
function hubKeys() {
  /** @type {KeyboardEvent[]} */
  const heard = [];
  document.addEventListener('keydown', (e) => heard.push(e), { signal: scope.signal });
  return heard;
}

const THEME = { key: 'L', metaKey: true, shiftKey: true };

describe('in the hub document', () => {
  test('the theme chord toggles the theme and is kept from its target', () => {
    installShellKeys(document);
    const field = document.createElement('textarea');
    document.body.append(field);
    const reached = vi.fn();
    field.addEventListener('keydown', reached, { signal: scope.signal });

    const event = press(field, THEME);

    expect(toggleTheme).toHaveBeenCalledTimes(1);
    expect(event.defaultPrevented).toBe(true);
    expect(reached).not.toHaveBeenCalled();
  });

  test('Ctrl+Shift+L is the chord off macOS, and not on it', () => {
    installShellKeys(document);
    press(document.body, { key: 'L', ctrlKey: true, shiftKey: true });
    expect(toggleTheme).not.toHaveBeenCalled();

    stubPlatform('Linux x86_64');
    press(document.body, { key: 'L', ctrlKey: true, shiftKey: true });
    expect(toggleTheme).toHaveBeenCalledTimes(1);
  });

  test('installing twice answers once', () => {
    installShellKeys(document);
    installShellKeys(document);

    press(document.body, THEME);

    expect(toggleTheme).toHaveBeenCalledTimes(1);
  });
});

describe('in a panel frame of the hub', () => {
  test('the theme chord toggles the theme', () => {
    const doc = panelDoc();
    installShellKeys(document);

    const event = press(doc.body, THEME);

    expect(toggleTheme).toHaveBeenCalledTimes(1);
    expect(event.defaultPrevented).toBe(true);
  });

  test.each([
    ['Search everything', { key: 'k', metaKey: true }],
    ['Settings', { key: ',', metaKey: true }],
    ['the sidebar toggle', { key: '\\', metaKey: true }],
  ])('%s is handed to the hub document as the same key', (_name, init) => {
    const doc = panelDoc();
    installShellKeys(document);
    const heard = hubKeys();

    const event = press(doc.body, init);

    expect(event.defaultPrevented).toBe(true);
    expect(heard).toHaveLength(1);
    expect(heard[0].key).toBe(init.key);
    expect(heard[0].metaKey).toBe(true);
  });

  test('a key the panel handled itself is left alone', () => {
    const doc = panelDoc();
    installShellKeys(document);
    const heard = hubKeys();
    doc.body.addEventListener('keydown', (e) => e.preventDefault());

    press(doc.body, { key: 'k', metaKey: true });
    press(doc.body, THEME);

    expect(heard).toHaveLength(0);
    expect(toggleTheme).not.toHaveBeenCalled();
  });

  test('any other key stays in the panel', () => {
    const doc = panelDoc();
    installShellKeys(document);
    const heard = hubKeys();

    const event = press(doc.body, { key: 'a', metaKey: true });

    expect(event.defaultPrevented).toBe(false);
    expect(heard).toHaveLength(0);
  });

  test('a frame that loads later is heard too', () => {
    installShellKeys(document);
    const frame = document.createElement('iframe');
    document.body.append(frame);
    frame.dispatchEvent(new Event('load'));

    press(/** @type {Document} */ (frame.contentDocument).body, THEME);

    expect(toggleTheme).toHaveBeenCalledTimes(1);
  });
});

describe('in a pop-out window', () => {
  /** @returns {{popout: Document, panel: Document}} */
  function popout() {
    const shell = document.createElement('iframe');
    document.body.append(shell);
    const doc = /** @type {Document} */ (shell.contentDocument);
    const frame = doc.createElement('iframe');
    doc.body.append(frame);
    return { popout: doc, panel: /** @type {Document} */ (frame.contentDocument) };
  }

  test('the theme chord toggles the theme, in the window and in its panel', () => {
    const { popout: doc, panel } = popout();
    installShellKeys(doc);

    press(doc.body, THEME);
    press(panel.body, THEME);

    expect(toggleTheme).toHaveBeenCalledTimes(2);
  });

  test("the hub's other shortcuts are not forwarded: their chrome is elsewhere", () => {
    const { popout: doc, panel } = popout();
    installShellKeys(doc);
    const heard = hubKeys();

    const event = press(panel.body, { key: 'k', metaKey: true });

    expect(event.defaultPrevented).toBe(false);
    expect(heard).toHaveLength(0);
  });
});
