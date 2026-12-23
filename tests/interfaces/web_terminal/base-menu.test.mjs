// @ts-check
/**
 * The base context menu (base-menu.js):
 *   npx vitest run tests/interfaces/web_terminal/base-menu.test.mjs
 *
 * Covered: it opens where no place answers and stays away where one does or
 * declined; the browser keeps links, images and selected text; a document
 * without the menu's styles; a panel frame of the hub (all rows) and a
 * pop-out window (the theme row alone); what each row runs.
 *
 * place-menu.js and context-menu.js are the real modules. The theme is mocked.
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

const theme = { id: 'dark', toggle: vi.fn() };
vi.mock('/design-system/js/theme-manager.js', () => ({
  getTheme: () => theme.id,
  modeOf: (/** @type {string} */ id) => (id.endsWith('light') ? 'light' : 'dark'),
  toggleTheme: () => theme.toggle(),
}));

const BASE = '../../../src/osprey/interfaces/web_terminal/static/js/base-menu.js';
const PLACES = '../../../src/osprey/interfaces/web_terminal/static/js/place-menu.js';
const MENU = '../../../src/osprey/interfaces/design_system/static/js/context-menu.js';

/** @type {typeof import('../../../src/osprey/interfaces/web_terminal/static/js/base-menu.js')} */
let base;
/** @type {typeof import('../../../src/osprey/interfaces/web_terminal/static/js/place-menu.js')} */
let pm;
/** @type {typeof import('../../../src/osprey/interfaces/design_system/static/js/context-menu.js')} */
let cm;

const openPalette = vi.fn();

/** What base.css does for the menu, as far as the module asks. */
const MENU_STYLE = '.osprey-context-menu { position: fixed; }';

/** @param {string} value */
function stubPlatform(value) {
  Object.defineProperty(navigator, 'platform', { value, configurable: true });
  Object.defineProperty(navigator, 'userAgentData', { value: undefined, configurable: true });
}

/**
 * Give `doc` the menu's styles.
 * @param {Document} doc
 */
function style(doc) {
  const sheet = doc.createElement('style');
  sheet.textContent = MENU_STYLE;
  doc.head.append(sheet);
}

beforeEach(async () => {
  vi.resetModules();
  stubPlatform('MacIntel');
  theme.id = 'dark';
  theme.toggle.mockClear();
  openPalette.mockClear();
  cm = await import(MENU);
  pm = await import(PLACES);
  base = await import(BASE);
  document.head.innerHTML = '';
  style(document);
  document.body.innerHTML = `
    <div class="splitter"></div>
    <div class="chat"><p class="text">some text</p></div>
    <a class="link" href="/docs">Docs</a>
    <img class="image" alt="">
    <input class="field" type="text">
    <button id="more-btn" type="button"></button>
    <div id="more-menu" hidden><button data-more="shortcuts" type="button"></button></div>
    <button data-drawer-trigger="settings-drawer" type="button"></button>`;
  pm.installPlaceMenus(document);
  base.installBaseMenu({ openPalette });
});

afterEach(() => {
  cm.closeContextMenu();
  pm.resetPlaceMenus([document]);
  document.body.innerHTML = '';
  document.getSelection()?.removeAllRanges();
  stubPlatform('');
});

/** @param {string} sel */
const el = (sel) => /** @type {HTMLElement} */ (document.querySelector(sel));

/**
 * @param {Element} target
 * @param {MouseEventInit} [init]
 */
function rightClick(target, init = {}) {
  const View = /** @type {any} */ (target.ownerDocument.defaultView);
  const event = new View.MouseEvent('contextmenu', {
    bubbles: true,
    cancelable: true,
    button: 2,
    clientX: 40,
    clientY: 50,
    ...init,
  });
  target.dispatchEvent(event);
  return event;
}

/** @param {Document} [doc] */
const labels = (doc = document) =>
  [...doc.querySelectorAll('.osprey-context-menu .osprey-context-label')].map((n) => n.textContent);

/**
 * @param {string} label
 * @param {Document} [doc]
 */
function run(label, doc = document) {
  const rows = [...doc.querySelectorAll('.osprey-context-menu .osprey-context-item')];
  const row = rows.find((r) => r.querySelector('.osprey-context-label')?.textContent === label);
  /** @type {HTMLElement} */ (row).click();
}

const ALL = ['Switch to light', 'Search everything', 'Keyboard shortcuts', 'Settings'];

describe('where it opens', () => {
  test('on a surface with no menu of its own', () => {
    const event = rightClick(el('.splitter'));

    expect(event.defaultPrevented).toBe(true);
    expect(labels()).toEqual(ALL);
    expect(document.querySelector('.osprey-context-menu')?.getAttribute('aria-label')).toBe(
      'OSPREY'
    );
  });

  test('not where a place answers: that menu opens unchanged', () => {
    pm.registerPlace({
      match: '.chat',
      ariaLabel: 'Conversation',
      build: () => [{ label: 'Scroll to latest', run: () => {} }],
    });

    rightClick(el('.text'));

    expect(labels()).toEqual(['Scroll to latest']);
  });

  test('not where a place declined: the browser keeps the event', () => {
    pm.registerPlace({ match: '.chat', ariaLabel: 'Conversation', build: () => [] });

    const event = rightClick(el('.text'));

    expect(event.defaultPrevented).toBe(false);
    expect(labels()).toEqual([]);
  });

  test("not where a surface's own listener handled the event", () => {
    el('.splitter').addEventListener('contextmenu', (e) => e.preventDefault());

    rightClick(el('.splitter'));

    expect(labels()).toEqual([]);
  });

  test.each([
    ['a link', '.link'],
    ['an image', '.image'],
    ['a text field', '.field'],
  ])('not on %s: the browser keeps its menu', (_name, selector) => {
    const event = rightClick(el(selector));

    expect(event.defaultPrevented).toBe(false);
    expect(labels()).toEqual([]);
  });

  test('not on selected text', () => {
    const range = document.createRange();
    range.selectNodeContents(el('.text'));
    document.getSelection()?.addRange(range);

    const event = rightClick(el('.text'));

    expect(event.defaultPrevented).toBe(false);
  });

  test('not with Shift held', () => {
    const event = rightClick(el('.splitter'), { shiftKey: true });

    expect(event.defaultPrevented).toBe(false);
  });

  test('not in a document without the menu styles', () => {
    document.head.innerHTML = '';
    vi.resetModules();

    return (async () => {
      pm.resetPlaceMenus([document]);
      cm = await import(MENU);
      pm = await import(PLACES);
      base = await import(BASE);
      pm.installPlaceMenus(document);
      base.installBaseMenu({ openPalette });

      const event = rightClick(el('.splitter'));

      expect(event.defaultPrevented).toBe(false);
    })();
  });

  test('the menu key on a focused element opens it; on the bare page it does not', () => {
    const splitter = el('.splitter');
    splitter.tabIndex = 0;
    splitter.dispatchEvent(
      new KeyboardEvent('keydown', { key: 'ContextMenu', bubbles: true, cancelable: true })
    );
    expect(labels()).toEqual(ALL);
    cm.closeContextMenu();

    document.body.dispatchEvent(
      new KeyboardEvent('keydown', { key: 'ContextMenu', bubbles: true, cancelable: true })
    );
    expect(labels()).toEqual([]);
  });
});

describe('the rows', () => {
  test('the theme row names the other mode and prints the chord', () => {
    rightClick(el('.splitter'));
    const row = document.querySelector('.osprey-context-item');
    expect(row?.querySelector('.osprey-context-hint')?.textContent).toBe('⌘⇧L');
    cm.closeContextMenu();

    theme.id = 'light';
    rightClick(el('.splitter'));
    expect(labels()[0]).toBe('Switch to dark');
  });

  test('the chords read for the platform', () => {
    stubPlatform('Linux x86_64');
    rightClick(el('.splitter'));

    const hints = [...document.querySelectorAll('.osprey-context-hint')].map((n) => n.textContent);
    expect(hints).toEqual(['Ctrl+Shift+L', 'Ctrl+K', 'Ctrl+,']);
  });

  test('Switch to light toggles the theme', () => {
    rightClick(el('.splitter'));
    run('Switch to light');

    expect(theme.toggle).toHaveBeenCalledTimes(1);
  });

  test('Search everything opens the palette', () => {
    rightClick(el('.splitter'));
    run('Search everything');

    expect(openPalette).toHaveBeenCalledTimes(1);
  });

  test('Settings clicks the settings trigger', () => {
    const clicked = vi.fn();
    el('[data-drawer-trigger]').addEventListener('click', clicked);

    rightClick(el('.splitter'));
    run('Settings');

    expect(clicked).toHaveBeenCalledTimes(1);
  });

  test('Keyboard shortcuts opens ☰ More, then its shortcuts row', () => {
    /** @type {string[]} */
    const order = [];
    el('#more-btn').addEventListener('click', () => {
      order.push('more');
      el('#more-menu').hidden = false;
    });
    el('[data-more="shortcuts"]').addEventListener('click', () => order.push('shortcuts'));

    rightClick(el('.splitter'));
    run('Keyboard shortcuts');

    expect(order).toEqual(['more', 'shortcuts']);
  });

  test('with ☰ More already open, only the shortcuts row is clicked', () => {
    el('#more-menu').hidden = false;
    const more = vi.fn();
    const shortcuts = vi.fn();
    el('#more-btn').addEventListener('click', more);
    el('[data-more="shortcuts"]').addEventListener('click', shortcuts);

    rightClick(el('.splitter'));
    run('Keyboard shortcuts');

    expect(more).not.toHaveBeenCalled();
    expect(shortcuts).toHaveBeenCalledTimes(1);
  });
});

describe('panel frames and pop-out windows', () => {
  /** @returns {Document} a styled panel document in a frame of the hub */
  function panel() {
    const frame = document.createElement('iframe');
    document.body.append(frame);
    const doc = /** @type {Document} */ (frame.contentDocument);
    style(doc);
    doc.body.innerHTML = '<main class="page"><a class="link" href="/x">x</a></main>';
    frame.dispatchEvent(new Event('load'));
    return doc;
  }

  test('a panel frame of the hub gets every row, drawn in the panel', () => {
    const doc = panel();

    const event = rightClick(/** @type {Element} */ (doc.querySelector('.page')));

    expect(event.defaultPrevented).toBe(true);
    expect(labels(doc)).toEqual(ALL);
    expect(labels(document)).toEqual([]);
  });

  test("a panel's own menu wins", () => {
    const doc = panel();
    doc.querySelector('.page')?.addEventListener('contextmenu', (e) => e.preventDefault());

    rightClick(/** @type {Element} */ (doc.querySelector('.page')));

    expect(labels(doc)).toEqual([]);
  });

  test('a link in a panel keeps the browser menu', () => {
    const doc = panel();

    const event = rightClick(/** @type {Element} */ (doc.querySelector('.link')));

    expect(event.defaultPrevented).toBe(false);
  });

  test('a panel that does not load the menu styles gets the menu drawn over it by the hub', () => {
    const frame = document.createElement('iframe');
    document.body.append(frame);
    frame.getBoundingClientRect = () => /** @type {DOMRect} */ ({ left: 300, top: 100 });
    const doc = /** @type {Document} */ (frame.contentDocument);
    doc.body.innerHTML = '<main class="page"><a class="link" href="/x">x</a></main>';
    frame.dispatchEvent(new Event('load'));

    const event = rightClick(/** @type {Element} */ (doc.querySelector('.page')));

    expect(event.defaultPrevented).toBe(true);
    expect(labels(doc)).toEqual([]);
    expect(labels(document)).toEqual(ALL);
    const menu = /** @type {HTMLElement} */ (document.querySelector('.osprey-context-menu'));
    expect([menu.style.left, menu.style.top]).toEqual(['340px', '150px']);

    cm.closeContextMenu();
    const onLink = rightClick(/** @type {Element} */ (doc.querySelector('.link')));
    expect(onLink.defaultPrevented).toBe(false);
  });

  test('outside the hub window the theme row stands alone', () => {
    expect(base.baseMenuRows({ inHub: false, deps: { openPalette } }).map((r) => r.label)).toEqual([
      'Switch to light',
    ]);
  });
});
