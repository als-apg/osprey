/**
 * The page-ready mark: one writer, and the shared start-up's rule.
 *
 *   npx vitest run tests/interfaces/design_system/js/page-ready.test.mjs
 *
 * A plain page is marked after its DOMContentLoaded handlers have run; a page
 * whose markup says `pending` is not, until it calls markPageReady() itself,
 * or until it throws or one of its own scripts fails to load, which marks it
 * failed; an end state stands. A framed page tells its parent each end state
 * once, on its own origin; a page that is not framed posts nothing.
 */

import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest';

import {
  PAGE_READY_ATTRIBUTE,
  PAGE_READY_MESSAGE,
  markPageReady,
  markPageReadyOnceParsed,
} from '/design-system/js/page-ready.js';

const root = () => document.documentElement;

/** A stand-in document still being parsed, with its own DOMContentLoaded. */
function parsingDocument() {
  const doc = document.implementation.createHTMLDocument('');
  Object.defineProperty(doc, 'readyState', { configurable: true, value: 'loading' });
  const fireParsed = () => {
    Object.defineProperty(doc, 'readyState', { configurable: true, value: 'interactive' });
    doc.dispatchEvent(new Event('DOMContentLoaded'));
  };
  return { doc, fireParsed };
}

beforeEach(() => {
  vi.useFakeTimers();
  root().removeAttribute(PAGE_READY_ATTRIBUTE);
});

afterEach(() => {
  vi.useRealTimers();
  root().removeAttribute(PAGE_READY_ATTRIBUTE);
});

describe('markPageReady', () => {
  test('writes data-page-ready="true" on <html>', () => {
    expect(PAGE_READY_ATTRIBUTE).toBe('data-page-ready');
    markPageReady();
    expect(root().getAttribute('data-page-ready')).toBe('true');
  });

  test('a second call changes nothing', () => {
    markPageReady();
    const observer = new MutationObserver(() => {});
    observer.observe(root(), { attributes: true });
    markPageReady();
    expect(observer.takeRecords()).toEqual([]);
    observer.disconnect();
    expect(root().getAttribute('data-page-ready')).toBe('true');
  });

  test('marks the document it is given, not the current one', () => {
    const { doc } = parsingDocument();
    markPageReady(doc);
    expect(doc.documentElement.getAttribute('data-page-ready')).toBe('true');
    expect(root().hasAttribute('data-page-ready')).toBe(false);
  });
});

describe('a pending page that throws', () => {
  const uncaughtError = () => window.dispatchEvent(new ErrorEvent('error', { message: 'boom' }));
  const unhandledRejection = () => window.dispatchEvent(new Event('unhandledrejection'));

  test('an uncaught error marks a pending page failed', () => {
    root().setAttribute('data-page-ready', 'pending');
    uncaughtError();
    expect(root().getAttribute('data-page-ready')).toBe('failed');
  });

  test('an unhandled rejection marks a pending page failed', () => {
    root().setAttribute('data-page-ready', 'pending');
    unhandledRejection();
    expect(root().getAttribute('data-page-ready')).toBe('failed');
  });

  test('a page that is not pending is left alone', () => {
    for (const fire of [uncaughtError, unhandledRejection]) {
      root().removeAttribute('data-page-ready');
      fire();
      expect(root().hasAttribute('data-page-ready')).toBe(false);

      root().setAttribute('data-page-ready', 'true');
      fire();
      expect(root().getAttribute('data-page-ready')).toBe('true');
    }
  });

  test('failed stands: a later markPageReady() changes nothing', () => {
    root().setAttribute('data-page-ready', 'pending');
    uncaughtError();
    markPageReady();
    expect(root().getAttribute('data-page-ready')).toBe('failed');
  });

  test('ready stands: an error after markPageReady() changes nothing', () => {
    root().setAttribute('data-page-ready', 'pending');
    markPageReady();
    uncaughtError();
    unhandledRejection();
    expect(root().getAttribute('data-page-ready')).toBe('true');
  });

  test('a resource that fails to load does not fail the page', () => {
    root().setAttribute('data-page-ready', 'pending');
    const img = document.createElement('img');
    document.body.append(img);
    img.dispatchEvent(new Event('error'));
    img.remove();
    expect(root().getAttribute('data-page-ready')).toBe('pending');
  });
});

describe('a pending page whose own script fails to load', () => {
  /**
   * Report a load failure on a new element the way a browser does: an
   * `error` event on the element itself, which does not bubble.
   * @param {string} tag
   * @param {Record<string, string>} [attrs]
   */
  function failToLoad(tag, attrs = {}) {
    const element = document.createElement(tag);
    for (const [name, value] of Object.entries(attrs)) element.setAttribute(name, value);
    document.head.append(element);
    element.dispatchEvent(new Event('error'));
    element.remove();
  }

  test('an own script that fails to load marks a pending page failed', () => {
    root().setAttribute('data-page-ready', 'pending');
    failToLoad('script', { type: 'module', src: '/static/js/app.js' });
    expect(root().getAttribute('data-page-ready')).toBe('failed');
  });

  test('a relative own script counts', () => {
    root().setAttribute('data-page-ready', 'pending');
    failToLoad('script', { type: 'module', src: 'panel.js' });
    expect(root().getAttribute('data-page-ready')).toBe('failed');
  });

  test('an inline module whose import failed counts', () => {
    root().setAttribute('data-page-ready', 'pending');
    failToLoad('script', { type: 'module' });
    expect(root().getAttribute('data-page-ready')).toBe('failed');
  });

  test.each([
    '/static/vendor/xterm.min.js',
    '/static/js/vendor/marked.min.js',
    'vendor/plotly.min.js',
    'https://cdn.example/x.js',
  ])('a vendor bundle that fails to load is exempt: %s', (src) => {
    root().setAttribute('data-page-ready', 'pending');
    failToLoad('script', { src });
    expect(root().getAttribute('data-page-ready')).toBe('pending');
  });

  test('a stylesheet or an image that fails to load does not fail the page', () => {
    root().setAttribute('data-page-ready', 'pending');
    failToLoad('link', { rel: 'stylesheet', href: '/static/css/x.css' });
    failToLoad('img', { src: '/static/img/x.png' });
    expect(root().getAttribute('data-page-ready')).toBe('pending');
  });

  test('a page that is not pending is left alone', () => {
    failToLoad('script', { src: '/static/js/app.js' });
    expect(root().hasAttribute('data-page-ready')).toBe(false);

    root().setAttribute('data-page-ready', 'true');
    failToLoad('script', { src: '/static/js/app.js' });
    expect(root().getAttribute('data-page-ready')).toBe('true');
  });

  test('ready stands: a script that fails to load after markPageReady() changes nothing', () => {
    root().setAttribute('data-page-ready', 'pending');
    markPageReady();
    failToLoad('script', { src: '/static/js/app.js' });
    expect(root().getAttribute('data-page-ready')).toBe('true');
  });
});

describe('a framed page tells its parent', () => {
  /**
   * A stand-in for a document framed by `parent`: its own `<html>`, and a
   * window whose parent is another window.
   * @param {{ origin?: string, pending?: boolean }} [options]
   */
  function framedDocument({ origin = 'https://hub.example', pending = true } = {}) {
    const doc = document.implementation.createHTMLDocument('');
    if (pending) doc.documentElement.setAttribute(PAGE_READY_ATTRIBUTE, 'pending');
    const postMessage = vi.fn();
    const view = { parent: { postMessage }, location: { origin } };
    Object.defineProperty(doc, 'defaultView', { configurable: true, value: view });
    return { doc, postMessage };
  }

  /** Frame the test's own window for the listeners the module put on it. */
  function frameThisWindow() {
    const postMessage = vi.fn();
    const own = Object.getOwnPropertyDescriptor(window, 'parent');
    Object.defineProperty(window, 'parent', { configurable: true, value: { postMessage } });
    const unframe = () => {
      if (own) Object.defineProperty(window, 'parent', own);
      else Reflect.deleteProperty(window, 'parent');
    };
    return { postMessage, unframe };
  }

  test('the message type is osprey-page-ready', () => {
    expect(PAGE_READY_MESSAGE).toBe('osprey-page-ready');
  });

  test("markPageReady() posts ready to the parent, on the page's own origin", () => {
    const { doc, postMessage } = framedDocument();
    markPageReady(doc);
    expect(postMessage.mock.calls).toEqual([
      [{ type: 'osprey-page-ready', state: 'ready' }, 'https://hub.example'],
    ]);
  });

  test('a plain page marked by the shared start-up posts ready too', () => {
    const { doc, postMessage } = framedDocument({ pending: false });
    markPageReadyOnceParsed(doc);
    expect(postMessage).not.toHaveBeenCalled();
    vi.runAllTimers();
    expect(postMessage.mock.calls).toEqual([
      [{ type: 'osprey-page-ready', state: 'ready' }, 'https://hub.example'],
    ]);
  });

  test('it is said once: a second call posts nothing', () => {
    const { doc, postMessage } = framedDocument();
    markPageReady(doc);
    markPageReady(doc);
    expect(postMessage).toHaveBeenCalledOnce();
  });

  test('a page already failed posts nothing on a late markPageReady()', () => {
    const { doc, postMessage } = framedDocument();
    doc.documentElement.setAttribute(PAGE_READY_ATTRIBUTE, 'failed');
    markPageReady(doc);
    expect(postMessage).not.toHaveBeenCalled();
  });

  test('a page that is not framed posts nothing', () => {
    // The test window is its own parent, as a top-level page is.
    const spy = vi.spyOn(window, 'postMessage');
    markPageReady();
    expect(root().getAttribute('data-page-ready')).toBe('true');
    expect(spy).not.toHaveBeenCalled();
    spy.mockRestore();

    const doc = document.implementation.createHTMLDocument('');
    expect(() => markPageReady(doc)).not.toThrow();
    expect(doc.documentElement.getAttribute('data-page-ready')).toBe('true');
  });

  // A `srcdoc` or `data:` page: its address names no origin to post to. (A
  // page sandboxed to an opaque origin at an http address does post, to that
  // address's origin; its parent receives it with the origin "null".)
  test('a page whose address has no origin cannot post, and is marked all the same', () => {
    const { doc, postMessage } = framedDocument({ origin: 'null' });
    postMessage.mockImplementation(() => {
      throw new SyntaxError("Invalid target origin 'null'");
    });
    expect(() => markPageReady(doc)).not.toThrow();
    expect(doc.documentElement.getAttribute('data-page-ready')).toBe('true');
  });

  test('a pending page that throws posts failed, once', () => {
    const { postMessage, unframe } = frameThisWindow();
    try {
      root().setAttribute('data-page-ready', 'pending');
      window.dispatchEvent(new Event('error'));
      window.dispatchEvent(new Event('error'));
      expect(root().getAttribute('data-page-ready')).toBe('failed');
      expect(postMessage.mock.calls).toEqual([
        [{ type: 'osprey-page-ready', state: 'failed' }, window.location.origin],
      ]);
    } finally {
      unframe();
    }
  });

  test('an error on a page that is not pending posts nothing', () => {
    const { postMessage, unframe } = frameThisWindow();
    try {
      window.dispatchEvent(new Event('error'));
      root().setAttribute('data-page-ready', 'pending');
      markPageReady();
      postMessage.mockClear();
      window.dispatchEvent(new Event('error'));
      expect(postMessage).not.toHaveBeenCalled();
    } finally {
      unframe();
    }
  });
});

describe('markPageReadyOnceParsed (the shared start-up)', () => {
  test('marks a plain page only after its DOMContentLoaded handlers have run', () => {
    const { doc, fireParsed } = parsingDocument();
    /** @type {(string | null)[]} */
    const seenByLaterHandler = [];
    markPageReadyOnceParsed(doc);
    // Registered after the start-up's own listener: it still runs first.
    doc.addEventListener('DOMContentLoaded', () => {
      seenByLaterHandler.push(doc.documentElement.getAttribute('data-page-ready'));
    });
    vi.runAllTimers();
    expect(doc.documentElement.hasAttribute('data-page-ready')).toBe(false);

    fireParsed();
    expect(seenByLaterHandler).toEqual([null]);
    vi.runAllTimers();
    expect(doc.documentElement.getAttribute('data-page-ready')).toBe('true');
  });

  test('called from a DOMContentLoaded handler, marks after that dispatch', () => {
    markPageReadyOnceParsed();
    expect(root().hasAttribute('data-page-ready')).toBe(false);
    vi.runAllTimers();
    expect(root().getAttribute('data-page-ready')).toBe('true');
  });

  test('leaves a pending page alone until it marks itself', () => {
    root().setAttribute('data-page-ready', 'pending');
    markPageReadyOnceParsed();
    vi.runAllTimers();
    expect(root().getAttribute('data-page-ready')).toBe('pending');

    markPageReady();
    expect(root().getAttribute('data-page-ready')).toBe('true');
  });

  test('initTheme() is the shared start-up', async () => {
    vi.resetModules();
    const { initTheme } = await import('/design-system/js/theme-manager.js');
    initTheme({ role: 'follower' });
    vi.runAllTimers();
    expect(root().getAttribute('data-page-ready')).toBe('true');
  });
});
