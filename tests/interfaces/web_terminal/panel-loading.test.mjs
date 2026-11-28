// @ts-check
/**
 * Unit tests for the loading indicator of a panel tile (panel-loading.js):
 *
 *   npx vitest run tests/interfaces/web_terminal/panel-loading.test.mjs
 *
 * One load runs from the creation of a panel's frame (or its reload) until
 * the panel says it can be driven:
 *
 *   - the bar is there at once; the mark and "Loading <title>" only for a
 *     tile still blank after VEIL_DELAY_MS, and they go when the document has
 *     loaded; the slow line comes after SLOW_NOTICE_MS;
 *   - the panel's message ends the load, under either name, and only from
 *     the hub's own origin and the window of a frame that is loading;
 *   - a load always ends: a document already marked, one with no mark, one
 *     this page may not read, a mark that changes with no message, and the
 *     not-answering notice, which takes the tile at once;
 *   - the element lives inside the panel's `.tile-notice`, takes no role of
 *     its own, and marks the frame `aria-busy` for as long as the load runs.
 *
 * How dock-iframe.js hands it the notice element, and how the frame factory
 * begins a load, are pinned in dock-loading.test.mjs and
 * panel-iframe-factory.test.mjs.
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

const MODULE = '../../../src/osprey/interfaces/web_terminal/static/js/panel-loading.js';
const SLOW_TEXT = 'Still loading. The connection to this server is slow.';

/** @type {any} */
let mod;

beforeEach(async () => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
  vi.resetModules();
  document.body.innerHTML = '';
  mod = await import(MODULE);
});

afterEach(() => {
  vi.useRealTimers();
  document.body.innerHTML = '';
});

/**
 * A frame in the document. Its blank document stands in for the panel's page;
 * `mark` writes that page's `<html data-page-ready>`.
 * @param {string | null} [mark]
 * @returns {HTMLIFrameElement}
 */
function frame(mark = 'pending') {
  const el = document.createElement('iframe');
  document.body.appendChild(el);
  setMark(el, mark);
  return el;
}

/** @param {HTMLIFrameElement} el @param {string | null} mark */
function setMark(el, mark) {
  const root = /** @type {Document} */ (el.contentDocument).documentElement;
  if (mark === null) root.removeAttribute('data-page-ready');
  else root.setAttribute('data-page-ready', mark);
}

/** A frame whose document this page may not read (an opaque origin). */
function opaqueFrame() {
  const el = document.createElement('iframe');
  document.body.appendChild(el);
  Object.defineProperty(el, 'contentDocument', {
    get() {
      throw new DOMException('Blocked a frame from accessing a cross-origin frame.');
    },
  });
  return el;
}

/** The tile's notice element, as dock-iframe.js builds it. */
function notice(/** @type {string} */ panelId) {
  const el = document.createElement('div');
  el.className = 'tile-notice';
  el.dataset.panel = panelId;
  el.setAttribute('role', 'status');
  el.setAttribute('aria-live', 'polite');
  const text = document.createElement('span');
  text.className = 'tile-notice-text';
  el.appendChild(text);
  document.body.appendChild(el);
  return el;
}

/** @param {string} id @returns {HTMLElement | null} */
const indicator = (id) => document.querySelector(`.tile-loading[data-panel="${id}"]`);

/** What the indicator of `id` shows right now. */
function shown(/** @type {string} */ id) {
  const el = indicator(id);
  if (!el) return null;
  return {
    phase: el.dataset.phase,
    veil: 'veil' in el.dataset,
    slow: 'slow' in el.dataset,
    text: el.querySelector('.osprey-loading-text')?.textContent ?? '',
    slowText: el.querySelector('.tile-loading-slow')?.textContent ?? '',
  };
}

/**
 * Deliver a message to the hub window as the browser would.
 * @param {any} data
 * @param {{ source?: any, origin?: string }} [from]
 */
function post(data, { source = null, origin = window.location.origin } = {}) {
  window.dispatchEvent(new MessageEvent('message', { data, origin, source }));
}

/** Begin a load for `channels` on a mounted tile. */
function begin(/** @type {string | null} */ mark = 'pending') {
  const host = notice('channels');
  const iframe = frame(mark);
  mod.beginPanelLoad('channels', iframe, 'Channels');
  return { host, iframe };
}

describe('the four steps of a load', () => {
  test('begin: the edge bar alone, in the tile notice, and the frame is busy', () => {
    const { host, iframe } = begin();
    const el = /** @type {HTMLElement} */ (indicator('channels'));
    expect(el.parentElement).toBe(host);
    expect(shown('channels')).toEqual({
      phase: 'blank',
      veil: false,
      slow: false,
      text: '',
      slowText: '',
    });
    const bar = /** @type {HTMLElement} */ (el.querySelector('.tile-loading-bar'));
    expect(bar.className).toBe('osprey-loading-bar osprey-loading-bar--edge tile-loading-bar');
    expect(bar.getAttribute('aria-hidden')).toBe('true');
    expect(iframe.getAttribute('aria-busy')).toBe('true');
  });

  test('a tile still blank after 400 ms gets the mark and "Loading <title>"', () => {
    begin();
    expect(mod.VEIL_DELAY_MS).toBe(400);
    vi.advanceTimersByTime(399);
    expect(shown('channels')).toMatchObject({ veil: false, text: '' });
    vi.advanceTimersByTime(1);
    expect(shown('channels')).toMatchObject({
      phase: 'blank',
      veil: true,
      text: 'Loading Channels',
    });
    const el = /** @type {HTMLElement} */ (indicator('channels'));
    const state = /** @type {HTMLElement} */ (el.querySelector('.tile-loading-veil > *'));
    expect(state.className).toBe('osprey-loading osprey-loading--compact');
    expect(state.querySelector('.osprey-loading-mark')).not.toBeNull();
    // The edge bar is the one bar: the centred block carries none.
    expect(el.querySelectorAll('.osprey-loading-bar')).toHaveLength(1);
  });

  test('the title falls back to the panel id', () => {
    notice('runs');
    mod.beginPanelLoad('runs', frame());
    vi.advanceTimersByTime(400);
    expect(shown('runs')?.text).toBe('Loading runs');
  });

  test('a document that loads within 400 ms never shows the mark and text', () => {
    const { iframe } = begin();
    vi.advanceTimersByTime(300);
    mod.panelDocumentLoaded('channels', iframe);
    vi.advanceTimersByTime(5000);
    expect(shown('channels')).toMatchObject({ phase: 'painted', veil: false, text: '' });
  });

  test('load: mark and text go, the bar stays over the panel until it reports', () => {
    const { iframe } = begin();
    vi.advanceTimersByTime(700);
    expect(shown('channels')?.veil).toBe(true);
    mod.panelDocumentLoaded('channels', iframe);
    expect(shown('channels')).toMatchObject({ phase: 'painted', veil: false });
    expect(iframe.getAttribute('aria-busy')).toBe('true');
    vi.advanceTimersByTime(3000);
    expect(shown('channels')).toMatchObject({ phase: 'painted', veil: false });
  });

  test('end: the bar fades, the frame is no longer busy, the element leaves', () => {
    const { iframe } = begin();
    mod.panelDocumentLoaded('channels', iframe);
    post({ type: 'osprey-page-ready', state: 'ready' }, { source: iframe.contentWindow });
    expect(shown('channels')).toMatchObject({ phase: 'done', veil: false, slow: false });
    expect(iframe.hasAttribute('aria-busy')).toBe(false);
    vi.advanceTimersByTime(mod.FADE_OUT_MS - 1);
    expect(indicator('channels')).not.toBeNull();
    vi.advanceTimersByTime(1);
    expect(indicator('channels')).toBeNull();
  });

  test('after 8 s without an end the slow line shows, in the start-up words', () => {
    const { iframe } = begin();
    mod.panelDocumentLoaded('channels', iframe);
    expect(mod.SLOW_NOTICE_MS).toBe(8000);
    expect(mod.SLOW_NOTICE_TEXT).toBe(SLOW_TEXT);
    vi.advanceTimersByTime(7999);
    expect(shown('channels')).toMatchObject({ slow: false, slowText: '' });
    vi.advanceTimersByTime(1);
    expect(shown('channels')).toMatchObject({ phase: 'painted', slow: true, slowText: SLOW_TEXT });
  });

  test('the slow line shows over a tile that is still blank, too', () => {
    begin();
    vi.advanceTimersByTime(8000);
    expect(shown('channels')).toMatchObject({ phase: 'blank', veil: true, slow: true });
  });

  test('a load that ended says nothing later', () => {
    const { iframe } = begin();
    post({ type: 'osprey-page-ready', state: 'ready' }, { source: iframe.contentWindow });
    vi.advanceTimersByTime(20000);
    expect(indicator('channels')).toBeNull();
    expect(iframe.hasAttribute('aria-busy')).toBe(false);
  });

  test('it takes no role and no focus of its own', () => {
    const { host } = begin();
    vi.advanceTimersByTime(8000);
    const el = /** @type {HTMLElement} */ (indicator('channels'));
    expect(el.querySelector('[role], [tabindex], button, a, input')).toBeNull();
    expect(el.hasAttribute('role')).toBe(false);
    // Its words are announced by the notice it sits in.
    expect(host.getAttribute('role')).toBe('status');
    expect(host.getAttribute('aria-live')).toBe('polite');
    expect(host.contains(el)).toBe(true);
    expect(document.activeElement).toBe(document.body);
  });
});

describe('the ready message', () => {
  test.each(['osprey-page-ready', 'canopy-host-page-ready'])('%s ends the load', (type) => {
    const { iframe } = begin();
    mod.panelDocumentLoaded('channels', iframe);
    post({ type, state: 'ready' }, { source: iframe.contentWindow });
    expect(shown('channels')?.phase).toBe('done');
  });

  test('failed ends it as well: the panel shows its own error', () => {
    const { iframe } = begin();
    mod.panelDocumentLoaded('channels', iframe);
    post({ type: 'osprey-page-ready', state: 'failed' }, { source: iframe.contentWindow });
    expect(shown('channels')?.phase).toBe('done');
    expect(iframe.hasAttribute('aria-busy')).toBe(false);
  });

  test('a ready that arrives before the document has loaded ends it too', () => {
    const { iframe } = begin();
    vi.advanceTimersByTime(500);
    post({ type: 'osprey-page-ready', state: 'ready' }, { source: iframe.contentWindow });
    expect(shown('channels')).toMatchObject({ phase: 'done', veil: false });
    // The load that follows does not start it again.
    mod.panelDocumentLoaded('channels', iframe);
    expect(shown('channels')?.phase).toBe('done');
  });

  test('a message from another origin is ignored', () => {
    const { iframe } = begin();
    mod.panelDocumentLoaded('channels', iframe);
    post(
      { type: 'osprey-page-ready', state: 'ready' },
      { source: iframe.contentWindow, origin: 'https://elsewhere.example' }
    );
    post(
      { type: 'osprey-page-ready', state: 'ready' },
      { source: iframe.contentWindow, origin: 'null' }
    );
    expect(shown('channels')?.phase).toBe('painted');
  });

  test('a message from a window that is no loading frame is ignored', () => {
    const { iframe } = begin();
    mod.panelDocumentLoaded('channels', iframe);
    const stranger = frame();
    post({ type: 'osprey-page-ready', state: 'ready' }, { source: stranger.contentWindow });
    post({ type: 'osprey-page-ready', state: 'ready' }, { source: window });
    post({ type: 'osprey-page-ready', state: 'ready' });
    expect(shown('channels')?.phase).toBe('painted');
  });

  test('another type, or a state that is no end state, is ignored', () => {
    const { iframe } = begin();
    mod.panelDocumentLoaded('channels', iframe);
    const source = iframe.contentWindow;
    post({ type: 'osprey-navigate-ready', state: 'ready' }, { source });
    post({ type: 'osprey-page-ready', state: 'pending' }, { source });
    post({ type: 'osprey-page-ready' }, { source });
    post('osprey-page-ready', { source });
    post(null, { source });
    expect(shown('channels')?.phase).toBe('painted');
  });

  test('it ends the load of the frame that sent it, and no other', () => {
    const { iframe } = begin();
    notice('logbook');
    const other = frame();
    mod.beginPanelLoad('logbook', other, 'Logbook');
    mod.panelDocumentLoaded('channels', iframe);
    mod.panelDocumentLoaded('logbook', other);
    post({ type: 'osprey-page-ready', state: 'ready' }, { source: other.contentWindow });
    expect(shown('logbook')?.phase).toBe('done');
    expect(shown('channels')?.phase).toBe('painted');
  });
});

describe('a load always ends', () => {
  test.each(['true', 'failed'])('a document already marked %s ends it at load', (mark) => {
    const { iframe } = begin(mark);
    mod.panelDocumentLoaded('channels', iframe);
    expect(shown('channels')?.phase).toBe('done');
    expect(iframe.hasAttribute('aria-busy')).toBe(false);
  });

  test('a document with no mark will never report: it ends at load', () => {
    const { iframe } = begin(null);
    vi.advanceTimersByTime(600);
    mod.panelDocumentLoaded('channels', iframe);
    expect(shown('channels')).toMatchObject({ phase: 'done', veil: false });
  });

  test('a document this page may not read ends at load', () => {
    const host = notice('custom');
    const iframe = opaqueFrame();
    mod.beginPanelLoad('custom', iframe, 'Custom');
    expect(host.querySelector('.tile-loading')).not.toBeNull();
    mod.panelDocumentLoaded('custom', iframe);
    expect(shown('custom')?.phase).toBe('done');
  });

  test('a pending mark that changes with no message ends it', async () => {
    const { iframe } = begin('pending');
    mod.panelDocumentLoaded('channels', iframe);
    expect(shown('channels')?.phase).toBe('painted');
    setMark(iframe, 'true');
    await Promise.resolve();
    await vi.advanceTimersByTimeAsync(0);
    expect(shown('channels')?.phase).toBe('done');
  });

  test('the not-answering notice takes the tile at once', () => {
    const { host, iframe } = begin();
    vi.advanceTimersByTime(9000);
    expect(shown('channels')).toMatchObject({ veil: true, slow: true });
    host.dataset.unreachable = '';
    mod.mountTileLoading(host, 'channels');
    expect(indicator('channels')).toBeNull();
    expect(iframe.hasAttribute('aria-busy')).toBe(false);
    // Nothing of it comes back: not at the load, not on a later paint.
    mod.panelDocumentLoaded('channels', iframe);
    mod.mountTileLoading(host, 'channels');
    vi.advanceTimersByTime(20000);
    expect(host.querySelector('.tile-loading')).toBeNull();
  });

  test('a load event for a panel with no load, or for another frame, does nothing', () => {
    const { iframe } = begin();
    expect(() => mod.panelDocumentLoaded('ghost', iframe)).not.toThrow();
    mod.panelDocumentLoaded('channels', frame('true'));
    expect(shown('channels')?.phase).toBe('blank');
    expect(() => mod.endPanelLoad('ghost')).not.toThrow();
  });
});

describe('reload and re-showing', () => {
  test('a later document of a frame whose load ended starts no indicator', () => {
    const { iframe } = begin('true');
    mod.panelDocumentLoaded('channels', iframe);
    vi.advanceTimersByTime(mod.FADE_OUT_MS);
    expect(indicator('channels')).toBeNull();
    // A link followed inside the panel, a cap renewal: a load event, no begin.
    mod.panelDocumentLoaded('channels', iframe);
    vi.advanceTimersByTime(10000);
    expect(indicator('channels')).toBeNull();
    expect(iframe.hasAttribute('aria-busy')).toBe(false);
  });

  test('a reload runs the whole indicator again', () => {
    const { host, iframe } = begin('true');
    mod.panelDocumentLoaded('channels', iframe);
    vi.advanceTimersByTime(1000);

    setMark(iframe, 'pending');
    mod.beginPanelLoad('channels', iframe, 'Channels');
    expect(host.querySelectorAll('.tile-loading')).toHaveLength(1);
    expect(shown('channels')).toMatchObject({ phase: 'blank', veil: false });
    expect(iframe.getAttribute('aria-busy')).toBe('true');
    vi.advanceTimersByTime(400);
    expect(shown('channels')).toMatchObject({ veil: true, text: 'Loading Channels' });
    mod.panelDocumentLoaded('channels', iframe);
    expect(shown('channels')).toMatchObject({ phase: 'painted', veil: false });
    post({ type: 'osprey-page-ready', state: 'ready' }, { source: iframe.contentWindow });
    expect(shown('channels')?.phase).toBe('done');
  });

  test('a reload during a running load replaces it; the old timers are dead', () => {
    const { host, iframe } = begin();
    vi.advanceTimersByTime(7900);
    const first = indicator('channels');
    mod.beginPanelLoad('channels', iframe, 'Channels');
    expect(first?.isConnected).toBe(false);
    expect(host.querySelectorAll('.tile-loading')).toHaveLength(1);
    vi.advanceTimersByTime(200); // 8.1 s after the first begin
    expect(shown('channels')).toMatchObject({ phase: 'blank', veil: false, slow: false });
  });

  test('a reload while the last bar is still fading keeps the new one', () => {
    const { iframe } = begin('true');
    mod.panelDocumentLoaded('channels', iframe);
    vi.advanceTimersByTime(100);
    mod.beginPanelLoad('channels', iframe, 'Channels');
    vi.advanceTimersByTime(mod.FADE_OUT_MS);
    expect(shown('channels')?.phase).toBe('blank');
  });
});

describe('mountTileLoading — the notice element carries the indicator', () => {
  test('a load begun before the tile exists is mounted when its notice is painted', () => {
    const iframe = frame();
    mod.beginPanelLoad('channels', iframe, 'Channels');
    expect(indicator('channels')).toBeNull();
    const host = notice('channels');
    mod.mountTileLoading(host, 'channels');
    expect(indicator('channels')?.parentElement).toBe(host);
    // Painting again moves nothing.
    const el = indicator('channels');
    mod.mountTileLoading(host, 'channels');
    expect(host.querySelectorAll('.tile-loading')).toHaveLength(1);
    expect(indicator('channels')).toBe(el);
  });

  test("a notice that changes panel drops the other panel's indicator", () => {
    const host = notice('channels');
    mod.beginPanelLoad('channels', frame(), 'Channels');
    mod.beginPanelLoad('logbook', frame(), 'Logbook');
    expect(host.querySelector('.tile-loading')?.getAttribute('data-panel')).toBe('channels');

    host.dataset.panel = 'logbook';
    mod.mountTileLoading(host, 'logbook');
    expect(
      [...host.querySelectorAll('.tile-loading')].map((el) => el.getAttribute('data-panel'))
    ).toEqual(['logbook']);

    host.dataset.panel = '';
    mod.mountTileLoading(host, null);
    expect(host.querySelector('.tile-loading')).toBeNull();
    // The notice's own text child is never touched.
    expect(host.querySelector('.tile-notice-text')).not.toBeNull();

    // Back on the first panel, whose load is still running.
    host.dataset.panel = 'channels';
    mod.mountTileLoading(host, 'channels');
    expect(host.querySelector('.tile-loading')?.getAttribute('data-panel')).toBe('channels');
  });

  test('a panel with no load mounts nothing', () => {
    const host = notice('channels');
    mod.mountTileLoading(host, 'channels');
    expect(host.querySelector('.tile-loading')).toBeNull();
  });
});
