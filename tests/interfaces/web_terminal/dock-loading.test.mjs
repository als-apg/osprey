// @ts-check
/**
 * Unit tests for where the dock iframe adapter draws a tile's LOADING
 * INDICATOR (panel-loading.js, mounted by dock-iframe.js):
 *
 *   npx vitest run tests/interfaces/web_terminal/dock-loading.test.mjs
 *
 * The indicator's own steps are pinned in panel-loading.test.mjs. These tests
 * run the real adapter and the real indicator together and pin the seam:
 *
 *   - the indicator is a child of the panel's `.tile-notice`, so it has the
 *     tile body's rectangle and is hidden wherever the frame is hidden;
 *   - a load begun before the tile exists shows once the tile does;
 *   - reloadPanel begins a load; showing a live frame again begins none;
 *   - the not-answering notice ends a running load at once, and a load begun
 *     while the notice stands never shows over it;
 *   - with no dockview at all, the fallback host's one notice carries the
 *     indicator of whichever panel it shows.
 *
 * dockview and dock-workspace are stubbed at the module boundary exactly as in
 * dock-notice.test.mjs, over the same shared fake api (_dock-fake.mjs).
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

import { makeDockApi as makeApi, FakeResizeObserver, TERMINAL_LAYOUT } from './_dock-fake.mjs';

const JS = '../../../src/osprey/interfaces/web_terminal/static/js';
const ADAPTER = `${JS}/dock-iframe.js`;
const DOCK_APPLY = `${JS}/dock-apply.js`;

const { getDockApi, state, redock } = vi.hoisted(() => ({
  state: { api: /** @type {any} */ (null) },
  redock: { fn: /** @type {null | (() => void)} */ (null) },
  getDockApi: vi.fn(() => /** @type {any} */ (null)),
}));
getDockApi.mockImplementation(() => state.api);

vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/dock-workspace.js', () => ({
  getDockApi,
  defaultServiceWidth: () => 600,
  setServiceRedock: (/** @type {() => void} */ fn) => {
    redock.fn = fn;
  },
  onDragGesture: () => [],
}));

beforeEach(() => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
  vi.resetModules();
  vi.clearAllMocks();
  getDockApi.mockImplementation(() => state.api);
  state.api = null;
  redock.fn = null;
  vi.stubGlobal('ResizeObserver', FakeResizeObserver);
  document.body.innerHTML = '<div class="main-container"></div>';
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  document.body.innerHTML = '';
});

/**
 * A fresh adapter over `api` and a fresh layout holder showing the terminal
 * alone (no holder at all for a null api: fallback mode).
 * @param {any} api
 */
async function freshAdapter(api) {
  state.api = api;
  if (api) {
    const apply = await import(DOCK_APPLY);
    apply
      .initLayoutHolder({ api, guard: (/** @type {() => any} */ fn) => fn() })
      .restore(TERMINAL_LAYOUT);
  }
  const mod = await import(ADAPTER);
  mod.initDockIframeAdapter({ fallbackHost: null });
  return mod;
}

/**
 * happy-dom lays nothing out, so both rectangles the geometry math consumes are
 * stubbed: the overlay's origin and the tile's content box.
 * @param {any} api @param {string} placeholderId
 * @param {{left: number, top: number, width: number, height: number}} rect
 */
function stubTileRect(api, placeholderId, rect) {
  const overlay = /** @type {HTMLElement} */ (document.querySelector('.dock-iframe-overlay'));
  overlay.getBoundingClientRect = () => /** @type {any} */ ({ left: 100, top: 40 });
  const content = api.getPanel(placeholderId).group.element.querySelector('.dv-content-container');
  content.getBoundingClientRect = () => /** @type {any} */ (rect);
}

/**
 * Fire the adapter's dockview layout handler. happy-dom lays nothing out, and
 * the first geometry pass ran before the rectangle was stubbed.
 * @param {any} api
 */
function relayout(api) {
  api.onDidLayoutChange.mock.calls[0][0]();
}

const LOADING = `${JS}/panel-loading.js`;
const SINCE = '2:02 PM';

/** @returns {HTMLIFrameElement} */
function makeIframe() {
  return document.createElement('iframe');
}

/** @param {string} id @returns {HTMLElement} */
function noticeFor(id) {
  return /** @type {HTMLElement} */ (document.querySelector(`.tile-notice[data-panel="${id}"]`));
}

/** @param {string} id @returns {HTMLElement | null} */
const indicator = (id) => document.querySelector(`.tile-loading[data-panel="${id}"]`);

/**
 * What the frame factory does for a new panel: begin the load, then hand the
 * frame to the adapter, which mounts it.
 * @param {any} mod @param {any} loading @param {string} id @param {string} title
 */
function open(mod, loading, id, title) {
  const frame = makeIframe();
  loading.beginPanelLoad(id, frame, title);
  mod.adoptIframe(id, frame, { title });
  // The page in the frame is a panel that has not yet reported. (Mounting
  // gave the frame its blank document, so the mark is written after it.)
  frame.contentDocument?.documentElement.setAttribute('data-page-ready', 'pending');
  return frame;
}

/** A docked adapter with `channels` loading in a tile of its own. */
async function loadingTile() {
  const api = makeApi();
  const mod = await freshAdapter(api);
  const loading = await import(LOADING);
  const frame = open(mod, loading, 'channels', 'Channels');
  stubTileRect(api, 'iframe:channels', { left: 340, top: 90, width: 620, height: 480 });
  relayout(api);
  return { api, mod, loading, frame };
}

describe('the indicator is drawn in the tile notice', () => {
  test("a new panel's load shows as soon as its tile is placed", async () => {
    const { frame } = await loadingTile();
    const notice = noticeFor('channels');
    const el = /** @type {HTMLElement} */ (indicator('channels'));
    expect(el.parentElement).toBe(notice);
    expect(notice.parentElement?.classList.contains('dock-iframe-overlay')).toBe(true);
    // The notice has the tile body's rectangle; the indicator fills the notice.
    expect(notice.style.left).toBe('240px');
    expect(notice.style.top).toBe('50px');
    expect(notice.style.width).toBe('620px');
    expect(notice.style.height).toBe('480px');
    expect(notice.style.display).toBe('');
    expect(notice.style.pointerEvents).toBe('none');
    expect(el.dataset.phase).toBe('blank');
    expect(frame.getAttribute('aria-busy')).toBe('true');
    // The notice itself still says nothing.
    expect(notice.hasAttribute('data-unreachable')).toBe(false);
    expect(notice.querySelector('.tile-notice-text')?.textContent).toBe('');
  });

  test('later paints keep the one element where it is', async () => {
    const { api, mod } = await loadingTile();
    const el = indicator('channels');
    relayout(api);
    mod.setPanelReachable('other', true);
    relayout(api);
    expect(document.querySelectorAll('.tile-loading')).toHaveLength(1);
    expect(indicator('channels')).toBe(el);
    vi.advanceTimersByTime(400);
    expect(el?.querySelector('.osprey-loading-text')?.textContent).toBe('Loading Channels');
  });

  test('it is hidden wherever the frame is hidden, and its load runs on', async () => {
    const { api, mod, loading, frame } = await loadingTile();
    mod.concealPanel('channels');
    expect(noticeFor('channels').style.display).toBe('none');
    expect(noticeFor('channels').contains(indicator('channels'))).toBe(true);

    loading.panelDocumentLoaded('channels', frame);
    mod.focusPanel('channels');
    relayout(api);
    expect(noticeFor('channels').style.display).toBe('');
    expect(indicator('channels')?.dataset.phase).toBe('painted');
  });

  test('showing a live frame again begins no load', async () => {
    const { api, mod, loading, frame } = await loadingTile();
    loading.endPanelLoad('channels');
    vi.advanceTimersByTime(loading.FADE_OUT_MS);
    expect(indicator('channels')).toBeNull();

    mod.concealPanel('channels');
    mod.focusPanel('channels');
    relayout(api);
    vi.advanceTimersByTime(10000);
    expect(document.querySelector('.tile-loading')).toBeNull();
    expect(frame.hasAttribute('aria-busy')).toBe(false);
  });
});

describe('reloadPanel shows the load again', () => {
  test('a reload begins a load on the tile, titled like the tile', async () => {
    const { mod, loading, frame } = await loadingTile();
    loading.endPanelLoad('channels');
    vi.advanceTimersByTime(loading.FADE_OUT_MS);
    const reload = vi.fn();
    Object.defineProperty(frame, 'contentWindow', { value: { location: { reload } } });

    expect(mod.reloadPanel('channels')).toBe(true);
    expect(reload).toHaveBeenCalledOnce();
    const el = /** @type {HTMLElement} */ (indicator('channels'));
    expect(el.parentElement).toBe(noticeFor('channels'));
    expect(el.dataset.phase).toBe('blank');
    expect(frame.getAttribute('aria-busy')).toBe('true');
    vi.advanceTimersByTime(400);
    expect(el.querySelector('.osprey-loading-text')?.textContent).toBe('Loading Channels');
  });

  test('a panel with no frame begins none', async () => {
    const { mod } = await loadingTile();
    expect(mod.reloadPanel('ghost')).toBe(false);
    expect(indicator('ghost')).toBeNull();
  });
});

describe('the not-answering notice takes the tile over', () => {
  test('a running load ends at once when the notice appears', async () => {
    const { mod, frame } = await loadingTile();
    vi.advanceTimersByTime(9000);
    expect(indicator('channels')?.hasAttribute('data-slow')).toBe(true);

    mod.setPanelReachable('channels', false, SINCE);
    const notice = noticeFor('channels');
    expect(notice.hasAttribute('data-unreachable')).toBe(true);
    expect(notice.querySelector('.tile-notice-text')?.textContent).toContain(SINCE);
    expect(notice.querySelector('.tile-loading')).toBeNull();
    expect(frame.hasAttribute('aria-busy')).toBe(false);
  });

  test('a reload under a standing notice shows no indicator over it', async () => {
    const { mod, loading, frame } = await loadingTile();
    loading.endPanelLoad('channels', { atOnce: true });
    mod.setPanelReachable('channels', false, SINCE);
    Object.defineProperty(frame, 'contentWindow', { value: { location: { reload() {} } } });

    mod.reloadPanel('channels');
    vi.advanceTimersByTime(9000);
    expect(noticeFor('channels').querySelector('.tile-loading')).toBeNull();
    expect(noticeFor('channels').hasAttribute('data-unreachable')).toBe(true);
  });

  test('a load on a hidden tile ends when the tile shows its notice', async () => {
    const { api, mod } = await loadingTile();
    mod.concealPanel('channels');
    mod.setPanelReachable('channels', false, SINCE);
    mod.focusPanel('channels');
    relayout(api);
    expect(noticeFor('channels').hasAttribute('data-unreachable')).toBe(true);
    expect(document.querySelector('.tile-loading')).toBeNull();
  });
});

describe('fallback mode has no tiles', () => {
  /** @returns {Promise<{ mod: any, loading: any, host: HTMLElement }>} */
  async function fallback() {
    const host = document.createElement('div');
    host.id = 'panel-content';
    document.body.appendChild(host);
    state.api = null; // no dock shell at all
    const mod = await import(ADAPTER);
    const loading = await import(LOADING);
    mod.initDockIframeAdapter({ fallbackHost: host });
    return { mod, loading, host };
  }

  test("the host's one notice carries the indicator of the panel it shows", async () => {
    const { mod, loading, host } = await fallback();
    open(mod, loading, 'channels', 'Channels');
    mod.focusPanel('channels');
    const notice = /** @type {HTMLElement} */ (host.querySelector('.tile-notice'));
    expect(notice.querySelector('.tile-loading')?.getAttribute('data-panel')).toBe('channels');

    open(mod, loading, 'logbook', 'Logbook');
    mod.focusPanel('logbook');
    expect(host.querySelectorAll('.tile-notice')).toHaveLength(1);
    expect(
      [...host.querySelectorAll('.tile-loading')].map((el) => el.getAttribute('data-panel'))
    ).toEqual(['logbook']);

    // Back on the first panel, whose load is still running.
    mod.focusPanel('channels');
    expect(
      [...host.querySelectorAll('.tile-loading')].map((el) => el.getAttribute('data-panel'))
    ).toEqual(['channels']);
  });

  test('a reload of the shown panel shows on the host', async () => {
    const { mod, loading, host } = await fallback();
    const frame = open(mod, loading, 'channels', 'Channels');
    mod.focusPanel('channels');
    loading.endPanelLoad('channels', { atOnce: true });
    expect(host.querySelector('.tile-loading')).toBeNull();
    Object.defineProperty(frame, 'contentWindow', { value: { location: { reload() {} } } });

    mod.reloadPanel('channels');
    expect(host.querySelector('.tile-notice > .tile-loading')).not.toBeNull();
  });
});
