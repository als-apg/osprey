// @ts-check
/* OSPREY Web Terminal — the loading indicator of a panel tile
 *
 * From the moment a panel's frame is created until the panel says it can be
 * driven, its tile shows that it is working. Without this the tile body is a
 * flat rectangle while the document is on the wire, and an empty layout while
 * the panel fetches its first data.
 *
 * ONE LOAD, FOUR STEPS
 * --------------------
 *   begin    the design system's loading bar (loading.js) sweeps along the
 *            top edge of the tile body; the frame is `aria-busy`.
 *   +400 ms  the tile is still blank (its document has not loaded): the mark
 *            and "Loading <title>" fade in, centred, on the tile's surface.
 *   load     the document has loaded: mark and text fade out, the bar stays
 *            over the panel.
 *   end      the panel is ready (or failed, and shows its own error): the bar
 *            fades out and the element leaves the page.
 * After SLOW_NOTICE_MS without an end, one line says the connection is slow,
 * in the start-up screen's words (shell-boot.js).
 *
 * WHAT ENDS A LOAD
 * ----------------
 *   - the panel's message: `{type: 'osprey-page-ready', state: 'ready' |
 *     'failed'}` (design-system page-ready.js posts it), or the same payload
 *     as `canopy-host-page-ready`. Taken only from the hub's own origin, and
 *     only from the window of a frame that is loading;
 *   - at the frame's `load`: a document whose `<html data-page-ready>` already
 *     reads `true` or `failed`; a document with no such mark, or one this page
 *     may not read (a third-party page, a panel at an opaque origin), which
 *     will never report and so is done once loaded;
 *   - after `load`, the mark of a readable document changing to an end state,
 *     for a page that writes the mark and posts nothing;
 *   - the tile's not-answering notice (dock-iframe.js): it takes the tile
 *     over, and the indicator leaves at once so the two never overlap.
 *
 * WHERE IT IS DRAWN
 * -----------------
 * The element is a child of the panel's `.tile-notice` (dock-iframe.js), the
 * pointer-inert polite live region the adapter already sizes to the tile
 * body: it is placed, hidden and shown by the notice's own geometry, in the
 * dock and in the fallback host alike, and its words are announced by that
 * region. dock-iframe.js hands the notice over with {@link mountTileLoading}
 * on every paint. It never takes a pointer event or the focus.
 *
 * A load is begun for a frame's first document and for a reload. A live
 * frame shown again begins none.
 */

import { loadingBar, loadingState } from '/design-system/js/loading.js';

/** How long a tile may stay blank before the mark and the text appear. */
export const VEIL_DELAY_MS = 400;

/** How long a load may take before the tile says the connection is slow. */
export const SLOW_NOTICE_MS = 8000;

/** The slow line; the start-up screen's sentence (shell-boot.js). */
export const SLOW_NOTICE_TEXT = 'Still loading. The connection to this server is slow.';

/** How long the element stays in the page after its load ended, to fade out. */
export const FADE_OUT_MS = 300;

/** The `<html>` attribute a panel's page-ready mark lives in (page-ready.js). */
const PAGE_READY_ATTRIBUTE = 'data-page-ready';

/** The message types a panel reports its end state with. */
const READY_MESSAGES = new Set(['osprey-page-ready', 'canopy-host-page-ready']);

/**
 * The event a frame gets each time a load of it begins, the first one and
 * every reload. Whoever watches the load for a page that never arrives
 * (panel-iframe-factory.js) starts its clock again on it.
 */
export const PANEL_LOAD_BEGIN = 'osprey-panel-load-begin';

const ELEMENT_CLASS = 'tile-loading';

/**
 * One load in progress.
 * @typedef {object} PanelLoad
 * @property {HTMLIFrameElement} iframe
 * @property {HTMLElement} el            the `.tile-loading` element
 * @property {'blank' | 'painted' | 'done'} phase
 * @property {Array<ReturnType<typeof setTimeout>>} timers
 * @property {MutationObserver | null} markObserver
 */

/** @type {Map<string, PanelLoad>} panel id → its load, until the fade-out is over */
const loads = new Map();
let wired = false;

/**
 * Hear the panels' end-state messages. Only a message from the hub's own
 * origin counts, and only from the window of a frame whose load is running:
 * any other same-origin window, and a frame nested inside a panel, is ignored.
 */
function wireReadyMessages() {
  if (wired) return;
  wired = true;
  window.addEventListener('message', (e) => {
    if (e.origin !== window.location.origin) return;
    const data = e.data;
    if (!data || !READY_MESSAGES.has(data.type) || !e.source) return;
    if (data.state !== 'ready' && data.state !== 'failed') return;
    for (const [panelId, load] of loads) {
      if (load.phase !== 'done' && load.iframe.contentWindow === e.source) {
        endPanelLoad(panelId);
        return;
      }
    }
  });
}

/**
 * The `<html>` element of the document a frame shows, or null for a document
 * this page may not read (an opaque or foreign origin).
 * @param {HTMLIFrameElement} iframe
 * @returns {HTMLElement | null}
 */
function readableRoot(iframe) {
  try {
    return iframe.contentDocument?.documentElement ?? null;
  } catch {
    return null;
  }
}

/** @param {string | null} mark @returns {boolean} */
const isEndState = (mark) => mark === 'true' || mark === 'failed';

/**
 * Stop a load's timers and its watch on the panel's mark.
 * @param {PanelLoad} load
 */
function release(load) {
  for (const timer of load.timers) clearTimeout(timer);
  load.timers = [];
  load.markObserver?.disconnect();
  load.markObserver = null;
}

/**
 * Take a load's element out of the page and forget the load, unless a newer
 * load of the same panel has replaced it.
 * @param {string} panelId
 * @param {PanelLoad} load
 */
function discard(panelId, load) {
  release(load);
  load.el.remove();
  if (loads.get(panelId) === load) loads.delete(panelId);
}

/**
 * Start the indicator for a panel's frame: at its creation, and at a reload.
 * A load of the same panel still running is replaced.
 * @param {string} panelId
 * @param {HTMLIFrameElement} iframe
 * @param {string} [title] the tile's title, for "Loading <title>"
 */
export function beginPanelLoad(panelId, iframe, title = panelId) {
  wireReadyMessages();
  const previous = loads.get(panelId);
  if (previous) discard(panelId, previous);
  iframe.dispatchEvent(new Event(PANEL_LOAD_BEGIN));

  const el = document.createElement('div');
  el.className = ELEMENT_CLASS;
  el.dataset.panel = panelId;
  el.dataset.phase = 'blank';
  const veil = document.createElement('div');
  veil.className = 'tile-loading-veil';
  const state = loadingState({ bar: false, compact: true });
  veil.append(state);
  const slow = document.createElement('p');
  slow.className = 'tile-loading-slow';
  const bar = loadingBar({ edge: true });
  bar.classList.add('tile-loading-bar');
  el.append(veil, slow, bar);

  /** @type {PanelLoad} */
  const load = { iframe, el, phase: 'blank', timers: [], markObserver: null };
  loads.set(panelId, load);
  iframe.setAttribute('aria-busy', 'true');

  load.timers.push(
    setTimeout(() => {
      if (load.phase !== 'blank') return;
      // Written when it shows, so the live region announces it then.
      /** @type {HTMLElement} */ (state.querySelector('.osprey-loading-text')).textContent =
        `Loading ${title}`;
      el.dataset.veil = '';
    }, VEIL_DELAY_MS),
    setTimeout(() => {
      slow.textContent = SLOW_NOTICE_TEXT;
      el.dataset.slow = '';
    }, SLOW_NOTICE_MS)
  );

  // A tile already on screen (a reload) has its notice; a new tile's notice
  // takes the element when the adapter first paints it.
  for (const notice of document.querySelectorAll('.tile-notice')) {
    if (notice instanceof HTMLElement && notice.dataset.panel === panelId) {
      mountTileLoading(notice, panelId);
    }
  }
}

/**
 * The frame's document has loaded: the tile is no longer blank. Ends the load
 * for a document that is ready, has failed, or will never report; otherwise
 * the bar stays until the panel reports.
 * @param {string} panelId
 * @param {HTMLIFrameElement} iframe
 */
export function panelDocumentLoaded(panelId, iframe) {
  const load = loads.get(panelId);
  if (!load || load.iframe !== iframe || load.phase !== 'blank') return;
  load.phase = 'painted';
  load.el.dataset.phase = 'painted';
  delete load.el.dataset.veil;

  const root = readableRoot(iframe);
  const mark = root ? root.getAttribute(PAGE_READY_ATTRIBUTE) : null;
  if (!root || mark === null || isEndState(mark)) {
    endPanelLoad(panelId);
    return;
  }
  // Pending: the message ends the load. A page that writes the mark and posts
  // nothing is heard on the mark itself.
  load.markObserver = new MutationObserver(() => {
    if (isEndState(root.getAttribute(PAGE_READY_ATTRIBUTE))) endPanelLoad(panelId);
  });
  load.markObserver.observe(root, { attributes: true, attributeFilter: [PAGE_READY_ATTRIBUTE] });
}

/**
 * End a panel's load: the bar, the text and the slow line fade out, and the
 * element leaves the page once they have. `at once` skips the fade, for the
 * notice that takes the tile over. A panel with no running load is left alone.
 * @param {string} panelId
 * @param {{ atOnce?: boolean }} [options]
 */
export function endPanelLoad(panelId, { atOnce = false } = {}) {
  const load = loads.get(panelId);
  if (!load) return;
  if (load.phase !== 'done') {
    release(load);
    load.phase = 'done';
    load.el.dataset.phase = 'done';
    delete load.el.dataset.veil;
    delete load.el.dataset.slow;
    load.iframe.removeAttribute('aria-busy');
    load.timers.push(setTimeout(() => discard(panelId, load), FADE_OUT_MS));
  }
  if (atOnce) discard(panelId, load);
}

/**
 * Put a panel's loading element into the notice element that covers its tile
 * body, and take any other panel's out of it (the fallback host has one
 * notice for whichever panel it shows). Called by dock-iframe.js each time it
 * paints a notice. A notice that says the backend is not answering ends the
 * load at once: that notice has the tile.
 * @param {HTMLElement} notice   a `.tile-notice`
 * @param {string | null} panelId  the panel the notice stands for now
 */
export function mountTileLoading(notice, panelId) {
  for (const child of Array.from(notice.children)) {
    if (
      child instanceof HTMLElement &&
      child.classList.contains(ELEMENT_CLASS) &&
      child.dataset.panel !== panelId
    ) {
      child.remove();
    }
  }
  const load = panelId === null ? undefined : loads.get(panelId);
  if (!load || panelId === null) return;
  if ('unreachable' in notice.dataset) {
    endPanelLoad(panelId, { atOnce: true });
    return;
  }
  if (load.el.parentElement !== notice) notice.append(load.el);
}
