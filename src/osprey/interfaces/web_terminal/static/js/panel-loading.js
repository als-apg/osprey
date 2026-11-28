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
 *   +400 ms  the tile is still blank (its document has not been parsed): the
 *            mark and "Loading <title>" fade in, centred, on the tile's
 *            surface.
 *   painted  the document has been parsed and the page is on view: mark and
 *            text fade out, the bar stays over the panel. This is the
 *            document's `interactive` state, not the frame's `load`, which
 *            one image or stream that never finishes holds back while the
 *            page is already in use.
 *   end      the panel is ready (or failed, and shows its own error): the bar
 *            fades out and the element leaves the page.
 * A tile still blank after SLOW_NOTICE_MS says so in one line. Over a page
 * that is on view there is only the bar, and it ends without a word
 * PAINTED_CAP_MS after the page was painted if the panel has not reported.
 *
 * A FRAME THIS PAGE MAY NOT READ
 * ------------------------------
 * Whether the document of a foreign or sandboxed page has been painted
 * cannot be seen from here, and a surface drawn over it could hide a page
 * that is in use. Such a tile shows the bar alone, until its page reports or
 * its frame has loaded.
 *
 * WHAT ENDS A LOAD
 * ----------------
 *   - the panel's message: `{type: 'osprey-page-ready', state: 'ready' |
 *     'failed'}` (design-system page-ready.js posts it), or the same payload
 *     as `canopy-host-page-ready`. Taken only from the window of a frame
 *     that is loading, at the hub's own origin or at an opaque one (a
 *     sandboxed panel's messages carry the origin "null"). A message from
 *     the document a reload is replacing is not the new document's and is
 *     dropped;
 *   - once painted: a document whose `<html data-page-ready>` reads `true`
 *     or `failed`, at that moment or when the mark changes later, for a page
 *     that writes the mark and posts nothing;
 *   - at the frame's `load`: a document with no such mark, or one this page
 *     may not read, which will never report and so is done once loaded;
 *   - the cap, for a page whose start-up never settles;
 *   - the tile's not-answering notice (dock-iframe.js): it takes the tile
 *     over, and the indicator leaves at once so the two never overlap;
 *   - the removal of the frame ({@link endPanelLoad} from whoever removes it).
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

/** How long a tile may stay blank before it says the load is slow. */
export const SLOW_NOTICE_MS = 8000;

/** The slow line. It names no cause: none is known here. */
export const SLOW_NOTICE_TEXT = 'Still loading. This is taking longer than usual.';

/** How long the bar may stay over a painted page that has not reported. */
export const PAINTED_CAP_MS = 20000;

/** How often a blank tile's frame is asked whether its document is parsed. */
const DOCUMENT_POLL_MS = 100;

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
 * @property {ReturnType<typeof setInterval> | undefined} poll
 * @property {MutationObserver | null} markObserver
 * @property {Document | null} replaced  the document on view when the load
 *   began: a reload's old one, which is not the one that is loading
 * @property {boolean} awaitsLoad  a reload of a frame this page may not read,
 *   until its `load`: the old document cannot be told from the new one
 */

/** @type {Map<string, PanelLoad>} panel id → its load, until the fade-out is over */
const loads = new Map();
let wired = false;

/**
 * Hear the panels' end-state messages. Only a message from the window of a
 * frame whose load is running counts: any other window, and a frame nested
 * inside a panel, is ignored. Its origin is the hub's own, or "null" for a
 * panel sandboxed to an opaque origin. The message of a document that a
 * reload is replacing is dropped.
 */
function wireReadyMessages() {
  if (wired) return;
  wired = true;
  window.addEventListener('message', (e) => {
    if (e.origin !== window.location.origin && e.origin !== 'null') return;
    const data = e.data;
    if (!data || !READY_MESSAGES.has(data.type) || !e.source) return;
    if (data.state !== 'ready' && data.state !== 'failed') return;
    for (const [panelId, load] of loads) {
      if (load.phase === 'done' || load.iframe.contentWindow !== e.source) continue;
      if (!showsReplacedDocument(load)) endPanelLoad(panelId);
      return;
    }
  });
}

/**
 * The document a frame shows, or null for one this page may not read (an
 * opaque or foreign origin) and for a frame that shows none yet.
 * @param {HTMLIFrameElement} iframe
 * @returns {Document | null}
 */
function frameDocument(iframe) {
  try {
    return iframe.contentDocument;
  } catch {
    return null;
  }
}

/**
 * Whether this page may read the document the frame is loading: `no` for a
 * frame sandboxed without `allow-same-origin` and for a foreign address,
 * `unknown` while the frame has no address yet (panel-iframe-factory.js
 * frames a panel only once the hub has said what it is).
 * @param {HTMLIFrameElement} iframe
 * @returns {'yes' | 'no' | 'unknown'}
 */
function readable(iframe) {
  const src = iframe.getAttribute('src');
  if (iframe.dataset.panelFrame === 'pending' || src === null) return 'unknown';
  if (iframe.hasAttribute('sandbox') && !iframe.sandbox.contains('allow-same-origin')) return 'no';
  try {
    return new URL(src, window.location.href).origin === window.location.origin ? 'yes' : 'no';
  } catch {
    return 'no';
  }
}

/**
 * Whether the frame still shows the document that the load is replacing, so
 * that what it says is not about the document that is loading.
 * @param {PanelLoad} load
 * @returns {boolean}
 */
function showsReplacedDocument(load) {
  if (readable(load.iframe) !== 'yes') return load.awaitsLoad;
  return load.replaced !== null && frameDocument(load.iframe) === load.replaced;
}

/**
 * The parsed document a blank tile's frame has arrived at, or null while it
 * shows none, the blank one it was created with, the one a reload replaces,
 * or one that is still being parsed.
 * @param {PanelLoad} load
 * @returns {Document | null}
 */
function parsedDocument(load) {
  const doc = frameDocument(load.iframe);
  if (!doc || doc === load.replaced || doc.URL === 'about:blank') return null;
  return doc.readyState === 'loading' ? null : doc;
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
  clearInterval(load.poll);
  load.poll = undefined;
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
 * @param {{ reload?: boolean }} [options] `reload`: the frame shows a document
 *   that this load replaces
 */
export function beginPanelLoad(panelId, iframe, title = panelId, { reload = false } = {}) {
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
  const load = {
    iframe,
    el,
    phase: 'blank',
    timers: [],
    poll: undefined,
    markObserver: null,
    replaced: reload ? frameDocument(iframe) : null,
    awaitsLoad: reload,
  };
  loads.set(panelId, load);
  iframe.setAttribute('aria-busy', 'true');

  // Both say the tile is blank, which is known only of a frame this page may
  // read; they are written when they show, so the live region announces them.
  const stillBlank = () => load.phase === 'blank' && readable(iframe) !== 'no';
  load.timers.push(
    setTimeout(() => {
      if (!stillBlank()) return;
      /** @type {HTMLElement} */ (state.querySelector('.osprey-loading-text')).textContent =
        `Loading ${title}`;
      el.dataset.veil = '';
    }, VEIL_DELAY_MS),
    setTimeout(() => {
      if (!stillBlank()) return;
      slow.textContent = SLOW_NOTICE_TEXT;
      el.dataset.slow = '';
    }, SLOW_NOTICE_MS)
  );
  // No event of a framed document reaches this page before `load`, so the
  // frame is asked. A frame that turns out not to be readable (the hub's
  // answer came after the text showed) loses the text: bar only.
  load.poll = setInterval(() => {
    if (readable(iframe) === 'no') {
      delete el.dataset.veil;
      delete el.dataset.slow;
    } else if (parsedDocument(load)) {
      documentPainted(panelId, load);
    }
  }, DOCUMENT_POLL_MS);

  // A tile already on screen (a reload) has its notice; a new tile's notice
  // takes the element when the adapter first paints it.
  for (const notice of document.querySelectorAll('.tile-notice')) {
    if (notice instanceof HTMLElement && notice.dataset.panel === panelId) {
      mountTileLoading(notice, panelId);
    }
  }
}

/**
 * The page is on view: the tile is no longer blank. The text and the slow
 * line go, the bar stays until the panel reports, its mark reads an end
 * state, or the cap is reached.
 * @param {string} panelId
 * @param {PanelLoad} load  a load in its `blank` phase, of a readable frame
 */
function documentPainted(panelId, load) {
  release(load);
  load.phase = 'painted';
  load.el.dataset.phase = 'painted';
  delete load.el.dataset.veil;
  delete load.el.dataset.slow;
  load.timers.push(setTimeout(() => endPanelLoad(panelId), PAINTED_CAP_MS));

  const root = frameDocument(load.iframe)?.documentElement;
  if (!root) return;
  if (isEndState(root.getAttribute(PAGE_READY_ATTRIBUTE))) {
    endPanelLoad(panelId);
    return;
  }
  // The message ends the load. A page that writes the mark and posts nothing
  // is heard on the mark itself.
  load.markObserver = new MutationObserver(() => {
    if (isEndState(root.getAttribute(PAGE_READY_ATTRIBUTE))) endPanelLoad(panelId);
  });
  load.markObserver.observe(root, { attributes: true, attributeFilter: [PAGE_READY_ATTRIBUTE] });
}

/**
 * The frame has loaded. Ends the load for a document that will never report:
 * one this page may not read, or one with no page-ready mark. A document
 * whose mark is pending keeps the bar until it reports or the cap is reached.
 * @param {string} panelId
 * @param {HTMLIFrameElement} iframe
 */
export function panelDocumentLoaded(panelId, iframe) {
  const load = loads.get(panelId);
  if (!load || load.iframe !== iframe || load.phase === 'done') return;
  load.awaitsLoad = false;
  load.replaced = null;
  const root = frameDocument(iframe)?.documentElement ?? null;
  if (!root || root.getAttribute(PAGE_READY_ATTRIBUTE) === null) {
    endPanelLoad(panelId);
    return;
  }
  if (load.phase === 'blank') documentPainted(panelId, load);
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
