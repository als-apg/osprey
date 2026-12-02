// @ts-check
/* OSPREY Web Terminal — Context menus for the shell's places
 *
 * One dispatcher for every place of the shell that has a context menu but no
 * element of its own to listen on (the chat, the terminal, ...). A place is
 * registered once, with {@link registerPlace}; {@link installPlaceMenus} wires a
 * document — the hub's, and every pop-out window's, since the Agent pane moves
 * into one.
 *
 *   pointer   — a `contextmenu` the browser does not keep (declinesToBrowser),
 *               not already handled by a surface of its own (defaultPrevented),
 *               opens the menu of the innermost registered place holding the
 *               target, at the cursor.
 *   keyboard  — the menu key or Shift+F10 on a focused element opens that
 *               element's place menu at the element. Never declines for Shift.
 *
 * A place whose build returns no rows opens nothing and leaves the event alone,
 * so the browser's own menu shows. The listeners sit on the document's window,
 * in the bubble phase, so every surface's own listener (on an element or on the
 * document itself) has had its turn — and its `preventDefault` — first.
 *
 * The fallback place ({@link setFallbackPlace}) answers where no registered
 * place holds the target. It is asked only then: a place that declined (no
 * rows) has answered, and the browser's menu shows. Its element is the event's
 * target itself.
 *
 * A wired document's panel frames on this origin are wired with it, each as
 * its document loads (frame-docs.js). No registered place lives in a panel, so
 * there the fallback alone answers — after the panel's own listeners, like
 * everywhere else. The menu opens in the panel's document when that document
 * loads the design system's menu styles, and otherwise over the panel in the
 * nearest document holding it that does ({@link menuSite}): a page that does
 * not use the design system (CANOPY's viewer, JupyterLab) is not restyled.
 *
 * Imports only the design system's context-menu.js and the leaf frame-docs.js:
 * pane-window.js imports this module and must stay a leaf of the panel stack.
 */

import {
  declinesToBrowser,
  isContextMenuKey,
  openContextMenu,
  openContextMenuAt,
} from '/design-system/js/context-menu.js';
import { watchFrameDocs } from './frame-docs.js';

/** @typedef {import('/design-system/js/context-menu.js').MenuItem} MenuItem */

/**
 * @typedef {object} Place
 * @property {string | ((el: Element) => boolean)} match - a CSS selector the
 *   place's element matches, or a predicate on an element
 * @property {(el: Element, event: Event) => MenuItem[]} build - the rows for the
 *   place's element; none opens nothing
 * @property {string | ((el: Element) => string)} ariaLabel - the menu's name
 */

/** @type {Place[]} the registered places, in registration order */
let places = [];

/** @type {Place | null} the place that answers where no registered place does */
let fallback = null;

/**
 * Documents already wired, mapped to the controller that removes their
 * listeners. A pop-out reload brings a fresh Document, which is wired anew.
 * @type {WeakMap<Document, AbortController>}
 */
let installed = new WeakMap();

/**
 * Register a place. The innermost registered place holding an event's target
 * wins; between two places matching the same element, the first registered.
 * @param {Place} place
 * @returns {() => void} removes the place again
 */
export function registerPlace(place) {
  places.push(place);
  return () => {
    places = places.filter((p) => p !== place);
  };
}

/**
 * The frame each wired panel document is shown in.
 * @type {WeakMap<Document, HTMLIFrameElement>}
 */
const holders = new WeakMap();

/**
 * Whether each document draws the design system's menu, kept per document.
 * @type {WeakMap<Document, boolean>}
 */
const styled = new WeakMap();

/**
 * Whether `doc` loads the menu's styles: a probe carrying the menu's class is
 * positioned as the stylesheet positions the menu.
 * @param {Document} doc
 * @returns {boolean}
 */
function drawsMenus(doc) {
  const known = styled.get(doc);
  if (known !== undefined) return known;
  const view = doc.defaultView;
  if (!view || !doc.body) return false;
  const probe = doc.createElement('div');
  probe.className = 'osprey-context-menu';
  probe.hidden = true;
  doc.body.append(probe);
  const answer = view.getComputedStyle(probe).position === 'fixed';
  probe.remove();
  // A document still loading may not have its stylesheets yet: ask again.
  if (answer || doc.readyState === 'complete') styled.set(doc, answer);
  return answer;
}

/**
 * Where a menu for `el` is drawn: `el` itself when its document loads the
 * menu's styles, else the frame holding that document, in the next document
 * up, and so on, with the offset from `el`'s viewport to the frame's. Null
 * when no document from `el`'s up through the wired ones draws menus. The
 * frame holding a document is the one {@link installPlaceMenus} wired it from.
 * @param {Element} el
 * @returns {{ anchorEl: Element, dx: number, dy: number } | null}
 */
export function menuSite(el) {
  let anchorEl = el;
  let dx = 0;
  let dy = 0;
  for (;;) {
    const doc = anchorEl.ownerDocument;
    if (!doc) return null;
    if (drawsMenus(doc)) return { anchorEl, dx, dy };
    const frame = holders.get(doc);
    if (!frame) return null;
    const r = frame.getBoundingClientRect();
    dx += r.left + frame.clientLeft;
    dy += r.top + frame.clientTop;
    anchorEl = frame;
  }
}

/**
 * Set the place that answers where no registered place holds the target. Its
 * `match` and `build` get the event's target element. One at a time: setting
 * another replaces it.
 * @param {Place} place
 * @returns {() => void} removes it again
 */
export function setFallbackPlace(place) {
  fallback = place;
  return () => {
    if (fallback === place) fallback = null;
  };
}

/**
 * Whether `el` is an element. Not `instanceof`: a pop-out's elements belong to
 * that window's realm.
 * @param {unknown} node
 * @returns {node is Element}
 */
function isElement(node) {
  return !!node && /** @type {any} */ (node).nodeType === 1;
}

/**
 * @param {Place} place
 * @param {Element} el
 * @returns {boolean}
 */
function matches(place, el) {
  if (typeof place.match === 'function') return place.match(el);
  return typeof el.matches === 'function' && el.matches(place.match);
}

/**
 * The innermost registered place holding `target`, and its element; with no
 * such place, the fallback place on the target itself.
 * @param {unknown} target
 * @returns {{ place: Place, el: Element } | null}
 */
function findPlace(target) {
  if (!target) return null;
  /** @type {any} */
  const start = isElement(target) ? target : /** @type {any} */ (target).parentElement;
  for (let el = start; isElement(el); el = el.parentElement) {
    for (const place of places) if (matches(place, el)) return { place, el };
  }
  if (fallback && isElement(start) && matches(fallback, start))
    return { place: fallback, el: start };
  return null;
}

/**
 * The rows and name for a place's element.
 * @param {{ place: Place, el: Element }} found
 * @param {Event} event
 */
function menuFor({ place, el }, event) {
  const items = place.build(el, event) ?? [];
  const ariaLabel = typeof place.ariaLabel === 'function' ? place.ariaLabel(el) : place.ariaLabel;
  return { items, ariaLabel };
}

/** @param {MouseEvent} e */
function onContextMenu(e) {
  if (e.defaultPrevented || declinesToBrowser(e)) return;
  const found = findPlace(e.target);
  if (!found) return;
  const { items, ariaLabel } = menuFor(found, e);
  if (items.length === 0) return;
  e.preventDefault();
  const site = menuSite(found.el) ?? { anchorEl: found.el, dx: 0, dy: 0 };
  openContextMenu({
    x: e.clientX + site.dx,
    y: e.clientY + site.dy,
    anchorEl: /** @type {HTMLElement} */ (site.anchorEl),
    ariaLabel,
    items,
  });
}

/** @param {KeyboardEvent} e */
function onKeyDown(e) {
  if (e.defaultPrevented || !isContextMenuKey(e) || declinesToBrowser(e)) return;
  const found = findPlace(e.target);
  if (!found) return;
  const { items, ariaLabel } = menuFor(found, e);
  if (items.length === 0) return;
  // Stops the native menu a Windows/Firefox key would fire next.
  e.preventDefault();
  const site = menuSite(found.el);
  if (!site || site.anchorEl === found.el) {
    openContextMenuAt(/** @type {HTMLElement} */ (found.el), { ariaLabel, items });
    return;
  }
  const rect = found.el.getBoundingClientRect();
  openContextMenu({
    x: rect.left + 8 + site.dx,
    y: rect.bottom + site.dy,
    anchorEl: /** @type {HTMLElement} */ (site.anchorEl),
    ariaLabel,
    items,
  });
}

/**
 * Wire `doc` for the registered places, and with it every panel frame on this
 * origin it holds, now or later. Idempotent per document: the hub calls it at
 * boot, pane-window on every dress of a pop-out (again after a reload).
 * @param {Document | null | undefined} doc
 * @param {HTMLIFrameElement} [frame] - the frame `doc` is shown in, for a panel
 * @returns {void}
 */
export function installPlaceMenus(doc, frame) {
  if (doc && frame) holders.set(doc, frame);
  if (!doc || installed.has(doc)) return;
  const target = doc.defaultView ?? doc;
  if (typeof target.addEventListener !== 'function') return;
  const controller = new AbortController();
  installed.set(doc, controller);
  const { signal } = controller;
  target.addEventListener('contextmenu', /** @type {EventListener} */ (onContextMenu), { signal });
  target.addEventListener('keydown', /** @type {EventListener} */ (onKeyDown), { signal });
  signal.addEventListener('abort', watchFrameDocs(doc, installPlaceMenus));
}

/**
 * Tests only: forget every place and unwire the given documents.
 * @param {Document[]} [docs]
 * @returns {void}
 */
export function resetPlaceMenus(docs = []) {
  for (const doc of docs) installed.get(doc)?.abort();
  places = [];
  fallback = null;
  installed = new WeakMap();
}
