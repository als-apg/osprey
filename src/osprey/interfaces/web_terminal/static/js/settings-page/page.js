// @ts-check
/* OSPREY Web Terminal — Settings page shell
 *
 * The settings panel's two panes: the tree of everything in Settings on the
 * left and the selection on the right. With nothing selected the right pane
 * shows the overview (the title Settings, the served hint line, the banners,
 * then one row per section with its one-line summary; the one search field
 * is the tree's); a selection shows its detail under
 * a path line whose first word, Settings, returns to the overview, as does
 * the same word in the panel's header. A detail's body is drawn by the
 * renderer registered for its section id; a section without one shows its
 * head alone. A view that is not a section (the proposed changes) is drawn
 * the same way by the renderer registered for its id, and a footer pinned at
 * the foot of the panel, under both panes, is drawn by the footer renderers
 * after every show. Banners above the overview are drawn by the banner
 * renderers. Where the panel is too narrow for both panes the tree folds
 * behind the header's Browse button, the header shows the selection's path,
 * and every show folds the tree again. Every read goes through
 * GET /api/settings once per opening, and again after overviewChanged();
 * reset() drops it and the proposed lines so the next opening reads both
 * fresh. Every word it writes is served with that read, but the two lines
 * shown while there is none yet: the loading state and the failed read.
 *
 * Every show selects and reveals the target's row in the tree (none for the
 * overview), and the header's path is that row's place in the tree. A row on
 * the screen already shown, a text's part or heading or a section's
 * registered child, only scrolls the right pane to its anchor, the element
 * marked with its `data-toc`; any other selection replaces the pane, and
 * first asks every registered unsaved guard, any one of which keeps the pane
 * as it is. Scrolling the right pane moves the tree's highlight to the row of
 * the anchor being read.
 */

import { fetchJSON } from '../api.js';
import { el } from '/design-system/js/dom.js';
import { formatFacilityTime } from '/design-system/js/facility-time.js';
import { icon } from '/design-system/js/icons.js';
import { createLatestRequest } from '/design-system/js/latest-request.js';
import { renderState } from '/design-system/js/panel-state.js';
import { resetDraft } from './draft.js';
import { rowValue } from './search.js';
import { TARGET_FIELDS, covers, createTree, screenOf } from './tree.js';

/**
 * The first screen's own words, served with the search index: its `label`
 * (the page's name, which the back button and the overview's title read) and
 * the words of the search field above the tree.
 * @typedef {{
 *   label: string,
 *   search_placeholder: string,
 *   nothing_matches: string,
 *   more_in: string,
 * }} FirstScreenCopy
 */

/**
 * The panel's own words, served beside the first screen's: the header's
 * Browse button, the path line (the name of its first word, Settings, and the
 * separator between its steps), the close button's name, the tree's name and
 * the overview's hint line under its title. Later parts of the panel read
 * their own words from the same object.
 * @typedef {{
 *   browse: string,
 *   path: { home: string, separator: string },
 *   close: string,
 *   tree: string,
 *   overview_hint?: string,
 *   [word: string]: unknown,
 * }} FrameWords
 */

/**
 * The first-screen payload.
 * @typedef {{
 *   admin: boolean,
 *   rows: Array<import('./search.js').OverviewRow>,
 *   frame?: FrameWords,
 *   changes?: import('./draft.js').ChangesOverview,
 *   banner?: object | null,
 *   search: import('./search.js').SearchIndex & { copy: FirstScreenCopy },
 * }} SettingsOverview
 */

/**
 * Where the panel goes: a section, optionally naming the entry it should
 * bring into view (a channel, an action, a helper or skill), the kind of
 * entry it is (which tells a tabbed detail the tab to open), the part of a
 * text and the heading within it. No target at all is the overview.
 * @typedef {{
 *   section: string,
 *   name?: string,
 *   kind?: string,
 *   part?: string,
 *   heading?: string,
 * }} SettingsTarget
 */

/**
 * Draws a detail's body into `body`.
 * @typedef {(body: HTMLElement, context: {
 *   section: string,
 *   label: string,
 *   name?: string,
 *   kind?: string,
 *   part?: string,
 *   heading?: string,
 *   overview: SettingsOverview,
 *   back: () => void,
 * }) => void} DetailRenderer
 */

/**
 * Draws a view that is not a section: its title into `title`, its body into
 * `body`, both redrawn by the view itself as long as `body` is on the page.
 * @typedef {(body: HTMLElement, context: {
 *   view: string,
 *   title: HTMLElement,
 *   overview: SettingsOverview,
 *   back: () => void,
 * }) => void} ViewRenderer
 */

/**
 * Draws the footer pinned at the panel's foot after every show; returns how to
 * stop following whatever it follows, called before the next draw and when
 * the page resets.
 * @typedef {(footer: HTMLElement, context: {
 *   view: string | null,
 *   overview: SettingsOverview,
 *   open: (target: SettingsTarget) => void,
 * }) => (() => void) | void} FooterRenderer
 */

/**
 * Draws banners into its own `holder` above the overview's search box; returns
 * how to stop following whatever it follows, called when the overview is
 * left and when the page resets.
 * @typedef {(holder: HTMLElement, context: {
 *   overview: SettingsOverview,
 *   open: (target: SettingsTarget) => void,
 * }) => (() => void) | void} BannerRenderer
 */

/** @typedef {{ show: (target?: SettingsTarget | null) => Promise<void>, reset: () => void }} SettingsPage */

/** @type {Map<string, DetailRenderer>} */
const detailRenderers = new Map();
/** @type {Map<string, ViewRenderer>} */
const viewRenderers = new Map();
/** @type {FooterRenderer[]} */
const footerRenderers = [];
/** @type {BannerRenderer[]} */
const bannerRenderers = [];

/**
 * Lists a section's own groups as its tree children: each with the `name` its
 * screen marks the group's opening with (`data-toc`) and the `label` its row
 * shows. Selecting one while the section is shown scrolls there; otherwise it
 * opens the section with the child's name as the target's `name`.
 * @typedef {(context: { overview: SettingsOverview }) =>
 *   Array<import('./tree.js').TreeChild> | Promise<Array<import('./tree.js').TreeChild>>} TreeChildren
 */

/**
 * Asked before a selection replaces the right pane: true lets it, false keeps
 * the pane (an unsaved edit the person chose to keep).
 * @typedef {() => boolean | Promise<boolean>} UnsavedGuard
 */

/** Every page's way to drop the overview it read. @type {Set<() => void>} */
const overviewDrops = new Set();

/**
 * A write changed what the overview shows (a note, a request): every page
 * reads GET /api/settings again at its next show.
 */
export function overviewChanged() {
  for (const drop of overviewDrops) drop();
}

/** @type {Map<string, TreeChildren>} */
const treeChildren = new Map();
/** @type {Set<UnsavedGuard>} */
const unsavedGuards = new Set();

/**
 * Register the renderer that draws a section's detail body.
 * @param {string} section  the section id, e.g. 'channel-limits'
 * @param {DetailRenderer} render
 */
export function registerSettingsDetail(section, render) {
  detailRenderers.set(section, render);
}

/**
 * Register the renderer of a view that is not a section, opened by its id.
 * @param {string} view
 * @param {ViewRenderer} render
 */
export function registerSettingsView(view, render) {
  viewRenderers.set(view, render);
}

/**
 * Register a renderer of the footer pinned at the panel's foot.
 * @param {FooterRenderer} render
 */
export function registerSettingsFooter(render) {
  if (!footerRenderers.includes(render)) footerRenderers.push(render);
}

/**
 * Register a renderer of the banners above the overview.
 * @param {BannerRenderer} render
 */
export function registerSettingsBanner(render) {
  if (!bannerRenderers.includes(render)) bannerRenderers.push(render);
}

/**
 * Register the lister of a section's tree children.
 * @param {string} section
 * @param {TreeChildren} list
 */
export function registerSettingsTreeChildren(section, list) {
  treeChildren.set(section, list);
}

/**
 * Register a guard asked before any selection replaces the right pane.
 * @param {UnsavedGuard} guard
 * @returns {() => void}  removes the guard
 */
export function registerSettingsGuard(guard) {
  unsavedGuards.add(guard);
  return () => void unsavedGuards.delete(guard);
}

/**
 * The settings drawer host, augmented at runtime with an unsaved-changes
 * guard registrar.
 * @typedef {HTMLElement & { registerUnsavedGuard?: (guard: () => boolean) => void }} Drawer
 */

/**
 * A binder for the settings drawer around an editor's body, once per drawer:
 * closing the drawer asks `mayLeave` before dropping an unsaved edit, and a
 * closed drawer runs `forget`.
 * @param {() => void} forget  drops the editor's state
 * @param {() => boolean} mayLeave  whether an unsaved edit may be dropped
 * @returns {(body: HTMLElement) => void}
 */
export function drawerBinder(forget, mayLeave) {
  /** @type {WeakSet<HTMLElement>} */
  const bound = new WeakSet();
  return (body) => {
    const drawer = /** @type {Drawer | null} */ (
      body.closest('#settings-drawer') ?? document.getElementById('settings-drawer')
    );
    if (!drawer || bound.has(drawer)) return;
    bound.add(drawer);
    drawer.addEventListener('drawer:close', forget);
    drawer.registerUnsavedGuard?.(mayLeave);
  };
}

/** Whether every registered guard lets the right pane be replaced. */
async function mayReplace() {
  for (const guard of [...unsavedGuards]) {
    let fine = false;
    try {
      fine = await guard();
    } catch {
      fine = false;
    }
    if (!fine) return false;
  }
  return true;
}

/**
 * The children every registered section lists, by section, for the sections
 * the overview serves.
 * @param {SettingsOverview} data
 * @returns {Promise<Map<string, Array<import('./tree.js').TreeChild>>>}
 */
async function childrenOf(data) {
  /** @type {Map<string, Array<import('./tree.js').TreeChild>>} */
  const found = new Map();
  for (const row of data.rows) {
    const list = treeChildren.get(row.id);
    if (!list) continue;
    try {
      const kids = await list({ overview: data });
      if (Array.isArray(kids)) found.set(row.id, kids);
    } catch {
      // A section whose groups cannot be read shows no children.
    }
  }
  return found;
}

/**
 * Select `target` in the Settings panel; `settings.js` is loaded on use, as
 * it imports this module.
 * @param {SettingsTarget} target
 */
export function openTarget(target) {
  void import('../settings.js').then((settings) => settings.openSettings(target));
}

/**
 * A text element: `text` as the content of a new `tag` (a div by default).
 * @param {string} text
 * @param {string} [className]
 * @param {string} [tag]
 */
export function textEl(text, className, tag = 'div') {
  const node = el(tag, className);
  node.textContent = text;
  return node;
}

/**
 * A time as the page prints it: hours and minutes, with the date before them
 * when it is not today.
 * @param {number} epoch  seconds
 */
export function timeWords(epoch) {
  const ms = epoch * 1000;
  const time = formatFacilityTime(ms, { hour: '2-digit', minute: '2-digit', hourCycle: 'h23' });
  const day = (/** @type {number} */ at) =>
    formatFacilityTime(at, { year: 'numeric', month: '2-digit', day: '2-digit' });
  if (day(ms) === day(Date.now())) return time;
  return `${formatFacilityTime(ms, { month: 'short', day: 'numeric' })} ${time}`;
}

/**
 * The "?" beside a title: the design system's shared info tip, its one
 * sentence shown on hover and on keyboard focus. The disc never sits inside
 * another button, so a tab or a toggle keeps its own click.
 * @param {string} help  the sentence
 * @param {string} title  the title it explains, for the disc's name
 * @returns {HTMLButtonElement}
 */
export function infoTip(help, title) {
  const info = /** @type {HTMLButtonElement} */ (el('button', 'osprey-info settings-info'));
  info.type = 'button';
  info.setAttribute('aria-label', `About ${title}`);
  info.append(document.createTextNode('?'));
  const tip = textEl(help, 'osprey-tip', 'span');
  tip.setAttribute('role', 'tooltip');
  info.append(tip);
  return info;
}

/**
 * A group or tab title with its "?" after it when it has a help sentence.
 * @param {string} text
 * @param {string | null | undefined} help
 * @param {string} [className]
 * @returns {HTMLElement}
 */
export function helpTitle(text, help, className = 'ghead') {
  const head = el('div', `${className} with-help`);
  head.append(textEl(text, 't', 'span'));
  if (help) head.append(infoTip(help, text));
  return head;
}

/** A clickable 36 px row: label, value, chevron. */
function navRow(/** @type {string} */ label, /** @type {{ text: string, warn: boolean }} */ value) {
  const row = /** @type {HTMLButtonElement} */ (el('button', 'osprey-nav-row row'));
  row.type = 'button';
  const lbl = el('span', label ? 'lbl' : 'lbl wide');
  lbl.textContent = label;
  const val = el('span', value.warn ? 'val warn' : 'val');
  val.textContent = value.text;
  const chev = el('span', 'chev');
  chev.appendChild(icon('chevron-right'));
  row.append(lbl, val, chev);
  return row;
}

/**
 * The fields of `target` past its section that it sets, for a renderer's context.
 * @param {SettingsTarget} target
 * @returns {{ name?: string, kind?: string, part?: string, heading?: string }}
 */
function targetFields(target) {
  /** @type {{ name?: string, kind?: string, part?: string, heading?: string }} */
  const fields = {};
  for (const key of TARGET_FIELDS) if (target[key]) fields[key] = target[key];
  return fields;
}

/**
 * Build the panel into `mount`: the tree pane and the right pane inside it,
 * the footer after it. `header`, the panel's header, gets the Browse button
 * and the selection's path, which show while the tree is folded, and its
 * `.settings-home` word returns to the overview. `loadAssistant` reads the
 * assistant payload the tree's text rows and marks come from.
 * @param {HTMLElement} mount
 * @param {{
 *   load?: () => Promise<SettingsOverview>,
 *   header?: HTMLElement | null,
 *   loadAssistant?: () => Promise<import('./tree.js').AssistantTree>,
 * }} [options]
 * @returns {SettingsPage}
 */
export function createSettingsPage(mount, options = {}) {
  const load = options.load ?? (() => fetchJSON('/api/settings'));
  const header = options.header ?? null;
  /** @type {Promise<SettingsOverview> | null} */
  let overview = null;
  overviewDrops.add(() => {
    overview = null;
  });
  const shows = createLatestRequest(); // a newer show retires this one; its render is dropped
  /** The footer, a sibling after both panes so it stays in view under them. */
  const footer = el('div', 'settings-footer');
  footer.hidden = true;
  /** @type {Array<() => void>} */
  let footerStops = [];
  /** @type {Array<() => void>} */
  let bannerStops = [];

  /** The left pane; the tree draws into it. */
  const treePane = el('nav', 'settings-tree-pane');
  treePane.id = `${mount.id || 'settings-page'}-tree`;
  /** The right pane: the overview, a detail or a view. */
  const pane = el('div', 'settings-pane');
  /** The screen the right pane shows; null while it shows nothing. */
  /** @type {string | null} */
  let shownScreen = null;
  /** Stops waiting for an anchor the pane has not drawn yet. */
  /** @type {(() => void) | null} */
  let stopWaiting = null;
  /**
   * The anchor a jump went to. It keeps the highlight while it is in view and
   * the reader has not scrolled, even when the pane cannot bring it to the top.
   */
  /** @type {string | null} */
  let jumped = null;
  const tree = createTree(treePane, {
    select: (node) => void go(node.target, node),
    children: childrenOf,
    loadAssistant: options.loadAssistant,
  });
  pane.addEventListener('scroll', () => track(), { passive: true });
  for (const kind of ['wheel', 'touchmove', 'keydown', 'pointerdown'])
    pane.addEventListener(kind, () => (jumped = null), { passive: true });

  /** The header's Browse button and path, shown while the tree is folded. */
  const browse = /** @type {HTMLButtonElement} */ (el('button', 'osprey-btn sm settings-browse'));
  browse.type = 'button';
  browse.setAttribute('aria-controls', treePane.id);
  browse.setAttribute('aria-expanded', 'false');
  browse.addEventListener('click', () => setBrowsing(!mount.hasAttribute('data-browse')));
  const headerPath = el('div', 'settings-path settings-header-path');
  if (header) {
    const close = header.querySelector('.drawer-close-btn');
    if (close) close.before(browse, headerPath);
    else header.append(browse, headerPath);
    header.querySelector('.settings-home')?.addEventListener('click', () => void show());
  }

  /** @param {boolean} open  whether the folded tree shows over the selection */
  function setBrowsing(open) {
    mount.toggleAttribute('data-browse', open);
    browse.setAttribute('aria-expanded', String(open));
  }

  /**
   * Write the served words into the header: Browse, the home word's name and
   * the close button's name.
   * @param {SettingsOverview} data
   */
  function dressHeader(data) {
    const frame = data.frame;
    if (!frame) return;
    browse.textContent = frame.browse;
    treePane.setAttribute('aria-label', frame.tree);
    if (!header) return;
    // A title, not a name: the header word also names the panel itself.
    header.querySelector('.settings-home')?.setAttribute('title', frame.path.home);
    header.querySelector('.drawer-close-btn')?.setAttribute('aria-label', frame.close);
  }

  /** Put the two panes into the mount when another state replaced them. */
  function ensureFrame() {
    if (pane.parentElement === mount && treePane.parentElement === mount) return;
    mount.replaceChildren(treePane, pane);
    shownScreen = null;
  }

  function stopBanners() {
    for (const stop of bannerStops) stop();
    bannerStops = [];
  }

  function stopFooter() {
    for (const stop of footerStops) stop();
    footerStops = [];
  }

  /**
   * @param {SettingsOverview} data
   * @param {string | null} view
   */
  function drawFooter(data, view) {
    stopFooter();
    if (!footerRenderers.length) return;
    if (!footer.isConnected) mount.after(footer);
    footer.replaceChildren();
    footer.hidden = true;
    for (const render of footerRenderers) {
      const stop = render(footer, { view, overview: data, open: (target) => void show(target) });
      if (stop) footerStops.push(stop);
    }
  }

  function read() {
    if (!overview) {
      overview = load();
      overview.catch(() => {
        overview = null;
      });
    }
    return overview;
  }

  /** @param {SettingsTarget | null} [target] */
  function show(target) {
    return go(target ?? null, null);
  }

  /**
   * Show `target`, its row `chosen` when the tree's own row was selected.
   * @param {SettingsTarget | null} target
   * @param {import('./tree.js').TreeNode | null} chosen
   */
  async function go(target, chosen) {
    const token = shows.begin();
    setBrowsing(false);
    if (!mount.childElementCount)
      renderState(mount, { loading: true, message: 'Loading settings' });
    /** @type {SettingsOverview} */
    let data;
    try {
      data = await read();
      await tree.load(data);
    } catch {
      if (token.isCurrent()) mount.replaceChildren(textEl('Settings unavailable.', 'line sec'));
      return;
    }
    if (!token.isCurrent()) return;
    const node = chosen ?? tree.find(target);
    const screen = target && node && covers(node.target, target) ? node.screen : screenOf(target);
    if (shownScreen !== null && screen === shownScreen && pane.isConnected) {
      tree.select(node);
      fillPath(headerPath, data, tree.pathOf(node), !target);
      scrollTo(node?.anchor ?? null);
      return;
    }
    if (shownScreen !== null && !(await mayReplace())) {
      if (token.isCurrent()) tree.draw();
      return;
    }
    if (!token.isCurrent()) return;
    stopBanners();
    stopWaiting?.();
    stopWaiting = null;
    ensureFrame();
    if (treePane.firstChild !== tree.element) treePane.replaceChildren(tree.element);
    dressHeader(data);
    const row = target ? data.rows.find((r) => r.id === target.section) : null;
    const view = target && !row ? viewRenderers.get(target.section) : undefined;
    if (target && row) renderDetail(data, row, target);
    else if (target && view) renderView(data, target.section, view);
    else renderHome(data);
    shownScreen = target && (row || view) ? screen : 'home';
    tree.select(target && (row || view) ? node : null);
    if (node && target && (row || view)) fillPath(headerPath, data, tree.pathOf(node));
    pane.scrollTop = 0;
    scrollTo(node?.anchor ?? null);
    drawFooter(data, target && (row || view) ? target.section : null);
  }

  /**
   * Scroll the right pane so `anchor`'s element sits at its top; an anchor the
   * pane has not drawn yet is scrolled to once it is.
   * @param {string | null} anchor
   */
  function scrollTo(anchor) {
    stopWaiting?.();
    stopWaiting = null;
    jumped = anchor;
    if (!anchor) return;
    if (reveal(anchor)) return;
    const watch = new MutationObserver(() => {
      if (reveal(anchor)) stop();
    });
    const stop = () => {
      watch.disconnect();
      if (stopWaiting === stop) stopWaiting = null;
    };
    watch.observe(pane, { childList: true, subtree: true });
    stopWaiting = stop;
  }

  /** @param {string} anchor @returns {boolean} whether the pane holds it */
  function reveal(anchor) {
    const found = anchorsIn().find((a) => a.dataset.toc === anchor);
    if (!found) return false;
    found.scrollIntoView?.({ block: 'start' });
    // An anchor at a fractional offset can land a sub-pixel above the pane's top; never above it.
    const above = pane.getBoundingClientRect().top - found.getBoundingClientRect().top;
    if (above > 0) pane.scrollTop -= Math.ceil(above);
    return true;
  }

  /** The pane's scroll anchors, in reading order. */
  function anchorsIn() {
    return /** @type {HTMLElement[]} */ ([...pane.querySelectorAll('[data-toc]')]);
  }

  /** Move the tree's highlight to the anchor being read in the right pane. */
  function track() {
    if (!shownScreen || shownScreen === 'home') return;
    const anchors = anchorsIn();
    if (!anchors.length) return;
    const head = pane.querySelector('.vhead');
    const line =
      pane.getBoundingClientRect().top + (head ? head.getBoundingClientRect().height : 0) + 10;
    const kept = jumped ? anchors.find((a) => a.dataset.toc === jumped) : null;
    if (kept) {
      const box = kept.getBoundingClientRect();
      if (box.top < pane.getBoundingClientRect().bottom && box.bottom > line - 10) {
        tree.track(shownScreen, jumped);
        return;
      }
    }
    /** @type {string | null} */
    let reading = null;
    for (const anchor of anchors) {
      if (anchor.getBoundingClientRect().top > line) break;
      reading = anchor.dataset.toc ?? null;
    }
    tree.track(shownScreen, reading);
  }

  function reset() {
    shows.cancel();
    overview = null;
    shownScreen = null;
    stopWaiting?.();
    stopWaiting = null;
    tree.reset();
    setBrowsing(false);
    mount.replaceChildren();
    pane.replaceChildren();
    headerPath.replaceChildren();
    stopBanners();
    stopFooter();
    footer.replaceChildren();
    footer.hidden = true;
    resetDraft();
  }

  /**
   * Draw a path line into `line`: the word Settings, which returns to the
   * overview, then each step after it, set off by the served separator. The
   * last step is the selection; with no step the selection is the overview
   * when `atHome`, else a title drawn after the line.
   * @param {HTMLElement} line
   * @param {SettingsOverview} data
   * @param {string[]} steps
   * @param {boolean} [atHome]
   */
  function fillPath(line, data, steps, atHome = false) {
    const home = /** @type {HTMLButtonElement} */ (el('button', 'back'));
    home.type = 'button';
    home.textContent = data.search.copy.label;
    if (data.frame) home.setAttribute('aria-label', data.frame.path.home);
    home.addEventListener('click', () => void show());
    if (atHome) home.setAttribute('aria-current', 'page');
    line.replaceChildren(home);
    for (const [i, step] of steps.entries()) {
      const sep = textEl(data.frame?.path.separator ?? '', 'sep', 'span');
      sep.setAttribute('aria-hidden', 'true');
      const name = textEl(step, 'step', 'span');
      if (i === steps.length - 1) name.setAttribute('aria-current', 'page');
      line.append(sep, name);
    }
  }

  /**
   * The one title row over every detail and view: the path line, then the
   * title under it with its "?" beside it.
   * @param {SettingsOverview} data
   * @param {string} text  the title
   * @param {string | null} [help]  the sentence of the "?" beside the title
   */
  function viewHead(data, text, help = null) {
    const head = el('div', 'vhead');
    const column = el('div', 'vhead-title');
    const path = el('div', 'settings-path');
    fillPath(path, data, []);
    const title = el('span', 't-title');
    title.textContent = text;
    column.append(path, title);
    if (help) column.append(infoTip(help, text));
    head.append(column);
    return { head, title };
  }

  /**
   * @param {SettingsOverview} data
   * @param {string} id
   * @param {ViewRenderer} render
   */
  function renderView(data, id, render) {
    const { head, title } = viewHead(data, '');
    const body = el('div', 'settings-detail');
    body.dataset.section = id;
    pane.replaceChildren(head, body);
    fillPath(headerPath, data, []);
    render(body, { view: id, title, overview: data, back: () => void show() });
  }

  /** @param {SettingsOverview} data */
  function renderHome(data) {
    const head = el('div', 'settings-overview-head');
    head.appendChild(textEl(data.search.copy.label, 'settings-overview-title', 'h2'));
    const hint = textEl(String(data.frame?.overview_hint ?? ''), 'settings-overview-hint');
    hint.hidden = !hint.textContent;
    const rows = el('div', 'settings-rows');
    rows.appendChild(el('div', 'rule'));
    for (const row of data.rows) {
      const button = navRow(row.label, rowValue(row));
      button.dataset.section = row.id;
      button.addEventListener('click', () => void show({ section: row.id }));
      rows.appendChild(button);
    }

    const banners = el('div', 'settings-banners');
    const home = el('div', 'settings-overview');
    home.append(head, hint, banners, rows);
    pane.replaceChildren(home);
    fillPath(headerPath, data, [], true);
    for (const render of bannerRenderers) {
      const holder = el('div');
      banners.appendChild(holder);
      const stop = render(holder, { overview: data, open: (target) => void show(target) });
      if (stop) bannerStops.push(stop);
    }
  }

  /**
   * @param {SettingsOverview} data
   * @param {import('./search.js').OverviewRow} row
   * @param {SettingsTarget} target
   */
  function renderDetail(data, row, target) {
    const { head } = viewHead(data, row.label, row.help ?? null);
    const backHome = () => void show();

    const body = el('div', 'settings-detail');
    body.dataset.section = row.id;
    pane.replaceChildren(head, body);
    fillPath(headerPath, data, [row.label]);
    const render = detailRenderers.get(row.id);
    if (render) {
      render(body, {
        section: row.id,
        label: row.label,
        ...targetFields(target),
        overview: data,
        back: backHome,
      });
    }
  }

  return { show, reset };
}
