// @ts-check
/* OSPREY Web Terminal — Settings page shell
 *
 * The settings drawer's one page: the first screen (a search box over five
 * rows, one per section) and the detail views, each replacing the first
 * screen under a `< Settings` back button. A detail's body is drawn by the
 * renderer registered for its section id; a section without one shows its
 * head alone. A view that is not a section (the proposed changes) is drawn
 * the same way by the renderer registered for its id, and a footer pinned
 * under the page is drawn by the footer renderers after every show. Banners
 * above the first screen's search box are drawn by the banner renderers. Every
 * read goes through GET /api/settings once per opening;
 * reset() drops it so the next opening reads fresh. Every word it writes is
 * served with that read, but the two lines shown while there is none yet: the
 * loading state and the failed read.
 */

import { fetchJSON } from '../api.js';
import { el } from '/design-system/js/dom.js';
import { formatFacilityTime } from '/design-system/js/facility-time.js';
import { icon } from '/design-system/js/icons.js';
import { createLatestRequest } from '/design-system/js/latest-request.js';
import { renderState } from '/design-system/js/panel-state.js';
import { rowValue, searchAnswers } from './search.js';

/**
 * The first screen's own words, served with the search index: its `label`
 * (the page's name, which the back button reads) and the search box's words.
 * @typedef {{
 *   label: string,
 *   search_placeholder: string,
 *   nothing_matches: string,
 *   more_in: string,
 * }} FirstScreenCopy
 */

/**
 * The first-screen payload.
 * @typedef {{
 *   admin: boolean,
 *   rows: Array<import('./search.js').OverviewRow>,
 *   changes?: import('./draft.js').ChangesOverview,
 *   banner?: object | null,
 *   search: import('./search.js').SearchIndex & { copy: FirstScreenCopy },
 * }} SettingsOverview
 */

/**
 * Where the page goes: a section's detail, optionally naming the entry the
 * detail should bring into view (a channel, an action, a helper or skill) and
 * the kind of answer it is, which tells a tabbed detail the tab to open.
 * @typedef {{ section: string, name?: string, kind?: string }} SettingsTarget
 */

/**
 * Draws a detail's body into `body`.
 * @typedef {(body: HTMLElement, context: {
 *   section: string,
 *   label: string,
 *   name?: string,
 *   kind?: string,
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
 * Draws the footer pinned under the page after every show; returns how to
 * stop following whatever it follows, called before the next draw and when
 * the page resets.
 * @typedef {(footer: HTMLElement, context: {
 *   view: string | null,
 *   overview: SettingsOverview,
 *   open: (target: SettingsTarget) => void,
 * }) => (() => void) | void} FooterRenderer
 */

/**
 * Draws banners into its own `holder` above the first screen's search box; returns
 * how to stop following whatever it follows, called when the first screen is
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
 * Register a renderer of the footer pinned under the page.
 * @param {FooterRenderer} render
 */
export function registerSettingsFooter(render) {
  if (!footerRenderers.includes(render)) footerRenderers.push(render);
}

/**
 * Register a renderer of the banners above the first screen.
 * @param {BannerRenderer} render
 */
export function registerSettingsBanner(render) {
  if (!bannerRenderers.includes(render)) bannerRenderers.push(render);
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
 * Build the page into `mount`.
 * @param {HTMLElement} mount
 * @param {{ load?: () => Promise<SettingsOverview> }} [options]
 * @returns {SettingsPage}
 */
export function createSettingsPage(mount, options = {}) {
  const load = options.load ?? (() => fetchJSON('/api/settings'));
  /** @type {Promise<SettingsOverview> | null} */
  let overview = null;
  let query = '';
  const shows = createLatestRequest(); // a newer show retires this one; its render is dropped
  /** The footer, a sibling after the scrolling page so it stays in view. */
  const footer = el('div', 'settings-footer');
  footer.hidden = true;
  /** @type {Array<() => void>} */
  let footerStops = [];
  /** @type {Array<() => void>} */
  let bannerStops = [];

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
  async function show(target) {
    const token = shows.begin();
    if (!mount.childElementCount)
      renderState(mount, { loading: true, message: 'Loading settings' });
    /** @type {SettingsOverview} */
    let data;
    try {
      data = await read();
    } catch {
      if (token.isCurrent()) mount.replaceChildren(textEl('Settings unavailable.', 'line sec'));
      return;
    }
    if (!token.isCurrent()) return;
    stopBanners();
    const row = target ? data.rows.find((r) => r.id === target.section) : null;
    const view = target && !row ? viewRenderers.get(target.section) : undefined;
    if (target && row) renderDetail(data, row, target);
    else if (target && view) renderView(data, target.section, view);
    else renderHome(data);
    drawFooter(data, target && (row || view) ? target.section : null);
  }

  function reset() {
    shows.cancel();
    overview = null;
    query = '';
    mount.replaceChildren();
    stopBanners();
    stopFooter();
    footer.replaceChildren();
    footer.hidden = true;
  }

  /**
   * The `< Settings` head every detail and view shows.
   * @param {SettingsOverview} data
   * @param {string} text  the title
   * @param {string | null} [help]  the sentence of the "?" beside the title
   */
  function viewHead(data, text, help = null) {
    const head = el('div', 'vhead');
    const back = /** @type {HTMLButtonElement} */ (el('button', 'osprey-btn sm ghost back'));
    back.type = 'button';
    back.append(icon('chevron-left'), document.createTextNode(data.search.copy.label));
    back.addEventListener('click', () => void show());
    const title = el('span', 't-title');
    title.textContent = text;
    head.append(back, title);
    if (help) head.append(infoTip(help, text));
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
    mount.replaceChildren(head, body);
    render(body, { view: id, title, overview: data, back: () => void show() });
  }

  /** @param {SettingsOverview} data */
  function renderHome(data) {
    const words = data.search.copy;
    const search = el('div', 'search');
    const field = el('label', 'osprey-search');
    const input = /** @type {HTMLInputElement} */ (el('input'));
    input.type = 'search';
    input.placeholder = words.search_placeholder;
    input.setAttribute('aria-label', words.search_placeholder);
    input.autocomplete = 'off';
    input.value = query;
    field.appendChild(input);
    search.appendChild(field);

    const answers = el('div', 'settings-answers');
    const rows = el('div', 'settings-rows');
    rows.appendChild(el('div', 'rule'));
    for (const row of data.rows) {
      const button = navRow(row.label, rowValue(row));
      button.dataset.section = row.id;
      button.addEventListener('click', () => void show({ section: row.id }));
      rows.appendChild(button);
    }

    const update = () => {
      query = input.value;
      const groups = searchAnswers(data.search, query);
      const searching = query.trim() !== '';
      answers.hidden = !searching;
      rows.hidden = searching;
      answers.replaceChildren();
      if (!searching) return;
      if (!groups.length) {
        answers.appendChild(textEl(words.nothing_matches, 'line sec'));
        return;
      }
      for (const group of groups) {
        answers.appendChild(textEl(group.group, 'ghead'));
        for (const answer of group.answers) {
          const button = /** @type {HTMLButtonElement} */ (el('button', 'ans'));
          button.type = 'button';
          button.dataset.section = answer.section;
          button.appendChild(textEl(answer.title, answer.kind === 'channel' ? 'mono chn' : ''));
          if (answer.detail) {
            button.appendChild(textEl(answer.detail, answer.warn ? 'sec warn' : 'sec'));
          }
          button.addEventListener(
            'click',
            () => void show({ section: answer.section, name: answer.name, kind: answer.kind })
          );
          answers.appendChild(button);
        }
        if (group.more) {
          const label = data.rows.find((r) => r.id === group.section)?.label ?? group.group;
          const more = navRow('', { text: `${group.more} ${words.more_in} ${label}`, warn: false });
          more.addEventListener('click', () => void show({ section: group.section }));
          answers.appendChild(more);
        }
      }
    };
    input.addEventListener('input', update);
    update();

    const banners = el('div', 'settings-banners');
    mount.replaceChildren(banners, search, answers, rows);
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
    mount.replaceChildren(head, body);
    const render = detailRenderers.get(row.id);
    if (render) {
      render(body, {
        section: row.id,
        label: row.label,
        ...(target.name ? { name: target.name } : {}),
        ...(target.kind ? { kind: target.kind } : {}),
        overview: data,
        back: backHome,
      });
    }
  }

  return { show, reset };
}
