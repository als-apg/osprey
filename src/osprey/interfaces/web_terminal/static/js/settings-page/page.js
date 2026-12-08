// @ts-check
/* OSPREY Web Terminal — Settings page shell
 *
 * The settings drawer's one page: the first screen (a search box over five
 * rows, one per section) and the detail views, each replacing the first
 * screen under a `< Settings` back button. A detail's body is drawn by the
 * renderer registered for its section id; a section without one shows its
 * head alone. Every read goes through GET /api/settings once per opening;
 * reset() drops it so the next opening reads fresh.
 */

import { fetchJSON } from '../api.js';
import { el } from '/design-system/js/dom.js';
import { icon } from '/design-system/js/icons.js';
import { createLatestRequest } from '/design-system/js/latest-request.js';
import { renderState } from '/design-system/js/panel-state.js';
import { rowValue, searchAnswers } from './search.js';

/**
 * The first-screen payload.
 * @typedef {{
 *   admin: boolean,
 *   rows: Array<import('./search.js').OverviewRow>,
 *   search: import('./search.js').SearchIndex,
 * }} SettingsOverview
 */

/**
 * Where the page goes: a section's detail, optionally naming the entry the
 * detail should bring into view (a channel, an action, a helper or skill).
 * @typedef {{ section: string, name?: string }} SettingsTarget
 */

/**
 * Draws a detail's body into `body`.
 * @typedef {(body: HTMLElement, context: {
 *   section: string,
 *   label: string,
 *   name?: string,
 *   overview: SettingsOverview,
 *   back: () => void,
 * }) => void} DetailRenderer
 */

/** @typedef {{ show: (target?: SettingsTarget | null) => Promise<void>, reset: () => void }} SettingsPage */

const SEARCH_PLACEHOLDER = 'Find a channel, permission, helper or skill';

/** @type {Map<string, DetailRenderer>} */
const detailRenderers = new Map();

/**
 * Register the renderer that draws a section's detail body.
 * @param {string} section  the section id, e.g. 'channel-limits'
 * @param {DetailRenderer} render
 */
export function registerSettingsDetail(section, render) {
  detailRenderers.set(section, render);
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
    const row = target ? data.rows.find((r) => r.id === target.section) : null;
    if (target && row) renderDetail(data, row, target);
    else renderHome(data);
  }

  function reset() {
    shows.cancel();
    overview = null;
    query = '';
    mount.replaceChildren();
  }

  /** @param {SettingsOverview} data */
  function renderHome(data) {
    const search = el('div', 'search');
    const field = el('label', 'osprey-search');
    const input = /** @type {HTMLInputElement} */ (el('input'));
    input.type = 'search';
    input.placeholder = SEARCH_PLACEHOLDER;
    input.setAttribute('aria-label', SEARCH_PLACEHOLDER);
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
        answers.appendChild(textEl('Nothing matches.', 'line sec'));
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
            () => void show({ section: answer.section, name: answer.name })
          );
          answers.appendChild(button);
        }
        if (group.more) {
          const label = data.rows.find((r) => r.id === group.section)?.label ?? group.group;
          const more = navRow('', { text: `${group.more} more in ${label}`, warn: false });
          more.addEventListener('click', () => void show({ section: group.section }));
          answers.appendChild(more);
        }
      }
    };
    input.addEventListener('input', update);
    update();

    mount.replaceChildren(search, answers, rows);
  }

  /**
   * @param {SettingsOverview} data
   * @param {import('./search.js').OverviewRow} row
   * @param {SettingsTarget} target
   */
  function renderDetail(data, row, target) {
    const head = el('div', 'vhead');
    const back = /** @type {HTMLButtonElement} */ (el('button', 'osprey-btn sm ghost back'));
    back.type = 'button';
    back.append(icon('chevron-left'), document.createTextNode('Settings'));
    const backHome = () => void show();
    back.addEventListener('click', backHome);
    const title = el('span', 't-title');
    title.textContent = row.label;
    head.append(back, title);

    const body = el('div', 'settings-detail');
    body.dataset.section = row.id;
    mount.replaceChildren(head, body);
    const render = detailRenderers.get(row.id);
    if (render) {
      render(body, {
        section: row.id,
        label: row.label,
        ...(target.name ? { name: target.name } : {}),
        overview: data,
        back: backHome,
      });
    }
  }

  return { show, reset };
}
