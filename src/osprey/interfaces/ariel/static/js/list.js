// @ts-check
/**
 * ARIEL List Pane
 *
 * One list for browsing and searching, rendered into the container it is
 * given (`#ariel-list`). The pane head holds the mode chip with its Filters &
 * Options popover; the search box and compose button belong to the host's tile
 * bar.
 *
 * What the list shows follows the store: it subscribes to `query`, `mode`,
 * `filters`, `filter`, `mailbox` (and `mineAuthor` under Mine) and either
 * browses `/api/entries` newest first with day separators (empty query) or
 * hands the query to the search driver with the state's `rerank` (any other
 * query), in ranked order. paging.js owns the pages: any of those changes
 * starts over, and "Load more" fetches the next one. Both apply the filter;
 * the mailbox is a scope: Mine sends its name as the exact author, Drafts
 * hands the body to drafts-list.js whatever the query. A
 * display-prefs.js change re-runs the list; `notice` shows until a filter change.
 *
 * The list writes only what it chooses: `query` (search-box Enter, with
 * `force`; its `dim:value` operators are lifted into `filter`, query-ops.js), `mode`, `filter` and `filters` (the popover, through
 * `splitFilters`/`joinFilters`), each with `rerank:'now'`;
 * `sel` with `narrowView:'reader'` and `att:null` (row click); and `compose` (compose button).
 */

import {
  renderListRow,
  renderDayGroupedRows,
  renderRerankStatus,
  renderExpansionBanner,
  renderConfigBanner,
  renderLoading,
  renderEmptyState,
  renderErrorState,
  escapeHtml,
} from './components.js';
import { cancelSearch, isAbort } from './search.js';
import {
  PAGE_SIZE,
  canLoadMore,
  loadMore,
  pageInfo,
  reset as resetPaging,
  startListing,
  startSearch,
  listingFilter,
  totalText,
} from './paging.js';
import { joinFilters, mergeFilter, requestFilter, splitFilters, TIME } from './filter-state.js';
import {
  allModes,
  defaultMode,
  renderFilters,
  renderModeChoices,
  FALLBACK_CAPABILITIES,
} from './advanced-options.js';
import { getState, setState, subscribe } from './store.js';
import { renderDrafts } from './drafts-list.js';
import { onStripPrefChange } from './display-prefs.js';
import { loadingBar } from '/design-system/js/loading.js';
import { togglePopover, closePopover } from '/design-system/js/popover.js';
import { buildFiltersPopover, buildHead, paintChipIssues } from './list-head.js';
import { createLatestRequest } from '/design-system/js/latest-request.js';

/** @typedef {import('./store.js').State} State */
/** @typedef {import('./advanced-options.js').Capabilities} Capabilities */
/** @typedef {import('./search.js').SearchResults} SearchResults */
/** @typedef {import('./search.js').RerankStatus} RerankStatus */

export { PAGE_SIZE };

/** Store keys whose change re-runs the list. */
const LIST_KEYS = ['query', 'mode', 'filters', 'filter', 'mailbox'];

/**
 * @typedef {Object} ListView
 * @property {HTMLElement} body - Where rows, banners and states are painted
 * @property {HTMLElement} notice - The store notice's line in the banners
 * @property {HTMLButtonElement} chip - The mode chip
 * @property {HTMLElement} popover - The Filters & Options popover (body level)
 * @property {Capabilities|null} capabilities
 * @property {boolean} blocked - Search is dead (configuration_invalid)
 */

/** @type {ListView|null} */
let view = null;

/** @type {Array<() => void>} The store and display-prefs unsubscribers. */
let unsubscribe = [];

// The list runs: a newer run retires this one. A listing page or a search of a
// retired run paints nothing and leaves `aria-busy` alone; "Load more" joins the
// run it was offered for without starting one.
const runs = createLatestRequest();
/** @type {import('/design-system/js/latest-request.js').LatestToken|null} */
let run = null;

// The last day separator the browse listing painted, so the next page
// continues the day without repeating it.
/** @type {string|null} */
let lastDay = null;

// --- Pure helpers ---

/**
 * The mode a search runs in: the store's when set, else the deployment default.
 * @param {State} state
 * @param {Capabilities|null} capabilities
 * @returns {string}
 */
function effectiveMode(state, capabilities) {
  return state.mode ?? defaultMode(capabilities);
}

/**
 * The search request the list runs for `state`, without offset, page size or
 * view: list-activity.js sends the same one for its page-1 side fetch.
 * @param {State} state
 * @param {Capabilities|null} capabilities
 * @returns {import('./search.js').SearchRequest}
 */
export function searchRequest(state, capabilities) {
  return {
    query: state.query,
    mode: effectiveMode(state, capabilities),
    filters: state.filters,
    filter: requestFilter(state),
  };
}

/**
 * The author the mailbox restricts to: the Mine name under Mine, else none.
 * @param {State} state
 * @returns {string|null}
 */
function scopeAuthor(state) {
  return state.mailbox === 'mine' ? state.mineAuthor : null;
}

// --- Painting ---

/**
 * @param {boolean} busy
 */
function setBusy(busy) {
  if (!view) return;
  view.body.setAttribute('aria-busy', String(busy));
}

/** What the last run asked for: a run that asks again is a refresh. */
let lastAsked = '';

/**
 * Show that a run is under way. A run that asks for what the list already
 * shows is a refresh: the rows stay until the answer replaces them, with the
 * loading bar on the list's top edge. Any other run waits for its first
 * data, and the list shows the loading state.
 * @param {string} text
 * @param {unknown} asked what the run asks for
 */
function paintLoading(text, asked) {
  if (!view) return;
  const body = view.body;
  const key = JSON.stringify(asked);
  const again = key === lastAsked && body.querySelector('.ariel-rows') !== null;
  lastAsked = key;
  if (!again) {
    body.innerHTML = renderLoading(text);
    return;
  }
  if (body.querySelector('.ariel-list-refresh')) return;
  body.querySelector('[data-load-more]')?.setAttribute('disabled', '');
  const bar = loadingBar({ edge: true });
  bar.classList.add('ariel-list-refresh');
  body.prepend(bar);
}

/**
 * Paint one search response.
 * @param {SearchResults} results
 * @param {RerankStatus} status
 */
function paintResults(results, status) {
  if (!view) return;
  const selected = getState().sel;
  const modesUsed = results.search_modes_used?.join(', ') || 'none';
  const execTime = results.execution_time_ms || 0;

  paintIssues(results.diagnostics ?? []);
  let html = '';
  html += renderRerankStatus(status);
  html += `
    <div class="results-header">
      <span class="results-count">
        <strong data-list-total>${escapeHtml(totalText())}</strong> results
        <span class="text-muted">(${escapeHtml(String(execTime))}ms)</span>
      </span>
      <span class="results-modes">Modes: ${escapeHtml(modesUsed)}</span>
    </div>
  `;
  html += renderExpansionBanner(results.expanded_terms);

  const entries = results.entries ?? [];
  if (entries.length > 0) {
    html += `<div class="ariel-rows" role="listbox" aria-label="Search results">${entries
      .map((e) => renderListRow(e, selected))
      .join('')}</div>${renderLoadMore()}`;
  } else {
    html += renderEmptyState('No Results Found', 'Try adjusting your search terms or filters.');
  }
  view.body.innerHTML = html;
}

/**
 * The "Load more" control at the end of the list, while there is a next page;
 * disabled while a rerank is pending.
 * @returns {string}
 */
function renderLoadMore() {
  if (!canLoadMore()) return '';
  const info = pageInfo();
  const label = info.kind === 'browse' ? 'Load older entries' : 'Load more results';
  return `
    <div class="ariel-load-older-row">
      <button type="button" class="btn btn-secondary btn-sm ariel-load-older" data-load-more${
        info.held ? ' disabled' : ''
      }>${label}</button>
    </div>
  `;
}

/** Replace the "Load more" control with the current one. */
function repaintLoadMore() {
  if (!view) return;
  view.body.querySelector('.ariel-load-older-row')?.remove();
  view.body.insertAdjacentHTML('beforeend', renderLoadMore());
}

/**
 * Run the empty-query listing from its first page.
 * @param {import('/design-system/js/latest-request.js').LatestToken} token
 * @param {State} state
 */
async function runListing(token, state) {
  if (!view) return;
  paintIssues([]);
  lastDay = null;
  paintLoading('Loading entries', ['listing', listingFilter(state)]);
  setBusy(true);
  /** @type {{entries: any[], total: number|null}|null} */
  let result;
  try {
    result = await startListing(listingFilter(state));
  } catch (error) {
    if (!token.isCurrent() || !view) return;
    console.error('Failed to load entries:', error);
    view.body.innerHTML = renderErrorState('Failed to Load Entries', error);
    setBusy(false);
    return;
  }
  if (!result || !token.isCurrent() || !view) return;
  setBusy(false);

  const author = scopeAuthor(state);
  if (result.entries.length === 0) {
    const none = author ? `No logbook entries by ${author} yet. Names must match exactly.` : '';
    view.body.innerHTML = renderEmptyState('No Entries', none || 'No logbook entries found.');
    return;
  }
  const rows = renderDayGroupedRows(result.entries, null, getState().sel);
  lastDay = rows.lastDay;
  const count = `<strong data-list-total>${escapeHtml(totalText())}</strong> entries`;
  const header = `<div class="results-header ariel-list-header"><span>${count}</span></div>`;
  view.body.innerHTML = `${header}<div class="ariel-rows" role="listbox" aria-label="Entries">${
    rows.html
  }</div>${renderLoadMore()}`;
}

/**
 * Append the next page of the current run, from the "Load more" control.
 * @returns {Promise<void>}
 */
async function onLoadMore() {
  if (!view || !run || !canLoadMore()) return;
  const info = pageInfo();
  if (info.held || info.loading) return;
  const mine = run;
  const button = view.body.querySelector('[data-load-more]');
  button?.setAttribute('disabled', '');
  setBusy(true);
  /** @type {{entries: any[]}|null} */
  let page;
  try {
    page = await loadMore();
  } catch (error) {
    if (!mine.isCurrent() || !view) return;
    console.error('Failed to load more entries:', error);
    setBusy(false);
    repaintLoadMore();
    const message = escapeHtml(error instanceof Error ? error.message : String(error));
    view.body
      .querySelector('.ariel-load-older-row')
      ?.insertAdjacentHTML(
        'afterbegin',
        `<span class="text-error" data-load-more-error>${message}</span>`
      );
    return;
  }
  if (!mine.isCurrent() || !view) return;
  setBusy(false);
  const rows = view.body.querySelector('.ariel-rows');
  rows?.setAttribute('data-paged', ''); // past page 1: list-activity.js only pills
  const sel = getState().sel;
  if (page && info.kind === 'browse') {
    const more = renderDayGroupedRows(page.entries, lastDay, sel);
    lastDay = more.lastDay;
    rows?.insertAdjacentHTML('beforeend', more.html);
  } else if (page) {
    rows?.insertAdjacentHTML('beforeend', page.entries.map((e) => renderListRow(e, sel)).join(''));
    const total = view.body.querySelector('[data-list-total]');
    if (total) total.textContent = totalText();
  }
  repaintLoadMore();
}

/**
 * Run a search for the state's query through the driver.
 * @param {import('/design-system/js/latest-request.js').LatestToken} token
 * @param {State} state
 */
async function runQuery(token, state) {
  if (!view) return;
  const capabilities = view.capabilities;
  paintLoading('Searching', ['search', searchRequest(state, capabilities), state.rerank]);
  setBusy(true);
  /** @type {RerankStatus} */
  let status = null;
  try {
    await startSearch(searchRequest(state, capabilities), {
      capabilities,
      rerank: state.rerank,
      onStatus: (s) => {
        status = s;
      },
      onResults: (results) => {
        if (!token.isCurrent()) return;
        paintResults(results, status);
      },
    });
  } catch (error) {
    if (!token.isCurrent() || !view || isAbort(error)) return;
    console.error('Search failed:', error);
    view.body.innerHTML = renderErrorState('Search Failed', error);
  }
  if (token.isCurrent()) setBusy(false);
}

/**
 * Re-run the list for the current state: the Drafts rows, the listing, or a
 * search. The promise settles when the run has painted (or was superseded).
 * @returns {Promise<void>|undefined}
 */
export function refresh() {
  if (!view) return;
  const token = runs.begin();
  run = token;
  const state = getState();
  /** @param {string} html - A still state: no request runs behind it */
  const still = (html) => {
    cancelSearch();
    resetPaging();
    setBusy(false);
    if (view) view.body.innerHTML = html;
  };

  if (state.mailbox === 'drafts') {
    still('');
    if (view) renderDrafts(view.body, token.isCurrent);
    return;
  }
  if (state.mailbox === 'mine' && !state.mineAuthor) {
    still(
      renderEmptyState(
        'Mine Needs a Name',
        'Choose Mine in the rail and enter the name you create entries under.'
      )
    );
    return;
  }
  // While search is blocked (configuration_invalid) a query from the hash
  // cannot run; the newest-first listing is shown instead.
  if (!(state.query ?? '').trim() || view.blocked) {
    cancelSearch();
    return runListing(token, state);
  }
  return runQuery(token, state);
}

// --- Pane head ---

/**
 * Paint a search's diagnostics on the mode chip (list-head.js).
 * @param {import('./components.js').Diagnostic[]} diagnostics
 */
function paintIssues(diagnostics) {
  if (view) paintChipIssues(view.chip, view.popover, diagnostics);
}

/**
 * The mode chip's text: the effective mode's label.
 */
function paintChip() {
  if (!view) return;
  const name = effectiveMode(getState(), view.capabilities);
  const mode = allModes(view.capabilities || FALLBACK_CAPABILITIES).find((m) => m.name === name);
  const label = view.chip.querySelector('.ariel-mode-chip-label');
  if (label) label.textContent = mode?.label ?? name;
  view.chip.dataset.mode = name;
}

/**
 * Render the popover's mode choices and Filters & Options from the store.
 * The controls show `filter` and the knobs joined; a change splits them back,
 * replacing author, source system and time in `filter` (other dimensions
 * stay). Under Mine the author is locked to the Mine
 * name, because a Filters author would override the request author.
 */
function paintPopover() {
  if (!view) return;
  const state = getState();
  const capabilities = view.capabilities;
  const mode = effectiveMode(state, capabilities);
  const modesRoot = /** @type {HTMLElement} */ (view.popover.querySelector('[data-mode-choices]'));
  const filtersRoot = /** @type {HTMLElement} */ (view.popover.querySelector('[data-filters]'));
  renderModeChoices(modesRoot, {
    capabilities,
    mode,
    onSelect: (chosen) => setState({ mode: chosen, rerank: 'now' }),
  });
  /** @type {Object<string, *>} */
  const locked = {};
  const author = scopeAuthor(state);
  if (author) locked.author = author;
  renderFilters(filtersRoot, {
    capabilities,
    mode,
    filters: joinFilters(state.filter, state.filters),
    locked,
    onChange: (values) => {
      const { filter, knobs } = splitFilters(values);
      const own = { author: null, source_system: null, [TIME]: null, ...filter };
      ownFiltersWrite = true;
      try {
        setState({ filter: mergeFilter(getState().filter, own), filters: knobs, rerank: 'now' });
      } finally {
        ownFiltersWrite = false;
      }
    },
  });
}

// Set while the popover reports a change, so the store's echo does not
// re-render the controls the operator is typing in.
let ownFiltersWrite = false;

/**
 * Build the pane head, the body and the popover into `root`, and apply a
 * degraded configuration: its banner, and dead search controls when invalid.
 * @param {HTMLElement} root
 * @param {Capabilities|null} capabilities
 * @returns {ListView}
 */
function buildView(root, capabilities) {
  root.innerHTML = '';
  const { head, chip } = buildHead();

  const banners = document.createElement('div');
  banners.className = 'ariel-list-banners';

  const notice = document.createElement('div');
  notice.className = 'ariel-list-notice text-muted';
  notice.setAttribute('role', 'status');
  notice.dataset.listNotice = '';
  notice.hidden = true;

  const body = document.createElement('div');
  body.className = 'ariel-list-body';
  body.id = 'ariel-list-body';
  body.setAttribute('aria-busy', 'false');

  root.append(head, banners, body);

  const popover = buildFiltersPopover();

  const status = capabilities?.status;
  const blocked = status === 'configuration_invalid';
  if (blocked || status === 'configuration_warning') {
    banners.innerHTML = renderConfigBanner(
      capabilities?.config_errors ?? [],
      capabilities?.remedy ?? null,
      blocked
    );
  }
  // After the config banner, which stays the first child.
  banners.append(notice);
  if (blocked) {
    chip.disabled = true;
  }

  return { body, notice, chip, popover, capabilities, blocked };
}

/**
 * Bind the pane's own listeners: the chip, row clicks and
 * Load more (delegated on the stable body, whose content is replaced).
 * @param {ListView} v
 */
function bindView(v) {
  v.chip.addEventListener('click', () => {
    if (v.popover.hidden) paintPopover();
    togglePopover(v.chip, v.popover, { place: 'below-end' });
  });

  v.body.addEventListener('click', (e) => {
    const target = /** @type {HTMLElement|null} */ (e.target);
    if (!target?.closest) return;
    if (target.closest('[data-load-more]')) {
      onLoadMore();
      return;
    }
    const row = /** @type {HTMLElement|null} */ (target.closest('[data-entry-id]'));
    if (row && v.body.contains(row)) {
      const id = row.dataset.entryId;
      if (id) setState({ sel: id, att: null, narrowView: 'reader' });
    }
  });
}

/**
 * Reflect the selection onto the rows already painted.
 * @param {string|null} sel
 */
function paintSelection(sel) {
  if (!view) return;
  const rows = /** @type {NodeListOf<HTMLElement>} */ (
    view.body.querySelectorAll('[data-entry-id]')
  );
  rows.forEach((row) => {
    row.setAttribute('aria-selected', String(sel !== null && row.dataset.entryId === sel));
  });
}

/**
 * Show the store's notice in the banners, or hide its line.
 * @param {string|null} notice
 */
function paintNotice(notice) {
  if (!view) return;
  view.notice.textContent = notice ?? '';
  view.notice.hidden = !notice;
}

/**
 * The store subscriber.
 * @param {State} state
 * @param {State} _prev
 * @param {Set<string>} changed
 */
function onStoreChange(state, _prev, changed) {
  if (!view) return;
  if (changed.has('mode')) paintChip();
  if (!view.popover.hidden) {
    const relevant =
      changed.has('mode') ||
      changed.has('mailbox') ||
      changed.has('mineAuthor') ||
      ((changed.has('filters') || changed.has('filter')) && !ownFiltersWrite);
    if (relevant) paintPopover();
  }
  if (changed.has('sel')) paintSelection(state.sel);
  if (changed.has('notice')) paintNotice(state.notice);
  // A notice lasts until the next filter change. The router writes a filter
  // and its notice in one patch, so that write keeps it.
  const filterChanged = changed.has('filter') || changed.has('filters');
  if (filterChanged && !changed.has('notice') && state.notice) {
    setState({ notice: null });
  }

  const rerun =
    LIST_KEYS.some((k) => changed.has(k)) ||
    (changed.has('mineAuthor') && state.mailbox === 'mine');
  if (!rerun) return;
  refresh();
}

/**
 * Render the list pane into `root` and follow the store.
 * @param {HTMLElement} root - The list pane root (`#ariel-list`)
 * @param {{capabilities?: Capabilities|null}} [options]
 */
export function initList(root, { capabilities = null } = {}) {
  unsubscribe.forEach((off) => off());
  if (view) closePopover(view.popover);
  runs.cancel();
  view = buildView(root, capabilities);
  bindView(view);
  paintChip();
  paintNotice(getState().notice);
  unsubscribe = [subscribe(onStoreChange), onStripPrefChange(() => refresh())];
  refresh();
}
