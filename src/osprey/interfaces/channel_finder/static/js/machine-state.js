// @ts-check
/**
 * OSPREY Channel Finder — Machine State
 *
 * The view of `#/machine-state` (Panel view contract): two moments of the
 * machine compared, from the machine-state application's routes. Its route
 * carries both sides, the chosen systems and the open group.
 *
 *   toolbar   [sidebar toggle] [… | Machine state | …] …… [N of M differ] [filter]
 *   sidebar   Save, the saved states
 *   sides     [A] ⇄ [B] ……………………………………………… [Read again]
 *   band      a tile per group
 *   body      the rows of the group by system  |  the details of the selected row
 *
 * The status and the saved states are read every 5 s while the view is mounted
 * and the document is visible, so a switch of machine and a state saved by the
 * assistant show within seconds. A comparison reads the machine or the archiver
 * and is read only when a side changes and on Read again. Nothing here writes
 * to the machine. The menus and dialogs of the actions are
 * machine-state-dialogs.js's.
 *
 * A part is rewritten only when its markup changed (panel-parts.js), so a poll
 * does not disturb the reader.
 */

import { createLatestRequest } from '/design-system/js/latest-request.js';
import { fetchChannelFacts } from './directory-api.js';
import { fetchComparison, fetchStates, fetchStatus } from './machine-state-api.js';
import { closeDialogs, openAction } from './machine-state-dialogs.js';
import {
  TILES,
  countHtml,
  filterRows,
  inspectorHtml,
  movedText,
  nothingDiffers,
  sidebarHtml,
  sidesHtml,
  skeletonHtml,
  startOpen,
  tableHtml,
  tilesHtml,
} from './machine-state-render.js';
import { controlSelector, writePart, writeState } from './panel-parts.js';
import { attachSidebar, claimToolbar, searchInput, setResultCount } from './panel-toolbar.js';
import { state } from './state.js';
import { messageOf } from './utils.js';

/** @typedef {import('./machine-state-api.js').Comparison} Comparison */
/** @typedef {import('./machine-state-api.js').Group} Group */
/** @typedef {import('./machine-state-api.js').Row} Row */
/** @typedef {import('./machine-state-api.js').Side} Side */
/** @typedef {import('./machine-state-api.js').Status} Status */
/** @typedef {import('./machine-state-api.js').Summary} Summary */
/** @typedef {import('./machine-state-render.js').SideModel} SideModel */
/** @typedef {import('./directory-api.js').ChannelFacts} ChannelFacts */
/** @typedef {import('./route.js').RouteParams} RouteParams */
/** @typedef {import('/design-system/js/panel-sidebar.js').PanelSidebarApi} PanelSidebarApi */

/** How often the status and the saved states are read while the view is visible. */
export const POLL_MS = 5000;
const SIDEBAR_KEY = 'cf-machine-states';

/**
 * The mounted view's state; null while nothing is mounted. `folds` holds the
 * systems opened or closed by hand, `facts` the put history of the channels
 * selected so far, or why there is none, and `moved` that the reference is no
 * longer the state the rows were compared with.
 * @typedef {{
 *   root: HTMLElement,
 *   controller: AbortController,
 *   timer: number|undefined,
 *   release: () => void,
 *   sidebar: PanelSidebarApi,
 *   polls: ReturnType<typeof createLatestRequest>,
 *   polling: boolean,
 *   status: Status|null,
 *   statusFailure: string,
 *   states: Summary[],
 *   a: Side|null,
 *   b: Side,
 *   systems: string[],
 *   group: Group,
 *   text: string,
 *   comparisons: ReturnType<typeof createLatestRequest>,
 *   comparing: boolean,
 *   comparison: Comparison|null,
 *   moved: string,
 *   failure: string,
 *   folds: Map<string, boolean>,
 *   selected: string|null,
 *   facts: Map<string, ChannelFacts|string|undefined>,
 * }} View
 */

/** @type {View|null} */
let view = null;

/** @param {string} selector @returns {HTMLElement} */
function part(selector) {
  return /** @type {HTMLElement} */ (view?.root.querySelector(selector));
}

/**
 * @param {HTMLElement} container
 * @param {RouteParams} params
 */
export function mountMachineState(container, params) {
  unmountMachineState();
  container.innerHTML = skeletonHtml();
  const root = /** @type {HTMLElement} */ (container.querySelector('.ms'));
  const controller = new AbortController();
  const { signal } = controller;
  view = {
    root,
    controller,
    timer: undefined,
    release: claimToolbar(),
    sidebar: attachSidebar(
      /** @type {HTMLElement} */ (root.querySelector('.ms-side')),
      root.querySelector('.osprey-splitter'),
      SIDEBAR_KEY
    ),
    polls: createLatestRequest(),
    polling: false,
    status: null,
    statusFailure: '',
    states: [],
    // The application says what is wrong with a side it does not know.
    a: /** @type {Side|undefined} */ (params.a) ?? null,
    b: /** @type {Side|undefined} */ (params.b) ?? 'now',
    systems: params.system ?? [],
    group: TILES.find(([group]) => group === params.show)?.[0] ?? 'different',
    text: '',
    comparisons: createLatestRequest(),
    comparing: false,
    comparison: null,
    moved: '',
    failure: '',
    folds: new Map(),
    selected: null,
    facts: new Map(),
  };
  root.addEventListener('click', onClick, { signal });
  root.addEventListener('keydown', onKeydown, { signal });
  searchInput()?.addEventListener('input', onFilter, { signal });
  document.addEventListener(
    'visibilitychange',
    () => {
      if (!document.hidden) void poll();
    },
    { signal }
  );
  // A tick waits for a read still in flight: a newer read would drop its answer.
  view.timer = window.setInterval(() => {
    if (!document.hidden && !view?.polling) void poll();
  }, POLL_MS);
  render();
  void poll();
}

/** @returns {void} */
export function unmountMachineState() {
  if (!view) return;
  const { controller, timer, polls, comparisons, sidebar, release } = view;
  view = null;
  closeDialogs();
  window.clearInterval(timer);
  controller.abort();
  polls.cancel();
  comparisons.cancel();
  sidebar.destroy();
  release();
}

// ---- Reading ----

/**
 * Read the status and the saved states. The first answer that allows a
 * comparison starts it; one that does not drops what is shown.
 */
async function poll() {
  if (!view) return;
  const current = view;
  const request = current.polls.begin();
  const shown = current.comparison;
  current.polling = true;
  try {
    const status = await fetchStatus(request.signal);
    const states = status.available ? await fetchStates(request.signal) : [];
    if (!request.isCurrent()) return;
    current.status = status;
    current.statusFailure = '';
    current.states = states;
    if (shown && shown === current.comparison) current.moved = movedText(shown, states);
  } catch (err) {
    if (!request.isCurrent()) return;
    current.status = null;
    current.statusFailure = messageOf(err);
  }
  current.polling = false;
  if (current.status && !current.status.available) {
    current.comparisons.cancel();
    current.comparing = false;
    current.comparison = null;
    current.failure = '';
  }
  if (current.status?.available && !current.comparison && !current.failure && !current.comparing) {
    current.a ??= openingSide(current.states);
    void compare();
  }
  render();
}

/**
 * The side to open with where the route names none: the reference, or the
 * newest state where none is marked.
 * @param {Summary[]} states
 * @returns {Side|null}
 */
function openingSide(states) {
  if (states.some((saved) => saved.reference)) return 'reference';
  const newest = states.find((saved) => !saved.unusable);
  return newest ? `state:${newest.id}` : null;
}

/** Read the comparison of the two sides; what is shown stays until the answer. */
async function compare() {
  if (!view?.a) return;
  const current = view;
  const request = current.comparisons.begin();
  const sides = { a: view.a, b: view.b, systems: view.systems };
  current.comparing = true;
  current.failure = '';
  writeRoute();
  render();
  try {
    const comparison = await fetchComparison(sides, request.signal);
    if (!request.isCurrent()) return;
    current.comparison = comparison;
    current.moved = '';
    current.facts.clear();
  } catch (err) {
    if (!request.isCurrent()) return;
    current.comparison = null;
    current.failure = messageOf(err);
  }
  current.comparing = false;
  render();
}

/**
 * Compare other sides, or other systems of them.
 * @param {{ a?: Side, b?: Side, systems?: string[] }} sides
 */
function showSides({ a, b, systems }) {
  if (!view) return;
  view.a = a ?? view.a;
  view.b = b ?? view.b;
  view.systems = systems ?? view.systems;
  view.comparison = null;
  view.folds.clear();
  void compare();
}

/** Whether this deployment logs the writes to its channels. */
function logsWrites() {
  return state.directory?.configured_services?.includes('put_log') ?? false;
}

/**
 * Read the put history of `name` for the details, once per comparison.
 * @param {string} name
 */
async function readFacts(name) {
  if (!view || view.facts.has(name)) return;
  const { facts, controller } = view;
  facts.set(name, undefined);
  const comparison = view.comparison;
  /** @type {ChannelFacts|string} */
  let answer;
  try {
    answer = await fetchChannelFacts(name, controller.signal);
  } catch (err) {
    answer = messageOf(err);
  }
  if (view?.comparison !== comparison) return;
  facts.set(name, answer);
  renderInspector();
}

// ---- Rendering ----

/** State the comparison shown in the page's address. */
function writeRoute() {
  if (!view?.a) return;
  /** @type {RouteParams} */
  const params = { a: view.a, b: view.b };
  if (view.systems.length) params.system = view.systems;
  if (view.group !== 'different') params.show = view.group;
  state.emit('replaceRoute', { view: 'machine-state', params });
}

/**
 * A side as the page shows it.
 * @param {'a'|'b'} key
 * @param {Side} side
 * @returns {SideModel}
 */
function sideModel(key, side) {
  const read = view?.comparison?.[key] ?? null;
  // The mark may have moved since the reference was read; a name is one state's alone.
  const summary = view?.states.find((saved) => {
    if (side !== 'reference') return side === `state:${saved.id}`;
    return read ? saved.name === read.name : saved.reference;
  });
  return { side, read, state: summary ?? null };
}

/** @param {Comparison} comparison @returns {{ a: SideModel, b: SideModel }} */
function comparedSides({ a, b }) {
  return { a: sideModel('a', a.side), b: sideModel('b', b.side) };
}

/** What the view says in place of a comparison; null while it shows one. */
function statement() {
  if (!view) return null;
  const { status, statusFailure, failure } = view;
  if (!status) {
    if (!statusFailure) return { loading: true, message: 'Reading the machine states' };
    const action = { label: 'Retry', onClick: () => void poll() };
    return {
      icon: 'triangle-alert',
      message: 'The machine states cannot be read',
      detail: statusFailure,
      action,
    };
  }
  if (!status.available) {
    return { icon: 'info', message: 'Machine states are not available', detail: status.reason };
  }
  if (view.comparison) return null;
  if (!view.a) {
    const past = status.archive.available ? ', or compare with a past time from the archiver' : '';
    return {
      icon: 'database',
      message: 'No saved state to compare with',
      detail: `Save the state now${past}.`,
    };
  }
  if (failure) {
    return {
      icon: 'triangle-alert',
      message: 'The comparison cannot be read',
      detail: failure,
      action: { label: 'Retry', onClick: () => void compare() },
    };
  }
  return {
    loading: true,
    message: `Reading ${status.channel_count.toLocaleString('en-US')} channels`,
  };
}

function render() {
  if (!view) return;
  const { status } = view;
  const sides = { a: view.a && sideModel('a', view.a), b: sideModel('b', view.b) };
  const shown = [sides.a, sides.b].flatMap((side) => (side?.state ? side.state.id : []));
  const pastShown = [view.a, view.b].some((side) => side?.startsWith('at:'));
  writePart(part('.ms-side'), sidebarHtml({ states: view.states, shown, status, pastShown }));
  writePart(
    part('.ms-compare'),
    sidesHtml({
      ...sides,
      moved: view.comparison ? view.moved : '',
      systems: view.systems,
      available: status?.available ?? false,
      reading: view.comparing,
    })
  );

  const said = statement();
  const host = part('.alarms-state');
  host.hidden = said === null;
  part('.alarms-band').hidden = said !== null;
  part('.alarms-body').hidden = said !== null;
  if (said) {
    writeState(host, said);
    setResultCount('');
    return;
  }
  const { counts } = /** @type {Comparison} */ (view.comparison);
  setResultCount(countHtml(counts));
  writePart(part('.alarms-band'), tilesHtml(counts, view.group));
  renderRows();
}

/** @returns {Row[]} the rows the tile and the filter keep */
function shownRows() {
  return view?.comparison ? filterRows(view.comparison.rows, view.group, view.text) : [];
}

/** The rows of the group, or what is so when it has none, and the details. */
function renderRows() {
  if (!view?.comparison) return;
  const rows = shownRows();
  const list = part('.alarms-list');
  part('.alarms-inspector').hidden = !rows.length;
  if (!rows.length) {
    view.selected = null;
    if (view.text.trim()) {
      writeState(list, {
        icon: 'search',
        message: 'No channel matches the filter',
        action: { label: 'Clear filter', onClick: clearFilter },
      });
    } else if (view.group === 'different') {
      writeState(list, nothingDiffers(view.comparison));
    } else {
      writeState(list, { icon: 'info', message: 'No channels here' });
    }
    return;
  }
  if (!rows.some((row) => row.channel === view?.selected)) view.selected = rows[0].channel;
  const { folds, group, selected } = view;
  const open = startOpen(rows);
  writePart(
    list,
    tableHtml(rows, {
      ...comparedSides(view.comparison),
      group,
      selected,
      isOpen: (system) => folds.get(system) ?? open,
      linked: state.directory !== null,
    })
  );
  renderInspector();
}

function renderInspector() {
  const row = view?.comparison?.rows.find((each) => each.channel === view?.selected);
  if (!view?.comparison || !row) return;
  const logged = logsWrites();
  if (logged) void readFacts(row.channel);
  writePart(
    part('.alarms-inspector'),
    inspectorHtml({
      row,
      ...comparedSides(view.comparison),
      linked: state.directory !== null,
      facts: logged ? view.facts.get(row.channel) : null,
    })
  );
}

// ---- Actions ----

/** @param {Event} event */
function onFilter(event) {
  if (!view) return;
  view.text = /** @type {HTMLInputElement} */ (event.target).value;
  view.folds.clear();
  renderRows();
}

function clearFilter() {
  if (!view) return;
  view.text = '';
  const input = searchInput();
  if (input) input.value = '';
  renderRows();
}

/**
 * Compare a saved state: it takes the side that is not now.
 * @param {string} id
 */
function showState(id) {
  showSides({ [view?.a === 'now' ? 'b' : 'a']: `state:${id}` });
}

/** @param {string} system */
function toggleSystem(system) {
  if (!view) return;
  view.folds.set(system, !(view.folds.get(system) ?? startOpen(shownRows())));
  renderRows();
}

/**
 * Open the menu or the dialog of an action.
 * @param {HTMLElement} control - the button pressed
 */
function startAction(control) {
  if (!view?.status) return;
  const { status, states, a, b } = view;
  const selector = controlSelector(control);
  openAction(control, {
    status,
    states,
    a: a && sideModel('a', a),
    b: sideModel('b', b),
    pick: showSides,
    // The control may be drawn anew meanwhile.
    opener: () => view?.root.querySelector(selector) ?? null,
    done: () => void poll(),
  });
}

/** @param {Event} event */
function onClick(event) {
  const target = event.target instanceof Element ? event.target : null;
  if (!view || !target) return;
  const control = /** @type {HTMLElement|null} */ (
    target.closest('[data-group], [data-state], [data-action]')
  );
  const { group, state: id, action } = control?.dataset ?? {};
  if (group) {
    view.group = /** @type {Group} */ (group);
    view.folds.clear();
    writeRoute();
    render();
    return;
  }
  if (id) {
    showState(id);
    return;
  }
  switch (action) {
    case 'swap':
      if (view.a) showSides({ a: view.b, b: view.a });
      return;
    case 'read':
      if (!view.comparing) void compare();
      return;
    case 'all-systems':
      showSides({ systems: [] });
      return;
    default:
  }
  if (control) {
    startAction(control);
    return;
  }
  const row = /** @type {HTMLElement|null} */ (target.closest('tbody tr'));
  if (!row || target.closest('a')) return;
  if (row.dataset.system !== undefined) toggleSystem(row.dataset.system);
  else select(row.dataset.name ?? '');
}

/**
 * Enter or Space on a focused row selects it, as a click does.
 * @param {KeyboardEvent} event
 */
function onKeydown(event) {
  if (event.key !== 'Enter' && event.key !== ' ') return;
  const row = event.target instanceof HTMLElement ? event.target : null;
  if (!row?.matches('tbody tr[data-name]')) return;
  event.preventDefault();
  row.click();
}

/** @param {string} name the channel to show the details of */
function select(name) {
  if (!view) return;
  view.selected = name;
  renderRows();
}
