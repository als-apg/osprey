// @ts-check
/**
 * OSPREY Channel Finder — Application Entry Point
 *
 * Hash routing and module initialization. The view switch is the panel
 * toolbar's (panel-toolbar.js): a press sets the hash, and this routes on it.
 */

import { initTheme } from '/design-system/js/theme-manager.js';
import { markPageReady } from '/design-system/js/page-ready.js';
import { renderState } from '/design-system/js/panel-state.js';
import { applyEmbedded } from '/design-system/js/frame-params.js';
import { showToast } from '/design-system/js/toast.js';
import { createLatestRequest } from '/design-system/js/latest-request.js';
import { fetchJSON, putJSON } from './api.js';
import { esc, messageOf } from './utils.js';
import { state } from './state.js';
import { mountExplore, unmountExplore } from './explore.js';
import { initToolbar, TOOLBAR_IDS } from './panel-toolbar.js';
import { mountFeedback, unmountFeedback } from './feedback.js';
import { mountChannels, unmountChannels } from './channels.js';
import { mountAlarms, unmountAlarms } from './alarms.js';
import { mountArchive, unmountArchive } from './archive.js';
import { mountServers, unmountServers } from './servers.js';
import { mountMachineState, unmountMachineState } from './machine-state.js';
import { activeSummary } from './alarms-render.js';
import { fetchActiveAlarms } from './directory-api.js';
import { mountChannelPage, unmountChannelPage } from './channel-page.js';
import { mountServerPage, unmountServerPage } from './server-page.js';
import { refreshStatsBadges, renderProvenance } from './stats-badges.js';
import { formatRoute, parseRoute } from './route.js';
import { LABELS } from './labels.js';

// A follower of the Web Terminal hub: theme-boot.js already applied data-theme
// pre-paint, and this attaches the postMessage listener for the hub's live
// broadcasts.
initTheme({ role: 'follower' });

applyEmbedded();

/** @typedef {import('./route.js').RouteParams} RouteParams */
/** @typedef {import('./route.js').Route} Route */

/** @typedef {{ mount: (container: HTMLElement, params: RouteParams) => void, unmount: () => void }} ViewModule */

/** @type {Record<string, ViewModule>} */
const VIEWS = {
  explore: { mount: mountExplore, unmount: unmountExplore },
  feedback: { mount: mountFeedback, unmount: unmountFeedback },
  channels: { mount: mountChannels, unmount: unmountChannels },
  alarms: { mount: mountAlarms, unmount: unmountAlarms },
  archive: { mount: mountArchive, unmount: unmountArchive },
  servers: { mount: mountServers, unmount: unmountServers },
  'machine-state': { mount: mountMachineState, unmount: unmountMachineState },
  channel: { mount: mountChannelPage, unmount: unmountChannelPage },
  server: { mount: mountServerPage, unmount: unmountServerPage },
};

// Views that exist only while /api/info carries the directory descriptor.
const DIRECTORY_VIEWS = new Set(['channels', 'servers', 'alarms', 'archive', 'channel', 'server']);

/** How often the Alarms tab's pill is read while the panel is visible. */
const BADGE_POLL_MS = 15000;

/** @typedef {import('./directory-api.js').ActiveAlarms} ActiveAlarms */

/** @type {string|null} */
let currentView = null;
// The last alarm counts read, by the badge poll or the Alarms view.
/** @type {ActiveAlarms|null} */
let alarmCounts = null;
// The counts reads: a newer read or a counts event retires this one, and a
// retired read's answer is dropped, so the latest one writes the pill.
const alarmCountReads = createLatestRequest();
// The hash of the route mounted now, as formatRoute spells it; an equal route is not re-mounted.
/** @type {string|null} */
let currentRouteKey = null;
let _initialized = false;

// ---- Initialization ----

async function init() {
  if (_initialized) return;
  _initialized = true;
  try {
    initToolbar();
    // Until the first view mounts, the page says that it is loading.
    const container = document.getElementById('view-container');
    if (container) renderState(container, { loading: true, message: 'Loading' });
    // Load pipeline info
    try {
      const info = await fetchJSON('/api/info');
      state.setPipelineInfo(info.pipeline_type, info.metadata);
      state.availablePipelines = info.available_pipelines || [info.pipeline_type];
      state.dbPath = info.db_path || null;
      state.setGraphInfo(info.tools, info.graph_store);
      state.directory = info.directory ?? null;
      state.machineState = info.machine_state === true;
      renderProvenance();
      updatePipelineBadge(info.pipeline_type);
      buildPipelineDropdown();
    } catch (e) {
      console.error('Failed to load pipeline info:', e);
      showToast('Failed to connect to API', { kind: 'error' });
    }

    // Load stats badges
    refreshStatsBadges();

    // The scope switch: rewritten when a directory page names its directory,
    // and when an answer moves the panel to another target's words.
    renderViewSwitch();
    state.on('directoryLabel', renderViewSwitch);
    state.on('directoryWords', renderViewSwitch);

    // The Alarms tab's pill: read every 15 s and when the panel is shown, while
    // it is visible on another view; the Alarms view emits the counts itself.
    state.on('alarmCounts', (answer) => {
      alarmCountReads.cancel();
      alarmCounts = answer;
      renderAlarmPill();
    });
    window.setInterval(() => void readAlarmCounts(), BADGE_POLL_MS);
    document.addEventListener('visibilitychange', () => void readAlarmCounts());

    // Route to initial view; a view states its route from its first mount on.
    state.on('replaceRoute', replaceRoute);
    routeFromHash();
    window.addEventListener('hashchange', routeFromHash);
    // After routing: a panel opened on #/alarms reads the counts through the view.
    void readAlarmCounts();
  } finally {
    // Ready once start-up settled, whatever it drew (index.html declares the
    // mark pending until then).
    markPageReady();
  }
}

// ---- Routing ----

/**
 * @param {string} view
 * @returns {boolean}
 */
function viewAvailable(view) {
  if (!Object.hasOwn(VIEWS, view)) return false;
  if (view === 'alarms' && !alarmsConfigured()) return false;
  if (view === 'archive' && !archiveConfigured()) return false;
  if (view === 'servers' && !fleetConfigured()) return false;
  if (view === 'machine-state' && !state.machineState) return false;
  // The graph paradigm answers from the facility graph and keeps no hints.
  if (view === 'feedback' && state.pipelineType === 'graph') return false;
  return !DIRECTORY_VIEWS.has(view) || state.directory !== null;
}

/** @returns {boolean} whether the deployment configures an alarm-state service */
function alarmsConfigured() {
  return state.directory?.configured_services?.includes('alarm_state') ?? false;
}

/** @returns {boolean} whether the deployment runs the server fleet service */
function fleetConfigured() {
  // state.js's service list predates the fleet service: read it as names.
  const services = /** @type {string[]} */ (state.directory?.configured_services ?? []);
  return services.includes('fleet');
}

/** @returns {boolean} whether the deployment's archive serves some target */
function archiveConfigured() {
  return state.directory?.configured_services?.includes('archive') ?? false;
}

function routeFromHash() {
  const route = parseRoute(location.hash);
  if (route && viewAvailable(route.view)) activateView(route.view, route.params);
  else activateView('explore', {});
}

/**
 * A mounted view states the route it now shows: written over the current
 * history entry, and remembered as mounted, so the hash the view was opened
 * with mounts it again. A route for a view that is not mounted is ignored.
 * @param {Route} route
 */
function replaceRoute(route) {
  if (route.view !== currentView) return;
  const hash = formatRoute(route);
  if (hash === location.hash) return;
  history.replaceState(history.state, '', hash);
  currentRouteKey = hash;
}

/**
 * @param {string} viewName
 * @param {RouteParams} params
 */
function activateView(viewName, params) {
  const routeKey = formatRoute({ view: viewName, params });
  if (currentRouteKey === routeKey) return;

  const container = document.getElementById('view-container');
  if (!container) return;

  // Unmount previous view
  if (currentView) {
    const prev = VIEWS[currentView];
    if (prev) prev.unmount();
  }

  // Clear container
  container.innerHTML = '';

  // Mount new view; the toolbar follows the active view (panel-toolbar.js).
  currentView = viewName;
  currentRouteKey = routeKey;
  state.setActiveView(viewName);
  VIEWS[viewName].mount(container, params);
}

// ---- Scope switch ----

/**
 * The view switch's buttons, in the one order the panel has: Curated · All PVs
 * · IOCs · Alarms · Archive · Machine state · Feedback, each kept while
 * viewAvailable says so (Curated is whichever paradigm runs). Without the
 * directory descriptor Curated reads Explore, and only it, Machine state and
 * Feedback remain (Feedback outside the graph paradigm).
 * @returns {{ id: string, label: string }[]}
 */
function viewTabs() {
  const directory = state.directory;
  /** @type {{ id: string, label: string }[]} */
  const order = [
    { id: 'explore', label: directory ? 'Curated' : 'Explore' },
    { id: 'channels', label: directory?.label ?? '' },
    { id: 'servers', label: LABELS.serversView },
    { id: 'alarms', label: 'Alarms' },
    { id: 'archive', label: 'Archive' },
    { id: 'machine-state', label: 'Machine state' },
    { id: 'feedback', label: 'Feedback' },
  ];
  return order.filter(({ id }) => viewAvailable(id));
}

/**
 * A button's label is its text node; a count pill beside it is left alone.
 * @param {Element} button
 * @param {string} label
 */
function writeLabel(button, label) {
  const text = [...button.childNodes].find((node) => node.nodeType === Node.TEXT_NODE);
  if (!text) button.prepend(label);
  else if (text.textContent !== label) text.textContent = label;
}

/**
 * Write the view switch into the toolbar seg. A button already right is left
 * in place, so an All PVs page repeating its label keeps the focus on it. A
 * new button starts unpressed: every caller routes next, and panel-toolbar.js
 * presses the active view's button on the view change.
 * @returns {void}
 */
function renderViewSwitch() {
  const seg = document.getElementById(TOOLBAR_IDS.views);
  if (!seg) return;
  const tabs = viewTabs();
  const buttons = [...seg.querySelectorAll('button[data-view]')];
  tabs.forEach(({ id, label }, index) => {
    let button = buttons[index];
    if (!button || button.getAttribute('data-view') !== id) {
      const created = document.createElement('button');
      created.type = 'button';
      created.setAttribute('data-view', id);
      created.setAttribute('aria-pressed', 'false');
      seg.insertBefore(created, buttons[index] ?? null);
      buttons.splice(index, 0, created);
      button = created;
    }
    writeLabel(button, label);
  });
  for (const extra of buttons.slice(tabs.length)) extra.remove();
  renderAlarmPill();
}

// ---- Alarms pill ----

/**
 * Read the alarm counts alone, while the panel is visible, Alarms exists and
 * the Alarms view is not the one shown (it emits `alarmCounts` every 5 s).
 */
async function readAlarmCounts() {
  const token = alarmCountReads.begin();
  if (document.hidden || currentView === 'alarms' || !alarmsConfigured()) return;
  try {
    const answer = await fetchActiveAlarms({ limit: 0 }, token.signal);
    if (token.isCurrent()) state.emit('alarmCounts', answer);
  } catch {
    // The pill keeps its last count; the Alarms view says why the feed is down.
  }
}

/**
 * The Alarms button's pill: the number of channels in alarm, in the tone of
 * the worst severity; absent at zero or without an answer.
 */
function renderAlarmPill() {
  const button = document.querySelector(`#${TOOLBAR_IDS.views} button[data-view="alarms"]`);
  if (!button) return;
  let pill = /** @type {HTMLElement|null} */ (button.querySelector('.osprey-count'));
  const { active, worst } =
    alarmCounts?.outcome === 'found' ? activeSummary(alarmCounts) : { active: 0, worst: 'NONE' };
  if (!active) {
    pill?.remove();
    button.removeAttribute('aria-label');
    return;
  }
  if (!pill) {
    pill = document.createElement('span');
    pill.className = 'osprey-count cf-alarm-pill';
    button.append(pill);
  }
  pill.textContent = String(active);
  pill.dataset.severity = worst.toLowerCase();
  // The pill's digits would run into the label: "Alarms2".
  button.setAttribute('aria-label', `Alarms, ${active} active`);
}

// ---- Pipeline Switcher ----

/**
 * Header badge / switcher labels, one entry per pipeline type the panel serves.
 * A type with no entry falls back to its raw key upper-cased, so every
 * paradigm the Explore view mounts belongs here. Exported for the dispatch
 * contract test (explore-graph.test.mjs).
 * @type {Record<string, string>}
 */
export const PIPELINE_LABELS = {
  hierarchical: 'HIERARCHICAL',
  in_context: 'IN-CONTEXT',
  middle_layer: 'MIDDLE LAYER',
  graph: 'GRAPH',
};

/**
 * @param {any} type
 */
function updatePipelineBadge(type) {
  const badge = document.getElementById('pipeline-badge');
  if (!badge) return;
  // A null type is the unconfigured project; the badge must still carry text,
  // or the switcher collapses to a zero-size box and vanishes from the layout.
  badge.textContent = (PIPELINE_LABELS[type] || type?.toUpperCase() || 'NOT CONFIGURED') + ' ▾';
}

function buildPipelineDropdown() {
  const dropdown = document.getElementById('pipeline-dropdown');
  const badge = document.getElementById('pipeline-badge');
  if (!dropdown || !badge) return;

  const available = state.availablePipelines || [];
  if (available.length <= 1) {
    // Only one pipeline — no switcher needed, remove caret
    badge.textContent = (badge.textContent ?? '').replace(' ▾', '');
    badge.style.cursor = 'default';
    return;
  }

  dropdown.innerHTML = available
    .map((pt) => {
      const active = pt === state.pipelineType ? ' active' : '';
      return `<button class="pipeline-dropdown-item${active}" data-pipeline="${esc(pt)}">${esc(PIPELINE_LABELS[pt] || pt)}</button>`;
    })
    .join('');

  // Toggle dropdown on badge click
  badge.addEventListener('click', (e) => {
    e.stopPropagation();
    dropdown.classList.toggle('open');
  });

  // Close on outside click
  document.addEventListener('click', () => dropdown.classList.remove('open'));

  // Switch pipeline on item click
  dropdown.querySelectorAll('.pipeline-dropdown-item').forEach((btn) => {
    btn.addEventListener('click', async (e) => {
      e.stopPropagation();
      dropdown.classList.remove('open');
      const pt = /** @type {HTMLElement} */ (btn).dataset.pipeline;
      if (!pt || pt === state.pipelineType) return;
      await switchPipeline(pt);
    });
  });
}

/**
 * @param {string} newType
 */
async function switchPipeline(newType) {
  try {
    await putJSON('/api/pipeline', { pipeline_type: newType });

    // Re-fetch pipeline info to get fresh metadata
    const info = await fetchJSON('/api/info');
    state.setPipelineInfo(info.pipeline_type, info.metadata);
    state.dbPath = info.db_path || null;
    state.setGraphInfo(info.tools, info.graph_store);
    state.directory = info.directory ?? null;
    state.machineState = info.machine_state === true;
    renderViewSwitch();
    void readAlarmCounts();
    renderProvenance();
    updatePipelineBadge(info.pipeline_type);

    // Update dropdown active state
    document.querySelectorAll('.pipeline-dropdown-item').forEach((btn) => {
      btn.classList.toggle(
        'active',
        /** @type {HTMLElement} */ (btn).dataset.pipeline === info.pipeline_type
      );
    });

    // Refresh stats and re-mount current view
    refreshStatsBadges();
    currentRouteKey = null; // Force re-mount
    routeFromHash();

    showToast(`Switched to ${PIPELINE_LABELS[newType] || newType}`, { kind: 'success' });
  } catch (e) {
    showToast(`Failed to switch pipeline: ${messageOf(e)}`, { kind: 'error' });
  }
}

// Re-export for use by explore renderers after CRUD mutations
export { refreshStatsBadges } from './stats-badges.js';

// ---- Boot ----

document.addEventListener('DOMContentLoaded', init);
// Also handle embedded mode where DOMContentLoaded may have already fired
if (document.readyState !== 'loading') init();
