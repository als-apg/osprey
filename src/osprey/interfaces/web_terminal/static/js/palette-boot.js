// @ts-check
/* OSPREY Web Terminal — Command Palette Bootstrap
 *
 * The wiring seam between the app and the command palette: it assembles the
 * live dependency bundle openPalette() needs (panel getters, the vetted action
 * closures) and installs the two entry points — the header trigger button and
 * the platform-split Cmd/Ctrl+K hotkey. Kept out of app.js so that file stays a
 * thin init dispatcher and the palette's app-facing wiring lives beside the
 * palette itself.
 *
 * The palette offers the panel verbs including "Open … in a new tile", the
 * Layouts group, popping a panel out to its own window, opening the settings
 * page and the activity log in a new tab, and the settings page's search
 * answers as its Settings group.
 * It has no terminal entries: the terminal is reached from the Agent tile alone.
 *
 * After CANOPY come the Sessions and Artifacts groups: a session enters
 * through the session model's guarded `switchTo`; an artifact owned by a
 * loaded session enters that session with the artifact shown, and one with no
 * session is shown while the session stays.
 */

import { getCurrentSessionId } from './terminal.js';
import { openActivityLog } from './activity-log-link.js';
import {
  getHiddenPanels,
  getVisiblePanels,
  getPopoutPanels,
  getPresets,
  showPanel,
  activateTab,
  applyMenuPreset,
  navigateAndActivatePanel,
} from './panel-manager.js';
import { detach, reattach } from './pane-window.js';
import { isDetached } from './dock-apply.js';
import { PANELS } from './panel-catalog.js';
import { CANOPY_PANEL_ID, createCanopyProvider } from './canopy-provider.js';
import { openPanelBeside } from './panel-placement.js';
import { resetDockLayout } from './dock-workspace.js';
import { openSettings } from './settings.js';
import { createSettingsProvider } from './settings-page/search.js';
import { fetchJSON } from './api.js';
import { startTour } from './tour.js';
import { openPalette, closePalette, isOpen } from './palette.js';
import { confirmSignOut } from './sign-out.js';
import { isMacPlatform } from '/design-system/js/platform.js';
import { getTheme, modeOf, toggleTheme } from '/design-system/js/theme-manager.js';
import { hintFor, matcherFor } from './key-bindings.js';
import { pickAppearance } from './more-menu.js';
import { isFeedbackModalOpen } from './feedback-modal.js';
import {
  ARTIFACTS_BASE,
  SESSION_LIST_PATH,
  postJSON,
  requestJSON,
} from './sidebar-artifact-listing.js';
import { rows as sessionRows, sessionOfArtifact, setPick, switchTo } from './session-model.js';
import { recordArtifactOpened } from './sidebar-artifacts.js';
import {
  ARTIFACT_HIT_CAP,
  createArtifactsProvider,
  createSessionsProvider,
} from './palette-registry.js';

/**
 * The one CANOPY provider, shared across opens so its newest-read-wins
 * sequence spans them. Created on first use.
 * @type {ReturnType<typeof createCanopyProvider> | null}
 */
let canopyProvider = null;

/** The artifacts panel's id and its mount on the hub. */
const ARTIFACTS_PANEL_ID = 'artifacts';

/**
 * The Sessions and Artifacts providers, shared across opens. Created on first use.
 * @type {{ sessions: import('./palette-registry.js').AsyncProvider,
 *   artifacts: import('./palette-registry.js').AsyncProvider } | null}
 */
let sessionProviders = null;

/**
 * The panel's search: one page, a run once at its head. It does not hide
 * dispatch or watchdog artifacts.
 * @param {string} q
 */
async function searchArtifacts(q) {
  const params = new URLSearchParams({
    search: q,
    runs: 'grouped',
    limit: String(ARTIFACT_HIT_CAP),
  });
  const body = await requestJSON(`${ARTIFACTS_BASE}/api/artifacts?${params}`);
  return Array.isArray(body?.artifacts) ? body.artifacts : [];
}

/**
 * The first page of each named session's artifacts, in one batched request.
 * @param {string[]} sessions
 */
async function listSessions(sessions) {
  const body = await postJSON(SESSION_LIST_PATH, {
    sessions,
    runs: 'grouped',
    limit: ARTIFACT_HIT_CAP,
  });
  const pages = body?.pages && typeof body.pages === 'object' ? body.pages : {};
  return sessions.flatMap((id) => (Array.isArray(pages[id]?.artifacts) ? pages[id].artifacts : []));
}

/**
 * Show an artifact without changing the session: it becomes the pick and the
 * artifacts panel opens on it.
 * @param {{ id: string }} artifact
 */
async function showArtifact(artifact) {
  await recordArtifactOpened(artifact.id);
  setPick(artifact.id);
  navigateAndActivatePanel(ARTIFACTS_PANEL_ID, '');
}

/** @returns {NonNullable<typeof sessionProviders>} */
function getSessionProviders() {
  if (!sessionProviders) {
    sessionProviders = {
      sessions: createSessionsProvider({ rows: sessionRows, switchTo }),
      artifacts: createArtifactsProvider({
        rows: sessionRows,
        searchArtifacts,
        listSessions,
        sessionOfArtifact,
        switchTo,
        showArtifact,
      }),
    };
  }
  return sessionProviders;
}

/** Whether this deployment serves the artifacts panel. */
function artifactsPanelPresent() {
  return [...getHiddenPanels(), ...getVisiblePanels(), ...getPopoutPanels()].some(
    (p) => p.id === ARTIFACTS_PANEL_ID
  );
}

/**
 * Whether this deployment carries the CANOPY panel. Without it there is nothing
 * to search and nowhere to open a row. Hidden and visible panels exclude the
 * active one; the new-window list includes it once its URL has resolved, which is
 * also the earliest the panel could show a row's target.
 * @returns {boolean}
 */
function canopyPanelPresent() {
  return [...getHiddenPanels(), ...getVisiblePanels(), ...getPopoutPanels()].some(
    (p) => p.id === CANOPY_PANEL_ID
  );
}

/**
 * Assemble the live dependency bundle `openPalette` needs. Built fresh on each
 * open because panel visibility, presets and the config snapshot all drift over a session — the palette must reflect the CURRENT state, not
 * boot state. The action closures are the vetted mechanisms (gated drawer tabs, new-tab safety nav) — do not collapse or reorder them
 * casually.
 *
 * Typed against the REGISTRY's dep bundle rather than palette.js's OpenDeps:
 * everything assembled here exists to reach `buildRegistry`, and PaletteDeps is
 * the declaration site for the panel-verb deps. openPalette accepts it as-is.
 * The CANOPY search seam (`searchCanopy` / `startCanopy`) is palette.js's own,
 * not the registry's, so it is typed from OpenDeps.
 * @returns {import('./palette-registry.js').PaletteDeps & Pick<import('./palette.js').OpenDeps, 'searchCanopy' | 'startCanopy' | 'asyncProviders'>}
 */
function buildPaletteDeps() {
  /** @type {Array<{ label: string, detail?: string, run: () => void }>} */
  const actions = [];

  // The Settings command opens the panel on its overview.
  actions.push({
    label: 'Open settings',
    detail: hintFor('settings'),
    run: () => {
      void openSettings(null);
    },
  });
  // Appearance: the toggle the chord runs, and ☰ More's three choices.
  const nextMode = modeOf(/** @type {string} */ (getTheme())) === 'dark' ? 'light' : 'dark';
  actions.push({
    label: `Switch to ${nextMode} theme`,
    detail: hintFor('theme-toggle'),
    run: () => toggleTheme(),
  });
  for (const [label, want] of [
    ['Match system', 'auto'],
    ['Light', 'light'],
    ['Dark', 'dark'],
  ]) {
    actions.push({ label: `Appearance: ${label}`, run: () => pickAppearance(want) });
  }
  // On-demand tour entry — works regardless of the web.tour invite policy.
  actions.push({ label: 'Take the tour', run: () => startTour() });
  // It opens on the session the card is on when picked.
  actions.push({
    label: 'Open activity log',
    detail: 'new tab',
    run: () => openActivityLog(getCurrentSessionId),
  });
  // Logout only exists in multi-user deployments: the server stamps the
  // landing URL on <html> when it renders a logout at all. Read from there,
  // not from a logout button, so this row does not depend on any chrome. It
  // asks first, like every other way to sign out.
  const landingUrl = document.documentElement.dataset.landingUrl;
  if (landingUrl) {
    actions.push({
      label: 'Log out',
      run: () => confirmSignOut({ landingUrl }),
    });
  }

  /** @type {import('./palette-registry.js').PaletteDeps & Pick<import('./palette.js').OpenDeps, 'searchCanopy' | 'startCanopy' | 'asyncProviders'>} */
  const deps = {
    // Panel show/focus is exactly what a rail click does, and the rail is
    // present in both modes.
    getHiddenPanels,
    getVisiblePanels,
    showPanel,
    // "Focus" reports as a user-initiated activation so the server sees it.
    focusPanel: (id) => activateTab(id, { userInitiated: true }),
    // getPopoutPanels is already narrowed to rail members that can leave for a
    // window and are not in one — the context menu's row reads the same way.
    getPopoutPanels,
    popoutPanel: detach,
    getDetachedPanels: () =>
      PANELS.filter((p) => isDetached(p.id)).map((p) => ({ id: p.id, label: p.label })),
    reattachPanel: (id) => {
      reattach(id);
    },
    actions,
  };

  // "Open … in a new tile" and the Layouts group place tiles; both views hold
  // as many tiles as the operator wants, so both are offered in both.
  deps.openPanelBeside = openPanelBeside;
  deps.getPresets = getPresets;
  deps.applyPreset = applyMenuPreset;
  deps.resetLayout = resetDockLayout;

  // The CANOPY group: screens and collections, opened in place in the CANOPY
  // panel through the same navigate-and-activate path the agent's panel_focus
  // uses. Offered only where the deployment has that panel.
  if (canopyPanelPresent()) {
    if (!canopyProvider) {
      canopyProvider = createCanopyProvider({
        navigate: (panelId, url) => navigateAndActivatePanel(panelId, url),
      });
    }
    deps.searchCanopy = canopyProvider.search;
    deps.startCanopy = canopyProvider.start;
  }

  // Sessions, then Artifacts (only where the artifacts panel is served).
  const providers = getSessionProviders();
  deps.asyncProviders = [providers.sessions];
  // The settings page's search answers, read once per open where the page
  // is served; picking one opens the panel on the answer's row through the
  // same target the panel's own search opens.
  if (document.getElementById('settings-page')) {
    deps.asyncProviders.push(
      createSettingsProvider({
        load: async () => (await fetchJSON('/api/settings')).search,
        reveal: (answer) => void openSettings(answer.target),
      })
    );
  }
  if (artifactsPanelPresent()) deps.asyncProviders.push(providers.artifacts);

  return deps;
}

/** Open the command palette (the base menu's Search everything row). */
export function showCommandPalette() {
  openPalette(buildPaletteDeps());
}

/**
 * Wire the header trigger + Cmd/Ctrl+K hotkey for the command palette. Degrades
 * gracefully if the button is absent.
 */
export function initCommandPalette() {
  const btn = document.getElementById('command-palette-btn');
  if (btn) {
    btn.addEventListener('click', showCommandPalette);
  }

  const isMac = isMacPlatform();
  const termContainer = document.getElementById('terminal-container');

  // Capture phase: xterm swallows bubbled keydowns, so the hotkey must be read
  // before the event reaches the terminal.
  document.addEventListener(
    'keydown',
    (e) => {
      if (!matcherFor('palette')(e)) return;
      // Keyboard arbitration with the feedback modal: while it is open, Cmd/Ctrl+K
      // is its territory (e.g. a text field inside it), not the palette's. Bail
      // without preventDefault/stopPropagation so nothing here is consumed.
      if (isFeedbackModalOpen()) return;

      // macOS: Cmd+K from anywhere in the top document. Elsewhere Ctrl+K, but
      // only OUTSIDE the terminal — inside, Ctrl+K stays readline kill-line.
      // The header button is the in-terminal fallback.
      if (!isMac) {
        const active = document.activeElement;
        if (termContainer && active instanceof Node && termContainer.contains(active)) return;
      }

      e.preventDefault();
      e.stopPropagation();
      if (isOpen()) closePalette();
      else openPalette(buildPaletteDeps());
    },
    true
  );
}
