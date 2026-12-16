// @ts-check
/* OSPREY Web Terminal — the Agent pane's edge tab
 *
 * While the Agent pane is closed (`html[data-agent="closed"]`,
 * dock-workspace.js), a small tab floats on the right edge of the workspace,
 * the side the pane reopens on. It takes no width from the dock: it lies over
 * the right end of the tile beside it, so the operator can drag it up or down
 * the edge, off whatever it covers. A press that moves less than
 * {@link DRAG_THRESHOLD_PX} is a click, and a click, Enter or Space opens the
 * pane. With the tab focused, ArrowUp and ArrowDown move it too. Where it
 * stands is kept per user under `scopedStorageKey('osprey-agent-edge-tab')`,
 * as a fraction of the workspace's height, so a resize keeps it in proportion.
 *
 * The tab carries the count of cards that wait on the operator, as the
 * Sessions row's badge does (the chat bus's `attention`).
 *
 * A close of the pane from this tab's page shows where the pane went: a faint
 * outline of the pane shrinks into the tab ({@link minimizeIntoEdgeTab}),
 * except for a viewer who asked for no motion.
 *
 * terminal.css alone decides whether the tab shows: only while the pane is
 * closed. With the pane open, or in a window of its own, it is not drawn.
 */

import { onChat } from './chat-events.js';
import { hideTooltip } from '/design-system/js/tooltip.js';
import { scopedStorageKey } from '/design-system/js/storage-scope.js';

/** The tab's id (index.html). */
const TAB_ID = 'agent-edge-tab';

/** Where the tab stands: a fraction of the workspace's height, top to bottom. */
export const EDGE_TAB_STORAGE_KEY = 'osprey-agent-edge-tab';

/** The CSS property terminal.css places the tab by. */
const POSITION_PROPERTY = '--agent-tab-y';

/** A press that moves less than this is a click. */
const DRAG_THRESHOLD_PX = 4;

/** How far one ArrowUp or ArrowDown moves the tab, as a fraction of the height. */
const KEY_STEP = 0.05;

/** How long the outline of a closed pane takes to shrink into the tab. */
const MINIMIZE_MS = 250;

const OPEN_DETAIL = 'Click to open the Agent pane · drag to move the tab';

/** The tab, once {@link initAgentEdgeTab} found it. @type {HTMLElement | null} */
let tabEl = null;

/** @param {number} value @returns {number} */
const clampFraction = (value) => Math.min(1, Math.max(0, value));

/** @returns {number | null} the stored position, or null when there is none */
function readStoredPosition() {
  const raw = window.localStorage.getItem(scopedStorageKey(EDGE_TAB_STORAGE_KEY));
  if (raw === null) return null;
  const value = Number(raw);
  return Number.isFinite(value) ? clampFraction(value) : null;
}

/** @param {number} value */
function writeStoredPosition(value) {
  window.localStorage.setItem(scopedStorageKey(EDGE_TAB_STORAGE_KEY), String(value));
}

/**
 * Wire the edge tab: its click, its drag along the edge, and its waiting badge.
 * @param {{ open: () => void }} options  `open` opens the Agent pane
 *   (panel-menu-policy.js's showAgentPane, passed in by app.js)
 * @returns {HTMLElement | null} the tab, or null when the page has none
 */
export function initAgentEdgeTab({ open }) {
  const tab = document.getElementById(TAB_ID);
  if (!tab) return null;
  tabEl = tab;
  const badge = /** @type {HTMLElement | null} */ (tab.querySelector('[data-agent-badge]'));

  let position = readStoredPosition() ?? 0.5;
  /** @param {number} value */
  const place = (value) => {
    position = clampFraction(value);
    tab.style.setProperty(POSITION_PROPERTY, String(position));
  };
  place(position);

  // The click that ends a drag is not an open.
  let draggedJustNow = false;

  tab.addEventListener('pointerdown', (event) => {
    if (event.button !== 0) return;
    const area = tab.parentElement;
    if (!area) return;
    try {
      tab.setPointerCapture(event.pointerId);
    } catch {
      // Without capture the drag still tracks while the pointer is on the tab.
    }
    const startY = event.clientY;
    let moved = false;

    /** @param {PointerEvent} ev */
    const move = (ev) => {
      if (!moved && Math.abs(ev.clientY - startY) < DRAG_THRESHOLD_PX) return;
      if (!moved) {
        moved = true;
        tab.setAttribute('data-dragging', '');
        hideTooltip();
      }
      const box = area.getBoundingClientRect();
      if (box.height > 0) place((ev.clientY - box.top) / box.height);
    };
    /** @param {PointerEvent} ev */
    const end = (ev) => {
      tab.removeEventListener('pointermove', move);
      tab.removeEventListener('pointerup', end);
      tab.removeEventListener('pointercancel', end);
      if (!moved) return;
      tab.removeAttribute('data-dragging');
      writeStoredPosition(position);
      if (ev.type === 'pointerup') {
        // The click follows this pointerup in the same task; let it pass after.
        draggedJustNow = true;
        setTimeout(() => {
          draggedJustNow = false;
        }, 0);
      }
    };
    tab.addEventListener('pointermove', move);
    tab.addEventListener('pointerup', end);
    tab.addEventListener('pointercancel', end);
  });

  tab.addEventListener('click', () => {
    if (draggedJustNow) return;
    open();
  });

  tab.addEventListener('keydown', (event) => {
    const step = event.key === 'ArrowUp' ? -KEY_STEP : event.key === 'ArrowDown' ? KEY_STEP : 0;
    if (step === 0) return;
    event.preventDefault();
    place(position + step);
    writeStoredPosition(position);
  });

  /** @param {number} waiting */
  const paint = (waiting) => {
    if (badge) {
      badge.hidden = waiting === 0;
      badge.textContent = waiting === 0 ? '' : String(waiting);
    }
    if (waiting === 0) {
      tab.dataset.tipDetail = OPEN_DETAIL;
      tab.removeAttribute('aria-description');
      return;
    }
    tab.dataset.tipDetail = `${waiting} waiting · ${OPEN_DETAIL}`;
    tab.setAttribute(
      'aria-description',
      `${waiting} ${waiting === 1 ? 'card waits' : 'cards wait'} on you`
    );
  };
  onChat('attention', (detail) => {
    paint(Number.isFinite(detail?.waiting) ? Math.max(0, detail.waiting) : 0);
  });
  paint(0);
  return tab;
}

/**
 * Show where a closed Agent pane went: an outline of the pane, from `from` (its
 * box just before the close), shrinks into the edge tab and is removed. Call it
 * after the close, when the tab is drawn. Nothing moves for a viewer who asked
 * for no motion, without a box to start from, or while the tab is not drawn.
 * @param {DOMRect | null} from
 */
export function minimizeIntoEdgeTab(from) {
  const tab = tabEl;
  if (!tab || !from || from.width === 0 || from.height === 0) return;
  if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return;
  const to = tab.getBoundingClientRect();
  if (to.width === 0) return;
  const ghost = document.createElement('div');
  ghost.className = 'agent-edge-tab-ghost';
  ghost.setAttribute('aria-hidden', 'true');
  Object.assign(ghost.style, {
    left: `${from.left}px`,
    top: `${from.top}px`,
    width: `${from.width}px`,
    height: `${from.height}px`,
  });
  document.body.appendChild(ghost);
  const shrunk =
    `translate(${to.left - from.left}px, ${to.top - from.top}px) ` +
    `scale(${to.width / from.width}, ${to.height / from.height})`;
  const animation = ghost.animate?.(
    [
      { transform: 'none', opacity: 1 },
      { transform: shrunk, opacity: 0.2 },
    ],
    { duration: MINIMIZE_MS, easing: 'ease-in' }
  );
  if (!animation) {
    ghost.remove();
    return;
  }
  animation.onfinish = () => ghost.remove();
  animation.oncancel = () => ghost.remove();
}
