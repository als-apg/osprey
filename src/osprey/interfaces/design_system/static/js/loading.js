// @ts-check
/*
 * OSPREY Design System — the loading bar and the loading state.
 *
 * One look for "this is loading", wherever it shows: a 2 px bar that sweeps
 * while the length of the wait is unknown and fills once it is known, and a
 * centred block of the mark, one line of text, an optional bar and an optional
 * second line. The visual half is `.osprey-loading-bar` and `.osprey-loading`
 * in primitives.css. A page that must show the state before any module has
 * arrived writes the same markup by hand (the web terminal's start-up screen).
 *
 * @module loading
 */

const SVG_NS = 'http://www.w3.org/2000/svg';

/**
 * The OSPREY mark at rest on its 16x8 grid, one run of filled cells per
 * subpath (the mark whose master is design-system/img/osprey-mark.svg).
 */
export const LOADING_MARK_PATH =
  'M0 0h2v1h-2zM14 0h2v1h-2zM1 1h3v1h-3zM12 1h3v1h-3zM2 2h4v1h-4zM10 2h4v1h-4zM3 3h4v1h-4zM9 3h4v1h-4zM4 4h8v1h-8zM6 5h4v1h-4zM7 6h2v1h-2zM6 7h1v1h-1zM9 7h1v1h-1z';

/**
 * @typedef {object} LoadingBarOptions
 * @property {string} [label] the accessible name, for a bar that stands
 *   alone; a bar with no label is decoration beside text that says the same
 * @property {boolean} [edge] the bar along the top edge of what is loading:
 *   full width, no track
 */

/**
 * Build a loading bar. It sweeps until {@link setLoadingProgress} gives it a
 * value.
 * @param {LoadingBarOptions} [options]
 * @returns {HTMLElement} the `.osprey-loading-bar`
 */
export function loadingBar({ label, edge = false } = {}) {
  const bar = document.createElement('div');
  bar.className = edge ? 'osprey-loading-bar osprey-loading-bar--edge' : 'osprey-loading-bar';
  if (label) {
    bar.setAttribute('role', 'progressbar');
    bar.setAttribute('aria-label', label);
    bar.setAttribute('aria-valuemin', '0');
    bar.setAttribute('aria-valuemax', '100');
  } else {
    bar.setAttribute('aria-hidden', 'true');
  }
  return bar;
}

/**
 * Make a bar a filling one and set how far it is, or (`null`) return it to
 * the sweep.
 * @param {HTMLElement} bar a `.osprey-loading-bar`
 * @param {number | null} fraction 0 to 1; a value outside is clamped
 * @returns {void}
 */
export function setLoadingProgress(bar, fraction) {
  if (fraction === null) {
    bar.removeAttribute('data-progress');
    bar.removeAttribute('aria-valuenow');
    bar.style.removeProperty('--osprey-loading-progress');
    return;
  }
  const shown = Math.max(0, Math.min(fraction, 1));
  bar.style.setProperty('--osprey-loading-progress', shown.toFixed(3));
  bar.setAttribute('data-progress', '');
  if (bar.getAttribute('role') === 'progressbar') {
    bar.setAttribute('aria-valuenow', String(Math.round(shown * 100)));
  }
}

/**
 * @typedef {object} LoadingStateOptions
 * @property {string} [text] the one line under the mark
 * @property {boolean} [bar] a sweep bar under the text (default true)
 * @property {boolean} [compact] the size for a tile or a pane
 */

/**
 * Build the centred loading state: the mark, one line of text and a bar. The
 * caller places it and owns its live region; the text is the first
 * `.osprey-loading-text` in it.
 * @param {LoadingStateOptions} [options]
 * @returns {HTMLElement} the `.osprey-loading` root
 */
export function loadingState({ text = '', bar = true, compact = false } = {}) {
  const root = document.createElement('div');
  root.className = compact ? 'osprey-loading osprey-loading--compact' : 'osprey-loading';

  const mark = document.createElementNS(SVG_NS, 'svg');
  mark.setAttribute('class', 'osprey-loading-mark');
  mark.setAttribute('viewBox', '0 0 16 8');
  mark.setAttribute('shape-rendering', 'crispEdges');
  mark.setAttribute('aria-hidden', 'true');
  mark.setAttribute('focusable', 'false');
  const path = document.createElementNS(SVG_NS, 'path');
  path.setAttribute('fill', 'currentColor');
  path.setAttribute('d', LOADING_MARK_PATH);
  mark.append(path);

  const line = document.createElement('p');
  line.className = 'osprey-loading-text';
  line.textContent = text;

  root.append(mark, line);
  if (bar) root.append(loadingBar());
  return root;
}
