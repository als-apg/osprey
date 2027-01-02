/**
 * Scroll positions across a dock rebuild.
 *
 * Applying a layout rebuilds every tile (dock-apply.js): each pane's subtree is
 * detached and attached again, and a scroll container attached again starts at
 * the top. The layout holder runs the rebuild through {@link keepingScroll},
 * so a rebuild does not change what a pane shows.
 */

/**
 * @typedef {Object} SavedScroll
 * @property {Element} element
 * @property {number} top
 * @property {number} left
 * @property {boolean} atEnd  scrolled to its end, where a pane follows new output
 */

/**
 * Every scrolled element in the dock, with where it is scrolled to.
 * @param {any} api  the dockview api
 * @returns {SavedScroll[]}
 */
function saveScroll(api) {
  /** @type {SavedScroll[]} */
  const saved = [];
  for (const group of api.groups ?? []) {
    for (const element of group.element?.querySelectorAll?.('*') ?? []) {
      const { scrollTop: top, scrollLeft: left } = element;
      if (top === 0 && left === 0) continue;
      const atEnd = element.scrollHeight - top - element.clientHeight < 1;
      saved.push({ element, top, left, atEnd });
    }
  }
  return saved;
}

/**
 * Scroll each saved element back. One that was at its end goes to its end
 * again, which a rebuild that resized the pane has moved.
 * @param {SavedScroll[]} saved
 */
function restoreScroll(saved) {
  for (const { element, top, left, atEnd } of saved) {
    if (!element.isConnected) continue;
    const to = atEnd ? element.scrollHeight - element.clientHeight : top;
    if (element.scrollTop !== to) element.scrollTop = to;
    if (element.scrollLeft !== left) element.scrollLeft = left;
  }
}

/**
 * Run a rebuild of the dock, and leave every pane scrolled where it was.
 * @param {any} api  the dockview api
 * @param {() => void} rebuild
 */
export function keepingScroll(api, rebuild) {
  const saved = saveScroll(api);
  rebuild();
  restoreScroll(saved);
}
