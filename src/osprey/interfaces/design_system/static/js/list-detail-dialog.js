// @ts-check
/*
 * OSPREY Design System — the list/detail dialog shell.
 *
 * One modal frame for every "pick an item on the left, read it on the right"
 * dialog: a head (title, a second line, the caller's actions and Close), a
 * list pane of selectable rows with an unread mark, and a detail pane with a
 * head, a scrolling body and a foot whose pending line counts unapplied
 * edits. The shell owns the frame, selection, keyboard movement, the
 * loading / empty / error states (through `panel-state.js`), the focus trap
 * (`focus-trap.js`), a capture-phase Escape and focus returned to the opener.
 * It knows nothing about what the items are: the caller hands it rows and
 * fills the detail from callbacks. The visual half is `.osprey-list-detail`
 * and the master-detail classes in primitives.css (DESIGN.md §13).
 *
 * @module list-detail-dialog
 */

import { installFocusTrap, removeFocusTrap } from './focus-trap.js';
import { icon as buildIcon } from './icons.js';
import { renderState } from './panel-state.js';

/**
 * @typedef {object} ListDetailItem
 * @property {string} id unique within the dialog
 * @property {string} title the row's first line
 * @property {string} [icon] an `icons.js` name before the title
 * @property {string} [time] short text at the end of the first line
 * @property {string | Node} [meta] the row's second line
 * @property {boolean} [unread] draws the unread mark
 */

/**
 * @typedef {object} ListDetailGroup
 * @property {string} label the group's list head
 * @property {ListDetailItem[]} items
 * @property {string} [empty] the line shown when `items` is empty
 */

/**
 * @typedef {object} ListDetailParts
 * @property {HTMLElement} head the `.osprey-detail-head`
 * @property {HTMLElement} body the `.osprey-detail-body`
 * @property {HTMLElement} foot the `.osprey-detail-foot`
 */

/**
 * @typedef {import('./panel-state.js').PanelState} PaneState
 */

/**
 * @typedef {object} ListDetailDialog
 * @property {HTMLElement} root the `.osprey-dialog-scrim`
 * @property {HTMLElement} dialog the `.osprey-list-detail` frame
 * @property {(items: Array<ListDetailItem | ListDetailGroup>) => void} setItems
 *   draw the rows (flat items, or groups under a list head); an empty list
 *   shows the `emptyList` state. The selection is kept when its row is still there.
 * @property {(state: PaneState) => void} setListState a loading or error state in the list pane
 * @property {(id: string | null) => void} select select a row (or none) and fill the detail
 * @property {() => string | null} selected the selected row's id
 * @property {(id: string, unread: boolean) => void} setUnread set or clear one row's unread mark
 * @property {(state: PaneState) => void} setDetailState a loading or error state in the detail pane
 * @property {(text: string | null) => void} setPending the pending line in the detail foot; empty removes it
 * @property {(text: string) => void} setSubtitle replace the head's second line
 * @property {() => void} refresh fill the detail of the selected row again
 * @property {() => boolean} close close the dialog; false when `beforeClose` kept it open
 * @property {() => boolean} isOpen
 */

/**
 * @typedef {object} ListDetailOptions
 * @property {string} title the dialog's heading
 * @property {string} [subtitle] a second line beside the heading
 * @property {string} [listLabel] the list's accessible name (default: the title)
 * @property {HTMLElement | null} [opener] where focus returns on close
 *   (default: what had focus when the dialog opened)
 * @property {(host: HTMLElement, api: ListDetailDialog) => void} [renderActions]
 *   fill the head's actions, before Close
 * @property {(host: HTMLElement, api: ListDetailDialog) => void} [renderListHead]
 *   fill a head above the rows (filters); omitted, the list has no head
 * @property {(id: string, parts: ListDetailParts, api: ListDetailDialog) => void} renderDetail
 *   fill the detail of the selected row
 * @property {(parts: ListDetailParts, api: ListDetailDialog) => void} [renderNone]
 *   fill the detail while no row is selected (default: the `emptyDetail` state)
 * @property {PaneState} [emptyList] the state of a list with no rows
 * @property {PaneState} [emptyDetail] the state of the detail while no row is selected
 * @property {(id: string | null, api: ListDetailDialog) => void} [onSelect] after a selection changes
 * @property {(api: ListDetailDialog) => boolean} [beforeClose] return false to keep the dialog open
 * @property {() => void} [onClose] after the dialog closed
 */

const DEFAULT_EMPTY_LIST = { icon: 'list-tree', message: 'Nothing here yet.' };
const DEFAULT_EMPTY_DETAIL = { icon: 'list-tree', message: 'Select an item to read it.' };

let _serial = 0;

/**
 * Open a list/detail dialog on `document.body`.
 *
 * @param {ListDetailOptions} options
 * @returns {ListDetailDialog}
 */
export function openListDetailDialog(options) {
  const opener =
    options.opener !== undefined
      ? options.opener
      : document.activeElement instanceof HTMLElement
        ? document.activeElement
        : null;
  const titleId = `osprey-list-detail-title-${++_serial}`;

  const root = div('osprey-dialog-scrim');
  const dialog = div('osprey-list-detail');
  dialog.setAttribute('role', 'dialog');
  dialog.setAttribute('aria-modal', 'true');
  dialog.setAttribute('aria-labelledby', titleId);
  dialog.tabIndex = -1;

  const top = div('osprey-list-detail-head');
  const title = document.createElement('h2');
  title.className = 'osprey-list-detail-title';
  title.id = titleId;
  title.textContent = options.title;
  const subtitle = div('osprey-list-detail-sub');
  subtitle.textContent = options.subtitle ?? '';
  const actions = div('osprey-list-detail-actions');
  const closeButton = document.createElement('button');
  closeButton.type = 'button';
  closeButton.className = 'osprey-btn sm';
  closeButton.textContent = 'Close';
  closeButton.dataset.listDetailClose = '';
  top.append(title, subtitle, actions, closeButton);

  const bodyEl = div('osprey-list-detail-body');
  const listPane = div('osprey-list-detail-list');
  const rows = div('osprey-list-detail-rows');
  rows.setAttribute('role', 'listbox');
  rows.setAttribute('aria-label', options.listLabel ?? options.title);
  const detail = document.createElement('section');
  detail.className = 'osprey-detail';
  const head = div('osprey-detail-head');
  const body = div('osprey-detail-body');
  const foot = div('osprey-detail-foot');
  detail.append(head, body, foot);
  bodyEl.append(listPane, detail);
  dialog.append(top, bodyEl);
  root.append(dialog);

  /** @type {ListDetailParts} */
  const parts = { head, body, foot };
  /** @type {string | null} */
  let current = null;
  let pending = '';
  let open = true;

  /** @type {ListDetailDialog} */
  const api = {
    root,
    dialog,
    setItems,
    setListState,
    select,
    selected: () => current,
    setUnread,
    setDetailState,
    setPending,
    setSubtitle: (text) => {
      subtitle.textContent = text;
    },
    refresh: () => fillDetail(),
    close,
    isOpen: () => open,
  };

  // ---- list ----

  /** @param {Array<ListDetailItem | ListDetailGroup>} entries */
  function setItems(entries) {
    rows.replaceChildren();
    for (const entry of entries) {
      if ('items' in entry) {
        const label = div('osprey-list-head');
        label.textContent = entry.label;
        label.setAttribute('role', 'presentation');
        rows.append(label);
        if (entry.items.length === 0 && entry.empty) {
          const none = div('osprey-list-meta');
          none.textContent = entry.empty;
          none.setAttribute('role', 'presentation');
          rows.append(none);
        }
        for (const item of entry.items) rows.append(buildRow(item));
      } else {
        rows.append(buildRow(entry));
      }
    }
    if (rowEls().length === 0) {
      rows.replaceChildren();
      renderState(rows, options.emptyList ?? DEFAULT_EMPTY_LIST);
    }
    markSelection();
    if (current !== null && !rowFor(current)) {
      current = null;
      pending = '';
      fillDetail();
      options.onSelect?.(null, api);
    }
    // Focus parked on the frame while the list loaded moves to the list.
    if (document.activeElement === dialog)
      /** @type {HTMLElement | null} */ (rows.querySelector('[tabindex="0"]'))?.focus();
  }

  /** @param {ListDetailItem} item */
  function buildRow(item) {
    // A div, not a button: the list is one tab stop (roving tabindex), and
    // the focus trap counts every enabled button as focusable, so button rows
    // at tabindex -1 would hide the real last tab stop from it.
    const row = document.createElement('div');
    row.className = 'osprey-list-row multiline';
    if (item.unread) row.classList.add('unread');
    row.setAttribute('role', 'option');
    row.dataset.id = item.id;
    row.tabIndex = -1;

    const line = div('osprey-list-line');
    if (item.icon) line.append(buildIcon(item.icon));
    const name = document.createElement('span');
    name.className = 'osprey-list-title';
    name.textContent = item.title;
    line.append(name);
    if (item.time) {
      const time = document.createElement('time');
      time.textContent = item.time;
      line.append(time);
    }
    row.append(line);
    if (item.meta !== undefined && item.meta !== '') {
      const meta = div('osprey-list-meta');
      if (typeof item.meta === 'string') meta.textContent = item.meta;
      else meta.append(item.meta);
      row.append(meta);
    }
    return row;
  }

  /** @param {PaneState} state */
  function setListState(state) {
    rows.replaceChildren();
    renderState(rows, state);
  }

  /** @returns {HTMLElement[]} */
  function rowEls() {
    return /** @type {HTMLElement[]} */ (Array.from(rows.querySelectorAll('[role="option"]')));
  }

  /** @param {string} id */
  function rowFor(id) {
    return rowEls().find((row) => row.dataset.id === id) ?? null;
  }

  function markSelection() {
    const all = rowEls();
    for (const row of all) {
      const on = row.dataset.id === current;
      row.setAttribute('aria-selected', String(on));
      row.tabIndex = on ? 0 : -1;
    }
    if (all.length > 0 && !all.some((row) => row.tabIndex === 0)) all[0].tabIndex = 0;
  }

  /** @param {string} id @param {boolean} unread */
  function setUnread(id, unread) {
    rowFor(id)?.classList.toggle('unread', unread);
  }

  // ---- selection ----

  /** @param {string | null} id */
  function select(id) {
    const next = id !== null && rowFor(id) ? id : null;
    if (next === current) return;
    current = next;
    pending = '';
    markSelection();
    fillDetail();
    options.onSelect?.(current, api);
  }

  function fillDetail() {
    head.replaceChildren();
    body.replaceChildren();
    foot.replaceChildren();
    if (current === null) {
      if (options.renderNone) options.renderNone(parts, api);
      else renderState(body, options.emptyDetail ?? DEFAULT_EMPTY_DETAIL);
    } else {
      options.renderDetail(current, parts, api);
    }
    placePending();
  }

  /** @param {PaneState} state */
  function setDetailState(state) {
    head.replaceChildren();
    foot.replaceChildren();
    renderState(body, state);
    placePending();
  }

  /** @param {string | null} text */
  function setPending(text) {
    pending = text ?? '';
    placePending();
  }

  // The pending line is the foot's first child, before the caller's buttons.
  function placePending() {
    foot.querySelector(':scope > .osprey-pending-line')?.remove();
    if (pending) {
      const line = document.createElement('span');
      line.className = 'osprey-pending-line';
      line.setAttribute('role', 'status');
      line.textContent = pending;
      foot.prepend(line);
    }
    head.hidden = !head.hasChildNodes();
    foot.hidden = !foot.hasChildNodes();
  }

  // ---- keyboard, pointer, close ----

  /** @param {KeyboardEvent} event */
  function onRowsKeydown(event) {
    const all = rowEls();
    if (all.length === 0) return;
    const at = all.findIndex((row) => row === document.activeElement);
    let to = -1;
    if (event.key === 'ArrowDown') to = at < 0 ? 0 : Math.min(at + 1, all.length - 1);
    else if (event.key === 'ArrowUp') to = at < 0 ? 0 : Math.max(at - 1, 0);
    else if (event.key === 'Home') to = 0;
    else if (event.key === 'End') to = all.length - 1;
    else return;
    event.preventDefault();
    const row = all[to];
    select(row.dataset.id ?? null);
    row.focus();
  }

  /** @param {MouseEvent} event */
  function onRowsClick(event) {
    const row = /** @type {HTMLElement | null} */ (
      /** @type {Element} */ (event.target).closest('[role="option"]')
    );
    if (!row || !rows.contains(row)) return;
    select(row.dataset.id ?? null);
    row.focus();
  }

  /** @param {KeyboardEvent} event */
  function onEscape(event) {
    if (!open || event.key !== 'Escape' || event.defaultPrevented) return;
    event.preventDefault();
    event.stopPropagation();
    close();
  }

  /** @param {MouseEvent} event */
  function onScrimPress(event) {
    if (event.target === root) close();
  }

  function close() {
    if (!open) return true;
    if (options.beforeClose && options.beforeClose(api) === false) return false;
    open = false;
    document.removeEventListener('keydown', onEscape, true);
    removeFocusTrap(dialog);
    root.remove();
    if (opener && document.contains(opener)) opener.focus();
    options.onClose?.();
    return true;
  }

  rows.addEventListener('keydown', onRowsKeydown);
  rows.addEventListener('click', onRowsClick);
  closeButton.addEventListener('click', () => close());
  root.addEventListener('mousedown', onScrimPress);
  document.addEventListener('keydown', onEscape, true);

  if (options.renderListHead) {
    const listHead = div('osprey-panel-sidebar-head');
    options.renderListHead(listHead, api);
    listPane.append(listHead);
  }
  listPane.append(rows);
  options.renderActions?.(actions, api);
  setListState({ loading: true, message: 'Loading' });
  fillDetail();

  document.body.append(root);
  installFocusTrap(dialog);
  // Focus starts on the list (its selected or first row); while the list
  // loads it waits on the frame, and `setItems` moves it to the first row.
  const start = rows.querySelector('[tabindex="0"]');
  if (start instanceof HTMLElement) start.focus();
  else dialog.focus();

  return api;
}

/** @param {string} className */
function div(className) {
  const node = document.createElement('div');
  node.className = className;
  return node;
}
