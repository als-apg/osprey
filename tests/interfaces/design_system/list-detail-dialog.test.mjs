/**
 * Unit tests for the list/detail dialog shell
 * (design_system/static/js/list-detail-dialog.js).
 *
 * happy-dom environment (configured globally in vitest.config.js):
 *   npx vitest run tests/interfaces/design_system/list-detail-dialog.test.mjs
 *
 * happy-dom has no layout engine, so `offsetParent` is null for every element
 * and the focus trap would see nothing focusable; the Tab test defines one on
 * the dialog's buttons, as focus-trap.test.mjs does.
 */

import { test, expect, describe, afterEach, vi } from 'vitest';

import { openListDetailDialog } from '../../../src/osprey/interfaces/design_system/static/js/list-detail-dialog.js';
import { qs } from '../_support/dom.mjs';

const ITEMS = [
  { id: 'a', title: 'Alpha', icon: 'message', time: '09:12', meta: 'first', unread: true },
  { id: 'b', title: 'Beta', time: '10:40' },
  { id: 'c', title: 'Gamma', meta: 'third' },
];

/** @type {Array<{close: () => boolean}>} */
let opened = [];

/**
 * Open a dialog with a detail that writes the id into its parts.
 *
 * @param {object} [extra] options merged over the defaults
 */
function open(extra = {}) {
  const renderDetail = vi.fn((id, { head, body, foot }) => {
    head.textContent = `head ${id}`;
    body.textContent = `body ${id}`;
    const button = document.createElement('button');
    button.textContent = 'Apply';
    foot.append(button);
  });
  const api = openListDetailDialog({
    title: 'Things',
    subtitle: 'two waiting',
    renderDetail,
    ...extra,
  });
  opened.push(api);
  return { api, renderDetail };
}

/** @param {ReturnType<typeof openListDetailDialog>} api */
function rows(api) {
  return /** @type {HTMLElement[]} */ (Array.from(api.dialog.querySelectorAll('[role="option"]')));
}

/** @param {string} key @param {object} [init] */
function key(key, init = {}) {
  return new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...init });
}

afterEach(() => {
  for (const api of opened) api.close();
  opened = [];
  document.body.replaceChildren();
});

describe('frame', () => {
  test('mounts a modal dialog on a scrim with a labelled title and the master-detail parts', () => {
    const { api } = open();
    expect(api.root.classList.contains('osprey-dialog-scrim')).toBe(true);
    expect(api.root.parentElement).toBe(document.body);
    const dialog = api.dialog;
    expect(dialog.classList.contains('osprey-list-detail')).toBe(true);
    expect(dialog.getAttribute('role')).toBe('dialog');
    expect(dialog.getAttribute('aria-modal')).toBe('true');
    const title = qs(dialog, '.osprey-list-detail-title');
    expect(title.textContent).toBe('Things');
    expect(dialog.getAttribute('aria-labelledby')).toBe(title.id);
    expect(qs(dialog, '.osprey-list-detail-sub').textContent).toBe('two waiting');
    for (const part of [
      '.osprey-detail',
      '.osprey-detail-head',
      '.osprey-detail-body',
      '.osprey-detail-foot',
    ]) {
      expect(dialog.querySelector(part)).not.toBeNull();
    }
    expect(qs(dialog, '.osprey-list-detail-rows').getAttribute('role')).toBe('listbox');
  });

  test('the caller fills the head actions and a list head', () => {
    const { api } = open({
      renderActions: (/** @type {HTMLElement} */ host) => {
        const b = document.createElement('button');
        b.textContent = 'New';
        host.append(b);
      },
      renderListHead: (/** @type {HTMLElement} */ host) => {
        host.textContent = 'filters';
      },
    });
    expect(qs(api.dialog, '.osprey-list-detail-actions').textContent).toBe('New');
    const listHead = qs(api.dialog, '.osprey-list-detail-list > .osprey-panel-sidebar-head');
    expect(listHead.textContent).toBe('filters');
    api.setSubtitle('none waiting');
    expect(qs(api.dialog, '.osprey-list-detail-sub').textContent).toBe('none waiting');
  });
});

describe('list', () => {
  test('rows carry title, icon, time, meta and the unread mark', () => {
    const { api } = open();
    api.setItems(ITEMS);
    const [a, b] = rows(api);
    expect(a.classList.contains('osprey-list-row')).toBe(true);
    expect(qs(a, '.osprey-list-line .osprey-list-title').textContent).toBe('Alpha');
    expect(a.querySelector('svg.osprey-ic')).not.toBeNull();
    expect(qs(a, 'time').textContent).toBe('09:12');
    expect(qs(a, '.osprey-list-meta').textContent).toBe('first');
    expect(a.classList.contains('unread')).toBe(true);
    expect(b.classList.contains('unread')).toBe(false);
    expect(b.querySelector('.osprey-list-meta')).toBeNull();
    api.setUnread('a', false);
    api.setUnread('b', true);
    expect(a.classList.contains('unread')).toBe(false);
    expect(b.classList.contains('unread')).toBe(true);
  });

  test('a row text is text, never markup', () => {
    const { api } = open();
    api.setItems([{ id: 'x', title: '<img src=x onerror=alert(1)>' }]);
    expect(rows(api)[0].querySelector('img')).toBeNull();
  });

  test('groups draw a list head each, and the empty line of an empty group', () => {
    const { api } = open();
    api.setItems([
      { label: 'Waiting', items: [ITEMS[0]] },
      { label: 'Answered', items: [], empty: 'None.' },
    ]);
    const heads = Array.from(api.dialog.querySelectorAll('.osprey-list-head')).map(
      (h) => h.textContent
    );
    expect(heads).toEqual(['Waiting', 'Answered']);
    expect(qs(api.dialog, '.osprey-list-detail-rows > .osprey-list-meta').textContent).toBe(
      'None.'
    );
    expect(rows(api)).toHaveLength(1);
  });

  test('a list with no rows shows the empty state', () => {
    const { api } = open({ emptyList: { icon: 'message', message: 'No requests.' } });
    api.setItems([{ label: 'Waiting', items: [] }]);
    const state = qs(api.dialog, '.osprey-list-detail-rows > .osprey-state');
    expect(state.textContent).toContain('No requests.');
    expect(rows(api)).toHaveLength(0);
  });
});

describe('states', () => {
  test('the list starts loading, and setItems replaces the loading state', () => {
    const { api } = open();
    const rowsHost = qs(api.dialog, '.osprey-list-detail-rows');
    expect(rowsHost.querySelector('.osprey-state .osprey-loading-bar')).not.toBeNull();
    api.setItems(ITEMS);
    expect(rowsHost.querySelector('.osprey-state')).toBeNull();
  });

  test('an error state in the list keeps its action', () => {
    const { api } = open();
    const retry = vi.fn();
    api.setItems(ITEMS);
    api.setListState({
      icon: 'triangle-alert',
      message: 'Could not load.',
      action: { label: 'Retry', onClick: retry },
    });
    expect(rows(api)).toHaveLength(0);
    const button = qs(api.dialog, '.osprey-list-detail-rows .osprey-state button');
    button.click();
    expect(retry).toHaveBeenCalledOnce();
  });

  test('with nothing selected the detail shows its empty state and hides head and foot', () => {
    const { api } = open({ emptyDetail: { icon: 'message', message: 'Select a request.' } });
    expect(qs(api.dialog, '.osprey-detail-body').textContent).toContain('Select a request.');
    expect(qs(api.dialog, '.osprey-detail-head').hidden).toBe(true);
    expect(qs(api.dialog, '.osprey-detail-foot').hidden).toBe(true);
  });

  test('renderNone replaces the default empty detail', () => {
    const { api } = open({
      renderNone: (/** @type {{ body: HTMLElement }} */ { body }) => {
        body.textContent = 'pick one';
      },
    });
    expect(qs(api.dialog, '.osprey-detail-body').textContent).toBe('pick one');
  });

  test('a detail state replaces the detail and clears head and foot', () => {
    const { api } = open();
    api.setItems(ITEMS);
    api.select('a');
    api.setDetailState({ loading: true, message: 'Loading request' });
    expect(qs(api.dialog, '.osprey-detail-body .osprey-state').textContent).toContain(
      'Loading request'
    );
    expect(qs(api.dialog, '.osprey-detail-head').hidden).toBe(true);
    expect(qs(api.dialog, '.osprey-detail-foot').hidden).toBe(true);
    api.refresh();
    expect(qs(api.dialog, '.osprey-detail-body').textContent).toBe('body a');
  });
});

describe('selection', () => {
  test('a click selects the row and fills the detail through the callback', () => {
    const onSelect = vi.fn();
    const { api, renderDetail } = open({ onSelect });
    api.setItems(ITEMS);
    rows(api)[1].click();
    expect(api.selected()).toBe('b');
    expect(rows(api).map((r) => r.getAttribute('aria-selected'))).toEqual([
      'false',
      'true',
      'false',
    ]);
    expect(renderDetail).toHaveBeenLastCalledWith(
      'b',
      expect.objectContaining({ head: expect.anything() }),
      api
    );
    expect(qs(api.dialog, '.osprey-detail-head').textContent).toBe('head b');
    expect(qs(api.dialog, '.osprey-detail-head').hidden).toBe(false);
    expect(onSelect).toHaveBeenLastCalledWith('b', api);
  });

  test('selecting the selected row again does not redraw', () => {
    const { api, renderDetail } = open();
    api.setItems(ITEMS);
    api.select('a');
    api.select('a');
    expect(renderDetail).toHaveBeenCalledTimes(1);
  });

  test('an unknown id selects nothing', () => {
    const { api } = open();
    api.setItems(ITEMS);
    api.select('a');
    api.select('zzz');
    expect(api.selected()).toBeNull();
  });

  test('the selection survives setItems while its row is there, and clears when it is gone', () => {
    const onSelect = vi.fn();
    const { api } = open({ onSelect });
    api.setItems(ITEMS);
    api.select('b');
    api.setItems([...ITEMS].reverse());
    expect(api.selected()).toBe('b');
    expect(qs(api.dialog, '[data-id="b"]').getAttribute('aria-selected')).toBe('true');
    api.setItems([ITEMS[0]]);
    expect(api.selected()).toBeNull();
    expect(onSelect).toHaveBeenLastCalledWith(null, api);
    expect(qs(api.dialog, '.osprey-detail-body .osprey-state')).toBeTruthy();
  });

  test('only the selected row (or the first) is in the tab order', () => {
    const { api } = open();
    api.setItems(ITEMS);
    expect(rows(api).map((r) => r.tabIndex)).toEqual([0, -1, -1]);
    api.select('c');
    expect(rows(api).map((r) => r.tabIndex)).toEqual([-1, -1, 0]);
  });
});

describe('keyboard movement', () => {
  test('ArrowDown, ArrowUp, Home and End move focus and selection, stopping at the ends', () => {
    const { api } = open();
    api.setItems(ITEMS);
    const list = rows(api);
    list[0].focus();
    list[0].dispatchEvent(key('ArrowDown'));
    expect(api.selected()).toBe('b');
    expect(document.activeElement).toBe(list[1]);
    document.activeElement?.dispatchEvent(key('End'));
    expect(api.selected()).toBe('c');
    document.activeElement?.dispatchEvent(key('ArrowDown'));
    expect(api.selected()).toBe('c');
    document.activeElement?.dispatchEvent(key('Home'));
    expect(api.selected()).toBe('a');
    expect(document.activeElement).toBe(list[0]);
    document.activeElement?.dispatchEvent(key('ArrowUp'));
    expect(api.selected()).toBe('a');
  });

  test('a key the list does not use is left alone', () => {
    const { api } = open();
    api.setItems(ITEMS);
    const event = key('x');
    rows(api)[0].dispatchEvent(event);
    expect(event.defaultPrevented).toBe(false);
    expect(api.selected()).toBeNull();
  });

  test('Tab wraps inside the dialog (the shared focus trap)', () => {
    const { api } = open();
    api.setItems(ITEMS);
    for (const node of Array.from(api.dialog.querySelectorAll('*'))) {
      Object.defineProperty(node, 'offsetParent', { value: document.body, configurable: true });
    }
    const close = qs(api.dialog, '[data-list-detail-close]');
    const last = rows(api)[0]; // the one tabbable row; nothing after it in the foot yet
    last.focus();
    const event = key('Tab');
    last.dispatchEvent(event);
    expect(event.defaultPrevented).toBe(true);
    expect(document.activeElement).toBe(close);
  });
});

describe('pending line', () => {
  test("sits first in the foot, before the caller's buttons, and clears on a new selection", () => {
    const { api } = open();
    api.setItems(ITEMS);
    api.select('a');
    api.setPending('2 pending');
    const foot = qs(api.dialog, '.osprey-detail-foot');
    expect(foot.firstElementChild?.classList.contains('osprey-pending-line')).toBe(true);
    expect(foot.firstElementChild?.textContent).toBe('2 pending');
    expect(foot.querySelectorAll('.osprey-pending-line')).toHaveLength(1);
    api.refresh();
    expect(qs(foot, '.osprey-pending-line').textContent).toBe('2 pending');
    api.setPending(null);
    expect(foot.querySelector('.osprey-pending-line')).toBeNull();
    api.setPending('1 pending');
    api.select('b');
    expect(foot.querySelector('.osprey-pending-line')).toBeNull();
  });

  test('alone, it keeps the foot visible', () => {
    const { api } = open();
    api.setPending('1 pending');
    expect(qs(api.dialog, '.osprey-detail-foot').hidden).toBe(false);
  });
});

describe('closing and focus', () => {
  /** @returns {HTMLButtonElement} */
  function opener() {
    const button = document.createElement('button');
    button.textContent = 'Requests';
    document.body.append(button);
    button.focus();
    return button;
  }

  test('focus moves into the dialog on open and onto the first row once the list arrives', () => {
    opener();
    const { api } = open();
    expect(document.activeElement).toBe(api.dialog);
    api.setItems(ITEMS);
    expect(document.activeElement).toBe(rows(api)[0]);
  });

  test('Escape closes on the capture phase, before a bubble-phase listener sees it', () => {
    const button = opener();
    const onClose = vi.fn();
    const { api } = open({ onClose });
    const bubble = vi.fn();
    document.addEventListener('keydown', bubble);
    try {
      api.dialog.dispatchEvent(key('Escape'));
    } finally {
      document.removeEventListener('keydown', bubble);
    }
    expect(bubble).not.toHaveBeenCalled();
    expect(api.isOpen()).toBe(false);
    expect(api.root.isConnected).toBe(false);
    expect(onClose).toHaveBeenCalledOnce();
    expect(document.activeElement).toBe(button);
  });

  test('the Close button and a press on the scrim close; a press in the frame does not', () => {
    const button = opener();
    const first = open();
    first.api.dialog.dispatchEvent(new MouseEvent('mousedown', { bubbles: true }));
    expect(first.api.isOpen()).toBe(true);
    first.api.root.dispatchEvent(new MouseEvent('mousedown', { bubbles: true }));
    expect(first.api.isOpen()).toBe(false);
    expect(document.activeElement).toBe(button);

    const second = open();
    qs(second.api.dialog, '[data-list-detail-close]').click();
    expect(second.api.isOpen()).toBe(false);
    expect(document.activeElement).toBe(button);
  });

  test('focus goes to an explicit opener, and nowhere when the opener has left the page', () => {
    opener();
    const other = document.createElement('button');
    document.body.append(other);
    const { api } = open({ opener: other });
    api.close();
    expect(document.activeElement).toBe(other);

    const gone = opener();
    const again = open();
    gone.remove();
    again.api.close();
    expect(document.activeElement).not.toBe(gone);
  });

  test('beforeClose returning false keeps the dialog open', () => {
    let allow = false;
    const { api } = open({ beforeClose: () => allow });
    api.dialog.dispatchEvent(key('Escape'));
    expect(api.isOpen()).toBe(true);
    expect(api.close()).toBe(false);
    allow = true;
    expect(api.close()).toBe(true);
    expect(api.isOpen()).toBe(false);
  });

  test('after close, Escape is no longer taken from the page', () => {
    const { api } = open();
    api.close();
    const event = key('Escape');
    document.body.dispatchEvent(event);
    expect(event.defaultPrevented).toBe(false);
  });
});
