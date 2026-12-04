/**
 * The Requests count in the chat's attention signal (chat-attention.js):
 *
 *   npx vitest run tests/interfaces/web_terminal/requests-attention.test.mjs
 *
 * The tab title carries one number, the chat's waiting cards plus the
 * Requests count; the sidebar's Agent row keeps the chat-only count. A rise
 * in the Requests count sends one desktop notification while the page is
 * hidden, named by the newest item's kind and cause only.
 *
 * The count comes from the real requests-boot.js, driven by a stubbed count
 * read; the Requests dialog is a double.
 */

import { test, expect, describe, vi, beforeEach, afterEach } from 'vitest';

const opened = vi.hoisted(() => /** @type {any[]} */ ([]));

vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/panel-menu-policy.js', () => ({
  setServiceMenuExtras: () => {},
}));

vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/requests-dialog.js', () => ({
  openRequestsDialog: (/** @type {any} */ options) => {
    let open = true;
    const handle = {
      options,
      api: { isOpen: () => open, select: vi.fn() },
      close: () => {
        open = false;
        options.onClose?.();
        return true;
      },
    };
    opened.push(handle);
    return handle;
  },
}));

const { initChatAttention } =
  await import('../../../src/osprey/interfaces/web_terminal/static/js/chat-attention.js');
const { emitChat, onChat } =
  await import('../../../src/osprey/interfaces/web_terminal/static/js/chat-events.js');
const { initRequests, stopRequests } =
  await import('../../../src/osprey/interfaces/web_terminal/static/js/requests-boot.js');

const BASE_TITLE = 'Osprey Console';
const STORAGE_KEY = 'osprey-chat-notify';

/** @type {Array<{ title: string, options: any, close: any, onclick: any }>} */
let notes;
/** @type {() => void} */
let dispose;
/** @type {HTMLElement} */
let messages;
/** @type {{ status: number, body?: any }} what the count read answers next */
let answer;
/** @type {() => Promise<void>} */
let refresh;
/** @type {number[]} the `waiting` of every chat `attention` event */
let attention;
/** @type {() => void} */
let stopAttention;

function stubNotification(permission = 'granted') {
  notes = [];
  class FakeNotification {
    static permission = permission;
    static requestPermission = vi.fn(async () => permission);
    constructor(/** @type {string} */ title, /** @type {any} */ options) {
      this.title = title;
      this.options = options;
      this.close = vi.fn();
      /** @type {any} */ this.onclick = null;
      notes.push(/** @type {any} */ (this));
    }
  }
  vi.stubGlobal('Notification', FakeNotification);
  return FakeNotification;
}

/** @param {'visible' | 'hidden'} state */
function setVisibility(state) {
  Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => state });
}

/** The count read as the server answers it. */
const fetchStub = async () =>
  /** @type {any} */ ({
    status: answer.status,
    ok: answer.status >= 200 && answer.status < 300,
    json: async () => answer.body,
  });

/**
 * Answer the next count read with this count and newest item, and read it.
 * @param {number} count
 * @param {{ kind: string, cause: string } | null} [newest]
 */
async function countIs(count, newest = null) {
  answer = { status: 200, body: { count, newest } };
  await refresh();
}

/** @param {string} id */
const approval = (id) => ({
  type: 'permission_request',
  request_id: id,
  kind: 'tool',
  tool_name: 'Execute',
});

/** @param {string} id */
const resolved = (id) => ({ type: 'permission_resolved', request_id: id, allow: true });

/** @param {Record<string, any>} event */
const frame = (event) => emitChat('frame', { event, replay: false });

function start() {
  dispose = initChatAttention(/** @type {any} */ ({ messages }));
}

beforeEach(async () => {
  document.title = BASE_TITLE;
  localStorage.clear();
  localStorage.setItem(STORAGE_KEY, '1');
  setVisibility('visible');
  stubNotification();
  opened.length = 0;
  messages = document.createElement('div');
  document.body.append(messages);
  attention = [];
  stopAttention = onChat('attention', ({ waiting }) => attention.push(waiting));
  answer = { status: 200, body: { count: 0, newest: null } };
  ({ refresh } = initRequests({ fetch: fetchStub, pollMs: 3_600_000 }));
  await refresh();
  start();
});

afterEach(() => {
  dispose();
  stopAttention();
  stopRequests();
  messages.remove();
  Reflect.deleteProperty(document, 'visibilityState');
  vi.unstubAllGlobals();
  localStorage.clear();
});

describe('tab title: one number, chat plus requests', () => {
  test('requests alone badge the title', async () => {
    await countIs(2, { kind: 'access', cause: 'waiting' });
    expect(document.title).toBe(`(2) Requests · ${BASE_TITLE}`);
    await countIs(0);
    expect(document.title).toBe(BASE_TITLE);
  });

  test('chat cards and requests add up to one number', async () => {
    frame(approval('a'));
    expect(document.title).toBe(`(1) Approval needed · ${BASE_TITLE}`);
    await countIs(2, { kind: 'access', cause: 'waiting' });
    expect(document.title).toBe(`(3) Waiting on you · ${BASE_TITLE}`);
    frame(resolved('a'));
    expect(document.title).toBe(`(2) Requests · ${BASE_TITLE}`);
  });

  test('the sidebar Agent row keeps the chat-only count', async () => {
    await countIs(4, { kind: 'access', cause: 'waiting' });
    frame(approval('a'));
    await countIs(5, { kind: 'access', cause: 'waiting' });
    expect(attention.every((n) => n <= 1)).toBe(true);
    expect(attention.at(-1)).toBe(1);
  });

  test('Requests turned off (404) take their count out of the title', async () => {
    await countIs(2, { kind: 'access', cause: 'waiting' });
    answer = { status: 404 };
    await refresh();
    expect(document.title).toBe(BASE_TITLE);
  });

  test('a count already known when the signal starts is in the title', async () => {
    dispose();
    await countIs(3, { kind: 'notice', cause: 'notice' });
    start();
    expect(document.title).toBe(`(3) Requests · ${BASE_TITLE}`);
  });

  test('dispose restores the title and stops following the count', async () => {
    await countIs(2, { kind: 'access', cause: 'waiting' });
    dispose();
    expect(document.title).toBe(BASE_TITLE);
    await countIs(3, { kind: 'access', cause: 'waiting' });
    expect(document.title).toBe(BASE_TITLE);
    dispose = () => {};
  });
});

describe('notification on a rise, only while hidden', () => {
  test('a rise while hidden sends one notification', async () => {
    await countIs(1, { kind: 'access', cause: 'waiting' });
    setVisibility('hidden');
    await countIs(2, { kind: 'access', cause: 'waiting' });
    expect(notes).toHaveLength(1);
    expect(notes[0].title).toBe('Osprey: Access request');
  });

  test('a rise while visible sends none', async () => {
    await countIs(1, { kind: 'access', cause: 'waiting' });
    await countIs(2, { kind: 'access', cause: 'waiting' });
    expect(notes).toHaveLength(0);
  });

  test('a fall, or a change of the newest item at the same count, sends none', async () => {
    await countIs(2, { kind: 'access', cause: 'waiting' });
    setVisibility('hidden');
    await countIs(1, { kind: 'access', cause: 'waiting' });
    await countIs(1, { kind: 'publish', cause: 'waiting' });
    expect(notes).toHaveLength(0);
  });

  test('the first count read is the baseline, not a rise', async () => {
    dispose();
    stopRequests();
    setVisibility('hidden');
    // The page loads with three already counted: the signal starts before the read lands.
    start();
    answer = { status: 200, body: { count: 3, newest: { kind: 'access', cause: 'waiting' } } };
    ({ refresh } = initRequests({ fetch: fetchStub, pollMs: 3_600_000 }));
    await refresh();
    expect(notes).toHaveLength(0);
    expect(document.title).toBe(`(3) Requests · ${BASE_TITLE}`);
    await countIs(4, { kind: 'access', cause: 'waiting' });
    expect(notes).toHaveLength(1);
  });

  test('a rise from zero after the baseline notifies', async () => {
    setVisibility('hidden');
    await countIs(1, { kind: 'notice', cause: 'notice' });
    expect(notes.map((n) => n.title)).toEqual(['Osprey: Notice']);
  });

  test('no notification without the opt-in, and none without permission', async () => {
    localStorage.clear();
    dispose();
    start();
    setVisibility('hidden');
    await countIs(1, { kind: 'access', cause: 'waiting' });
    expect(notes).toHaveLength(0);

    dispose();
    stubNotification('default');
    localStorage.setItem(STORAGE_KEY, '1');
    start();
    await countIs(2, { kind: 'access', cause: 'waiting' });
    expect(notes).toHaveLength(0);
    // No new permission prompt either.
    expect(/** @type {any} */ (Notification).requestPermission).not.toHaveBeenCalled();
  });

  test('a click focuses the page and opens Requests', async () => {
    const focus = vi.spyOn(window, 'focus').mockImplementation(() => {});
    setVisibility('hidden');
    await countIs(1, { kind: 'access', cause: 'waiting' });
    notes[0].onclick();
    expect(focus).toHaveBeenCalled();
    expect(opened).toHaveLength(1);
    expect(notes[0].close).toHaveBeenCalled();
  });
});

describe('notification text: kind and cause only', () => {
  /** @type {Array<[{ kind: string, cause: string }, string]>} */
  const cases = [
    [{ kind: 'access', cause: 'waiting' }, 'Osprey: Access request'],
    [{ kind: 'machine_data', cause: 'waiting' }, 'Osprey: Machine data request'],
    [{ kind: 'something_new', cause: 'waiting' }, 'Osprey: Request'],
    [{ kind: 'access', cause: 'answer' }, 'Osprey: Answer to your request'],
    [{ kind: 'publish', cause: 'reply' }, 'Osprey: Answer to your request'],
    [{ kind: 'notice', cause: 'notice' }, 'Osprey: Notice'],
  ];

  test.each(cases)('%o reads %s', async (newest, text) => {
    setVisibility('hidden');
    await countIs(1, newest);
    expect(notes).toHaveLength(1);
    expect(notes[0].title).toBe(text);
  });

  test('no title, text or sender ever reaches the notification', async () => {
    setVisibility('hidden');
    answer = {
      status: 200,
      body: {
        count: 1,
        newest: { kind: 'access', cause: 'waiting', title: 'SECRET-TITLE', sender: 'alice' },
      },
    };
    await refresh();
    expect(notes).toHaveLength(1);
    const shown = JSON.stringify({ title: notes[0].title, options: notes[0].options });
    expect(shown).not.toContain('SECRET-TITLE');
    expect(shown).not.toContain('alice');
  });

  test('a newer requests notification replaces the older one (one tag)', async () => {
    setVisibility('hidden');
    await countIs(1, { kind: 'access', cause: 'waiting' });
    await countIs(2, { kind: 'publish', cause: 'waiting' });
    expect(notes).toHaveLength(2);
    expect(notes[0].options.tag).toBe(notes[1].options.tag);
  });
});
