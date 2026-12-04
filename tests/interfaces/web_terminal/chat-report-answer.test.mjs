// @ts-check
/**
 * "Report this answer" on an agent turn:
 *   npx vitest run tests/interfaces/web_terminal/chat-report-answer.test.mjs
 *
 * Covered: the record's turn key from a finished block's frame is stamped on
 * the agent entry, live and on replay (a streamed reply, a tool call, a
 * subagent's nested block and a partial frame are handled); the message menu
 * of a keyed agent entry offers Report this answer while Requests are
 * available; the row opens the form as an Agent request naming the turn, with
 * "Sent with the request" saying what goes; the row is absent while Requests
 * are unavailable, on an entry with no key, and on a user message.
 *
 * requests-boot.js (availability) and requests-form.js (the form) are mocked;
 * context-menu.js, place-menu.js and the renderer are the real modules.
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

const mocks = vi.hoisted(() => ({
  available: false,
  openRequestForm: vi.fn(),
}));

vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/requests-boot.js', () => ({
  requestsAvailable: () => mocks.available,
}));

vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/requests-form.js', () => ({
  openRequestForm: mocks.openRequestForm,
}));

const JS = '../../../src/osprey/interfaces/web_terminal/static/js';

/** @type {any} */ let chatMenus;
/** @type {any} */ let pm;
/** @type {any} */ let cm;
/** @type {any} */ let render;
/** @type {() => void} */ let uninstall = () => {};

const KEY_A = 'cc:alice:sess-1:uuid-a:0';
const KEY_B = 'cc:alice:sess-1:uuid-b:1';

beforeEach(async () => {
  vi.resetModules();
  mocks.available = false;
  mocks.openRequestForm.mockReset();
  cm = await import('../../../src/osprey/interfaces/design_system/static/js/context-menu.js');
  pm = await import(`${JS}/place-menu.js`);
  chatMenus = await import(`${JS}/chat-menus.js`);
  render = await import(`${JS}/chat-render.js`);
  document.body.innerHTML = `
    <div class="op-messages" role="log"></div>
    <textarea class="composer"></textarea>`;
  uninstall = chatMenus.installChatMenus({
    messages: messages(),
    textarea: /** @type {HTMLTextAreaElement} */ (document.querySelector('.composer')),
    scrollToBottom: vi.fn(),
    onNewSession: vi.fn(),
    onExport: vi.fn(),
  });
  pm.installPlaceMenus(document);
});

afterEach(() => {
  uninstall();
  cm.closeContextMenu();
  pm.resetPlaceMenus([document]);
  document.body.innerHTML = '';
  vi.restoreAllMocks();
});

const messages = () => /** @type {HTMLElement} */ (document.querySelector('.op-messages'));
const agentEntries = () => [...messages().querySelectorAll('.op-entry.assistant')];
const openMenu = () => document.querySelector('.osprey-context-menu[role="menu"]');
const rowLabels = () =>
  [...(openMenu()?.querySelectorAll('[role="menuitem"]') ?? [])].map((r) =>
    (r.textContent ?? '').trim()
  );

/** @param {Element} target */
function rightClick(target) {
  target.dispatchEvent(
    new MouseEvent('contextmenu', { bubbles: true, cancelable: true, button: 2, clientX: 4 })
  );
}

/** @param {string} label */
function clickRow(label) {
  const row = [...(openMenu()?.querySelectorAll('[role="menuitem"]') ?? [])].find((r) =>
    (r.textContent ?? '').includes(label)
  );
  if (!row) throw new Error(`no row ${label}`);
  /** @type {HTMLElement} */ (row).click();
}

/** A renderer on the log. */
const renderer = () => render.createChatRenderer(messages());

/** @param {string} content @param {Record<string, any>} [extra] */
const text = (content, extra = {}) => ({ type: 'text', content, ...extra });

/** @param {string} id @param {Record<string, any>} [extra] */
const toolUse = (id, extra = {}) => ({
  type: 'tool_use',
  tool_use_id: id,
  tool_name: 'Read',
  tool_name_raw: 'Read',
  input: { file_path: '/x' },
  ...extra,
});

/** One live turn: begin, frames, result. @param {any} r @param {any[]} frames */
function live(r, frames) {
  r.beginTurn();
  for (const f of frames) r.handleEvent(f);
  r.handleEvent({ type: 'result', duration_ms: 10, is_error: false });
  r.endTurn();
}

describe('the turn key on the agent entry', () => {
  test('live: a finished text block stamps its key', () => {
    live(renderer(), [text('The answer.', { turn_key: KEY_A })]);
    expect(agentEntries()).toHaveLength(1);
    expect(/** @type {HTMLElement} */ (agentEntries()[0]).dataset.turnKey).toBe(KEY_A);
  });

  test('live: a streamed reply is keyed by its whole block, not its pieces', () => {
    const r = renderer();
    r.beginTurn();
    r.handleEvent({ type: 'delta', kind: 'text', content: 'The ' });
    const entry = /** @type {HTMLElement} */ (agentEntries()[0]);
    expect(entry.dataset.turnKey).toBeUndefined();
    r.handleEvent(text('The answer.', { turn_key: KEY_A }));
    expect(entry.dataset.turnKey).toBe(KEY_A);
  });

  test('live: the latest keyed block wins, a tool call included', () => {
    const r = renderer();
    r.beginTurn();
    r.handleEvent(text('Let me look.', { turn_key: KEY_A }));
    r.handleEvent(toolUse('toolu_1', { turn_key: KEY_B }));
    expect(/** @type {HTMLElement} */ (agentEntries()[0]).dataset.turnKey).toBe(KEY_B);
  });

  test('a subagent block does not key the main entry', () => {
    const r = renderer();
    r.beginTurn();
    r.handleEvent(text('Main.', { turn_key: KEY_A }));
    r.handleEvent(
      toolUse('toolu_ag', {
        tool_name: 'Agent',
        tool_name_raw: 'Agent',
        input: {},
        turn_key: KEY_A,
      })
    );
    r.handleEvent(text('Nested.', { parent_tool_use_id: 'toolu_ag', turn_key: KEY_B }));
    expect(/** @type {HTMLElement} */ (agentEntries()[0]).dataset.turnKey).toBe(KEY_A);
  });

  test('a frame without a key leaves the entry unkeyed', () => {
    live(renderer(), [text('Not finished yet.')]);
    expect(/** @type {HTMLElement} */ (agentEntries()[0]).dataset.turnKey).toBeUndefined();
  });

  test('replay: the same frames stamp the same key', () => {
    live(renderer(), [text('The answer.', { turn_key: KEY_A })]);
    const liveKey = /** @type {HTMLElement} */ (agentEntries()[0]).dataset.turnKey;
    messages().innerHTML = '';
    renderer().replay([
      { role: 'user', content: 'Question?' },
      {
        role: 'assistant',
        content: 'The answer.',
        events: [text('The answer.', { turn_key: KEY_A }), { type: 'result', duration_ms: 1 }],
      },
    ]);
    expect(agentEntries()).toHaveLength(1);
    expect(/** @type {HTMLElement} */ (agentEntries()[0]).dataset.turnKey).toBe(liveKey);
  });

  test('replay: a tool call on its own keys the entry', () => {
    renderer().replay([
      {
        role: 'assistant',
        content: '',
        events: [toolUse('toolu_9', { turn_key: KEY_B }), { type: 'result', duration_ms: 1 }],
      },
    ]);
    expect(/** @type {HTMLElement} */ (agentEntries()[0]).dataset.turnKey).toBe(KEY_B);
  });
});

describe('Report this answer', () => {
  test('a keyed agent entry offers it while Requests are available', () => {
    mocks.available = true;
    live(renderer(), [text('The answer.', { turn_key: KEY_A })]);
    rightClick(/** @type {Element} */ (agentEntries()[0].querySelector('.op-entry-body')));
    expect(rowLabels()).toEqual([
      expect.stringContaining('Copy'),
      expect.stringContaining('Quote in prompt'),
      expect.stringContaining('Report this answer'),
    ]);
  });

  test('it opens the form as an Agent request naming the turn', () => {
    mocks.available = true;
    live(renderer(), [text('The answer.', { turn_key: KEY_A })]);
    rightClick(/** @type {Element} */ (agentEntries()[0].querySelector('.op-entry-body')));
    clickRow('Report this answer');
    expect(mocks.openRequestForm).toHaveBeenCalledTimes(1);
    const prefill = mocks.openRequestForm.mock.calls[0][0];
    expect(prefill).toEqual({
      kind: 'agent',
      origin: 'turn',
      turn_key: KEY_A,
      attached: [chatMenus.REPORT_ATTACHED],
    });
    expect(chatMenus.REPORT_ATTACHED).toMatch(/text and its tool call/);
    expect(chatMenus.REPORT_ATTACHED).toMatch(/Nothing else/);
  });

  test('a replayed turn reports its key', () => {
    mocks.available = true;
    renderer().replay([
      {
        role: 'assistant',
        content: 'Old answer.',
        events: [text('Old answer.', { turn_key: KEY_B }), { type: 'result', duration_ms: 1 }],
      },
    ]);
    rightClick(/** @type {Element} */ (agentEntries()[0].querySelector('.op-entry-body')));
    clickRow('Report this answer');
    expect(mocks.openRequestForm.mock.calls[0][0].turn_key).toBe(KEY_B);
  });

  test('absent while Requests are unavailable', () => {
    mocks.available = false;
    live(renderer(), [text('The answer.', { turn_key: KEY_A })]);
    rightClick(/** @type {Element} */ (agentEntries()[0].querySelector('.op-entry-body')));
    expect(rowLabels().join('|')).not.toMatch(/Report this answer/);
    expect(rowLabels().join('|')).toMatch(/Copy/);
  });

  test('absent on an agent entry with no key', () => {
    mocks.available = true;
    live(renderer(), [text('Unkeyed.')]);
    rightClick(/** @type {Element} */ (agentEntries()[0].querySelector('.op-entry-body')));
    expect(rowLabels().join('|')).not.toMatch(/Report this answer/);
  });

  test('absent on a user message', () => {
    mocks.available = true;
    const r = renderer();
    r.addUserMessage('Question?');
    const bubble = /** @type {Element} */ (messages().querySelector('.op-entry.operator'));
    /** @type {HTMLElement} */ (bubble).dataset.turnKey = KEY_A;
    rightClick(/** @type {Element} */ (bubble.querySelector('.op-bubble')));
    expect(rowLabels().join('|')).not.toMatch(/Report this answer/);
  });
});
