// @ts-check
/**
 * Unit tests for who writes the tab's session pointer through a page boot:
 *   npx vitest run tests/interfaces/web_terminal/session-pointer-boot.test.mjs
 *
 * The pointer is one slot with two writers — the terminal (terminal.js) and
 * the operator console (chat.js) — and both surfaces read it. The surface that
 * owns the session is the one that names it: in the terminal that is the
 * id the terminal's server confirms, in the chat it is the console's
 * own key, because the terminal never connects there. A boot that writes the
 * slot twice leaves the two views disagreeing for as long as a PTY takes to
 * spawn, and every reader in that window believes the first value.
 *
 * No other suite can hold this: chat.test.mjs replaces terminal.js with a
 * mock, and terminal-resume.test.mjs never mounts the console. This module
 * mounts both real modules into one document, in app.js's boot order
 * (initTerminal, then initChat), and records every pointer write.
 *
 * The xterm, WebSocket and fetch stubs are _terminal-fake.mjs's, as in
 * terminal-resume.test.mjs; the chat-client.js mock is the one chat.test.mjs
 * uses.
 */

import { test, expect, beforeEach, afterEach, vi } from 'vitest';

import {
  FakeWebSocket,
  openSocket,
  receive,
  stubSessionProbe,
  stubTerminalGlobals,
} from './_terminal-fake.mjs';

/** @type {typeof import('../../../src/osprey/interfaces/web_terminal/static/js/terminal.js')} */
let terminal;
/** @type {typeof import('../../../src/osprey/interfaces/web_terminal/static/js/chat.js')} */
let chat;
/** @type {typeof import('../../../src/osprey/interfaces/web_terminal/static/js/session-pointer.js')} */
let pointer;

const STORAGE_KEY = 'osprey-pty-session';

/** Every value the pointer was set to, in order. @type {(string|null)[]} */
let writes;

vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/chat-client.js', () => ({
  fetchChatModels: async () => [],
  chooseChatModel: async () => undefined,
  fetchHistory: vi.fn(async () => []),
  sendPrompt: vi.fn(() => ({ abort: () => {}, aborted: false })),
  interrupt: vi.fn(async () => undefined),
  requestHandoff: vi.fn(async () => ({ state: 'chat', session_id: 'k' })),
  fetchCommands: vi.fn(async () => []),
  followChat: vi.fn(() => ({ close: () => {} })),
  fetchSpeechStatus: async () => ({ available: false }),
}));

/**
 * Load both surfaces into a fresh document on the given surface.
 * @param {'terminal'|'chat'} surface
 */
async function loadPage(surface) {
  if (surface === 'terminal')
    document.documentElement.setAttribute('data-agent-surface', 'terminal');
  terminal = await import('../../../src/osprey/interfaces/web_terminal/static/js/terminal.js');
  chat = await import('../../../src/osprey/interfaces/web_terminal/static/js/chat.js');
  pointer =
    await import('../../../src/osprey/interfaces/web_terminal/static/js/session-pointer.js');
  writes = [];
  pointer.subscribe((key) => writes.push(key));
}

beforeEach(() => {
  vi.resetModules();
  localStorage.clear();

  document.body.innerHTML =
    '<div><div id="terminal-container"></div></div><div id="operator-container"></div>';
  // @ts-expect-error -- test stub, not a full FontFaceSet
  document.fonts = { ready: Promise.resolve() };

  stubTerminalGlobals();
  stubSessionProbe();
  vi.spyOn(console, 'error').mockImplementation(() => {});
});

afterEach(() => {
  document.documentElement.removeAttribute('data-agent-surface');
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

test('a terminal boot with nothing stored writes the pointer once, with the id the server confirmed', async () => {
  await loadPage('terminal');

  terminal.initTerminal('terminal-container');
  chat.initChat('operator-container');

  // No surface answers for a session that does not exist yet.
  expect(writes).toEqual([]);
  expect(pointer.getPointer()).toBeNull();
  expect(terminal.getCurrentSessionId()).toBeNull();

  openSocket();
  receive({ type: 'session_info', session_id: 'server-minted-id' });

  expect(writes).toEqual(['server-minted-id']);
  expect(pointer.getPointer()).toBe('server-minted-id');
});

test('a terminal boot on a kept-warm key writes nothing', async () => {
  localStorage.setItem(STORAGE_KEY, 'kept-warm-id');
  await loadPage('terminal');

  terminal.initTerminal('terminal-container');
  expect(/** @type {FakeWebSocket} */ (FakeWebSocket.last).url).toContain(
    'session_id=kept-warm-id&mode=resume'
  );

  chat.initChat('operator-container');
  expect(writes).toEqual([]);

  openSocket();
  expect(writes).toEqual([]);

  receive({ type: 'session_info', session_id: 'kept-warm-id' });
  expect(writes).toEqual([]);
  expect(pointer.getPointer()).toBe('kept-warm-id');
});

test('a chat boot with nothing stored writes the pointer once, with the key the console minted', async () => {
  await loadPage('chat');

  terminal.initTerminal('terminal-container');
  // The terminal does not connect in the chat.
  expect(FakeWebSocket.last).toBeNull();

  chat.initChat('operator-container');

  expect(writes).toHaveLength(1);
  const [minted] = writes;
  expect(minted).toMatch(/^[0-9a-f-]{36}$/);
  // The console's write is the only thing the terminal has to fall back to here.
  expect(terminal.getCurrentSessionId()).toBe(minted);
});
