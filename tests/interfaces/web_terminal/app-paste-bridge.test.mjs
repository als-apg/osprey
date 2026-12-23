// @ts-check
/**
 * Unit tests for the hub's iframe paste bridge (app.js's `initIframePasteBridge`):
 *   npx vitest run tests/interfaces/web_terminal/app-paste-bridge.test.mjs
 *
 * A panel rendered in an iframe cannot type for the operator, so it asks the
 * hub to: it posts `{type:'osprey-paste-to-terminal', text}` to `window.parent`
 * and the hub puts that text where the operator is composing. The contract this
 * file pins is that the text ARRIVES and nothing else happens — it is never
 * sent and it never replaces a half-written prompt in the chat. That a
 * message from another origin is not text at all is proven in a real page, on
 * the PTY socket itself, by test_contract_params.py.
 *
 * Both surfaces are covered because the hub has two places to compose in and the
 * panel knows neither: the terminal surface takes it in the terminal, the chat in its
 * textarea, and routing between them is `insertPrompt`'s job (first-contact.js).
 *
 * Seams: terminal.js is mocked whole — it is the module app.js's import graph
 * reaches for the terminal side of that routing, and a real one would want
 * xterm.js and a socket. app.js is imported once and statically, exactly as in
 * app-logout.test.mjs: its DOMContentLoaded bootstrap has already passed by the
 * time a test module evaluates, and `initIframePasteBridge` is exported so it
 * can be driven directly instead. sidebar-artifacts.js is mocked: app.js only
 * calls its init, which this file never reaches.
 */

import { afterEach, beforeAll, beforeEach, describe, expect, test, vi } from 'vitest';

// Nothing serves this environment, so no request is answered: any fetch is a
// dependency this file has not declared, and fails loudly. Stubbed from
// `vi.hoisted`, which runs before the static imports are evaluated.
vi.hoisted(() => {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (/** @type {string} */ url) => {
      throw new Error(`unstubbed fetch: ${url}`);
    })
  );
});

/** Mutable stand-in for terminal.js, reachable from the hoisted vi.mock factory. */
const term = vi.hoisted(() => ({
  paste: vi.fn(),
  focus: vi.fn(),
  /** @type {(() => void)[]} */
  sessionListeners: [],
}));

vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/terminal.js', () => ({
  initTerminal: vi.fn(),
  startTerminal: vi.fn(),
  stopTerminal: vi.fn(),
  restartTerminal: vi.fn(),
  switchSession: vi.fn(),
  setSessionLabel: vi.fn(),
  notifySessionChange: vi.fn(),
  clearStoredSessionId: vi.fn(),
  fitTerminal: vi.fn(),
  getTerminalInstance: () => null,
  getCurrentSessionId: () => null,
  focusTerminal: term.focus,
  pasteToTerminal: term.paste,
  /** @param {() => void} fn */
  onSessionChange: (fn) => term.sessionListeners.push(fn),
}));

vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/sidebar-artifacts.js', () => ({
  initSidebarArtifacts: vi.fn(),
  teardownSidebarArtifacts: vi.fn(),
}));

/** The review dialog's message listener, as app.js installs it: its panel-frame test. */
const review = vi.hoisted(() => ({
  /** @type {((source: MessageEventSource|null) => boolean)|null} */
  isPanelFrame: null,
}));

vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/write-request-review.js', () => ({
  openWriteRequestReview: vi.fn(),
  listenForReviewMessages: (/** @type {(source: any) => boolean} */ fn) => {
    review.isPanelFrame = fn;
  },
}));

import { initIframePasteBridge } from '../../../src/osprey/interfaces/web_terminal/static/js/app.js';
import { emitChat } from '../../../src/osprey/interfaces/web_terminal/static/js/chat-events.js';

/** The chat's input, in the shape the insert seam looks for. */
function mountChatInput() {
  document.body.innerHTML =
    '<div id="operator-container"><div class="op-input-area"><textarea></textarea></div></div>';
  return /** @type {HTMLTextAreaElement} */ (
    document.querySelector('#operator-container .op-input-area textarea')
  );
}

/** What the Channel Finder panel posts: addresses space-joined on one line. */
const ADDRESSES = 'SR:BPM1:X SR:BPM2:X SR:BPM3:X';

/**
 * Deliver one postMessage to the hub's listener.
 * @param {unknown} data
 * @param {string} [origin]
 */
function post(data, origin = window.location.origin) {
  window.dispatchEvent(new MessageEvent('message', { data, origin }));
}

// Once, as boot does it: the listener is bound to the shared `window` and the
// bridge has no teardown, so re-arming it per test would leave every earlier
// test's listener live and each message would be handled several times.
beforeAll(() => {
  initIframePasteBridge();
});

beforeEach(() => {
  document.body.innerHTML = '';
  document.documentElement.removeAttribute('data-agent-surface');
  vi.clearAllMocks();
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe('initIframePasteBridge: terminal surface', () => {
  test('pastes the panel text into the terminal, once, verbatim', () => {
    document.documentElement.setAttribute('data-agent-surface', 'terminal');

    post({ type: 'osprey-paste-to-terminal', text: ADDRESSES });

    expect(term.paste).toHaveBeenCalledTimes(1);
    expect(term.paste).toHaveBeenCalledWith(ADDRESSES);
    // One line: a newline would be an Enter the operator never pressed.
    expect(term.paste.mock.calls[0][0]).not.toContain('\n');
    expect(term.focus).toHaveBeenCalled();
  });
});

describe('initIframePasteBridge: chat', () => {
  test('appends the addresses under what the operator is already writing', () => {
    document.documentElement.removeAttribute('data-agent-surface');
    const input = mountChatInput();
    input.value = 'set these to nominal:';

    post({ type: 'osprey-paste-to-terminal', text: ADDRESSES });

    expect(input.value).toBe(`set these to nominal:\n${ADDRESSES}`);
    expect(term.paste).not.toHaveBeenCalled();
  });
});

describe('initIframePasteBridge: while a turn streams', () => {
  test('holds the addresses and appends them, unsent, when the chat reports the turn over', () => {
    document.documentElement.removeAttribute('data-agent-surface');
    const input = mountChatInput();
    input.value = 'set these to nominal:';
    input.disabled = true;

    post({ type: 'osprey-paste-to-terminal', text: ADDRESSES });
    post({ type: 'osprey-paste-to-terminal', text: 'SR:BPM4:X' });
    expect(input.value).toBe('set these to nominal:');
    expect(document.querySelectorAll('.undo-notice')).toHaveLength(1);

    input.disabled = false;
    emitChat('busy', { busy: false });

    expect(input.value).toBe(`set these to nominal:\n${ADDRESSES}\nSR:BPM4:X`);
    expect(term.paste).not.toHaveBeenCalled();
  });
});

describe('initIframePasteBridge: what it refuses', () => {
  test('ignores an empty text, so a stray post cannot blank the input', () => {
    document.documentElement.removeAttribute('data-agent-surface');
    const input = mountChatInput();
    input.value = 'half a question';

    post({ type: 'osprey-paste-to-terminal', text: '' });

    expect(input.value).toBe('half a question');
    expect(term.paste).not.toHaveBeenCalled();
  });

  test('ignores another message type entirely', () => {
    document.documentElement.setAttribute('data-agent-surface', 'terminal');

    post({ type: 'osprey-something-else', text: ADDRESSES });

    expect(term.paste).not.toHaveBeenCalled();
  });
});

describe('initIframePasteBridge: who may open the write-request review', () => {
  /** @param {string|null} panelId @returns {HTMLIFrameElement} */
  function frame(panelId) {
    const iframe = document.createElement('iframe');
    iframe.className = 'panel-iframe';
    if (panelId) iframe.dataset.panelId = panelId;
    document.body.append(iframe);
    return iframe;
  }

  test('a panel frame the hub embeds, found by its window', () => {
    const isPanelFrame = /** @type {(source: any) => boolean} */ (review.isPanelFrame);
    expect(isPanelFrame(frame('optimizer').contentWindow)).toBe(true);
  });

  test('not this window, no window, nor a frame that is no panel', () => {
    const isPanelFrame = /** @type {(source: any) => boolean} */ (review.isPanelFrame);
    const stray = document.createElement('iframe');
    document.body.append(stray);
    expect(isPanelFrame(window)).toBe(false);
    expect(isPanelFrame(null)).toBe(false);
    expect(isPanelFrame(stray.contentWindow)).toBe(false);
    expect(isPanelFrame(frame(null).contentWindow)).toBe(false);
  });
});
