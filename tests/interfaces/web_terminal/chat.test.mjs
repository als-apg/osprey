// @ts-check
/**
 * Unit tests for the chat chat controller (chat.js):
 *   ./node_modules/.bin/vitest run tests/interfaces/web_terminal/chat.test.mjs
 *
 * Two things are worth pinning here.
 *
 * The first is which sentence an operator reads when the endpoint refuses a
 * turn. That choice is exported as `transportNotice`, because the failure it
 * exists to prevent is not a crash: the endpoint answers 409 both for "a turn
 * is already running" and for "this chat was restarted by your own posture
 * flip", and keying on the status alone told the second operator the first
 * sentence — false, and with no cue to do the one thing that works (send the
 * prompt again).
 *
 * The second is the binding. The console has no conversation of its own: it
 * addresses the tab's session pointer, replays that key's transcript, and
 * arrives from the terminal through a hand-off that the other surface can
 * refuse. Those paths are DOM-and-transport glue, so they are driven here
 * against a real (happy-dom) container with chat-client.js mocked — what is
 * asserted is which key was addressed, what reached the log, and which one
 * action the operator is left with.
 *
 * Module isolation: the hand-off entry point is module-level state (app.js has
 * no handle on the console), so each binding test gets a fresh module instance
 * via vi.resetModules() + dynamic import, the same pattern as
 * terminal-resume.test.mjs.
 */

import { test, expect, describe, beforeEach, afterEach, vi } from 'vitest';

import {
  HANDOFF_FALLBACK,
  stopNotice,
  transportNotice,
} from '../../../src/osprey/interfaces/web_terminal/static/js/chat-notices.js';
import { HANDOFF_RESTART_BUDGET_MS } from '../../../src/osprey/interfaces/web_terminal/static/js/terminal-handoff.js';

const CHAT_JS = '../../../src/osprey/interfaces/web_terminal/static/js/chat.js';
const EVENTS_JS = '../../../src/osprey/interfaces/web_terminal/static/js/chat-events.js';
const STORAGE_KEY = 'osprey-pty-session';

/** Transport doubles, re-armed per test by `mountChat`. */
const transport = {
  fetchHistory: vi.fn(),
  sendPrompt: vi.fn(),
  interrupt: vi.fn(),
  requestHandoff: vi.fn(),
  fetchCommands: vi.fn(),
  fetchMcpServers: vi.fn(),
  followChat: vi.fn(),
  uploadChatAttachment: vi.fn(),
  removeChatAttachment: vi.fn(),
  fetchSpeechStatus: vi.fn(),
  transcribeSpeech: vi.fn(),
  queuePrompt: vi.fn(),
  fetchQueue: vi.fn(),
  takeBackQueued: vi.fn(),
};

vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/chat-client.js', () => ({
  fetchChatModels: async () => [],
  chooseChatModel: async () => undefined,
  fetchHistory: (/** @type {any} */ key) => transport.fetchHistory(key),
  sendPrompt: (/** @type {any} */ key, /** @type {any} */ prompt, /** @type {any} */ cb) =>
    transport.sendPrompt(key, prompt, cb),
  interrupt: (/** @type {any} */ key, /** @type {any} */ options = { sendQueued: false }) =>
    transport.interrupt(key, options),
  queuePrompt: (/** @type {any} */ key, /** @type {any} */ prompt) =>
    transport.queuePrompt(key, prompt),
  fetchQueue: (/** @type {any} */ key) => transport.fetchQueue(key),
  takeBackQueued: (/** @type {any} */ key, /** @type {any} */ id) =>
    transport.takeBackQueued(key, id),
  requestHandoff: (/** @type {any} */ key, /** @type {any} */ options) =>
    transport.requestHandoff(key, options),
  fetchCommands: () => transport.fetchCommands(),
  fetchMcpServers: () => transport.fetchMcpServers(),
  followChat: (/** @type {any} */ key, /** @type {any} */ callbacks) =>
    transport.followChat(key, callbacks),
  uploadChatAttachment: (/** @type {any} */ key, /** @type {any} */ file, /** @type {any} */ o) =>
    transport.uploadChatAttachment(key, file, o),
  removeChatAttachment: (/** @type {any} */ key, /** @type {any} */ name, /** @type {any} */ o) =>
    transport.removeChatAttachment(key, name, o),
  fetchSpeechStatus: () => transport.fetchSpeechStatus(),
  transcribeSpeech: (/** @type {any} */ clip) => transport.transcribeSpeech(clip),
}));

// terminal.js is xterm glue; the console only needs its panel broadcast, and
// first-contact.js (imported by the console) only needs its session hook.
const notifySessionChange = vi.fn();
vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/terminal.js', () => ({
  notifySessionChange: (/** @type {any} */ id) => notifySessionChange(id),
  onSessionChange: () => {},
  focusTerminal: () => {},
  pasteToTerminal: () => {},
}));

/**
 * A transport failure shaped the way chat-client.js builds one.
 * @param {number} status
 * @param {string} [slug]
 */
function transportError(status, slug = '') {
  const err = /** @type {Error & { status: number, slug: string }} */ (
    new Error(`HTTP ${status}: Conflict`)
  );
  err.status = status;
  err.slug = slug;
  return err;
}

describe('transportNotice', () => {
  // Slug first, status second, the generic line last. Two 409s mean opposite
  // things (a turn already running, a chat restarted by a posture flip), so
  // they must read differently; a 429 and a 503 each read as their own
  // condition; anything with no slug and no status gets the generic line.
  const notice = (/** @type {unknown} */ err) => transportNotice(err);
  const terminated = notice(transportError(409, 'chat_terminated'));
  const turnRunning = notice(transportError(409, 'turn_in_progress'));
  const busy = notice(transportError(429, 'chat_capacity'));
  const unavailable = notice(transportError(503));
  const generic = notice(null);

  test('every condition reads as a sentence of its own', () => {
    const all = [terminated, turnRunning, busy, unavailable, generic];
    expect(new Set(all).size).toBe(all.length);
    for (const text of all) expect(text).toMatch(/^[A-Z].*\.$/);
  });

  test('the slug decides before the status: a terminated chat is not "a turn already running"', () => {
    expect(terminated).not.toBe(turnRunning);
    expect(notice(transportError(409))).toBe(turnRunning);
  });

  test('an unknown slug falls back to the status, and a status-only Error is read', () => {
    expect(notice(transportError(503, 'something_new'))).toBe(unavailable);
    expect(notice(new Error('HTTP 429: Too Many Requests'))).toBe(busy);
  });

  test('a failure with no status at all gets the generic line', () => {
    expect(notice(new Error('network down'))).toBe(generic);
  });
});

// ---- Binding, replay and hand-off ---- //

/** @type {typeof import('../../../src/osprey/interfaces/web_terminal/static/js/chat.js')} */
let chat;

/** The mounted console's container.
 * @type {HTMLElement} */
let container;

/**
 * Mount a fresh console into a fresh container.
 * @param {{ surface?: 'chat'|'terminal', pointer?: string|null }} [options]
 */
async function mountChat({ surface = 'chat', pointer = null } = {}) {
  if (surface === 'terminal')
    document.documentElement.setAttribute('data-agent-surface', 'terminal');
  else document.documentElement.removeAttribute('data-agent-surface');
  if (pointer) localStorage.setItem(STORAGE_KEY, pointer);
  container = document.createElement('div');
  container.id = 'operator-container';
  document.body.append(container);

  vi.resetModules();
  chat = await import(CHAT_JS);
  chat.initChat();
  // Let the boot-time bind's fetch settle before a test looks at the log.
  await Promise.resolve();
  await Promise.resolve();
}

/** @param {string} selector */
const one = (selector) => container.querySelector(selector);

/** @param {string} selector */
const textOf = (selector) => one(selector)?.textContent ?? '';

/**
 * Click the console's `+`: the session model's guarded switch (the real one)
 * calls back into the console, which moves the pointer to a minted key.
 */
async function clickNew() {
  const before = localStorage.getItem(STORAGE_KEY);
  /** @type {HTMLButtonElement} */ (one('.op-session-new')).click();
  await vi.waitFor(() => expect(localStorage.getItem(STORAGE_KEY)).not.toBe(before));
}

/** Every rendered log entry's text, in order. */
const logEntries = () =>
  [...container.querySelectorAll('.op-bubble, .op-entry-body')].map((el) => el.textContent?.trim());

beforeEach(() => {
  localStorage.clear();
  document.body.replaceChildren();
  notifySessionChange.mockReset();
  transport.fetchHistory.mockReset().mockResolvedValue([]);
  transport.sendPrompt.mockReset().mockReturnValue({ abort: () => {}, aborted: false });
  transport.interrupt.mockReset().mockResolvedValue(undefined);
  transport.requestHandoff.mockReset().mockResolvedValue({ state: 'chat', session_id: 'k' });
  transport.fetchCommands
    .mockReset()
    .mockResolvedValue([
      { name: 'diagnose', description: 'Investigate failures', argument_hint: '', kind: 'skill' },
    ]);
  transport.fetchMcpServers.mockReset().mockResolvedValue([]);
  transport.followChat.mockReset().mockReturnValue({ close: () => {} });
  transport.uploadChatAttachment
    .mockReset()
    .mockImplementation(async (/** @type {string} */ _key, /** @type {File} */ file) => ({
      name: file.name,
      path: `/store/b1-${file.name}`,
      size: file.size,
      type: file.type,
    }));
  transport.removeChatAttachment.mockReset().mockResolvedValue(undefined);
  // No speech-to-text on the server unless a test says so.
  transport.fetchSpeechStatus
    .mockReset()
    .mockResolvedValue({ available: false, model: null, reason: 'off', inputs: [], key: '' });
  transport.transcribeSpeech.mockReset();
  transport.queuePrompt.mockReset().mockResolvedValue({});
  transport.fetchQueue.mockReset().mockResolvedValue([]);
  transport.takeBackQueued.mockReset().mockRejectedValue(transportError(404, 'not_queued'));
});

afterEach(() => {
  vi.useRealTimers();
  document.documentElement.removeAttribute('data-agent-surface');
});

describe('initChat binding', () => {
  test('a tab with no pointer, in the terminal, leaves the pointer to the terminal', async () => {
    await mountChat({ surface: 'terminal' });
    // The terminal's server confirmation is the session this tab is on; a key
    // minted here would be a key no server has.
    expect(localStorage.getItem(STORAGE_KEY)).toBeNull();
    // Nothing to replay on a key that has never existed.
    expect(transport.fetchHistory).not.toHaveBeenCalled();
  });

  test('a tab with no pointer, in the chat, mints one and stores it', async () => {
    await mountChat();
    const stored = localStorage.getItem(STORAGE_KEY);
    expect(stored).toMatch(/^[0-9a-f-]{36}$/);
    expect(notifySessionChange).toHaveBeenCalledWith(stored);
    expect(transport.fetchHistory).not.toHaveBeenCalled();
  });

  test('a page that opens on the chat replays the pointer it adopted', async () => {
    transport.fetchHistory.mockResolvedValue([
      { role: 'user', content: 'status?' },
      { role: 'assistant', content: 'All quiet.' },
    ]);
    await mountChat({ pointer: 'K1' });

    expect(transport.fetchHistory).toHaveBeenCalledWith('K1');
    expect(logEntries()).toEqual(['status?', 'All quiet.']);
    expect(notifySessionChange).toHaveBeenCalledWith('K1');
  });

  test('a prompt is sent under the pointer key, not a minted chat id', async () => {
    await mountChat({ pointer: 'K1' });
    const textarea = /** @type {HTMLTextAreaElement} */ (one('textarea'));
    textarea.value = 'ping';
    /** @type {HTMLButtonElement} */ (one('.op-send-btn')).click();

    expect(transport.sendPrompt).toHaveBeenCalledWith('K1', 'ping', expect.anything());
  });

  test('a pointer change rebinds the log to the new key', async () => {
    transport.fetchHistory.mockResolvedValue([{ role: 'assistant', content: 'from K1' }]);
    await mountChat({ pointer: 'K1' });
    expect(logEntries()).toEqual(['from K1']);

    transport.fetchHistory.mockResolvedValue([{ role: 'assistant', content: 'from K2' }]);
    const pointer =
      await import('../../../src/osprey/interfaces/web_terminal/static/js/session-pointer.js');
    pointer.setPointer('K2');
    await Promise.resolve();
    await Promise.resolve();

    // Reset then replay: the old key's turns are gone, not appended to.
    expect(logEntries()).toEqual(['from K2']);
    expect(notifySessionChange).toHaveBeenLastCalledWith('K2');
  });

  test('a cleared pointer leaves the log on the key it was bound to', async () => {
    transport.fetchHistory.mockResolvedValue([{ role: 'assistant', content: 'from K1' }]);
    await mountChat({ pointer: 'K1' });
    const pointer =
      await import('../../../src/osprey/interfaces/web_terminal/static/js/session-pointer.js');

    transport.fetchHistory.mockClear();
    pointer.clearPointer();
    await Promise.resolve();
    await Promise.resolve();

    // A clear says the key is dead for both surfaces, not that this console
    // moved to another conversation. There is nothing to replay.
    expect(logEntries()).toEqual(['from K1']);
    expect(transport.fetchHistory).not.toHaveBeenCalled();
  });

  test('overlapping pointer changes render only the newer key turns', async () => {
    await mountChat({ pointer: 'K1' });
    const pointer =
      await import('../../../src/osprey/interfaces/web_terminal/static/js/session-pointer.js');

    /** @type {((value: any) => void)[]} */
    const admit = [];
    transport.fetchHistory.mockImplementation(() => new Promise((resolve) => admit.push(resolve)));
    pointer.setPointer('K2');
    pointer.setPointer('K3');
    // K2's transcript lands after K3 has already claimed the log.
    admit[1]([{ role: 'assistant', content: 'from K3' }]);
    admit[0]([{ role: 'assistant', content: 'from K2' }]);
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();

    expect(logEntries()).toEqual(['from K3']);
  });

  test('"New conversation" mints a key, points the tab at it, and clears the log', async () => {
    transport.fetchHistory.mockResolvedValue([{ role: 'assistant', content: 'old talk' }]);
    await mountChat({ pointer: 'K1' });
    expect(logEntries()).toEqual(['old talk']);

    transport.fetchHistory.mockClear();
    await clickNew();

    const minted = localStorage.getItem(STORAGE_KEY);
    expect(minted).toMatch(/^[0-9a-f-]{36}$/);
    expect(minted).not.toBe('K1');
    expect(logEntries()).toEqual([]);
    expect(notifySessionChange).toHaveBeenLastCalledWith(minted);
    // A key minted this instant has no transcript worth asking for.
    expect(transport.fetchHistory).not.toHaveBeenCalled();
  });

  test('"New conversation" starts the session through the session model, as every way does', async () => {
    await mountChat({ pointer: 'K1' });
    const model =
      await import('../../../src/osprey/interfaces/web_terminal/static/js/session-model.js');
    const seen = vi.fn();
    model.subscribe(seen);

    await clickNew();

    expect(seen).toHaveBeenCalledWith({ reason: 'new' });
  });
});

/** The bus module of the console mounted last: imported after its resetModules. */
async function busModule() {
  return /** @type {typeof import('../../../src/osprey/interfaces/web_terminal/static/js/chat-events.js')} */ (
    await import(EVENTS_JS)
  );
}

describe('voice input', () => {
  /** A browser that can record, as far as the mic icon needs to know. */
  class Recorder {
    static isTypeSupported() {
      return false;
    }
  }

  test('the mic icon stands before Send once the server says it can transcribe', async () => {
    vi.stubGlobal('MediaRecorder', Recorder);
    transport.fetchSpeechStatus.mockResolvedValue({
      available: true,
      model: 'base.en',
      reason: null,
      inputs: ['button'],
      key: 'Ctrl+Shift+Space',
    });
    try {
      await mountChat({ pointer: 'K1' });
      const mic = /** @type {HTMLButtonElement} */ (one('.op-input-controls .op-mic-btn'));
      await vi.waitFor(() => expect(mic.hidden).toBe(false));
      expect(mic.nextElementSibling?.nextElementSibling).toBe(one('.op-send-btn'));
      expect(mic.title).toBe('Hold to talk');
      expect(one('.op-input-area textarea')?.getAttribute('placeholder')).toMatch(
        /hold the mic to talk/
      );
    } finally {
      vi.unstubAllGlobals();
    }
  });

  test('without speech-to-text on the server there is no mic icon, and the box keeps its hint', async () => {
    await mountChat({ pointer: 'K1' });
    await vi.waitFor(() => expect(transport.fetchSpeechStatus).toHaveBeenCalled());
    expect(/** @type {HTMLElement} */ (one('.op-mic-btn')).hidden).toBe(true);
    expect(one('.op-input-area textarea')?.getAttribute('placeholder')).toBe('Message the agent…');
  });
});

describe('the busy signal', () => {
  /** Every `busy` value the bus carried, in order. */
  async function heardBusy() {
    const bus = await busModule();
    /** @type {boolean[]} */
    const heard = [];
    bus.onChat('busy', ({ busy }) => heard.push(busy));
    return heard;
  }

  test('a sent prompt makes the console busy until its stream closes', async () => {
    await mountChat({ pointer: 'K1' });
    const heard = await heardBusy();
    const textarea = /** @type {HTMLTextAreaElement} */ (one('textarea'));
    textarea.value = 'ping';
    /** @type {HTMLButtonElement} */ (one('.op-send-btn')).click();
    expect(heard.at(-1)).toBe(true);

    transport.sendPrompt.mock.calls[0][2].onClose();
    expect(heard.at(-1)).toBe(false);
  });

  test('a hand-off in flight is busy too, and a finished one is not', async () => {
    /** @type {(value: any) => void} */
    let admit = () => {};
    transport.requestHandoff.mockReturnValue(
      new Promise((resolve) => {
        admit = resolve;
      })
    );
    await mountChat({ pointer: 'K1' });
    const heard = await heardBusy();

    const entered = chat.enterFromTerminal();
    expect(heard.at(-1)).toBe(true);
    admit({ state: 'chat', session_id: 'K1' });
    await entered;
    expect(heard.at(-1)).toBe(false);
  });
});

describe('enterFromTerminal', () => {
  test('shows the transitional state, then the replayed history and a live input', async () => {
    /** @type {(value: any) => void} */
    let admit = () => {};
    transport.requestHandoff.mockReturnValue(
      new Promise((resolve) => {
        admit = resolve;
      })
    );
    transport.fetchHistory.mockResolvedValue([{ role: 'assistant', content: 'carried over' }]);
    await mountChat({ pointer: 'K1' });

    const entered = chat.enterFromTerminal();
    expect(/** @type {HTMLElement} */ (one('.op-handoff')).hidden).toBe(false);
    // Nothing says the other surface is mid-turn, so what is on screen is the
    // restart: no clock, no way out, because there is nothing to cut short.
    expect(textOf('.op-handoff-message')).toBe('Restarting the agent…');
    expect(one('.op-handoff-elapsed')).toBeNull();
    expect(/** @type {HTMLButtonElement} */ (one('.op-handoff-action')).hidden).toBe(true);
    expect(/** @type {HTMLTextAreaElement} */ (one('textarea')).disabled).toBe(true);

    admit({ state: 'chat', session_id: 'K1' });
    await entered;

    expect(transport.requestHandoff).toHaveBeenCalledWith(
      'K1',
      expect.objectContaining({
        interrupt: false,
      })
    );
    expect(/** @type {HTMLElement} */ (one('.op-handoff')).hidden).toBe(true);
    expect(logEntries()).toEqual(['carried over']);
    expect(/** @type {HTMLTextAreaElement} */ (one('textarea')).disabled).toBe(false);
  });

  test('a restart that outlasts its budget becomes the wait, clocked from the change', async () => {
    vi.useFakeTimers();
    transport.requestHandoff.mockReturnValue(new Promise(() => {}));
    await mountChat({ pointer: 'K1' });

    void chat.enterFromTerminal();
    vi.advanceTimersByTime(HANDOFF_RESTART_BUDGET_MS - 1);
    expect(textOf('.op-handoff-message')).toBe('Restarting the agent…');

    vi.advanceTimersByTime(1);
    expect(textOf('.op-handoff-message')).toBe('Finishing the running turn · 0:04');
    const action = /** @type {HTMLButtonElement} */ (one('.op-handoff-action'));
    expect(action.hidden).toBe(false);
    expect(action.textContent).toBe('Stop and switch now');
  });

  test('a restart that completes in budget never shows the wait', async () => {
    vi.useFakeTimers();
    transport.requestHandoff.mockResolvedValue({ state: 'chat', session_id: 'K1' });
    await mountChat({ pointer: 'K1' });

    await chat.enterFromTerminal();
    vi.advanceTimersByTime(HANDOFF_RESTART_BUDGET_MS * 2);

    expect(/** @type {HTMLElement} */ (one('.op-handoff')).hidden).toBe(true);
    expect(textOf('.op-handoff-message')).not.toContain('Finishing in the other surface');
  });

  test('the elapsed counter ticks while the wait runs', async () => {
    vi.useFakeTimers();
    transport.requestHandoff.mockReturnValue(new Promise(() => {}));
    await mountChat({ pointer: 'K1' });

    void chat.enterFromTerminal();
    vi.advanceTimersByTime(62_000);
    expect(textOf('.op-handoff-elapsed')).toBe('1:02');
  });

  test('"Stop and switch now" shows the wait at once: a turn is being cut short', async () => {
    transport.requestHandoff.mockRejectedValueOnce(transportError(409, 'handoff_needs_interrupt'));
    await mountChat({ pointer: 'K1' });
    await chat.enterFromTerminal();

    transport.requestHandoff.mockReturnValue(new Promise(() => {}));
    /** @type {HTMLButtonElement} */ (one('.op-handoff-action')).click();
    await Promise.resolve();

    expect(textOf('.op-handoff-message')).toBe('Finishing the running turn · 0:00');
  });

  test('a hook-less refusal offers only the stop, which re-asks with interrupt', async () => {
    transport.requestHandoff.mockRejectedValueOnce(transportError(409, 'handoff_needs_interrupt'));
    await mountChat({ pointer: 'K1' });

    await chat.enterFromTerminal();
    const action = /** @type {HTMLButtonElement} */ (one('.op-handoff-action'));
    expect(textOf('.op-handoff-message')).toBe('The agent may still be working.');
    expect(action.hidden).toBe(false);
    expect(action.textContent).toBe('Stop and switch now');
    expect(/** @type {HTMLTextAreaElement} */ (one('textarea')).disabled).toBe(true);

    transport.requestHandoff.mockResolvedValue({ state: 'chat', session_id: 'K1' });
    action.click();
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();

    expect(transport.requestHandoff).toHaveBeenLastCalledWith(
      'K1',
      expect.objectContaining({
        interrupt: true,
      })
    );
  });

  test('a session held elsewhere states the fact and offers nothing', async () => {
    transport.requestHandoff.mockRejectedValue(transportError(409, 'session_attached_elsewhere'));
    await mountChat({ pointer: 'K1' });

    await chat.enterFromTerminal();
    expect(textOf('.op-handoff-message')).toBe('This session is in use in another tab.');
    expect(/** @type {HTMLButtonElement} */ (one('.op-handoff-action')).hidden).toBe(true);
  });

  test.each([
    ['handoff_superseded', 409, 'Another request took over this session.'],
    ['outgoing_still_running', 503, 'The previous agent is still shutting down.'],
  ])('a %s refusal states the fact and offers a retry', async (slug, status, message) => {
    transport.requestHandoff.mockRejectedValueOnce(transportError(status, slug));
    await mountChat({ pointer: 'K1' });

    await chat.enterFromTerminal();
    const action = /** @type {HTMLButtonElement} */ (one('.op-handoff-action'));
    expect(textOf('.op-handoff-message')).toBe(message);
    expect(action.hidden).toBe(false);
    expect(action.textContent).toBe('Retry');

    // The retry re-asks without an interrupt: nothing here consents to cutting a turn.
    transport.requestHandoff.mockResolvedValue({ state: 'chat', session_id: 'K1' });
    action.click();
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();

    expect(transport.requestHandoff).toHaveBeenLastCalledWith(
      'K1',
      expect.objectContaining({
        interrupt: false,
      })
    );
  });

  test('a capacity 429 offers a retry that re-asks without interrupting', async () => {
    transport.requestHandoff.mockRejectedValueOnce(transportError(429, 'chat_capacity'));
    await mountChat({ pointer: 'K1' });

    await chat.enterFromTerminal();
    const action = /** @type {HTMLButtonElement} */ (one('.op-handoff-action'));
    expect(textOf('.op-handoff-message')).toBe('No chat capacity right now.');
    expect(action.textContent).toBe('Retry');

    transport.requestHandoff.mockResolvedValue({ state: 'chat', session_id: 'K1' });
    action.click();
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();

    expect(transport.requestHandoff).toHaveBeenLastCalledWith(
      'K1',
      expect.objectContaining({
        interrupt: false,
      })
    );
    expect(/** @type {HTMLElement} */ (one('.op-handoff')).hidden).toBe(true);
  });

  test('an abandoned request (204, no body) leaves the state exactly as it was', async () => {
    // The server saw this request's channel close and handed nothing over.
    // Nothing failed, so there is nothing to say — and the restart on screen
    // is still the true state, its budget still running toward the wait.
    vi.useFakeTimers();
    transport.requestHandoff.mockResolvedValue(null);
    await mountChat({ pointer: 'K1' });
    transport.fetchHistory.mockClear();

    await chat.enterFromTerminal();

    expect(/** @type {HTMLElement} */ (one('.op-handoff')).hidden).toBe(false);
    expect(textOf('.op-handoff-message')).toBe('Restarting the agent…');
    expect(/** @type {HTMLButtonElement} */ (one('.op-handoff-action')).hidden).toBe(true);
    expect(/** @type {HTMLTextAreaElement} */ (one('textarea')).disabled).toBe(true);
    // Nothing was handed over, so nothing is replayed.
    expect(transport.fetchHistory).not.toHaveBeenCalled();

    vi.advanceTimersByTime(HANDOFF_RESTART_BUDGET_MS);
    const action = /** @type {HTMLButtonElement} */ (one('.op-handoff-action'));
    expect(action.textContent).toBe('Stop and switch now');
    expect(action.hidden).toBe(false);
  });

  test('a superseded attempt finishing last does not open the console over the newer wait', async () => {
    /** @type {((value: any) => void)[]} */
    const admit = [];
    transport.requestHandoff.mockImplementation(
      () => new Promise((resolve) => admit.push(resolve))
    );
    await mountChat({ pointer: 'K1' });

    const first = chat.enterFromTerminal();
    const second = chat.enterFromTerminal();
    // The newer attempt lands first; the older one is still in flight.
    admit[1]({ state: 'chat', session_id: 'K1' });
    await second;
    transport.requestHandoff.mockClear();

    // Nothing is waiting any more, so re-arm the wait the newer attempt would
    // be showing had the older one not been about to answer.
    const third = chat.enterFromTerminal();
    admit[0]({ state: 'chat', session_id: 'K1' });
    await first;

    expect(/** @type {HTMLElement} */ (one('.op-handoff')).hidden).toBe(false);
    expect(/** @type {HTMLTextAreaElement} */ (one('textarea')).disabled).toBe(true);
    admit[2]({ state: 'chat', session_id: 'K1' });
    await third;
  });

  test('a failure with no slug says the hand-off failed and offers a retry', async () => {
    transport.requestHandoff.mockRejectedValue(new Error('network down'));
    await mountChat({ pointer: 'K1' });

    await chat.enterFromTerminal();
    // The in-log transport copy is for the log; the overlay states its own
    // failure in its own voice.
    expect(textOf('.op-handoff-message')).toBe(HANDOFF_FALLBACK.message);
    expect(/** @type {HTMLButtonElement} */ (one('.op-handoff-action')).textContent).toBe('Retry');
  });

  test('the elapsed counter is not announced on every tick', async () => {
    vi.useFakeTimers();
    transport.requestHandoff.mockReturnValue(new Promise(() => {}));
    await mountChat({ pointer: 'K1' });

    void chat.enterFromTerminal();
    vi.advanceTimersByTime(HANDOFF_RESTART_BUDGET_MS);
    expect(one('.op-handoff')?.getAttribute('aria-live')).toBe('polite');
    expect(one('.op-handoff-elapsed')?.getAttribute('aria-live')).toBe('off');
  });

  test('a console that was never mounted resolves rather than throwing', async () => {
    vi.resetModules();
    const fresh = await import(CHAT_JS);
    await expect(fresh.enterFromTerminal()).resolves.toBeUndefined();
  });
});

describe('a prompt refused by the other surface', () => {
  test('routes through the hand-off overlay and gives the text back', async () => {
    await mountChat({ pointer: 'K1' });
    const textarea = /** @type {HTMLTextAreaElement} */ (one('textarea'));
    textarea.value = 'open the shutter';
    /** @type {HTMLButtonElement} */ (one('.op-send-btn')).click();

    const callbacks = transport.sendPrompt.mock.calls[0][2];
    callbacks.onError(transportError(409, 'handoff_needs_interrupt'));

    expect(textOf('.op-handoff-message')).toBe('The agent may still be working.');
    // The prompt never ran, so neither its bubble nor its text is lost.
    expect(logEntries()).toEqual([]);
    expect(textarea.value).toBe('open the shutter');
  });

  test('a 409 held-elsewhere from the chat endpoint reads exactly as the hand-off one', async () => {
    await mountChat({ pointer: 'K1' });
    const textarea = /** @type {HTMLTextAreaElement} */ (one('textarea'));
    textarea.value = 'status?';
    /** @type {HTMLButtonElement} */ (one('.op-send-btn')).click();

    const callbacks = transport.sendPrompt.mock.calls[0][2];
    callbacks.onError(transportError(409, 'session_attached_elsewhere'));

    // One slug, one sentence, whichever endpoint answered it — a prompt
    // refused because another tab holds the session is the same fact as a
    // hand-off refused for it, and a second phrasing would read as a second
    // problem.
    expect(textOf('.op-handoff-message')).toBe('This session is in use in another tab.');
    expect(/** @type {HTMLButtonElement} */ (one('.op-handoff-action')).hidden).toBe(true);
    expect(logEntries()).toEqual([]);
    expect(textarea.value).toBe('status?');
  });

  test('a terminated chat keeps its resend notice rather than the overlay', async () => {
    await mountChat({ pointer: 'K1' });
    const textarea = /** @type {HTMLTextAreaElement} */ (one('textarea'));
    textarea.value = 'status?';
    /** @type {HTMLButtonElement} */ (one('.op-send-btn')).click();

    const callbacks = transport.sendPrompt.mock.calls[0][2];
    callbacks.onError(transportError(409, 'chat_terminated'));
    callbacks.onClose();

    // The one useful answer to this slug is the notice: send it again. An
    // overlay would take the console away and offer a retry of the wrong
    // thing — and it would leave the input disabled, so there would be no
    // sending it again.
    expect(textOf('.op-system')).toBe(transportNotice(transportError(409, 'chat_terminated')));
    expect(/** @type {HTMLElement} */ (one('.op-handoff')).hidden).toBe(true);
    expect(/** @type {HTMLTextAreaElement} */ (one('textarea')).disabled).toBe(false);
  });

  test('an ordinary transport failure reads as a system notice, and the notice is published for the screen reader', async () => {
    await mountChat({ pointer: 'K1' });
    const bus = await busModule();
    /** @type {string[]} */
    const published = [];
    bus.onChat('notice', ({ text }) => published.push(text));
    const textarea = /** @type {HTMLTextAreaElement} */ (one('textarea'));
    textarea.value = 'status?';
    /** @type {HTMLButtonElement} */ (one('.op-send-btn')).click();

    const callbacks = transport.sendPrompt.mock.calls[0][2];
    const err = new Error('network down');
    callbacks.onError(err);

    expect(textOf('.op-system')).toBe(transportNotice(err));
    expect(published).toEqual([transportNotice(err)]);
    expect(/** @type {HTMLElement} */ (one('.op-handoff')).hidden).toBe(true);
    // No frame of the turn arrived, so its bubble goes and its text comes back.
    expect(logEntries()).toEqual([]);
    expect(textarea.value).toBe('status?');
  });
});

describe('a prompt that never reached the agent', () => {
  test.each([
    ['another turn is already running', transportError(409, 'turn_in_progress')],
    ['the command is not offered', transportError(400, 'command_not_available')],
    ['the server failed', transportError(500)],
    ['the network failed', new Error('network down')],
  ])('%s: the bubble goes, the text comes back, and the reason shows', async (_why, err) => {
    await mountChat({ pointer: 'K1' });
    const textarea = /** @type {HTMLTextAreaElement} */ (one('textarea'));
    textarea.value = 'open the shutter';
    /** @type {HTMLButtonElement} */ (one('.op-send-btn')).click();
    expect(logEntries()).toEqual(['open the shutter']);
    expect(textarea.value).toBe('');

    const callbacks = transport.sendPrompt.mock.calls[0][2];
    callbacks.onError(err);
    callbacks.onClose();

    expect(logEntries()).toEqual([]);
    expect(textarea.value).toBe('open the shutter');
    expect(textarea.disabled).toBe(false);
    expect(textOf('.op-system')).toBe(transportNotice(err));
  });

  test('a failure after the turn started keeps the bubble: the agent has the prompt', async () => {
    await mountChat({ pointer: 'K1' });
    const textarea = /** @type {HTMLTextAreaElement} */ (one('textarea'));
    textarea.value = 'open the shutter';
    /** @type {HTMLButtonElement} */ (one('.op-send-btn')).click();

    const callbacks = transport.sendPrompt.mock.calls[0][2];
    callbacks.onEvent({ type: 'turn_start', prompt: 'open the shutter', seq: 1 });
    callbacks.onError(new Error('network down'));
    callbacks.onClose();

    expect(logEntries()).toEqual(['open the shutter']);
    expect(textarea.value).toBe('');
  });
});

describe('a message sent during a turn', () => {
  const textarea = () => /** @type {HTMLTextAreaElement} */ (one('textarea'));
  const queueRows = () =>
    /** @type {HTMLElement[]} */ ([...container.querySelectorAll('.op-queued')]);
  const action = () => /** @type {HTMLButtonElement} */ (one('.op-queued-action'));
  /** @param {string} text - type *text* and press Enter */
  const type = (text) => {
    textarea().value = text;
    textarea().dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', cancelable: true }));
  };
  /** @param {number} n - the callbacks of the nth prompt sent */
  const turn = (n) => transport.sendPrompt.mock.calls[n][2];
  const settle = async () => {
    for (let i = 0; i < 5; i += 1) await Promise.resolve();
  };
  /** @param {string} id @param {string} text @param {string} [state] */
  const item = (id, text, state = 'queued') => ({ id, text, state });
  /** The queue as the server sends it on the running turn's stream. */
  const serverQueue = (/** @type {any[]} */ items, /** @type {any} */ delivered = null) =>
    turn(0).onEvent({ type: 'queue', items, ...(delivered ? { delivered } : {}) });
  /** @param {string} kind - a card of *kind* opens on the running turn */
  const card = (kind) =>
    turn(0).onEvent({
      type: 'permission_request',
      request_id: 'req-1',
      kind,
      tool_name: 'Channel write',
      tool_name_raw: 'mcp__controls__channel_write',
      tool_use_id: 't1',
      input: kind === 'question' ? { questions: [] } : { channel: 'SR:C01:HCM1', value: 1 },
      reason: null,
      can_allow_session: false,
    });

  // A card left waiting keeps its count in the page title, which the next
  // test's console would then take for the title's base.
  afterEach(() => transport.sendPrompt.mock.calls[0]?.[2].onClose());

  /** Mount on K1 with a turn running, then press Enter on *follow*. */
  async function sentDuringTurn(follow = 'and the tunes?') {
    await mountChat({ pointer: 'K1' });
    type('read the orbit');
    turn(0).onEvent({ type: 'turn_start', prompt: 'read the orbit', seq: 1 });
    type(follow);
    await settle();
  }

  test('the box stays open while a turn runs, and Enter queues on the server', async () => {
    await sentDuringTurn();

    expect(textarea().disabled).toBe(false);
    expect(/** @type {HTMLButtonElement} */ (one('.op-session-new')).disabled).toBe(true);
    expect(transport.sendPrompt).toHaveBeenCalledTimes(1);
    expect(transport.queuePrompt).toHaveBeenCalledWith('K1', 'and the tunes?');
    expect(textarea().value).toBe('');
    // Not in the conversation until the agent has it.
    expect(logEntries()).toEqual(['read the orbit']);
  });

  test('the queue the server sends is drawn above the composer, a row per message', async () => {
    await sentDuringTurn();
    serverQueue([item('a', 'and the tunes?'), item('b', 'and the chromaticity')]);

    expect(queueRows().map((row) => row.querySelector('.op-queued-text')?.textContent)).toEqual([
      'and the tunes?',
      'and the chromaticity',
    ]);
    expect(textOf('.op-queued-label')).toBe('Queued · sent after the current step');
    expect(one('.op-queue')?.nextElementSibling).toBe(one('.op-input-area'));
  });

  test('a message the agent takes in joins the log where it reached it, and the turn goes on', async () => {
    await sentDuringTurn();
    serverQueue([item('a', 'and the tunes?')]);
    turn(0).onEvent({ type: 'text', content: 'Reading the orbit.' });
    serverQueue([], { id: 'a', text: 'and the tunes?' });
    turn(0).onEvent({ type: 'text', content: 'And the tunes.' });

    expect(queueRows()).toHaveLength(0);
    expect(logEntries()).toEqual([
      'read the orbit',
      'Reading the orbit.',
      'and the tunes?',
      'And the tunes.',
    ]);
    // One turn throughout: nothing was sent as a prompt of its own.
    expect(transport.sendPrompt).toHaveBeenCalledTimes(1);
    expect(one('.op-stop-btn')).not.toBeNull();
  });

  test('the end of the turn sends nothing from this tab', async () => {
    await sentDuringTurn();
    serverQueue([item('a', 'and the tunes?')]);
    turn(0).onClose();
    await settle();

    expect(transport.sendPrompt).toHaveBeenCalledTimes(1);
  });

  test.each([
    ['question', 'Queued · sent after the question is answered', 'Interrupt and ask now'],
    ['tool', 'Queued · sent after the decision on the card', 'Deny and send'],
    ['plan', 'Queued · sent after the decision on the plan', 'Keep planning and send'],
  ])('while a %s card waits, Enter queues and the labels say what holds it', async (kind, l, a) => {
    await mountChat({ pointer: 'K1' });
    type('correct the orbit');
    turn(0).onEvent({ type: 'turn_start', prompt: 'correct the orbit', seq: 1 });
    card(kind);
    type('use the slow correctors');
    await settle();
    serverQueue([item('a', 'use the slow correctors')]);

    // Enter in the composer answered nothing: the card still waits.
    expect(transport.queuePrompt).toHaveBeenCalledWith('K1', 'use the slow correctors');
    expect(container.querySelector('.op-card[data-state="pending"]')).not.toBeNull();
    expect(textOf('.op-queued-label')).toBe(l);
    expect(action().textContent).toBe(a);
  });

  test('the interrupt asks the server to stop the turn and answer the queue', async () => {
    const abort = vi.fn();
    transport.sendPrompt.mockReturnValue({ abort, aborted: false });
    await sentDuringTurn();
    serverQueue([item('a', 'and the tunes?')]);

    action().click();
    expect(action().disabled).toBe(true);
    expect(action().textContent).toBe('Interrupting…');
    await settle();

    expect(transport.interrupt).toHaveBeenCalledWith(
      'K1',
      expect.objectContaining({ sendQueued: true, turn: 1 })
    );
    // The stream is left to close by itself, and the agent has the message:
    // this tab sends nothing more.
    expect(abort).not.toHaveBeenCalled();
    expect(transport.sendPrompt).toHaveBeenCalledTimes(1);
  });

  test('a failed interrupt leaves the message waiting and the button usable', async () => {
    transport.interrupt.mockRejectedValue(new Error('network down'));
    await sentDuringTurn();
    serverQueue([item('a', 'and the tunes?')]);
    action().click();
    await settle();

    expect(action().disabled).toBe(false);
    expect(action().textContent).toBe('Interrupt and ask now');
    expect(textOf('.op-queued-text')).toBe('and the tunes?');
    expect(textOf('.op-system')).toBe(stopNotice(new Error('network down')));
  });

  test('take-back puts the text back in the box, ahead of what was typed since', async () => {
    transport.takeBackQueued.mockResolvedValue(item('a', 'and the tunes?'));
    await sentDuringTurn();
    serverQueue([item('a', 'and the tunes?')]);
    textarea().value = 'half a thought';
    /** @type {HTMLButtonElement} */ (one('.op-queued-remove')).click();
    await settle();

    expect(transport.takeBackQueued).toHaveBeenCalledWith('K1', 'a');
    expect(textarea().value).toBe('and the tunes?\nhalf a thought');
  });

  test('Stop holds the queue back and returns what was waiting to the box', async () => {
    transport.takeBackQueued.mockResolvedValue(item('a', 'and the tunes?', 'held'));
    await sentDuringTurn();
    serverQueue([item('a', 'and the tunes?')]);
    /** @type {HTMLButtonElement} */ (one('.op-stop-btn')).click();
    await settle();
    turn(0).onClose();
    await settle();

    // A plain interrupt: the server holds the queue back.
    expect(transport.interrupt).toHaveBeenCalledWith(
      'K1',
      expect.objectContaining({ sendQueued: false, turn: 1 })
    );
    expect(transport.takeBackQueued).toHaveBeenCalledWith('K1', 'a');
    expect(textarea().value).toBe('and the tunes?');
    expect(transport.sendPrompt).toHaveBeenCalledTimes(1);
  });

  test('a held message stays listed as not sent, and Send sends it', async () => {
    transport.takeBackQueued.mockResolvedValue(item('a', 'and the tunes?', 'held'));
    await sentDuringTurn();
    serverQueue([item('a', 'and the tunes?', 'held')]);
    turn(0).onClose();
    await settle();

    expect(queueRows()[0].dataset.state).toBe('held');
    expect(textOf('.op-queued-label')).toBe('Not sent · the turn ended first');
    expect(action().textContent).toBe('Send');
    action().click();
    await settle();

    expect(transport.sendPrompt).toHaveBeenCalledTimes(2);
    expect(transport.sendPrompt.mock.calls[1].slice(0, 2)).toEqual(['K1', 'and the tunes?']);
  });

  test('a turn that ended while the message was on its way gets it as its next prompt', async () => {
    transport.queuePrompt.mockRejectedValue(transportError(409, 'no_turn_running'));
    await sentDuringTurn();

    expect(transport.sendPrompt).toHaveBeenCalledTimes(2);
    expect(transport.sendPrompt.mock.calls[1].slice(0, 2)).toEqual(['K1', 'and the tunes?']);
  });

  test('a message the server could not queue returns to the box with a notice', async () => {
    transport.queuePrompt.mockRejectedValue(transportError(503));
    await sentDuringTurn();

    expect(textarea().value).toBe('and the tunes?');
    expect(textOf('.op-system')).toBe(transportNotice(transportError(503)));
  });

  test("a prompt another tab's turn got ahead of is queued, not drawn as sent", async () => {
    await mountChat({ pointer: 'K1' });
    type('read the orbit');
    turn(0).onQueued(item('a', 'read the orbit'));
    turn(0).onClose();
    await settle();

    expect(logEntries()).toEqual([]);
    expect(textarea().value).toBe('');
  });

  test('a switch to another session clears the view: the queue stays with its session', async () => {
    await sentDuringTurn();
    serverQueue([item('a', 'and the tunes?')]);
    const pointer =
      await import('../../../src/osprey/interfaces/web_terminal/static/js/session-pointer.js');
    pointer.setPointer('K2');
    await settle();

    expect(queueRows()).toHaveLength(0);
    expect(textarea().value).toBe('');
    expect(transport.sendPrompt).toHaveBeenCalledTimes(1);
  });

  test('a file attached during a turn goes with the queued message', async () => {
    await mountChat({ pointer: 'K1' });
    type('read the orbit');
    turn(0).onEvent({ type: 'turn_start', prompt: 'read the orbit', seq: 1 });
    const picker = /** @type {HTMLInputElement} */ (one('input[type="file"]'));
    const file = new File([new Uint8Array(10)], 'shot.png', { type: 'image/png' });
    Object.defineProperty(picker, 'files', { value: [file], configurable: true });
    picker.dispatchEvent(new Event('change'));
    await settle();
    type('what is in this?');
    await settle();

    const queued = transport.queuePrompt.mock.calls[0][1];
    expect(queued).toContain('what is in this?');
    expect(queued).toContain('/store/b1-shot.png');
    expect(container.querySelectorAll('.op-attach-chip')).toHaveLength(0);
    // The files are not drawn on the bubble of the prompt before it.
    expect(logEntries()).toEqual(['read the orbit']);
  });

  test('a slash command sent during a turn stays in the box, with the reason', async () => {
    await sentDuringTurn('/diagnose');

    expect(transport.queuePrompt).not.toHaveBeenCalled();
    expect(textarea().value).toBe('/diagnose');
    expect(textOf('.op-system')).toBe(
      'A slash command runs between turns. Send it when the agent has finished.'
    );
    expect(transport.sendPrompt).toHaveBeenCalledTimes(1);
  });
});

describe('the queue on the live feed', () => {
  const feed = (/** @type {Record<string, any>} */ frame) =>
    transport.followChat.mock.calls.at(-1)?.[1].onEvent(frame);
  const settle = async () => {
    for (let i = 0; i < 5; i += 1) await Promise.resolve();
  };
  const labels = () =>
    [...container.querySelectorAll('.op-queued-label')].map((el) => el.textContent);

  test('a tab that opens on a session shows the queue its snapshot carries', async () => {
    await mountChat({ pointer: 'K1' });
    feed({
      type: 'hello',
      seq: 3,
      in_flight: true,
      pending: [],
      queued: [{ id: 'a', text: 'and the tunes?', state: 'queued' }],
    });

    expect(textOf('.op-queued-text')).toBe('and the tunes?');
    expect(labels()).toEqual(['Queued · sent after the current step']);
  });

  test('a queue frame from another tab is drawn here, and its take-back there empties it', async () => {
    await mountChat({ pointer: 'K1' });
    feed({ type: 'hello', seq: 3, in_flight: true, pending: [], queued: [] });
    feed({ type: 'queue', seq: 4, items: [{ id: 'a', text: 'and the tunes?', state: 'queued' }] });
    expect(textOf('.op-queued-text')).toBe('and the tunes?');

    feed({ type: 'queue', seq: 5, items: [] });
    expect(container.querySelectorAll('.op-queued')).toHaveLength(0);
  });

  test('with no agent running, a message the last one never took in is shown as not sent', async () => {
    transport.fetchQueue.mockResolvedValue([{ id: 'a', text: 'and the tunes?', state: 'held' }]);
    await mountChat({ pointer: 'K1' });
    transport.followChat.mock.calls.at(-1)?.[1].onNoAgent(null);
    await settle();

    expect(transport.fetchQueue).toHaveBeenCalledWith('K1');
    expect(labels()).toEqual(['Not sent · the turn ended first']);
    expect(textOf('.op-queued-action')).toBe('Send');
  });
});

describe('following a turn on the live feed', () => {
  /** The callbacks of the feed the console opened last. */
  const feedCallbacks = () => transport.followChat.mock.calls.at(-1)?.[1];

  /** @param {Record<string, any>} frame - hand one frame to the live feed */
  const feed = (frame) => feedCallbacks().onEvent(frame);

  /** Whether the console shows a turn running: Stop in place of Send (the box stays open). */
  const busy = () => {
    const stop = /** @type {HTMLButtonElement} */ (one('.op-stop-btn'));
    const send = /** @type {HTMLButtonElement} */ (one('.op-send-btn'));
    return !stop.hidden && send.hidden;
  };

  /** Let the transcript re-read that a frame started settle. */
  const settle = async () => {
    for (let i = 0; i < 5; i += 1) await Promise.resolve();
  };

  const agentEntries = () => container.querySelectorAll('.op-entry.assistant');

  /** A turn the transcript shows finished. */
  const finished = (/** @type {string} */ prompt, /** @type {string} */ answer) => [
    { role: 'user', content: prompt },
    {
      role: 'assistant',
      content: answer,
      events: [
        { type: 'text', content: answer },
        { type: 'result', ends_turn: true, is_error: false, duration_ms: 2000 },
      ],
    },
  ];

  test('a snapshot that says nothing runs ends a turn whose end the feed missed', async () => {
    await mountChat({ pointer: 'K1' });
    feed({ type: 'hello', seq: 0, in_flight: false, pending: [] });
    feed({ type: 'turn_start', prompt: 'read the orbit', seq: 1 });
    feed({ type: 'text', content: 'Reading.', seq: 2 });
    expect(busy()).toBe(true);

    // The feed dropped, and the turn's result went by while it was down.
    transport.fetchHistory.mockResolvedValue(finished('read the orbit', 'It is flat.'));
    feed({ type: 'hello', seq: 6, in_flight: false, pending: [] });
    await settle();

    expect(busy()).toBe(false);
    expect(/** @type {HTMLTextAreaElement} */ (one('textarea')).disabled).toBe(false);
    // The transcript has the turn whole.
    expect(logEntries()).toEqual(['read the orbit', 'It is flat.']);
  });

  test('the feed finding no agent ends a turn it was following', async () => {
    await mountChat({ pointer: 'K1' });
    feed({ type: 'hello', seq: 0, in_flight: false, pending: [] });
    feed({ type: 'turn_start', prompt: 'read the orbit', seq: 1 });
    expect(busy()).toBe(true);

    feedCallbacks().onNoAgent();
    await settle();

    expect(busy()).toBe(false);
  });

  test('a turn that starts while an earlier one still shows running draws as a turn of its own', async () => {
    await mountChat({ pointer: 'K1' });
    feed({ type: 'hello', seq: 0, in_flight: false, pending: [] });
    feed({ type: 'turn_start', prompt: 'read the orbit', seq: 1 });
    feed({ type: 'text', content: 'Reading.', seq: 2 });
    // That turn's result never arrived; the next turn starts.
    feed({ type: 'turn_start', prompt: 'and the tunes?', seq: 9 });
    feed({ type: 'text', content: 'Tunes are nominal.', seq: 10 });

    expect(logEntries()).toEqual([
      'read the orbit',
      'Reading.',
      'and the tunes?',
      'Tunes are nominal.',
    ]);
    expect(agentEntries()).toHaveLength(2);
    expect(busy()).toBe(true);

    // It ends: the transcript is read again, for the turn whose end was missed.
    transport.fetchHistory.mockResolvedValue([
      ...finished('read the orbit', 'It is flat.'),
      ...finished('and the tunes?', 'Tunes are nominal.'),
    ]);
    feed({ type: 'result', ends_turn: true, is_error: false, duration_ms: 1000, seq: 11 });
    await settle();

    expect(transport.fetchHistory).toHaveBeenCalledTimes(2);
    expect(logEntries()).toEqual([
      'read the orbit',
      'It is flat.',
      'and the tunes?',
      'Tunes are nominal.',
    ]);
  });

  test('a reload mid-turn continues the turn the transcript left open', async () => {
    transport.fetchHistory.mockResolvedValue([
      { role: 'user', content: 'read the orbit' },
      { role: 'assistant', content: 'Reading.', events: [{ type: 'text', content: 'Reading.' }] },
    ]);
    await mountChat({ pointer: 'K1' });
    feed({ type: 'hello', seq: 4, in_flight: true, pending: [] });
    expect(busy()).toBe(true);

    feed({ type: 'text', content: 'It is flat.', seq: 5 });

    expect(agentEntries()).toHaveLength(1);
    expect(logEntries()).toEqual(['read the orbit', 'Reading.', 'It is flat.']);

    transport.fetchHistory.mockResolvedValue(finished('read the orbit', 'Reading. It is flat.'));
    feed({ type: 'result', ends_turn: true, is_error: false, duration_ms: 3000, seq: 6 });
    await settle();

    expect(busy()).toBe(false);
    expect(container.querySelectorAll('.op-footer')).toHaveLength(1);
  });

  test('a turn the transcript left open, with nothing running, is read again and closed', async () => {
    transport.fetchHistory.mockResolvedValueOnce([
      { role: 'user', content: 'read the orbit' },
      { role: 'assistant', content: 'Reading.', events: [{ type: 'text', content: 'Reading.' }] },
    ]);
    await mountChat({ pointer: 'K1' });
    expect(container.querySelector('.op-footer')).toBeNull();

    // The turn ended between the transcript read and the feed's snapshot.
    transport.fetchHistory.mockResolvedValue(finished('read the orbit', 'It is flat.'));
    feed({ type: 'hello', seq: 7, in_flight: false, pending: [] });
    await settle();

    expect(transport.fetchHistory).toHaveBeenCalledTimes(2);
    expect(logEntries()).toEqual(['read the orbit', 'It is flat.']);
    expect(container.querySelectorAll('.op-footer')).toHaveLength(1);
    expect(busy()).toBe(false);
  });

  test('a reconnect that missed frames of the running turn redraws it from the transcript, then carries on live', async () => {
    await mountChat({ pointer: 'K1' });
    feed({ type: 'hello', seq: 0, in_flight: false, pending: [] });
    feed({ type: 'turn_start', prompt: 'write the corrector', seq: 1 });
    feed({ type: 'text', content: 'Writing it.', seq: 2 });

    // While the feed was down the agent called a tool, which now waits on the operator.
    const call = {
      type: 'tool_use',
      tool_name: 'Execute',
      tool_name_raw: 'mcp__python__execute',
      tool_use_id: 't1',
      input: { code: 'print(1)' },
    };
    transport.fetchHistory.mockResolvedValue([
      { role: 'user', content: 'write the corrector' },
      {
        role: 'assistant',
        content: 'Writing it.',
        events: [{ type: 'text', content: 'Writing it.' }, call],
      },
    ]);
    const ask = {
      type: 'permission_request',
      request_id: 'req-1',
      kind: 'tool',
      tool_name: 'Execute',
      tool_name_raw: 'mcp__python__execute',
      tool_use_id: 't1',
      input: call.input,
      reason: null,
      can_allow_session: false,
      seq: 4,
    };
    feed({ type: 'hello', seq: 4, in_flight: true, pending: [ask] });
    await settle();

    expect(transport.fetchHistory).toHaveBeenCalledTimes(2);
    expect(container.querySelectorAll('.op-tool')).toHaveLength(1);
    expect(container.querySelectorAll('.op-approval')).toHaveLength(1);
    expect(busy()).toBe(true);

    feed({ type: 'text', content: 'Done.', seq: 5 });
    expect(agentEntries()).toHaveLength(1);
    expect(logEntries()).toEqual(['write the corrector', 'Writing it.', 'Done.']);
  });

  test('a reconnect that missed nothing keeps drawing the turn as it was', async () => {
    await mountChat({ pointer: 'K1' });
    feed({ type: 'hello', seq: 0, in_flight: false, pending: [] });
    feed({ type: 'turn_start', prompt: 'read the orbit', seq: 1 });
    feed({ type: 'text', content: 'Reading.', seq: 2 });

    feed({ type: 'hello', seq: 2, in_flight: true, pending: [] });
    await settle();

    expect(transport.fetchHistory).toHaveBeenCalledTimes(1);
    expect(busy()).toBe(true);
    feed({ type: 'text', content: 'It is flat.', seq: 3 });
    expect(logEntries()).toEqual(['read the orbit', 'Reading.', 'It is flat.']);
  });

  /** Put one file in the composer's tray, as the picker hands it over. */
  const attachFile = (/** @type {string} */ name) => {
    const picker = /** @type {HTMLInputElement} */ (one('input[type="file"]'));
    const file = new File([new Uint8Array(10)], name, { type: 'image/png' });
    Object.defineProperty(picker, 'files', { value: [file], configurable: true });
    picker.dispatchEvent(new Event('change'));
  };

  /** The names on the chips in the composer's tray. */
  const trayNames = () =>
    [...container.querySelectorAll('.op-attach-chip-name')].map((el) => el.textContent);

  test('a re-read of the same conversation keeps the files waiting in the tray', async () => {
    await mountChat({ pointer: 'K1' });
    feed({ type: 'hello', seq: 0, in_flight: false, pending: [] });
    attachFile('shot.png');
    await settle();
    expect(trayNames()).toEqual(['shot.png']);

    // Another tab's turn runs, and its end goes by while the feed is down.
    feed({ type: 'turn_start', prompt: 'read the orbit', seq: 1 });
    transport.fetchHistory.mockResolvedValue(finished('read the orbit', 'It is flat.'));
    feed({ type: 'hello', seq: 6, in_flight: false, pending: [] });
    await settle();

    // The log was read again from the transcript; the unsent file stays.
    expect(logEntries()).toEqual(['read the orbit', 'It is flat.']);
    expect(trayNames()).toEqual(['shot.png']);
    expect(transport.removeChatAttachment).not.toHaveBeenCalled();
  });

  test('"New conversation" empties the tray and removes its files', async () => {
    await mountChat({ pointer: 'K1' });
    attachFile('shot.png');
    await settle();

    await clickNew();
    await settle();

    expect(trayNames()).toEqual([]);
    expect(transport.removeChatAttachment).toHaveBeenCalledTimes(1);
    expect(transport.removeChatAttachment.mock.calls[0][0]).toBe('K1');
  });

  test('a switch to another conversation empties the tray and removes its files', async () => {
    await mountChat({ pointer: 'K1' });
    attachFile('shot.png');
    await settle();
    const pointer =
      await import('../../../src/osprey/interfaces/web_terminal/static/js/session-pointer.js');

    pointer.setPointer('K2');
    await settle();

    expect(trayNames()).toEqual([]);
    expect(transport.removeChatAttachment).toHaveBeenCalledTimes(1);
    expect(transport.removeChatAttachment.mock.calls[0][0]).toBe('K1');
  });
});

describe('Stop', () => {
  const stopBtn = () => /** @type {HTMLButtonElement} */ (one('.op-stop-btn'));
  /** Whether the console shows a turn running, with a Stop that takes a press. */
  const running = () => !stopBtn().hidden && !stopBtn().disabled;
  const notices = () => [...container.querySelectorAll('.op-system')].map((el) => el.textContent);
  const settle = async () => {
    for (let i = 0; i < 10; i += 1) await Promise.resolve();
  };
  /** One frame on the feed this tab follows. @param {Record<string, any>} frame */
  const feed = (frame) => transport.followChat.mock.calls.at(-1)?.[1].onEvent(frame);
  /** The callbacks of the prompt this tab sent last. */
  const sent = () => transport.sendPrompt.mock.calls.at(-1)?.[2];
  /** The turns the stops so far were meant for, in order. */
  const asked = () => transport.interrupt.mock.calls.map((call) => call[1].turn);
  /** An interrupt the server never answers; the signal of the request. */
  const hangs = () => transport.interrupt.mockReturnValue(new Promise(() => {}));
  const signal = (/** @type {number} */ n) => transport.interrupt.mock.calls[n][1].signal;

  /** Send a prompt from this tab. Its turn has not started yet. */
  async function send() {
    const abort = vi.fn();
    transport.sendPrompt.mockReturnValue({ abort, aborted: false });
    await mountChat({ pointer: 'K1' });
    /** @type {HTMLTextAreaElement} */ (one('textarea')).value = 'ramp the magnets';
    /** @type {HTMLButtonElement} */ (one('.op-send-btn')).click();
    return abort;
  }

  const TURN = { type: 'turn_start', prompt: 'ramp the magnets', seq: 7 };
  const RESULT = { type: 'result', ends_turn: true, is_error: false, duration_ms: 1, seq: 9 };

  /**
   * The two ways a tab shows turn 7: it sent the prompt, or it follows the turn
   * on the feed. `end` is the turn's end as that tab hears it.
   */
  const tabs = [
    {
      tab: 'the tab that sent the turn',
      async start() {
        const abort = await send();
        sent().onEvent(TURN);
        return {
          abort,
          end() {
            sent().onEvent(RESULT);
            sent().onClose();
          },
        };
      },
    },
    {
      tab: 'a tab that follows the turn',
      async start() {
        await mountChat({ pointer: 'K1' });
        feed({ type: 'hello', seq: 8, turn: 7, in_flight: true, pending: [] });
        return { abort: vi.fn(), end: () => feed(RESULT) };
      },
    },
  ];

  describe.each(tabs)('$tab', ({ start }) => {
    test.each([
      ['the agent refused it', () => transportError(502, 'interrupt_failed')],
      ['the server failed', () => transportError(500)],
      ['the network failed', () => new TypeError('Failed to fetch')],
    ])('%s: keeps following, says so, and Stop asks again', async (_why, failure) => {
      const err = failure();
      transport.interrupt.mockRejectedValue(err);
      const { abort } = await start();
      stopBtn().click();
      await settle();

      expect(running()).toBe(true);
      expect(stopBtn().hasAttribute('aria-busy')).toBe(false);
      expect(abort).not.toHaveBeenCalled();
      expect(notices()).toEqual([stopNotice(err)]);

      stopBtn().click();
      await settle();
      expect(asked()).toEqual([7, 7]);
    });

    test('no answer by the deadline: says it is not known, and drops the request', async () => {
      hangs();
      const { abort } = await start();
      vi.useFakeTimers();
      stopBtn().click();
      await vi.advanceTimersByTimeAsync(9_900);
      expect(notices()).toEqual([]);
      expect(stopBtn().getAttribute('aria-busy')).toBe('true');

      await vi.advanceTimersByTimeAsync(200);
      expect(notices()).toEqual([stopNotice(new Error('no answer'))]);
      expect(signal(0).aborted).toBe(true);
      expect(running()).toBe(true);
      expect(stopBtn().hasAttribute('aria-busy')).toBe(false);
      expect(abort).not.toHaveBeenCalled();

      stopBtn().click();
      expect(asked()).toEqual([7, 7]);
    });

    test('taken: the turn shows running until its end arrives', async () => {
      const { abort, end } = await start();
      stopBtn().click();
      await settle();

      expect(running()).toBe(true);
      expect(stopBtn().getAttribute('aria-busy')).toBe('true');
      expect(abort).not.toHaveBeenCalled();
      expect(notices()).toEqual([]);

      end();
      await settle();
      expect(stopBtn().hidden).toBe(true);
      expect(/** @type {HTMLElement} */ (one('.op-send-btn')).hidden).toBe(false);
      expect(stopBtn().hasAttribute('aria-busy')).toBe(false);
      expect(notices()).toEqual([]);
    });

    test('the turn ends first: the request is dropped, and nothing more is sent or said', async () => {
      hangs();
      const { end } = await start();
      vi.useFakeTimers();
      stopBtn().click();
      end();
      expect(signal(0).aborted).toBe(true);

      // Another turn starts, and the deadline of that stop goes by.
      feed({ type: 'turn_start', prompt: 'and the tunes?', seq: 10 });
      await vi.advanceTimersByTimeAsync(20_000);
      expect(running()).toBe(true);
      expect(asked()).toEqual([7]);
      expect(notices()).toEqual([]);

      stopBtn().click();
      expect(asked()).toEqual([7, 10]);
    });
  });

  test('the notice outlives the log being drawn again when the feed comes back', async () => {
    const err = new TypeError('Failed to fetch');
    transport.interrupt.mockRejectedValue(err);
    await tabs[1].start();
    stopBtn().click();
    await settle();
    // Frames of the same turn went by while the network was down.
    feed({ type: 'hello', seq: 20, turn: 7, in_flight: true, pending: [] });
    await settle();
    expect(transport.fetchHistory).toHaveBeenCalledTimes(2);
    expect(notices()).toEqual([stopNotice(err)]);

    // It belongs to the running turn: the transcript of the finished one is clean.
    feed({ ...RESULT, seq: 21 });
    await settle();
    expect(notices()).toEqual([]);
  });

  test("losing the turn's own stream is not its end: the stop stays on its way", async () => {
    hangs();
    await tabs[0].start();
    vi.useFakeTimers();
    stopBtn().click();
    sent().onError(new TypeError('network error'));
    sent().onClose();
    expect(signal(0).aborted).toBe(false);

    // The feed shows the same turn still running, and the stop had no answer.
    feed({ type: 'hello', seq: 8, turn: 7, in_flight: true, pending: [] });
    await vi.advanceTimersByTimeAsync(10_100);
    expect(running()).toBe(true);
    expect(notices().at(-1)).toBe(stopNotice(new Error('no answer')));
  });

  test('pressed before the turn starts: the prompt is withdrawn', async () => {
    const abort = await send();
    stopBtn().click();
    await settle();

    expect(asked()).toEqual([null]);
    expect(abort).toHaveBeenCalledTimes(1);
  });

  test('a move to another session drops the stop', async () => {
    hangs();
    await tabs[1].start();
    stopBtn().click();
    const pointer =
      await import('../../../src/osprey/interfaces/web_terminal/static/js/session-pointer.js');
    pointer.setPointer('K2');
    await settle();

    expect(signal(0).aborted).toBe(true);
    expect(notices()).toEqual([]);
  });
});

describe('following a sent turn', () => {
  test('the reply to a prompt sent into a full log stays on screen', async () => {
    await mountChat({ pointer: 'K1' });
    // happy-dom lays nothing out: give the log a 300px window over 100px rows.
    const log = /** @type {HTMLElement} */ (one('.op-messages'));
    const height = () => log.children.length * 100;
    let top = 0;
    Object.defineProperties(log, {
      clientHeight: { get: () => 300 },
      scrollHeight: { get: height },
      scrollTop: {
        get: () => top,
        set: (value) => {
          top = Math.max(0, Math.min(value, height() - 300));
        },
      },
    });
    // An earlier exchange already fills the window.
    for (let i = 0; i < 5; i += 1) log.append(document.createElement('div'));

    const textarea = /** @type {HTMLTextAreaElement} */ (one('textarea'));
    textarea.value = 'Now give me a full correlation plot';
    /** @type {HTMLButtonElement} */ (one('.op-send-btn')).click();
    transport.sendPrompt.mock.calls[0][2].onEvent({ type: 'text', content: 'Here it is.' });

    expect(log.scrollHeight - log.scrollTop - log.clientHeight).toBe(0);
  });
});

describe('started commands', () => {
  const MAGNET = { label: 'magnet_scan.py', command: 'python magnet_scan.py -s 3' };

  afterEach(async () => {
    // A question left up would answer the next test's Escape: take it down
    // through the module instance this test's chat.js raised it with.
    const confirm =
      await import('../../../src/osprey/interfaces/web_terminal/static/js/posture-confirm.js');
    confirm.dismissConfirm();
  });

  /**
   * The refusal the hand-off answers when stopping the agent would end commands it started.
   * @param {{label: string, command: string}[] | undefined} commands
   */
  function startedRefusal(commands) {
    const err = /** @type {Error & { status: number, slug: string, commands?: any }} */ (
      transportError(409, 'handoff_started_commands')
    );
    if (commands) err.commands = commands;
    return err;
  }

  /** Let a click's hand-off request and its answer settle. */
  async function settle() {
    for (let i = 0; i < 8; i += 1) await Promise.resolve();
  }

  /** The question while it is up; one on its way out carries `data-closing`. */
  const dialog = () => document.querySelector('.posture-modal-overlay:not([data-closing])');
  const dialogTitle = () => document.querySelector('.posture-modal-title')?.textContent ?? '';
  /** @param {string} selector */
  const dialogButton = (selector) =>
    /** @type {HTMLButtonElement} */ (document.querySelector(selector));

  test('a stop refused for started commands asks, and "Stop both" re-sends with end_started', async () => {
    transport.requestHandoff.mockRejectedValueOnce(startedRefusal([MAGNET]));
    await mountChat({ pointer: 'K1' });

    await chat.enterFromTerminal({ interrupt: true });

    expect(textOf('.op-handoff-message')).toBe(
      'The agent started a command that is still running.'
    );
    expect(dialog()).not.toBeNull();
    expect(dialogTitle()).toBe('This also ends magnet_scan.py.');
    expect(document.activeElement).toBe(dialogButton('.posture-modal-cancel'));

    dialogButton('.posture-modal-confirm').click();
    await settle();

    expect(transport.requestHandoff).toHaveBeenCalledTimes(2);
    expect(transport.requestHandoff).toHaveBeenLastCalledWith(
      'K1',
      expect.objectContaining({
        interrupt: true,
        endStarted: true,
      })
    );
    expect(dialog()).toBeNull();
    expect(/** @type {HTMLElement} */ (one('.op-handoff')).hidden).toBe(true);
    expect(/** @type {HTMLTextAreaElement} */ (one('textarea')).disabled).toBe(false);
  });

  test('a stop whose started commands could not be read asks about them unchecked', async () => {
    const refused = startedRefusal([]);
    /** @type {any} */ (refused).unread = true;
    transport.requestHandoff.mockRejectedValueOnce(refused);
    await mountChat({ pointer: 'K1' });

    await chat.enterFromTerminal({ interrupt: true });

    expect(textOf('.op-handoff-message')).toBe('Could not check what the agent started.');
    expect(dialogTitle()).toBe('Could not check what the agent started.');
    expect(dialogButton('.posture-modal-confirm').textContent).toBe('Stop all');

    dialogButton('.posture-modal-confirm').click();
    await settle();

    expect(transport.requestHandoff).toHaveBeenLastCalledWith(
      'K1',
      expect.objectContaining({
        interrupt: true,
        endStarted: true,
      })
    );
  });

  test('"Cancel" sends nothing more and returns to the terminal it came from', async () => {
    transport.requestHandoff.mockRejectedValueOnce(startedRefusal([MAGNET]));
    await mountChat({ pointer: 'K1' });
    await chat.enterFromTerminal({ interrupt: true });

    dialogButton('.posture-modal-cancel').click();
    await settle();

    expect(transport.requestHandoff).toHaveBeenCalledTimes(1);
    expect(document.documentElement.getAttribute('data-agent-surface')).toBe('terminal');
    expect(dialog()).toBeNull();
    expect(/** @type {HTMLElement} */ (one('.op-handoff')).hidden).toBe(true);
    // The session is the terminal's again, so this console stays out of reach.
    expect(/** @type {HTMLTextAreaElement} */ (one('textarea')).disabled).toBe(true);
  });

  test('Escape behaves as Cancel', async () => {
    transport.requestHandoff.mockRejectedValueOnce(startedRefusal([MAGNET]));
    await mountChat({ pointer: 'K1' });
    await chat.enterFromTerminal({ interrupt: true });

    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
    await settle();

    expect(transport.requestHandoff).toHaveBeenCalledTimes(1);
    expect(document.documentElement.getAttribute('data-agent-surface')).toBe('terminal');
    expect(dialog()).toBeNull();
  });

  test('"Cancel" stays in chat when the operator never left the terminal', async () => {
    // A retry after a refused send: the holder is another tab, not this one's
    // terminal, so nothing here is theirs to go back to.
    transport.requestHandoff.mockRejectedValueOnce(startedRefusal([MAGNET]));
    await mountChat({ pointer: 'K1' });
    await settle();
    /** @type {HTMLTextAreaElement} */ (one('textarea')).value = 'hello';
    /** @type {HTMLButtonElement} */ (one('.op-send-btn')).click();
    transport.sendPrompt.mock.calls[0][2].onError(transportError(409, 'handoff_needs_interrupt'));
    /** @type {HTMLButtonElement} */ (one('.op-handoff-action')).click();
    await settle();

    dialogButton('.posture-modal-cancel').click();
    await settle();

    expect(document.documentElement.hasAttribute('data-agent-surface')).toBe(false);
    expect(/** @type {HTMLElement} */ (one('.op-handoff')).hidden).toBe(false);
  });

  test('a plain hand-off refused for started commands asks without an interrupt, and "Stop both" keeps it plain', async () => {
    transport.requestHandoff.mockRejectedValueOnce(startedRefusal([MAGNET]));
    await mountChat({ pointer: 'K1' });

    await chat.enterFromTerminal();
    expect(dialogTitle()).toBe('This also ends magnet_scan.py.');

    dialogButton('.posture-modal-confirm').click();
    await settle();

    expect(transport.requestHandoff).toHaveBeenLastCalledWith(
      'K1',
      expect.objectContaining({
        interrupt: false,
        endStarted: true,
      })
    );
  });

  test('with nothing running the stop goes straight through and nothing is asked', async () => {
    await mountChat({ pointer: 'K1' });

    await chat.enterFromTerminal({ interrupt: true });

    expect(transport.requestHandoff).toHaveBeenCalledTimes(1);
    expect(transport.requestHandoff).toHaveBeenCalledWith(
      'K1',
      expect.objectContaining({
        interrupt: true,
        endStarted: false,
      })
    );
    expect(document.querySelector('.posture-modal-overlay')).toBeNull();
    expect(/** @type {HTMLElement} */ (one('.op-handoff')).hidden).toBe(true);
  });

  test('a prompt refused for started commands shows the overlay, and its stop asks', async () => {
    await mountChat({ pointer: 'K1' });
    const textarea = /** @type {HTMLTextAreaElement} */ (one('textarea'));
    textarea.value = 'status?';
    /** @type {HTMLButtonElement} */ (one('.op-send-btn')).click();

    const callbacks = transport.sendPrompt.mock.calls[0][2];
    callbacks.onError(startedRefusal(undefined));

    expect(textOf('.op-handoff-message')).toBe(
      'The agent started a command that is still running.'
    );
    const action = /** @type {HTMLButtonElement} */ (one('.op-handoff-action'));
    expect(action.textContent).toBe('Stop and switch now');
    // The chat endpoint's refusal carries no list, so nothing is asked yet.
    expect(dialog()).toBeNull();

    transport.requestHandoff.mockRejectedValueOnce(startedRefusal([MAGNET]));
    action.click();
    await settle();

    expect(transport.requestHandoff).toHaveBeenCalledWith(
      'K1',
      expect.objectContaining({
        interrupt: true,
        endStarted: false,
      })
    );
    expect(dialogTitle()).toBe('This also ends magnet_scan.py.');

    dialogButton('.posture-modal-cancel').click();
    await settle();
  });
});

describe('slash commands in the chat', () => {
  test('picking a suggestion fills the box and does not send', async () => {
    await mountChat({ pointer: 'K1' });
    const textarea = /** @type {HTMLTextAreaElement} */ (one('textarea'));
    textarea.value = '/di';
    textarea.dispatchEvent(new Event('input'));
    await Promise.resolve();
    await Promise.resolve();

    const enter = () =>
      textarea.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', cancelable: true }));
    enter();
    expect(transport.sendPrompt).not.toHaveBeenCalled();
    expect(textarea.value).toBe('/diagnose ');

    enter();
    expect(transport.sendPrompt).toHaveBeenCalledTimes(1);
    expect(transport.sendPrompt.mock.calls[0][1]).toBe('/diagnose');
  });
});

describe('minting a session key without crypto.randomUUID', () => {
  /** @type {any} */
  let savedRandomUUID;

  beforeEach(() => {
    savedRandomUUID = globalThis.crypto?.randomUUID;
    if (globalThis.crypto) {
      // A plain-http, non-localhost origin is a documented OSPREY topology,
      // and there the property is simply absent.
      delete (/** @type {any} */ (globalThis.crypto).randomUUID);
    }
  });

  afterEach(() => {
    if (globalThis.crypto && savedRandomUUID) {
      /** @type {any} */ (globalThis.crypto).randomUUID = savedRandomUUID;
    }
  });

  test('the minted key keeps the bare-UUID grammar the store keys on', async () => {
    await mountChat();

    const key = localStorage.getItem(STORAGE_KEY);
    expect(key).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/);
  });

  test('a new conversation mints one too', async () => {
    await mountChat();
    const first = localStorage.getItem(STORAGE_KEY);

    await clickNew();

    const second = localStorage.getItem(STORAGE_KEY);
    expect(second).not.toBe(first);
    expect(second).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/);
  });
});

describe('renderChatBootFailure', () => {
  test('a console that never mounted says so where it would have been', async () => {
    const { renderChatBootFailure } = await import(CHAT_JS);
    const host = document.createElement('div');
    host.id = 'operator-container';
    host.textContent = 'stale';
    document.body.append(host);

    renderChatBootFailure('operator-container');

    expect(host.textContent).toContain('The agent console failed to start');
    expect(host.textContent).not.toContain('stale');
  });
});

describe('the Agent bar', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  test('reads the session switcher and New conversation — no dot, bell, Export or ⋯', async () => {
    await mountChat();
    const bar = /** @type {HTMLElement} */ (one('.op-session-bar'));
    const controls = [...bar.querySelectorAll('button, [role="button"]')].map((el) =>
      el.getAttribute('aria-label')
    );
    expect(controls).toEqual(['Switch session', 'New conversation']);
    expect(bar.lastElementChild?.classList.contains('agent-bar-new')).toBe(true);
    expect(bar.querySelector('.osprey-dot, .op-session-more')).toBeNull();
    expect(document.getElementById('agent-conversations-menu')).toBeNull();
  });

  test("the console's features put Export and Desktop notifications in the pane's ⋯", async () => {
    vi.stubGlobal(
      'Notification',
      class {
        static permission = 'default';
      }
    );
    await mountChat();
    const { agentMenuRows } =
      await import('../../../src/osprey/interfaces/web_terminal/static/js/agent-menu.js');
    expect(agentMenuRows().map((row) => row.label)).toEqual([
      'Export conversation',
      'Desktop notifications',
    ]);
  });
});

describe('/mcp: the chat lists the MCP servers itself', () => {
  const textarea = () => /** @type {HTMLTextAreaElement} */ (one('textarea'));
  const settle = async () => {
    for (let i = 0; i < 5; i += 1) await Promise.resolve();
  };
  /** @param {string} text */
  const submit = (text) => {
    textarea().value = text;
    /** @type {HTMLButtonElement} */ (one('.op-send-btn')).click();
  };
  const rows = () =>
    [...container.querySelectorAll('.op-mcp-row')].map((r) => ({
      name: r.querySelector('.op-mcp-name')?.textContent,
      tools: r.querySelector('.osprey-count')?.textContent,
      state: r.querySelector('.osprey-chip')?.textContent,
      ok: r.querySelector('.osprey-chip--ok') !== null,
    }));

  test('a card lists each server with its tool count, OK or its error; no prompt is sent', async () => {
    transport.fetchMcpServers.mockResolvedValue([
      { name: 'controls', transport: 'stdio', tool_count: 3, tools: [{}, {}, {}], error: null },
      {
        name: 'archiver',
        transport: 'stdio',
        tool_count: null,
        tools: null,
        error: 'no answer within 10 s',
      },
    ]);
    await mountChat({ pointer: 'K1' });
    submit('/mcp');
    await settle();

    expect(transport.fetchMcpServers).toHaveBeenCalledTimes(1);
    expect(transport.sendPrompt).not.toHaveBeenCalled();
    expect(textarea().value).toBe('');
    expect(textOf('.op-mcp-card .osprey-list-head')).toBe('MCP servers');
    expect(rows()).toEqual([
      { name: 'controls', tools: '3', state: 'OK', ok: true },
      { name: 'archiver', tools: undefined, state: 'no answer within 10 s', ok: false },
    ]);
  });

  test('no servers reads as a line of its own', async () => {
    await mountChat({ pointer: 'K1' });
    submit('  /mcp  ');
    await settle();
    expect(transport.sendPrompt).not.toHaveBeenCalled();
    expect(textOf('.op-mcp-card .osprey-list-empty')).toBe('No MCP servers are configured.');
  });

  test('a failed listing is a system notice', async () => {
    transport.fetchMcpServers.mockRejectedValue(new Error('HTTP 500: Server Error'));
    await mountChat({ pointer: 'K1' });
    submit('/mcp');
    await settle();
    expect(transport.sendPrompt).not.toHaveBeenCalled();
    expect(textOf('.op-system')).toBe('Listing the MCP servers failed: HTTP 500: Server Error');
  });

  test('a prompt that only mentions /mcp goes to the agent', async () => {
    await mountChat({ pointer: 'K1' });
    submit('/mcp-check SR01');
    expect(transport.fetchMcpServers).not.toHaveBeenCalled();
    expect(transport.sendPrompt).toHaveBeenCalledTimes(1);
  });
});
