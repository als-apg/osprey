// @ts-check
/**
 * Unit tests for the first-contact derivations (first-contact.js):
 *   npx vitest run tests/interfaces/web_terminal/first-contact.test.mjs
 *
 * First contact is the only copy a newcomer reads before they type, so what it
 * may SAY is the whole contract: the read phrase follows the machine kind the
 * chip names, a session standing on no known machine is told nothing about
 * where values come from, and a prompt is offered only where the deployment
 * can answer it. These tests pin the derivations directly — the surfaces that
 * render them are covered where they are built.
 *
 * Seams: the chip module is mocked (it owns the machine kind, and reading a
 * real one would need a mounted chip and a served posture); terminal.js is
 * mocked in the chip suite's shape because the module graph reaches it, and
 * the factory declares every export that graph touches.
 */

import { beforeEach, describe, expect, test, vi } from 'vitest';

const MODULE = '../../../src/osprey/interfaces/web_terminal/static/js/first-contact.js';

/** Mutable stand-in for terminal.js, reachable from the hoisted vi.mock factory. */
const term = vi.hoisted(() => ({
  /** @type {string|null} */
  sessionId: /** @type {string|null} */ (null),
  /** @type {(() => void)[]} */
  listeners: [],
  paste: vi.fn(),
  focus: vi.fn(),
}));

vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/terminal.js', () => ({
  getCurrentSessionId: () => term.sessionId,
  /** @param {() => void} fn */
  onSessionChange: (fn) => term.listeners.push(fn),
  pasteToTerminal: term.paste,
  focusTerminal: term.focus,
  // The console tells the panels which session they are on when it binds.
  // Stubbed rather than omitted: a missing export on a
  // mock throws at the point of use, so leaving it out would make the first
  // test that mounts the console in chat fail on the mock
  // rather than on what it is asserting.
  notifySessionChange: vi.fn(),
}));

/** Mutable stand-in for the control-target chip, which owns the machine kind. */
const chip = vi.hoisted(() => ({
  /** @type {string|null} */
  kind: /** @type {string|null} */ (null),
  /** @type {((state: any) => void)[]} */
  listeners: [],
}));

vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/control-target-chip.js', () => ({
  activeKind: () => chip.kind,
  /** @param {(state: any) => void} fn */
  subscribe: (fn) => {
    chip.listeners.push(fn);
    return () => {};
  },
}));

/** Mutable stand-in for the chat transport, so `initChat` sends nothing. */
const transport = vi.hoisted(() => ({
  sendPrompt: vi.fn(() => ({ abort: vi.fn() })),
  interrupt: vi.fn(),
  // The console replays the session pointer's transcript when it binds and
  // negotiates the hand-off when it is entered from the terminal. Neither
  // is reached by the mounts below, but both are named imports: see the note
  // on notifySessionChange above.
  fetchHistory: vi.fn(() => Promise.resolve([])),
  requestHandoff: vi.fn(),
  // The message box's slash-command list loads through it.
  fetchCommands: vi.fn(() => Promise.resolve([])),
  // The model tag loads the models it offers through it.
  fetchChatModels: vi.fn(() => Promise.resolve([])),
  chooseChatModel: vi.fn(),
  followChat: vi.fn(() => ({ close: () => {} })),
  // Voice input asks whether speech-to-text works here; it plays no part in
  // first contact, so the answer is no.
  fetchSpeechStatus: vi.fn(() =>
    Promise.resolve({ available: false, model: null, reason: 'off', inputs: [], key: '' })
  ),
  transcribeSpeech: vi.fn(),
}));

vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/chat-client.js', () => transport);

/** @type {typeof import('../../../src/osprey/interfaces/web_terminal/static/js/first-contact.js')} */
let fc;

/** @param {string[]} capabilities @param {boolean} logbook */
const factsOf = (capabilities, logbook) => ({ capabilities, logbook });

beforeEach(async () => {
  vi.resetModules();
  vi.clearAllMocks();
  term.sessionId = null;
  term.listeners = [];
  chip.kind = null;
  chip.listeners = [];
  document.documentElement.removeAttribute('data-agent-surface');
  document.body.innerHTML = '';
  fc = await import(MODULE);
});

/** The chat's input, in the shape insertPrompt looks for. */
function mountChatInput({ disabled = false } = {}) {
  document.body.innerHTML =
    '<div id="operator-container"><div class="op-input-area"><textarea></textarea></div></div>';
  const input = /** @type {HTMLTextAreaElement} */ (
    document.querySelector('#operator-container .op-input-area textarea')
  );
  input.disabled = disabled;
  return input;
}

describe('capabilitySentence', () => {
  test('names where the values come from, per machine kind', () => {
    const facts = factsOf([], false);
    expect(fc.capabilitySentence('real', facts)).toBe(
      'Here the agent can read values from the live machine.'
    );
    expect(fc.capabilitySentence('rehearsal', facts)).toBe(
      'Here the agent can read values from the rehearsal copy.'
    );
    expect(fc.capabilitySentence('simulator', facts)).toBe(
      'Here the agent can read values from the simulator.'
    );
  });

  test('the read phrase leads, then the server capabilities', () => {
    const facts = factsOf(['run analysis scripts', 'plot archived data'], false);
    expect(fc.capabilitySentence('real', facts)).toBe(
      'Here the agent can read values from the live machine, run analysis scripts, and plot archived data.'
    );
  });

  test('no known machine means no claim about where values come from', () => {
    expect(fc.capabilitySentence(null, factsOf(['run analysis scripts'], false))).toBe(
      'Here the agent can run analysis scripts.'
    );
  });

  test('is empty when there is nothing to claim', () => {
    expect(fc.capabilitySentence(null, factsOf([], false))).toBe('');
  });

  test('does not mutate the caller facts', () => {
    // Prepending the read phrase into the caller's array would make every
    // later sentence repeat it.
    const facts = factsOf(['run analysis scripts'], false);
    fc.capabilitySentence('real', facts);
    expect(facts.capabilities).toEqual(['run analysis scripts']);
  });
});

describe('starterPrompts', () => {
  test('offers the read prompt for every known machine kind', () => {
    for (const kind of ['real', 'rehearsal', 'simulator']) {
      expect(fc.starterPrompts(kind, factsOf([], false))).toEqual([
        'What can you read right now?',
        'What are you allowed to do in this session?',
      ]);
    }
  });

  test('drops the read prompt when no machine is known', () => {
    expect(fc.starterPrompts(null, factsOf([], false))).toEqual([
      'What are you allowed to do in this session?',
    ]);
  });

  test('offers the logbook prompt last, and only where there is a logbook', () => {
    expect(fc.starterPrompts('real', factsOf([], true))).toEqual([
      'What can you read right now?',
      'What are you allowed to do in this session?',
      'What happened in the logbook today?',
    ]);
    expect(fc.starterPrompts('real', factsOf([], false))).not.toContain(
      'What happened in the logbook today?'
    );
  });
});

describe('setFacts', () => {
  test('the defaults read module state at call time, not at import time', () => {
    chip.kind = 'real';
    expect(fc.capabilitySentence()).toBe('Here the agent can read values from the live machine.');
    expect(fc.starterPrompts()).toEqual([
      'What can you read right now?',
      'What are you allowed to do in this session?',
    ]);

    fc.setFacts({ capabilities: ['plot archived data'], logbook: true });
    expect(fc.capabilitySentence()).toBe(
      'Here the agent can read values from the live machine and plot archived data.'
    );
    expect(fc.starterPrompts()).toEqual([
      'What can you read right now?',
      'What are you allowed to do in this session?',
      'What happened in the logbook today?',
    ]);
  });

  // A failed read (null) and a read with no usable fields ({}) both settle on
  // empty facts, not on whatever the last read said.
  test.each([[null], [{}]])('%o settles on empty facts rather than the last ones', (tour) => {
    fc.setFacts({ capabilities: ['plot archived data'], logbook: true });
    fc.setFacts(tour);
    expect(fc.capabilitySentence()).toBe('');
    expect(fc.starterPrompts()).toEqual(['What are you allowed to do in this session?']);
  });

  test('copies the capability array, so a later server read cannot rewrite it', () => {
    const capabilities = ['plot archived data'];
    fc.setFacts({ capabilities, logbook: false });
    capabilities.push('move the machine');
    expect(fc.capabilitySentence(null)).toBe('Here the agent can plot archived data.');
  });
});

describe('insertPrompt', () => {
  test('the terminal surface pastes into the terminal, then focuses it', () => {
    document.documentElement.setAttribute('data-agent-surface', 'terminal');
    fc.insertPrompt('What can you read right now?');
    expect(term.paste).toHaveBeenCalledWith('What can you read right now?');
    expect(term.focus).toHaveBeenCalledTimes(1);
    expect(term.paste.mock.invocationCallOrder[0]).toBeLessThan(
      term.focus.mock.invocationCallOrder[0]
    );
  });

  test('the chat fills its input, raises input, and focuses it', () => {
    document.documentElement.removeAttribute('data-agent-surface');
    const input = mountChatInput();
    let seen = 0;
    input.addEventListener('input', () => {
      seen += 1;
    });

    fc.insertPrompt('What happened in the logbook today?');

    expect(input.value).toBe('What happened in the logbook today?');
    expect(seen).toBe(1);
    expect(document.activeElement).toBe(input);
    expect(term.paste).not.toHaveBeenCalled();
  });

  test('the chat does nothing while the input is disabled', () => {
    document.documentElement.removeAttribute('data-agent-surface');
    const input = mountChatInput({ disabled: true });
    let seen = 0;
    input.addEventListener('input', () => {
      seen += 1;
    });

    fc.insertPrompt('while streaming');

    expect(input.value).toBe('');
    expect(seen).toBe(0);
    expect(document.activeElement).not.toBe(input);
    expect(term.paste).not.toHaveBeenCalled();
  });

  test('the chat with no input on the page does not throw', () => {
    document.documentElement.removeAttribute('data-agent-surface');
    expect(() => fc.insertPrompt('nowhere to go')).not.toThrow();
    expect(term.paste).not.toHaveBeenCalled();
  });
});

describe('insertPrompt({ append: true })', () => {
  test('appends below what the operator already typed, on its own line', () => {
    document.documentElement.removeAttribute('data-agent-surface');
    const input = mountChatInput();
    input.value = 'set these to nominal:';
    let seen = 0;
    input.addEventListener('input', () => {
      seen += 1;
    });

    fc.insertPrompt('SR:BPM1:X SR:BPM2:X', { append: true });

    expect(input.value).toBe('set these to nominal:\nSR:BPM1:X SR:BPM2:X');
    expect(document.activeElement).toBe(input);
    // One input event, so the textarea regrows exactly once.
    expect(seen).toBe(1);
  });

  test('does not stack blank lines on trailing whitespace', () => {
    document.documentElement.removeAttribute('data-agent-surface');
    const input = mountChatInput();
    input.value = 'first line\n\n  ';

    fc.insertPrompt('SR:BPM1:X', { append: true });

    expect(input.value).toBe('first line\nSR:BPM1:X');
  });

  test('replaces an empty input rather than opening with a newline', () => {
    document.documentElement.removeAttribute('data-agent-surface');
    const input = mountChatInput();

    fc.insertPrompt('SR:BPM1:X', { append: true });

    expect(input.value).toBe('SR:BPM1:X');
  });

  test('an input holding only whitespace is replaced, not appended to', () => {
    document.documentElement.removeAttribute('data-agent-surface');
    const input = mountChatInput();
    input.value = '   \n ';

    fc.insertPrompt('SR:BPM1:X', { append: true });

    expect(input.value).toBe('SR:BPM1:X');
  });

  test('the terminal surface ignores append and pastes the text as-is', () => {
    document.documentElement.setAttribute('data-agent-surface', 'terminal');
    fc.insertPrompt('SR:BPM1:X SR:BPM2:X', { append: true });
    expect(term.paste).toHaveBeenCalledWith('SR:BPM1:X SR:BPM2:X');
    expect(term.focus).toHaveBeenCalledTimes(1);
  });

  test('the default is still replace, for the prompt chips', () => {
    document.documentElement.removeAttribute('data-agent-surface');
    const input = mountChatInput();
    input.value = 'half a question';

    fc.insertPrompt('What can you read right now?');

    expect(input.value).toBe('What can you read right now?');
  });
});

describe('insertPrompt({ append: true }) while a turn streams', () => {
  const EVENTS = '../../../src/osprey/interfaces/web_terminal/static/js/chat-events.js';

  /** The bus first-contact.js subscribed to: same module instance after resetModules. */
  const events = async () =>
    /** @type {typeof import('../../../src/osprey/interfaces/web_terminal/static/js/chat-events.js')} */ (
      await import(EVENTS)
    );

  /** The host notices currently on the page. */
  const notices = () => [...document.querySelectorAll('.undo-notice')];

  test('is held, and lands appended once the turn is over', async () => {
    const { emitChat } = await events();
    const input = mountChatInput({ disabled: true });
    input.value = 'set these to nominal:';

    fc.insertPrompt('SR:BPM1:X', { append: true });
    expect(input.value).toBe('set these to nominal:');

    // busy repeats with the same value while the turn runs: nothing lands.
    emitChat('busy', { busy: true });
    expect(input.value).toBe('set these to nominal:');

    // The chat enables its input, then reports the turn over.
    input.disabled = false;
    emitChat('busy', { busy: false });

    expect(input.value).toBe('set these to nominal:\nSR:BPM1:X');
    expect(document.activeElement).toBe(input);
  });

  test('two contributions join on their own lines, in arrival order', async () => {
    const { emitChat } = await events();
    const input = mountChatInput({ disabled: true });

    fc.insertPrompt('SR:BPM1:X', { append: true });
    fc.insertPrompt('SR:BPM2:X', { append: true });
    input.disabled = false;
    emitChat('busy', { busy: false });

    expect(input.value).toBe('SR:BPM1:X\nSR:BPM2:X');
  });

  test('shows one host notice per waiting batch', async () => {
    const { emitChat } = await events();
    const input = mountChatInput({ disabled: true });
    /** @type {HTMLElement[]} */
    const shown = [];
    new MutationObserver((records) => {
      for (const r of records) {
        for (const n of r.addedNodes) {
          if (n instanceof HTMLElement && n.classList.contains('undo-notice')) shown.push(n);
        }
      }
    }).observe(document.body, { childList: true, subtree: true });

    fc.insertPrompt('SR:BPM1:X', { append: true });
    fc.insertPrompt('SR:BPM2:X', { append: true });
    await Promise.resolve();

    expect(shown).toHaveLength(1);
    expect(notices()).toHaveLength(1);
    expect(notices()[0].textContent).toContain(fc.PENDING_NOTICE);

    // The batch flushed: nothing waits, so a repeated busy:false is a no-op.
    input.disabled = false;
    emitChat('busy', { busy: false });
    const after = input.value;
    emitChat('busy', { busy: false });
    expect(input.value).toBe(after);
  });

  test('nothing is sent: the transport is never called and no Enter is raised', async () => {
    const { emitChat } = await events();
    const input = mountChatInput({ disabled: true });
    /** @type {string[]} */
    const keys = [];
    input.addEventListener('keydown', (e) => keys.push(e.key));

    fc.insertPrompt('SR:BPM1:X', { append: true });
    input.disabled = false;
    emitChat('busy', { busy: false });

    expect(input.value).toBe('SR:BPM1:X');
    expect(transport.sendPrompt).not.toHaveBeenCalled();
    expect(keys).toEqual([]);
    expect(input.value).not.toContain('\n');
  });

  test('a chip click while the turn streams is dropped, as before, and never lands later', async () => {
    const { emitChat } = await events();
    const input = mountChatInput({ disabled: true });
    const row = fc.chipRow(['What can you read right now?']);
    document.body.append(row);

    /** @type {HTMLButtonElement} */ (row.querySelector('.tour-chip')).click();

    expect(input.value).toBe('');
    expect(notices()).toHaveLength(0);
    input.disabled = false;
    emitChat('busy', { busy: false });
    expect(input.value).toBe('');
  });

  test('the terminal surface pastes immediately and holds nothing', async () => {
    const { emitChat } = await events();
    document.documentElement.setAttribute('data-agent-surface', 'terminal');
    const input = mountChatInput({ disabled: true });

    fc.insertPrompt('SR:BPM1:X', { append: true });

    expect(term.paste).toHaveBeenCalledWith('SR:BPM1:X');
    expect(notices()).toHaveLength(0);
    input.disabled = false;
    document.documentElement.removeAttribute('data-agent-surface');
    emitChat('busy', { busy: false });
    expect(input.value).toBe('');
  });
});

/* ---- the settled moment ------------------------------------------------- */

/** Announce a session id, the way terminal.js's onSessionChange does. */
const announceSession = () => term.listeners.forEach((fn) => fn());

/** One chip render, the way control-target-chip.js notifies its subscribers. */
const renderChip = () => chip.listeners.forEach((fn) => fn({}));

describe('the settled moment', () => {
  test('fires once, whichever order the three inputs arrive in', () => {
    const settled = vi.fn();
    fc.onSettled(settled);

    fc.setFacts({ capabilities: [], logbook: false });
    expect(settled).not.toHaveBeenCalled();
    announceSession();
    expect(settled).not.toHaveBeenCalled();
    renderChip();
    expect(settled).toHaveBeenCalledTimes(1);

    // Nothing later re-fires it.
    renderChip();
    fc.setFacts({ capabilities: ['plot archived data'], logbook: true });
    expect(settled).toHaveBeenCalledTimes(1);
  });

  test('settles when the facts arrive last', () => {
    const settled = vi.fn();
    fc.onSettled(settled);

    announceSession();
    renderChip();
    expect(settled).not.toHaveBeenCalled();
    fc.setFacts({ capabilities: [], logbook: false });
    expect(settled).toHaveBeenCalledTimes(1);
  });

  test('a chip render before the session is known does not count', () => {
    const settled = vi.fn();
    fc.onSettled(settled);

    fc.setFacts(null);
    renderChip();
    announceSession();
    expect(settled).not.toHaveBeenCalled();
    renderChip();
    expect(settled).toHaveBeenCalledTimes(1);
  });

  test('settles synchronously, with no timer behind it', () => {
    vi.useFakeTimers();
    try {
      const settled = vi.fn();
      fc.onSettled(settled);
      fc.setFacts(null);
      announceSession();
      renderChip();
      expect(settled).toHaveBeenCalledTimes(1);
      expect(vi.getTimerCount()).toBe(0);
    } finally {
      vi.useRealTimers();
    }
  });

  test('a listener registered after the moment fires immediately', () => {
    fc.setFacts(null);
    announceSession();
    renderChip();

    const late = vi.fn();
    fc.onSettled(late);
    expect(late).toHaveBeenCalledTimes(1);
  });
});

describe('onKindChange', () => {
  /**
   * Settle the module with the chip standing on `kind`.
   * @param {string|null} kind
   */
  function settleOn(kind) {
    chip.kind = kind;
    fc.setFacts(null);
    announceSession();
    renderChip();
  }

  test('the idle poll repainting the same state fires nothing', () => {
    const changed = vi.fn();
    fc.onKindChange(changed);
    settleOn('real');

    renderChip();
    renderChip();
    expect(changed).not.toHaveBeenCalled();
  });

  test('a switch fires once, with the new kind', () => {
    const changed = vi.fn();
    fc.onKindChange(changed);
    settleOn('real');

    chip.kind = 'rehearsal';
    renderChip();
    expect(changed).toHaveBeenCalledTimes(1);
    expect(changed).toHaveBeenCalledWith('rehearsal');

    renderChip();
    expect(changed).toHaveBeenCalledTimes(1);
  });

  test('does not fire at the settled moment itself', () => {
    const changed = vi.fn();
    fc.onKindChange(changed);
    settleOn('simulator');
    expect(changed).not.toHaveBeenCalled();
  });
});

/* ---- the chat's empty state -------------------------------------- */

const CHAT_MODULE = '../../../src/osprey/interfaces/web_terminal/static/js/chat.js';

/** The chips a block is offering, as their labels. */
const chipTexts = (/** @type {Element} */ block) =>
  [...block.querySelectorAll('.tour-chips button.tour-chip')].map((c) => c.textContent);

describe('buildEmptyState', () => {
  test('the intro emphasises each phrase and reads as the sentence', () => {
    chip.kind = 'real';
    fc.setFacts({ capabilities: ['run analysis scripts'], logbook: false });
    const block = fc.buildEmptyState();

    const intro = /** @type {HTMLElement} */ (block.querySelector('p.op-empty-intro'));
    expect([...intro.querySelectorAll('strong')].map((s) => s.textContent)).toEqual([
      'read values from the live machine',
      'run analysis scripts',
    ]);
    expect(intro.textContent).toBe(fc.capabilitySentence());
    expect(intro.textContent).toBe(
      'Here the agent can read values from the live machine and run analysis scripts.'
    );
  });

  test('one phrase needs no connective, three read as a list', () => {
    chip.kind = 'simulator';
    fc.setFacts(null);
    expect(fc.buildEmptyState().querySelector('.op-empty-intro')?.textContent).toBe(
      'Here the agent can read values from the simulator.'
    );

    fc.setFacts({ capabilities: ['run analysis scripts', 'plot archived data'], logbook: false });
    expect(fc.buildEmptyState().querySelector('.op-empty-intro')?.textContent).toBe(
      'Here the agent can read values from the simulator, run analysis scripts, and plot archived data.'
    );
  });

  test('omits the intro entirely when there is nothing to claim', () => {
    fc.setFacts(null);
    const block = fc.buildEmptyState();
    expect(fc.capabilitySentence()).toBe('');
    expect(block.querySelector('.op-empty-intro')).toBeNull();
    expect(chipTexts(block)).toEqual(['What are you allowed to do in this session?']);
  });

  test('offers the tour chips, in the tour classes', () => {
    chip.kind = 'real';
    fc.setFacts({ capabilities: [], logbook: true });
    const block = fc.buildEmptyState();

    expect(block.className).toBe('op-empty');
    expect(block.querySelectorAll('.tour-chips').length).toBe(1);
    expect(chipTexts(block)).toEqual(fc.starterPrompts());
    expect(chipTexts(block)).toEqual([
      'What can you read right now?',
      'What are you allowed to do in this session?',
      'What happened in the logbook today?',
    ]);
    for (const button of block.querySelectorAll('.tour-chip')) {
      expect(button.tagName).toBe('BUTTON');
      expect(/** @type {HTMLButtonElement} */ (button).type).toBe('button');
    }
  });

  test('clicking a chip inserts that chip text', () => {
    document.documentElement.setAttribute('data-agent-surface', 'terminal');
    chip.kind = 'real';
    fc.setFacts(null);
    const block = fc.buildEmptyState();

    /** @type {HTMLButtonElement[]} */ ([...block.querySelectorAll('.tour-chip')])[0].click();
    expect(term.paste).toHaveBeenCalledWith('What can you read right now?');
    expect(term.focus).toHaveBeenCalledTimes(1);
  });
});

describe('renderEmptyStateContent', () => {
  test('rebuilds the same element for a different machine', () => {
    chip.kind = 'real';
    fc.setFacts(null);
    const block = fc.buildEmptyState();
    expect(block.textContent).toContain('read values from the live machine');

    chip.kind = 'simulator';
    expect(fc.renderEmptyStateContent(block)).toBe(block);
    expect(block.textContent).toContain('read values from the simulator');
    expect(block.textContent).not.toContain('real machine');
    expect(block.querySelectorAll('.op-empty-intro').length).toBe(1);
    expect(block.querySelectorAll('.tour-chips').length).toBe(1);
  });
});

describe('the console', () => {
  /** Mount the operator console and hand back its message list. */
  async function mountChat() {
    document.body.innerHTML = '<div id="operator-container"></div>';
    const chat = await import(CHAT_MODULE);
    chat.initChat();
    return /** @type {HTMLElement} */ (document.querySelector('.op-messages'));
  }

  /** Settle first contact with the chip standing on `kind`. */
  function settleOn(/** @type {string|null} */ kind) {
    chip.kind = kind;
    fc.setFacts({ capabilities: [], logbook: false });
    term.listeners.forEach((fn) => fn());
    chip.listeners.forEach((fn) => fn({}));
  }

  /** Send one message the way an operator does. */
  function sendMessage(/** @type {string} */ text) {
    const input = /** @type {HTMLTextAreaElement} */ (
      document.querySelector('#operator-container .op-input-area textarea')
    );
    input.value = text;
    /** @type {HTMLButtonElement} */ (document.querySelector('.op-send-btn')).click();
  }

  test('shows the block, as the first thing in the log', async () => {
    const messages = await mountChat();
    expect(messages.querySelector('.op-empty')).toBeNull();

    settleOn('real');
    const block = messages.querySelector('.op-empty');
    expect(block).not.toBeNull();
    expect(messages.firstChild).toBe(block);
    expect(block?.textContent).toContain('read values from the live machine');
  });

  test('does not show it over a log that already has messages in it', async () => {
    const messages = await mountChat();
    sendMessage('already talking');
    expect(messages.querySelector('.op-empty')).toBeNull();

    settleOn('real');
    expect(messages.querySelector('.op-empty')).toBeNull();
  });

  test('removes it as soon as the invitation is taken', async () => {
    const messages = await mountChat();
    settleOn('real');
    expect(messages.querySelector('.op-empty')).not.toBeNull();

    sendMessage('what can you read right now?');
    expect(messages.querySelector('.op-empty')).toBeNull();
  });

  test('rebuilds it in place when the machine changes', async () => {
    const messages = await mountChat();
    settleOn('real');

    chip.kind = 'simulator';
    chip.listeners.forEach((fn) => fn({}));

    const block = messages.querySelector('.op-empty');
    expect(messages.querySelectorAll('.op-empty').length).toBe(1);
    expect(block?.textContent).toContain('read values from the simulator');
    expect(block?.textContent).not.toContain('real machine');
  });

  test('does not resurrect it after the first message', async () => {
    const messages = await mountChat();
    settleOn('real');
    sendMessage('first message');

    chip.kind = 'simulator';
    chip.listeners.forEach((fn) => fn({}));
    expect(messages.querySelector('.op-empty')).toBeNull();
  });

  /** The suggestion buttons anywhere in the console's log. */
  const suggestions = (/** @type {HTMLElement} */ messages) =>
    messages.querySelectorAll('.tour-chip');

  test('sending with Enter takes the suggestions away', async () => {
    const messages = await mountChat();
    settleOn('real');
    expect(suggestions(messages).length).toBeGreaterThan(0);

    const input = /** @type {HTMLTextAreaElement} */ (
      document.querySelector('#operator-container .op-input-area textarea')
    );
    input.value = 'hello';
    input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));

    expect(transport.sendPrompt).toHaveBeenCalledTimes(1);
    expect(suggestions(messages)).toHaveLength(0);
  });

  test('clicking a suggestion takes the suggestions away and keeps the sentence', async () => {
    const messages = await mountChat();
    settleOn('real');
    const first = /** @type {HTMLButtonElement} */ (suggestions(messages)[0]);
    const text = first.textContent;

    first.click();

    const input = /** @type {HTMLTextAreaElement} */ (
      document.querySelector('#operator-container .op-input-area textarea')
    );
    expect(input.value).toBe(text);
    expect(transport.sendPrompt).not.toHaveBeenCalled();
    expect(suggestions(messages)).toHaveLength(0);
    expect(messages.querySelector('.op-empty-intro')?.textContent).toContain(
      'read values from the live machine'
    );

    // A machine switch rewrites the sentence but does not bring the chips back.
    chip.kind = 'simulator';
    chip.listeners.forEach((fn) => fn({}));
    expect(suggestions(messages)).toHaveLength(0);
    expect(messages.querySelector('.op-empty-intro')?.textContent).toContain(
      'read values from the simulator'
    );
  });

  test('a session restored with messages shows no suggestions, even when it settles mid-replay', async () => {
    localStorage.setItem('osprey-pty-session', 'restored-key');
    /** @type {(turns: unknown[]) => void} */
    let deliver = () => {};
    transport.fetchHistory.mockImplementationOnce(
      () => new Promise((resolve) => (deliver = /** @type {any} */ (resolve)))
    );
    try {
      const messages = await mountChat();
      // First contact settles while the transcript is still on its way.
      settleOn('real');
      deliver([
        { role: 'user', content: 'earlier question' },
        { role: 'assistant', content: 'earlier answer' },
      ]);
      await Promise.resolve();
      await Promise.resolve();

      expect(messages.textContent).toContain('earlier answer');
      expect(suggestions(messages)).toHaveLength(0);
      expect(messages.querySelector('.op-empty')).toBeNull();
    } finally {
      localStorage.clear();
    }
  });
});
