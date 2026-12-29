// @ts-check
/**
 * Unit tests for chat-voice.js, the Simple-view chat's voice input, down to
 * the browser and the server it talks to (chat-voice-record.js,
 * chat-voice-listen.js and chat-client.js are the real ones):
 *   npx vitest run tests/interfaces/web_terminal/chat-voice.test.mjs
 *
 * The microphone, MediaRecorder, AudioContext, ResizeObserver and `fetch` are
 * stood in for. Listening is fed frames of one level: silence, or speech.
 */

import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest';

import {
  onChat,
  setChatNoticeSink,
} from '../../../src/osprey/interfaces/web_terminal/static/js/chat-events.js';
import {
  LISTEN_IDLE_MS,
  MAX_FULL_CLIPS,
  MAX_PENDING_CLIPS,
  initChatVoice,
} from '../../../src/osprey/interfaces/web_terminal/static/js/chat-voice.js';
import { LISTEN } from '../../../src/osprey/interfaces/web_terminal/static/js/chat-voice-listen.js';
import { MAX_RECORDING_MS } from '../../../src/osprey/interfaces/web_terminal/static/js/chat-voice-record.js';

// ---- the browser's audio ---- //

/** Every microphone track handed out, in order. */
/** @type {Array<{ live: boolean, stop: () => void, onended: (() => void) | null }>} */
let tracks = [];
const micIsOn = () => tracks.some((track) => track.live);
const getUserMedia = vi.fn();
/** The browser hands over a microphone. */
function openMicrophone() {
  const track = { live: true, stop: () => void (track.live = false), onended: null };
  tracks.push(track);
  return { getTracks: () => [track] };
}

/** One chunk of "audio" per recording. */
class FakeRecorder extends EventTarget {
  /** @type {FakeRecorder[]} */
  static made = [];
  static breaks = false;
  /** @param {string} type */
  static isTypeSupported(type) {
    return type === 'audio/webm';
  }
  /** @param {any} _stream @param {{ mimeType: string }} options */
  constructor(_stream, { mimeType }) {
    super();
    this.mimeType = mimeType;
    FakeRecorder.made.push(this);
  }
  start() {
    if (FakeRecorder.breaks) throw new DOMException('The track is ended', 'InvalidStateError');
  }
  stop() {
    this.dispatchEvent(Object.assign(new Event('dataavailable'), { data: new Blob(['audio']) }));
    this.dispatchEvent(new Event('stop'));
  }
}

/** The processor is driven by hand. */
class FakeAudioContext {
  /** @type {FakeAudioContext[]} */
  static made = [];
  /** What `resume()` leaves the context in; a browser may refuse to run it. */
  static resumesTo = 'running';
  sampleRate = 16_000;
  state = 'suspended';
  destination = {};
  /** @type {any} */
  node = { connect() {}, disconnect() {} };
  constructor() {
    FakeAudioContext.made.push(this);
  }
  async resume() {
    this.state = FakeAudioContext.resumesTo;
  }
  async close() {
    this.state = 'closed';
  }
  createMediaStreamSource = () => ({ connect() {}, disconnect() {} });
  createScriptProcessor = () => this.node;
}

const SILENCE = 0;
const SPEECH = 0.05;
/** Play *ms* of sound to the listening page. */
function play(/** @type {number} */ amplitude, /** @type {number} */ ms) {
  const inputBuffer = { getChannelData: () => new Float32Array(800).fill(amplitude) };
  const { node } = /** @type {FakeAudioContext} */ (FakeAudioContext.made.at(-1));
  for (let t = 0; t < ms; t += 50) node.onaudioprocess?.({ inputBuffer });
}
/** The microphone's own button held for *ms* of speech, then let go. */
function speak(ms = 800) {
  play(SILENCE, 500);
  play(SPEECH, ms);
  play(SILENCE, 1_000);
}

// ---- the page and the server ---- //

/** @type {HTMLElement} */
let container;
/** @type {HTMLTextAreaElement} */
let textarea;
/** @type {HTMLButtonElement} */
let icon;
/** Whether the chat is on screen, and the ResizeObserver callbacks told when that changes. */
let shown = true;
/** @type {Array<() => void>} */
let resized = [];
/** Lines in the chat's log, and what the screen reader heard. */
/** @type {string[]} */
let notices = [];
/** @type {string[]} */
let spoken = [];
/** @type {any} */
let status;
/** The server's answers to the clips; each call gets the request. */
const transcribe = vi.fn();
/** Undone after each test. */
/** @type {Array<() => void>} */
let undo = [];

const answer = (/** @type {any} */ body, code = 200) => ({
  ok: code < 400,
  status: code,
  statusText: '',
  json: async () => body,
});
const settle = (ms = 0) => vi.advanceTimersByTimeAsync(ms);

/** Start voice with *inputs* on; the icon, when there is one, is `icon`. */
async function start(/** @type {string[]} */ inputs, more = {}) {
  status = { available: true, inputs, key: 'Ctrl+Shift+Space', ...more };
  const sendBtn = /** @type {HTMLButtonElement} */ (container.querySelector('.op-send-btn'));
  await initChatVoice({ textarea, sendBtn, container });
  icon = /** @type {HTMLButtonElement} */ (container.querySelector('.op-mic-btn'));
}

const press = (init = {}) =>
  icon.dispatchEvent(new PointerEvent('pointerdown', { button: 0, cancelable: true, ...init }));
/** Hold the icon for *ms*, then release it. */
async function hold(ms = 1_000) {
  press();
  await settle(ms);
  icon.dispatchEvent(new PointerEvent('pointerup'));
  await settle();
}

/** The talk key as a key event; returned to see whether the page took it. */
function key(/** @type {string} */ type, init = {}) {
  const event = new KeyboardEvent(type, {
    key: ' ',
    code: 'Space',
    ctrlKey: true,
    shiftKey: true,
    cancelable: true,
    bubbles: true,
    ...init,
  });
  (document.activeElement ?? document.body).dispatchEvent(event);
  return event;
}

function leaveScreen() {
  shown = false;
  for (const callback of resized) callback();
}
function hidePage() {
  vi.spyOn(document, 'hidden', 'get').mockReturnValue(true);
  document.dispatchEvent(new Event('visibilitychange'));
}

beforeEach(() => {
  vi.useFakeTimers();
  document.body.innerHTML = `
    <div id="chat">
      <textarea placeholder="Message the agent…"></textarea>
      <div class="op-input-controls"><button class="op-send-btn"></button></div>
    </div>
    <input id="elsewhere">
    <!-- The page always holds its popovers and drawers, closed. -->
    <div role="dialog" hidden><button id="in-a-dialog"></button></div>`;
  container = /** @type {HTMLElement} */ (document.getElementById('chat'));
  container.getClientRects = () => /** @type {any} */ (shown ? [{}] : []);
  textarea = /** @type {HTMLTextAreaElement} */ (container.querySelector('textarea'));

  tracks = [];
  shown = true;
  resized = [];
  notices = [];
  spoken = [];
  FakeRecorder.made = [];
  FakeRecorder.breaks = false;
  FakeAudioContext.made = [];
  FakeAudioContext.resumesTo = 'running';
  getUserMedia.mockReset().mockImplementation(async () => openMicrophone());
  transcribe.mockReset().mockResolvedValue(answer({ text: 'read the beam current' }));
  vi.stubGlobal('MediaRecorder', FakeRecorder);
  vi.stubGlobal('AudioContext', FakeAudioContext);
  vi.stubGlobal(
    'ResizeObserver',
    class {
      constructor(/** @type {() => void} */ callback) {
        resized.push(callback);
      }
      observe() {}
    }
  );
  vi.stubGlobal('fetch', async (/** @type {string} */ url, /** @type {any} */ init) =>
    url === '/api/speech/status' ? answer(status) : transcribe(url, init)
  );
  Object.defineProperty(navigator, 'mediaDevices', { configurable: true, value: { getUserMedia } });

  setChatNoticeSink((text) => Boolean(notices.push(text)));
  undo = [onChat('notice', ({ text }) => void spoken.push(text))];
  // Voice input lives as long as its page, so it never takes these back.
  for (const target of [document, window]) {
    const add = target.addEventListener.bind(target);
    vi.spyOn(target, 'addEventListener').mockImplementation(
      (/** @type {any} */ type, /** @type {any} */ listener, /** @type {any} */ options) => {
        add(type, listener, options);
        undo.push(() => target.removeEventListener(type, listener, options));
      }
    );
  }
});

afterEach(() => {
  for (const fn of undo) fn();
  setChatNoticeSink(null);
  Reflect.deleteProperty(navigator, 'mediaDevices');
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  vi.useRealTimers();
});

describe('whether there is voice input', () => {
  test.each([
    ['the server cannot transcribe', () => start(['button'], { available: false })],
    ['the deployment turns voice off', () => start([])],
    ['its only key is one the page uses', () => start(['key'], { key: 'Ctrl+K' })],
    [
      'the page is not secure, so it has no microphone',
      () => {
        Reflect.deleteProperty(navigator, 'mediaDevices');
        return start(['button']);
      },
    ],
    [
      'the server does not answer',
      () => {
        vi.stubGlobal('fetch', () => Promise.reject(new Error('network down')));
        return start(['button']);
      },
    ],
  ])('there is no icon, and the box keeps its hint, when %s', async (_why, begin) => {
    await begin();
    expect(icon).toBeNull();
    expect(textarea.placeholder).toBe('Message the agent…');
  });

  test('a talk key the page already uses is turned off with a notice; the icon stays', async () => {
    await start(['button', 'key'], { key: 'Ctrl+K' });
    expect(notices).toEqual([expect.stringMatching(/^The talk key "Ctrl\+K" cannot be used here/)]);
    expect(key('keydown', { key: 'k', code: 'KeyK', shiftKey: false }).defaultPrevented).toBe(
      false
    );
    await hold();
    expect(textarea.value).toBe('read the beam current');
  });
});

describe('holding the icon', () => {
  test('records until the release, and puts the text in the box where the cursor is by then', async () => {
    /** @type {(response: any) => void} */
    let reply = () => {};
    transcribe.mockReturnValue(new Promise((resolve) => (reply = resolve)));
    await start(['button']);
    press();
    await settle(1_000);
    expect(icon.dataset.state).toBe('recording');
    expect(micIsOn()).toBe(true);

    icon.dispatchEvent(new PointerEvent('pointerup'));
    await settle();
    expect(micIsOn()).toBe(false);
    expect(icon.dataset.state).toBe('transcribing');
    const [url, request] = transcribe.mock.calls[0];
    expect(url).toBe('/api/speech/transcribe');
    expect(request).toMatchObject({ method: 'POST', headers: { 'Content-Type': 'audio/webm' } });
    expect(request.body.size).toBe('audio'.length);

    // The operator typed on while the server worked.
    textarea.value = 'please now';
    textarea.setSelectionRange(6, 6);
    const resize = vi.fn();
    textarea.addEventListener('input', resize);
    reply(answer({ text: ' read it ' }));
    await settle();
    expect(textarea.value).toBe('please read it now');
    expect(textarea.selectionStart).toBe('please read it'.length);
    expect(document.activeElement).toBe(textarea);
    expect(resize).toHaveBeenCalled();
    expect(icon.dataset.state).toBe('idle');
    expect(spoken).toEqual(['Recording', 'Transcribing', 'Transcribed: read it']);
  });

  test.each([
    ['', 0, 0, 'read it'],
    ['please ', 7, 7, 'please read it'],
    ['please drop this now', 7, 16, 'please read it now'],
  ])('into %j, with %i to %i selected, the text gives %j', async (value, from, to, result) => {
    transcribe.mockResolvedValue(answer({ text: 'read it' }));
    await start(['button']);
    textarea.value = value;
    textarea.setSelectionRange(from, to);
    await hold();
    expect(textarea.value).toBe(result);
  });

  test.each([
    ['Esc', () => document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }))],
    ['a hidden page', hidePage],
    ['the chat leaving the screen', leaveScreen],
    ['a lock of the message box', () => void (textarea.disabled = true)],
    ['a recorder that fails midway', () => FakeRecorder.made[0].dispatchEvent(new Event('error'))],
  ])('%s turns the microphone off and drops the recording', async (_what, end) => {
    await start(['button']);
    press();
    await settle(1_000);
    end();
    await settle();
    icon.dispatchEvent(new PointerEvent('pointerup'));
    await settle();
    expect(micIsOn()).toBe(false);
    expect(icon.dataset.state).toBe('idle');
    expect(transcribe).not.toHaveBeenCalled();
  });

  test.each([
    [
      'a refused microphone',
      () => getUserMedia.mockRejectedValueOnce(new DOMException('', 'NotAllowedError')),
      /^The microphone could not be opened/,
    ],
    [
      'a recorder that cannot start',
      () => (FakeRecorder.breaks = true),
      /^Recording could not start: The track is ended/,
    ],
  ])('%s is said, and the next hold starts afresh', async (_what, fail, message) => {
    await start(['button']);
    fail();
    await hold();
    expect(micIsOn()).toBe(false);
    expect(notices).toEqual([expect.stringMatching(message)]);
    FakeRecorder.breaks = false;
    await hold();
    expect(textarea.value).toBe('read the beam current');
  });

  test('a release before the microphone opened leaves it off', async () => {
    /** @type {(stream: any) => void} */
    let grant = () => {};
    getUserMedia.mockReturnValue(new Promise((resolve) => (grant = resolve)));
    await start(['button']);
    await hold();
    grant(openMicrophone());
    await settle();
    expect(micIsOn()).toBe(false);
    expect(icon.dataset.state).toBe('idle');
  });

  test('a recording ends by itself after a minute, and is sent', async () => {
    await start(['button']);
    press();
    await settle(MAX_RECORDING_MS);
    expect(micIsOn()).toBe(false);
    expect(transcribe).toHaveBeenCalledTimes(1);
  });

  test('only the main button of the pointer holds it', async () => {
    await start(['button']);
    press({ button: 2 });
    await settle();
    expect(getUserMedia).not.toHaveBeenCalled();
  });

  test.each([
    ['a refusal', answer({ error: 'Whisper is not installed.' }, 503), 'Whisper is not installed.'],
    ['no speech', answer({ text: ' ' }), /^No speech was recognised/],
  ])('%s is said, and the box is left as it was', async (_what, response, message) => {
    transcribe.mockResolvedValue(response);
    await start(['button']);
    textarea.value = 'draft';
    await hold();
    expect(textarea.value).toBe('draft');
    expect(notices).toEqual([expect.stringMatching(message)]);
  });

  test('more can be said while a clip is transcribed: the texts land in order, up to a limit', async () => {
    /** @type {Array<(response: any) => void>} */
    const replies = [];
    transcribe.mockImplementation(() => new Promise((resolve) => replies.push(resolve)));
    await start(['button']);
    for (let i = 0; i <= MAX_PENDING_CLIPS; i += 1) await hold();
    expect(notices).toEqual([expect.stringMatching(/^Too many clips/)]);
    for (let i = 0; i < MAX_PENDING_CLIPS; i += 1) {
      expect(replies).toHaveLength(i + 1); // one at a time
      replies[i](answer({ text: `part${i}` }));
      await settle();
    }
    expect(textarea.value).toBe('part0 part1 part2');
  });

  test('from the keyboard: a text that arrives in the next hold leaves the focus, so the release is heard', async () => {
    /** @type {Array<(response: any) => void>} */
    const replies = [];
    transcribe.mockImplementation(() => new Promise((resolve) => replies.push(resolve)));
    await start(['button']);
    icon.focus();
    const plain = { ctrlKey: false, shiftKey: false };
    key('keydown', plain);
    await settle(1_000);
    key('keyup', plain);
    await settle();

    key('keydown', plain);
    await settle(1_000);
    replies[0](answer({ text: 'first' }));
    await settle();
    expect(textarea.value).toBe('first');
    expect(document.activeElement).toBe(icon);
    key('keyup', plain);
    await settle();
    expect(micIsOn()).toBe(false);

    // The chat takes the focus at the end of a turn: that ends a hold too.
    key('keydown', plain);
    await settle(1_000);
    textarea.focus();
    await settle();
    expect(micIsOn()).toBe(false);
  });

  test('a text leaves the focus on another control: a key meant for it must not land in the box', async () => {
    await start(['button']);
    press();
    await settle(1_000);
    const other = /** @type {HTMLElement} */ (container.querySelector('.op-send-btn'));
    other.focus();
    icon.dispatchEvent(new PointerEvent('pointerup'));
    await settle();
    expect(textarea.value).toBe('read the beam current');
    expect(document.activeElement).toBe(other);
  });
});

describe('holding the talk key', () => {
  test('records from anywhere in the chat until the key or a modifier is let go', async () => {
    await start(['key']);
    const own = document.createElement('input'); // a question card's own box
    container.append(own);
    own.focus();
    expect(key('keydown').defaultPrevented).toBe(true);
    await settle(1_000);
    expect(key('keydown', { repeat: true }).defaultPrevented).toBe(true);
    key('keyup', { key: 'Control', code: 'ControlLeft' });
    await settle();
    expect(getUserMedia).toHaveBeenCalledTimes(1);
    expect(textarea.value).toBe('read the beam current');

    // The icon only shows the state.
    press();
    await settle();
    expect(getUserMedia).toHaveBeenCalledTimes(1);
  });

  test('a switch to another window ends the hold: the key-up goes there', async () => {
    await start(['key']);
    key('keydown');
    await settle(1_000);
    window.dispatchEvent(new Event('blur'));
    await settle();
    expect(micIsOn()).toBe(false);
    expect(transcribe).toHaveBeenCalledTimes(1);
  });

  test('a tap of it says to hold it', async () => {
    await start(['key']);
    key('keydown');
    await settle(100);
    key('keyup');
    await settle();
    expect(notices).toEqual(['Hold Ctrl + Shift + Space while you speak.']);
    expect(transcribe).not.toHaveBeenCalled();
  });

  test.each([
    ['focus is in an input outside the chat', () => document.getElementById('elsewhere')?.focus()],
    ['focus is in an open dialog', () => document.getElementById('in-a-dialog')?.focus()],
    ['the message box is locked', () => void (textarea.disabled = true)],
    ['the chat is not on screen', () => void (shown = false)],
  ])('it is left alone while %s', async (_when, arrange) => {
    await start(['key']);
    arrange();
    expect(key('keydown').defaultPrevented).toBe(false);
    await settle();
    expect(getUserMedia).not.toHaveBeenCalled();
  });
});

describe('listening for a push-to-talk microphone', () => {
  /** Start with *inputs* and click the icon. */
  async function listen(inputs = ['mic']) {
    await start(inputs);
    icon.click();
    await settle();
  }

  test('a click listens, speech is transcribed into the box, and another click ends it', async () => {
    await listen();
    // Automatic gain would lift the quiet level that the detection learns.
    expect(getUserMedia.mock.calls[0][0].audio).toMatchObject({ autoGainControl: false });
    expect(icon.dataset.state).toBe('listening');
    play(SILENCE, 500);
    play(SPEECH, 800);
    expect(icon.dataset.state).toBe('hearing');
    play(SILENCE, 1_000);
    expect(icon.dataset.state).toBe('listening');
    await settle();
    expect(transcribe.mock.calls[0][1].headers).toEqual({ 'Content-Type': 'audio/wav' });
    expect(textarea.value).toBe('read the beam current');

    icon.click();
    expect(micIsOn()).toBe(false);
    expect(FakeAudioContext.made[0].state).toBe('closed');
    expect(icon.dataset.state).toBe('idle');
  });

  test.each([
    ['five minutes without speech', () => settle(LISTEN_IDLE_MS), /five minutes/],
    [
      'steady sound that is no speech',
      () => {
        play(SILENCE, 500);
        // The quiet level is learned again after each full clip, so each
        // needs a louder room.
        for (let i = 1; i <= MAX_FULL_CLIPS; i += 1) play(0.003 * 10 ** i, LISTEN.maxClipMs + 100);
      },
      /steady sound, not speech/,
    ],
    ['a microphone that goes away', () => tracks[0].onended?.(), /microphone went away/],
    ['a hidden page', hidePage, null],
    ['the chat leaving the screen', leaveScreen, null],
  ])('%s turns it off', async (_what, happen, message) => {
    await listen();
    await happen();
    expect(micIsOn()).toBe(false);
    await settle();
    expect(icon.dataset.state).toBe('idle');
    expect(notices).toEqual(message ? [expect.stringMatching(message)] : []);
  });

  test('speech restarts the five minutes', async () => {
    await listen();
    await settle(LISTEN_IDLE_MS - 1_000);
    speak();
    await settle(2_000);
    expect(icon.dataset.state).toBe('listening');
  });

  test.each([
    [
      'a refused microphone',
      () => getUserMedia.mockRejectedValue(new DOMException('', 'NotAllowedError')),
    ],
    ['audio that the browser will not run', () => (FakeAudioContext.resumesTo = 'suspended')],
  ])('%s leaves it off, and is said', async (_what, fail) => {
    fail();
    await listen();
    expect(micIsOn()).toBe(false);
    expect(FakeAudioContext.made[0].state).toBe('closed');
    expect(icon.dataset.state).toBe('idle');
    expect(notices).toEqual([expect.stringMatching(/^The microphone could not be opened/)]);
  });

  test('turned off while the microphone was opening, it stays off', async () => {
    /** @type {(stream: any) => void} */
    let grant = () => {};
    getUserMedia.mockReturnValue(new Promise((resolve) => (grant = resolve)));
    await listen();
    icon.click();
    grant(openMicrophone());
    await settle();
    expect(micIsOn()).toBe(false);
    expect(icon.dataset.state).toBe('idle');
  });

  test('while the message box is locked a clip is refused, and the icon still turns it off', async () => {
    await listen();
    textarea.disabled = true;
    await settle();
    speak();
    expect(transcribe).not.toHaveBeenCalled();
    expect(notices).toEqual([expect.stringMatching(/^The message box is locked/)]);
    icon.click();
    expect(micIsOn()).toBe(false);
  });

  test('with the talk key on too, only one of the two has the microphone', async () => {
    await start(['key', 'mic']);
    key('keydown');
    await settle(1_000);
    icon.click();
    await settle();
    expect(getUserMedia).toHaveBeenCalledTimes(1);
    key('keyup');
    await settle();

    icon.click();
    await settle();
    expect(key('keydown').defaultPrevented).toBe(false);
    await settle();
    expect(getUserMedia).toHaveBeenCalledTimes(2);
  });
});
