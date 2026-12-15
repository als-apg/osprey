// @ts-check
/**
 * Unit tests for chat-voice.js and chat-voice-record.js -- the Simple-view
 * chat's mic icon in its `button` and `key` inputs (`mic` is in
 * chat-voice-listen.test.mjs):
 *   ./node_modules/.bin/vitest run tests/interfaces/web_terminal/chat-voice.test.mjs
 *
 * The browser's microphone and MediaRecorder are stood in for: the microphone
 * is a stream whose tracks record whether they were stopped, and the recorder
 * hands back one fixed chunk when stopped. The server is the chat transport
 * (chat-client.js), stubbed. What is pinned: the button shows only when the
 * server can transcribe; holding records and releasing sends the clip; the
 * transcript lands in the input box (never sent) where the cursor is when it
 * arrives; taps, Esc, refusals and failures say why and leave the box as it
 * was; the microphone is always released; the talk key is left alone where
 * it is not the chat's to take.
 */

import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest';

import {
  createVoiceInput,
  insertAtCursor,
} from '../../../src/osprey/interfaces/web_terminal/static/js/chat-voice.js';
import {
  MAX_RECORDING_MS,
  pickMimeType,
} from '../../../src/osprey/interfaces/web_terminal/static/js/chat-voice-record.js';

/** The server, as the chat transport reaches it. */
const server = {
  status: vi.fn(),
  transcribe: vi.fn(),
};
vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/chat-client.js', () => ({
  fetchSpeechStatus: () => server.status(),
  transcribeSpeech: (/** @type {Blob} */ clip) => server.transcribe(clip),
}));

/** Layers that own the keyboard while open, and the Agent tile's surface. */
const page = {
  feedbackModal: false,
  palette: false,
  surface: /** @type {Array<() => void>} */ ([]),
};
vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/feedback-modal.js', () => ({
  isFeedbackModalOpen: () => page.feedbackModal,
}));
vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/palette.js', () => ({
  isOpen: () => page.palette,
}));
vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/agent-surface.js', () => ({
  isTerminalSurface: () => false,
  onSurfaceChange: (/** @type {() => void} */ fn) => page.surface.push(fn),
}));

/** A microphone stream whose tracks remember being stopped. */
function fakeStream() {
  const track = {
    stopped: false,
    stop() {
      this.stopped = true;
    },
  };
  return { track, stream: /** @type {any} */ ({ getTracks: () => [track] }) };
}

/** A MediaRecorder stand-in: one chunk of "audio" per recording. */
class FakeRecorder extends EventTarget {
  /** @type {FakeRecorder[]} */
  static made = [];
  /** @param {string} type */
  static isTypeSupported(type) {
    return type === 'audio/webm;codecs=opus';
  }
  /** @param {any} stream @param {{ mimeType?: string }} [options] */
  constructor(stream, options) {
    super();
    this.stream = stream;
    this.mimeType = options?.mimeType ?? '';
    this.state = 'inactive';
    FakeRecorder.made.push(this);
  }
  start() {
    this.state = 'recording';
  }
  stop() {
    this.state = 'inactive';
    const data = new Blob(['audio-bytes'], { type: 'audio/webm' });
    this.dispatchEvent(Object.assign(new Event('dataavailable'), { data }));
    this.dispatchEvent(new Event('stop'));
  }
  /** The browser's recording failed (the device went away). */
  fail() {
    this.state = 'inactive';
    this.dispatchEvent(new Event('error'));
    this.dispatchEvent(new Event('stop'));
  }
}

/** @type {HTMLDivElement} */
let container;
/** @type {HTMLTextAreaElement} */
let textarea;
/** @type {import('vitest').Mock<(message: string) => void>} */
let onError;
/** @type {import('vitest').Mock<(text: string) => void>} */
let announce;
/** @type {ReturnType<typeof fakeStream>} */
let mic;
/** Every voice input a test built, disposed after it so none keep listening. */
/** @type {import('../../../src/osprey/interfaces/web_terminal/static/js/chat-voice.js').VoiceInput[]} */
let built = [];

/**
 * The server: voice is available with *inputs* and *key*, and a clip is
 * answered with *transcript*, or refused with *error*.
 * @param {{ transcript?: string, error?: string, inputs?: string[], key?: string, available?: boolean }} [answer]
 */
function serverSays(answer = {}) {
  const { inputs = ['button'], key = 'Ctrl+Shift+Space', available = true } = answer;
  server.status.mockResolvedValue({ available, model: 'base.en', reason: null, inputs, key });
  server.transcribe.mockImplementation(async () => {
    if (answer.error) throw new Error(answer.error);
    return answer.transcript ?? '';
  });
}

/** Build the input with every browser piece stood in. */
function build(overrides = {}) {
  const voice = createVoiceInput({
    textarea,
    container,
    onError: (/** @type {string} */ m) => onError(m),
    announce: (/** @type {string} */ t) => announce(t),
    getMicrophone: async () => mic.stream,
    Recorder: FakeRecorder,
    ...overrides,
  });
  built.push(voice);
  return voice;
}

/** Build, and make voice available as the server says. */
async function ready(overrides = {}) {
  const voice = build(overrides);
  await voice.checkAvailability();
  return voice;
}

/** Hold the button for *ms*, then release it, letting promises settle. */
async function hold(/** @type {HTMLButtonElement} */ button, ms = 1_000) {
  button.dispatchEvent(new Event('pointerdown', { cancelable: true }));
  await vi.advanceTimersByTimeAsync(0);
  await vi.advanceTimersByTimeAsync(ms);
  button.dispatchEvent(new Event('pointerup'));
  await vi.advanceTimersByTimeAsync(0);
}

/** The default talk key, Ctrl + Shift + Space, as a key event. */
const chord = (/** @type {string} */ type, /** @type {Record<string, any>} */ init = {}) =>
  new KeyboardEvent(type, {
    key: ' ',
    code: 'Space',
    ctrlKey: true,
    shiftKey: true,
    cancelable: true,
    bubbles: true,
    ...init,
  });

/** Hold the talk key for *ms*, then let go. */
async function holdKey(ms = 1_000) {
  document.dispatchEvent(chord('keydown'));
  await vi.advanceTimersByTimeAsync(0);
  await vi.advanceTimersByTimeAsync(ms);
  document.dispatchEvent(chord('keyup'));
  await vi.advanceTimersByTimeAsync(0);
}

beforeEach(() => {
  vi.useFakeTimers();
  container = document.createElement('div');
  textarea = document.createElement('textarea');
  container.append(textarea);
  document.body.append(container);
  server.status.mockReset();
  server.transcribe.mockReset();
  onError = vi.fn();
  announce = vi.fn();
  mic = fakeStream();
  FakeRecorder.made = [];
  page.feedbackModal = false;
  page.palette = false;
  page.surface = [];
  serverSays({ transcript: 'read the beam current' });
});

afterEach(() => {
  for (const voice of built) voice.dispose();
  built = [];
  vi.useRealTimers();
  document.body.replaceChildren();
});

describe('insertAtCursor', () => {
  test.each([
    ['', 0, 'read it', 'read it'],
    ['please', 6, 'read it', 'please read it'],
    ['please now', 6, 'read it', 'please read it now'],
    ['please ', 7, 'read it', 'please read it'],
  ])('%j with the cursor at %i, inserting %j, gives %j', (value, at, text, result) => {
    textarea.value = value;
    textarea.setSelectionRange(at, at);
    insertAtCursor(textarea, text);
    expect(textarea.value).toBe(result);
  });

  test('leaves the cursor after the inserted text and announces an input', () => {
    const onInput = vi.fn();
    textarea.addEventListener('input', onInput);
    textarea.value = 'ab';
    textarea.setSelectionRange(1, 1);
    insertAtCursor(textarea, 'X');
    expect(textarea.value).toBe('a X b');
    expect(textarea.selectionStart).toBe(4);
    expect(onInput).toHaveBeenCalled();
  });

  test('takes the place of a selection', () => {
    textarea.value = 'read the old value now';
    textarea.setSelectionRange(9, 18);
    insertAtCursor(textarea, 'beam current');
    expect(textarea.value).toBe('read the beam current now');
  });

  test('focuses the box unless another input has focus', () => {
    insertAtCursor(textarea, 'one');
    expect(document.activeElement).toBe(textarea);
    const other = document.createElement('input');
    document.body.append(other);
    other.focus();
    insertAtCursor(textarea, 'two');
    expect(document.activeElement).toBe(other);
    expect(textarea.value).toBe('one two');
  });
});

describe('pickMimeType', () => {
  test('prefers Opus in WebM where the browser records it', () => {
    expect(pickMimeType(FakeRecorder)).toBe('audio/webm;codecs=opus');
  });

  test('falls back to the browser default otherwise', () => {
    expect(pickMimeType({ isTypeSupported: () => false })).toBe('');
  });
});

describe('the hold-to-talk mic', () => {
  test('is hidden until the server says it can transcribe', async () => {
    const voice = build();
    expect(voice.button.hidden).toBe(true);
    expect(await voice.checkAvailability()).toBe(true);
    expect(voice.button.hidden).toBe(false);
  });

  test('stays hidden when the server cannot, the browser cannot record, or the server fails', async () => {
    serverSays({ available: false });
    expect(await build().checkAvailability()).toBe(false);
    serverSays();
    const noRecorder = build({ Recorder: undefined });
    expect(await noRecorder.checkAvailability()).toBe(false);
    expect(noRecorder.button.hidden).toBe(true);
    server.status.mockRejectedValue(new Error('HTTP 500'));
    expect(await build().checkAvailability()).toBe(false);
  });

  test('holding records; releasing sends the clip and puts the text in the box, unsent', async () => {
    const voice = await ready();
    textarea.value = 'please';
    textarea.setSelectionRange(6, 6);
    await hold(voice.button);

    expect(FakeRecorder.made.length).toBe(1);
    expect(server.transcribe).toHaveBeenCalledTimes(1);
    const clip = server.transcribe.mock.calls[0][0];
    expect(clip.type).toBe('audio/webm;codecs=opus');
    expect(textarea.value).toBe('please read the beam current');
    expect(mic.track.stopped).toBe(true);
    expect(voice.button.dataset.state).toBe('idle');
    expect(announce.mock.calls.map(([t]) => t)).toEqual([
      'Recording',
      'Transcribing',
      'Transcribed: read the beam current',
    ]);
  });

  test('shows that it is recording, then transcribing', async () => {
    let answer = /** @type {(text: string) => void} */ (() => {});
    server.transcribe.mockImplementation(() => new Promise((resolve) => (answer = resolve)));
    const voice = await ready();
    voice.button.dispatchEvent(new Event('pointerdown', { cancelable: true }));
    await vi.advanceTimersByTimeAsync(0);
    expect(voice.button.dataset.state).toBe('recording');
    // A held button is momentary, not a toggle.
    expect(voice.button.hasAttribute('aria-pressed')).toBe(false);
    expect(textarea.placeholder).toMatch(/^Listening/);

    await vi.advanceTimersByTimeAsync(1_000);
    voice.button.dispatchEvent(new Event('pointerup'));
    await vi.advanceTimersByTimeAsync(0);
    expect(voice.button.dataset.state).toBe('transcribing');
    expect(textarea.placeholder).toBe('Transcribing…');

    answer('ok');
    await vi.advanceTimersByTimeAsync(0);
    expect(voice.button.dataset.state).toBe('idle');
  });

  test('a quick tap is not sent, and says to hold', async () => {
    const voice = await ready();
    await hold(voice.button, 100);
    expect(server.transcribe).not.toHaveBeenCalled();
    expect(onError).toHaveBeenCalledWith('Hold the mic button while you speak.');
    expect(mic.track.stopped).toBe(true);
  });

  test('Esc cancels a recording: nothing is sent and the box is untouched', async () => {
    const voice = await ready();
    textarea.value = 'draft';
    voice.button.dispatchEvent(new Event('pointerdown', { cancelable: true }));
    await vi.advanceTimersByTimeAsync(1_000);
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
    await vi.advanceTimersByTimeAsync(0);
    expect(server.transcribe).not.toHaveBeenCalled();
    expect(textarea.value).toBe('draft');
    expect(mic.track.stopped).toBe(true);
  });

  test('releasing before the microphone opens records nothing', async () => {
    /** @type {(s: any) => void} */
    let grant = () => {};
    const voice = await ready({ getMicrophone: () => new Promise((resolve) => (grant = resolve)) });
    voice.button.dispatchEvent(new Event('pointerdown', { cancelable: true }));
    voice.button.dispatchEvent(new Event('pointerup'));
    grant(mic.stream);
    await vi.advanceTimersByTimeAsync(0);
    expect(FakeRecorder.made.length).toBe(0);
    expect(mic.track.stopped).toBe(true);
  });

  test('a refused microphone says so, and the next hold is a fresh one', async () => {
    let refuse = true;
    const voice = await ready({
      getMicrophone: async () => {
        if (refuse) throw new Error('NotAllowedError');
        return mic.stream;
      },
    });
    await hold(voice.button);
    expect(onError).toHaveBeenCalledWith(
      'The microphone could not be opened. Check that this page may use it.'
    );
    expect(voice.button.dataset.state).toBe('idle');
    refuse = false;
    await hold(voice.button);
    expect(server.transcribe).toHaveBeenCalledTimes(1);
  });

  test('a recorder that cannot start releases the microphone and says so', async () => {
    class Broken extends FakeRecorder {
      start() {
        throw new DOMException('The track is ended', 'InvalidStateError');
      }
    }
    const voice = await ready({ Recorder: Broken });
    await hold(voice.button);
    expect(mic.track.stopped).toBe(true);
    expect(voice.button.dataset.state).toBe('idle');
    expect(textarea.placeholder).not.toMatch(/Starting/);
    expect(onError).toHaveBeenCalledWith('Recording could not start: The track is ended');
    expect(server.transcribe).not.toHaveBeenCalled();
    // Not stuck: the next hold opens the microphone again.
    mic = fakeStream();
    await hold(voice.button);
    expect(FakeRecorder.made.length).toBe(2);
  });

  test('a recording that fails midway releases the microphone and says so', async () => {
    const voice = await ready();
    voice.button.dispatchEvent(new Event('pointerdown', { cancelable: true }));
    await vi.advanceTimersByTimeAsync(1_000);
    FakeRecorder.made[0].fail();
    await vi.advanceTimersByTimeAsync(0);
    expect(mic.track.stopped).toBe(true);
    expect(voice.button.dataset.state).toBe('idle');
    expect(onError).toHaveBeenCalledWith(expect.stringMatching(/^Recording failed/));
    expect(server.transcribe).not.toHaveBeenCalled();
    voice.button.dispatchEvent(new Event('pointerup'));
    await vi.advanceTimersByTimeAsync(0);
    expect(server.transcribe).not.toHaveBeenCalled();
  });

  test("the server's error is shown, and the box is untouched", async () => {
    serverSays({ error: 'Whisper is not installed on the server.' });
    const voice = await ready();
    textarea.value = 'draft';
    await hold(voice.button);
    expect(onError).toHaveBeenCalledWith('Whisper is not installed on the server.');
    expect(textarea.value).toBe('draft');
  });

  test('no speech recognised is said, not inserted', async () => {
    serverSays({ transcript: '   ' });
    const voice = await ready();
    await hold(voice.button);
    expect(textarea.value).toBe('');
    expect(onError).toHaveBeenCalledWith(
      'No speech was recognised. Try again, closer to the microphone.'
    );
  });

  test('a recording stops by itself at the time limit, and is sent', async () => {
    const voice = await ready();
    voice.button.dispatchEvent(new Event('pointerdown', { cancelable: true }));
    await vi.advanceTimersByTimeAsync(MAX_RECORDING_MS + 10);
    expect(server.transcribe).toHaveBeenCalledTimes(1);
    expect(mic.track.stopped).toBe(true);
  });

  test('the keyboard works too: hold Space on the focused button', async () => {
    const voice = await ready();
    voice.button.dispatchEvent(new KeyboardEvent('keydown', { key: ' ' }));
    await vi.advanceTimersByTimeAsync(1_000);
    voice.button.dispatchEvent(new KeyboardEvent('keyup', { key: ' ' }));
    await vi.advanceTimersByTimeAsync(0);
    expect(server.transcribe).toHaveBeenCalledTimes(1);
  });

  test('locking the box (a hand-off in flight) cancels a recording and blocks new ones', async () => {
    const voice = await ready();
    voice.button.dispatchEvent(new Event('pointerdown', { cancelable: true }));
    await vi.advanceTimersByTimeAsync(1_000);
    voice.setDisabled(true);
    await vi.advanceTimersByTimeAsync(0);
    expect(server.transcribe).not.toHaveBeenCalled();
    expect(mic.track.stopped).toBe(true);
    expect(voice.button.disabled).toBe(true);

    await hold(voice.button);
    expect(FakeRecorder.made.length).toBe(1);
    voice.setDisabled(false);
    mic = fakeStream();
    await hold(voice.button);
    expect(FakeRecorder.made.length).toBe(2);
  });

  test('a hold while the last clip is still transcribing records again; the texts land in order', async () => {
    /** @type {Array<(text: string) => void>} */
    const answers = [];
    server.transcribe.mockImplementation(() => new Promise((resolve) => answers.push(resolve)));
    const voice = await ready();
    await hold(voice.button);
    expect(voice.button.dataset.state).toBe('transcribing');
    mic = fakeStream();
    await hold(voice.button);
    expect(FakeRecorder.made.length).toBe(2);
    expect(mic.track.stopped).toBe(true);
    // The second clip waits for the first, whichever the server answers first.
    expect(answers).toHaveLength(1);
    answers[0]('first');
    await vi.advanceTimersByTimeAsync(0);
    expect(answers).toHaveLength(2);
    answers[1]('second');
    await vi.advanceTimersByTimeAsync(0);
    expect(textarea.value).toBe('first second');
    expect(voice.button.dataset.state).toBe('idle');
  });

  test('a transcript goes where the cursor is when it arrives, not where it was', async () => {
    let answer = /** @type {(text: string) => void} */ (() => {});
    server.transcribe.mockImplementation(() => new Promise((resolve) => (answer = resolve)));
    const voice = await ready();
    textarea.value = 'start';
    textarea.setSelectionRange(5, 5);
    await hold(voice.button);
    // Typing on while the server works.
    textarea.value = 'start and end';
    textarea.setSelectionRange(9, 9);
    answer('middle');
    await vi.advanceTimersByTimeAsync(0);
    expect(textarea.value).toBe('start and middle end');
  });

  test('a hidden page drops the recording', async () => {
    const voice = await ready();
    voice.button.dispatchEvent(new Event('pointerdown', { cancelable: true }));
    await vi.advanceTimersByTimeAsync(1_000);
    Object.defineProperty(document, 'hidden', { configurable: true, value: true });
    document.dispatchEvent(new Event('visibilitychange'));
    Object.defineProperty(document, 'hidden', { configurable: true, value: false });
    await vi.advanceTimersByTimeAsync(0);
    expect(mic.track.stopped).toBe(true);
    expect(server.transcribe).not.toHaveBeenCalled();
  });
});

describe('the key input: the chord the server names', () => {
  beforeEach(() => serverSays({ transcript: 'read the beam current', inputs: ['key'] }));

  test('holding it records; letting go transcribes into the box', async () => {
    const voice = await ready();
    textarea.focus();
    const down = chord('keydown');
    document.dispatchEvent(down);
    await vi.advanceTimersByTimeAsync(0);
    expect(down.defaultPrevented).toBe(true);
    expect(voice.button.dataset.state).toBe('recording');

    await vi.advanceTimersByTimeAsync(1_000);
    document.dispatchEvent(chord('keyup'));
    await vi.advanceTimersByTimeAsync(0);
    expect(server.transcribe).toHaveBeenCalledTimes(1);
    expect(textarea.value).toBe('read the beam current');
  });

  test('letting go of a modifier first also stops it', async () => {
    await ready();
    document.dispatchEvent(chord('keydown'));
    await vi.advanceTimersByTimeAsync(1_000);
    document.dispatchEvent(new KeyboardEvent('keyup', { key: 'Control' }));
    await vi.advanceTimersByTimeAsync(0);
    expect(server.transcribe).toHaveBeenCalledTimes(1);
  });

  test('key repeats while held do not start it again', async () => {
    await ready();
    document.dispatchEvent(chord('keydown'));
    await vi.advanceTimersByTimeAsync(0);
    for (let i = 0; i < 5; i += 1) document.dispatchEvent(chord('keydown', { repeat: true }));
    await vi.advanceTimersByTimeAsync(0);
    for (let i = 0; i < 5; i += 1) document.dispatchEvent(chord('keydown'));
    await vi.advanceTimersByTimeAsync(1_000);
    document.dispatchEvent(chord('keyup'));
    await vi.advanceTimersByTimeAsync(0);
    expect(FakeRecorder.made.length).toBe(1);
    expect(server.transcribe).toHaveBeenCalledTimes(1);
  });

  test('switching windows mid-hold stops it, rather than recording on', async () => {
    await ready();
    document.dispatchEvent(chord('keydown'));
    await vi.advanceTimersByTimeAsync(1_000);
    window.dispatchEvent(new Event('blur'));
    await vi.advanceTimersByTimeAsync(0);
    expect(server.transcribe).toHaveBeenCalledTimes(1);
    expect(mic.track.stopped).toBe(true);
  });

  test('Space alone still types; the chord is left alone when voice is unavailable', async () => {
    const voice = build();
    const unavailable = chord('keydown');
    document.dispatchEvent(unavailable);
    expect(unavailable.defaultPrevented).toBe(false);
    expect(voice.button.dataset.state).toBe('idle');

    await voice.checkAvailability();
    const plainSpace = chord('keydown', { ctrlKey: false, shiftKey: false });
    document.dispatchEvent(plainSpace);
    expect(plainSpace.defaultPrevented).toBe(false);
    expect(voice.button.dataset.state).toBe('idle');
  });

  test('it does nothing while the chat is not the view in front, or while the box is locked', async () => {
    let active = false;
    const voice = await ready({ isActive: () => active });
    document.dispatchEvent(chord('keydown'));
    await vi.advanceTimersByTimeAsync(0);
    expect(FakeRecorder.made.length).toBe(0);

    active = true;
    voice.setDisabled(true);
    document.dispatchEvent(chord('keydown'));
    await vi.advanceTimersByTimeAsync(0);
    expect(FakeRecorder.made.length).toBe(0);
  });

  test('it is left alone while focus is in an input outside the chat', async () => {
    await ready();
    const other = document.createElement('input');
    document.body.append(other);
    other.focus();
    const down = chord('keydown');
    document.dispatchEvent(down);
    await vi.advanceTimersByTimeAsync(0);
    expect(down.defaultPrevented).toBe(false);
    expect(FakeRecorder.made.length).toBe(0);

    // An input inside the chat (a question card's own box) is the chat's.
    const inside = document.createElement('input');
    container.append(inside);
    inside.focus();
    await holdKey();
    expect(server.transcribe).toHaveBeenCalledTimes(1);
  });

  test.each([
    ['the feedback modal', () => (page.feedbackModal = true)],
    ['the command palette', () => (page.palette = true)],
    [
      'a dialog',
      () => document.body.append(Object.assign(document.createElement('div'), { role: 'dialog' })),
    ],
  ])('it is left alone while %s is open', async (_layer, open) => {
    await ready();
    open();
    const down = chord('keydown');
    document.dispatchEvent(down);
    await vi.advanceTimersByTimeAsync(0);
    expect(down.defaultPrevented).toBe(false);
    expect(FakeRecorder.made.length).toBe(0);
  });

  test('it is left alone while an input method is composing', async () => {
    await ready();
    const down = chord('keydown', { isComposing: true });
    document.dispatchEvent(down);
    await vi.advanceTimersByTimeAsync(0);
    expect(down.defaultPrevented).toBe(false);
    expect(FakeRecorder.made.length).toBe(0);
  });

  test('the icon and the input box name the key once voice is available', async () => {
    // The box keeps its own hint; voice only adds how to talk to it.
    textarea.placeholder = 'Message the agent…';
    const voice = build();
    expect(textarea.placeholder).toBe('Message the agent…');
    await voice.checkAvailability();
    expect(voice.inputs()).toEqual(['key']);
    expect(voice.button.title).toBe('Hold Ctrl + Shift + Space to talk');
    expect(voice.button.getAttribute('aria-keyshortcuts')).toBe('Control+Shift+Space');
    expect(textarea.placeholder).toBe('Message the agent… (hold Ctrl + Shift + Space to talk)');
  });

  test('the icon only shows the state: holding it records nothing, a click names the key', async () => {
    const voice = await ready();
    await hold(voice.button);
    expect(FakeRecorder.made.length).toBe(0);
    voice.button.click();
    expect(onError).toHaveBeenCalledWith('Hold Ctrl + Shift + Space to talk.');
  });

  test('a letter chord is matched by its physical key: Option + M on macOS types µ', async () => {
    serverSays({ transcript: 'ok', inputs: ['key'], key: 'Alt+M' });
    const voice = await ready();
    expect(voice.button.title).toBe('Hold Alt + M to talk');
    document.dispatchEvent(chord('keydown'));
    await vi.advanceTimersByTimeAsync(0);
    expect(FakeRecorder.made.length).toBe(0);
    document.dispatchEvent(
      chord('keydown', { key: 'µ', code: 'KeyM', ctrlKey: false, shiftKey: false, altKey: true })
    );
    await vi.advanceTimersByTimeAsync(1_000);
    document.dispatchEvent(new KeyboardEvent('keyup', { key: 'Alt' }));
    await vi.advanceTimersByTimeAsync(0);
    expect(server.transcribe).toHaveBeenCalledTimes(1);
  });

  test.each([['Enter'], ['Ctrl+K'], ['Ctrl+\\'], ['Ctrl+Shift+C'], ['']])(
    'a key it cannot use (%j) turns the key input off, and says so',
    async (key) => {
      serverSays({ inputs: ['button', 'key'], key });
      const voice = await ready();
      expect(voice.inputs()).toEqual(['button']);
      expect(voice.button.title).toBe('Hold to talk');
      expect(onError).toHaveBeenCalledWith(
        expect.stringMatching(/^The talk key .* cannot be used here/)
      );
      const down = chord('keydown');
      document.dispatchEvent(down);
      expect(down.defaultPrevented).toBe(false);
    }
  );

  test('with only the key, and a key it cannot use, the icon stays hidden', async () => {
    serverSays({ inputs: ['key'], key: 'Tab' });
    const voice = await ready();
    expect(voice.button.hidden).toBe(true);
  });

  test('nothing is said about the key while voice is unavailable anyway', async () => {
    serverSays({ inputs: ['key'], key: 'Enter', available: false });
    await ready();
    expect(onError).not.toHaveBeenCalled();
  });
});

describe('the inputs the server switches on', () => {
  test('the button alone: the icon is held, and the chord does nothing', async () => {
    textarea.placeholder = 'Message the agent…';
    const voice = await ready();
    expect(voice.inputs()).toEqual(['button']);
    expect(textarea.placeholder).toBe('Message the agent… (hold the mic to talk)');
    const down = chord('keydown');
    document.dispatchEvent(down);
    await vi.advanceTimersByTimeAsync(0);
    expect(down.defaultPrevented).toBe(false);
    expect(FakeRecorder.made.length).toBe(0);
  });

  test("the server's list is taken as it is: an empty one hides the icon, an unknown entry is skipped", async () => {
    serverSays({ inputs: [] });
    textarea.placeholder = 'Message the agent…';
    const voice = build();
    expect(await voice.checkAvailability()).toBe(false);
    expect(voice.button.hidden).toBe(true);
    expect(textarea.placeholder).toBe('Message the agent…');

    serverSays({ inputs: ['always-on', 'key'] });
    const other = await ready();
    expect(other.inputs()).toEqual(['key']);
  });

  test('button and key together: both hold to talk, each its own way', async () => {
    serverSays({ transcript: 'ok', inputs: ['button', 'key'] });
    textarea.placeholder = 'Message the agent…';
    const voice = await ready();
    expect(textarea.placeholder).toBe(
      'Message the agent… (hold the mic or Ctrl + Shift + Space to talk)'
    );
    expect(voice.button.title).toBe('Hold to talk (or hold Ctrl + Shift + Space)');

    await hold(voice.button);
    expect(server.transcribe).toHaveBeenCalledTimes(1);

    mic = fakeStream();
    await holdKey();
    expect(server.transcribe).toHaveBeenCalledTimes(2);
  });

  test('a quick tap of the key says to hold the key', async () => {
    serverSays({ inputs: ['button', 'key'] });
    await ready();
    await holdKey(100);
    expect(onError).toHaveBeenCalledWith('Hold Ctrl + Shift + Space while you speak.');
  });

  test('the chat leaving the screen drops a recording', async () => {
    let active = true;
    const voice = await ready({ isActive: () => active });
    voice.button.dispatchEvent(new Event('pointerdown', { cancelable: true }));
    await vi.advanceTimersByTimeAsync(1_000);
    active = false;
    for (const fn of page.surface) fn();
    await vi.advanceTimersByTimeAsync(0);
    expect(mic.track.stopped).toBe(true);
    expect(server.transcribe).not.toHaveBeenCalled();
  });
});

test('dispose stops it listening for the chord', async () => {
  serverSays({ inputs: ['key'] });
  const voice = await ready();
  voice.dispose();
  const down = chord('keydown');
  document.dispatchEvent(down);
  await vi.advanceTimersByTimeAsync(0);
  expect(down.defaultPrevented).toBe(false);
  expect(FakeRecorder.made.length).toBe(0);
});
