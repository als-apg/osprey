// @ts-check
/**
 * Unit tests for chat-voice-listen.js and the `mic` input of chat-voice.js --
 * the Simple-view chat recording whenever a push-to-talk microphone lets
 * sound through:
 *   ./node_modules/.bin/vitest run tests/interfaces/web_terminal/chat-voice-listen.test.mjs
 *
 * Sound is stood in for by frames of constant level (an RMS in dBFS), fed
 * straight to the clip cutter or through a stand-in AudioContext. What is
 * pinned: a quiet floor never starts a clip; speech held long enough does,
 * with its lead-in kept; quiet after it ends the clip; a bump is dropped;
 * clips are 16 kHz WAV; with listening on, a clip's transcript lands in the
 * input box (never sent), and the microphone is released when the icon is
 * clicked again, after five idle minutes, or when the page is hidden.
 */

import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest';

import {
  LISTEN,
  createClipCutter,
  encodeWav,
  levelDb,
} from '../../../src/osprey/interfaces/web_terminal/static/js/chat-voice-listen.js';
import {
  LISTEN_IDLE_MS,
  MAX_FULL_CLIPS,
  MAX_PENDING_CLIPS,
  createVoiceInput,
} from '../../../src/osprey/interfaces/web_terminal/static/js/chat-voice.js';

/** The server, as the chat transport reaches it. */
const server = {
  status: vi.fn(),
  transcribe: vi.fn(),
};
vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/chat-client.js', () => ({
  fetchSpeechStatus: () => server.status(),
  transcribeSpeech: (/** @type {Blob} */ clip) => server.transcribe(clip),
}));
/** The Agent tile's surface: listeners told when it changes. */
const page = { surface: /** @type {Array<() => void>} */ ([]) };
vi.mock('../../../src/osprey/interfaces/web_terminal/static/js/agent-surface.js', () => ({
  isTerminalSurface: () => false,
  onSurfaceChange: (/** @type {() => void} */ fn) => page.surface.push(fn),
}));

const RATE = 16_000;
const FRAME_MS = 50;

/**
 * One frame of constant level *db* dBFS (digital silence for -Infinity).
 * @param {number} db
 */
function frame(db, ms = FRAME_MS, rate = RATE) {
  const amplitude = Number.isFinite(db) ? 10 ** (db / 20) : 0;
  return new Float32Array(Math.round((rate * ms) / 1000)).fill(amplitude);
}

/**
 * Feed *ms* of sound at *db* to *feed*, frame by frame.
 * @param {(samples: Float32Array, rate: number) => void} feed
 * @param {number} db
 * @param {number} ms
 */
function play(feed, db, ms) {
  for (let t = 0; t < ms; t += FRAME_MS) feed(frame(db), RATE);
}

/** The level a WAV clip's samples were encoded at. */
function wavInfo(/** @type {ArrayBuffer} */ buffer) {
  const view = new DataView(buffer);
  const tag = (/** @type {number} */ at) =>
    String.fromCharCode(...new Uint8Array(buffer.slice(at, at + 4)));
  return {
    riff: tag(0),
    wave: tag(8),
    rate: view.getUint32(24, true),
    channels: view.getUint16(22, true),
    bits: view.getUint16(34, true),
    samples: view.getUint32(40, true) / 2,
  };
}

describe('levelDb', () => {
  test('a full-scale frame is 0 dB, silence is the floor', () => {
    expect(levelDb(new Float32Array(10).fill(1))).toBeCloseTo(0);
    expect(levelDb(new Float32Array(10))).toBe(-100);
    expect(levelDb(new Float32Array(0))).toBe(-100);
  });

  test('a frame at a given level reads back at that level', () => {
    expect(levelDb(frame(-30))).toBeCloseTo(-30);
  });
});

describe('encodeWav', () => {
  test('writes 16-bit mono PCM resampled to 16 kHz', async () => {
    const clip = encodeWav([frame(-20, 500, 48_000)], 48_000);
    expect(clip.type).toBe('audio/wav');
    const info = wavInfo(await clip.arrayBuffer());
    expect(info).toEqual({
      riff: 'RIFF',
      wave: 'WAVE',
      rate: 16_000,
      channels: 1,
      bits: 16,
      samples: 8_000,
    });
  });

  test('a minute of speech stays under the server limit (2 MiB)', () => {
    expect(encodeWav([frame(-20, 60_000, 48_000)], 48_000).size).toBeLessThan(2 * 1024 * 1024);
  });
});

describe('createClipCutter', () => {
  /** @type {Blob[]} */
  let clips;
  /** Whether each clip was cut at the longest length. */
  /** @type {boolean[]} */
  let fulls;
  let starts = 0;
  let drops = 0;
  /** @type {ReturnType<typeof createClipCutter>} */
  let cutter;

  beforeEach(() => {
    clips = [];
    fulls = [];
    starts = 0;
    drops = 0;
    cutter = createClipCutter({
      onStart: () => (starts += 1),
      onClip: (c, full) => {
        clips.push(c);
        fulls.push(full);
      },
      onDrop: () => (drops += 1),
    });
  });

  test('a muted mic (digital silence) never starts a clip', () => {
    play(cutter.feed, -Infinity, 5_000);
    expect(starts).toBe(0);
    expect(cutter.hearing()).toBe(false);
  });

  test('a steady room hum learns the floor instead of starting a clip', () => {
    play(cutter.feed, -50, 5_000);
    expect(starts).toBe(0);
  });

  test('speech while the button is held records, and the quiet after release ends it', async () => {
    play(cutter.feed, -Infinity, 1_000);
    play(cutter.feed, -25, 1_500); // button held, speaking
    expect(starts).toBe(1);
    expect(cutter.hearing()).toBe(true);
    play(cutter.feed, -Infinity, 1_000); // button released
    expect(cutter.hearing()).toBe(false);
    expect(clips).toHaveLength(1);
    const { samples } = wavInfo(await clips[0].arrayBuffer());
    // The 1.5 s of speech, the pre-roll before it and the quiet that ended it.
    expect(samples / RATE).toBeGreaterThanOrEqual(1.5 + LISTEN.endMs / 1000);
    expect(samples / RATE).toBeLessThanOrEqual(
      1.5 + (LISTEN.preRollMs + LISTEN.endMs + 2 * FRAME_MS) / 1000
    );
  });

  test('a short pause inside speech does not end the clip', () => {
    play(cutter.feed, -Infinity, 500);
    play(cutter.feed, -25, 800);
    play(cutter.feed, -Infinity, LISTEN.endMs - 2 * FRAME_MS);
    play(cutter.feed, -25, 800);
    play(cutter.feed, -Infinity, 1_000);
    expect(clips).toHaveLength(1);
  });

  test('a blip shorter than the start time starts nothing', () => {
    play(cutter.feed, -Infinity, 500);
    play(cutter.feed, -20, LISTEN.startMs - FRAME_MS);
    play(cutter.feed, -Infinity, 1_000);
    expect(starts).toBe(0);
    expect(clips).toHaveLength(0);
  });

  test('a bump too short to be speech is dropped', () => {
    play(cutter.feed, -Infinity, 500);
    play(cutter.feed, -20, 200);
    play(cutter.feed, -Infinity, 1_000);
    expect(starts).toBe(1);
    expect(drops).toBe(1);
    expect(clips).toHaveLength(0);
  });

  test('speech louder than a room hum is still heard', () => {
    play(cutter.feed, -60, 2_000);
    play(cutter.feed, -30, 1_000);
    play(cutter.feed, -60, 1_000);
    expect(clips).toHaveLength(1);
  });

  test('speech running past the longest clip is cut there, and reported as full', () => {
    play(cutter.feed, -Infinity, 500);
    play(cutter.feed, -25, LISTEN.maxClipMs + 1_000);
    expect(clips).toHaveLength(1);
    expect(fulls).toEqual([true]);
    play(cutter.feed, -Infinity, 1_000);
    play(cutter.feed, -25, 1_000);
    play(cutter.feed, -Infinity, 1_000);
    expect(fulls).toEqual([true, false]);
  });

  test('a room that gets louder after the quiet level was learned gives one full clip, then is the quiet level', () => {
    play(cutter.feed, -Infinity, 1_000); // the quiet level: a gated mic
    play(cutter.feed, -50, LISTEN.maxClipMs * 3); // the room, three minutes of it
    expect(clips).toHaveLength(1);
    expect(fulls).toEqual([true]);
    expect(cutter.hearing()).toBe(false);
    // Speech over that room is still heard.
    play(cutter.feed, -25, 1_000);
    play(cutter.feed, -50, 1_000);
    expect(clips).toHaveLength(2);
    expect(fulls).toEqual([true, false]);
  });
});

// ---- the mic input ---- //

/** A microphone stream whose tracks remember being stopped. */
function fakeStream() {
  const track = {
    stopped: false,
    /** @type {(() => void) | null} */
    onended: null,
    stop() {
      this.stopped = true;
    },
  };
  return { track, stream: /** @type {any} */ ({ getTracks: () => [track] }) };
}

/** An AudioContext stand-in whose processor the test drives by hand. */
class FakeAudioContext {
  /** @type {FakeAudioContext[]} */
  static made = [];
  /** What `resume()` leaves the context in; a browser may refuse to run it. */
  static resumesTo = 'running';
  constructor() {
    this.sampleRate = RATE;
    this.closed = false;
    this.destination = {};
    this.state = 'suspended';
    /** @type {any} */
    this.node = null;
    FakeAudioContext.made.push(this);
  }
  resume() {
    this.state = FakeAudioContext.resumesTo;
    return Promise.resolve();
  }
  createMediaStreamSource() {
    return { connect() {}, disconnect() {} };
  }
  createScriptProcessor() {
    this.node = { onaudioprocess: null, connect() {}, disconnect() {} };
    return this.node;
  }
  close() {
    this.closed = true;
    return Promise.resolve();
  }
  /** Play *ms* of sound at *db* into the processor. */
  play(/** @type {number} */ db, /** @type {number} */ ms) {
    for (let t = 0; t < ms; t += FRAME_MS) {
      const samples = frame(db);
      this.node?.onaudioprocess?.({
        inputBuffer: { getChannelData: () => samples },
      });
    }
  }
}

describe('the mic input: listening for a push-to-talk microphone', () => {
  /** @type {HTMLTextAreaElement} */
  let textarea;
  /** @type {import('vitest').Mock<(message: string) => void>} */
  let onError;
  /** @type {import('vitest').Mock<(text: string) => void>} */
  let announce;
  /** @type {ReturnType<typeof fakeStream>} */
  let mic;
  /** @type {any} */
  let getMicrophone;
  /** @type {any[]} */
  let built;

  function build(overrides = {}) {
    const voice = createVoiceInput({
      textarea,
      onError: (/** @type {string} */ m) => onError(m),
      announce: (/** @type {string} */ t) => announce(t),
      getMicrophone: /** @type {any} */ (getMicrophone),
      Recorder: class {},
      AudioContextImpl: FakeAudioContext,
      ...overrides,
    });
    built.push(voice);
    return voice;
  }

  /** Build, show the icon with mic on, and click it to start listening. */
  async function listening(overrides = {}) {
    const voice = build(overrides);
    await voice.checkAvailability();
    voice.button.click();
    await vi.advanceTimersByTimeAsync(0);
    return {
      voice,
      ctx: /** @type {FakeAudioContext} */ (FakeAudioContext.made.at(-1)),
    };
  }

  /** Speak once: quiet, a burst of sound, quiet. */
  function speak(/** @type {FakeAudioContext} */ ctx, ms = 800) {
    ctx.play(-Infinity, 500);
    ctx.play(-25, ms);
    ctx.play(-Infinity, 1_000);
  }

  /** Make the server available with *inputs*. */
  function serverSays(inputs = ['mic'], key = 'Ctrl+Shift+Space') {
    server.status.mockResolvedValue({
      available: true,
      model: 'small.en',
      reason: null,
      inputs,
      key,
    });
  }

  beforeEach(() => {
    vi.useFakeTimers();
    textarea = document.createElement('textarea');
    document.body.append(textarea);
    onError = vi.fn();
    announce = vi.fn();
    mic = fakeStream();
    getMicrophone = vi.fn(async () => mic.stream);
    FakeAudioContext.made = [];
    FakeAudioContext.resumesTo = 'running';
    page.surface = [];
    built = [];
    server.status.mockReset();
    server.transcribe.mockReset();
    serverSays();
    server.transcribe.mockResolvedValue('read the beam current');
  });

  afterEach(() => {
    for (const voice of built) voice.dispose();
    vi.useRealTimers();
    document.body.replaceChildren();
  });

  test('the icon shows for mic only when the server can transcribe and the browser has Web Audio', async () => {
    const voice = build();
    expect(voice.button.hidden).toBe(true);
    await voice.checkAvailability();
    expect(voice.button.hidden).toBe(false);

    const without = build({ AudioContextImpl: undefined });
    vi.stubGlobal('AudioContext', undefined);
    await without.checkAvailability();
    vi.unstubAllGlobals();
    expect(without.button.hidden).toBe(true);
  });

  test('clicking the icon opens the mic without automatic gain and runs the audio; the icon shows it is listening', async () => {
    const { voice, ctx } = await listening();
    expect(getMicrophone).toHaveBeenCalledWith(expect.objectContaining({ autoGainControl: false }));
    expect(ctx.state).toBe('running');
    expect(voice.button.dataset.state).toBe('listening');
    expect(voice.button.getAttribute('aria-pressed')).toBe('true');
    expect(textarea.placeholder).toMatch(/hold your mic/i);
    expect(announce).toHaveBeenCalledWith('Listening for your microphone');
  });

  test('a browser that will not run the audio says so, and releases the microphone', async () => {
    FakeAudioContext.resumesTo = 'suspended';
    const { voice, ctx } = await listening();
    expect(voice.button.dataset.state).toBe('idle');
    expect(mic.track.stopped).toBe(true);
    expect(ctx.closed).toBe(true);
    expect(onError).toHaveBeenCalledWith(expect.stringMatching(/microphone could not be opened/));
  });

  test('speaking with the mic button held puts the transcript in the box, unsent', async () => {
    const { voice, ctx } = await listening();
    ctx.play(-Infinity, 1_000);
    ctx.play(-25, 1_500);
    expect(voice.button.dataset.state).toBe('hearing');
    ctx.play(-Infinity, 1_000);
    await vi.advanceTimersByTimeAsync(0);

    expect(server.transcribe).toHaveBeenCalledTimes(1);
    expect(server.transcribe.mock.calls[0][0].type).toBe('audio/wav');
    expect(textarea.value).toBe('read the beam current');
    expect(voice.button.dataset.state).toBe('listening');
  });

  test('two clips in a row are transcribed in the order spoken', async () => {
    let n = 0;
    server.transcribe.mockImplementation(async () => {
      n += 1;
      return `part ${n}`;
    });
    const { ctx } = await listening();
    for (let i = 0; i < 2; i += 1) speak(ctx);
    await vi.advanceTimersByTimeAsync(0);
    expect(textarea.value).toBe('part 1 part 2');
  });

  test('clips past the waiting cap are dropped, and it says so', async () => {
    server.transcribe.mockImplementation(() => new Promise(() => {}));
    const { ctx } = await listening();
    for (let i = 0; i < MAX_PENDING_CLIPS + 1; i += 1) speak(ctx);
    await vi.advanceTimersByTimeAsync(0);
    expect(server.transcribe).toHaveBeenCalledTimes(1); // the rest wait their turn
    expect(onError).toHaveBeenCalledTimes(1);
    expect(onError).toHaveBeenCalledWith(expect.stringMatching(/Too many clips/));
  });

  test('clips that keep running to the longest length turn listening off: a loud room, not speech', async () => {
    const { voice, ctx } = await listening();
    // The quiet level is learned on a gated mic (silence); then the room is
    // heard. Each clip ends only at the longest length; the quiet level is
    // learned again after each, so the next needs a louder room still.
    ctx.play(-Infinity, 500);
    const levels = [-50, -30, -10];
    for (let i = 0; i < MAX_FULL_CLIPS; i += 1) {
      ctx.play(levels[i], LISTEN.maxClipMs + 2 * FRAME_MS);
      await vi.advanceTimersByTimeAsync(0);
      if (i < MAX_FULL_CLIPS - 1) expect(voice.button.dataset.state).toBe('listening');
    }
    expect(voice.button.dataset.state).toBe('idle');
    expect(mic.track.stopped).toBe(true);
    expect(onError).toHaveBeenCalledWith(expect.stringMatching(/steady sound, not speech/));
    // The full clips before the cut-off were still transcribed.
    expect(server.transcribe).toHaveBeenCalledTimes(MAX_FULL_CLIPS - 1);
  });

  test('a clip ended by quiet starts the count of full-length clips over', async () => {
    const { voice, ctx } = await listening();
    ctx.play(-Infinity, 500);
    for (let i = 0; i < 2; i += 1) {
      ctx.play(-25, LISTEN.maxClipMs + 2 * FRAME_MS);
      ctx.play(-Infinity, 1_000);
      speak(ctx);
    }
    await vi.advanceTimersByTimeAsync(0);
    expect(voice.button.dataset.state).toBe('listening');
  });

  test('with only mic on, holding the icon does not record, and the chord does nothing', async () => {
    const { voice } = await listening();
    voice.button.dispatchEvent(new Event('pointerdown', { cancelable: true }));
    const down = new KeyboardEvent('keydown', {
      key: ' ',
      ctrlKey: true,
      shiftKey: true,
      cancelable: true,
    });
    document.dispatchEvent(down);
    await vi.advanceTimersByTimeAsync(0);
    expect(down.defaultPrevented).toBe(false);
    expect(getMicrophone).toHaveBeenCalledTimes(1); // only the listening's
    expect(voice.button.dataset.state).toBe('listening');
  });

  test('a locked message box leaves the icon usable, so listening can still be turned off', async () => {
    const { voice } = await listening();
    voice.setDisabled(true);
    expect(voice.button.disabled).toBe(false);
    voice.button.click();
    expect(voice.button.dataset.state).toBe('idle');
    expect(mic.track.stopped).toBe(true);
  });

  test('clicking the icon again releases the microphone and closes the audio', async () => {
    const { voice, ctx } = await listening();
    voice.button.click();
    expect(mic.track.stopped).toBe(true);
    expect(ctx.closed).toBe(true);
    expect(voice.button.dataset.state).toBe('idle');
    expect(textarea.placeholder).not.toMatch(/hold your mic/i);
    expect(announce).toHaveBeenLastCalledWith('Listening off');
  });

  test('a microphone that goes away turns listening off, and says so', async () => {
    const { voice, ctx } = await listening();
    mic.track.onended?.();
    expect(voice.button.dataset.state).toBe('idle');
    expect(ctx.closed).toBe(true);
    expect(onError).toHaveBeenCalledWith(expect.stringMatching(/microphone went away/));
  });

  test('the chat leaving the screen turns listening off at once', async () => {
    let active = true;
    const { voice } = await listening({ isActive: () => active });
    active = false;
    for (const fn of page.surface) fn();
    expect(voice.button.dataset.state).toBe('idle');
    expect(mic.track.stopped).toBe(true);
  });

  test('five minutes without speech turns listening off and says so', async () => {
    const { voice } = await listening();
    await vi.advanceTimersByTimeAsync(LISTEN_IDLE_MS);
    expect(voice.button.dataset.state).toBe('idle');
    expect(mic.track.stopped).toBe(true);
    expect(onError).toHaveBeenCalledWith(expect.stringMatching(/five minutes/));
  });

  test('speech restarts the idle clock', async () => {
    const { voice, ctx } = await listening();
    ctx.play(-Infinity, 500);
    await vi.advanceTimersByTimeAsync(LISTEN_IDLE_MS - 1_000);
    ctx.play(-25, 800);
    ctx.play(-Infinity, 1_000);
    await vi.advanceTimersByTimeAsync(2_000);
    expect(voice.button.dataset.state).toBe('listening');
  });

  test('a hidden page stops listening', async () => {
    const { voice } = await listening();
    Object.defineProperty(document, 'hidden', {
      configurable: true,
      value: true,
    });
    document.dispatchEvent(new Event('visibilitychange'));
    Object.defineProperty(document, 'hidden', {
      configurable: true,
      value: false,
    });
    expect(voice.button.dataset.state).toBe('idle');
    expect(mic.track.stopped).toBe(true);
  });

  test('a clip while the message box is locked is not transcribed, and says why', async () => {
    const { voice, ctx } = await listening();
    voice.setDisabled(true);
    speak(ctx);
    await vi.advanceTimersByTimeAsync(0);
    expect(server.transcribe).not.toHaveBeenCalled();
    expect(onError).toHaveBeenCalledWith(expect.stringMatching(/message box is locked/));
    expect(voice.button.dataset.state).toBe('listening');
  });

  test('a clip after the chat left the front turns listening off instead', async () => {
    let active = true;
    const { voice, ctx } = await listening({ isActive: () => active });
    active = false;
    speak(ctx);
    await vi.advanceTimersByTimeAsync(0);
    expect(server.transcribe).not.toHaveBeenCalled();
    expect(voice.button.dataset.state).toBe('idle');
  });

  test('a refused microphone says so and leaves listening off', async () => {
    getMicrophone.mockRejectedValueOnce(new Error('NotAllowedError'));
    const { voice } = await listening();
    expect(voice.button.dataset.state).toBe('idle');
    expect(onError).toHaveBeenCalledWith(expect.stringMatching(/microphone could not be opened/));
  });

  test('button and mic listed together: the icon is the listening toggle, not held', async () => {
    serverSays(['button', 'mic']);
    const { voice } = await listening();
    expect(voice.button.dataset.role).toBe('toggle');
    expect(voice.button.dataset.state).toBe('listening');
    voice.button.dispatchEvent(new Event('pointerdown', { cancelable: true }));
    await vi.advanceTimersByTimeAsync(0);
    expect(getMicrophone).toHaveBeenCalledTimes(1); // only the listening's
  });

  test('key and mic together: the key holds to talk, but not while listening, and listening waits for a hold', async () => {
    serverSays(['key', 'mic']);
    textarea.placeholder = 'Message the agent…';
    const Recorder = class extends EventTarget {
      mimeType = '';
      start() {}
      stop() {
        this.dispatchEvent(new Event('stop'));
      }
    };
    const voice = build({ Recorder });
    await voice.checkAvailability();
    expect(textarea.placeholder).toBe(
      'Message the agent… (click the mic to listen, or hold Ctrl + Shift + Space to talk)'
    );
    const chord = () =>
      new KeyboardEvent('keydown', { key: ' ', ctrlKey: true, shiftKey: true, cancelable: true });
    // Holding the key: a click on the icon starts no listening until it ends.
    document.dispatchEvent(chord());
    await vi.advanceTimersByTimeAsync(0);
    expect(voice.button.dataset.state).toBe('recording');
    voice.button.click();
    await vi.advanceTimersByTimeAsync(0);
    expect(FakeAudioContext.made).toHaveLength(0);
    document.dispatchEvent(new KeyboardEvent('keyup', { key: ' ' }));
    await vi.advanceTimersByTimeAsync(0);
    // Listening: the key is ignored.
    voice.button.click();
    await vi.advanceTimersByTimeAsync(0);
    expect(voice.button.dataset.state).toBe('listening');
    const down = chord();
    document.dispatchEvent(down);
    await vi.advanceTimersByTimeAsync(0);
    expect(down.defaultPrevented).toBe(false);
    expect(getMicrophone).toHaveBeenCalledTimes(2); // the hold's, then the listening's
  });

  test('disposing the input stops listening', async () => {
    const { voice } = await listening();
    voice.dispose();
    expect(mic.track.stopped).toBe(true);
  });
});
