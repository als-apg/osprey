// @ts-check
/**
 * Unit tests for how chat-voice-listen.js cuts speech out of a stream of
 * sound (the microphone around it is in chat-voice.test.mjs):
 *   npx vitest run tests/interfaces/web_terminal/chat-voice-listen.test.mjs
 *
 * Sound is stood in for by frames of constant level (dBFS).
 */

import { beforeEach, describe, expect, test } from 'vitest';

import {
  LISTEN,
  createClipCutter,
  encodeWav,
} from '../../../src/osprey/interfaces/web_terminal/static/js/chat-voice-listen.js';

const RATE = 16_000;
const FRAME_MS = 50;
/** A push-to-talk microphone whose button is up. */
const MUTED = -Infinity;

/** The server's speech.MAX_CLIP_BYTES. */
const MAX_CLIP_BYTES = 2 * 1024 * 1024;

test('a clip is a 16-bit mono WAV at 16 kHz, and the longest is one the server takes', async () => {
  const clip = encodeWav([new Float32Array((48_000 * LISTEN.maxClipMs) / 1000).fill(0.5)], 48_000);
  expect(clip.type).toBe('audio/wav');
  expect(clip.size).toBeLessThan(MAX_CLIP_BYTES);
  const view = new DataView(await clip.arrayBuffer());
  const tag = (/** @type {number} */ at) =>
    String.fromCharCode(...new Uint8Array(view.buffer.slice(at, at + 4)));
  expect([tag(0), tag(8), tag(12), tag(36)]).toEqual(['RIFF', 'WAVE', 'fmt ', 'data']);
  expect(view.getUint16(22, true)).toBe(1); // channels
  expect(view.getUint32(24, true)).toBe(RATE);
  expect(view.getUint16(34, true)).toBe(16); // bits per sample
  expect(view.getUint32(40, true)).toBe((2 * RATE * LISTEN.maxClipMs) / 1000);
  expect(view.getInt16(44, true)).toBeCloseTo(0.5 * 0x7fff, -1);
});

describe('createClipCutter', () => {
  /** Each clip's length in seconds, and whether it was cut at the longest length. */
  /** @type {Array<{ seconds: number, full: boolean }>} */
  let clips;
  let starts = 0;
  /** @type {ReturnType<typeof createClipCutter>} */
  let feed;

  /** Feed *ms* of sound at *db*. */
  function play(/** @type {number} */ db, /** @type {number} */ ms) {
    const frame = new Float32Array((RATE * FRAME_MS) / 1000).fill(10 ** (db / 20));
    for (let t = 0; t < ms; t += FRAME_MS) feed(frame, RATE);
  }

  beforeEach(() => {
    clips = [];
    starts = 0;
    feed = createClipCutter({
      onStart: () => (starts += 1),
      onClip: (clip, full) => clips.push({ seconds: (clip.size - 44) / 2 / RATE, full }),
    });
  });

  test.each([
    ['a muted microphone', MUTED, 5_000],
    ['the hum of a room', -50, 5_000],
    ['a click', -20, LISTEN.startMs - FRAME_MS],
  ])('%s starts no clip', (_what, db, ms) => {
    if (ms < 1_000) play(MUTED, 500);
    play(db, ms);
    play(MUTED, 1_000);
    expect(starts).toBe(0);
  });

  test('a bump too short to be speech is dropped', () => {
    play(MUTED, 500);
    play(-20, 200);
    play(MUTED, 1_000);
    expect(starts).toBe(1);
    expect(clips).toEqual([]);
  });

  test('speech is one clip, a short pause included, with its lead-in and the quiet that ends it', () => {
    play(-60, 1_000);
    play(-25, 800);
    play(-60, LISTEN.endMs - 2 * FRAME_MS);
    play(-25, 800);
    play(-60, 1_000);
    expect(clips).toHaveLength(1);
    const spoken = (800 + LISTEN.endMs - 2 * FRAME_MS + 800 + LISTEN.endMs) / 1000;
    expect(clips[0].seconds).toBeGreaterThan(spoken + 0.1);
    expect(clips[0].seconds).toBeLessThan(spoken + (LISTEN.preRollMs + 2 * FRAME_MS) / 1000);
  });

  test('a room that gets louder gives one full clip, and is the quiet level from then on', () => {
    play(MUTED, 1_000);
    play(-50, LISTEN.maxClipMs * 3);
    expect(clips.map(({ full }) => full)).toEqual([true]);
    play(-25, 1_000);
    play(-50, 1_000);
    expect(clips.map(({ full }) => full)).toEqual([true, false]);
  });
});
