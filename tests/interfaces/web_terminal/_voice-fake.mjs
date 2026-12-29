// @ts-check
/**
 * The browser's microphone and MediaRecorder, stood in for by the voice input
 * tests. `stubRecording()` puts them on the page, fresh for each test; the
 * test takes them off with `vi.unstubAllGlobals()` and by deleting
 * `navigator.mediaDevices`.
 */

import { vi } from 'vitest';

/** Every microphone track handed out, in order. */
/** @type {Array<{ live: boolean, stop: () => void, onended: (() => void) | null }>} */
export const tracks = [];
export const micIsOn = () => tracks.some((track) => track.live);
export const getUserMedia = vi.fn();

/** The browser hands over a microphone. */
export function openMicrophone() {
  const track = { live: true, stop: () => void (track.live = false), onended: null };
  tracks.push(track);
  return { getTracks: () => [track] };
}

/** One chunk of "audio" per recording. */
export class FakeRecorder extends EventTarget {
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

export function stubRecording() {
  tracks.length = 0;
  FakeRecorder.made = [];
  FakeRecorder.breaks = false;
  getUserMedia.mockReset().mockImplementation(async () => openMicrophone());
  vi.stubGlobal('MediaRecorder', FakeRecorder);
  Object.defineProperty(navigator, 'mediaDevices', { configurable: true, value: { getUserMedia } });
}
