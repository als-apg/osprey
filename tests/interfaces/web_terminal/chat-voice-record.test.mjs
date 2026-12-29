// @ts-check
/**
 * Unit tests for chat-voice-record.js: a hold that goes wrong, or on too long,
 * never leaves the microphone on (the holds that go well are in
 * chat-voice.test.mjs):
 *   npx vitest run tests/interfaces/web_terminal/chat-voice-record.test.mjs
 */

import { afterEach, beforeEach, expect, test, vi } from 'vitest';

import {
  MAX_RECORDING_MS,
  createHoldRecorder,
} from '../../../src/osprey/interfaces/web_terminal/static/js/chat-voice-record.js';
import {
  FakeRecorder,
  getUserMedia,
  micIsOn,
  openMicrophone,
  stubRecording,
} from './_voice-fake.mjs';

const onClip = vi.fn();
const onError = vi.fn();
/** @type {ReturnType<typeof createHoldRecorder>} */
let recorder;

/** Hold for *ms*, then release. */
async function hold(ms = 1_000) {
  void recorder.start();
  await vi.advanceTimersByTimeAsync(ms);
  recorder.stop();
}

beforeEach(() => {
  vi.useFakeTimers();
  stubRecording();
  onClip.mockReset();
  onError.mockReset();
  recorder = createHoldRecorder({ onClip, onError, onTooShort: () => {}, onChange: () => {} });
});

afterEach(() => {
  Reflect.deleteProperty(navigator, 'mediaDevices');
  vi.unstubAllGlobals();
  vi.useRealTimers();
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
  [
    'a recorder that fails midway',
    () => setTimeout(() => FakeRecorder.made[0].dispatchEvent(new Event('error')), 500),
    /^Recording failed/,
  ],
])('%s is said, and the next hold starts afresh', async (_what, fail, message) => {
  fail();
  await hold();
  expect(micIsOn()).toBe(false);
  expect(onClip).not.toHaveBeenCalled();
  expect(onError.mock.calls).toEqual([[expect.stringMatching(message)]]);
  FakeRecorder.breaks = false;
  await hold();
  expect(onClip).toHaveBeenCalledTimes(1);
});

test('a release before the microphone opened leaves it off', async () => {
  /** @type {(stream: any) => void} */
  let grant = () => {};
  getUserMedia.mockReturnValue(new Promise((resolve) => (grant = resolve)));
  await hold();
  grant(openMicrophone());
  await vi.advanceTimersByTimeAsync(0);
  expect(micIsOn()).toBe(false);
  expect(recorder.state()).toBe('idle');
});

test('a recording ends by itself after a minute, and is handed over', async () => {
  void recorder.start();
  await vi.advanceTimersByTimeAsync(MAX_RECORDING_MS);
  expect(micIsOn()).toBe(false);
  expect(onClip).toHaveBeenCalledTimes(1);
});
