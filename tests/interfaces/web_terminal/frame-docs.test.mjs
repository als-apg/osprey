// @ts-check
/**
 * The documents of a window's panel frames (frame-docs.js):
 *   npx vitest run tests/interfaces/web_terminal/frame-docs.test.mjs
 *
 * Covered: the frames there at the call, a frame added later (at once, and
 * again on its load), a frame whose document cannot be read, and stopping.
 */

import { test, expect, afterEach, vi } from 'vitest';

import { watchFrameDocs } from '../../../src/osprey/interfaces/web_terminal/static/js/frame-docs.js';

afterEach(() => {
  document.body.innerHTML = '';
});

/** @returns {HTMLIFrameElement} */
function addFrame() {
  const frame = document.createElement('iframe');
  document.body.append(frame);
  return frame;
}

test('hands over the document of every frame already there', () => {
  const a = addFrame();
  const b = addFrame();
  const seen = vi.fn();

  const stop = watchFrameDocs(document, seen);

  expect(seen.mock.calls.map(([doc]) => doc)).toEqual([a.contentDocument, b.contentDocument]);
  expect(seen.mock.calls[0][1]).toBe(a);
  stop();
});

test('hands over a frame document again on each load', () => {
  const seen = vi.fn();
  const stop = watchFrameDocs(document, seen);
  const frame = addFrame();
  seen.mockClear();

  frame.dispatchEvent(new Event('load'));

  expect(seen).toHaveBeenCalledTimes(1);
  expect(seen).toHaveBeenCalledWith(frame.contentDocument, frame);
  stop();
});

test('hands over a frame added later without waiting for its load', async () => {
  const seen = vi.fn();
  const stop = watchFrameDocs(document, seen);

  const frame = addFrame();
  await Promise.resolve();

  expect(seen).toHaveBeenCalledWith(frame.contentDocument, frame);
  stop();
});

test('skips a frame whose document cannot be read', () => {
  const frame = addFrame();
  Object.defineProperty(frame, 'contentDocument', {
    get() {
      throw new DOMException('cross-origin', 'SecurityError');
    },
  });
  const seen = vi.fn();

  const stop = watchFrameDocs(document, seen);

  expect(seen).not.toHaveBeenCalled();
  stop();
});

test('a load of something that is no frame is ignored', () => {
  const seen = vi.fn();
  const stop = watchFrameDocs(document, seen);
  const img = document.createElement('img');
  document.body.append(img);

  img.dispatchEvent(new Event('load'));

  expect(seen).not.toHaveBeenCalled();
  stop();
});

test('stops watching', () => {
  const seen = vi.fn();
  const stop = watchFrameDocs(document, seen);
  const frame = addFrame();
  seen.mockClear();

  stop();
  frame.dispatchEvent(new Event('load'));

  expect(seen).not.toHaveBeenCalled();
});
