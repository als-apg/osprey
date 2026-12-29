// @ts-check
/**
 * Unit tests for chat-voice-shortcut.js, the key held to talk (`web.voice.shortcut`):
 *   npx vitest run tests/interfaces/web_terminal/chat-voice-shortcut.test.mjs
 */

import { expect, test } from 'vitest';

import {
  matchesShortcut,
  parseShortcut,
  releasesShortcut,
} from '../../../src/osprey/interfaces/web_terminal/static/js/chat-voice-shortcut.js';

/** @param {string} text */
const parsed = (text) =>
  /** @type {import('../../../src/osprey/interfaces/web_terminal/static/js/chat-voice-shortcut.js').Shortcut} */ (
    parseShortcut(text)
  );
const CHORD = { key: ' ', code: 'Space', ctrlKey: true, shiftKey: true };

test.each([
  ['Ctrl+Shift+Space', CHORD, true],
  ['control + shift + spacebar', { ...CHORD, code: '' }, true], // a virtual keyboard: by name
  ['Ctrl+Shift+Space', { ...CHORD, shiftKey: false }, false],
  ['Ctrl+Shift+Space', { ...CHORD, altKey: true }, false],
  // By physical key: Option + M on macOS types µ, and AZERTY has M elsewhere.
  ['Alt+M', { key: 'µ', code: 'KeyM', altKey: true }, true],
  ['Alt+M', { key: 'm', code: 'Semicolon', altKey: true }, false],
  ['Ctrl+1', { key: '!', code: 'Digit1', ctrlKey: true }, true],
  ['F8', { key: 'F8', code: 'F8' }, true],
])('%j against the key event %j is %s', (text, init, matches) => {
  expect(matchesShortcut(new KeyboardEvent('keydown', init), parsed(text))).toBe(matches);
});

test.each([
  [''],
  ['Ctrl'],
  ['Ctrl+A+B'],
  ['M'], // it could not be typed any more
  ['Enter'],
  ['Ctrl+Shift+C'], // a chord of key-bindings.js
])('%j is refused', (text) => {
  expect(parseShortcut(text)).toBeNull();
});

test.each([
  ['Ctrl+Shift+Space', { key: ' ', code: 'Space' }, true],
  ['Ctrl+Shift+Space', { key: 'Shift' }, true],
  ['Ctrl+Shift+Space', { key: 'Alt' }, false],
  ['Alt+M', { key: 'µ', code: 'KeyM' }, true],
])('a hold of %j, letting go of %j: over is %s', (text, init, ends) => {
  expect(releasesShortcut(new KeyboardEvent('keyup', init), parsed(text))).toBe(ends);
});
