// @ts-check
/**
 * Unit tests for chat-voice-shortcut.js -- the key held to talk with voice
 * input's `key` input (`web.voice.key`):
 *   ./node_modules/.bin/vitest run tests/interfaces/web_terminal/chat-voice-shortcut.test.mjs
 *
 * What is pinned: the combinations a deployment may name are understood, with
 * the label and ARIA name the page shows; ones the chat cannot use, and ones
 * the page already answers to, are refused; a key event matches only with
 * exactly the combination's modifiers, a letter by its physical key; and
 * letting go of the key or one of its modifiers ends a hold.
 */

import { describe, expect, test } from 'vitest';

import {
  matchesShortcut,
  parseShortcut,
  releasesShortcut,
} from '../../../src/osprey/interfaces/web_terminal/static/js/chat-voice-shortcut.js';

/** @typedef {import('../../../src/osprey/interfaces/web_terminal/static/js/chat-voice-shortcut.js').Shortcut} Shortcut */

/** @param {string} text */
const parsed = (text) => /** @type {Shortcut} */ (parseShortcut(text));

describe('parseShortcut', () => {
  test.each([
    [
      'Ctrl+Shift+Space',
      {
        key: ' ',
        code: 'Space',
        ctrl: true,
        shift: true,
        label: 'Ctrl + Shift + Space',
        aria: 'Control+Shift+Space',
      },
    ],
    ['ctrl + space', { key: ' ', code: 'Space', ctrl: true, label: 'Ctrl + Space' }],
    ['Alt+M', { key: 'M', code: 'KeyM', alt: true, label: 'Alt + M', aria: 'Alt+M' }],
    ['Ctrl+1', { key: '1', code: 'Digit1', ctrl: true, label: 'Ctrl + 1' }],
    ['F8', { key: 'F8', code: '', ctrl: false, label: 'F8', aria: 'F8' }],
    ['Shift+F2', { key: 'F2', shift: true, label: 'Shift + F2' }],
  ])('%j is understood', (text, expected) => {
    expect(parseShortcut(text)).toMatchObject(expected);
  });

  test.each([
    [''],
    [null],
    ['Ctrl'],
    ['Ctrl+A+B'],
    ['M'],
    ['Enter'],
    ['Ctrl+Escape'],
    ['Tab'],
    // Chords the page already answers to: the palette, the sidebar, terminal copy.
    ['Ctrl+K'],
    ['Cmd+K'],
    ['Ctrl+\\'],
    ['Meta+\\'],
    ['Ctrl+Shift+C'],
  ])('%j is refused', (text) => {
    expect(parseShortcut(text)).toBeNull();
  });
});

describe('matchesShortcut', () => {
  test.each([
    [{ key: ' ', code: 'Space', ctrlKey: true, shiftKey: true }, true],
    [{ key: ' ', ctrlKey: true, shiftKey: true }, true], // no physical key: by name
    [{ key: ' ', code: 'Space' }, false],
    [{ key: ' ', code: 'Space', ctrlKey: true }, false],
    [{ key: ' ', code: 'Space', ctrlKey: true, shiftKey: true, altKey: true }, false],
    [{ key: 'k', code: 'KeyK', ctrlKey: true, shiftKey: true }, false],
  ])('%j against Ctrl + Shift + Space is %s', (init, matches) => {
    expect(matchesShortcut(new KeyboardEvent('keydown', init), parsed('Ctrl+Shift+Space'))).toBe(
      matches
    );
  });

  test('a letter is matched by its physical key: Option + M on macOS, which types µ', () => {
    const altM = parsed('Alt+M');
    expect(
      matchesShortcut(new KeyboardEvent('keydown', { key: 'µ', code: 'KeyM', altKey: true }), altM)
    ).toBe(true);
    expect(
      matchesShortcut(new KeyboardEvent('keydown', { key: 'm', code: 'KeyN', altKey: true }), altM)
    ).toBe(false);
  });

  test('a letter matches whatever its case where no physical key is known', () => {
    expect(
      matchesShortcut(new KeyboardEvent('keydown', { key: 'm', altKey: true }), parsed('Alt+M'))
    ).toBe(true);
  });

  test('a function key is matched by name', () => {
    expect(
      matchesShortcut(new KeyboardEvent('keydown', { key: 'F8', code: 'F8' }), parsed('F8'))
    ).toBe(true);
  });
});

describe('releasesShortcut', () => {
  test.each([
    [{ key: ' ', code: 'Space' }, true],
    [{ key: 'Control' }, true],
    [{ key: 'Shift' }, true],
    [{ key: 'Alt' }, false],
    [{ key: 'a', code: 'KeyA' }, false],
  ])('letting go of %j ends a Ctrl + Shift + Space hold: %s', (init, ends) => {
    expect(releasesShortcut(new KeyboardEvent('keyup', init), parsed('Ctrl+Shift+Space'))).toBe(
      ends
    );
  });

  test('letting go of the physical key ends an Alt + M hold, whatever it typed', () => {
    expect(
      releasesShortcut(new KeyboardEvent('keyup', { key: 'µ', code: 'KeyM' }), parsed('Alt+M'))
    ).toBe(true);
  });
});
