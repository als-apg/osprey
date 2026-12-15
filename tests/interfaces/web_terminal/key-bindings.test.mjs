// @ts-check
/**
 * Unit tests for key-bindings.js, the one definition of the shortcuts a menu
 * row shows:
 *   npx vitest run tests/interfaces/web_terminal/key-bindings.test.mjs
 *
 * Pins the hint each platform prints, that every non-native hint is a chord
 * its own matcher claims, and that the matchers claim exactly what
 * terminal.js and collapsible.js have always claimed.
 */

import { test, expect, describe, afterEach } from 'vitest';

import {
  KEY_BINDINGS,
  bindingFor,
  hintFor,
  keyFor,
  matcherFor,
} from '../../../src/osprey/interfaces/web_terminal/static/js/key-bindings.js';

/** @param {string} value */
function stubPlatform(value) {
  Object.defineProperty(navigator, 'platform', { value, configurable: true });
  Object.defineProperty(navigator, 'userAgentData', { value: undefined, configurable: true });
}

/**
 * @param {Partial<KeyboardEventInit> & {key: string, type?: string}} init
 * @returns {KeyboardEvent}
 */
function keyEvent(init) {
  const { type = 'keydown', ...rest } = init;
  return new KeyboardEvent(type, { bubbles: true, cancelable: true, ...rest });
}

afterEach(() => stubPlatform(''));

describe('hintFor', () => {
  test.each([
    ['terminal-copy', 'MacIntel', '⌘C'],
    ['terminal-copy', 'Linux x86_64', 'Ctrl+Shift+C'],
    ['terminal-copy', 'Win32', 'Ctrl+Shift+C'],
    ['sidebar-toggle', 'MacIntel', '⌘\\'],
    ['sidebar-toggle', 'Linux x86_64', 'Ctrl+\\'],
    ['theme-toggle', 'MacIntel', '⌘⇧L'],
    ['theme-toggle', 'Linux x86_64', 'Ctrl+Shift+L'],
    ['palette', 'MacIntel', '⌘K'],
    ['palette', 'Win32', 'Ctrl+K'],
    ['settings', 'MacIntel', '⌘,'],
    ['settings', 'Linux x86_64', 'Ctrl+,'],
  ])('%s on %s reads %s', (id, platform, hint) => {
    stubPlatform(platform);
    expect(hintFor(id)).toBe(hint);
  });

  test('reads the platform at call time, not at import', () => {
    stubPlatform('MacIntel');
    expect(hintFor('sidebar-toggle')).toBe('⌘\\');
    stubPlatform('Linux x86_64');
    expect(hintFor('sidebar-toggle')).toBe('Ctrl+\\');
  });

  test('an unknown id throws rather than printing nothing', () => {
    expect(() => hintFor('no-such-binding')).toThrow(/no-such-binding/);
  });
});

describe('platform descriptors', () => {
  test('the bindings are exactly these five', () => {
    expect(Object.keys(KEY_BINDINGS).sort()).toEqual([
      'palette',
      'settings',
      'sidebar-toggle',
      'terminal-copy',
      'theme-toggle',
    ]);
  });

  test('terminal-copy is native on macOS (the browser copy) and claimed elsewhere', () => {
    expect(bindingFor('terminal-copy', true)).toEqual({ hint: '⌘C', native: true });
    const other = bindingFor('terminal-copy', false);
    expect('matcher' in other && other.matcher).toBe(matcherFor('terminal-copy'));
  });

  // A hint a row prints must be a chord something answers to: the browser
  // (native) or the binding's own matcher.
  test.each([
    ['terminal-copy', false, { key: 'C', ctrlKey: true, shiftKey: true }],
    ['sidebar-toggle', true, { key: '\\', metaKey: true }],
    ['sidebar-toggle', false, { key: '\\', ctrlKey: true }],
    ['theme-toggle', true, { key: 'L', metaKey: true, shiftKey: true }],
    ['theme-toggle', false, { key: 'L', ctrlKey: true, shiftKey: true }],
    ['palette', true, { key: 'k', metaKey: true }],
    ['palette', false, { key: 'k', ctrlKey: true }],
    ['settings', true, { key: ',', metaKey: true }],
    ['settings', false, { key: ',', ctrlKey: true }],
  ])('%s (mac=%s) claims the chord it hints', (id, mac, init) => {
    stubPlatform(mac ? 'MacIntel' : 'Linux x86_64');
    const descriptor = bindingFor(id, mac);
    expect('matcher' in descriptor).toBe(true);
    if ('matcher' in descriptor) expect(descriptor.matcher(keyEvent(init))).toBe(true);
  });

  test('keyFor gives collapsible.js the bare sidebar key', () => {
    expect(keyFor('sidebar-toggle')).toBe('\\');
    expect(() => keyFor('terminal-copy')).toThrow();
  });
});

describe('terminal-copy matcher', () => {
  const matches = matcherFor('terminal-copy');

  test.each([['c'], ['C']])('claims Ctrl+Shift+C (key %s) on every platform', (key) => {
    for (const platform of ['MacIntel', 'Linux x86_64']) {
      stubPlatform(platform);
      expect(matches(keyEvent({ key, ctrlKey: true, shiftKey: true }))).toBe(true);
    }
  });

  test.each([
    ['plain Ctrl+C', { key: 'c', ctrlKey: true }],
    ['Cmd+C', { key: 'c', metaKey: true }],
    ['Cmd+Ctrl+Shift+C', { key: 'c', metaKey: true, ctrlKey: true, shiftKey: true }],
    ['Ctrl+Alt+Shift+C', { key: 'c', altKey: true, ctrlKey: true, shiftKey: true }],
    ['the keyup', { type: 'keyup', key: 'C', ctrlKey: true, shiftKey: true }],
    ['Ctrl+Shift+V', { key: 'v', ctrlKey: true, shiftKey: true }],
  ])('leaves %s alone', (_name, init) => {
    expect(matches(keyEvent(init))).toBe(false);
  });
});

describe('sidebar-toggle matcher', () => {
  const matches = matcherFor('sidebar-toggle');

  test.each([
    ['Cmd+\\', { key: '\\', metaKey: true }],
    ['Ctrl+\\', { key: '\\', ctrlKey: true }],
  ])('claims %s', (_name, init) => {
    expect(matches(keyEvent(init))).toBe(true);
  });

  test.each([
    ['bare \\', { key: '\\' }],
    ['Ctrl+Shift+\\', { key: '\\', ctrlKey: true, shiftKey: true }],
    ['Cmd+Alt+\\', { key: '\\', metaKey: true, altKey: true }],
    ['Ctrl+/', { key: '/', ctrlKey: true }],
  ])('leaves %s alone', (_name, init) => {
    expect(matches(keyEvent(init))).toBe(false);
  });
});

describe('theme-toggle matcher', () => {
  const matches = matcherFor('theme-toggle');

  test.each([['l'], ['L']])('claims Cmd+Shift+%s on macOS', (key) => {
    stubPlatform('MacIntel');
    expect(matches(keyEvent({ key, metaKey: true, shiftKey: true }))).toBe(true);
  });

  test('claims Ctrl+Shift+L elsewhere', () => {
    stubPlatform('Linux x86_64');
    expect(matches(keyEvent({ key: 'L', ctrlKey: true, shiftKey: true }))).toBe(true);
  });

  test.each([
    ['MacIntel', 'Ctrl+Shift+L', { key: 'L', ctrlKey: true, shiftKey: true }],
    ['MacIntel', 'Cmd+L', { key: 'l', metaKey: true }],
    ['MacIntel', 'Cmd+Ctrl+Shift+L', { key: 'L', metaKey: true, ctrlKey: true, shiftKey: true }],
    ['MacIntel', 'Cmd+Alt+Shift+L', { key: 'L', metaKey: true, altKey: true, shiftKey: true }],
    ['MacIntel', 'the keyup', { type: 'keyup', key: 'L', metaKey: true, shiftKey: true }],
    ['Linux x86_64', 'Cmd+Shift+L', { key: 'L', metaKey: true, shiftKey: true }],
    ['Linux x86_64', 'Ctrl+L', { key: 'l', ctrlKey: true }],
    ['Linux x86_64', 'Ctrl+Shift+K', { key: 'K', ctrlKey: true, shiftKey: true }],
  ])('on %s leaves %s alone', (platform, _name, init) => {
    stubPlatform(platform);
    expect(matches(keyEvent(init))).toBe(false);
  });
});

describe('palette and settings matchers', () => {
  test('the palette chord follows the platform', () => {
    const matches = matcherFor('palette');
    stubPlatform('MacIntel');
    expect(matches(keyEvent({ key: 'K', metaKey: true }))).toBe(true);
    expect(matches(keyEvent({ key: 'k', ctrlKey: true }))).toBe(false);
    stubPlatform('Linux x86_64');
    expect(matches(keyEvent({ key: 'k', ctrlKey: true }))).toBe(true);
    expect(matches(keyEvent({ key: 'k', metaKey: true }))).toBe(false);
    expect(matches(keyEvent({ key: 'j', ctrlKey: true }))).toBe(false);
  });

  test('the settings chord follows the platform and takes no Shift or Alt', () => {
    const matches = matcherFor('settings');
    stubPlatform('MacIntel');
    expect(matches(keyEvent({ key: ',', metaKey: true }))).toBe(true);
    expect(matches(keyEvent({ key: ',', metaKey: true, shiftKey: true }))).toBe(false);
    expect(matches(keyEvent({ key: ',', metaKey: true, altKey: true }))).toBe(false);
    expect(matches(keyEvent({ key: ',', ctrlKey: true }))).toBe(false);
    stubPlatform('Linux x86_64');
    expect(matches(keyEvent({ key: ',', ctrlKey: true }))).toBe(true);
  });
});
