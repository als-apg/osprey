// @ts-check
/**
 * OSPREY Web Terminal — the key held to talk in voice input's `key` mode
 * (chat-voice.js): `web.voice.key` parsed into a combination, and matched
 * against key events.
 *
 * A letter, digit or Space is matched by its physical key (`event.code`), so
 * a chord like Alt + M still matches on macOS, where Option + M types `µ`;
 * any other key (F8, Pause) is matched by its name. A chord the page already
 * answers to (key-bindings.js, the command palette) is refused, so the talk
 * key never shadows it.
 *
 * @module chat-voice-shortcut
 */

import { KEY_BINDINGS } from './key-bindings.js';

/**
 * A key combination held to talk. `code` is set for a letter, digit or Space,
 * and is what a key event is matched by then; `key` is the name the event
 * carries otherwise.
 * @typedef {{ key: string, code: string, ctrl: boolean, alt: boolean, shift: boolean,
 *   meta: boolean, label: string, aria: string }} Shortcut
 */

/** Modifier names `web.voice.key` may use, by the flag each sets. */
const MODIFIERS = /** @type {Record<string, 'ctrl' | 'alt' | 'shift' | 'meta'>} */ ({
  ctrl: 'ctrl',
  control: 'ctrl',
  alt: 'alt',
  option: 'alt',
  shift: 'shift',
  meta: 'meta',
  cmd: 'meta',
  command: 'meta',
  win: 'meta',
  super: 'meta',
});
const ARIA_MODIFIERS = { ctrl: 'Control', alt: 'Alt', shift: 'Shift', meta: 'Meta' };
const LABEL_MODIFIERS = { ctrl: 'Ctrl', alt: 'Alt', shift: 'Shift', meta: 'Meta' };
/** Keys that already do something on the chat, so never a talk key. */
const RESERVED_KEYS = new Set(['escape', 'enter', 'tab']);

/**
 * The physical key (`event.code`) a letter, digit or Space is matched by;
 * empty for any other key, which is matched by name.
 * @param {string} key
 * @returns {string}
 */
function codeFor(key) {
  if (key === ' ') return 'Space';
  if (/^[a-z]$/i.test(key)) return `Key${key.toUpperCase()}`;
  if (/^[0-9]$/.test(key)) return `Digit${key}`;
  return '';
}

/**
 * Whether the page already answers to *shortcut*: a chord of key-bindings.js
 * (sidebar toggle, terminal copy), or the command palette's Ctrl + K / ⌘K
 * (palette-boot.js), which is kept on every platform.
 * @param {Shortcut} shortcut
 * @returns {boolean}
 */
function claimedElsewhere(shortcut) {
  const event = /** @type {KeyboardEvent} */ (
    /** @type {unknown} */ ({
      type: 'keydown',
      key: shortcut.key,
      code: shortcut.code,
      ctrlKey: shortcut.ctrl,
      altKey: shortcut.alt,
      shiftKey: shortcut.shift,
      metaKey: shortcut.meta,
    })
  );
  if (Object.values(KEY_BINDINGS).some((binding) => binding.matcher(event))) return true;
  return (
    shortcut.key.toLowerCase() === 'k' &&
    (shortcut.ctrl || shortcut.meta) &&
    !shortcut.alt &&
    !shortcut.shift
  );
}

/**
 * Parse a key combination such as "Ctrl+Shift+Space", "Alt+M" or "F8".
 *
 * Null when it is not one the page can use: empty, two keys, a key the chat
 * already uses (Esc, Enter, Tab), a chord the page already answers to
 * (Ctrl + K, Ctrl + \, Ctrl + Shift + C), or a single character with no
 * modifier, which would stop that character typing in the box.
 * @param {unknown} text
 * @returns {Shortcut | null}
 */
export function parseShortcut(text) {
  const parts = String(text ?? '')
    .split('+')
    .map((part) => part.trim())
    .filter(Boolean);
  const flags = { ctrl: false, alt: false, shift: false, meta: false };
  /** @type {string | null} */
  let key = null;
  for (const part of parts) {
    const modifier = MODIFIERS[part.toLowerCase()];
    if (modifier) flags[modifier] = true;
    else if (key === null) key = part;
    else return null;
  }
  if (key === null) return null;
  const value = /^space(bar)?$/i.test(key) ? ' ' : key;
  const held = /** @type {Array<'ctrl' | 'alt' | 'shift' | 'meta'>} */ (
    ['ctrl', 'alt', 'shift', 'meta'].filter((m) => flags[/** @type {'ctrl'} */ (m)])
  );
  if (RESERVED_KEYS.has(value.toLowerCase())) return null;
  if (value.length === 1 && value !== ' ' && held.length === 0) return null;
  const name = value === ' ' ? 'Space' : value.length === 1 ? value.toUpperCase() : value;
  const shortcut = Object.freeze({
    key: value,
    code: codeFor(value),
    ...flags,
    label: [...held.map((m) => LABEL_MODIFIERS[m]), name].join(' + '),
    aria: [...held.map((m) => ARIA_MODIFIERS[m]), name].join('+'),
  });
  return claimedElsewhere(shortcut) ? null : shortcut;
}

/**
 * Whether a key event is the shortcut's key: by physical key where the
 * shortcut has one and the event carries one (a virtual keyboard may not),
 * else by name.
 * @param {KeyboardEvent} e
 * @param {Shortcut} shortcut
 */
function isKeyOf(e, shortcut) {
  if (shortcut.code && e.code) return e.code === shortcut.code;
  return String(e.key).toLowerCase() === shortcut.key.toLowerCase();
}

/**
 * Whether a key event is the shortcut: its key, with exactly its modifiers.
 * @param {KeyboardEvent} e
 * @param {Shortcut} shortcut
 * @returns {boolean}
 */
export function matchesShortcut(e, shortcut) {
  return (
    isKeyOf(e, shortcut) &&
    e.ctrlKey === shortcut.ctrl &&
    e.altKey === shortcut.alt &&
    e.shiftKey === shortcut.shift &&
    e.metaKey === shortcut.meta
  );
}

/**
 * Whether a key-up event ends a hold of *shortcut*: its key, or one of its
 * modifiers.
 * @param {KeyboardEvent} e
 * @param {Shortcut} shortcut
 */
export function releasesShortcut(e, shortcut) {
  if (isKeyOf(e, shortcut)) return true;
  const lower = String(e.key).toLowerCase();
  return (
    (shortcut.ctrl && lower === 'control') ||
    (shortcut.alt && lower === 'alt') ||
    (shortcut.shift && lower === 'shift') ||
    (shortcut.meta && lower === 'meta')
  );
}
