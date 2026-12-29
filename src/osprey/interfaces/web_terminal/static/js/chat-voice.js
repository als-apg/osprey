// @ts-check
/**
 * OSPREY Web Terminal — Simple-mode operator chat: voice input.
 *
 * One mic icon beside Send. How the operator talks through it is the
 * deployment's choice, `web.voice.inputs` in its config, which the server
 * settles and sends with GET /api/speech/status: a list of the ways of
 * talking that are switched on, each acting only on its own input. Without
 * speech-to-text on the server, or with an empty list, there is no icon and
 * nothing else of this module runs.
 *
 *   button  click and hold the icon (or Space/Enter while it has focus),
 *           speak, release.
 *   key     hold the keyboard chord `web.voice.shortcut` anywhere on this page
 *           (a panel is a page of its own), speak, release. Ignored while `mic` is listening, and while
 *           focus is in another input or in an open menu or dialog. A chord
 *           the page cannot use (chat-voice-shortcut.js) turns this input
 *           off, with a notice.
 *   mic     click the icon to turn listening on or off, for a push-to-talk
 *           microphone whose own button only lets sound through while held:
 *           speech starts a clip and the quiet after it ends one
 *           (chat-voice-listen.js). Listening turns itself off after five
 *           minutes without speech, when the page is hidden, when the chat
 *           leaves the screen, when the microphone goes away, and after
 *           three clips in a row that ran to the longest length (a loud room,
 *           not speech). The server never lists it with `button`: both use
 *           the icon.
 *
 * The icon is red while the microphone is live: pulsing while it records,
 * steady while `mic` listens between clips. Each clip goes to the server's
 * speech-to-text route (chat-client.js, routes/speech.py: a locally run
 * Whisper model), one at a time in the order spoken, and the text is
 * inserted into the input box at the cursor for the operator to read, fix
 * and send. Nothing is ever sent to the agent from here. A new clip may be
 * recorded while the last one is still being transcribed.
 *
 * With `button` and `key` the microphone is opened when the hold starts and
 * released when it ends; Esc cancels a recording, and one runs at most a
 * minute. Browsers allow the microphone only on secure pages (https, or
 * localhost), so there is no icon on any other, and ask the operator's
 * permission the first time.
 *
 * @module chat-voice
 */

import { isTerminalSurface } from './agent-surface.js';
import { fetchSpeechStatus, transcribeSpeech } from './chat-client.js';
import { emitChat, postChatNotice } from './chat-events.js';
import { chatIcon } from './chat-icons.js';
import { createListener } from './chat-voice-listen.js';
import { createHoldRecorder, MIC_REFUSED } from './chat-voice-record.js';
import { parseShortcut, matchesShortcut, releasesShortcut } from './chat-voice-shortcut.js';
import { tabIsTaken } from './sidebar-tab-key.js';

/** Listening (`mic`) turns itself off after this long without speech. */
export const LISTEN_IDLE_MS = 5 * 60_000;
/** Clips waiting for the server beyond this many are dropped, with a notice. */
export const MAX_PENDING_CLIPS = 3;
/** Listening turns itself off after this many full-length clips in a row. */
export const MAX_FULL_CLIPS = 3;

/** @param {string} message - shown in the chat's log and spoken (chat-announce.js) */
const tell = (message) => void postChatNotice(message);
/** @param {string} text - spoken only: a change of state */
const announce = (text) => emitChat('notice', { text });

/**
 * Insert *text* into *textarea* at its cursor (in place of a selection), with
 * a space either side where it would otherwise run into a word, and leave the
 * cursor after it. While the box has focus the browser's own insert command is
 * used where it works, so the operator can undo the insertion; otherwise the
 * value is edited and an `input` event is sent, as chat.js listens for when
 * resizing the box.
 * @param {HTMLTextAreaElement} textarea
 * @param {string} text
 */
function insertAtCursor(textarea, text) {
  const { value, selectionStart: start, selectionEnd: end } = textarea;
  const before = value.slice(0, start);
  const after = value.slice(end);
  const lead = before && !/\s$/.test(before) ? ' ' : '';
  const trail = after && !/^\s/.test(after) ? ' ' : '';
  const insert = `${lead}${text}${trail}`;
  const expected = `${before}${insert}${after}`;
  const typed =
    document.activeElement === textarea &&
    document.execCommand?.('insertText', false, insert) &&
    textarea.value === expected;
  if (!typed) {
    textarea.value = expected;
    textarea.dispatchEvent(new Event('input', { bubbles: true }));
  }
  const cursor = before.length + insert.length;
  textarea.setSelectionRange(cursor, cursor);
}

/**
 * Start voice input as one of the chat's features (chat-features.js): ask the
 * server whether and how the operator may talk here, and put the mic icon in
 * front of Send. Problems are told in the chat's log. Voice waits while the
 * message box is locked (a hand-off in progress), as typing does.
 * @param {{ textarea: HTMLTextAreaElement, sendBtn: HTMLButtonElement, container: HTMLElement }} ctx
 * @returns {Promise<void>} settled once the icon is in place, or is not to be
 */
export async function initChatVoice({ textarea, sendBtn, container }) {
  const status = await fetchSpeechStatus().catch(() => null);
  if (!status?.available || !navigator.mediaDevices) return;

  /** The inputs switched on that this browser can serve. */
  const inputs = new Set(
    status.inputs.filter((kind) => (kind === 'mic' ? window.AudioContext : window.MediaRecorder))
  );
  const shortcut = inputs.has('key') ? parseShortcut(status.shortcut) : null;
  if (inputs.has('key') && !shortcut) {
    inputs.delete('key');
    tell(
      `The talk key "${status.shortcut}" cannot be used here (it is empty, or the page already uses it); the key input is off.`
    );
  }
  if (inputs.size === 0) return;
  /** What the icon does: turn listening on and off, be held, or only show the talk key's state. */
  const role = inputs.has('mic') ? 'toggle' : inputs.has('button') ? 'hold' : 'indicator';

  const button = /** @type {HTMLButtonElement} */ (document.createElement('button'));
  button.type = 'button';
  button.className = 'op-mic-btn';
  button.dataset.role = role;
  button.append(chatIcon('mic'));

  // The box's own hint, kept: voice only adds how to talk to it.
  const holds = [role === 'hold' ? 'the mic' : '', shortcut?.label ?? ''].filter(Boolean);
  const ways = [
    role === 'toggle' ? 'click the mic to listen' : '',
    holds.length ? `hold ${holds.join(' or ')} to talk` : '',
  ].filter(Boolean);
  const idlePlaceholder = `${textarea.placeholder} (${ways.join(', or ')})`;

  /** Whether the chat is what the Agent tile shows, and the tile is on screen. */
  const onScreen = () => !isTerminalSurface() && container.getClientRects().length > 0;

  // ---- Transcription, one clip at a time in the order spoken ---- //

  let queue = Promise.resolve();
  let pendingClips = 0;

  /**
   * Transcribe a clip and put the text in the input box, or say why there is
   * none. The box takes the focus only from the icon, or when nothing has it:
   * a key on its way to a card's button or to a hold must not land in the box.
   * @param {Blob} clip
   */
  async function deliver(clip) {
    try {
      const text = (await transcribeSpeech(clip)).trim();
      if (!text) {
        tell('No speech was recognised. Try again, closer to the microphone.');
        return;
      }
      const active = document.activeElement;
      const free = !active || active === document.body || active === button;
      if (free && !recorder.held()) textarea.focus();
      insertAtCursor(textarea, text);
      announce(`Transcribed: ${text}`);
    } catch (err) {
      tell(/** @type {Error} */ (err).message || 'The recording could not be transcribed.');
    }
  }

  /** @param {Blob} clip */
  function enqueue(clip) {
    if (pendingClips >= MAX_PENDING_CLIPS) {
      tell('Too many clips are waiting to be transcribed; the last one was dropped.');
      return;
    }
    pendingClips += 1;
    announce('Transcribing');
    render();
    queue = queue
      .then(() => deliver(clip))
      .finally(() => {
        pendingClips -= 1;
        render();
      });
  }

  // ---- Hold to talk (`button` and `key`) ---- //

  /**
   * What the hold in progress is held with, and so what ends it: the pointer
   * on the icon, Space or Enter on the focused icon, or the talk key.
   * @type {'pointer' | 'icon' | 'key'}
   */
  let heldBy = 'pointer';
  const recorder = createHoldRecorder({
    onClip: enqueue,
    onTooShort: () =>
      tell(`Hold ${heldBy === 'key' ? shortcut?.label : 'the mic button'} while you speak.`),
    onError: tell,
    onChange: () => {
      render();
      if (recorder.state() === 'recording') announce('Recording');
    },
  });

  /** @param {'pointer' | 'icon' | 'key'} by */
  function hold(by) {
    if (recorder.state() !== 'idle' || textarea.disabled || listenState !== 'off') return;
    heldBy = by;
    void recorder.start();
  }
  /** @param {'pointer' | 'icon' | 'key'} by */
  function release(by) {
    if (recorder.held() && heldBy === by) recorder.stop();
  }

  // ---- Listening (`mic`) ---- //

  /** @type {'off' | 'starting' | 'listening' | 'hearing'} */
  let listenState = 'off';
  /** @type {import('./chat-voice-listen.js').Listener | null} */
  let listener = null;
  /** @type {ReturnType<typeof setTimeout> | undefined} */
  let idleTimer;
  /** Clips in a row that ran to the longest length: sound, but not speech. */
  let fullClips = 0;

  function armIdleTimer() {
    clearTimeout(idleTimer);
    idleTimer = setTimeout(() => {
      stopListening();
      tell('Listening turned off after five minutes without speech.');
    }, LISTEN_IDLE_MS);
  }

  function stopListening() {
    clearTimeout(idleTimer);
    listener?.stop();
    listener = null;
    fullClips = 0;
    if (listenState === 'off') return;
    listenState = 'off';
    render();
    announce('Listening off');
  }

  /**
   * @param {Blob} clip
   * @param {boolean} full - cut at the longest length rather than ended by quiet
   */
  function onListenClip(clip, full) {
    listenState = 'listening';
    render();
    fullClips = full ? fullClips + 1 : 0;
    if (fullClips >= MAX_FULL_CLIPS) {
      stopListening();
      tell('Listening turned off: the microphone hears steady sound, not speech.');
    } else if (textarea.disabled) {
      tell('The message box is locked for a moment; that was not transcribed.');
    } else {
      enqueue(clip);
    }
  }

  async function startListening() {
    if (recorder.state() !== 'idle') return;
    listenState = 'starting';
    render();
    try {
      const opened = await createListener({
        onStart: () => {
          armIdleTimer();
          listenState = 'hearing';
          render();
        },
        onClip: onListenClip,
        onDrop: () => {
          listenState = 'listening';
          render();
        },
        onEnded: () => {
          stopListening();
          tell('The microphone went away; listening turned off.');
        },
      });
      // Read through a cast: TypeScript cannot see listenState change across the await.
      if (/** @type {string} */ (listenState) !== 'starting') {
        opened.stop(); // turned off while the microphone was opening
        return;
      }
      listener = opened;
      listenState = 'listening';
      render();
      announce('Listening for your microphone');
      armIdleTimer();
    } catch {
      listenState = 'off';
      render();
      tell(MIC_REFUSED);
    }
  }

  // ---- The icon and the box's hint ---- //

  /**
   * Show the state on the icon and in the box's placeholder:
   * `recording`/`hearing` pulse red, `listening` is steady red,
   * `starting`/`transcribing` the accent colour.
   */
  function render() {
    const holding = recorder.state();
    const listening = listenState !== 'off';
    const waiting = pendingClips > 0;
    button.dataset.state =
      holding !== 'idle' ? holding : listening ? listenState : waiting ? 'transcribing' : 'idle';
    textarea.placeholder =
      holding === 'starting'
        ? 'Starting the microphone'
        : holding === 'recording'
          ? 'Listening… release to finish, Esc to cancel'
          : waiting
            ? 'Transcribing…'
            : listening
              ? 'Listening: hold your mic’s button and speak'
              : idlePlaceholder;
    if (role !== 'toggle') return;
    button.setAttribute('aria-pressed', String(listening));
    button.setAttribute('aria-label', listening ? 'Stop listening' : 'Start listening');
    button.title = listening
      ? 'Listening for your microphone: click to stop'
      : `Click to listen for your push-to-talk microphone${orKey}`;
  }

  const orKey = shortcut ? ` (or hold ${shortcut.label})` : '';
  if (shortcut) button.setAttribute('aria-keyshortcuts', shortcut.aria);
  // `button`: hold the icon, with the pointer or from the keyboard. It is
  // momentary, not a toggle, so it has no pressed state.
  if (role === 'hold') {
    button.setAttribute('aria-label', 'Hold to talk');
    button.title = `Hold to talk${orKey}`;
    button.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      e.preventDefault();
      hold('pointer');
    });
    for (const type of ['pointerup', 'pointerleave', 'pointercancel']) {
      button.addEventListener(type, () => release('pointer'));
    }
    button.addEventListener('keydown', (e) => {
      if (e.key !== ' ' && e.key !== 'Enter') return;
      e.preventDefault();
      if (!e.repeat) hold('icon');
    });
    // Without the focus the icon does not hear the key let go.
    for (const type of ['keyup', 'blur']) button.addEventListener(type, () => release('icon'));
  }
  // `mic`: a click turns listening on or off.
  if (role === 'toggle') {
    button.addEventListener('click', () => {
      if (listenState === 'off') void startListening();
      else stopListening();
    });
  }
  // Only `key`: the icon shows the state, and a click says which key to hold.
  if (role === 'indicator') {
    button.title = `Hold ${shortcut?.label} to talk`;
    button.setAttribute('aria-label', `Voice input: hold ${shortcut?.label} to talk`);
    button.addEventListener('click', () => tell(`Hold ${shortcut?.label} to talk.`));
  }

  // ---- The page around it ---- //

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') recorder.cancel();
    // The talk key never types; repeats are ignored.
    if (!shortcut || !matchesShortcut(e, shortcut) || e.isComposing) return;
    if (textarea.disabled || listenState !== 'off' || !onScreen()) return;
    const active = document.activeElement;
    if (tabIsTaken(active) && !container.contains(active)) return;
    e.preventDefault();
    if (!e.repeat) hold('key');
  });
  document.addEventListener('keyup', (e) => {
    if (shortcut && releasesShortcut(e, shortcut)) release('key');
  });
  // Another window in front does not tell this one what was let go there.
  window.addEventListener('blur', () => recorder.stop());

  /** The operator cannot see the icon: the microphone goes off. */
  function leave() {
    recorder.cancel();
    stopListening();
  }
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) leave();
  });
  // The terminal in the chat's place, or the Agent tile closed.
  new ResizeObserver(() => {
    if (!onScreen()) leave();
  }).observe(container);

  // The box locks for a hand-off. Listening can still be turned off.
  function followLock() {
    button.disabled = textarea.disabled && role !== 'toggle';
    if (textarea.disabled) recorder.cancel();
  }
  new MutationObserver(followLock).observe(textarea, {
    attributes: true,
    attributeFilter: ['disabled'],
  });
  followLock();
  render();
  sendBtn.parentElement?.prepend(button);
}
